use crate::rwkernel::KernelPlan;
use crate::storage::{
    Store,
    cuda_memory::{self, DeviceBuffer, check},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(crate) use crate::rwkernel::project_grouped_float8;

pub const MINIMUM: &str = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch";
const DEVICES: &str = "/execution/devices";
pub(crate) const GRAPH: &str = "/execution/graphs/projections/float8/e4m3";
const TILES: [u8; 5] = [8, 16, 32, 64, 128];

#[derive(Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Policy {
    Auto,
    Trial,
    #[serde(untagged)]
    Minimum(i32),
}

fn parse(value: &str) -> Result<Policy> {
    match value {
        "auto" => Ok(Policy::Auto),
        "trial" => Ok(Policy::Trial),
        "0" | "8" | "16" | "32" | "64" | "128" => Ok(Policy::Minimum(value.parse()?)),
        _ => anyhow::bail!("expected auto, trial, 0, 8, 16, 32, 64 or 128"),
    }
}

pub(crate) fn configure(store: &mut Store, value: &str) -> Result<()> {
    parse(value)?;
    store.put_text(MINIMUM, value)
}

fn requested(store: &mut Store) -> Result<Policy> {
    if !store.contains(MINIMUM)? {
        configure(store, "auto")?;
    }
    parse(store.text(MINIMUM)?)
}

pub fn policy(store: &mut Store) -> Result<Value> {
    Ok(serde_json::to_value(requested(store)?)?)
}

fn probe(family: &'static str, device: i32) -> Result<KernelPlan> {
    let plan = KernelPlan::bind(family, device)?;
    const COLUMNS: usize = 256;
    const ROWS: usize = TILES[TILES.len() - 1] as usize * 3 / 2;
    let mut weight = DeviceBuffer::<u8>::new(32 * COLUMNS)?;
    let mut scale = DeviceBuffer::<u8>::new(COLUMNS / 32)?;
    let mut vector = DeviceBuffer::new(ROWS * COLUMNS)?;
    let mut output = DeviceBuffer::mapped(ROWS * 32)?;
    weight.upload(0, &[56; 32 * COLUMNS])?;
    scale.upload(0, &[127; COLUMNS / 32])?;
    vector.upload(
        0,
        &(1..=ROWS)
            .flat_map(|sample| [sample as f32; COLUMNS])
            .collect::<Vec<_>>(),
    )?;
    let mut verify = |batch: i32, minimum: i32| -> Result<()> {
        output.host_mut(ROWS * 32)?.fill(f32::NAN);
        check(unsafe {
            project_grouped_float8(
                weight.address,
                scale.address,
                vector.address,
                output.address,
                32,
                COLUMNS as i32,
                1,
                batch,
                minimum,
            )
        })?;
        let (values, unused) = output.host_mut(ROWS * 32)?.split_at(batch as usize * 32);
        ensure!(
            values
                .iter()
                .enumerate()
                .all(|(index, &value)| value == (COLUMNS * (1 + index / 32)) as f32)
                && unused.iter().all(|value| value.is_nan()),
            "Float8 projection failed on device {device}, batch {batch}, minimum {minimum}"
        );
        Ok(())
    };
    for batch in 1..=9 {
        verify(batch, 0)?;
    }
    if plan.supports_bfloat16() {
        for batch in TILES {
            verify(batch.into(), batch.into())?;
            verify(i32::from(batch) * 3 / 2, batch.into())?;
        }
    }
    Ok(plan)
}

fn tiles(identity: &str, format: &str) -> String {
    format!("/device/cuda/{identity}/kernels/projections/float8/e4m3/{format}")
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Trial {
    batch: usize,
    token_differences: usize,
    decode_speedup: f64,
    first_token_speedup: f64,
    speedup: f64,
}

pub(crate) const BATCHES: [usize; 11] = [1, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32];
pub(crate) const PREFILL_ROWS: [usize; 7] = [64, 100, 128, 256, 512, 1000, 1024];

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
struct Selection {
    rows: u32,
    columns: u32,
    groups: u32,
    batch: u32,
    minimum: u32,
    narrow_tile: u32,
}

#[cfg(test)]
thread_local! {
    static USED: std::cell::RefCell<std::collections::BTreeSet<Selection>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

#[cfg(test)]
pub(crate) fn report_selection() {
    USED.with_borrow(|selected| println!("projection-selection {}", json!(selected)));
}

impl Selection {
    fn uses_tile(&self, tile: u32) -> bool {
        match self.minimum {
            0 => false,
            8 | 16 => tile == 1 << self.batch.min(32).ilog2(),
            width => tile == width,
        }
    }

    fn shape(&self) -> (usize, usize, usize, usize) {
        (
            self.rows as usize,
            self.columns as usize,
            self.groups as usize,
            self.batch as usize,
        )
    }
}

#[derive(serde::Deserialize)]
struct Measurement {
    #[serde(flatten)]
    selection: Selection,
    different_elements: usize,
    relative_error: f64,
    maximum_error_ratio: f64,
    speedup: f64,
}

impl Measurement {
    fn eligible(&self) -> Result<bool> {
        let choice = self.selection;
        let (rows, columns, groups, batch) = choice.shape();
        ensure!(
            groups > 0
                && rows > 0
                && rows.is_multiple_of(32 * groups)
                && columns > 0
                && columns.is_multiple_of(256)
                && (BATCHES.contains(&batch)
                    || (PREFILL_ROWS.contains(&batch) && choice.minimum >= 32))
                && self.different_elements <= rows * batch
                && self.speedup > 0.0,
            "invalid projection measurement"
        );
        let accurate = match (choice.minimum, choice.narrow_tile) {
            (8 | 16 | 32 | 64 | 128, 0) if choice.batch >= choice.minimum => {
                (0.0..=0.006).contains(&self.relative_error)
                    && (0.0..=0.01).contains(&self.maximum_error_ratio)
            }
            (0, 1 | 4 | 8)
                if matches!(
                    choice.shape(),
                    (640, 8192, 1, 1 | 8) | (1024, 4096, 1, 1 | 16)
                ) && choice.batch.is_multiple_of(choice.narrow_tile) =>
            {
                self.different_elements == 0
            }
            _ => anyhow::bail!("invalid projection kernel"),
        };
        Ok(accurate && self.speedup > 1.0)
    }
}

#[derive(serde::Deserialize)]
struct Measurements {
    devices: Vec<String>,
    measurements: Vec<Measurement>,
}

#[derive(serde::Deserialize)]
struct Validation {
    devices: Vec<String>,
    selection: Vec<Selection>,
    trials: Vec<Trial>,
}

#[derive(Clone, Default)]
pub(crate) struct Plan {
    minimum: i32,
    selected: Vec<Selection>,
}

impl Plan {
    pub(crate) fn kernel(
        &self,
        rows: usize,
        columns: usize,
        groups: usize,
        batch: usize,
    ) -> (i32, i32) {
        match self
            .selected
            .binary_search_by_key(&(rows, columns, groups, batch), Selection::shape)
        {
            Ok(index) => {
                let choice = self.selected[index];
                #[cfg(test)]
                USED.with_borrow_mut(|used| used.insert(choice));
                (choice.minimum as i32, choice.narrow_tile as i32)
            }
            Err(_) => (self.minimum, 0),
        }
    }

    fn candidates(measurements: &[Measurement]) -> Result<Self> {
        let mut best = std::collections::BTreeMap::new();
        for sample in measurements {
            if sample.eligible()? {
                best.entry(sample.selection.shape())
                    .and_modify(|winner: &mut &Measurement| {
                        if sample.speedup > winner.speedup {
                            *winner = sample;
                        }
                    })
                    .or_insert(sample);
            }
        }
        Ok(Self {
            minimum: 0,
            selected: best.into_values().map(|sample| sample.selection).collect(),
        })
    }

    fn validate(&mut self, report: Validation) -> Result<()> {
        ensure!(
            report.selection == self.selected,
            "validation plan mismatch"
        );
        ensure!(
            report
                .trials
                .iter()
                .map(|trial| trial.batch)
                .eq(BATCHES.into_iter().chain(PREFILL_ROWS)),
            "incomplete batch sweep"
        );
        self.selected.retain(|choice| {
            report.trials.iter().any(|trial| {
                trial.batch == choice.batch as usize
                    && trial.token_differences == 0
                    && trial.speedup > 1.0
                    && if PREFILL_ROWS.contains(&trial.batch) {
                        trial.first_token_speedup > 1.0
                    } else {
                        trial.decode_speedup > 1.0
                    }
            })
        });
        Ok(())
    }

    fn publish(&self, store: &mut Store, key: &str) -> Result<()> {
        let records: Vec<_> = self
            .selected
            .iter()
            .map(|s| {
                [
                    s.rows,
                    s.columns,
                    s.groups,
                    s.batch,
                    s.minimum,
                    s.narrow_tile,
                ]
            })
            .collect();
        store.write_typed(
            key,
            bytemuck::cast_slice(&records),
            &format!("[{},6]uint32", records.len()),
        )
    }

    fn read(store: &mut Store, key: &str) -> Result<Self> {
        let (records, tail) = store.array::<u32>(key)?.as_chunks::<6>();
        ensure!(tail.is_empty(), "invalid projection table");
        let selected = records
            .iter()
            .map(|record| {
                let [rows, columns, groups, batch, minimum, narrow_tile] = *record;
                Selection {
                    rows,
                    columns,
                    groups,
                    batch,
                    minimum,
                    narrow_tile,
                }
            })
            .collect();
        Ok(Self {
            minimum: 0,
            selected,
        })
    }

    #[cfg(test)]
    pub(crate) fn narrow_attention() -> Self {
        let selected = [
            (640, 8192, 1, 1),
            (640, 8192, 8, 4),
            (1024, 4096, 1, 1),
            (1024, 4096, 16, 8),
        ]
        .into_iter()
        .map(|(rows, columns, batch, narrow_tile)| Selection {
            rows,
            columns,
            groups: 1,
            batch,
            minimum: 0,
            narrow_tile,
        })
        .collect();
        Self {
            minimum: 0,
            selected,
        }
    }

    pub(crate) fn forced(minimum: i32) -> Self {
        Self {
            minimum,
            selected: Vec::new(),
        }
    }
}

fn profile(store: &mut Store, devices: &[String]) -> Result<String> {
    let mut path = String::from("/execution/benchmarks/projections/float8/e4m3/deepseek_v41");
    for identity in devices {
        let root = format!("/device/cuda/{identity}/kernels/plan");
        path.push('/');
        path.push_str(identity);
        for field in ["architecture", "image"] {
            path.push('-');
            path.push_str(store.text(&format!("{root}/{field}"))?);
        }
    }
    Ok(path)
}

pub fn record_benchmark(store: &mut Store, data: &[u8]) -> Result<()> {
    let _guard = store.lock("inference")?;
    let devices = identities(store)?;
    let root = profile(store, &devices)?;
    let candidates = format!("{root}/candidates");
    match requested(store)? {
        Policy::Minimum(0) => {
            let input: Measurements = serde_json::from_slice(data)?;
            ensure!(
                input.devices == devices && !input.measurements.is_empty(),
                "expected matching projection measurements"
            );
            Plan::candidates(&input.measurements)?.publish(store, &candidates)
        }
        Policy::Trial => {
            let validation: Validation = serde_json::from_slice(data)?;
            ensure!(validation.devices == devices, "benchmark device mismatch");
            let mut plan = Plan::read(store, &candidates)?;
            plan.validate(validation)?;
            plan.publish(store, &format!("{root}/validated"))
        }
        _ => anyhow::bail!("record operator timings at minimum 0 and model results in trial mode"),
    }
}

fn select(
    store: &mut Store,
    policy: Policy,
    available: bool,
    devices: &[String],
    automatic_minimum: i32,
) -> Result<Plan> {
    match policy {
        Policy::Minimum(minimum) => {
            ensure!(
                minimum == 0 || available,
                "Float16 E8M7 tensor cores required on every participating device"
            );
            Ok(Plan::forced(minimum))
        }
        Policy::Trial => {
            ensure!(available, "trial requires Float16 E8M7 tensor cores");
            let root = profile(store, devices)?;
            Plan::read(store, &format!("{root}/candidates"))
        }
        Policy::Auto => {
            let key = format!("{}/validated", profile(store, devices)?);
            if available && store.contains(&key)? {
                return Plan::read(store, &key);
            }
            Ok(Plan::forced(if available { automatic_minimum } else { 0 }))
        }
    }
}

fn identities(store: &mut Store) -> Result<Vec<String>> {
    Ok(store
        .text(DEVICES)?
        .split('\0')
        .map(str::to_owned)
        .collect())
}

fn publish(store: &mut Store, measured: Vec<KernelPlan>) -> Result<Vec<String>> {
    let mut identities = Vec::new();
    for plan in measured {
        plan.publish(store)?;
        let identity = &plan.identity;
        let device = format!("/device/cuda/{identity}");
        store.put(&format!("{device}/compute/capability"), plan.capability)?;
        store.put_slice(
            &tiles(identity, "float32/e8m23"),
            &[1u8, 2, 3, 4, 5, 6, 7, 8, 9],
        )?;
        let verified: &[u8] = if plan.supports_bfloat16() {
            &TILES
        } else {
            &[]
        };
        store.put_slice(&tiles(identity, "float16/e8m7"), verified)?;
        identities.push(plan.identity);
    }
    store.put_text(DEVICES, &identities.join("\0"))?;
    Ok(identities)
}

pub(crate) fn detect_current(store: &mut Store, family: &'static str) -> Result<()> {
    let mut private = store.private_plan()?;
    let store = private.as_mut().unwrap_or(store);
    let measurement = probe(family, cuda_memory::current_device()?)?;
    let _guard = store.lock("inference")?;
    publish(store, vec![measurement])?;
    Ok(())
}

pub(crate) fn bind(
    store: &mut Store,
    devices: &[i32],
    automatic_minimum: i32,
) -> Result<(Plan, bool)> {
    let mut private = store.private_plan()?;
    let store = private.as_mut().unwrap_or(store);
    let measured = devices
        .iter()
        .copied()
        .map(|device| probe("deepseek_v41", device))
        .collect::<Result<Vec<_>>>()?;
    cuda_memory::select(devices[0])?;
    let _guard = store.lock("inference")?;
    let available = measured.iter().all(KernelPlan::supports_bfloat16);
    let identities = publish(store, measured)?;
    let policy = requested(store)?;
    let plan = select(store, policy, available, &identities, automatic_minimum)?;
    let qualified = policy == Policy::Auto && !plan.selected.is_empty();
    let selected: Vec<u8> = TILES
        .into_iter()
        .filter(|&tile| {
            (plan.minimum > 0 && (plan.minimum..=plan.minimum.max(32)).contains(&i32::from(tile)))
                || plan
                    .selected
                    .iter()
                    .any(|sample| sample.uses_tile(u32::from(tile)))
        })
        .collect();
    for (name, value) in [
        ("tensor_core", qualified && !selected.is_empty()),
        ("shapes", qualified),
    ] {
        store.put(&format!("{GRAPH}/{name}/qualified"), value)?;
    }
    store.put(
        &format!("{GRAPH}/tensor_core/minimum_batch"),
        u32::try_from(plan.minimum)?,
    )?;
    store.put(
        &format!("{GRAPH}/shapes/count"),
        u32::try_from(plan.selected.len())?,
    )?;
    plan.publish(store, &format!("{GRAPH}/shapes/selection"))?;
    store.put_text(&format!("{GRAPH}/accumulator"), "float32/e8m23")?;
    store.put_slice(&format!("{GRAPH}/multiply/float16/e8m7"), &selected)?;
    let scalar: &[u8] = if plan.minimum == 8 {
        &[1, 2, 3, 4, 5, 6, 7]
    } else {
        &[1, 2, 3, 4, 5, 6, 7, 8, 9]
    };
    store.put_slice(&format!("{GRAPH}/multiply/float32/e8m23"), scalar)?;
    Ok((plan, available))
}

pub fn snapshot(store: &mut Store) -> Result<Value> {
    let _guard = store.lock("inference")?;
    let devices = identities(store)?;
    let mut values = json!({});
    values[DEVICES] = json!(devices);
    for identity in devices {
        let key = format!("/device/cuda/{identity}/compute/capability");
        values[&key] = json!(store.scalar::<i32>(&key)?);
        for format in ["float32/e8m23", "float16/e8m7"] {
            let key = tiles(&identity, format);
            values[&key] = json!(store.array::<u8>(&key)?);
        }
        for key in store.children(&format!("/device/cuda/{identity}/kernels/plan/"))? {
            values[&key] = Value::String(store.text(&key)?.to_owned());
        }
    }
    let key = format!("{GRAPH}/accumulator");
    if store.contains(&key)? {
        values[&key] = json!(store.text(&key)?);
        for name in ["tensor_core", "shapes"] {
            let key = format!("{GRAPH}/{name}/qualified");
            values[&key] = json!(store.scalar::<bool>(&key)?);
        }
        let key = format!("{GRAPH}/tensor_core/minimum_batch");
        values[&key] = json!(store.scalar::<u32>(&key)?);
        let key = format!("{GRAPH}/shapes/selection");
        values[&key] = json!(Plan::read(store, &key)?.selected);
        for format in ["float32/e8m23", "float16/e8m7"] {
            let key = format!("{GRAPH}/multiply/{format}");
            values[&key] = json!(store.array::<u8>(&key)?);
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: u32, batch: u32, speedup: f64) -> Measurement {
        Measurement {
            selection: Selection {
                rows,
                columns: 1280,
                groups: 1,
                batch,
                minimum: 8,
                narrow_tile: 0,
            },
            different_elements: 89,
            relative_error: 0.0003,
            maximum_error_ratio: 0.008,
            speedup,
        }
    }

    fn validation(plan: &Plan) -> Validation {
        Validation {
            devices: vec!["first".into()],
            selection: plan.selected.clone(),
            trials: BATCHES
                .into_iter()
                .chain(PREFILL_ROWS)
                .map(|batch| Trial {
                    batch,
                    token_differences: 0,
                    speedup: 1.1,
                    decode_speedup: 1.1,
                    first_token_speedup: 1.1,
                })
                .collect(),
        }
    }

    #[test]
    fn filter_measurements_and_validate_each_batch() -> Result<()> {
        let mut relative = sample(4096, 15, 1.5);
        relative.relative_error = 0.0061;
        let mut maximum = sample(4096, 17, 1.5);
        maximum.maximum_error_ratio = 0.0101;
        let mut tail = sample(4096, 24, 1.45);
        tail.selection.minimum = 16;
        for (batch, width) in [(9, 8), (15, 8), (17, 16), (24, 16), (31, 16), (32, 32)] {
            let choice = sample(4096, batch, 1.5).selection;
            assert_eq!(
                TILES.map(|tile| choice.uses_tile(tile.into())),
                TILES.map(|tile| tile == width)
            );
        }
        let mut plan = Plan::candidates(&[
            sample(4096, 8, 1.08),
            sample(4096, 9, 0.80),
            sample(32768, 9, 1.56),
            sample(4096, 16, 1.88),
            sample(4096, 24, 1.32),
            tail,
            sample(4096, 32, 2.69),
            relative,
            maximum,
        ])?;
        assert_eq!(plan.selected.len(), 5);
        assert_eq!(plan.kernel(4096, 1280, 1, 24), (16, 0));
        assert_eq!(plan.kernel(4096, 1280, 1, 9), (0, 0));
        assert_eq!(plan.kernel(32768, 1280, 1, 9), (8, 0));
        assert_eq!(plan.kernel(4096, 1280, 2, 16), (0, 0));
        assert_eq!(plan.kernel(4096, 1280, 1, 31), (0, 0));
        let mut partial = validation(&plan);
        partial.trials.pop();
        assert!(plan.validate(partial).is_err());
        let mut stale = validation(&plan);
        stale.selection.pop();
        assert!(plan.validate(stale).is_err());
        let mut report = validation(&plan);
        for trial in &mut report.trials {
            match trial.batch {
                8 => trial.speedup = 0.97,
                9 => trial.decode_speedup = 1.0,
                24 => trial.token_differences = 1,
                _ => (),
            }
        }
        plan.validate(report)?;
        assert_eq!(plan.selected.len(), 2);
        for batch in [16, 32] {
            assert_eq!(plan.kernel(4096, 1280, 1, batch), (8, 0));
        }
        Ok(())
    }

    #[test]
    fn prefill_requires_first_token_and_total_speedup() -> Result<()> {
        let samples = PREFILL_ROWS.map(|rows| {
            let mut measurement = sample(4096, rows as u32, 1.5);
            measurement.selection.minimum = 32;
            measurement
        });
        let mut plan = Plan::candidates(&samples)?;
        assert!(
            plan.selected
                .iter()
                .all(|choice| choice.uses_tile(32) && !choice.uses_tile(8))
        );
        let mut report = validation(&plan);
        for trial in &mut report.trials {
            match trial.batch {
                64 => trial.first_token_speedup = 1.0,
                100 => trial.speedup = 0.97,
                128 => trial.token_differences = 1,
                _ => trial.decode_speedup = 0.99,
            }
        }
        plan.validate(report)?;
        assert_eq!(plan.selected.len(), 4);
        assert_eq!(plan.kernel(4096, 1280, 1, 1024), (32, 0));
        assert_eq!(plan.kernel(4096, 1280, 1, 1023), (0, 0));
        Ok(())
    }

    #[test]
    fn prefill_selects_fastest_measured_tile_per_shape() -> Result<()> {
        let samples = [(32, 1.2), (64, 1.5), (128, 1.3)].map(|(minimum, speedup)| {
            let mut measurement = sample(4096, 256, speedup);
            measurement.selection.minimum = minimum;
            measurement
        });
        let plan = Plan::candidates(&samples)?;
        assert_eq!(plan.kernel(4096, 1280, 1, 256), (64, 0));
        assert_eq!(plan.kernel(4096, 1280, 1, 128), (0, 0));
        assert_eq!(
            TILES.map(|tile| plan.selected[0].uses_tile(tile.into())),
            [false, false, false, true, false]
        );
        Ok(())
    }

    #[test]
    fn projection_plan_survives_reopening() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        configure(&mut store, "0")?;
        assert_eq!(bind(&mut store, &[0], 0)?.0.minimum, 0);
        assert!(configure(&mut store, "7").is_err());
        configure(&mut store, "64")?;
        let prefill = requested(&mut store)?;
        assert!(select(&mut store, prefill, false, &[], 0).is_err());
        assert_eq!(select(&mut store, prefill, true, &[], 0)?.minimum, 64);
        configure(&mut store, "0")?;
        let devices = identities(&mut store)?;
        let capability = cuda_memory::compute_capability(0)?;
        let data = json!({"devices":devices,"measurements":[
            {"rows":640,"columns":8192,"groups":1,"batch":8,"minimum":0,"narrow_tile":4,"different_elements":0,"relative_error":0,"maximum_error_ratio":0,"speedup":1.2},
            {"rows":640,"columns":8192,"groups":1,"batch":8,"minimum":8,"narrow_tile":0,"different_elements":5,"relative_error":0.001,"maximum_error_ratio":0.005,"speedup":1.1},
            {"rows":4096,"columns":1280,"groups":1,"batch":16,"minimum":8,"narrow_tile":0,"different_elements":89,"relative_error":0.0003,"maximum_error_ratio":0.008,"speedup":1.88}
        ]});
        record_benchmark(&mut store, &serde_json::to_vec(&data)?)?;
        let trial = select(&mut store, Policy::Trial, true, &devices, 0)?;
        assert_eq!(trial.kernel(640, 8192, 1, 8), (0, 4));
        assert!(select(&mut store, Policy::Trial, false, &devices, 0).is_err());
        for (policy, supported, expected) in [
            (Policy::Auto, true, 64),
            (Policy::Auto, false, 0),
            (Policy::Minimum(0), true, 0),
        ] {
            assert_eq!(
                select(&mut store, policy, supported, &devices, 64)?.minimum,
                expected
            );
        }
        configure(&mut store, "trial")?;
        let report = json!({"devices":devices,"selection":trial.selected,"trials":validation(&trial).trials});
        record_benchmark(&mut store, &serde_json::to_vec(&report)?)?;
        assert!(
            select(
                &mut store,
                Policy::Auto,
                true,
                &vec![devices[0].clone(); 8],
                64
            )?
            .selected
            .is_empty()
        );
        for tile in TILES {
            assert!(
                select(
                    &mut store,
                    Policy::Minimum(tile.into()),
                    false,
                    &devices,
                    64
                )
                .is_err()
            );
        }
        configure(&mut store, "auto")?;
        drop(store);
        let mut reopened = Store::open(directory.path())?;
        assert_eq!(policy(&mut reopened)?, "auto");
        assert_eq!(
            select(&mut reopened, Policy::Auto, true, &devices, 64)?.selected,
            trial.selected
        );
        let (plan, supports_bfloat16) = bind(&mut reopened, &[0], 0)?;
        assert_eq!(supports_bfloat16, capability >= 80);
        assert_eq!(plan.selected.len(), if capability >= 80 { 2 } else { 0 });
        let snapshot = snapshot(&mut reopened)?;
        let minimum = format!("{GRAPH}/tensor_core/minimum_batch");
        assert_eq!(reopened.langtype(&minimum)?, "uint32");
        assert_eq!(snapshot[&minimum], plan.minimum);
        assert_eq!(
            reopened.scalar::<u32>(&format!("{GRAPH}/shapes/count"))? as usize,
            plan.selected.len()
        );
        assert_eq!(
            snapshot[format!("/device/cuda/{}/compute/capability", devices[0])],
            capability
        );
        assert_eq!(
            snapshot[format!("{GRAPH}/shapes/qualified")],
            capability >= 80
        );
        assert_eq!(
            snapshot[format!("{GRAPH}/shapes/selection")],
            json!(plan.selected)
        );
        Ok(())
    }
}
