use crate::rwkernel::KernelPlan;
use crate::storage::{
    Store,
    cuda_memory::{self, DeviceBuffer, check},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(crate) use crate::rwkernel::project_grouped_float8;

pub const MINIMUM: &str = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch";
const DEVICES: &str = "/execution/devices";
const GRAPH: &str = "/execution/graphs/projections/float8/e4m3";
const CANDIDATES: &str = "/execution/benchmarks/projections/float8/e4m3/candidates";
const BENCHMARK: &str = "/execution/benchmarks/projections/float8/e4m3/validation";
const TILES: [i32; 3] = [8, 16, 32];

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
        "0" | "8" | "16" | "32" => Ok(Policy::Minimum(value.parse()?)),
        _ => anyhow::bail!("expected auto, trial, 0, 8, 16 or 32"),
    }
}

pub(crate) fn configure(store: &mut Store, value: &str) -> Result<()> {
    parse(value)?;
    store.write(MINIMUM, value.as_bytes())
}

fn requested(store: &mut Store) -> Result<Policy> {
    if !store.contains(MINIMUM)? {
        configure(store, "auto")?;
    }
    parse(std::str::from_utf8(store.read(MINIMUM)?)?)
}

pub fn policy(store: &mut Store) -> Result<Value> {
    Ok(serde_json::to_value(requested(store)?)?)
}

fn probe(family: &'static str, device: i32) -> Result<KernelPlan> {
    let plan = KernelPlan::bind(family, device)?;
    const COLUMNS: usize = 256;
    let mut weight = DeviceBuffer::<u8>::new(32 * COLUMNS)?;
    let mut scale = DeviceBuffer::<u8>::new(COLUMNS / 32)?;
    let mut vector = DeviceBuffer::new(32 * COLUMNS)?;
    let mut output = DeviceBuffer::new(1024)?;
    weight.upload(0, &[56; 32 * COLUMNS])?;
    scale.upload(0, &[127; COLUMNS / 32])?;
    vector.upload(
        0,
        &(1..=32)
            .flat_map(|sample| [sample as f32; COLUMNS])
            .collect::<Vec<_>>(),
    )?;
    let mut verify = |batch: i32, minimum: i32| -> Result<()> {
        output.upload(0, &[f32::NAN; 1024])?;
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
        let values = output.download(batch as usize * 32)?;
        ensure!(
            values
                .iter()
                .enumerate()
                .all(|(index, &value)| value == (COLUMNS * (1 + index / 32)) as f32),
            "Float8 projection failed on device {device}, batch {batch}, minimum {minimum}"
        );
        Ok(())
    };
    for batch in 1..=9 {
        verify(batch, 0)?;
    }
    if plan.supports_bfloat16() {
        for batch in TILES {
            verify(batch, 8)?;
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
    speedup: f64,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Measurement {
    rows: usize,
    columns: usize,
    groups: usize,
    batch: usize,
    narrow_tile: i32,
    different_elements: usize,
    speedup: f64,
}

impl Measurement {
    fn shape(&self) -> (usize, usize, usize, usize) {
        (self.rows, self.columns, self.groups, self.batch)
    }
}

#[derive(Clone, Default)]
pub(crate) struct Plan {
    minimum: i32,
    selected: Vec<Measurement>,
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
            .binary_search_by_key(&(rows, columns, groups, batch), Measurement::shape)
            .ok()
            .map(|index| &self.selected[index])
        {
            Some(sample) if sample.narrow_tile == 0 => (8, 0),
            Some(sample) => (0, sample.narrow_tile),
            None => (self.minimum, 0),
        }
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
        .map(|(rows, columns, batch, narrow_tile)| Measurement {
            rows,
            columns,
            groups: 1,
            batch,
            narrow_tile,
            different_elements: 0,
            speedup: 1.2,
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

#[derive(serde::Serialize, serde::Deserialize)]
struct Benchmark {
    devices: Vec<String>,
    measurements: Vec<Measurement>,
    trials: Vec<Trial>,
}

impl Benchmark {
    fn select(&self) -> Plan {
        let mut selected = std::collections::BTreeMap::new();
        for sample in self
            .measurements
            .iter()
            .filter(|sample| sample.different_elements == 0 && sample.speedup > 1.0)
        {
            let best = selected.entry(sample.shape()).or_insert(sample);
            if sample.speedup > best.speedup {
                *best = sample;
            }
        }
        Plan {
            minimum: 0,
            selected: selected.into_values().cloned().collect(),
        }
    }

    fn qualifies(&self, plan: &Plan) -> bool {
        !plan.selected.is_empty()
            && self
                .trials
                .iter()
                .map(|trial| trial.batch)
                .eq([1, 4, 8, 9, 16, 24, 32])
            && self.trials.iter().all(|trial| {
                let affected = plan
                    .selected
                    .iter()
                    .any(|sample| sample.batch == trial.batch);
                trial.token_differences == 0
                    && (!affected || (trial.speedup > 1.0 && trial.decode_speedup > 1.0))
            })
    }
}

pub fn record_benchmark(store: &mut Store, data: &[u8]) -> Result<()> {
    let _guard = store.lock("inference")?;
    let devices: Vec<String> = serde_json::from_slice(store.read(DEVICES)?)?;
    let (key, benchmark) = match requested(store)? {
        Policy::Minimum(0) => {
            let benchmark: Benchmark = serde_json::from_slice(data)?;
            ensure!(
                benchmark.trials.is_empty() && !benchmark.measurements.is_empty(),
                "expected projection measurements"
            );
            for sample in &benchmark.measurements {
                ensure!(
                    match sample.narrow_tile {
                        0 => matches!(sample.batch, 8 | 9 | 16 | 24 | 32),
                        1 | 4 | 8 =>
                            matches!(
                                sample.shape(),
                                (640, 8192, 1, 1 | 8) | (1024, 4096, 1, 1 | 16)
                            ) && sample.batch.is_multiple_of(sample.narrow_tile as usize),
                        _ => false,
                    },
                    "invalid projection measurement"
                );
            }
            (CANDIDATES, benchmark)
        }
        Policy::Trial => {
            let mut benchmark: Benchmark = serde_json::from_slice(store.read(CANDIDATES)?)?;
            benchmark.trials = serde_json::from_slice(data)?;
            (BENCHMARK, benchmark)
        }
        _ => anyhow::bail!("record operator timings at minimum 0 and model results in trial mode"),
    };
    ensure!(benchmark.devices == devices, "benchmark device mismatch");
    store.write(key, &serde_json::to_vec(&benchmark)?)
}

fn select(
    policy: Policy,
    available: bool,
    devices: &[String],
    benchmark: Option<Benchmark>,
) -> Result<(Plan, bool)> {
    match policy {
        Policy::Minimum(minimum) => {
            ensure!(
                minimum == 0 || available,
                "Float16 E8M7 tensor cores required on every participating device"
            );
            Ok((Plan::forced(minimum), false))
        }
        Policy::Trial | Policy::Auto => {
            let measured = benchmark.filter(|result| available && result.devices == devices);
            if policy == Policy::Trial {
                let candidate = measured.context("missing matching projection measurements")?;
                return Ok((candidate.select(), false));
            }
            if let Some(result) = measured {
                let plan = result.select();
                if result.qualifies(&plan) {
                    return Ok((plan, true));
                }
            }
            Ok((Plan::default(), false))
        }
    }
}

fn publish(store: &mut Store, measured: Vec<KernelPlan>) -> Result<Vec<String>> {
    let mut identities = Vec::new();
    for plan in measured {
        plan.publish(store)?;
        let identity = &plan.identity;
        let device = format!("/device/cuda/{identity}");
        store.write(
            &format!("{device}/compute/capability"),
            &serde_json::to_vec(&plan.capability)?,
        )?;
        store.write(&tiles(identity, "float32/e8m23"), b"[1,2,3,4,5,6,7,8,9]")?;
        let verified: &[i32] = if plan.supports_bfloat16() {
            &TILES
        } else {
            &[]
        };
        store.write(
            &tiles(identity, "float16/e8m7"),
            &serde_json::to_vec(verified)?,
        )?;
        identities.push(plan.identity);
    }
    store.write(DEVICES, &serde_json::to_vec(&identities)?)?;
    Ok(identities)
}

pub(crate) fn detect_current(store: &mut Store, family: &'static str) -> Result<()> {
    let measurement = probe(family, cuda_memory::current_device()?)?;
    let _guard = store.lock("inference")?;
    publish(store, vec![measurement])?;
    Ok(())
}

pub(crate) fn bind(store: &mut Store, devices: &[i32]) -> Result<Plan> {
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
    let key = if policy == Policy::Trial {
        CANDIDATES
    } else {
        BENCHMARK
    };
    let benchmark = store
        .contains(key)?
        .then(|| -> Result<Benchmark> { Ok(serde_json::from_slice(store.read(key)?)?) })
        .transpose()?;
    let (plan, qualified) = select(policy, available, &identities, benchmark)?;
    let tensor = plan
        .selected
        .iter()
        .filter(|sample| sample.narrow_tile == 0);
    let selected: Vec<i32> = TILES
        .into_iter()
        .filter(|&tile| {
            (plan.minimum > 0 && tile >= plan.minimum)
                || tensor
                    .clone()
                    .any(|sample| sample.batch & tile as usize != 0)
        })
        .collect();
    store.write(
        &format!("{GRAPH}/tensor_core/qualified"),
        &serde_json::to_vec(&(qualified && !selected.is_empty()))?,
    )?;
    store.write(
        &format!("{GRAPH}/shapes/qualified"),
        &serde_json::to_vec(&qualified)?,
    )?;
    store.write(
        &format!("{GRAPH}/shapes/selection"),
        &serde_json::to_vec(&plan.selected)?,
    )?;
    store.write(&format!("{GRAPH}/accumulator"), br#""float32/e8m23""#)?;
    store.write(
        &format!("{GRAPH}/multiply/float16/e8m7"),
        &serde_json::to_vec(&selected)?,
    )?;
    store.write(
        &format!("{GRAPH}/multiply/float32/e8m23"),
        if plan.minimum == 8 {
            b"[1,2,3,4,5,6,7]"
        } else {
            b"[1,2,3,4,5,6,7,8,9]"
        },
    )?;
    Ok(plan)
}

pub fn snapshot(store: &mut Store) -> Result<Value> {
    let _guard = store.lock("inference")?;
    let identities: Vec<String> = serde_json::from_slice(store.read(DEVICES)?)?;
    let has_graph = store.contains(&format!("{GRAPH}/accumulator"))?;
    let mut values = json!({});
    let mut collect = |key: String| -> Result<()> {
        values[&key] = serde_json::from_slice(store.read(&key)?)?;
        Ok(())
    };
    collect(DEVICES.into())?;
    for identity in &identities {
        collect(format!("/device/cuda/{identity}/compute/capability"))?;
        for format in ["float32/e8m23", "float16/e8m7"] {
            collect(tiles(identity, format))?;
        }
    }
    if has_graph {
        for key in [
            "accumulator",
            "shapes/qualified",
            "shapes/selection",
            "tensor_core/qualified",
            "multiply/float16/e8m7",
            "multiply/float32/e8m23",
        ] {
            collect(format!("{GRAPH}/{key}"))?;
        }
    }
    for identity in identities {
        for key in store.children(&format!("/device/cuda/{identity}/kernels/plan/"))? {
            values[&key] = Value::String(std::str::from_utf8(store.read(&key)?)?.to_owned());
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn benchmark(identity: &str) -> Result<Benchmark> {
        let mut benchmark: Benchmark = serde_json::from_value(json!({
            "devices": [identity],
            "measurements": [
                {"rows":640,"columns":8192,"groups":1,"batch":8,"narrow_tile":4,"different_elements":0,"speedup":1.2},
                {"rows":640,"columns":8192,"groups":1,"batch":8,"narrow_tile":0,"different_elements":1,"speedup":1.5},
                {"rows":512,"columns":5120,"groups":1,"batch":8,"narrow_tile":0,"different_elements":0,"speedup":1.1},
                {"rows":512,"columns":5120,"groups":1,"batch":16,"narrow_tile":0,"different_elements":0,"speedup":0.9}
            ],
            "trials": []
        }))?;
        benchmark.trials = [1, 4, 8, 9, 16, 24, 32]
            .into_iter()
            .map(|batch| Trial {
                batch,
                token_differences: 0,
                speedup: 1.1,
                decode_speedup: 1.1,
            })
            .collect();
        Ok(benchmark)
    }

    #[test]
    fn shape_selection_requires_exact_outputs_and_model_gain() -> Result<()> {
        let devices = ["first".to_string()];
        let mut result = benchmark("first")?;
        let plan = result.select();
        assert_eq!(plan.kernel(640, 8192, 1, 8), (0, 4));
        assert_eq!(plan.kernel(512, 5120, 1, 8), (8, 0));
        assert_eq!(plan.kernel(512, 5120, 1, 16), (0, 0));
        assert_eq!(plan.kernel(512, 5120, 8, 8), (0, 0));
        assert!(result.qualifies(&plan));
        result.trials[4].token_differences = 16;
        assert!(!result.qualifies(&plan));
        result.trials[4].token_differences = 0;
        result.trials[2].decode_speedup = 0.88;
        assert!(!result.qualifies(&plan));
        result.trials[2].decode_speedup = 1.1;
        result.trials.pop();
        assert!(!result.qualifies(&plan));
        for (available, identity) in [(false, "first"), (true, "other")] {
            let choose = |policy| select(policy, available, &devices, Some(benchmark(identity)?));
            assert!(!choose(Policy::Auto)?.1);
            assert!(choose(Policy::Trial).is_err());
        }
        for tile in TILES {
            assert!(select(Policy::Minimum(tile), false, &devices, None).is_err());
            assert_eq!(
                select(Policy::Minimum(tile), true, &devices, None)?
                    .0
                    .minimum,
                tile
            );
        }
        Ok(())
    }

    #[test]
    fn projection_plan_survives_reopening() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        configure(&mut store, "0")?;
        assert_eq!(bind(&mut store, &[0])?.minimum, 0);
        assert!(configure(&mut store, "7").is_err());
        assert_eq!(policy(&mut store)?, 0);
        let identity = cuda_memory::identity(0)?;
        let capability = cuda_memory::compute_capability(0)?;
        let mut benchmark = benchmark(&identity)?;
        let trials = std::mem::take(&mut benchmark.trials);
        record_benchmark(&mut store, &serde_json::to_vec(&benchmark)?)?;
        configure(&mut store, "auto")?;
        assert!(bind(&mut store, &[0])?.selected.is_empty());
        configure(&mut store, "trial")?;
        assert_eq!(policy(&mut store)?, "trial");
        record_benchmark(&mut store, &serde_json::to_vec(&trials)?)?;
        configure(&mut store, "auto")?;
        let plan = bind(&mut store, &[0])?;
        assert_eq!(plan.selected.len(), if capability >= 80 { 2 } else { 0 });
        drop(store);
        let mut reopened = Store::open(directory.path())?;
        let snapshot = snapshot(&mut reopened)?;
        assert_eq!(
            snapshot[format!("/device/cuda/{identity}/compute/capability")],
            capability
        );
        assert_eq!(
            snapshot[format!("{GRAPH}/shapes/qualified")],
            capability >= 80
        );
        assert_eq!(
            snapshot[format!("{GRAPH}/shapes/selection")],
            serde_json::to_value(plan.selected)?
        );
        Ok(())
    }
}
