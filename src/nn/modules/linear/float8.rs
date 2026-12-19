use crate::storage::{
    Store,
    cuda_memory::{self, DeviceBuffer, check},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

unsafe extern "C" {
    pub(crate) fn project_grouped_float8(
        weight: *const u8,
        scale: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: i32,
        columns: i32,
        groups: i32,
        batch: i32,
        tensor_core_minimum: i32,
    ) -> i32;
}

pub const MINIMUM: &str = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch";
const DEVICES: &str = "/execution/devices";
const GRAPH: &str = "/execution/graphs/projections/float8/e4m3";
const BENCHMARK: &str = "/execution/benchmarks/projections/float8/e4m3/float16/e8m7";
const TILES: [i32; 3] = [8, 16, 32];

fn parse(value: &str) -> Result<Option<i32>> {
    match value {
        "auto" => Ok(None),
        "0" | "8" | "16" | "32" => Ok(Some(value.parse()?)),
        _ => anyhow::bail!("expected auto, 0, 8, 16 or 32"),
    }
}

pub(crate) fn configure(store: &mut Store, value: &str) -> Result<()> {
    parse(value)?;
    store.write(MINIMUM, value.as_bytes())
}

fn requested(store: &mut Store) -> Result<Option<i32>> {
    if !store.contains(MINIMUM)? {
        configure(store, "auto")?;
    }
    parse(std::str::from_utf8(store.read(MINIMUM)?)?)
}

pub fn policy(store: &mut Store) -> Result<Value> {
    Ok(requested(store)?.map_or(json!("auto"), Value::from))
}

fn probe(device: i32) -> Result<(String, i32)> {
    cuda_memory::select(device)?;
    let capability = cuda_memory::compute_capability(device)?;
    let mut weight = DeviceBuffer::<u8>::new(1024)?;
    let mut scale = DeviceBuffer::<u8>::new(1)?;
    let mut vector = DeviceBuffer::new(1024)?;
    let mut output = DeviceBuffer::new(1024)?;
    weight.upload(0, &[56; 1024])?;
    scale.upload(0, &[127])?;
    vector.upload(
        0,
        &(1..=32)
            .flat_map(|sample| [sample as f32; 32])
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
                32,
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
                .all(|(index, &value)| value == (32 * (1 + index / 32)) as f32),
            "Float8 projection failed on device {device}, batch {batch}, minimum {minimum}"
        );
        Ok(())
    };
    for batch in 1..=8 {
        verify(batch, 0)?;
    }
    if capability >= 80 {
        for batch in TILES {
            verify(batch, 8)?;
        }
    }
    Ok((cuda_memory::identity(device)?, capability))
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

#[derive(serde::Serialize, serde::Deserialize)]
struct Benchmark {
    devices: Vec<String>,
    trials: Vec<Trial>,
}

impl Benchmark {
    fn qualifies(&self, devices: &[String]) -> bool {
        self.devices == devices
            && self
                .trials
                .iter()
                .map(|trial| trial.batch)
                .eq([1, 4, 8, 9, 16, 24, 32])
            && self.trials.iter().all(|trial| {
                trial.token_differences == 0
                    && (trial.batch < 8 || (trial.speedup > 1.0 && trial.decode_speedup > 1.0))
            })
    }
}

pub fn record_benchmark(store: &mut Store, data: &[u8]) -> Result<()> {
    let benchmark: Benchmark = serde_json::from_slice(data)?;
    let _guard = store.lock("inference")?;
    let devices: Vec<String> = serde_json::from_slice(store.read(DEVICES)?)?;
    ensure!(
        benchmark.devices == devices && requested(store)? == Some(8),
        "benchmark must match the active devices and explicit batch 8 threshold"
    );
    store.write(BENCHMARK, &serde_json::to_vec(&benchmark)?)
}

fn select(minimum: Option<i32>, available: bool, qualified: bool) -> Result<i32> {
    let threshold = minimum.unwrap_or(if available && qualified { 8 } else { 0 });
    ensure!(
        threshold == 0 || available,
        "Float16 E8M7 tensor cores required on every participating device"
    );
    Ok(threshold)
}

fn publish(store: &mut Store, measured: Vec<(String, i32)>) -> Result<Vec<String>> {
    let mut identities = Vec::new();
    for (identity, capability) in measured {
        let device = format!("/device/cuda/{identity}");
        store.write(
            &format!("{device}/compute/capability"),
            &serde_json::to_vec(&capability)?,
        )?;
        store.write(&tiles(&identity, "float32/e8m23"), b"[1,2,3,4,5,6,7,8]")?;
        let verified: &[i32] = if capability >= 80 { &TILES } else { &[] };
        store.write(
            &tiles(&identity, "float16/e8m7"),
            &serde_json::to_vec(verified)?,
        )?;
        identities.push(identity);
    }
    store.write(DEVICES, &serde_json::to_vec(&identities)?)?;
    Ok(identities)
}

pub(crate) fn detect_current(store: &mut Store) -> Result<()> {
    let measurement = probe(cuda_memory::current_device()?)?;
    let _guard = store.lock("inference")?;
    publish(store, vec![measurement])?;
    Ok(())
}

pub(crate) fn bind(store: &mut Store, devices: &[i32]) -> Result<i32> {
    let measured = devices
        .iter()
        .copied()
        .map(probe)
        .collect::<Result<Vec<_>>>()?;
    cuda_memory::select(devices[0])?;
    let _guard = store.lock("inference")?;
    let identities = publish(store, measured)?;
    let mut available = true;
    for identity in &identities {
        let verified: Vec<i32> =
            serde_json::from_slice(store.read(&tiles(identity, "float16/e8m7"))?)?;
        available &= verified == TILES;
    }
    let qualified = store.contains(BENCHMARK)?
        && serde_json::from_slice::<Benchmark>(store.read(BENCHMARK)?)?.qualifies(&identities);
    let minimum = select(requested(store)?, available, qualified)?;
    store.write(
        &format!("{GRAPH}/tensor_core/qualified"),
        &serde_json::to_vec(&qualified)?,
    )?;
    let selected: Vec<i32> = TILES
        .into_iter()
        .filter(|&tile| minimum > 0 && tile >= minimum)
        .collect();
    store.write(&format!("{GRAPH}/accumulator"), br#""float32/e8m23""#)?;
    store.write(
        &format!("{GRAPH}/multiply/float16/e8m7"),
        &serde_json::to_vec(&selected)?,
    )?;
    store.write(
        &format!("{GRAPH}/multiply/float32/e8m23"),
        if minimum == 8 {
            b"[1,2,3,4,5,6,7]"
        } else {
            b"[1,2,3,4,5,6,7,8]"
        },
    )?;
    Ok(minimum)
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
    for identity in identities {
        collect(format!("/device/cuda/{identity}/compute/capability"))?;
        for format in ["float32/e8m23", "float16/e8m7"] {
            collect(tiles(&identity, format))?;
        }
    }
    if has_graph {
        for key in [
            "accumulator",
            "tensor_core/qualified",
            "multiply/float16/e8m7",
            "multiply/float32/e8m23",
        ] {
            collect(format!("{GRAPH}/{key}"))?;
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tensor_cores_require_all_devices() -> Result<()> {
        assert_eq!(select(None, true, false)?, 0);
        assert_eq!(select(None, true, true)?, 8);
        assert_eq!(select(None, false, true)?, 0);
        assert_eq!(select(Some(0), true, true)?, 0);
        for tile in TILES {
            assert_eq!(select(Some(tile), true, false)?, tile);
            assert!(select(Some(tile), false, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn projection_plan_survives_reopening() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        configure(&mut store, "0")?;
        assert_eq!(bind(&mut store, &[0])?, 0);
        assert!(configure(&mut store, "7").is_err());
        assert_eq!(policy(&mut store)?, 0);
        configure(&mut store, "auto")?;
        let active = bind(&mut store, &[0])?;
        let capability = cuda_memory::compute_capability(0)?;
        let identity = cuda_memory::identity(0)?;
        assert_eq!(active, 0);
        let mut benchmark = Benchmark {
            devices: vec![identity.clone()],
            trials: [1, 4, 8, 9, 16, 24, 32]
                .into_iter()
                .map(|batch| Trial {
                    batch,
                    token_differences: 0,
                    speedup: 1.1,
                    decode_speedup: 1.1,
                })
                .collect(),
        };
        assert!(!benchmark.qualifies(&["other".into()]));
        benchmark.trials[4].token_differences = 16;
        assert!(!benchmark.qualifies(&benchmark.devices));
        benchmark.trials[4].token_differences = 0;
        benchmark.trials[2].decode_speedup = 0.88;
        assert!(!benchmark.qualifies(&benchmark.devices));
        benchmark.trials[2].decode_speedup = 1.1;
        configure(&mut store, "8")?;
        record_benchmark(&mut store, &serde_json::to_vec(&benchmark)?)?;
        configure(&mut store, "auto")?;
        assert_eq!(
            bind(&mut store, &[0])?,
            if capability >= 80 { 8 } else { 0 }
        );
        drop(store);
        let mut reopened = Store::open(directory.path())?;
        let plan = snapshot(&mut reopened)?;
        assert_eq!(
            plan[format!("/device/cuda/{identity}/compute/capability")],
            capability
        );
        assert_eq!(
            plan[format!("{GRAPH}/multiply/float16/e8m7")],
            plan[tiles(&identity, "float16/e8m7")]
        );
        Ok(())
    }
}
