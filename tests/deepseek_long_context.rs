use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use inkstone::storage::{DeviceMapping, Store};
use std::{env, path::Path, process::Command};

const CONTEXT: usize = 1 << 20;
const WIDTH: usize = 512;
const HEADS: usize = 64;
const WINDOW: usize = 128;
const SELECTED: usize = 512;
const HISTORY: usize = 1 + WINDOW + SELECTED;
const SEGMENT: usize = 32768;
const SOURCES: [(usize, usize); 4] = [(2, 2), (8, 2), (14, 2), (20, 1)];
const DIRECTORY: &str = "INKSTONE_LONG_CONTEXT_TEST_DIRECTORY";

unsafe extern "C" {
    fn attend_shared(
        query: *const f32,
        history: *const u64,
        sink: *const f32,
        result: *mut f32,
        batch: i32,
    ) -> i32;
    fn cudaMemcpy(destination: *mut f32, source: *const f32, bytes: usize, direction: i32) -> i32;
}

fn key(layer: usize, segment: usize) -> String {
    format!("/sessions/long-context/cache/compressed/{layer}/{segment}")
}

fn signal(layer: usize, row: usize) -> f32 {
    let mixed = (row as u32 ^ ((layer as u32) << 20)).wrapping_mul(2654435761);
    (mixed >> 25) as f32 - 64.0
}

fn publish(store: &Store) -> Result<Vec<DeviceMapping>> {
    let mut segments = Vec::new();
    let mut rows = vec![0.; SEGMENT * WIDTH];
    for (layer, ratio) in SOURCES {
        for segment in 0..CONTEXT / ratio / SEGMENT {
            for (index, row) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                row.fill(signal(layer, segment * SEGMENT + index));
            }
            let mut allocation = DeviceMapping::allocate(rows.len())?;
            allocation.upload(0, &rows)?;
            allocation.publish(store, &key(layer, segment))?;
            segments.push(allocation);
        }
    }
    Ok(segments)
}

fn verify(store: &mut Store) -> Result<()> {
    let lengths = [513, 1025, 16385, 65537, CONTEXT - 1, CONTEXT];
    let batch = lengths.len();
    let mut query = DeviceMapping::allocate(batch * HEADS * WIDTH)?;
    let mut sink = DeviceMapping::allocate(HEADS)?;
    let mut history = DeviceMapping::allocate(batch * HISTORY * 2)?;
    let mut output = vec![0.; query.elements()];
    query.upload(0, &output)?;
    sink.upload(0, &[0.; HEADS])?;
    let result = DeviceMapping::allocate(output.len())?;
    let mut ring = DeviceMapping::allocate(batch * 256 * WIDTH)?;
    for (layer, ratio) in SOURCES {
        let segments = (0..CONTEXT / ratio / SEGMENT)
            .map(|segment| {
                store
                    .open_device(&key(layer, segment), SEGMENT * WIDTH)?
                    .context("missing compressed segment")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut records = vec![[0u64; HISTORY]; batch];
        let mut expected = Vec::new();
        for (sample, &length) in lengths.iter().enumerate() {
            let count = length / ratio;
            let selected = count.min(SELECTED);
            let record = &mut records[sample];
            record[0] = (WINDOW + selected) as u64;
            let mut total = 0.;
            for (slot, position) in (length - WINDOW..length).enumerate() {
                let offset = (sample * 256 + position % 256) * WIDTH;
                let value = signal(layer + 40, position);
                ring.upload(offset, &[value; WIDTH])?;
                record[slot + 1] = ring.address().wrapping_add(offset) as u64;
                total += value;
            }
            for slot in 0..selected {
                let row = slot * (count - 1) / (selected - 1);
                let page = &segments[row / SEGMENT];
                record[WINDOW + slot + 1] =
                    page.address().wrapping_add((row % SEGMENT) * WIDTH) as u64;
                total += signal(layer, row);
            }
            expected.push(Float16E8M7::from_f32(total / (WINDOW + selected + 1) as f32).to_f32());
        }
        history.upload_bytes(0, bytemuck::cast_slice(records.as_flattened()))?;
        ensure!(
            unsafe {
                attend_shared(
                    query.address(),
                    history.address().cast(),
                    sink.address(),
                    result.address(),
                    batch.try_into()?,
                )
            } == 0,
            "attention launch failed"
        );
        ensure!(
            unsafe { cudaMemcpy(output.as_mut_ptr(), result.address(), result.bytes(), 2) } == 0,
            "attention download failed"
        );
        for (sample, row) in output.as_chunks::<{ HEADS * WIDTH }>().0.iter().enumerate() {
            ensure!(
                row.iter().all(|&value| value == expected[sample]),
                "incorrect attention at layer {layer}, length {}",
                lengths[sample]
            );
        }
        println!("source={layer} lengths={lengths:?} matched");
    }
    Ok(())
}

#[test]
#[ignore = "requires 6 GiB free CUDA memory"]
fn million_token_page_addresses_across_processes() -> Result<()> {
    if let Some(directory) = env::var_os(DIRECTORY) {
        return verify(&mut Store::open(Path::new(&directory))?);
    }
    let directory = tempfile::tempdir()?;
    let store = Store::open(directory.path())?;
    let segments = publish(&store)?;
    let bytes = segments.iter().map(DeviceMapping::bytes).sum::<usize>();
    assert_eq!(bytes, 5usize << 30);
    println!("segments={} bytes={bytes}", segments.len());
    let status = Command::new(env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            "million_token_page_addresses_across_processes",
            "--nocapture",
        ])
        .env(DIRECTORY, directory.path())
        .status()?;
    ensure!(status.success(), "reader exited with {status}");
    Ok(())
}
