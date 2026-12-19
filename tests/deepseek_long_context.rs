use anyhow::{Context, Result, ensure};
use half::bf16 as Float16E8M7;
use inkstone::{
    nn::modules::transformer::deepseek::index::{
        Index, KEY_BYTES, Query, SEGMENT_ROWS as SEGMENT, SELECTED_ROWS as SELECTED, encode_key,
    },
    storage::{DeviceMapping, Store},
};
use std::{env, path::Path, process::Command};

const CONTEXT: usize = 1 << 20;
const WIDTH: usize = 512;
const HEADS: usize = 64;
const WINDOW: usize = 128;
const HISTORY: usize = 1 + WINDOW + SELECTED;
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

fn key(kind: &str, layer: usize, segment: usize) -> String {
    format!("/sessions/long-context/cache/{kind}/{layer}/{segment}")
}

fn signal(layer: usize, row: usize) -> f32 {
    let mixed = (row as u32 ^ ((layer as u32) << 20)).wrapping_mul(2654435761);
    (mixed >> 25) as f32 - 64.0
}

fn features(layer: usize, row: usize) -> [f32; 4] {
    let bits = (row as u32 ^ ((layer as u32) << 20)).wrapping_mul(2246822519);
    let values = [
        -16., -12., -8., -6., -4., -3., -2., -1., 1., 2., 3., 4., 6., 8., 12., 16.,
    ];
    std::array::from_fn(|index| values[((bits >> (index * 8)) & 15) as usize])
}

fn expand(values: [f32; 4]) -> [f32; 128] {
    let mut row = [0.; 128];
    for (channel, value) in [3, 32, 89, 126].into_iter().zip(values) {
        row[channel] = value;
    }
    row
}

fn query(layer: usize) -> (Query, impl Fn([f32; 4]) -> i32) {
    let heads: [_; 32] = std::array::from_fn(|head| features(layer + 1, head));
    let weights = std::array::from_fn(|head| (head % 7) as f32 - 2.);
    let reference = move |key: [f32; 4]| {
        let mut score = 0.;
        for (head, weight) in heads.iter().zip(weights) {
            let product: f32 = head.iter().zip(key).map(|(a, b)| a * b).sum();
            score += product.max(0.) * weight;
        }
        Float16E8M7::from_f32(score).to_f32() as i32
    };
    (Query::new(heads.map(expand), weights), reference)
}

fn rank(scores: impl Iterator<Item = i32>, limit: usize) -> Vec<usize> {
    let mut pairs: Vec<_> = scores
        .enumerate()
        .map(|(index, score)| (-score, index))
        .collect();
    pairs.sort_unstable();
    let mut selected: Vec<_> = pairs.into_iter().take(limit).map(|(_, row)| row).collect();
    selected.sort_unstable();
    selected
}

fn search(index: &mut Index, source: usize, count: usize) -> Result<Vec<Vec<usize>>> {
    let (input, score) = query(source);
    let scores: Vec<_> = (0..count).map(|row| score(features(source, row))).collect();
    let expected = rank(scores.iter().copied(), 512);
    if source != 20 {
        let rows = index.select(count, &input)?;
        ensure!(
            rows == expected,
            "wrong selection at source {source}, count {count}"
        );
        return Ok(vec![rows]);
    }
    let (rows, mut candidates) = index.shortlist(count, &input)?;
    ensure!(
        rows == expected,
        "wrong selection at source 20, count {count}"
    );
    let mut selections = vec![rows];
    let last = (count - 1) / 8;
    let mut blocks = rank(
        scores[..last * 8]
            .chunks(8)
            .map(|block| *block.iter().max().unwrap()),
        2047,
    );
    blocks.push(last);
    let eligible: Vec<_> = blocks
        .into_iter()
        .flat_map(|block| block * 8..count.min(block * 8 + 8))
        .collect();
    for layer in [24, 28, 32, 36] {
        let (input, score) = query(layer);
        let expected = rank(
            eligible.iter().map(|&row| score(features(source, row))),
            512,
        );
        let rows = candidates.select(&input)?;
        ensure!(
            rows.iter()
                .copied()
                .eq(expected.iter().map(|&slot| eligible[slot])),
            "wrong candidate selection at layer {layer}, count {count}"
        );
        selections.push(rows);
    }
    Ok(selections)
}

fn publish(store: &Store) -> Result<Vec<DeviceMapping>> {
    let mut segments = Vec::new();
    let mut rows = vec![0.; SEGMENT * WIDTH];
    let mut keys = vec![[0u8; KEY_BYTES]; SEGMENT];
    for (layer, ratio) in SOURCES {
        for segment in 0..CONTEXT / ratio / SEGMENT {
            for (index, row) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let position = segment * SEGMENT + index;
                row.fill(signal(layer, position));
                keys[index] = encode_key(&expand(features(layer, position)));
            }
            let mut allocation = DeviceMapping::allocate(rows.len())?;
            allocation.upload(0, &rows)?;
            allocation.publish(store, &key("compressed", layer, segment))?;
            segments.push(allocation);
            let mut allocation = DeviceMapping::allocate_bytes(SEGMENT * KEY_BYTES)?;
            allocation.upload_bytes(0, keys.as_flattened())?;
            allocation.publish(store, &key("index", layer, segment))?;
            segments.push(allocation);
        }
    }
    Ok(segments)
}

fn verify(store: &mut Store) -> Result<()> {
    let lengths = [
        511,
        512,
        513,
        1023,
        1024,
        1025,
        1026,
        4097,
        8194,
        16383,
        16384,
        16385,
        32769,
        65537,
        CONTEXT - 1,
        CONTEXT,
    ];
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
                    .open_device(&key("compressed", layer, segment), SEGMENT * WIDTH)?
                    .context("missing compressed segment")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut index = Index::new(
            (0..segments.len())
                .map(|segment| {
                    store
                        .open_device_bytes(&key("index", layer, segment), SEGMENT * KEY_BYTES)?
                        .context("missing index segment")
                })
                .collect::<Result<Vec<_>>>()?,
        )?;
        let rows = lengths
            .iter()
            .map(|length| search(&mut index, layer, length / ratio))
            .collect::<Result<Vec<_>>>()?;
        let source = layer;
        for (selection, _) in rows[0].iter().enumerate() {
            let layer = source + selection * 4;
            let mut records = vec![[0u64; HISTORY]; batch];
            let mut expected = Vec::new();
            for (sample, &length) in lengths.iter().enumerate() {
                let selected = &rows[sample][selection];
                let record = &mut records[sample];
                record[0] = (WINDOW + selected.len()) as u64;
                let mut total = 0.;
                for (slot, position) in (length - WINDOW..length).enumerate() {
                    let offset = (sample * 256 + position % 256) * WIDTH;
                    let value = signal(layer + 40, position);
                    ring.upload(offset, &[value; WIDTH])?;
                    record[slot + 1] = ring.address().wrapping_add(offset) as u64;
                    total += value;
                }
                for (slot, &row) in selected.iter().enumerate() {
                    let page = &segments[row / SEGMENT];
                    record[WINDOW + slot + 1] =
                        page.address().wrapping_add((row % SEGMENT) * WIDTH) as u64;
                    total += signal(source, row);
                }
                expected.push(
                    Float16E8M7::from_f32(total / (WINDOW + selected.len() + 1) as f32).to_f32(),
                );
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
                unsafe { cudaMemcpy(output.as_mut_ptr(), result.address(), result.bytes(), 2) }
                    == 0,
                "attention download failed"
            );
            for (sample, row) in output.as_chunks::<{ HEADS * WIDTH }>().0.iter().enumerate() {
                ensure!(
                    row.iter().all(|&value| value == expected[sample]),
                    "incorrect attention at layer {layer}, length {}",
                    lengths[sample]
                );
            }
            println!("source={source} layer={layer} lengths={lengths:?} matched");
        }
    }
    Ok(())
}

#[test]
fn exact_ties_and_causal_cutoffs() -> Result<()> {
    let packed = |value| {
        let mut key = [0.; 128];
        key[0] = value;
        encode_key(&key)
    };
    let mut data = vec![packed(1.); SEGMENT];
    data[4096] = packed(4.);
    data[4097] = packed(6.);
    data[16384] = packed(-2.);
    data[16385] = packed(-16.);
    let mut segment = DeviceMapping::allocate_bytes(data.len() * KEY_BYTES)?;
    segment.upload_bytes(0, data.as_flattened())?;
    let mut index = Index::new(vec![segment])?;
    let positive = Query::new([[1.; 128]; 32], [1.; 32]);
    let negative = Query::new([[-1.; 128]; 32], [1.; 32]);
    assert!(index.select(0, &positive)?.is_empty());
    for visible in [511, 512, 513, 4095, 4096] {
        assert!(
            index
                .select(visible, &positive)?
                .into_iter()
                .eq(0..visible.min(512))
        );
    }
    for visible in [4097, 4098, 16384, 16385] {
        let selected = index.select(visible, &positive)?;
        let end = visible.min(4098);
        assert!(
            selected
                .into_iter()
                .eq((0..(512 + 4096 - end)).chain(4096..end))
        );
    }
    let (_, mut candidates) = index.shortlist(16385, &positive)?;
    assert!(
        candidates
            .select(&negative)?
            .into_iter()
            .eq((0..511).chain([16384]))
    );
    assert!(index.select(SEGMENT + 1, &positive).is_err());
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
    assert_eq!(segments.len(), 160);
    assert_eq!(bytes, (5usize << 30) + (170 << 20));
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
