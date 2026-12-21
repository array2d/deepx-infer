use super::*;
use crate::{
    nn::modules::transformer::deepseek::{
        cache_attention_input,
        index::{SELECTED_ROWS, reference::encode_key},
        select_index_history,
    },
    rwkernel::{append_projected_attention, attend_shared},
    storage::{
        cuda_graph::KernelChain,
        cuda_memory::check,
        session::{Session, fork, release},
    },
};
use half::bf16 as Float16E8M7;
use std::{env, path::Path, process::Command};

const CONTEXT: usize = SEGMENT_ROWS * SEGMENTS;
const HEADS: usize = 64;
const REQUESTS: usize = 8;
const DIRECTORY: &str = "DEEPX_INFER_LONG_CONTEXT_TEST_DIRECTORY";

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

fn fill(session: &mut Session, start: usize, end: usize) -> Result<()> {
    let indexed = session.indexed.as_mut().unwrap();
    for (source, layer) in SOURCES.into_iter().enumerate() {
        let mut first = start / ratio(source);
        let length = end / ratio(source);
        while first < length {
            let offset = first % SEGMENT_ROWS;
            let stop = length.min(first + SEGMENT_ROWS - offset);
            let segment = &mut indexed.sources[source][first / SEGMENT_ROWS];
            let mut values = vec![0u16; (stop - first) * WIDTH];
            for (row, value) in (first..stop).zip(values.as_chunks_mut::<WIDTH>().0) {
                value.fill(Float16E8M7::from_f32(signal(layer, row)).to_bits());
            }
            let keys: Vec<_> = (first..stop)
                .map(|row| encode_key(&expand(features(layer, row))))
                .collect();
            segment
                .compressed
                .upload_bytes(offset * COMPRESSED_ROW_BYTES, bytemuck::cast_slice(&values))?;
            segment
                .index
                .upload_bytes(offset * KEY_BYTES, keys.as_flattened())?;
            first = stop;
        }
    }
    Ok(())
}

fn window_value(request: usize, position: usize) -> f32 {
    let page = position % WINDOW / PAGE_ROWS;
    let boundary = request * (PAGE_ROWS / REQUESTS) + 4 * page;
    1. - 2. * u8::from(position % PAGE_ROWS < boundary) as f32
}

fn verify(sessions: &mut [Session]) -> Result<()> {
    let batch = sessions.len();
    let mut chain = KernelChain {
        graph: std::ptr::null_mut(),
        previous: std::ptr::null_mut(),
    };
    let mut addresses = Vec::with_capacity(batch);
    for (request, session) in sessions.iter_mut().enumerate() {
        addresses.push([session.attention_table(CONTEXT, &[])?, 0]);
        fill(session, CONTEXT - 1, CONTEXT)?;
        for (page, mapping) in session.history.pages.iter_mut().enumerate() {
            let values: Vec<_> = (0..LAYERS * PAGE_ROWS)
                .flat_map(|row| {
                    [Float16E8M7::from_f32(window_value(
                        request,
                        page * PAGE_ROWS + row % PAGE_ROWS,
                    ))
                    .to_bits(); WIDTH]
                })
                .collect();
            mapping.upload_bytes(0, bytemuck::cast_slice(&values))?;
        }
    }
    let mut records = DeviceBuffer::new(batch * 2)?;
    let mut query = DeviceBuffer::new(batch * 32 * 128)?;
    let mut weights = DeviceBuffer::new(batch * 32)?;
    let scores = DeviceBuffer::new(batch * CONTEXT / 8)?;
    let candidates = DeviceBuffer::new(batch * 2048)?;
    let selected = DeviceBuffer::new(batch * SELECTED_ROWS)?;
    let mut zero = DeviceBuffer::new(batch * HEADS * WIDTH)?;
    zero.upload(0, &vec![0.; zero.size])?;
    let mut gain = DeviceBuffer::new(WIDTH)?;
    gain.upload(0, &[1.; WIDTH])?;
    let mut rotations = DeviceBuffer::new(CONTEXT * 64)?;
    let mut keys = DeviceBuffer::new(batch * WIDTH)?;
    let history = DeviceBuffer::new(batch * (1 + PAGE_ROWS + SELECTED_ROWS))?;
    let elements = batch * HEADS * WIDTH;
    let result = DeviceBuffer::new(2 * elements)?;
    for length in [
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
        32767,
        32768,
        32769,
        65535,
        65536,
        65537,
        131072,
        262144,
        524288,
        CONTEXT - 1,
        CONTEXT,
    ] {
        let mut values = Vec::with_capacity(batch * WIDTH);
        for (request, address) in addresses.iter_mut().enumerate() {
            address[1] = (length - 1) as u64;
            values.extend([window_value(request, length - 1); WIDTH]);
        }
        records.upload(0, addresses.as_flattened())?;
        keys.upload(0, &values)?;
        rotations.upload((length - 1) * 64, &[0., 1.].repeat(32))?;
        for (source, base) in SOURCES.into_iter().enumerate() {
            let visible = length / ratio(source);
            let mut eligible: Vec<_> = (0..visible).collect();
            for layer in (base..=if base == 20 { 36 } else { base }).step_by(4) {
                let heads: [_; 32] = std::array::from_fn(|head| features(layer + 1, head));
                let gains: [_; 32] = std::array::from_fn(|head| (head % 7) as f32 - 2.);
                query.upload(0, &heads.map(expand).as_flattened().repeat(batch))?;
                weights.upload(0, &gains.repeat(batch))?;
                unsafe {
                    check(select_index_history(
                        records.address,
                        query.address,
                        weights.address,
                        scores.address,
                        candidates.address,
                        selected.address,
                        batch as i32,
                        ratio(source) as i32,
                        source as i32,
                        (base == layer).into(),
                        length as i32,
                    ))?;
                    check(cache_attention_input(
                        records.address,
                        keys.address,
                        gain.address,
                        rotations.address,
                        zero.address,
                        history.address,
                        selected.address,
                        batch as i32,
                        layer as i32,
                        ratio(source) as i32,
                        (LAYERS + source) as i32,
                        0,
                    ))?;
                    check(attend_shared(
                        zero.address,
                        history.address,
                        zero.address,
                        result.address,
                        batch as i32,
                    ))?;
                    check(append_projected_attention(
                        &mut chain,
                        zero.address,
                        history.address,
                        zero.address,
                        rotations.address,
                        records.address,
                        result.address.add(elements),
                        batch as i32,
                        HEADS as i32,
                        batch as i32,
                        1,
                    ))?;
                }
                let reference: Vec<_> = eligible
                    .iter()
                    .map(|&row| {
                        let key = features(base, row);
                        let mut score = 0.;
                        for (head, gain) in heads.iter().zip(gains) {
                            let product: f32 = head.iter().zip(key).map(|(a, b)| a * b).sum();
                            score += product.max(0.) * gain;
                        }
                        Float16E8M7::from_f32(score).to_f32() as i32
                    })
                    .collect();
                let rows: Vec<_> = rank(reference.iter().copied(), SELECTED_ROWS)
                    .into_iter()
                    .map(|slot| eligible[slot])
                    .collect();
                if visible > SELECTED_ROWS {
                    assert!(
                        selected
                            .download(selected.size)?
                            .as_chunks::<SELECTED_ROWS>()
                            .0
                            .iter()
                            .all(|choices| choices
                                .iter()
                                .map(|&row| row as usize)
                                .eq(rows.iter().copied())),
                        "selection at layer {layer} length {length}"
                    );
                }
                let compressed = rows.iter().map(|&row| signal(base, row)).sum::<f32>();
                let output = result.download(result.size)?;
                let (raw, projected) = output.split_at(elements);
                for (request, values) in raw.as_chunks::<{ HEADS * WIDTH }>().0.iter().enumerate() {
                    let window: f32 = (length - PAGE_ROWS..length)
                        .map(|row| window_value(request, row))
                        .sum();
                    let expected = Float16E8M7::from_f32(
                        (window + compressed) / (PAGE_ROWS + rows.len() + 1) as f32,
                    )
                    .to_f32();
                    assert!(
                        values.iter().all(|&value| value == expected),
                        "attention at layer {layer} length {length} request {request}"
                    );
                    let scale = (expected.abs().max(0.0001) / 448.).log2().ceil().exp2();
                    let step = (expected.abs() / scale).log2().floor().max(-6.).exp2() * scale / 8.;
                    let quantized = (expected / step).round_ties_even() * step;
                    let start = request * HEADS * WIDTH;
                    assert!(
                        projected[start..start + HEADS * WIDTH]
                            .iter()
                            .all(|&value| value == quantized),
                        "projected attention at layer {layer} length {length} request {request}"
                    );
                }
                if layer == 20 && visible > 16384 {
                    let last = (visible - 1) / 8;
                    let mut blocks = rank(
                        reference[..last * 8]
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|values| *values.iter().max().unwrap()),
                        2047,
                    );
                    blocks.push(last);
                    eligible = blocks
                        .into_iter()
                        .flat_map(|block| block * 8..visible.min(block * 8 + 8))
                        .collect();
                }
            }
        }
        println!("indexed attention length={length} layers=8 matched batch={batch}");
    }
    Ok(())
}

#[test]
#[ignore = "requires nine GiB each of free device memory and KVSpace storage"]
fn million_token_page_addresses_across_processes() -> Result<()> {
    let tokens = vec![3; CONTEXT];
    if let Some(directory) = env::var_os(DIRECTORY) {
        let mut store = Store::open(Path::new(&directory))?;
        let mut readers = Vec::with_capacity(REQUESTS);
        let mut names = vec!["million".to_string()];
        for index in 1..REQUESTS {
            let name = format!("branch-{index}");
            fork(&mut store, "million", &name)?;
            names.push(name);
        }
        for name in &names {
            let reader = Session::start(
                &mut store,
                name,
                &tokens,
                CONTEXT,
                Layout::DEEPSEEK_INDEXED,
                true,
            )?;
            assert_eq!(reader.position(), CONTEXT - 1);
            assert_eq!(reader.activity.device_page_hits, 152);
            readers.push(reader);
        }
        assert_eq!(store.prefix_mappings.len(), 152);
        assert!(
            store
                .prefix_mappings
                .values()
                .all(|mapping| mapping.strong_count() == REQUESTS)
        );
        let reader = &readers[0];
        let mut paired = [0.; PAIRED_WIDTH];
        reader
            .paired
            .as_ref()
            .unwrap()
            .0
            .download_into(62 * PAIRED_WIDTH, &mut paired)?;
        assert_eq!(paired, [1.; PAIRED_WIDTH]);
        for (_, start, count) in window(reader.position()) {
            let restored = download_layers(
                &reader.history.pages[start / PAGE_ROWS],
                WIDTH,
                start % PAGE_ROWS,
                count,
                LAYERS,
            )?;
            assert!(
                restored
                    .iter()
                    .all(|&value| value == Float16E8M7::from_f32(7.).to_bits())
            );
        }
        println!(
            "reopened position={} mappings={}",
            reader.position(),
            reader.activity.device_page_hits
        );
        verify(&mut readers)?;
        let mut reader = readers.remove(0);
        reader.advance_device(&[3]);
        assert_eq!(reader.commit(&mut store)?.published_pages, 1);
        drop(readers);
        for name in &names[1..] {
            release(&mut store, name)?;
        }
        assert!(
            store
                .prefix_mappings
                .values()
                .all(|mapping| mapping.strong_count() == 0)
        );
        return Ok(());
    }
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut writer = Session::start(
        &mut store,
        "million",
        &tokens,
        CONTEXT,
        Layout::DEEPSEEK_INDEXED,
        false,
    )?;
    writer.advance_device(&tokens[..CONTEXT - 2]);
    writer.attention_table(CONTEXT - 1, &[])?;
    fill(&mut writer, 0, CONTEXT - 1)?;
    writer.advance_device(&[3]);
    for mapping in &mut writer.history.pages {
        mapping.upload_bytes(
            0,
            bytemuck::cast_slice(&vec![
                Float16E8M7::from_f32(7.).to_bits();
                PAGE_ROWS * WIDTH * LAYERS
            ]),
        )?;
    }
    writer
        .paired
        .as_mut()
        .unwrap()
        .0
        .upload(62 * PAIRED_WIDTH, &[1.; PAIRED_WIDTH])?;
    assert_eq!(writer.commit(&mut store)?.published_pages, 31);
    let status = Command::new(env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            std::thread::current().name().unwrap(),
            "--nocapture",
        ])
        .env(DIRECTORY, directory.path())
        .status()?;
    ensure!(status.success(), "reader exited with {status}");
    assert_eq!(
        store.read("/sessions/million/cache/tokens")?.len(),
        CONTEXT * 4
    );
    release(&mut store, "million")?;
    assert!(!store.has_children("/prefixes/")?);
    Ok(())
}

#[test]
fn latest_partial_block_is_reranked_without_future_rows() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut session = Session::start(
        &mut store,
        "cutoff",
        &[3],
        16386,
        Layout::DEEPSEEK_INDEXED,
        false,
    )?;
    session.advance_device(&[3; 16384]);
    let table = session.attention_table(16386, &[])?;
    let packed = |value| encode_key(&expand([value, 0., 0., 0.]));
    let mut data = vec![packed(1.); 16386];
    data[16384] = packed(-2.);
    data[16385] = packed(-16.);
    session.indexed.as_mut().unwrap().sources[3][0]
        .index
        .upload_bytes(0, data.as_flattened())?;
    let mut records = DeviceBuffer::new(2)?;
    records.upload(0, &[table, 16384])?;
    let mut query = DeviceBuffer::new(32 * 128)?;
    let mut weights = DeviceBuffer::new(32)?;
    weights.upload(0, &[1.; 32])?;
    let scores = DeviceBuffer::new(CONTEXT / 8)?;
    let candidates = DeviceBuffer::new(2048)?;
    let selected = DeviceBuffer::new(SELECTED_ROWS)?;
    for (first, direction, last) in [(true, 1., 511), (false, -1., 16384)] {
        query.upload(0, &[direction; 32 * 128])?;
        check(unsafe {
            select_index_history(
                records.address,
                query.address,
                weights.address,
                scores.address,
                candidates.address,
                selected.address,
                1,
                1,
                3,
                first.into(),
                16386,
            )
        })?;
        assert!(
            selected
                .download(SELECTED_ROWS)?
                .into_iter()
                .eq((0..511).chain([last]))
        );
    }
    Ok(())
}
