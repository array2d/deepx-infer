use super::*;
use crate::{
    nn::modules::transformer::deepseek::{
        IndexSearch, cache_attention_input,
        index::{CONTEXT_TOKENS as CONTEXT, SCORE_ROWS, SELECTED_ROWS, reference::encode_key},
        select_index_history,
    },
    rwkernel::{append_history_attention, attend_shared},
    storage::{
        cuda_graph::{Graph, KernelChain},
        cuda_memory::check,
        session::{Session, fork, release},
    },
};
use half::bf16 as Float16E8M7;
use std::{env, path::Path, process::Command};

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

fn history_devices() -> Result<Vec<i32>> {
    match cuda_memory::device_count()? {
        1 => {
            cuda_memory::select(0)?;
            Ok(vec![0])
        }
        8 => Ok(cuda_memory::eight_peer_devices()?.to_vec()),
        _ => anyhow::bail!("expected one or eight devices"),
    }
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
            cuda_memory::on_device(segment.compressed.device(), || {
                segment
                    .compressed
                    .upload_bytes(offset * COMPRESSED_ROW_BYTES, bytemuck::cast_slice(&values))
            })?;
            cuda_memory::on_device(segment.index.device(), || {
                segment
                    .index
                    .upload_bytes(offset * KEY_BYTES, keys.as_flattened())
            })?;
            first = stop;
        }
    }
    Ok(())
}

fn window_value(request: usize, position: usize) -> f32 {
    let page = position / PAGE_ROWS % 2;
    let boundary = request * (PAGE_ROWS / REQUESTS) + 4 * page;
    1. - 2. * u8::from(position % PAGE_ROWS < boundary) as f32
}

fn verify(sessions: &mut [Session], peers: &[i32]) -> Result<()> {
    let batch = sessions.len();
    let mut chain = KernelChain {
        graph: std::ptr::null_mut(),
        previous: std::ptr::null_mut(),
    };
    let mut addresses = Vec::with_capacity(batch);
    for (request, session) in sessions.iter_mut().enumerate() {
        addresses.push([session.attention_table(CONTEXT, peers)?, 0]);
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
    let scores = DeviceBuffer::new(batch * SCORE_ROWS)?;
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
        655_359,
        655_360,
        655_361,
        1_000_000,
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
                let search = IndexSearch {
                    records: records.address,
                    queries: &query,
                    weights: &weights,
                    scores: &scores,
                    candidates: &candidates,
                    selected: &selected,
                    batch: batch as i32,
                    ratio: ratio(source) as i32,
                    source: source as i32,
                    extent: length,
                };
                let devices = sessions[0].indexed.as_ref().unwrap().devices;
                let graph =
                    Graph::define(|recording| search.select(recording, devices, base == layer))?;
                graph.launch()?;
                unsafe {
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
                    check(append_history_attention(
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
                        8,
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
#[ignore = "requires a CUDA device"]
fn prefill_pair_projection_matches_across_page_boundaries() -> Result<()> {
    use crate::nn::modules::transformer::deepseek::experts::WIDTH as CHANNELS;
    use crate::rwkernel::{KernelPlan, normalize_compressed_projection, project_pair};
    KernelPlan::bind("deepseek_v41", 0)?;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    const LENGTH: usize = 3 * PAGE_ROWS + 18;
    let upload = |values: Vec<f32>| -> Result<DeviceBuffer> {
        let mut buffer = DeviceBuffer::new(values.len())?;
        buffer.upload(0, &values)?;
        Ok(buffer)
    };
    let inputs = upload((0..LENGTH * CHANNELS).map(|i| signal(1, i) / 64.).collect())?;
    let weights = upload((0..WIDTH * CHANNELS).map(|i| signal(2, i) / 64.).collect())?;
    let gates = upload(
        (0..WIDTH * CHANNELS)
            .map(|i| signal(3, i) / 4096.)
            .collect(),
    )?;
    let gain = upload(vec![1.; WIDTH])?;
    let output = DeviceBuffer::<f32>::new(LENGTH * WIDTH)?;
    let mut pairs = DeviceBuffer::new(LENGTH)?;
    let mut records = DeviceBuffer::new(2 * LENGTH)?;
    let mut reference = None;
    for chunk in [1, 32, 64, PAGE_ROWS] {
        let mut session = Session::start(
            &mut store,
            "projection",
            &[3],
            LENGTH,
            Layout::DEEPSEEK_INDEXED,
            false,
        )?;
        while session.position() < LENGTH {
            let start = session.position();
            let count = (LENGTH - start).min(if start == 0 { 1 } else { chunk });
            let end = start + count;
            let table = session.attention_table(end, &[])?;
            pairs.upload(
                0,
                &(start..end)
                    .map(|i| session.pair_address(i))
                    .collect::<Vec<_>>(),
            )?;
            records.upload(
                0,
                &(start..end)
                    .flat_map(|i| [table, i as u64])
                    .collect::<Vec<_>>(),
            )?;
            unsafe {
                check(project_pair(
                    inputs.address.add(start * CHANNELS),
                    weights.address,
                    gates.address,
                    pairs.address,
                    records.address,
                    count as i32,
                    2,
                ))?;
                check(normalize_compressed_projection(
                    pairs.address,
                    records.address,
                    gain.address,
                    output.address.add(start * WIDTH),
                    count as i32,
                    2,
                ))?;
            }
            session.advance_device(&[3; PAGE_ROWS][..count]);
        }
        let values = output.download(output.size)?;
        assert!(values.iter().all(|v| v.is_finite()));
        assert_ne!(values[WIDTH..2 * WIDTH], values[3 * WIDTH..4 * WIDTH]);
        let bits = bytemuck::cast_slice::<_, u32>(&values);
        assert!(
            bits == reference.get_or_insert_with(|| bits.to_vec()),
            "chunk {chunk}"
        );
        println!("prefill paired projections matched rows={LENGTH} chunk={chunk}");
    }
    Ok(())
}

#[test]
#[ignore = "requires nine GiB each of free device memory and KVSpace storage"]
fn million_token_page_addresses_across_processes() -> Result<()> {
    verify_processes(&[0])
}

#[test]
#[ignore = "requires eight CUDA devices with peer access and isolated storage"]
fn distributed_history_across_processes() -> Result<()> {
    let devices = cuda_memory::eight_peer_devices()?;
    verify_processes(&devices)
}

fn verify_segment_writes(session: &Session, table: u64, tested: &mut [bool]) -> Result<()> {
    let mut records = DeviceBuffer::new(2)?;
    let mut values = DeviceBuffer::new(WIDTH)?;
    values.upload(0, &[6.; WIDTH])?;
    let mut gain = DeviceBuffer::new(WIDTH)?;
    gain.upload(0, &[1.; WIDTH])?;
    let indexed = session.indexed.as_ref().unwrap();
    let devices = indexed.devices.ranks();
    let mut rotations =
        DeviceBuffer::new(indexed.capacity.min(devices.len() * 2 * SEGMENT_ROWS + 2) * 64)?;
    let mut selected = DeviceBuffer::new(SELECTED_ROWS)?;
    selected.upload(0, &[0; SELECTED_ROWS])?;
    let history = DeviceBuffer::new(1 + PAGE_ROWS + SELECTED_ROWS)?;
    for (source, layer) in SOURCES.into_iter().enumerate() {
        for number in 0..indexed.sources[source].len().min(devices.len() * 2) {
            let rank = indexed.devices.owner(indexed.capacity, source, number);
            if number != 0 && (source != 3 || tested[rank]) {
                continue;
            }
            tested[rank] = true;
            let position = (number * SEGMENT_ROWS + 1) * ratio(source) - 1;
            rotations.upload((position + 1 - ratio(source)) * 64, &[0., 1.].repeat(64))?;
            records.upload(0, &[table, position as u64])?;
            unsafe {
                check(crate::rwkernel::store_index_keys(
                    values.address,
                    gain.address,
                    rotations.address,
                    records.address,
                    1,
                    source as i32,
                ))?;
                check(cache_attention_input(
                    records.address,
                    values.address,
                    gain.address,
                    rotations.address,
                    values.address,
                    history.address,
                    selected.address,
                    1,
                    layer as i32,
                    ratio(source) as i32,
                    (LAYERS + source) as i32,
                    1,
                ))?;
            }
            cuda_memory::synchronize()?;
            let segment = &indexed.sources[source][number];
            cuda_memory::on_device(devices[rank], || {
                let mut key = [0; KEY_BYTES];
                download_bytes(&segment.index, &mut key)?;
                assert_eq!(key, encode_key(&[1.; 128]));
                Ok(())
            })?;
            cuda_memory::on_device(segment.compressed.device(), || {
                let mut row = [0u16; WIDTH];
                download_bytes(&segment.compressed, bytemuck::cast_slice_mut(&mut row))?;
                assert_eq!(row, [Float16E8M7::from_f32(6.).to_bits(); WIDTH]);
                Ok(())
            })?;
            for &device in &devices[1..] {
                cuda_memory::on_device(device, || {
                    let mut history = DeviceBuffer::new(1 + PAGE_ROWS + SELECTED_ROWS)?;
                    history.upload(0, &[1, segment.compressed.address() as u64])?;
                    let mut query = DeviceBuffer::new(HEADS * WIDTH)?;
                    query.upload(0, &vec![0.; query.size])?;
                    let output = DeviceBuffer::new(query.size)?;
                    check(unsafe {
                        attend_shared(
                            query.address,
                            history.address,
                            query.address,
                            output.address,
                            1,
                        )
                    })?;
                    assert!(
                        output
                            .download(output.size)?
                            .iter()
                            .all(|&value| value == 3.)
                    );
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires eight CUDA devices with peer access and isolated storage"]
fn eight_devices_match_replicated_history() -> Result<()> {
    let devices = cuda_memory::eight_peer_devices()?;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let capacity = SEGMENT_ROWS * 2 + 2;
    let mut placement = CacheDevices::new(&devices);
    placement.replicated_history_maximum = capacity;
    let layout = Layout::indexed_on(placement).for_request(1);
    let mut sessions = [
        Session::start(
            &mut store,
            "replicated",
            &[],
            capacity,
            layout.for_temporary_request(capacity),
            false,
        )?,
        Session::start(&mut store, "segmented", &[], capacity, layout, false)?,
    ];
    let position = capacity - 1;
    let mut tables = [0; 2];
    for (session, table) in sessions.iter_mut().zip(&mut tables) {
        session.advance_device(&vec![1; position]);
        *table = session.attention_table(capacity, &devices[1..])?;
    }
    let stride = 1 + PAGE_ROWS + SELECTED_ROWS;
    let mut records = DeviceBuffer::new(4)?;
    let mut gain = DeviceBuffer::new(WIDTH)?;
    let mut values = DeviceBuffer::new(2 * WIDTH)?;
    let mut rotations = DeviceBuffer::new(capacity * 64)?;
    let mut selected = DeviceBuffer::new(2 * SELECTED_ROWS)?;
    let history = DeviceBuffer::new(16 * stride)?;
    gain.upload(0, &[1.; WIDTH])?;
    rotations.upload((position - 1) * 64, &[0., 1.].repeat(64))?;
    let indexed = sessions[0].indexed.as_ref().unwrap();
    assert_eq!(indexed.replicas.len(), 7);
    assert!(!sessions[1].replicated_history());
    for source in [0, 3] {
        let layer = SOURCES[source];
        let row = position / ratio(source);
        selected.upload(0, &vec![row as i32; 2 * SELECTED_ROWS])?;
        let graph = Graph::define(|_| unsafe {
            if source == 3 {
                check(crate::rwkernel::store_replicated_replay_source(
                    records.address,
                    values.address,
                    gain.address,
                    rotations.address,
                    values.address,
                    2,
                    layer as i32,
                    (LAYERS + source) as i32,
                ))?;
            }
            check(crate::rwkernel::cache_replicated_attention_input(
                records.address,
                values.address,
                gain.address,
                rotations.address,
                values.address,
                history.address,
                selected.address,
                2,
                layer as i32,
                ratio(source) as i32,
                (LAYERS + source) as i32,
                i32::from(source != 3),
            ))
        })?;
        for slot in 0..2 {
            let current = position as u64;
            records.upload(0, &[tables[slot], current, tables[1 - slot], current])?;
            values.upload(0, &[[6.; WIDTH], [-6.; WIDTH]].as_flattened())?;
            graph.launch()?;
            let addresses = history.download(history.size)?;
            let pointer = |rank: usize, sample: usize, offset: usize| {
                addresses[(2 * rank + sample) * stride + offset]
            };
            for (rank, replica) in indexed.replicas.iter().enumerate() {
                let device = devices[rank + 1];
                assert_eq!(replica.device(), device);
                for offset in 0..stride {
                    assert_eq!(
                        pointer(rank + 1, 1 - slot, offset),
                        pointer(0, 1 - slot, offset)
                    );
                }
                assert_eq!(pointer(rank + 1, slot, 0), (stride - 1) as u64);
                for offset in [PAGE_ROWS, stride - 1] {
                    let address = pointer(rank + 1, slot, offset);
                    let start =
                        (address - replica.address() as u64) as usize / COMPRESSED_ROW_BYTES;
                    let mut actual = [0u16; WIDTH];
                    cuda_memory::on_device(device, || {
                        download_layers_into(
                            replica,
                            COMPRESSED_ROW_BYTES,
                            start,
                            1,
                            bytemuck::cast_slice_mut(&mut actual),
                        )
                    })?;
                    let magnitude = if offset == PAGE_ROWS { 1. } else { 6. };
                    let expected = if slot == 0 { magnitude } else { -magnitude };
                    assert_eq!(actual, [Float16E8M7::from_f32(expected).to_bits(); WIDTH]);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires eight CUDA devices with peer access and isolated storage"]
fn eight_devices_match_request_local_history() -> Result<()> {
    let devices = cuda_memory::eight_peer_devices()?;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let tokens = vec![3; 4 * SEGMENT_ROWS];
    let capacity = tokens.len() + 100;
    let mut expected = None;
    for minimum in [0, SEGMENT_ROWS] {
        let mut placement = CacheDevices::new(&devices);
        placement.history_owner_minimum = 128;
        placement.request_history_minimum = minimum;
        let layout = Layout::indexed_on(placement)
            .for_temporary_request(capacity)
            .for_request(1);
        let name = format!("history-{minimum}");
        let mut session = Session::start(&mut store, &name, &tokens, capacity, layout, false)?;
        for chunk in tokens.chunks(PAGE_ROWS) {
            session.attention_table(session.position() + chunk.len(), &devices[1..])?;
            session.advance_device(chunk);
        }
        let table = session.attention_table(capacity - 1, &devices[1..])?;
        let indexed = session.indexed.as_ref().unwrap();
        for (source, segments) in indexed.sources.iter().enumerate() {
            assert_eq!(
                session.history_owner(source, tokens.len()),
                (minimum > 0).then_some(1)
            );
            for (number, segment) in segments.iter().enumerate() {
                let rank = indexed.devices.owner(capacity, source, number);
                assert_eq!(segment.index.device(), devices[rank]);
                assert_eq!(
                    segment.compressed.device(),
                    devices[if minimum > 0 { 1 } else { rank }]
                );
            }
        }
        let window = vec![0; layout.page_bytes(1)];
        for page in &mut session.history.pages {
            assert_eq!(page.device(), devices[usize::from(minimum > 0)]);
            cuda_memory::on_device(page.device(), || page.upload_bytes(0, &window))?;
        }
        fill(&mut session, 0, capacity - 1)?;
        let (digest, _) = measure_boundary(std::slice::from_ref(&session), &devices)?;
        assert_eq!(*expected.get_or_insert(digest), digest);
        verify_segment_writes(&session, table, &mut [false; 8])?;
        session.discard();
        release(&mut store, &name)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires one or eight CUDA devices and isolated storage"]
fn private_window_follows_history_across_requests() -> Result<()> {
    let devices = history_devices()?;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut placement = CacheDevices::new(&devices);
    placement.history_owner_minimum = 128;
    verify_private_history(&mut store, placement)
}

fn verify_private_history(store: &mut Store, placement: CacheDevices) -> Result<()> {
    let capacity = 1016;
    let devices = placement.ranks();
    let layout = Layout::indexed_on(placement);
    let tokens = vec![3; capacity];
    let mut tested = vec![false; devices.len()];
    for slot in 0..devices.len() {
        let name = format!("private-{slot}");
        let mut session = Session::start(
            store,
            &name,
            &tokens,
            capacity,
            layout.for_request(slot),
            false,
        )?;
        let table = session.attention_table(2, &devices[1..])?;
        let owner = devices[layout.for_request(slot).window_rank(capacity)];
        assert!(
            session
                .history
                .pages
                .iter()
                .all(|page| page.device() == owner)
        );
        cuda_memory::on_device(owner, || {
            session.history.pages[0].upload_bytes(0, &vec![0; layout.page_bytes(1)])
        })?;
        fill(&mut session, 0, 2)?;
        verify_segment_writes(&session, table, &mut tested)?;
        assert!(tested[slot]);
        session.advance_device(&tokens[..2]);
        session.commit(store)?;
        let mut reader = Session::start(
            store,
            &name,
            &tokens,
            capacity,
            layout.for_request(slot + 1),
            true,
        )?;
        assert_eq!(reader.position(), 2);
        reader.attention_table(3, &devices[1..])?;
        let indexed = reader.indexed.as_ref().unwrap();
        let rank = (slot + 1) % devices.len();
        assert_eq!(indexed.devices.owner(capacity, 0, 0), rank);
        let owner = devices[layout.for_request(slot + 1).window_rank(capacity)];
        assert!(
            reader
                .history
                .pages
                .iter()
                .all(|page| page.device() == owner)
        );
        cuda_memory::on_device(owner, || {
            let rows = download_layers(&reader.history.pages[0], WIDTH, 0, 2, LAYERS)?;
            for (source, layer) in SOURCES.into_iter().enumerate() {
                let start = (layer * 2 + ratio(source) - 1) * WIDTH;
                assert_eq!(
                    &rows[start..start + WIDTH],
                    &[Float16E8M7::from_f32(1.).to_bits(); WIDTH]
                );
            }
            Ok(())
        })?;
        cuda_memory::on_device(devices[rank], || {
            let mut row = [0u16; WIDTH];
            download_bytes(
                &indexed.sources[0][0].compressed,
                bytemuck::cast_slice_mut(&mut row),
            )?;
            assert_eq!(row, [Float16E8M7::from_f32(6.).to_bits(); WIDTH]);
            Ok(())
        })?;
        drop(reader);
        release(store, &name)?;
    }
    println!(
        "private history writers, readers and restored placements matched devices={}",
        devices.len()
    );
    Ok(())
}

fn verify_processes(devices: &[i32]) -> Result<()> {
    let layout = Layout::indexed_on(CacheDevices::new(devices));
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
        let shared_mappings = (0..SOURCES.len())
            .map(|source| (CONTEXT - 1) / ratio(source) / SEGMENT_ROWS * 2)
            .sum::<usize>();
        for name in &names {
            let reader = Session::start(&mut store, name, &tokens, CONTEXT, layout, true)?;
            assert_eq!(reader.position(), CONTEXT - 1);
            assert_eq!(reader.activity.device_page_hits, shared_mappings);
            readers.push(reader);
        }
        assert_eq!(store.prefix_mappings.len(), shared_mappings);
        assert!(
            store
                .prefix_mappings
                .values()
                .all(|mapping| mapping.strong_count() == REQUESTS)
        );
        let reader = &readers[0];
        let mut paired = [0.; PAIRED_WIDTH];
        let pairs = reader.paired.as_ref().unwrap();
        pairs
            .rows
            .download_into(pairs.offset(CONTEXT - 2), &mut paired)?;
        assert_eq!(paired, [1.; PAIRED_WIDTH]);
        for (_, start, count) in window(reader.position(), reader.history.pages.len()) {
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
        verify(&mut readers, &devices[1..])?;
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
    verify_private_history(&mut store, CacheDevices::new(devices))?;
    let mut writer = Session::start(&mut store, "million", &tokens, CONTEXT, layout, false)?;
    writer.advance_device(&tokens[..CONTEXT - 2]);
    let table = writer.attention_table(CONTEXT - 1, &devices[1..])?;
    let mut tested = vec![false; devices.len()];
    verify_segment_writes(&writer, table, &mut tested)?;
    assert!(tested.iter().all(|&seen| seen));
    println!(
        "cross-device segment writers and readers matched devices={}",
        devices.len()
    );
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
    let pairs = writer.paired.as_mut().unwrap();
    pairs
        .rows
        .upload(pairs.offset(CONTEXT - 2), &[1.; PAIRED_WIDTH])?;
    {
        let _scope = cuda_memory::Readback::RejectInference.enter();
        writer.publish_completed(&mut store)?;
        assert!(!store.has_children("/prefixes/")?);
        assert_eq!(writer.activity.published_pages, 0);
    }
    assert_eq!(writer.commit(&mut store)?.published_pages, SEGMENTS - 1);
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
fn index_row_partitions_preserve_query_and_candidate_order() -> Result<()> {
    compare_index_partitions(&[0], &[0; 8], false)
}

#[test]
#[ignore = "requires eight peer-connected CUDA devices with bfloat16 tensor cores"]
fn eight_devices_match_index_row_partitions() -> Result<()> {
    let devices = cuda_memory::eight_peer_devices()?;
    compare_index_partitions(&devices, &devices, true)
}

fn compare_index_partitions(owners: &[i32], readers: &[i32], matrix: bool) -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut placement = CacheDevices::new(owners);
    placement.index_parallel_minimum = 2;
    let mut cases = vec![(3, 1029), (17, 10001), (33, 2 * SEGMENT_ROWS + 3)];
    if matrix {
        crate::rwkernel::prepare_attention_kernels(owners, true, false)?;
        cases.extend([
            (128, 10000),
            (512, 10000),
            (1024, 10000),
            (64, 100000),
            (64, 1000000),
        ]);
    }
    let capacity = cases.last().unwrap().1;
    let layout = Layout::indexed_on(placement).for_request(1);
    let mut session = Session::start(&mut store, "index", &[3], capacity, layout, false)?;
    session.advance_device(&vec![3; capacity - 1]);
    let table = session.attention_table(capacity, &owners[1..])?;
    fill(&mut session, 0, capacity)?;
    for (batch, extent) in cases {
        let mut records = DeviceBuffer::new(batch * 2)?;
        let mut queries = DeviceBuffer::new(batch * 32 * 128)?;
        let mut weights = DeviceBuffer::new(batch * 32)?;
        queries.upload(
            0,
            &(0..batch * 32)
                .flat_map(|i| expand(features(21, i)))
                .collect::<Vec<_>>(),
        )?;
        weights.upload(
            0,
            &(0..batch * 32).map(|i| signal(21, i)).collect::<Vec<_>>(),
        )?;
        let mut reindex_weights = DeviceBuffer::new(batch * 32)?;
        reindex_weights.upload(
            0,
            &(0..batch * 32).map(|i| signal(25, i)).collect::<Vec<_>>(),
        )?;
        let stride = unsafe { crate::rwkernel::index_score_stride(extent as i32) } as usize;
        let mut scores = DeviceBuffer::new(batch * stride)?;
        let mut candidates = DeviceBuffer::new(batch * 2048)?;
        let mut selected = DeviceBuffer::new(batch * SELECTED_ROWS)?;
        for source in [0, 3] {
            let capture = |readers: &[i32], minimum| {
                let mut devices = CacheDevices::new(readers);
                devices.index_parallel_minimum = minimum;
                Graph::define(|recording| {
                    check(unsafe { crate::rwkernel::set_attention_matrices(matrix.into(), 0) })?;
                    let mut search = IndexSearch {
                        records: records.address,
                        queries: &queries,
                        weights: &weights,
                        scores: &scores,
                        candidates: &candidates,
                        selected: &selected,
                        batch: batch as i32,
                        ratio: ratio(source) as i32,
                        source: source as i32,
                        extent,
                    };
                    search.select(recording, devices, true)?;
                    search.weights = &reindex_weights;
                    search.select(recording, devices, false)
                })
            };
            let graphs = [capture(readers, 0)?, capture(readers, 2)?];
            let primary = capture(&readers[..1], 0)?;
            for spacing in [extent / batch, 1] {
                let positions: Vec<_> = (0..batch)
                    .flat_map(|i| [table, (extent - 1 - i * spacing) as u64])
                    .collect();
                records.upload(0, &positions)?;
                let mut evaluate = |graph: &Graph| -> Result<_> {
                    scores.upload(0, &vec![0.; scores.size])?;
                    candidates.upload(0, &vec![-1; candidates.size])?;
                    selected.upload(0, &vec![-1; selected.size])?;
                    graph.launch()?;
                    let mut digest = Sha256::new();
                    digest.update(bytemuck::cast_slice(&scores.download(scores.size)?));
                    digest.update(bytemuck::cast_slice(&candidates.download(candidates.size)?));
                    digest.update(bytemuck::cast_slice(&selected.download(selected.size)?));
                    Ok(digest.finalize())
                };
                let expected = evaluate(&primary)?;
                for graph in &graphs {
                    assert_eq!(
                        evaluate(graph)?,
                        expected,
                        "source={source} extent={extent} batch={batch} spacing={spacing}"
                    );
                }
                if source == 3 && extent == 2 * SEGMENT_ROWS + 3 && spacing == 1 {
                    let length = SEGMENT_ROWS - 1;
                    let layout = Layout::indexed_on(CacheDevices::new(owners)).for_request(1);
                    let mut short =
                        Session::start(&mut store, "short", &[3], length, layout, false)?;
                    short.advance_device(&vec![3; length - 1]);
                    let address = short.attention_table(length, &owners[1..])?;
                    fill(&mut short, 0, length)?;
                    records.upload(0, &[address, (length - 1) as u64])?;
                    assert_eq!(evaluate(&graphs[0])?, evaluate(&primary)?);
                    records.upload(0, &positions[..2])?;
                }
            }
            if matrix {
                let _scope = cuda_memory::Readback::RejectInference.enter();
                let mut timings = [[0; 7]; 2];
                for trial in 0..7 {
                    for order in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        graphs[order].launch()?;
                        cuda_memory::synchronize()?;
                        timings[order][trial] = start.elapsed().as_micros();
                    }
                }
                println!(
                    "source={source} extent={extent} batch={batch} serial_us={:?} parallel_us={:?}",
                    timings[0], timings[1]
                );
            }
        }
    }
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
    let scores = DeviceBuffer::new(SCORE_ROWS)?;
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

#[test]
#[ignore = "requires one or eight CUDA devices with peer access and isolated KVSpace storage"]
fn request_capacity_boundary() -> Result<()> {
    let devices = history_devices()?;
    let count = devices.len();
    let layout = Layout::indexed_on(CacheDevices::new(&devices));
    let window = vec![0; layout.page_bytes(1)];
    let mut tokens = [3u32; 1000];
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut root = Session::start(&mut store, "root", &tokens, 1016, layout, false)?;
    root.advance_device(&tokens[..872]);
    root.attention_table(872, &devices[1..])?;
    fill(&mut root, 0, 872)?;
    for page in &mut root.history.pages {
        page.upload_bytes(0, &window)?;
    }
    assert_eq!(root.commit(&mut store)?.published_pages, 0);
    for batch in [1, 32] {
        let mut expected = None;
        for cached in [0, 872] {
            for capacity in [SEGMENT_ROWS - 1, SEGMENT_ROWS, SEGMENT_ROWS + 1] {
                let mut sessions = Vec::new();
                let mut owners = [[0; 8]; 4];
                for slot in 0..batch {
                    let name = format!("boundary-{slot}");
                    if cached > 0 {
                        fork(&mut store, "root", &name)?;
                    }
                    tokens[999] = slot as u32 + 4;
                    let mut session = Session::start(
                        &mut store,
                        &name,
                        &tokens,
                        capacity,
                        layout.for_request(slot),
                        cached > 0,
                    )?;
                    assert_eq!(session.position(), cached);
                    assert_eq!(session.activity.device_page_hits, 0);
                    session.advance_device(&tokens[cached..]);
                    session.attention_table(1015, &devices[1..])?;
                    fill(&mut session, cached, 1015)?;
                    for page in &mut session.history.pages {
                        page.upload_bytes(0, &window)?;
                    }
                    let placement = session.indexed.as_ref().unwrap().devices;
                    for (source, counts) in owners.iter_mut().enumerate() {
                        counts[placement.owner(capacity, source, 0)] += 1;
                    }
                    sessions.push(session);
                }
                for (source, counts) in owners.iter().enumerate() {
                    let mut expected = [0; 8];
                    for slot in 0..batch {
                        let owner = if source == 3 && capacity >= SEGMENT_ROWS {
                            3
                        } else {
                            slot
                        };
                        expected[owner % count] += 1;
                    }
                    assert_eq!(*counts, expected);
                }
                let (digest, elapsed) = measure_boundary(&sessions, &devices)?;
                assert_eq!(*expected.get_or_insert(digest), digest);
                println!(
                    "capacity={capacity} devices={count} input=1000 output=16 steps=15 batch={batch} cached={cached} shared_mappings=0 sources={SOURCES:?} owners={owners:?} history_ms_per_step={elapsed:.6} matched"
                );
                drop(sessions);
                for slot in 0..batch {
                    release(&mut store, &format!("boundary-{slot}"))?;
                }
            }
        }
    }
    release(&mut store, "root")
}

#[test]
#[ignore = "requires one or eight CUDA devices with peer access and isolated KVSpace storage"]
fn private_tails_after_shared_segments() -> Result<()> {
    let devices = history_devices()?;
    let count = devices.len();
    let layout = Layout::indexed_on(CacheDevices::new(&devices));
    let tokens = vec![3u32; 100_000];
    let capacity = tokens.len() + 16;
    let cached = tokens.len() - PAGE_ROWS;
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    let mut root = Session::start(&mut store, "root", &tokens, capacity, layout, false)?;
    root.advance_device(&tokens[..cached]);
    root.attention_table(cached, &devices[1..])?;
    fill(&mut root, 0, cached)?;
    let window = vec![0; layout.page_bytes(1)];
    for page in &mut root.history.pages {
        page.upload_bytes(0, &window)?;
    }
    assert_eq!(
        root.commit(&mut store)?.published_pages,
        cached / SEGMENT_ROWS
    );
    let mut granularity = 0;
    check(unsafe { crate::rwkernel::device_allocation_granularity(&mut granularity) })?;
    let mut placements = Vec::new();
    for spread in [false, true] {
        let mut sessions = Vec::new();
        let mut mapped = CacheReservation::default();
        for slot in 0..32 {
            let name = format!("tail-{spread}-{slot}");
            fork(&mut store, "root", &name)?;
            let placement = if spread {
                layout.for_request(slot)
            } else {
                layout
            };
            let mut session =
                Session::start(&mut store, &name, &tokens, capacity, placement, true)?;
            assert_eq!(session.position(), cached);
            session.advance_device(&tokens[cached..]);
            session.attention_table(capacity - 1, &devices[1..])?;
            fill(&mut session, cached, capacity - 1)?;
            for page in &mut session.history.pages {
                page.upload_bytes(0, &window)?;
            }
            let indexed = session.indexed.as_ref().unwrap();
            let mut usage = CacheReservation::default();
            for segments in &indexed.sources {
                let tail = segments.last().unwrap();
                for mapping in [&tail.compressed, &tail.index] {
                    usage[mapping.device() as usize] +=
                        mapping.bytes().next_multiple_of(granularity);
                }
            }
            let shared = std::array::from_fn(|source| capacity / ratio(source) / SEGMENT_ROWS);
            assert_eq!(
                usage,
                indexed.devices.unallocated(capacity, granularity, shared)
            );
            for (total, bytes) in mapped.iter_mut().zip(usage) {
                *total += bytes;
            }
            sessions.push(session);
            let batch = sessions.len();
            if matches!(batch, 8 | 32) {
                println!(
                    "private tails devices={count} spread={spread} batch={batch} granularity={granularity} mapped_bytes={mapped:?}"
                );
            }
        }
        placements.push(sessions);
    }
    for batch in [8, 32] {
        let mut expected = None;
        for trial in 0..4 {
            for spread in [trial % 2 == 1, trial % 2 == 0] {
                let (digest, elapsed) =
                    measure_boundary(&placements[usize::from(spread)][..batch], &devices)?;
                assert_eq!(*expected.get_or_insert(digest), digest);
                println!(
                    "private tails devices={count} spread={spread} cached={cached} batch={batch} trial={trial} history_ms_per_step={elapsed:.6} matched"
                );
            }
        }
    }
    drop(placements);
    for spread in [false, true] {
        for slot in 0..32 {
            release(&mut store, &format!("tail-{spread}-{slot}"))?;
        }
    }
    release(&mut store, "root")
}

fn measure_boundary(sessions: &[Session], devices: &[i32]) -> Result<([u8; 32], f64)> {
    let input = sessions[0].position();
    let extent = (input + 16).next_power_of_two();
    let batch = sessions.len();
    let count = batch as i32;
    let mut records = DeviceBuffer::mapped(batch * 2)?;
    for (pair, session) in records
        .host_mut(batch * 2)?
        .chunks_exact_mut(2)
        .zip(sessions)
    {
        pair[0] = session.history.table();
    }
    let mut query = DeviceBuffer::new(batch * 32 * 128)?;
    let heads: [_; 32] = std::array::from_fn(|head| expand(features(21, head)));
    query.upload(0, &heads.as_flattened().repeat(batch))?;
    let mut weights = DeviceBuffer::new(batch * 32)?;
    weights.upload(0, &vec![1.; batch * 32])?;
    let scores = DeviceBuffer::new(batch * SCORE_ROWS)?;
    let candidates = DeviceBuffer::new(batch * 2048)?;
    let selected = DeviceBuffer::new(batch * SELECTED_ROWS)?;
    let mut keys = DeviceBuffer::new(batch * WIDTH)?;
    keys.upload(0, &vec![1.; batch * WIDTH])?;
    let mut rotations = DeviceBuffer::new((input + 16) * 64)?;
    rotations.upload(0, &[0., 1.].repeat((input + 16) * 32))?;
    let history = DeviceBuffer::new(batch * (1 + PAGE_ROWS + SELECTED_ROWS))?;
    let elements = batch * 8 * WIDTH;
    let mut workers: Vec<(DeviceBuffer, DeviceBuffer)> = Vec::new();
    for &device in devices {
        workers.push(cuda_memory::on_device(device, || {
            let mut zero = DeviceBuffer::new(elements)?;
            zero.upload(0, &vec![0.; elements])?;
            Ok((zero, DeviceBuffer::new(elements * SOURCES.len())?))
        })?);
    }
    let graph = Graph::define(|recording| {
        for (source, layer) in SOURCES.into_iter().enumerate() {
            if input / ratio(source) > SELECTED_ROWS {
                IndexSearch {
                    records: records.address,
                    queries: &query,
                    weights: &weights,
                    scores: &scores,
                    candidates: &candidates,
                    selected: &selected,
                    batch: count,
                    ratio: ratio(source) as i32,
                    source: source as i32,
                    extent,
                }
                .select(
                    recording,
                    sessions[0].indexed.as_ref().unwrap().devices,
                    true,
                )?;
            }
            check(unsafe {
                cache_attention_input(
                    records.address,
                    keys.address,
                    keys.address,
                    rotations.address,
                    keys.address,
                    history.address,
                    selected.address,
                    count,
                    layer as i32,
                    ratio(source) as i32,
                    (LAYERS + source) as i32,
                    0,
                )
            })?;
            let mut dependencies = Vec::new();
            for (&device, (zero, output)) in devices.iter().zip(&workers) {
                let mut chain = KernelChain {
                    graph: recording.graph,
                    previous: recording.last(),
                };
                cuda_memory::on_device(device, || {
                    check(unsafe {
                        append_history_attention(
                            &mut chain,
                            zero.address,
                            history.address,
                            zero.address,
                            rotations.address,
                            records.address,
                            output.address.add(source * elements),
                            count,
                            8,
                            count,
                            if batch >= 4 { 8 } else { 1 },
                        )
                    })
                })?;
                dependencies.push(chain.previous);
            }
            recording.join(&dependencies)?;
        }
        Ok(())
    })?;
    let mut digest = Sha256::new();
    let mut elapsed = 0.;
    for position in input..input + 15 {
        for pair in records.host_mut(batch * 2)?.chunks_exact_mut(2) {
            pair[1] = position as u64;
        }
        {
            let _scope = cuda_memory::Readback::RejectInference.enter();
            graph.launch()?;
            cuda_memory::synchronize()?;
            let started = std::time::Instant::now();
            graph.launch()?;
            cuda_memory::synchronize()?;
            elapsed += started.elapsed().as_secs_f64();
        }
        digest.update(bytemuck::cast_slice(&selected.download(selected.size)?));
        for (&device, (_, output)) in devices.iter().zip(&workers) {
            cuda_memory::on_device(device, || {
                let values = output.download(output.size)?;
                assert!(values.iter().all(|value| value.is_finite()));
                digest.update(bytemuck::cast_slice(&values));
                Ok(())
            })?;
        }
    }
    Ok((digest.finalize().into(), elapsed * 1000. / 15.))
}
