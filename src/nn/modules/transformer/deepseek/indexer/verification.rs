use super::super::{
    attention::{rotate, rotations, search_extent},
    index::{
        self,
        reference::{Query, encode_key, strongest},
    },
    projection::decode,
    structure::Tensor,
    text::normalize,
};
use super::*;
use crate::storage::{Store, cuda_graph::Graph};
use anyhow::{Result, ensure};
use safetensors::Dtype;

#[cfg(feature = "parallel-residual")]
#[test]
fn score_storage_uses_only_the_primary_partition() -> Result<()> {
    let mut devices = super::super::CacheDevices::new(&[0, 1, 2, 3, 4, 5, 6, 7]);
    devices.index_parallel_minimum = 128;
    for (batch, extent, split, rows) in [
        (8192, 131072, true, 1024),
        (16384, 131072, true, 2048),
        (16384, 131073, true, 16384),
        (4096, 131072, true, 512),
        (8192, 131073, true, 8192),
        (7680, 131072, true, 7680),
        (8192, 131072, false, 8192),
        (64, 131072, true, 64),
    ] {
        assert_eq!(Indexer::primary_rows(devices, batch, extent, split), rows);
    }
    devices.index_parallel_minimum = 0;
    assert_eq!(Indexer::primary_rows(devices, 8192, 131072, true), 8192);
    let mut indexer = Indexer::new(1, 512)?;
    assert!(indexer.reserve_rows(64, 1024, 8)?);
    assert_eq!(indexer.scores.size, 8 * 1024);
    assert_eq!(indexer.weights.size, 64 * HEADS);
    assert!(indexer.reserve_rows(64, 1024, 64)?);
    assert!(!indexer.reserve_rows(64, 1024, 8)?);
    Ok(())
}

#[test]
fn score_storage_tracks_the_largest_active_search() -> Result<()> {
    let mut indexer = Indexer::new(32, 512)?;
    assert_eq!(indexer.scores.size, 32 * 512);
    assert!(indexer.reserve(1024, 1024)?);
    assert_eq!(indexer.scores.size, 1024 * 1024);
    let address = indexer.scores.address;
    assert!(!indexer.reserve(32, 32768)?);
    assert_eq!(address, indexer.scores.address);
    assert!(indexer.reserve(32, 32769)?);
    assert_eq!(indexer.scores.size, 32 * index::SCORE_ROWS);
    assert!(!indexer.reserve(32, index::CONTEXT_TOKENS)?);
    assert_eq!(Indexer::score_count(1, 1025), 1032);
    Ok(())
}

#[test]
fn prompt_score_address_survives_every_chunk() -> Result<()> {
    for (prompt, batch) in [(10000usize, 1024), (32769, 32), (index::CONTEXT_TOKENS, 8)] {
        let mut indexer = Indexer::new(1, 512)?;
        let extent = search_extent(prompt, index::CONTEXT_TOKENS);
        assert!(indexer.reserve(batch, extent)?);
        let address = indexer.scores.address;
        for start in (0..prompt).step_by(batch) {
            let end = (start + batch).min(prompt);
            let visible = search_extent(end, index::CONTEXT_TOKENS);
            assert!(!indexer.reserve(end - start, visible)?);
            assert_eq!(indexer.scores.address, address);
        }
    }
    Ok(())
}

fn column(store: &mut Store, name: &str, width: usize, column: usize) -> Result<Vec<f32>> {
    let bytes = store.weight_page(&format!("deepseek/{name}/weight"), 0)?;
    Ok(decode(bytes)
        .chunks_exact(width)
        .map(|row| row[column])
        .collect())
}

fn verify(store: &mut Store, device: i32) -> Result<()> {
    let mut projections = Projections::default();
    projections.open_indexer(store, device)?;
    let extent = 4096;
    let mut indexer = Indexer::new(1, extent)?;
    let mut records = DeviceBuffer::<u64>::mapped(2)?;
    let mut angles = DeviceBuffer::new(extent * 64)?;
    angles.upload(
        0,
        (0..extent)
            .map(|position| rotations(position, true))
            .collect::<Vec<_>>()
            .as_flattened(),
    )?;
    let mut table = DeviceBuffer::<u8>::new(extent * index::KEY_BYTES * 4)?;
    table.upload(0, &vec![0; table.size])?;
    let mut addresses = DeviceBuffer::<u64>::mapped(index::TABLE_SIZE)?;
    let slots = addresses.host_mut(index::TABLE_SIZE)?;
    for source in 0..SOURCES.len() {
        slots[index::INDEX_OFFSET + source * index::SEGMENTS] = table
            .address
            .wrapping_add(source * extent * index::KEY_BYTES)
            as u64;
    }
    records.host_mut(2)?[0] = addresses.address as u64;
    let mut hidden = DeviceBuffer::new(experts::WIDTH)?;
    let mut latent = DeviceBuffer::new(LATENT)?;
    let mut compressed = DeviceBuffer::new(HEAD)?;
    for layer in index::LAYERS {
        let root = format!("layers/{layer}/attn/indexer");
        let ratio = if layer < 20 { 2 } else { 1 };
        let source = SOURCES.partition_point(|&first| first <= layer) - 1;
        let inputs = Inputs {
            projections: &projections,
            layer,
            batch: 1,
            rotations: angles.address,
            records: records.address,
            ratio,
            extent,
            source: source as i32,
        };
        let graph = Graph::define(|recording| {
            if SOURCES.contains(&layer) {
                indexer.key(&inputs, &compressed)?;
            }
            indexer.query(
                recording,
                CacheDevices::new(&[device]),
                &inputs,
                &hidden,
                &latent,
                #[cfg(feature = "parallel-residual")]
                None,
            )
        })?;
        let scales = store
            .weight_page(&format!("deepseek/{root}/wq_b/scale"), 0)?
            .to_vec();
        for (position, channel) in [(1, 0), (511, 35), (512, 127), (1025, 257), (4095, 511)] {
            records.host_mut(2)?[1] = position as u64;
            for buffer in [&mut hidden, &mut latent, &mut compressed] {
                let mut values = vec![0.; buffer.size];
                values[channel] = 1.;
                buffer.upload(0, &values)?;
            }
            graph.launch()?;
            let encoded = store.weight_page(&format!("deepseek/{root}/wq_b/weight"), 0)?;
            let mut heads = [[0.; WIDTH]; HEADS];
            for (row, value) in heads.as_flattened_mut().iter_mut().enumerate() {
                let exponent = scales[(row / 32) * (LATENT / 32) + channel / 32];
                let scale = f32::from_bits(((exponent as u32) << 23).max(1 << 22));
                *value = super::super::text::round(
                    crate::weight::float8_e4_m3(encoded[row * LATENT + channel]) * scale,
                );
            }
            for head in &mut heads {
                rotate(head, &rotations(position, true));
            }
            let weights: [f32; HEADS] = column(
                store,
                &format!("{root}/weights_proj"),
                experts::WIDTH,
                channel,
            )?
            .try_into()
            .unwrap();
            let expected = Query::new(heads, weights.map(|v| v / 64.));
            ensure!(
                indexer.queries.download(HEADS * WIDTH)? == expected.heads.as_flattened(),
                "query at {layer}/{position}"
            );
            ensure!(
                indexer.weights.download(HEADS)? == expected.weights,
                "weights at {layer}/{position}"
            );
            if SOURCES.contains(&layer) && (position + 1) % ratio as usize == 0 {
                let mut key: [f32; WIDTH] = column(store, &format!("{root}/wk"), HEAD, channel)?
                    .try_into()
                    .unwrap();
                let gain = column(store, &format!("{root}/k_norm"), 1, 0)?;
                normalize(&mut key, &gain);
                rotate(&mut key, &rotations(position + 1 - ratio as usize, true));
                let mut packed = [0; index::KEY_BYTES];
                table.download_into(
                    (source * extent + position / ratio as usize) * index::KEY_BYTES,
                    &mut packed,
                )?;
                let reference = encode_key(&key);
                ensure!(packed == reference, "packed key at {layer}/{position}");
            }
            let visible = (position + 1) / ratio as usize;
            if visible > index::SELECTED_ROWS {
                let scores = indexer.scores.download(visible)?;
                ensure!(
                    scores.iter().all(|value| value.is_finite()),
                    "nonfinite scores at {layer}/{position}"
                );
                let selected = indexer.selected.download(index::SELECTED_ROWS)?;
                let expected = strongest(&scores, index::SELECTED_ROWS);
                ensure!(
                    selected.iter().map(|&row| row as usize).eq(expected),
                    "selection at {layer}/{position}"
                );
            }
        }
        println!(
            "indexer layer {layer} source {} passed 5 graph launches",
            SOURCES[source]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the independent indexer publication"]
fn published_weights() -> Result<()> {
    let mut store = Store::benchmark()?;
    let device = experts::partitions(&mut store, None)?.0[0].device;
    verify(&mut store, device)
}

#[test]
fn published_projection_graph() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let mut store = Store::open(directory.path())?;
    for layer in index::LAYERS {
        let mut write = |name: &str, dtype: Dtype, shape: Vec<usize>, bytes: &[u8]| -> Result<()> {
            let name = format!("layers/{layer}/attn/indexer/{name}");
            let data = bytes.repeat(shape.iter().product());
            let tensor = Tensor {
                shard: String::new(),
                offset: 0,
                bytes: data.len(),
                dtype,
                shape,
            };
            tensor.publish(&mut store, &format!("/model/deepseek/{name}"))?;
            tensor.publish_page(&mut store, &format!("/weights/deepseek/{name}/0"), &data)
        };
        write("wq_b/weight", Dtype::F8_E4M3, vec![4096, 1280], &[56])?;
        write("wq_b/scale", Dtype::F8_E8M0, vec![128, 40], &[126])?;
        write(
            "weights_proj/weight",
            Dtype::BF16,
            vec![32, 5120],
            &[128, 63],
        )?;
        if SOURCES.contains(&layer) {
            write("wk/weight", Dtype::BF16, vec![128, 512], &[0, 64])?;
            write("k_norm/weight", Dtype::BF16, vec![128], &[128, 63])?;
        }
    }
    let bytes = Projections::publish_indexer(&mut store, 0)?;
    assert_eq!(
        bytes,
        8 * (4096 * 1280 + 128 * 40 + 32 * 5120 * 4) + 4 * (128 * 512 + 128) * 4
    );
    verify(&mut store, 0)
}

#[cfg(feature = "parallel-residual")]
#[test]
fn staged_index_shares_only_covered_rows_and_copies_segment_tails() -> Result<()> {
    cuda_memory::select(0)?;
    if cuda_memory::compute_capability(0)? != 80 {
        return Ok(());
    }
    const ROWS: usize = 1024;
    const WORDS: usize = SEGMENT_ROWS * 17;
    let mut source = DeviceBuffer::<u32>::new(4 * WORDS)?;
    let data: Vec<u32> = (0..source.size as u32).collect();
    source.upload(0, &data)?;
    let mut table = DeviceBuffer::<u64>::new(index::TABLE_SIZE)?;
    let slot = index::INDEX_OFFSET + 3 * index::SEGMENTS;
    for page in 0..4 {
        table.upload(
            slot + page,
            &[source.address.wrapping_add(page * WORDS) as u64],
        )?;
    }
    let ptr = table.address as u64;
    let mut records = DeviceBuffer::<u64>::new(2 * ROWS)?;
    let mut rows = vec![[ptr, 512]; ROWS];
    // An unrelated request, a group too long to share the last prefix,
    // a short group, and a group extending nine keys into segment four.
    rows[0][0] = 0;
    rows[1][1] = 1024;
    rows[511][1] = (4 * SEGMENT_ROWS - 1) as u64;
    rows[767][1] = 511;
    rows[1023][1] = (3 * SEGMENT_ROWS + 8) as u64;
    records.upload(0, rows.as_flattened())?;
    let local = DeviceBuffer::<u64>::new(2 * ROWS + 4 * index::TABLE_SIZE)?;
    let keys = DeviceBuffer::<u32>::new(16 * WORDS)?;
    let graph = Graph::define(|r| unsafe {
        let mut last = r.last();
        check(super::super::prefill::append_stage_index(
            r.graph,
            &mut last,
            records.address,
            local.address,
            keys.address,
            3,
            1,
            ROWS as i32,
            (4 * SEGMENT_ROWS) as i32,
        ))
    })?;
    graph.launch()?;
    let result = local.download(local.size)?;
    let address = |g| local.address.wrapping_add(2 * ROWS + g * index::TABLE_SIZE) as u64;
    assert_eq!(result[0], 0);
    assert_eq!(result[2], ptr);
    assert_eq!(result[4], address(3));
    assert_eq!(result[512], address(1));
    assert_eq!(result[1534], ptr);
    assert_eq!(result[2046], address(3));
    for (group, count) in [(1, 4 * WORDS), (3, 3 * WORDS + 9 * 17)] {
        let base = group * 4 * WORDS;
        for page in 0..4 {
            assert_eq!(
                result[2 * ROWS + group * index::TABLE_SIZE + slot + page],
                keys.address.wrapping_add(base + page * WORDS) as u64
            );
        }
        let mut actual = vec![0; count];
        keys.download_into(base, &mut actual)?;
        assert_eq!(actual, &data[..count]);
    }
    Ok(())
}

#[cfg(feature = "parallel-residual")]
#[test]
fn adjacent_requests_get_independent_short_index_tables() -> Result<()> {
    cuda_memory::select(0)?;
    if cuda_memory::compute_capability(0)? != 80 {
        return Ok(());
    }
    const ROWS: usize = 1024;
    const GROUP: usize = 128;
    const N: usize = ROWS / GROUP;
    const VISIBLE: usize = 1024;
    let mut source = DeviceBuffer::<u32>::new(N * VISIBLE * 17)?;
    let mut tables = DeviceBuffer::<u64>::new(N * index::TABLE_SIZE)?;
    let mut records = DeviceBuffer::<u64>::new(2 * ROWS)?;
    for group in 0..N {
        let offset = group * VISIBLE * 17;
        source.upload(offset, &vec![group as u32 + 1; VISIBLE * 17])?;
        tables.upload(
            group * index::TABLE_SIZE + index::INDEX_OFFSET,
            &[source.address.wrapping_add(offset) as u64],
        )?;
        let ptr = tables.address.wrapping_add(group * index::TABLE_SIZE) as u64;
        records.upload(
            group * GROUP * 2,
            [[ptr, (VISIBLE * 2 - 1) as u64]; GROUP].as_flattened(),
        )?;
    }
    let local = DeviceBuffer::<u64>::new(2 * ROWS + N * index::TABLE_SIZE)?;
    let keys = DeviceBuffer::<u32>::new(N * SEGMENT_ROWS * 17)?;
    let graph = Graph::define(|r| unsafe {
        let mut last = r.last();
        check(super::super::prefill::append_stage_index(
            r.graph,
            &mut last,
            records.address,
            local.address,
            keys.address,
            0,
            2,
            ROWS as i32,
            SEGMENT_ROWS as i32,
        ))
    })?;
    graph.launch()?;
    let result = local.download(local.size)?;
    for group in 0..N {
        let table = 2 * ROWS + group * index::TABLE_SIZE;
        for row in group * GROUP..(group + 1) * GROUP {
            assert_eq!(result[2 * row], local.address.wrapping_add(table) as u64);
            assert_eq!(result[2 * row + 1], (VISIBLE * 2 - 1) as u64);
        }
        let offset = group * SEGMENT_ROWS * 17;
        assert_eq!(
            result[table + index::INDEX_OFFSET],
            keys.address.wrapping_add(offset) as u64
        );
        let mut data = vec![0; VISIBLE * 17];
        keys.download_into(offset, &mut data)?;
        assert!(data.iter().all(|&value| value == group as u32 + 1));
    }
    Ok(())
}
