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
