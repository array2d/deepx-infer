use super::{DSpark, HEAD, LAYERS, Recording, TokenBlock, WIDTH, WINDOW, normalize, quantize};
use crate::{
    nn::modules::{activation::DeviceHistory, transformer::DraftHistory},
    storage::{
        DeviceMapping,
        cuda_memory::{DeviceBuffer, check},
    },
};
use anyhow::Result;

use crate::rwkernel::{capture_streams, normalize_and_store_draft_keys};

pub(in super::super) struct History {
    records: DeviceBuffer<u64>,
    captured: DeviceBuffer,
    projected: DeviceBuffer,
    keys: DeviceBuffer,
}

fn window(start: usize) -> Result<DraftHistory> {
    let row_bytes = HEAD * size_of::<half::bf16>();
    let cache = DeviceMapping::allocate_bytes(LAYERS * 2 * WINDOW * row_bytes)?;
    Ok(DraftHistory {
        pages: DeviceHistory::new(vec![cache], LAYERS, row_bytes)?,
        ready_at: if start == 0 { 0 } else { start + WINDOW },
    })
}

impl History {
    pub(super) fn new(batch: usize) -> Result<Self> {
        Ok(Self {
            records: DeviceBuffer::mapped(batch * 2)?,
            captured: DeviceBuffer::new(batch * LAYERS * WIDTH)?,
            projected: DeviceBuffer::new(batch * WIDTH)?,
            keys: DeviceBuffer::new(batch * HEAD)?,
        })
    }

    pub(in super::super) fn prepare(
        &mut self,
        blocks: &mut [TokenBlock<'_>],
        batch: usize,
    ) -> Result<bool> {
        let resized = batch * 2 > self.records.size;
        if resized {
            *self = Self::new(batch)?;
        }
        let mut rows = self
            .records
            .host_mut(batch * 2)?
            .as_chunks_mut::<2>()
            .0
            .iter_mut();
        for block in blocks {
            let mut address = 0;
            if DSpark::captures(block) {
                if block.draft_history.is_none() {
                    *block.draft_history = Some(window(block.session.position())?);
                }
                address = block.draft_history.as_ref().unwrap().pages.pages[0].address() as u64;
            }
            let positions = block.positions();
            let first = positions.end.saturating_sub(WINDOW);
            for position in positions {
                *rows.next().unwrap() = [address * u64::from(position >= first), position as u64];
            }
        }
        Ok(resized)
    }
}

impl DSpark {
    pub(in super::super) const CAPTURE_START: usize = super::super::experts::LAYERS - LAYERS;

    pub(in super::super) fn captures(block: &TokenBlock<'_>) -> bool {
        block
            .draft_prompt_remaining
            .is_some_and(|remaining| remaining < WINDOW)
    }

    pub(in super::super) fn capture(
        &mut self,
        recording: &Recording,
        hidden: &DeviceBuffer,
        angles: &DeviceBuffer,
        batch: usize,
        layer: usize,
    ) -> Result<()> {
        check(unsafe {
            capture_streams(
                hidden.address,
                self.history.captured.address,
                batch.try_into()?,
                layer.try_into()?,
            )
        })?;
        if layer + 1 == LAYERS {
            let captured = recording.last();
            self.update(batch, angles)?;
            recording.resume(captured);
        }
        Ok(())
    }

    fn update(&mut self, batch: usize, angles: &DeviceBuffer) -> Result<()> {
        let parameters = &self.parameters;
        let history = &mut self.history;
        parameters.project(
            "mtp.0.main_proj.weight",
            &history.captured,
            &mut history.projected,
            batch,
        )?;
        normalize(
            &history.projected,
            parameters.address("mtp.0.main_norm.weight"),
            batch,
            WIDTH,
        )?;
        quantize(&history.projected, batch * WIDTH)?;
        for layer in 0..LAYERS {
            let root = format!("mtp.{layer}.attn");
            parameters.project(
                &format!("{root}.wkv.weight"),
                &history.projected,
                &mut history.keys,
                batch,
            )?;
            check(unsafe {
                normalize_and_store_draft_keys(
                    history.keys.address,
                    parameters.address(&format!("{root}.kv_norm.weight")),
                    angles.address,
                    history.records.address,
                    batch.try_into()?,
                    layer as i32,
                )
            })?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires the isolated DSpark fixture from tests/deepseek_dspark.py"]
fn synthetic_checkpoint() -> Result<()> {
    use super::super::attention::rotations;
    use super::super::index::{CONTEXT_TOKENS, ROTATION_ROWS};
    use super::super::projection::Matrix;
    use super::{BLOCK, Batch, DraftRequest, Graph, Plan, Store, VOCABULARY};
    use crate::storage::cuda_memory::download_bytes;
    let mut store = Store::benchmark()?;
    let mut draft = DSpark::open(&mut store, 0, Plan::default())?.unwrap();
    let mut history = window(0)?;
    let cache = &mut history.pages.pages[0];
    cache.upload_bytes(0, &vec![0; cache.bytes()])?;
    let base = cache.address() as u64;
    let mut angles = DeviceBuffer::new(ROTATION_ROWS * 64)?;
    angles.upload(0, &rotations(0, false))?;
    let mut hidden = DeviceBuffer::new(4 * WIDTH)?;
    hidden.upload(0, &vec![1.; 4 * WIDTH])?;
    draft
        .history
        .records
        .host_mut(2)?
        .copy_from_slice(&[base, 0]);
    let update = Graph::define(|recording| {
        for index in 0..LAYERS {
            draft.capture(recording, &hidden, &angles, 1, index)?;
        }
        quantize(&hidden, 4 * WIDTH)
    })?;
    update.launch()?;
    assert_eq!(
        draft.history.captured.download(3 * WIDTH)?,
        vec![1.; 3 * WIDTH]
    );
    let mut values = vec![0u16; cache.bytes() / size_of::<u16>()];
    download_bytes(cache, bytemuck::cast_slice_mut(&mut values))?;
    for layer in values.as_chunks::<{ 2 * WINDOW * HEAD }>().0 {
        let first = half::bf16::from_bits(layer[0]).to_f32();
        assert!(first > 20. && first < 24. && layer[1..].iter().all(|&value| value == 0));
    }
    let matrix = Matrix {
        rows: VOCABULARY,
        columns: WIDTH,
        groups: 1,
        dtype: safetensors::Dtype::BF16,
    };
    let mut weight = DeviceBuffer::new(VOCABULARY * WIDTH)?;
    let zeros = vec![0.; WIDTH * 256];
    for offset in (0..weight.size).step_by(zeros.len()) {
        weight.upload(offset, &zeros)?;
    }
    let mut histories = vec![history];
    for _ in 1..32 {
        let mut history = window(0)?;
        let cache = &mut history.pages.pages[0];
        cache.upload_bytes(0, &vec![0; cache.bytes()])?;
        histories.push(history);
    }
    let positions = [
        1usize,
        127,
        128,
        129,
        134,
        130,
        255,
        256,
        257,
        655_360,
        CONTEXT_TOKENS - 1,
    ];
    for start in positions {
        let values: [_; BLOCK] = std::array::from_fn(|offset| rotations(start + offset, false));
        angles.upload(start * 64, values.as_flattened())?;
    }
    let mut batch = Batch::new(0, 32, &[1.; WIDTH], None)?;
    batch.streams.embedding.host_mut(32 * WIDTH)?.fill(1.);
    for (iteration, count) in [1, 4, 8, 3, 8, 32, 1].into_iter().enumerate() {
        let mut outputs = vec![(0, [0; 8], [0.; 8]); count];
        let mut requests: Vec<_> = outputs
            .iter_mut()
            .enumerate()
            .map(|(index, (proposed, tokens, scores))| {
                let slot = (iteration + count - index) % histories.len();
                let limit = 1 + slot % tokens.len();
                DraftRequest {
                    history: &histories[slot],
                    anchor: (slot % 3) as u32,
                    position: positions[slot % positions.len()],
                    candidates: &mut tokens[..limit],
                    conditional_acceptance: &mut scores[..limit],
                    proposed,
                }
            })
            .collect();
        let head = |_: &super::Recording, batch: &mut Batch, predictions| {
            matrix.forward(
                &draft.parameters.plan,
                weight.address,
                &batch.input,
                &mut batch.logits,
                predictions * WIDTH,
            )?;
            Ok(())
        };
        for chunk in [1, count] {
            let mut timings = Vec::new();
            for trial in 0..4 {
                let start = std::time::Instant::now();
                for group in requests.chunks_mut(chunk) {
                    batch.run(&draft.parameters, &angles, group, head)?;
                }
                if trial > 0 {
                    timings.push(start.elapsed());
                }
            }
            timings.sort();
            println!(
                "DSpark synthetic requests={count} batch={chunk} median={:?}",
                timings[1]
            );
            for request in &mut requests {
                let proposed = request.candidates.len().min(BLOCK);
                assert_eq!(*request.proposed, proposed);
                assert!(request.candidates[proposed..].iter().all(|&id| id == 0));
                assert!(
                    request.conditional_acceptance[proposed..]
                        .iter()
                        .all(|&score| score == 0.)
                );
                for (offset, &token) in request.candidates[..proposed].iter().enumerate() {
                    assert_eq!(token, request.anchor + 1 + offset as u32);
                }
                assert!(
                    request.conditional_acceptance[..proposed]
                        .iter()
                        .all(|&value| (value - 0.7310586).abs() < 1e-6)
                );
                request.candidates.fill(0);
                request.conditional_acceptance.fill(0.);
                *request.proposed = 0;
            }
        }
        let routes = batch.routes.download(count * BLOCK * 6)?;
        let predictions = count
            * requests
                .iter()
                .map(|request| request.candidates.len())
                .max()
                .unwrap()
                .min(BLOCK);
        for (row, route) in routes.as_chunks::<6>().0.iter().enumerate() {
            let first_expert = if row < predictions { 0 } else { 3 };
            for (index, pair) in route.as_chunks::<2>().0.iter().enumerate() {
                assert_eq!(pair[0], (first_expert + index) as f32);
                assert!((pair[1] - 0.5).abs() < 1e-6);
            }
        }
        let addresses = batch.addresses.download(count * BLOCK * 641)?;
        for (index, request) in requests.iter().enumerate() {
            let position = request.position;
            let length = position.min(WINDOW);
            let base = request.history.pages.pages[0].address() as u64;
            for row in addresses
                .as_chunks::<641>()
                .0
                .iter()
                .skip(index)
                .step_by(count)
            {
                assert_eq!(row[0] as usize, length + BLOCK);
                for past in position - length..position {
                    let offset = ((LAYERS - 1) * 2 * WINDOW + past % (2 * WINDOW))
                        * HEAD
                        * size_of::<half::bf16>();
                    assert_eq!(row[1 + past % WINDOW], base + offset as u64);
                }
                for item in 0..BLOCK {
                    assert_eq!(
                        row[1 + length + item],
                        batch
                            .keys
                            .address
                            .wrapping_add((item * count + index) * HEAD)
                            as u64
                    );
                }
            }
        }
    }
    for count in [1, 8, 32] {
        for width in [1, 3, 5] {
            let mut outputs = vec![(0, [0; BLOCK], [0.; BLOCK]); count];
            let mut requests: Vec<_> = outputs
                .iter_mut()
                .enumerate()
                .map(|(index, (proposed, tokens, scores))| DraftRequest {
                    history: &histories[index],
                    anchor: (index % 3) as u32,
                    position: positions[index % positions.len()],
                    candidates: &mut tokens[..width],
                    conditional_acceptance: &mut scores[..width],
                    proposed,
                })
                .collect();
            let mut times = Vec::new();
            for trial in 0..6 {
                let start = std::time::Instant::now();
                batch.run(
                    &draft.parameters,
                    &angles,
                    &mut requests,
                    |_, batch, predictions| {
                        assert_eq!(predictions, count * width);
                        assert_eq!(batch.streams.batch, predictions);
                        matrix.forward(
                            &draft.parameters.plan,
                            weight.address,
                            &batch.input,
                            &mut batch.logits,
                            predictions * WIDTH,
                        )?;
                        Ok(())
                    },
                )?;
                if trial > 0 {
                    times.push(start.elapsed().as_micros());
                }
                for request in &requests {
                    assert_eq!(*request.proposed, width);
                    for position in 0..width {
                        assert_eq!(
                            request.candidates[position],
                            request.anchor + 1 + position as u32
                        );
                        assert!(
                            (request.conditional_acceptance[position] - 0.7310586).abs() < 1e-6
                        );
                    }
                }
            }
            assert!(batch.graphs.contains_key(&(count, width)));
            times.sort();
            println!("DSpark prefix {count} {width} {times:?}");
        }
    }
    Ok(())
}
