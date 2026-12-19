use super::{DSpark, HEAD, LAYERS, TokenBlock, WIDTH, WINDOW, normalize, quantize, rotate_heads};
use crate::{
    nn::modules::{activation::DeviceHistory, transformer::DraftHistory},
    storage::{
        DeviceMapping,
        cuda_memory::{DeviceBuffer, check},
    },
};
use anyhow::Result;

unsafe extern "C" {
    fn capture_streams(hidden: *const f32, result: *mut f32, batch: i32, layer: i32) -> i32;
    fn store_draft_keys(keys: *const f32, records: *const u64, batch: i32, layer: i32) -> i32;
}

pub(in super::super) struct History {
    records: DeviceBuffer<u64>,
    captured: DeviceBuffer,
    projected: DeviceBuffer,
    keys: DeviceBuffer,
}

fn window(start: usize) -> Result<DraftHistory> {
    let cache = DeviceMapping::allocate(LAYERS * 2 * WINDOW * HEAD)?;
    Ok(DraftHistory {
        pages: DeviceHistory::new(vec![cache], LAYERS, HEAD)?,
        start,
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
            for position in block.positions() {
                *rows.next().unwrap() = [address, position as u64];
            }
        }
        Ok(resized)
    }

    pub(in super::super) fn capture(
        &self,
        hidden: &DeviceBuffer,
        batch: usize,
        layer: usize,
    ) -> Result<()> {
        check(unsafe {
            capture_streams(
                hidden.address,
                self.captured.address,
                batch.try_into()?,
                layer.try_into()?,
            )
        })
    }
}

impl DSpark {
    pub(in super::super) fn captures(block: &TokenBlock<'_>) -> bool {
        block.configuration.speculative_tokens > 0 && block.remaining_prompt < WINDOW
    }
    pub(in super::super) fn update(&mut self, batch: usize, angles: &DeviceBuffer) -> Result<()> {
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
            normalize(
                &history.keys,
                parameters.address(&format!("{root}.kv_norm.weight")),
                batch,
                HEAD,
            )?;
            check(unsafe {
                rotate_heads(
                    history.keys.address,
                    angles.address,
                    history.records.address,
                    batch.try_into()?,
                    1,
                    1.,
                    0,
                )
            })?;
            check(unsafe {
                store_draft_keys(
                    history.keys.address,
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
    use super::{BLOCK, DraftRequest, Graph, Plan, Store, VOCABULARY};
    use crate::{nn::modules::linear::project, storage::cuda_memory::download_bytes};
    let path = std::env::var("INKSTONE_BENCHMARK_STORE")?;
    let mut store = Store::open(std::path::Path::new(&path))?;
    let mut draft = DSpark::open(&mut store, 0, Plan::default())?.unwrap();
    let mut history = window(0)?;
    let cache = &mut history.pages.pages[0];
    cache.upload(0, &vec![0.; cache.elements()])?;
    let base = cache.address() as u64;
    let mut angles = DeviceBuffer::new(64)?;
    angles.upload(0, &super::rotations(0, false))?;
    let mut hidden = DeviceBuffer::new(4 * WIDTH)?;
    hidden.upload(0, &vec![1.; 4 * WIDTH])?;
    draft
        .history
        .records
        .host_mut(2)?
        .copy_from_slice(&[base, 0]);
    let update = Graph::define(|_| {
        for index in 0..LAYERS {
            draft.history.capture(&hidden, 1, index)?;
        }
        draft.update(1, &angles)
    })?;
    update.launch()?;
    assert_eq!(
        draft.history.captured.download(3 * WIDTH)?,
        vec![1.; 3 * WIDTH]
    );
    let mut values = vec![0f32; cache.elements()];
    download_bytes(cache, bytemuck::cast_slice_mut(&mut values))?;
    for layer in values.as_chunks::<{ 2 * WINDOW * HEAD }>().0 {
        assert!(layer[0] > 20. && layer[0] < 24. && layer[1..].iter().all(|&value| value == 0.));
    }
    draft.streams.embedding.host_mut(BLOCK * WIDTH)?.fill(1.);
    let mut weight = DeviceBuffer::new(VOCABULARY * 32)?;
    weight.upload(0, &vec![0.; weight.size])?;
    draft.graph = Some(Graph::define(|recording| {
        draft.record(recording, |input, logits| {
            check(unsafe {
                project(
                    weight.address,
                    input.address,
                    logits.address,
                    VOCABULARY as i32,
                    32,
                    BLOCK as i32,
                )
            })
        })
    })?);
    for position in [1usize, 127, 128, 129, 134, 130, 255, 256, 257, 1048570] {
        let anchor = (position % 3) as u32;
        let mut candidates = [0; BLOCK];
        let mut confidence = [0.; BLOCK];
        let count = draft.run(DraftRequest {
            history: &history,
            anchor,
            position,
            candidates: &mut candidates,
            conditional_acceptance: &mut confidence,
        })?;
        assert_eq!(count, BLOCK);
        assert_eq!(candidates, [1, 2, 3, 4, 5].map(|item| item + anchor));
        assert!(
            confidence
                .iter()
                .all(|&value| (value - 0.7310586).abs() < 1e-6)
        );
        let routes = draft.routes.download(BLOCK * 6)?;
        for route in routes.as_chunks::<6>().0 {
            for (index, pair) in route.as_chunks::<2>().0.iter().enumerate() {
                assert_eq!(pair[0], index as f32);
                assert!((pair[1] - 0.5).abs() < 1e-6);
            }
        }
        let addresses = draft.addresses.download(BLOCK * 641)?;
        let length = position.min(WINDOW);
        for row in addresses.as_chunks::<641>().0 {
            assert_eq!(row[0] as usize, length + BLOCK);
            for past in position - length..position {
                let offset = ((LAYERS - 1) * 2 * WINDOW + past % (2 * WINDOW)) * HEAD * 4;
                assert_eq!(row[1 + past % WINDOW], base + offset as u64);
            }
            for item in 0..BLOCK {
                assert_eq!(
                    row[1 + length + item],
                    draft.keys.address.wrapping_add(item * HEAD) as u64
                );
            }
        }
    }
    Ok(())
}
