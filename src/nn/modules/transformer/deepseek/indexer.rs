use super::{
    attention::{HEAD, LATENT},
    computation::quantize_vector,
    experts,
    index::{HEADS, KEY_BYTES, WIDTH},
    projection::{Projections, SOURCES},
};
use crate::storage::cuda_memory::{DeviceBuffer, check};
use anyhow::Result;

unsafe extern "C" {
    fn prepare_index_keys(
        keys: *mut f32,
        gain: *const f32,
        rotations: *const f32,
        records: *const u64,
        tables: *const u64,
        batch: i32,
        offset: i32,
        source: i32,
    ) -> i32;
    fn select_index_history(
        records: *const u64,
        tables: *const u64,
        queries: *const f32,
        weights: *const f32,
        scores: *mut f32,
        selected: *mut i32,
        batch: i32,
        ratio: i32,
        source: i32,
    ) -> i32;
    fn prepare_index_queries(
        queries: *mut f32,
        weights: *mut f32,
        rotations: *const f32,
        records: *const u64,
        batch: i32,
    ) -> i32;
}

pub(super) const CONTEXT: usize = 4096;
pub(super) const ROW_BYTES: usize = KEY_BYTES * SOURCES.len();

pub(super) struct Indexer {
    queries: DeviceBuffer,
    weights: DeviceBuffer,
    pub(super) tables: DeviceBuffer<u64>,
    pub(super) selected: DeviceBuffer<i32>,
    scores: DeviceBuffer,
    latent: DeviceBuffer,
    projected: DeviceBuffer,
}

pub(super) struct Inputs<'a> {
    pub projections: &'a Projections,
    pub layer: usize,
    pub batch: usize,
    pub rotations: *const f32,
    pub records: *const u64,
    pub ratio: i32,
    pub source: i32,
}

impl Indexer {
    pub(super) fn new(batch: usize) -> Result<Self> {
        Ok(Self {
            queries: DeviceBuffer::new(batch * HEADS * WIDTH)?,
            weights: DeviceBuffer::new(batch * HEADS)?,
            tables: DeviceBuffer::mapped(batch)?,
            selected: DeviceBuffer::new(batch * super::index::SELECTED_ROWS)?,
            scores: DeviceBuffer::new(batch * CONTEXT)?,
            latent: DeviceBuffer::new(batch * LATENT)?,
            projected: DeviceBuffer::new(batch * WIDTH)?,
        })
    }

    pub(super) fn key(&mut self, inputs: &Inputs<'_>, compressed: &DeviceBuffer) -> Result<()> {
        let layer = inputs.layer;
        inputs.projections.project(
            &format!("layers/{layer}/attn/indexer/wk"),
            compressed,
            &mut self.projected,
            inputs.batch * HEAD,
        )?;
        check(unsafe {
            prepare_index_keys(
                self.projected.address,
                inputs.projections.index_gain(layer),
                inputs.rotations,
                inputs.records,
                self.tables.address,
                inputs.batch as i32,
                inputs.ratio - 1,
                inputs.source,
            )
        })
    }

    pub(super) fn query(
        &mut self,
        inputs: &Inputs<'_>,
        hidden: &DeviceBuffer,
        latent: &DeviceBuffer,
    ) -> Result<()> {
        let root = format!("layers/{}/attn/indexer", inputs.layer);
        let elements = inputs.batch * LATENT;
        check(unsafe { quantize_vector(latent.address, self.latent.address, elements as i32) })?;
        inputs.projections.project(
            &format!("{root}/wq_b"),
            &self.latent,
            &mut self.queries,
            elements,
        )?;
        inputs.projections.project(
            &format!("{root}/weights_proj"),
            hidden,
            &mut self.weights,
            inputs.batch * experts::WIDTH,
        )?;
        check(unsafe {
            prepare_index_queries(
                self.queries.address,
                self.weights.address,
                inputs.rotations,
                inputs.records,
                inputs.batch as i32,
            )
        })?;
        check(unsafe {
            select_index_history(
                inputs.records,
                self.tables.address,
                self.queries.address,
                self.weights.address,
                self.scores.address,
                self.selected.address,
                inputs.batch as i32,
                inputs.ratio,
                inputs.source,
            )
        })
    }
}

#[cfg(test)]
mod verification;
