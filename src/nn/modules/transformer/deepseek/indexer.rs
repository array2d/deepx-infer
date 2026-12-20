use super::{
    attention::{HEAD, LATENT},
    computation::quantize_vector,
    experts,
    index::{HEADS, WIDTH},
    projection::{Projections, SOURCES},
};
use crate::storage::cuda_memory::{DeviceBuffer, check};
use anyhow::Result;

pub(crate) use crate::rwkernel::select_index_history;
use crate::rwkernel::{prepare_index_keys, prepare_index_queries};

pub(super) const CONTEXT: usize = 1 << 20;

pub(super) struct Indexer {
    queries: DeviceBuffer,
    weights: DeviceBuffer,
    candidates: DeviceBuffer<i32>,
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
    pub extent: usize,
    pub ratio: i32,
    pub source: i32,
}

impl Indexer {
    pub(super) fn new(batch: usize) -> Result<Self> {
        Ok(Self {
            queries: DeviceBuffer::new(batch * HEADS * WIDTH)?,
            weights: DeviceBuffer::new(batch * HEADS)?,
            candidates: DeviceBuffer::new(batch * 2048)?,
            selected: DeviceBuffer::new(batch * super::index::SELECTED_ROWS)?,
            scores: DeviceBuffer::new(batch * (CONTEXT / 8))?,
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
                self.queries.address,
                self.weights.address,
                self.scores.address,
                self.candidates.address,
                self.selected.address,
                inputs.batch as i32,
                inputs.ratio,
                inputs.source,
                SOURCES.contains(&inputs.layer).into(),
                inputs.extent as i32,
            )
        })
    }
}

#[cfg(test)]
mod verification;
