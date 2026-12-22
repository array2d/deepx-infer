use super::{
    attention::{HEAD, LATENT},
    experts,
    index::{HEADS, SEGMENT_ROWS, SELECTED_ROWS, WIDTH},
    projection::{Projections, SOURCES},
};
use crate::storage::{
    cuda_graph::{KernelChain, Recording},
    cuda_memory::{self, DeviceBuffer, check},
    session::CacheDevices,
};
use anyhow::Result;

pub(crate) use crate::rwkernel::select_index_history;
use crate::rwkernel::{
    append_index_segment, index_score_stride, prepare_index_queries, select_index_groups,
    store_index_keys,
};

const CANDIDATE_GROUPS: usize = 2048;

pub(crate) struct IndexSearch<'a> {
    pub records: *const u64,
    pub queries: &'a DeviceBuffer,
    pub weights: &'a DeviceBuffer,
    pub scores: &'a DeviceBuffer,
    pub candidates: &'a DeviceBuffer<i32>,
    pub selected: &'a DeviceBuffer<i32>,
    pub batch: i32,
    pub ratio: i32,
    pub source: i32,
    pub extent: usize,
}

impl IndexSearch<'_> {
    pub(crate) fn select(
        &self,
        recording: &Recording,
        placement: CacheDevices,
        write_candidates: bool,
    ) -> Result<()> {
        let rows = self.extent / self.ratio as usize;
        let segmented = write_candidates && rows > SEGMENT_ROWS;
        if segmented {
            let previous = recording.last();
            let mut dependencies = Vec::with_capacity(rows.div_ceil(SEGMENT_ROWS));
            for number in 0..rows.div_ceil(SEGMENT_ROWS) {
                let rank = placement.shared_rank(self.source as usize, number);
                let mut chain = KernelChain {
                    graph: recording.graph,
                    previous,
                };
                cuda_memory::on_device(placement.ranks()[rank], || {
                    check(unsafe {
                        append_index_segment(
                            &mut chain,
                            self.records,
                            self.queries.address,
                            self.weights.address,
                            self.scores.address,
                            self.candidates.address,
                            self.batch,
                            self.ratio,
                            self.source,
                            number as i32,
                        )
                    })
                })?;
                dependencies.push(chain.previous);
            }
            recording.join(&dependencies)?;
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_index_segments")?;
            check(unsafe {
                select_index_groups(
                    self.records,
                    self.scores.address,
                    self.candidates.address,
                    self.selected.address,
                    self.batch,
                    self.ratio,
                    self.source,
                    1,
                )
            })?;
            #[cfg(feature = "inference-profile")]
            recording.section("gpu_attention_index_candidates")?;
        }
        let batch = self.batch as usize;
        let candidates = write_candidates && !segmented;
        let minimum = placement.index_parallel_minimum;
        let partitions = placement.ranks().len().min(batch);
        if minimum == 0 || batch < minimum || partitions == 1 {
            return self.select_rows(0..batch, candidates);
        }
        let previous = recording.last();
        let mut dependencies = [previous; 8];
        for (rank, dependency) in dependencies[..partitions].iter_mut().enumerate() {
            let start = rank * batch / partitions;
            let end = (rank + 1) * batch / partitions;
            *dependency = cuda_memory::on_device(placement.ranks()[rank], || {
                recording.resume(previous);
                self.select_rows(start..end, candidates)?;
                Ok(recording.last())
            })?;
        }
        recording.join(&dependencies[..partitions])
    }

    fn select_rows(&self, rows: std::ops::Range<usize>, write_candidates: bool) -> Result<()> {
        let first = rows.start;
        check(unsafe {
            select_index_history(
                self.records.add(first * 2),
                self.queries.address.add(first * HEADS * WIDTH),
                self.weights.address.add(first * HEADS),
                self.scores
                    .address
                    .add(Indexer::score_count(first, self.extent)),
                self.candidates.address.add(first * CANDIDATE_GROUPS),
                self.selected.address.add(first * SELECTED_ROWS),
                rows.len() as i32,
                self.ratio,
                self.source,
                write_candidates.into(),
                self.extent as i32,
            )
        })
    }
}

pub(super) struct Indexer {
    queries: DeviceBuffer,
    weights: DeviceBuffer,
    candidates: DeviceBuffer<i32>,
    pub(super) selected: DeviceBuffer<i32>,
    scores: DeviceBuffer,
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
    fn score_count(batch: usize, extent: usize) -> usize {
        batch * unsafe { index_score_stride(extent as i32) as usize }
    }

    pub(super) fn reserve(&mut self, batch: usize, extent: usize) -> Result<bool> {
        let scores = Self::score_count(batch, extent);
        if batch * HEADS > self.weights.size {
            *self = Self::new(batch, extent)?;
        } else if scores > self.scores.size {
            self.scores = DeviceBuffer::new(scores)?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    pub(super) fn new(batch: usize, extent: usize) -> Result<Self> {
        Ok(Self {
            queries: DeviceBuffer::new(batch * HEADS * WIDTH)?,
            weights: DeviceBuffer::new(batch * HEADS)?,
            candidates: DeviceBuffer::new(batch * CANDIDATE_GROUPS)?,
            selected: DeviceBuffer::new(batch * SELECTED_ROWS)?,
            scores: DeviceBuffer::new(Self::score_count(batch, extent))?,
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
            store_index_keys(
                self.projected.address,
                inputs.projections.index_gain(layer),
                inputs.rotations,
                inputs.records,
                inputs.batch as i32,
                inputs.source,
            )
        })
    }

    pub(super) fn query(
        &mut self,
        recording: &Recording,
        placement: CacheDevices,
        inputs: &Inputs<'_>,
        hidden: &DeviceBuffer,
        latent: &DeviceBuffer,
    ) -> Result<()> {
        let root = format!("layers/{}/attn/indexer", inputs.layer);
        let elements = inputs.batch * LATENT;
        inputs
            .projections
            .project(&format!("{root}/wq_b"), latent, &mut self.queries, elements)?;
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
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_attention_index_query_and_wait")?;
        IndexSearch {
            records: inputs.records,
            queries: &self.queries,
            weights: &self.weights,
            scores: &self.scores,
            candidates: &self.candidates,
            selected: &self.selected,
            batch: inputs.batch as i32,
            ratio: inputs.ratio,
            source: inputs.source,
            extent: inputs.extent,
        }
        .select(recording, placement, SOURCES.contains(&inputs.layer))
    }
}

#[cfg(test)]
mod verification;
