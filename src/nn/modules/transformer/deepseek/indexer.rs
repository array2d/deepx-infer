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

#[cfg(feature = "parallel-residual")]
struct LocalSearch {
    staging: Option<IndexStaging>,
    peer: Option<PeerSearch>,
}

#[cfg(feature = "parallel-residual")]
struct IndexStaging {
    records: DeviceBuffer<u64>,
    keys: DeviceBuffer<u32>,
}

#[cfg(feature = "parallel-residual")]
struct PeerSearch {
    queries: DeviceBuffer,
    scores: DeviceBuffer,
}
pub(super) struct Indexer {
    #[cfg(feature = "parallel-residual")]
    local: std::collections::BTreeMap<i32, LocalSearch>,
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

    // Use the same partition rule when reserving storage and recording
    // the graph. Only rank zero's rows belong in the primary score buffer.
    pub(super) fn primary_rows(
        placement: CacheDevices,
        batch: usize,
        extent: usize,
        sharded: bool,
    ) -> usize {
        if cfg!(feature = "parallel-residual")
            && sharded
            && placement.ranks().len() == 8
            && matches!(batch, 4096 | 8192 | 16384)
            && extent <= 4 * SEGMENT_ROWS
            && placement.index_parallel_minimum > 0
            && batch >= placement.index_parallel_minimum
        {
            batch / 8
        } else {
            batch
        }
    }

    #[cfg(test)]
    fn reserve(&mut self, batch: usize, extent: usize) -> Result<bool> {
        self.reserve_rows(batch, extent, batch)
    }

    pub(super) fn reserve_rows(
        &mut self,
        batch: usize,
        extent: usize,
        rows: usize,
    ) -> Result<bool> {
        let scores = Self::score_count(rows, extent);
        if batch * HEADS > self.weights.size {
            *self = Self::with_scores(batch, scores)?;
        } else if scores > self.scores.size {
            self.scores = DeviceBuffer::new(scores)?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    pub(super) fn new(batch: usize, extent: usize) -> Result<Self> {
        Self::with_scores(batch, Self::score_count(batch, extent))
    }

    fn with_scores(batch: usize, scores: usize) -> Result<Self> {
        Ok(Self {
            #[cfg(feature = "parallel-residual")]
            local: Default::default(),
            queries: DeviceBuffer::new(batch * HEADS * WIDTH)?,
            weights: DeviceBuffer::new(batch * HEADS)?,
            candidates: DeviceBuffer::new(batch * CANDIDATE_GROUPS)?,
            selected: DeviceBuffer::new(batch * SELECTED_ROWS)?,
            scores: DeviceBuffer::new(scores)?,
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
        #[cfg(feature = "parallel-residual")] shards: Option<&super::mixing::Shards>,
    ) -> Result<()> {
        let root = format!("layers/{}/attn/indexer", inputs.layer);
        #[cfg(feature = "parallel-residual")]
        let local = shards.filter(|_| {
            matches!(inputs.batch, 8192 | 16384)
                && inputs.extent <= 4 * SEGMENT_ROWS
                && placement.index_parallel_minimum > 0
                && inputs.batch >= placement.index_parallel_minimum
                && matches!(
                    inputs
                        .projections
                        .plan
                        .kernel(HEADS * WIDTH, LATENT, 1, inputs.batch / 8),
                    (1.., 0)
                )
        });
        #[cfg(feature = "parallel-residual")]
        let distributed = local.is_some();
        #[cfg(not(feature = "parallel-residual"))]
        let distributed = false;
        if !distributed {
            let elements = inputs.batch * LATENT;
            inputs.projections.project_batch(
                recording,
                "index_q",
                &format!("{root}/wq_b"),
                latent,
                &mut self.queries,
                elements,
            )?;
        }
        #[cfg(feature = "parallel-residual")]
        if let Some(shards) = shards {
            shards.index_scores(
                recording,
                inputs.batch / 8,
                inputs.projections,
                inputs.layer,
                self.weights.address,
            )?;
        }
        #[cfg(feature = "parallel-residual")]
        let primary = shards.is_none();
        #[cfg(not(feature = "parallel-residual"))]
        let primary = true;
        if primary {
            inputs.projections.project(
                &format!("{root}/weights_proj"),
                hidden,
                &mut self.weights,
                inputs.batch * experts::WIDTH,
            )?;
        }
        if !distributed {
            check(unsafe {
                prepare_index_queries(
                    self.queries.address,
                    self.weights.address,
                    inputs.rotations,
                    inputs.records,
                    inputs.batch as i32,
                )
            })?;
        }
        #[cfg(feature = "inference-profile")]
        recording.section("gpu_attention_index_query_and_wait")?;
        // The score matrix is private scratch. Reuse local memory for
        // every scoring pass, keeping only persistent candidates on rank 0.
        #[cfg(feature = "parallel-residual")]
        let rows = Self::primary_rows(
            placement,
            inputs.batch,
            inputs.extent,
            inputs.projections.prefill.residual.get().is_some(),
        );
        #[cfg(feature = "parallel-residual")]
        if rows < inputs.batch {
            anyhow::ensure!(
                self.scores.size >= Self::score_count(rows, inputs.extent),
                "insufficient sharded index score storage"
            );
            let weight = local
                .map(|_| {
                    inputs
                        .projections
                        .shard_weight(&format!("{root}/wq_b"), &placement.ranks()[1..])
                })
                .transpose()?;
            let previous = recording.last();
            let mut done = [previous; 8];
            for (rank, &device) in placement.ranks().iter().enumerate() {
                recording.resume(previous);
                cuda_memory::on_device(device, || {
                    let first = rank * rows;
                    // Size peer buffers for the largest resident graph. Growing the
                    // root query storage also drops the local map and cached graphs.
                    let capacity = self.weights.size / HEADS / 8;
                    let query = self.queries.address.wrapping_add(first * HEADS * WIDTH);
                    // Borrow the original index unless the deployment explicitly
                    // opts into a measured NVLink reuse benefit for this shape.
                    if let std::collections::btree_map::Entry::Vacant(slot) =
                        self.local.entry(device)
                    {
                        slot.insert(LocalSearch {
                            staging: if std::env::var("DEEPX_INFER_STAGE_INDEX").as_deref()
                                == Ok("1")
                            {
                                Some(IndexStaging {
                                    records: DeviceBuffer::new(
                                        2 * 1024 + 8 * super::index::TABLE_SIZE,
                                    )?,
                                    keys: DeviceBuffer::new(
                                        4 * 4 * SEGMENT_ROWS * (super::index::KEY_BYTES / 4),
                                    )?,
                                })
                            } else {
                                None
                            },
                            peer: if rank == 0 {
                                None
                            } else {
                                Some(PeerSearch {
                                    queries: DeviceBuffer::new(capacity * HEADS * WIDTH)?,
                                    scores: DeviceBuffer::new(Self::score_count(
                                        capacity,
                                        4 * SEGMENT_ROWS,
                                    ))?,
                                })
                            },
                        });
                    }
                    let scratch = &self.local[&device];
                    let (q, scores) = if let Some(peer) = &scratch.peer {
                        anyhow::ensure!(
                            peer.queries.size >= rows * HEADS * WIDTH
                                && peer.scores.size >= Self::score_count(rows, inputs.extent),
                            "insufficient peer index storage"
                        );
                        // A peer projection writes directly into its final buffer.
                        // Otherwise the primary already holds the prepared query.
                        (
                            if distributed {
                                peer.queries.address
                            } else {
                                query
                            },
                            peer.scores.address,
                        )
                    } else {
                        (query, self.scores.address)
                    };
                    if let (Some(shards), Some(w)) = (local, weight) {
                        let mut chain = KernelChain {
                            graph: recording.graph,
                            previous: recording.last(),
                        };
                        anyhow::ensure!(
                            inputs.projections.prefill.append(
                                &mut chain,
                                "local_index",
                                w,
                                w.wrapping_add(HEADS * WIDTH * LATENT),
                                shards.index_latent(rank, rows).address,
                                q,
                                (HEADS * WIDTH).try_into()?,
                                LATENT.try_into()?,
                                rows.try_into()?,
                                1,
                                false,
                                false,
                            )?,
                            "local index projection"
                        );
                        recording.resume(chain.previous);
                        check(unsafe {
                            prepare_index_queries(
                                q,
                                self.weights.address.add(first * HEADS),
                                inputs.rotations,
                                inputs.records.add(2 * first),
                                rows.try_into()?,
                            )
                        })?;
                    }
                    let mut records = inputs.records.wrapping_add(2 * first);
                    if let Some(stage) = &scratch.staging
                        && rows == 1024
                    {
                        let mut last = recording.last();
                        check(unsafe {
                            super::prefill::append_stage_index(
                                recording.graph,
                                &mut last,
                                records,
                                stage.records.address,
                                stage.keys.address,
                                inputs.source,
                                inputs.ratio,
                                rows.try_into()?,
                                inputs.extent.try_into()?,
                            )
                        })?;
                        recording.resume(last);
                        records = stage.records.address;
                    }
                    check(unsafe {
                        select_index_history(
                            records,
                            q,
                            self.weights.address.add(first * HEADS),
                            scores,
                            self.candidates.address.add(first * CANDIDATE_GROUPS),
                            self.selected.address.add(first * SELECTED_ROWS),
                            rows.try_into()?,
                            inputs.ratio,
                            inputs.source,
                            SOURCES.contains(&inputs.layer).into(),
                            inputs.extent.try_into()?,
                        )
                    })?;
                    done[rank] = recording.last();
                    Ok(())
                })?;
            }
            return recording.join(&done);
        }
        anyhow::ensure!(
            self.scores.size >= Self::score_count(inputs.batch, inputs.extent),
            "insufficient index score storage"
        );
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
