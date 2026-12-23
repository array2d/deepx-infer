// Keep the four residual streams on the GPU that owns each token. Only the
// normalized attention inputs and the final scored state need gathering.
use super::super::{
    attention::Attention,
    index,
    prefill::{append_latent, append_mapped_engram},
    projection::SOURCES,
};
use super::*;
use crate::rwkernel::{distribute_attention_queries, quantize_vector};
use crate::rwkernel::{distribute_vocabulary_input, project_mixing};
use crate::storage::cuda_graph::KernelChain;
use crate::storage::{DeviceMapping, cuda_memory};
use std::collections::BTreeMap;

struct Shard {
    device: i32,
    streams: Streams<()>,
    index_weights: BTreeMap<usize, DeviceMapping>,
    weights: Vec<std::rc::Rc<DeviceMapping>>,
    gain: DeviceBuffer,
    input: DeviceBuffer,
    attention: DeviceBuffer,
    tmp: DeviceBuffer,
    projected: DeviceBuffer,
}

impl Shard {
    fn packed_hidden(&self) -> *mut u16 {
        // Engram owns the entire buffer only at an unfused boundary.
        // Otherwise the first 1280 FP32 columns per row hold query latents.
        let rows = self.streams.batch;
        let offset = rows * super::super::attention::LATENT;
        debug_assert!(offset + rows * 4 * WIDTH / 2 <= self.projected.size);
        self.projected.address.wrapping_add(offset).cast()
    }
}

#[derive(Default)]
pub(in super::super) struct Shards {
    peers: Vec<i32>,
    groups: BTreeMap<usize, Vec<Shard>>,
}

impl Shards {
    pub(in super::super) fn reserve(
        &mut self,
        devices: &[i32],
        p: &Projections,
        root: &Streams,
        rows: usize,
    ) -> Result<()> {
        if self.groups.contains_key(&rows) {
            return Ok(());
        }
        self.peers = devices[1..].to_vec();
        let mut shards = Vec::new();
        for stage in 0..2 * LAYERS {
            p.mixing_weight(stage).share(&devices[1..])?;
        }
        for (rank, &device) in devices.iter().enumerate() {
            shards.push(cuda_memory::on_device(device, || {
                let mut weights = Vec::new();
                for stage in 0..2 * LAYERS {
                    let source = p.mixing_weight(stage);
                    let w = if let Some(group) = self.groups.values().next() {
                        group[rank].weights[stage].clone()
                    } else {
                        let w = DeviceMapping::allocate_bytes(source.bytes())?;
                        cuda_memory::copy_shard(
                            &w,
                            0,
                            &[(source.address().cast(), source.bytes())],
                        )?;
                        std::rc::Rc::new(w)
                    };
                    weights.push(w);
                }
                let gain = DeviceBuffer::<f32>::new(root.gains.size)?;
                unsafe {
                    cuda_memory::copy_device(
                        gain.address.cast(),
                        root.gains.address.cast(),
                        root.gains.size * 4,
                    )?
                };
                cuda_memory::synchronize()?;
                let mut streams = Streams::new(rows, (), ())?;
                streams.ordered_rms = true;
                Ok(Shard {
                    device,
                    streams,
                    index_weights: BTreeMap::new(),
                    weights,
                    gain,
                    tmp: DeviceBuffer::new(rows * 6144)?,
                    // Engram and the latent plus packed residuals have disjoint lifetimes.
                    projected: DeviceBuffer::new(rows * 5 * WIDTH / 2)?,
                    input: DeviceBuffer::new(rows * WIDTH)?,
                    attention: DeviceBuffer::new(rows * WIDTH)?,
                })
            })?);
        }
        self.groups.insert(rows, shards);
        Ok(())
    }

    fn each(
        &mut self,
        r: &Recording,
        rows: usize,
        mut run: impl FnMut(usize, &mut Shard) -> Result<()>,
    ) -> Result<()> {
        let fork = r.last();
        let mut completed = [std::ptr::null_mut(); 8];
        for (rank, s) in self.groups.get_mut(&rows).unwrap().iter_mut().enumerate() {
            r.resume(fork);
            cuda_memory::on_device(s.device, || run(rank, s))?;
            completed[rank] = r.last();
        }
        r.join(&completed)
    }

    // The normalized latent projection is live until wo_b. It is already
    // on the rank that scores this token's index candidates.
    pub(in super::super) fn index_latent(&self, rank: usize, rows: usize) -> &DeviceBuffer {
        &self.groups[&rows][rank].projected
    }

    // Reuse the local, normalized input before the residual update.
    // Only 32 per-head factors per row need to cross devices.
    pub(in super::super) fn index_scores(
        &self,
        r: &Recording,
        rows: usize,
        p: &Projections,
        layer: usize,
        scores: *mut f32,
    ) -> Result<()> {
        let fork = r.last();
        let mut done = [fork; 8];
        for (rank, s) in self.groups[&rows].iter().enumerate() {
            r.resume(fork);
            cuda_memory::on_device(s.device, || {
                let w = if rank == 0 {
                    p.index_score_weight(layer)
                } else {
                    &s.index_weights[&layer]
                };
                check(unsafe {
                    crate::rwkernel::project(
                        w.address(),
                        s.input.address,
                        scores.add(rank * rows * index::HEADS),
                        index::HEADS as i32,
                        WIDTH as i32,
                        rows.try_into()?,
                    )
                })?;
                done[rank] = r.last();
                Ok(())
            })?;
        }
        r.join(&done)
    }

    pub(in super::super) fn destinations(&self, rows: usize, attention: bool) -> [u64; 8] {
        std::array::from_fn(|i| {
            let s = &self.groups[&rows][i];
            if attention {
                s.attention.address as u64
            } else {
                s.input.address as u64
            }
        })
    }

    pub(in super::super) fn inject(
        &mut self,
        r: &Recording,
        rows: usize,
        p: &Projections,
        index: usize,
        src: *const u8,
        gate: &DeviceBuffer,
    ) -> Result<()> {
        let w = p.shard_weight(
            &format!("layers/{}/engram/wkv", engram::LAYERS[index]),
            &self.peers,
        )?;
        self.each(r, rows, |rank, s| {
            let mut chain = KernelChain {
                graph: r.graph,
                previous: r.last(),
            };
            let len = rows * 6144;
            check(unsafe {
                append_mapped_engram(
                    r.graph,
                    &mut chain.previous,
                    src.add(rank * len),
                    s.tmp.address.cast(),
                    len.try_into()?,
                    (8 * len + rank * len / 32 - rank * len).try_into()?,
                    1,
                )
            })?;
            anyhow::ensure!(
                p.prefill.append(
                    &mut chain,
                    "local_engram",
                    w,
                    w.wrapping_add(5 * WIDTH * 6144),
                    s.tmp.address,
                    s.projected.address,
                    25600,
                    6144,
                    rows.try_into()?,
                    1,
                    true,
                    true,
                )?,
                "sharded Engram"
            );
            r.resume(chain.previous);
            check(unsafe {
                crate::rwkernel::inject_engram_bf16(
                    s.streams.hidden.address,
                    s.projected.address.cast(),
                    gate.address,
                    rows.try_into()?,
                )
            })
        })
    }

    pub(in super::super) fn queries(
        &mut self,
        r: &Recording,
        rows: usize,
        p: &Projections,
        layer: usize,
        a: &Attention,
        window_only: bool,
    ) -> Result<[Handle; 8]> {
        let mut keys_ready = [std::ptr::null_mut(); 8];
        let q = (!window_only)
            .then(|| p.shard_weight(&format!("layers/{layer}/attn/wq_a"), &self.peers))
            .transpose()?;
        let k = p.shard_weight(&format!("layers/{layer}/attn/wkv"), &self.peers)?;
        let index_weight = if !window_only && a.indexer.is_some() && index::LAYERS.contains(&layer)
        {
            let source = p.index_score_weight(layer);
            source.share(&self.peers)?;
            Some(source)
        } else {
            None
        };
        self.each(r, rows, |rank, s| {
            if rank != 0
                && let Some(source) = index_weight
                && let std::collections::btree_map::Entry::Vacant(entry) =
                    s.index_weights.entry(layer)
            {
                let w = DeviceMapping::allocate_bytes(source.bytes())?;
                cuda_memory::copy_shard(&w, 0, &[(source.address().cast(), source.bytes())])?;
                entry.insert(w);
            }
            let n = rows.try_into()?;
            let start = rank * rows;
            if window_only {
                // The preceding FFN already collapsed the residual streams.
                // Only normalize the inputs for Wkv, with no mixing update.
                debug_assert!(fused_input(2 * layer));
                check(unsafe {
                    normalize_projection(
                        s.input.address,
                        s.gain.address.add(2 * layer * WIDTH),
                        n,
                        WIDTH as i32,
                    )
                })?;
            }
            let packed = n >= 1024;
            if !packed {
                check(unsafe {
                    quantize_vector(s.input.address, s.tmp.address, (rows * WIDTH).try_into()?)
                })?;
            }
            let mut chain = KernelChain {
                graph: r.graph,
                previous: r.last(),
            };
            if packed {
                check(unsafe {
                    super::super::prefill::append_pack_activations(
                        r.graph,
                        &mut chain.previous,
                        s.input.address.cast(),
                        std::ptr::null(),
                        s.tmp.address.cast(),
                        (rows * WIDTH).try_into()?,
                    )
                })?;
            }
            let keys = (k, 512, a.keys.address.wrapping_add(start * 512));
            let query = q.map(|w| (w, 1280, s.projected.address));
            for (i, (w, channels, dst)) in std::iter::once(keys).chain(query).enumerate() {
                // Keep small local projections on the native tensor-core
                // path to avoid a shape-dependent cuBLAS reduction.
                if !packed {
                    check(unsafe {
                        crate::rwkernel::append_grouped(
                            &mut chain,
                            w,
                            w.add(channels * WIDTH),
                            s.tmp.address,
                            dst,
                            channels.try_into()?,
                            5120,
                            1,
                            n,
                            1,
                            128,
                            0,
                        )
                    })?;
                } else {
                    anyhow::ensure!(
                        p.prefill.append(
                            &mut chain,
                            "local_attention",
                            w,
                            w.wrapping_add(channels * WIDTH),
                            s.tmp.address,
                            dst,
                            channels.try_into()?,
                            5120,
                            n,
                            1,
                            packed,
                            false,
                        )?,
                        "sharded Q/KV"
                    );
                }
                // Wkv is first on both paths. Its destination is independent
                // of the latent query and the two projections only read tmp.
                if i == 0 {
                    keys_ready[rank] = chain.previous;
                }
            }
            r.resume(chain.previous);
            if window_only {
                return Ok(());
            }
            let packed_primary = a
                .parallel
                .packed_primary_latent(p, layer, (rows * 8).try_into()?);
            let dest = a.parallel.latent_destinations(start, packed_primary);
            check(unsafe {
                distribute_attention_queries(
                    s.projected.address,
                    a.query_gain.address.add(layer * 1280),
                    &dest,
                    n,
                    1,
                )
            })?;
            chain.previous = r.last();
            check(unsafe {
                append_latent(
                    r.graph,
                    &mut chain.previous,
                    s.projected.address,
                    dest.as_ptr(),
                    n,
                    if packed_primary { 2 } else { 4 },
                )
            })?;
            r.resume(chain.previous);
            Ok(())
        })?;
        Ok(keys_ready)
    }

    pub(in super::super) fn prepare(
        &mut self,
        r: &Recording,
        root: &Streams,
        stage: usize,
        output: &DeviceBuffer,
    ) -> Result<Handle> {
        let rows = root.batch / 8;
        let n = rows.try_into()?;
        // Coefficients are read only at expand. Overlap their projection
        // with the independent normalized attention or expert branch.
        let mut mixing = [std::ptr::null_mut(); 8];
        self.each(r, rows, |rank, s| {
            let x = s.input.address;
            if !fused_input(stage) {
                check(unsafe {
                    collapse_streams(
                        root.embedding.address.add(rank * rows * WIDTH),
                        s.streams.hidden.address,
                        s.streams.coefficients.address,
                        s.streams.indices.address,
                        x,
                        n,
                        n,
                        (stage == 0).into(),
                        0,
                    )
                })?;
            }
            let fork = r.last();
            let weights = s.weights[stage].address();
            let parameters = root.parameters.address.wrapping_add(stage * 27);
            if n >= 1024 && fused_input(stage) {
                let mut last = fork;
                let c = s.streams.coefficients.address;
                check(unsafe {
                    super::super::prefill::append_residual_mixing(
                        r.graph,
                        &mut last,
                        weights,
                        s.packed_hidden(),
                        c,
                        n,
                    )
                })?;
                r.resume(last);
                check(unsafe { mix_coefficients(c.add(rows * COEFFICIENTS), c, parameters, n) })?;
            } else {
                s.streams.update(r, parameters, |h, c| {
                    check(unsafe { project_mixing(weights, h.address, c.address, n) })
                })?;
            }
            mixing[rank] = r.last();
            r.resume(fork);
            check(unsafe {
                normalize_projection(x, s.gain.address.add(stage * WIDTH), n, WIDTH as i32)
            })?;
            if stage % 2 == 0 && SOURCES.contains(&(stage / 2)) {
                check(unsafe {
                    distribute_vocabulary_input(
                        x,
                        output.address.add(rank * rows * WIDTH),
                        (rows * WIDTH).try_into()?,
                    )
                })?;
            }
            Ok(())
        })?;
        let normalized = r.last();
        r.join(&mixing)?;
        let ready = r.last();
        r.resume(normalized);
        Ok(ready)
    }

    pub(in super::super) fn prepare_output(
        &self,
        r: &Recording,
        root: &Streams,
        output: &DeviceBuffer,
    ) -> Result<()> {
        let rows = root.batch / 8;
        let group = &self.groups[&rows];
        let hidden: [_; 8] = std::array::from_fn(|i| group[i].streams.hidden.address.cast_const());
        let coefficients: [_; 8] =
            std::array::from_fn(|i| group[i].streams.coefficients.address.cast_const());
        let scored = root.scored.try_into()?;
        let mut last = r.last();
        check(unsafe {
            super::super::prefill::append_selected_residuals(
                r.graph,
                &mut last,
                hidden.as_ptr(),
                coefficients.as_ptr(),
                root.indices.address,
                output.address,
                rows.try_into()?,
                scored,
            )
        })?;
        r.resume(last);
        check(unsafe {
            normalize_projection(
                output.address,
                root.gains.address.add(2 * LAYERS * WIDTH),
                scored,
                WIDTH as i32,
            )
        })
    }

    pub(in super::super) fn expand(
        &mut self,
        r: &Recording,
        root: &Streams,
        stage: usize,
        layers: usize,
        output: &DeviceBuffer,
    ) -> Result<()> {
        let rows = root.batch / 8;
        let n = rows.try_into()?;
        self.each(r, rows, |rank, s| {
            let h = s.streams.hidden.address;
            let c = s.streams.coefficients.address;
            let (update, next) = if stage % 2 == 0 {
                (s.attention.address, s.input.address)
            } else {
                (s.input.address, s.attention.address)
            };
            if n >= 1024 {
                let fused = fused_input(stage + 1);
                let mut last = r.last();
                check(unsafe {
                    super::super::prefill::append_residual_expand(
                        r.graph,
                        &mut last,
                        h,
                        s.packed_hidden(),
                        c,
                        update.cast(),
                        if fused { next } else { std::ptr::null_mut() },
                        n,
                        fused_input(stage).into(),
                        (stage % 2 == 0).into(),
                    )
                })?;
                r.resume(last);
                if fused && stage % 2 == 1 {
                    std::mem::swap(&mut s.input, &mut s.attention);
                }
            } else if stage % 2 == 0 {
                // The row-local wo_b GEMM produced BF16 directly. Its following
                // expert input always uses the fused expand and collapse.
                debug_assert!(fused_input(stage + 1));
                check(unsafe {
                    crate::rwkernel::expand_and_collapse_streams_bf16(h, c, update.cast(), next, n)
                })?;
            } else if fused_input(stage + 1) {
                check(unsafe { expand_and_collapse_streams(h, c, update, next, n) })?;
                std::mem::swap(&mut s.input, &mut s.attention);
            } else {
                check(unsafe { expand_streams(h, c, update, n) })?;
            }
            // Full-depth outputs stay on their owners until the score graph.
            if stage + 1 == 2 * layers && layers < LAYERS {
                check(unsafe {
                    distribute_vocabulary_input(
                        s.input.address,
                        output.address.add(rank * rows * WIDTH),
                        (rows * WIDTH).try_into()?,
                    )
                })?;
            }
            Ok(())
        })
    }
}
