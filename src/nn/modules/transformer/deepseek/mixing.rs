use super::{
    attention::normalize_projection,
    engram,
    experts::{LAYERS, WIDTH},
    projection::Projections,
    text::vector,
};
use crate::storage::{
    Store,
    cuda_graph::{Handle, Recording},
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;

pub(super) const COEFFICIENTS: usize = 24;

use crate::rwkernel::{
    collapse_streams, draft_head_inputs, expand_and_collapse_streams, expand_streams,
    inject_engram, mix_coefficients, mixing_squared_norm,
};

pub(super) struct Streams<Parameter = DeviceBuffer> {
    pub(super) hidden: DeviceBuffer,
    pub(super) embedding: DeviceBuffer,
    coefficients: DeviceBuffer,
    parameters: Parameter,
    gains: Parameter,
    indices: DeviceBuffer<i32>,
    pub(super) batch: usize,
    scored: usize,
    #[cfg(feature = "prefill-cublas")]
    pub(super) ordered_rms: bool,
}

pub(super) fn fused_input(stage: usize) -> bool {
    stage > 0 && stage < 2 * LAYERS && (stage % 2 == 1 || !engram::LAYERS.contains(&(stage / 2)))
}

impl Streams {
    pub(super) fn load(store: &mut Store) -> Result<Self> {
        let mut parameters = Vec::new();
        let mut gains = Vec::new();
        for layer in 0..LAYERS {
            for name in ["attn", "ffn"] {
                for (part, length) in [("scale", 3), ("base", COEFFICIENTS)] {
                    let key = format!("deepseek/layers/{layer}/hc_{name}_{part}");
                    let data = store.weight_page(&key, 0)?;
                    anyhow::ensure!(data.len() == length * 4, "invalid mixing parameter {key}");
                    parameters.extend_from_slice(bytemuck::cast_slice::<_, f32>(data));
                }
                gains.extend(vector(
                    store,
                    &format!("layers/{layer}/{name}_norm/weight"),
                    WIDTH,
                )?);
            }
        }
        gains.extend(vector(store, "norm/weight", WIDTH)?);
        let upload = |data: &[f32]| -> Result<DeviceBuffer> {
            let mut buffer = DeviceBuffer::new(data.len())?;
            buffer.upload(0, data)?;
            Ok(buffer)
        };
        Self::new(1, upload(&parameters)?, upload(&gains)?)
    }

    // Sharded prefill scores directly from its owners. Only reserve the
    // primary residuals needed by a subsequent decode. A larger unsharded
    // batch invalidates graph pointers before these buffers can move.
    pub(super) fn reserve_primary(&mut self, rows: usize) -> Result<()> {
        if rows * 4 * WIDTH > self.hidden.size {
            let hidden = DeviceBuffer::new(rows * 4 * WIDTH)?;
            self.coefficients = DeviceBuffer::new(rows * (COEFFICIENTS + 1))?;
            self.hidden = hidden;
        }
        Ok(())
    }

    pub(super) fn begin(
        &mut self,
        store: &mut Store,
        weights: &crate::weight::Weights,
        blocks: &[super::super::TokenBlock<'_>],
    ) -> Result<usize> {
        self.batch = blocks.iter().map(|block| block.tokens.len()).sum();
        self.scored = 0;
        if self.batch > self.indices.size {
            self.embedding = DeviceBuffer::mapped(self.batch * WIDTH)?;
            self.indices = DeviceBuffer::mapped(self.batch)?;
        }
        let indices = self.indices.host_mut(self.batch)?;
        let embedding = self.embedding.host_mut(self.batch * WIDTH)?;
        let parallel = cfg!(feature = "prefill-cublas") && self.batch >= 2048;
        #[cfg(feature = "prefill-cublas")]
        if parallel {
            weights.embedding_rows(
                store,
                "deepseek/embed/weight",
                blocks.iter().flat_map(|x| x.tokens.iter().copied()),
                embedding,
            )?;
        }
        let mut rows = embedding.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate();
        for block in blocks {
            for (index, &token) in block.tokens.iter().enumerate() {
                let (sample, row) = rows.next().unwrap();
                if !parallel {
                    weights.embedding_into(store, "deepseek/embed/weight", token as usize, row)?;
                }
                if index >= block.score_from {
                    indices[self.scored] = sample.try_into()?;
                    self.scored += 1;
                }
            }
        }
        measure!("embedding_input", self.batch * WIDTH * size_of::<f32>());
        measure!("score_indices", self.scored * size_of::<i32>());
        Ok(self.scored)
    }

    pub(super) fn inject(&mut self, projection: &DeviceBuffer, gate: &DeviceBuffer) -> Result<()> {
        check(unsafe {
            inject_engram(
                self.hidden.address,
                projection.address,
                gate.address,
                self.batch.try_into()?,
            )
        })
    }

    pub(super) fn prepare_input(
        &mut self,
        recording: &Recording,
        output: &mut DeviceBuffer,
        stage: usize,
    ) -> Result<Handle> {
        let final_stage = stage == LAYERS * 2;
        let rows = if final_stage { self.scored } else { self.batch };
        if !fused_input(stage) {
            check(unsafe {
                collapse_streams(
                    self.embedding.address,
                    self.hidden.address,
                    self.coefficients.address,
                    self.indices.address,
                    output.address,
                    self.batch.try_into()?,
                    rows.try_into()?,
                    (stage == 0).into(),
                    final_stage.into(),
                )
            })?;
        }
        let collapsed = recording.last();
        check(unsafe {
            normalize_projection(
                output.address,
                self.gains.address.add(stage * WIDTH),
                rows.try_into()?,
                WIDTH as i32,
            )
        })?;
        Ok(collapsed)
    }

    pub(super) fn mix(
        &mut self,
        recording: &Recording,
        projections: &Projections,
        stage: usize,
        name: &str,
    ) -> Result<()> {
        let elements = self.batch * 4 * WIDTH;
        self.update(
            recording,
            self.parameters.address.wrapping_add(stage * 27),
            |hidden, output| {
                projections.project(name, hidden, output, elements)?;
                Ok(())
            },
        )
    }
}

impl Streams<()> {
    pub(super) fn draft_head_inputs(
        &self,
        update: &DeviceBuffer,
        gain: *const f32,
        confidence: &mut DeviceBuffer,
        vocabulary: &mut DeviceBuffer,
    ) -> Result<()> {
        check(unsafe {
            draft_head_inputs(
                self.hidden.address,
                self.coefficients.address,
                update.address,
                gain,
                confidence.address,
                vocabulary.address,
                self.batch.try_into()?,
            )
        })
    }
}

impl<Parameter> Streams<Parameter> {
    pub(super) fn new(batch: usize, parameters: Parameter, gains: Parameter) -> Result<Self> {
        Ok(Self {
            hidden: DeviceBuffer::new(batch * 4 * WIDTH)?,
            embedding: DeviceBuffer::mapped(batch * WIDTH)?,
            coefficients: DeviceBuffer::new(batch * (COEFFICIENTS + 1))?,
            parameters,
            gains,
            indices: DeviceBuffer::mapped(batch)?,
            batch,
            scored: 0,
            #[cfg(feature = "prefill-cublas")]
            ordered_rms: false,
        })
    }

    pub(super) fn update(
        &mut self,
        recording: &Recording,
        parameters: *const f32,
        project: impl FnOnce(&DeviceBuffer, &mut DeviceBuffer) -> Result<()>,
    ) -> Result<()> {
        let fork = recording.last();
        let batch = self.batch.try_into()?;
        let norms = unsafe { self.coefficients.address.add(self.batch * COEFFICIENTS) };
        #[cfg(feature = "prefill-cublas")]
        let direct = self.ordered_rms && batch >= 1024 && batch % 8 == 0;
        #[cfg(not(feature = "prefill-cublas"))]
        let direct = false;
        #[cfg(feature = "prefill-cublas")]
        if direct {
            let mut last = fork;
            check(unsafe {
                super::prefill::append_ordered_rms(
                    recording.graph,
                    &mut last,
                    self.hidden.address,
                    norms,
                    batch,
                )
            })?;
            recording.resume(last);
        }
        if !direct {
            check(unsafe { mixing_squared_norm(self.hidden.address, norms, batch) })?;
        }
        let reduced = recording.last();
        recording.resume(fork);
        project(&self.hidden, &mut self.coefficients)?;
        recording.join(&[reduced, recording.last()])?;
        check(unsafe { mix_coefficients(norms, self.coefficients.address, parameters, batch) })
    }

    pub(super) fn expand(
        &mut self,
        update: &DeviceBuffer,
        next: Option<&mut DeviceBuffer>,
    ) -> Result<()> {
        measure!("mix_output");
        let hidden = self.hidden.address;
        let coefficients = self.coefficients.address;
        let batch = self.batch.try_into()?;
        check(unsafe {
            match next {
                Some(output) => expand_and_collapse_streams(
                    hidden,
                    coefficients,
                    update.address,
                    output.address,
                    batch,
                ),
                None => expand_streams(hidden, coefficients, update.address, batch),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        inference::configuration::Configuration,
        nn::modules::{linear::project, transformer::TokenBlock},
        storage::{
            cuda_graph::Graph,
            session::{Layout, Restoration, Session},
        },
        weight::Source,
    };

    #[test]
    fn primary_residuals_grow_only_for_unsharded_rows() -> Result<()> {
        let mut streams = Streams::new(1, DeviceBuffer::new(27)?, DeviceBuffer::new(WIDTH)?)?;
        let decoded = crate::inference::configuration::ACTIVE_LIMIT;
        streams.batch = 16384;
        streams.reserve_primary(decoded)?;
        let address = streams.hidden.address;
        assert_eq!(streams.hidden.size, decoded * 4 * WIDTH);
        streams.reserve_primary(1)?;
        assert_eq!(address, streams.hidden.address);
        streams.reserve_primary(320)?;
        assert_eq!(streams.hidden.size, 320 * 4 * WIDTH);
        assert_eq!(streams.coefficients.size, 320 * (COEFFICIENTS + 1));
        Ok(())
    }

    #[test]
    fn embedding_engram_and_output_require_separate_inputs() {
        let boundaries: Vec<_> = (0..=2 * LAYERS)
            .filter(|&stage| !fused_input(stage))
            .collect();
        assert_eq!(boundaries, [0, 2, 28, 80]);
    }

    #[test]
    fn mapped_boundaries_preserve_batch_order_and_storage() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let mut store = Store::open(directory.path())?;
        let mut data = vec![half::bf16::ONE.to_bits(); WIDTH * 2];
        data[WIDTH..].fill(half::bf16::NEG_ONE.to_bits());
        let mut source = Source::default();
        source.import_matrix(
            bytemuck::cast_slice(&data),
            "deepseek/embed/weight",
            [2, WIDTH],
            safetensors::Dtype::BF16,
        )?;
        let weights = source.publish(&mut store)?;
        let layout = Layout {
            layers: 1,
            stride: 128,
            element: crate::storage::session::CacheElement::Float32E8M23,
            restoration: Restoration::CommonPrefix,
        };
        let mut session = Session::start(&mut store, "boundary", &[1], 6, layout, false)?;
        let configuration = Configuration::default();
        let mut history = None;
        let mut streams = Streams::new(1, DeviceBuffer::new(27)?, DeviceBuffer::new(WIDTH)?)?;
        let mut matrix = DeviceBuffer::new(4 * WIDTH)?;
        matrix.upload(0, &[1.; 4 * WIDTH])?;
        streams.gains.upload(0, &[2.; WIDTH])?;
        let mut collapsed = DeviceBuffer::new(3 * WIDTH)?;
        let mut logits = DeviceBuffer::mapped(6)?;
        let output = logits.address;
        let mut blocks = [TokenBlock {
            session: &mut session,
            configuration: &configuration,
            tokens: &[1, 0, 1],
            score_from: 1,
            transient_prompt: None,
            draft_prompt_remaining: None,
            draft_history: &mut history,
        }];
        streams.begin(&mut store, &weights, &blocks)?;
        streams.reserve_primary(streams.batch)?;
        let graph = Graph::define(|recording| {
            let fork = streams.prepare_input(recording, &mut collapsed, 0)?;
            let normalized = recording.last();
            recording.resume(fork);
            check(unsafe {
                project(
                    matrix.address,
                    streams.hidden.address,
                    output,
                    1,
                    (4 * WIDTH) as i32,
                    3,
                )
            })?;
            let hidden = recording.last();
            recording.resume(normalized);
            check(unsafe {
                project(
                    matrix.address,
                    collapsed.address,
                    output.add(3),
                    1,
                    WIDTH as i32,
                    3,
                )
            })?;
            recording.join(&[hidden, recording.last()])
        })?;
        let mut verify = |streams: &mut Streams, sign: f32| -> Result<()> {
            graph.launch()?;
            assert_eq!(logits.address, output);
            assert_eq!(streams.indices.host_mut(2)?, &[1, 2]);
            let value = sign * WIDTH as f32;
            assert_eq!(
                logits.host_mut(6)?,
                &[4., -4., 4., 2., -2., 2.].map(|factor| value * factor)
            );
            Ok(())
        };
        verify(&mut streams, -1.)?;
        blocks[0].tokens = &[0, 1, 0];
        streams.begin(&mut store, &weights, &blocks)?;
        verify(&mut streams, 1.)
    }
}

#[cfg(feature = "parallel-residual")]
mod sharded;
#[cfg(feature = "parallel-residual")]
pub(super) use sharded::Shards;
