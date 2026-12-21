use super::{experts::WIDTH, projection::VOCABULARY};
use crate::{
    rwkernel::{
        distribute_vocabulary_input, merge_vocabulary_candidates, project_vocabulary_partition,
        select_vocabulary_candidate,
    },
    storage::{
        DeviceMapping,
        cuda_graph::Recording,
        cuda_memory::{self, DeviceBuffer, check},
    },
};
use anyhow::{Result, ensure};

const PARTITIONS: usize = 8;
pub(super) const ROWS: usize = VOCABULARY / PARTITIONS;
const ELEMENTS: usize = ROWS * WIDTH;

struct Shard {
    device: i32,
    weight: DeviceMapping,
    workspace: DeviceMapping,
}

pub(super) enum VocabularyOutput<'a> {
    Greedy(&'a mut DeviceBuffer<u32>),
    Sampling,
    Draft(&'a [DeviceMapping]),
}

pub(super) struct ParallelVocabulary {
    primary: i32,
    shards: Vec<Shard>,
    candidates: DeviceBuffer<u64>,
}

impl ParallelVocabulary {
    pub(super) fn new(devices: &[i32], weight: &DeviceMapping) -> Result<Self> {
        ensure!(
            devices.len() == PARTITIONS,
            "vocabulary requires eight devices"
        );
        let primary = devices[0];
        cuda_memory::select(primary)?;
        let peers = devices[1..]
            .iter()
            .copied()
            .filter(|&device| device != primary)
            .collect::<Vec<_>>();
        weight.share(&peers)?;
        let mut shards = Vec::with_capacity(PARTITIONS - 1);
        for (rank, &device) in devices.iter().enumerate().skip(1) {
            cuda_memory::select(device)?;
            let destination = DeviceMapping::allocate(ELEMENTS)?;
            let start = weight.address().wrapping_add(rank * ELEMENTS);
            cuda_memory::copy_shard(&destination, 0, &[(start.cast(), destination.bytes())])?;
            shards.push(Shard {
                device,
                weight: destination,
                workspace: DeviceMapping::allocate(WIDTH + ROWS)?,
            });
        }
        cuda_memory::select(primary)?;
        Ok(Self {
            primary,
            shards,
            candidates: DeviceBuffer::new(PARTITIONS)?,
        })
    }

    pub(super) fn reserve(&mut self, scored: usize) -> Result<()> {
        for shard in &mut self.shards {
            cuda_memory::select(shard.device)?;
            shard.workspace = DeviceMapping::allocate(scored * (WIDTH + ROWS))?;
        }
        cuda_memory::select(self.primary)?;
        self.candidates = DeviceBuffer::new(PARTITIONS * scored)?;
        Ok(())
    }

    pub(super) fn draft_inputs(&self, rows: usize) -> Result<Vec<DeviceMapping>> {
        let mut inputs = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            cuda_memory::select(shard.device)?;
            inputs.push(DeviceMapping::allocate(rows * WIDTH)?);
        }
        cuda_memory::select(self.primary)?;
        Ok(inputs)
    }

    pub(super) fn project(
        &self,
        recording: &Recording,
        weight: &DeviceMapping,
        source: &DeviceBuffer,
        output: &mut DeviceBuffer,
        scored: usize,
        target: VocabularyOutput<'_>,
    ) -> Result<()> {
        let fork = recording.last();
        let mut completed = [std::ptr::null_mut(); PARTITIONS];
        let count = scored.try_into()?;
        let elements = scored * WIDTH;
        let stride = match target {
            VocabularyOutput::Greedy(_) => ROWS,
            VocabularyOutput::Sampling | VocabularyOutput::Draft(_) => VOCABULARY,
        };
        ensure!(
            source.size >= elements && output.size >= scored * stride,
            "vocabulary shape"
        );
        for (rank, node) in completed.iter_mut().enumerate() {
            let (matrix, input, logits) = if rank == 0 {
                (weight.address(), source.address, output.address)
            } else {
                let shard = &self.shards[rank - 1];
                cuda_memory::select(shard.device)?;
                recording.resume(fork);
                let input = match target {
                    VocabularyOutput::Draft(inputs) => inputs[rank - 1].address(),
                    _ => shard.workspace.address(),
                };
                let logits = match target {
                    VocabularyOutput::Greedy(_) => input.wrapping_add(elements),
                    _ => output.address.wrapping_add(rank * ROWS),
                };
                check(unsafe {
                    distribute_vocabulary_input(source.address, input, elements.try_into()?)
                })?;
                (shard.weight.address(), input, logits)
            };
            check(unsafe {
                project_vocabulary_partition(matrix, input, logits, count, stride as i32)
            })?;
            if matches!(target, VocabularyOutput::Greedy(_)) {
                check(unsafe {
                    select_vocabulary_candidate(
                        logits,
                        self.candidates.address.add(rank * scored),
                        count,
                        ROWS as i32,
                        (VOCABULARY - rank * ROWS) as i32,
                    )
                })?;
            }
            *node = recording.last();
        }
        cuda_memory::select(self.primary)?;
        recording.join(&completed)?;
        if let VocabularyOutput::Greedy(tokens) = target {
            check(unsafe {
                merge_vocabulary_candidates(
                    self.candidates.address,
                    tokens.address,
                    count,
                    VOCABULARY as i32,
                )
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        nn::Workspace,
        rwkernel::{project_vocabulary, select_greedy_tokens},
        storage::cuda_graph::Graph,
    };

    fn verify_vocabulary(devices: &[i32]) -> Result<()> {
        cuda_memory::select(devices[0])?;
        let mut weight = DeviceMapping::allocate(VOCABULARY * WIDTH)?;
        let mut tile = vec![0.0; 160 * WIDTH];
        for start in (0..VOCABULARY).step_by(160) {
            tile.fill(0.0);
            for (index, row) in tile.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let token = start + index;
                row[token / ROWS] = (token % ROWS + 1) as f32;
            }
            weight.upload(start * WIDTH, &tile)?;
        }
        let mut parallel = ParallelVocabulary::new(devices, &weight)?;
        let mut work = Workspace::new(64 * ROWS)?;
        let full = DeviceBuffer::new(64 * VOCABULARY)?;
        let mut sampled = DeviceBuffer::new(64 * VOCABULARY)?;
        let mut draft = DeviceBuffer::new(64 * VOCABULARY)?;
        let inputs = parallel.draft_inputs(64)?;
        let mut proposals = DeviceBuffer::mapped(64)?;
        let mut reference = DeviceBuffer::mapped(64)?;
        let mut tokens = DeviceBuffer::mapped(64)?;
        for scored in [1, 4, 7, 8, 9, 16, 17, 24, 31, 32, 33, 48, 63, 64] {
            parallel.reserve(scored)?;
            let count = scored as i32;
            let graph = Graph::define(|recording| {
                check(unsafe {
                    project_vocabulary(weight.address(), work.input.address, full.address, count)
                })?;
                check(unsafe {
                    select_greedy_tokens(full.address, reference.address, count, VOCABULARY as i32)
                })?;
                parallel.project(
                    recording,
                    &weight,
                    &work.input,
                    &mut work.output,
                    scored,
                    VocabularyOutput::Greedy(&mut tokens),
                )?;
                parallel.project(
                    recording,
                    &weight,
                    &work.input,
                    &mut sampled,
                    scored,
                    VocabularyOutput::Sampling,
                )?;
                parallel.project(
                    recording,
                    &weight,
                    &work.input,
                    &mut draft,
                    scored,
                    VocabularyOutput::Draft(&inputs),
                )?;
                check(unsafe {
                    select_greedy_tokens(draft.address, proposals.address, count, VOCABULARY as i32)
                })
            })?;
            for turn in 0..2 {
                let mut input = vec![0.0; scored * WIDTH];
                for (index, row) in input.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                    let rank = (index + turn) % PARTITIONS;
                    row[rank] = 1.0;
                    match (turn, index) {
                        (1, 0) => row.fill(0.0),
                        (1, 1) => row[PARTITIONS - 1] = 1.0,
                        (1, 2) => row[rank] = f32::NAN,
                        (1, 3) => row[rank] = f32::MAX,
                        (1, 4) => row[rank] = -f32::MAX,
                        _ => (),
                    }
                }
                work.input.upload(0, &input)?;
                graph.launch()?;
                let bits = |buffer: &DeviceBuffer| -> Result<Vec<f32>> {
                    buffer.download(scored * VOCABULARY)
                };
                let reference_scores = bits(&full)?;
                for output in [&sampled, &draft] {
                    let values = bits(output)?;
                    assert!(
                        values
                            .iter()
                            .zip(&reference_scores)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                let selected = tokens.host_mut(scored)?;
                assert_eq!(selected, reference.host_mut(scored)?);
                assert_eq!(selected, proposals.host_mut(scored)?);
                for (index, &token) in selected.iter().enumerate() {
                    let expected = match (turn, index) {
                        (1, 0) => 0,
                        (1, 2..=4) => VOCABULARY,
                        _ => ((index + turn) % PARTITIONS + 1) * ROWS - 1,
                    };
                    assert_eq!(token as usize, expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires one CUDA device with 6 GiB free"]
    fn eight_vocabulary_shards_match_full_projection() -> Result<()> {
        verify_vocabulary(&[0; PARTITIONS])
    }

    #[test]
    #[ignore = "requires eight CUDA devices with all-to-all peer access"]
    fn eight_devices_match_full_vocabulary() -> Result<()> {
        let devices = [0, 1, 2, 3, 4, 5, 6, 7];
        cuda_memory::connect(&devices)?;
        verify_vocabulary(&devices)
    }
}
