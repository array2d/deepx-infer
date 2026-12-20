use super::{experts::WIDTH, projection::VOCABULARY};
use crate::{
    nn::Workspace,
    rwkernel::{
        distribute_vocabulary_input, merge_vocabulary_candidates, project_vocabulary_shard,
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

    pub(super) fn select(
        &self,
        recording: &Recording,
        weight: &DeviceMapping,
        work: &mut Workspace,
        tokens: &mut DeviceBuffer<u32>,
        scored: usize,
    ) -> Result<()> {
        let fork = recording.last();
        let mut completed = [std::ptr::null_mut(); PARTITIONS];
        let count = scored.try_into()?;
        for (rank, node) in completed.iter_mut().enumerate() {
            let (matrix, input, logits) = if rank == 0 {
                (weight.address(), work.input.address, work.output.address)
            } else {
                let shard = &self.shards[rank - 1];
                cuda_memory::select(shard.device)?;
                recording.resume(fork);
                let input = shard.workspace.address();
                let elements = scored * WIDTH;
                check(unsafe {
                    distribute_vocabulary_input(work.input.address, input, elements.try_into()?)
                })?;
                (shard.weight.address(), input, input.wrapping_add(elements))
            };
            check(unsafe { project_vocabulary_shard(matrix, input, logits, count) })?;
            check(unsafe {
                select_vocabulary_candidate(
                    logits,
                    self.candidates.address.add(rank * scored),
                    count,
                    ROWS as i32,
                    (VOCABULARY - rank * ROWS) as i32,
                )
            })?;
            *node = recording.last();
        }
        cuda_memory::select(self.primary)?;
        recording.join(&completed)?;
        check(unsafe {
            merge_vocabulary_candidates(
                self.candidates.address,
                tokens.address,
                count,
                VOCABULARY as i32,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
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
                parallel.select(recording, &weight, &mut work, &mut tokens, scored)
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
                let selected = tokens.host_mut(scored)?;
                assert_eq!(selected, reference.host_mut(scored)?);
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
