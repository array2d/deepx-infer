use super::Sampler;
use crate::storage::cuda_memory::{DeviceBuffer, check};
use anyhow::{Result, ensure};
use rand::Rng;

use crate::rwkernel::{sample_token, sampling_storage};

pub struct DeviceSampling {
    occurrences: DeviceBuffer<[u32; 2]>,
    allowed: DeviceBuffer<u64>,
    keys: DeviceBuffer<u64>,
    sorted: DeviceBuffer<u64>,
    cumulative: DeviceBuffer<f64>,
    result: DeviceBuffer<u32>,
    storage: DeviceBuffer<u8>,
}

impl DeviceSampling {
    pub(crate) fn new(vocabulary: usize) -> Result<Self> {
        let mut bytes = 0;
        check(unsafe { sampling_storage(vocabulary.try_into()?, &mut bytes) })?;
        Ok(Self {
            occurrences: DeviceBuffer::new(vocabulary)?,
            allowed: DeviceBuffer::new(vocabulary)?,
            keys: DeviceBuffer::new(vocabulary)?,
            sorted: DeviceBuffer::new(vocabulary)?,
            cumulative: DeviceBuffer::new(vocabulary)?,
            result: DeviceBuffer::mapped(crate::inference::configuration::ACTIVE_LIMIT)?,
            storage: DeviceBuffer::new(bytes)?,
        })
    }

    pub(super) fn draw(
        &mut self,
        sampler: &mut Sampler,
        logits: &mut DeviceBuffer,
        row: usize,
    ) -> Result<u32> {
        self.enqueue(sampler, logits, row, 0)?;
        let token = self.results(1)?[0];
        sampler.accept(token);
        Ok(token)
    }

    pub(in crate::inference) fn draw_batch<'request>(
        &mut self,
        logits: &mut DeviceBuffer,
        samplers: impl Iterator<Item = &'request mut Sampler>,
    ) -> Result<&[u32]> {
        let mut rows = 0;
        for sampler in samplers {
            self.enqueue(sampler, logits, rows, rows)?;
            rows += 1;
        }
        self.results(rows)
    }

    fn results(&mut self, rows: usize) -> Result<&[u32]> {
        measure!("logits_output", rows * size_of::<u32>());
        let tokens = self.result.host_mut(rows)?;
        ensure!(
            tokens
                .iter()
                .all(|&token| (token as usize) < self.keys.size),
            "invalid logits"
        );
        Ok(tokens)
    }

    fn enqueue(
        &mut self,
        sampler: &mut Sampler,
        logits: &mut DeviceBuffer,
        row: usize,
        slot: usize,
    ) -> Result<()> {
        let vocabulary = self.keys.size;
        assert!(slot < self.result.size);
        ensure!(row < logits.size / vocabulary, "invalid sampling row");
        if !sampler.counts.is_empty() {
            let counts: Vec<_> = sampler
                .counts
                .iter()
                .map(|(&token, &count)| [token, count as u32])
                .collect();
            self.occurrences.upload(0, &counts)?;
        }
        let count = match &sampler.grammar {
            Some(grammar) => {
                sampler.candidates.clear();
                grammar.candidates(&mut sampler.candidates);
                self.allowed
                    .upload(0, bytemuck::cast_slice(&sampler.candidates))?;
                sampler.candidates.len()
            }
            None => vocabulary,
        };
        ensure!(count > 0, "no allowed tokens");
        let (limit, temperature, uniform) = if sampler.temperature == 0.0 {
            (1, 1.0, 0.0)
        } else {
            (
                count.min(sampler.limit),
                sampler.temperature,
                sampler.random.random::<f64>(),
            )
        };
        check(unsafe {
            sample_token(
                logits.address.add(row * vocabulary),
                vocabulary.try_into()?,
                self.occurrences.address,
                sampler.counts.len().try_into()?,
                sampler.repetition_penalty,
                sampler.presence_penalty,
                sampler.frequency_penalty,
                self.allowed.address,
                sampler.grammar.is_some().into(),
                count.try_into()?,
                limit.try_into()?,
                temperature,
                sampler.minimum.ln() * temperature as f64,
                sampler.mass,
                uniform,
                self.keys.address,
                self.sorted.address,
                self.cumulative.address,
                self.result.address.add(slot),
                self.storage.address,
                self.storage.size,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::configuration::{ACTIVE_LIMIT, Configuration};
    use crate::nn::modules::transformer::Logits;

    fn independent_rows() -> Result<(DeviceSampling, DeviceBuffer, Vec<f32>)> {
        let vocabulary = 129_280;
        let device = DeviceSampling::new(vocabulary)?;
        let logits = DeviceBuffer::new(ACTIVE_LIMIT * vocabulary)?;
        let scores: Vec<_> = (0..logits.size)
            .map(|index| ((index * 313) % 997) as f32 / 113. - 4.)
            .collect();
        Ok((device, logits, scores))
    }

    #[test]
    fn independent_rows_match_serial_sampling() -> Result<()> {
        let (mut device, mut logits, scores) = independent_rows()?;
        let vocabulary = device.keys.size;
        let requests = || {
            (0..ACTIVE_LIMIT as u64)
                .map(|seed| {
                    let configuration = Configuration {
                        seed,
                        temperature: (seed % 3) as f32,
                        frequency_penalty: (seed % 2) as f32,
                        ..Configuration::default()
                    };
                    Sampler::new(&configuration, &[], None)
                })
                .collect::<Vec<_>>()
        };
        let mut serial = requests();
        let mut batched = requests();
        for rows in [32, 8, 2, 33, 63, 64, 32] {
            logits.upload(0, &scores)?;
            let expected = serial[..rows]
                .iter_mut()
                .enumerate()
                .map(|(row, sampler)| device.draw(sampler, &mut logits, row))
                .collect::<Result<Vec<_>>>()?;
            logits.upload(0, &scores)?;
            let mut selected =
                Logits::Selected(device.draw_batch(&mut logits, batched[..rows].iter_mut())?);
            for (row, token) in expected.into_iter().enumerate() {
                assert_eq!(batched[row].draw_at(&mut selected, row, vocabulary)?, token);
                assert_eq!(batched[row].counts, serial[row].counts);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn independent_sampling_latency() -> Result<()> {
        let configuration = crate::modelloader::benchmark_defaults(1_048_576)?;
        let (mut device, mut logits, scores) = independent_rows()?;
        let vocabulary = device.keys.size;
        logits.upload(0, &scores)?;
        for rows in [2, 8, 32] {
            let mut tokens = [[[0; ACTIVE_LIMIT]; 32]; 2];
            for trial in 0..14 {
                for mode in [trial % 2, 1 - trial % 2] {
                    let mut requests: Vec<_> = (0..rows)
                        .map(|_| Sampler::new(&configuration, &[], None))
                        .collect();
                    let start = std::time::Instant::now();
                    for iteration in &mut tokens[mode] {
                        let mut output = match mode {
                            0 => Logits::Device(&mut device, &mut logits, rows),
                            _ => Logits::Selected(
                                device.draw_batch(&mut logits, requests.iter_mut())?,
                            ),
                        };
                        for (row, sampler) in requests.iter_mut().enumerate() {
                            iteration[row] = sampler.draw_at(&mut output, row, vocabulary)?;
                        }
                    }
                    let microseconds = start.elapsed().as_secs_f64() * 1e6 / 32.;
                    println!(
                        "independent-sampling rows={rows} trial={trial} batched={} microseconds={microseconds}",
                        mode == 1
                    );
                }
                assert_eq!(tokens[0], tokens[1]);
            }
        }
        Ok(())
    }

    #[test]
    fn device_matches_seeded_sampling_and_penalties() -> Result<()> {
        for vocabulary in [17, 129_280, 152_064] {
            let mut device = DeviceSampling::new(vocabulary)?;
            let mut logits = DeviceBuffer::new(2 * vocabulary)?;
            let mut scores = vec![0.; vocabulary];
            let sampling = [
                (0., 1, 1., 0.),
                (0.6, 11, 0.78, 0.1),
                (1.3, usize::MAX, 1., 0.),
                (1., 512, 0.9, 1.),
            ]
            .into_iter()
            .map(|(temperature, top_k, top_p, min_p)| Configuration {
                temperature,
                top_k,
                top_p,
                min_p,
                seed: 73,
                repetition_penalty: 1.2,
                presence_penalty: 0.35,
                frequency_penalty: 0.15,
                ..Configuration::default()
            });
            for configuration in
                sampling.chain([crate::modelloader::benchmark_defaults(1_048_576)?])
            {
                let input = [1, 2, 2, 7];
                let mut reference = Sampler::new(&configuration, &input, None);
                let mut sampler = Sampler::new(&configuration, &input, None);
                for step in 0..12 {
                    for (token, value) in scores.iter_mut().enumerate() {
                        *value = ((token * 313 + step * 97) % 997) as f32 / 113. - 4.;
                    }
                    let row = step % 2;
                    logits.upload(row * vocabulary, &scores)?;
                    assert_eq!(
                        device.draw(&mut sampler, &mut logits, row)?,
                        reference.draw(&mut scores)?
                    );
                }
                scores.fill(0.);
                logits.upload(0, &scores)?;
                assert_eq!(
                    device.draw(&mut sampler, &mut logits, 0)?,
                    reference.draw(&mut scores)?
                );
            }
            scores[3] = f32::NAN;
            logits.upload(0, &scores)?;
            let mut sampler = Sampler::new(&Configuration::default(), &[], None);
            assert!(device.draw(&mut sampler, &mut logits, 0).is_err());
        }
        Ok(())
    }
}
