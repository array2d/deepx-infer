use super::Sampler;
use crate::storage::cuda_memory::{DeviceBuffer, check};
use anyhow::{Result, ensure};
use rand::Rng;

unsafe extern "C" {
    fn sampling_storage(vocabulary: i32, bytes: *mut usize) -> i32;
    fn sample_token(
        logits: *mut f32,
        vocabulary: i32,
        occurrences: *const [u32; 2],
        distinct: i32,
        repetition: f32,
        presence: f32,
        frequency: f32,
        allowed: *const u64,
        constrained: i32,
        count: i32,
        limit: i32,
        temperature: f32,
        cutoff: f64,
        mass: f64,
        uniform: f64,
        keys: *mut u64,
        sorted: *mut u64,
        cumulative: *mut f64,
        result: *mut u32,
        storage: *mut u8,
        bytes: usize,
    ) -> i32;
}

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
            result: DeviceBuffer::mapped(1)?,
            storage: DeviceBuffer::new(bytes)?,
        })
    }

    pub(super) fn draw(
        &mut self,
        sampler: &mut Sampler,
        logits: &mut DeviceBuffer,
        row: usize,
    ) -> Result<u32> {
        let vocabulary = self.keys.size;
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
                self.result.address,
                self.storage.address,
                self.storage.size,
            )
        })?;
        let token = self.result.host_mut(1)?[0];
        ensure!((token as usize) < vocabulary, "invalid logits");
        sampler.accept(token);
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::configuration::Configuration;

    #[test]
    fn device_matches_seeded_sampling_and_penalties() -> Result<()> {
        for vocabulary in [17, 152064] {
            let mut device = DeviceSampling::new(vocabulary)?;
            let mut logits = DeviceBuffer::new(2 * vocabulary)?;
            let mut scores = vec![0.; vocabulary];
            for (temperature, top_k, top_p, min_p) in [
                (0., 1, 1., 0.),
                (0.6, 11, 0.78, 0.1),
                (1.3, usize::MAX, 1., 0.),
                (1., 512, 0.9, 1.),
            ] {
                let configuration = Configuration {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    seed: 73,
                    repetition_penalty: 1.2,
                    presence_penalty: 0.35,
                    frequency_penalty: 0.15,
                    ..Configuration::default()
                };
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
            }
            scores[3] = f32::NAN;
            logits.upload(0, &scores)?;
            let mut sampler = Sampler::new(&Configuration::default(), &[], None);
            assert!(device.draw(&mut sampler, &mut logits, 0).is_err());
        }
        Ok(())
    }
}
