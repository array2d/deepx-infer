use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::configuration::Configuration;
use std::collections::HashSet;

pub struct Sampler {
    temperature: f32,
    limit: usize,
    mass: f64,
    repetition_penalty: f32,
    seen: HashSet<u32>,
    random: StdRng,
}

impl Sampler {
    pub fn new(configuration: &Configuration, input: &[u32]) -> Self {
        Self {
            temperature: configuration.temperature,
            limit: configuration.top_k,
            mass: configuration.top_p,
            repetition_penalty: configuration.repetition_penalty,
            seen: if configuration.repetition_penalty == 1.0 {
                HashSet::new()
            } else {
                input.iter().copied().collect()
            },
            random: StdRng::seed_from_u64(configuration.seed),
        }
    }

    pub fn draw(&mut self, logits: &mut [f32]) -> Result<u32> {
        for &token in &self.seen {
            let score = &mut logits[token as usize];
            *score = if *score < 0.0 {
                *score * self.repetition_penalty
            } else {
                *score / self.repetition_penalty
            };
        }
        let token = self.select(logits)?;
        if self.repetition_penalty != 1.0 {
            self.seen.insert(token);
        }
        Ok(token)
    }

    fn select(&mut self, logits: &[f32]) -> Result<u32> {
        ensure!(
            !logits.is_empty() && logits.iter().all(|score| score.is_finite()),
            "invalid logits"
        );
        let order = |&left: &usize, &right: &usize| {
            logits[right]
                .total_cmp(&logits[left])
                .then(left.cmp(&right))
        };
        if self.temperature == 0.0 {
            return Ok((0..logits.len()).min_by(order).unwrap() as u32);
        }
        let mut candidates: Vec<_> = (0..logits.len()).collect();
        if self.limit < candidates.len() {
            candidates.select_nth_unstable_by(self.limit, order);
            candidates.truncate(self.limit);
        }
        candidates.sort_unstable_by(order);
        let peak = logits[candidates[0]];
        let mut cumulative = Vec::with_capacity(candidates.len());
        let mut total = 0.0;
        for &index in &candidates {
            total += (((logits[index] - peak) / self.temperature) as f64).exp();
            cumulative.push(total);
        }
        let cutoff = cumulative.partition_point(|&weight| weight < self.mass * total);
        let draw = self.random.random::<f64>() * cumulative[cutoff];
        Ok(candidates[cumulative.partition_point(|&weight| weight <= draw)] as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn penalty_counts_each_prompt_and_generated_token_once() -> Result<()> {
        let settings = Configuration {
            repetition_penalty: 2.0,
            ..Configuration::default()
        };
        let mut sampler = Sampler::new(&settings, &[0, 0, 1]);
        let mut scores = [4.0, -2.0, 3.0];
        assert_eq!(sampler.draw(&mut scores)?, 2);
        assert_eq!(scores, [2.0, -4.0, 3.0]);
        assert_eq!(sampler.draw(&mut [4.0, -2.0, 3.0])?, 0);
        Ok(())
    }

    #[test]
    fn seeded_distribution_and_cutoffs() -> Result<()> {
        let mut settings = Configuration {
            temperature: 1.0,
            top_k: 2,
            seed: 17,
            ..Configuration::default()
        };
        let mut first = Sampler::new(&settings, &[]);
        let mut second = Sampler::new(&settings, &[]);
        settings.top_k = 3;
        settings.top_p = 0.5;
        let mut nucleus = Sampler::new(&settings, &[]);
        let logits = [0.0, 1.0, 2.0];
        let mut seen = [false; 3];
        for _ in 0..100 {
            let token = first.select(&logits)?;
            seen[token as usize] = true;
            assert_eq!(token, second.select(&logits)?);
            assert_eq!(nucleus.select(&logits)?, 2);
        }
        assert_eq!(seen, [false, true, true]);
        assert_eq!(
            Sampler::new(&Configuration::default(), &[]).draw(&mut [2.0, 2.0])?,
            0
        );
        Ok(())
    }
}
