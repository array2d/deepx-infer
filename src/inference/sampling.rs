mod device;
use crate::nn::modules::transformer::Logits;
use anyhow::{Result, ensure};
pub use device::DeviceSampling;
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::{configuration::Configuration, grammar::Grammar};
use std::collections::HashMap;

pub(super) struct Sampler {
    temperature: f32,
    limit: usize,
    mass: f64,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    minimum: f64,
    counts: HashMap<u32, usize>,
    pub(super) grammar: Option<Grammar>,
    candidates: Vec<usize>,
    cumulative: Vec<f64>,
    random: StdRng,
}

impl Sampler {
    pub(super) fn new(
        configuration: &Configuration,
        input: &[u32],
        grammar: Option<Grammar>,
    ) -> Self {
        let mut counts = HashMap::new();
        if configuration.repetition_penalty != 1.0 {
            for &token in input {
                counts.insert(token, 0);
            }
        }
        Self {
            temperature: configuration.temperature,
            limit: configuration.top_k,
            mass: configuration.top_p,
            repetition_penalty: configuration.repetition_penalty,
            presence_penalty: configuration.presence_penalty,
            frequency_penalty: configuration.frequency_penalty,
            minimum: configuration.min_p,
            grammar,
            candidates: Vec::new(),
            cumulative: Vec::new(),
            counts,
            random: StdRng::seed_from_u64(configuration.seed),
        }
    }

    pub(super) fn draw_at(
        &mut self,
        output: &mut Logits<'_>,
        index: usize,
        vocabulary: usize,
    ) -> Result<u32> {
        let row = index * vocabulary..(index + 1) * vocabulary;
        match output {
            Logits::Device(device, logits, _) => device.draw(self, logits, index),
            Logits::Owned(values) => self.draw(&mut values[row]),
            Logits::Mapped(values) => self.draw(&mut values[row]),
            Logits::Greedy(tokens) => {
                let token = tokens[index];
                ensure!((token as usize) < vocabulary, "invalid logits");
                Ok(token)
            }
        }
    }

    fn draw(&mut self, logits: &mut [f32]) -> Result<u32> {
        for (&token, &count) in &self.counts {
            let score = &mut logits[token as usize];
            *score = if *score < 0.0 {
                *score * self.repetition_penalty
            } else {
                *score / self.repetition_penalty
            };
            if count != 0 {
                *score -= self.presence_penalty + self.frequency_penalty * count as f32;
            }
        }
        let token = self.select(logits)?;
        self.accept(token);
        Ok(token)
    }

    fn accept(&mut self, token: u32) {
        if self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
        {
            *self.counts.entry(token).or_default() += 1;
        }
        if let Some(grammar) = &mut self.grammar {
            grammar.advance(token);
        }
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
        if self.temperature == 0.0 && self.grammar.is_none() {
            return Ok((0..logits.len()).min_by(order).unwrap() as u32);
        }
        let candidates = &mut self.candidates;
        candidates.clear();
        match &self.grammar {
            Some(grammar) => grammar.candidates(candidates),
            None => candidates.extend(0..logits.len()),
        }
        if self.temperature == 0.0 {
            return Ok(candidates.iter().copied().min_by(order).unwrap() as u32);
        }
        if self.limit < candidates.len() {
            candidates.select_nth_unstable_by(self.limit, order);
            candidates.truncate(self.limit);
        }
        if self.minimum > 0.0 {
            let peak = logits[candidates.iter().copied().min_by(order).unwrap()] as f64;
            let cutoff = self.minimum.ln() * f64::from(self.temperature);
            candidates.retain(|&index| f64::from(logits[index]) - peak >= cutoff);
        }
        candidates.sort_unstable_by(order);
        let peak = logits[candidates[0]];
        let cumulative = &mut self.cumulative;
        cumulative.clear();
        let mut total = 0.0;
        for &index in candidates.iter() {
            let weight = (((logits[index] - peak) / self.temperature) as f64).exp();
            total += weight;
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
    fn selected_tokens_are_checked_only_when_consumed() -> Result<()> {
        let mut sampler = Sampler::new(&Configuration::default(), &[], None);
        let mut tokens = Logits::Greedy(&[3, 4, 1]);
        assert_eq!(sampler.draw_at(&mut tokens, 0, 4)?, 3);
        assert!(sampler.draw_at(&mut tokens, 1, 4).is_err());
        assert_eq!(sampler.draw_at(&mut tokens, 2, 4)?, 1);
        let mut values = [0., 1., 2., 1., 1., 3., 3., 0.];
        let mut mapped = Logits::Mapped(&mut values);
        assert_eq!(sampler.draw_at(&mut mapped, 1, 4)?, 1);
        assert_eq!(
            sampler.draw_at(&mut Logits::Owned(values.to_vec()), 0, 4)?,
            2
        );
        Ok(())
    }

    #[test]
    fn penalty_counts_each_prompt_and_generated_token_once() -> Result<()> {
        let settings = Configuration {
            repetition_penalty: 2.0,
            ..Configuration::default()
        };
        let mut sampler = Sampler::new(&settings, &[0, 0, 1], None);
        let mut scores = [4.0, -2.0, 3.0];
        assert_eq!(sampler.draw(&mut scores)?, 2);
        assert_eq!(scores, [2.0, -4.0, 3.0]);
        assert_eq!(sampler.draw(&mut [4.0, -2.0, 3.0])?, 0);
        Ok(())
    }

    #[test]
    fn generated_counts_change_only_consumed_rows() -> Result<()> {
        let settings = Configuration {
            presence_penalty: 0.5,
            frequency_penalty: 0.75,
            ..Configuration::default()
        };
        assert!(!settings.greedy());
        let mut sampler = Sampler::new(&settings, &[0, 0], None);
        let mut scores = [2., 1., 3., 0., 2., 1., 2., 1.];
        let mut rows = Logits::Mapped(&mut scores);
        assert_eq!(sampler.draw_at(&mut rows, 0, 2)?, 0);
        assert_eq!(sampler.draw_at(&mut rows, 1, 2)?, 0);
        assert_eq!(sampler.draw_at(&mut rows, 3, 2)?, 1);
        assert_eq!(scores, [2., 1., 1.75, 0., 2., 1., 0., 1.]);
        Ok(())
    }

    #[test]
    fn minimum_probability_is_relative_to_the_peak_after_temperature() -> Result<()> {
        let mut settings = Configuration {
            temperature: 2.,
            min_p: 0.5,
            ..Configuration::default()
        };
        let mut sampler = Sampler::new(&settings, &[], None);
        sampler.select(&[2., 1., 0.])?;
        assert_eq!(sampler.cumulative.len(), 2);
        settings.temperature = 1.;
        let mut sampler = Sampler::new(&settings, &[], None);
        assert_eq!(sampler.select(&[2., 1., 0.])?, 0);
        assert_eq!(sampler.cumulative.len(), 1);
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
        let mut first = Sampler::new(&settings, &[], None);
        let mut second = Sampler::new(&settings, &[], None);
        settings.top_k = 3;
        settings.top_p = 0.5;
        let mut nucleus = Sampler::new(&settings, &[], None);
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
            Sampler::new(&Configuration::default(), &[], None).draw(&mut [2.0, 2.0])?,
            0
        );
        Ok(())
    }
}
