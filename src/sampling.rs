use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};

pub struct Sampler {
    temperature: f32,
    limit: usize,
    mass: f64,
    random: StdRng,
}

impl Sampler {
    pub fn new(temperature: f32, limit: usize, mass: f64, seed: u64) -> Result<Self> {
        ensure!(
            temperature.is_finite() && temperature >= 0.0 && mass > 0.0 && mass <= 1.0 && limit > 0,
            "invalid sampling parameters"
        );
        Ok(Self {
            temperature,
            limit,
            mass,
            random: StdRng::seed_from_u64(seed),
        })
    }

    pub fn draw(&mut self, logits: &[f32]) -> Result<u32> {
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
    fn seeded_distribution_and_cutoffs() -> Result<()> {
        let mut first = Sampler::new(1.0, 2, 1.0, 17)?;
        let mut second = Sampler::new(1.0, 2, 1.0, 17)?;
        let mut nucleus = Sampler::new(1.0, 3, 0.5, 17)?;
        let logits = [0.0, 1.0, 2.0];
        let mut seen = [false; 3];
        for _ in 0..100 {
            let token = first.draw(&logits)?;
            seen[token as usize] = true;
            assert_eq!(token, second.draw(&logits)?);
            assert_eq!(nucleus.draw(&logits)?, 2);
        }
        assert_eq!(seen, [false, true, true]);
        assert_eq!(Sampler::new(0.0, 1, 1.0, 1)?.draw(&[2.0, 2.0])?, 0);
        Ok(())
    }
}
