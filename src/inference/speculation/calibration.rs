use crate::{
    inference::Prompt,
    nn::{linear::float8, modules::transformer::deepseek},
    storage::Store,
};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::path::Path;

const ROOT: &str = "/execution/benchmarks/decoding/enumeration/";
const MINIMUM_SPEEDUP: f64 = 1.05;

pub(crate) const CALIBRATION_BATCHES: &[usize] = &[1, 4, 8, 16, 32];

fn input_lengths(output: usize) -> Result<&'static [usize]> {
    use deepseek::index::{CONTEXT_TOKENS, MAXIMUM_OUTPUT_TOKENS};
    ensure!(
        (2..=MAXIMUM_OUTPUT_TOKENS).contains(&output),
        "invalid output limit"
    );
    const LENGTHS: &[usize] = &[256, 2_048, 16_384, 131_072, 1_000_000];
    Ok(&LENGTHS[..LENGTHS.partition_point(|&length| length + output <= CONTEXT_TOKENS)])
}

#[cfg(test)]
pub(crate) fn window(length: usize, output: usize) -> Result<usize> {
    ensure!(
        input_lengths(output)?.contains(&length),
        "invalid input length for context benchmark"
    );
    Ok(deepseek::index::CONTEXT_TOKENS)
}

pub(crate) fn hexadecimal(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(crate) fn profile(store: &mut Store, model_name: &str) -> Result<String> {
    let mut plan = float8::snapshot(store)?;
    deepseek::experts::snapshot(store, &mut plan)?;
    let mut digest = Sha256::new()
        .chain_update(env!("CARGO_PKG_VERSION"))
        .chain_update(model_name)
        .chain_update(b"deepseek-flash/high/full-sampling")
        .chain_update(serde_json::to_vec(&plan)?);
    for key in [
        deepseek::SHARED_HISTORY_PLAN,
        deepseek::HISTORY_HEADS_PLAN,
        "/execution/graphs/reductions/float32/e8m23/order",
    ] {
        if store.contains(key)? {
            digest.update(store.read(key)?);
        }
    }
    Ok(hexadecimal(digest))
}

#[derive(Default)]
pub(crate) struct Calibration(Vec<[u32; 6]>);

impl Calibration {
    #[cfg(test)]
    pub(crate) fn enumeration(path: &Path, profile: &str) -> Result<Self> {
        let evidence = Evidence::read(path)?;
        ensure!(
            evidence.profile == profile,
            "context calibration plan mismatch"
        );
        evidence.select()
    }

    pub(crate) fn load(store: &mut Store) -> Result<Self> {
        if cfg!(test) && std::env::var_os("DEEPX_INFER_BENCHMARK_STORE").is_some() {
            return Ok(Self::default());
        }
        let mut private = store.private_plan()?;
        if private.as_ref().unwrap_or(store).children(ROOT)?.is_empty() {
            return Ok(Self::default());
        }
        let model_name = store.text("/inference/service/model_name")?.to_owned();
        let source = private.as_mut().unwrap_or(store);
        let key = format!("{ROOT}{}", profile(source, &model_name)?);
        let _guard = source.lock("inference")?;
        if !source.contains(&key)? {
            return Ok(Self::default());
        }
        let (records, tail) = source.array::<u32>(&key)?.as_chunks::<6>();
        ensure!(tail.is_empty(), "invalid draft limit table");
        let records = records.to_vec();
        ensure!(
            source.langtype(&key)? == format!("[{},6]uint32", records.len()),
            "invalid draft limit shape"
        );
        Ok(Self(records))
    }

    pub(crate) fn measured_limit(
        &self,
        batch: usize,
        budget: usize,
        length: usize,
        output: usize,
        cached: usize,
    ) -> Option<usize> {
        self.0.iter().find_map(|row| {
            let [requests, tokens, input, limit, prefix, candidates] =
                row.map(|value| value as usize);
            ([requests, tokens, input, limit, prefix] == [batch, budget, length, output, cached])
                .then_some(candidates)
        })
    }

    pub(crate) fn choice(&self, prompts: &[Prompt], budget: usize) -> Option<usize> {
        let first = prompts.first()?;
        let length = first.prompt_tokens;
        let output = first.configuration.maximum_new_tokens;
        let cached = first.cached;
        if self.0.is_empty()
            || !prompts.iter().all(|prompt| {
                let configuration = &prompt.configuration;
                configuration.enumeration
                    && configuration.flash_sampling()
                    && configuration.seed == 0
                    && configuration.matching_tokens == deepseek::index::CONTEXT_TOKENS
                    && prompt.first_sample.is_some() == first.first_sample.is_some()
                    && (
                        prompt.prompt_tokens,
                        configuration.maximum_new_tokens,
                        prompt.cached,
                    ) == (length, output, cached)
            })
        {
            return None;
        }
        self.measured_limit(prompts.len(), budget, length, output, cached)
    }
}

#[derive(serde::Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
struct Evidence {
    maximum_input_tokens: usize,
    profile: String,
    prefix: String,
    output_limit: usize,
    batches: Vec<usize>,
    widths: Vec<usize>,
    stages: Vec<Stage>,
}

#[derive(serde::Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
struct Stage {
    prompt_tokens: usize,
    measurements: Vec<Measurement>,
}

#[derive(serde::Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
struct Measurement {
    batch: usize,
    decode_budget: usize,
    width: usize,
    output_sha256: Vec<String>,
    decode_tokens: usize,
    decode_seconds: [f64; 3],
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl Evidence {
    fn read(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    fn select(&self) -> Result<Calibration> {
        let lengths = input_lengths(self.output_limit)?;
        let lengths = match self.maximum_input_tokens {
            limit if limit == lengths[2] => &lengths[..3],
            limit if Some(&limit) == lengths.last() => lengths,
            _ => anyhow::bail!("invalid context benchmark limit"),
        };
        ensure!(
            valid_digest(&self.profile)
                && matches!(self.prefix.as_str(), "shared" | "independent")
                && self.output_limit > 2
                && !self.batches.is_empty()
                && self
                    .batches
                    .iter()
                    .all(|batch| CALIBRATION_BATCHES.contains(batch))
                && self.widths.len() > 1
                && self.widths[0] == 0
                && self.widths.last() <= Some(&5)
                && [&self.batches, &self.widths]
                    .iter()
                    .all(|values| values.windows(2).all(|pair| pair[0] < pair[1]))
                && (1..=lengths.len()).contains(&self.stages.len()),
            "invalid context benchmark plan"
        );
        let mut selected = Vec::new();
        let mut previous = Vec::new();
        for (index, stage) in self.stages.iter().enumerate() {
            let length = lengths[index];
            let count = self.widths.len();
            ensure!(
                stage.prompt_tokens == length
                    && stage.measurements.len() == self.batches.len() * count,
                "incomplete stage at {length}"
            );
            let mut current = Vec::new();
            for (&batch, runs) in self.batches.iter().zip(stage.measurements.chunks(count)) {
                let budget = (2 * batch).max(32);
                let reference = &runs[0].output_sha256;
                ensure!(
                    reference.len() == batch && reference.iter().all(|value| valid_digest(value)),
                    "invalid output digest"
                );
                let mut best = (0.0, 0);
                let start = current.len();
                for (&width, run) in self.widths.iter().zip(runs) {
                    let mut seconds = run.decode_seconds;
                    ensure!(
                        (run.batch, run.decode_budget, run.width) == (batch, budget, width)
                            && run.decode_tokens == batch * (self.output_limit - 1)
                            && run.output_sha256 == *reference
                            && seconds
                                .iter()
                                .all(|value| value.is_finite() && *value > 0.0),
                        "invalid measurement {length}/{batch}/{width}"
                    );
                    seconds.sort_unstable_by(f64::total_cmp);
                    let speed = run.decode_tokens as f64 / seconds[1];
                    ensure!(speed.is_finite(), "invalid decode throughput");
                    current.push(speed);
                    if speed > best.0 {
                        best = (speed, width);
                    }
                }
                let candidates = if best.0 >= MINIMUM_SPEEDUP * current[start] {
                    best.1
                } else {
                    0
                };
                let cached = if self.prefix == "shared" {
                    length.saturating_sub(128)
                } else {
                    0
                };
                selected.push(
                    [batch, budget, length, self.output_limit, cached, candidates]
                        .map(|value| value as u32),
                );
            }
            let stop = previous
                .iter()
                .zip(&current)
                .any(|(prior, speed)| 5.0 * speed <= 4.0 * prior);
            ensure!(
                (stop || index + 1 == lengths.len()) == (index + 1 == self.stages.len()),
                "invalid stop boundary at {length}"
            );
            previous = current;
        }
        Ok(Calibration(selected))
    }
}

pub fn record_context_benchmark(store: &mut Store, directory: &Path) -> Result<()> {
    let evidence = Evidence::read(&directory.join("context-calibration.json"))?;
    let Calibration(records) = evidence.select()?;
    let key = format!("{ROOT}{}", evidence.profile);
    let _guard = store.lock("inference")?;
    store.write_typed(
        &key,
        bytemuck::cast_slice(&records),
        &format!("[{},6]uint32", records.len()),
    )?;
    println!("{key} {records:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an isolated published model"]
    fn calibrated_prefill_skips_unused_draft_history() -> Result<()> {
        use crate::inference::{Engine, speculation::schedule};
        use std::time::Instant;
        let mut engine = Engine::load(Store::benchmark()?)?;
        let mut configuration = crate::modelloader::deepseek_defaults();
        configuration.maximum_context_tokens = engine.plan.context;
        configuration.maximum_new_tokens = 16;
        configuration.speculative_tokens = 5;
        configuration.matching_tokens = deepseek::index::CONTEXT_TOKENS;
        configuration.enumeration = true;
        let name = format!("draft-{}", rand::random::<u64>());
        let mut prompts =
            [engine.prepare_tokens(&name, &[1; 100], configuration, Instant::now())?];
        let limits = [5; 32];
        for (budget, candidates, expected) in [(32, 0, None), (32, 5, Some(0)), (64, 0, Some(0))] {
            let plan = Calibration(vec![[1, budget, 100, 16, 0, candidates]]);
            let (blocks, ..) = schedule(&mut prompts, None, &limits, &plan, |_| unreachable!())?;
            assert_eq!(blocks[0].draft_prompt_remaining, expected);
            assert_eq!(blocks[0].tokens.len(), 100);
        }
        prompts[0].draft_history = Some(crate::nn::modules::transformer::DraftHistory {
            pages: crate::nn::modules::activation::DeviceHistory::new(
                vec![crate::storage::DeviceMapping::allocate(128)?],
                1,
                4,
            )?,
            ready_at: 0,
        });
        let disabled = Calibration(vec![[1, 32, 100, 16, 0, 0]]);
        let (blocks, ..) = schedule(&mut prompts, None, &limits, &disabled, |_| unreachable!())?;
        assert_eq!(blocks[0].draft_prompt_remaining, Some(0));
        drop(blocks);
        drop(prompts);
        engine.release_uncommitted(&name)
    }

    #[test]
    fn measured_costs_match_exact_requests_and_prefixes() -> Result<()> {
        let stage = |prompt_tokens, draft_seconds| Stage {
            prompt_tokens,
            measurements: [(0, 2.0), (5, draft_seconds)]
                .map(|(width, seconds)| Measurement {
                    batch: 1,
                    decode_budget: 32,
                    width,
                    output_sha256: vec!["a".repeat(64)],
                    decode_tokens: 15,
                    decode_seconds: [seconds, 100.0, seconds],
                })
                .into(),
        };
        let mut evidence = Evidence {
            maximum_input_tokens: 16_384,
            profile: "b".repeat(64),
            prefix: "shared".into(),
            output_limit: 16,
            batches: vec![1],
            widths: vec![0, 5],
            stages: vec![stage(256, 1.0), stage(2_048, 2.0)],
        };
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("context-calibration.json");
        std::fs::write(&path, serde_json::to_vec(&evidence)?)?;
        assert!(Calibration::enumeration(&path, &"f".repeat(64)).is_err());
        let plan = Calibration::enumeration(&path, &evidence.profile)?;
        let mut store = Store::open(&directory.path().join("store"))?;
        record_context_benchmark(&mut store, directory.path())?;
        let key = format!("{ROOT}{}", evidence.profile);
        assert_eq!(store.langtype(&key)?, "[2,6]uint32");
        assert_eq!(store.array::<u32>(&key)?, plan.0.as_flattened());
        assert_eq!(plan.measured_limit(1, 32, 256, 16, 128), Some(5));
        assert_eq!(plan.measured_limit(1, 32, 2_048, 16, 1_920), Some(0));
        for (batch, budget, length, output, cached) in [
            (1, 32, 999, 16, 0),
            (1, 32, 2_048, 16, 0),
            (1, 32, 2_048, 64, 1_920),
            (1, 64, 2_048, 16, 1_920),
            (8, 32, 2_048, 16, 1_920),
        ] {
            assert_eq!(
                plan.measured_limit(batch, budget, length, output, cached),
                None
            );
        }
        evidence.prefix = "independent".into();
        let independent = evidence.select()?;
        assert_eq!(independent.measured_limit(1, 32, 256, 16, 0), Some(5));
        assert_eq!(independent.measured_limit(1, 32, 2_048, 16, 0), Some(0));
        assert_eq!(independent.measured_limit(1, 32, 2_048, 16, 1_920), None);
        evidence.stages.push(stage(16_384, 1.0));
        assert!(evidence.select().is_err());
        evidence.stages[1] = stage(2_048, 1.0);
        assert_eq!(evidence.select()?.0.len(), 3);
        evidence.maximum_input_tokens = 1_000_000;
        assert!(evidence.select().is_err());
        evidence
            .stages
            .extend([stage(131_072, 1.0), stage(1_000_000, 1.0)]);
        assert_eq!(evidence.select()?.0.len(), 5);
        evidence.maximum_input_tokens = 16_384;
        assert!(evidence.select().is_err());
        evidence.stages.truncate(2);
        assert!(evidence.select().is_err());
        evidence.stages[1] = stage(2_048, 3.0);
        for (seconds, expected) in [(1.92, 0), (1.90, 5)] {
            evidence.stages[0] = stage(256, seconds);
            let choice = evidence.select()?.measured_limit(1, 32, 256, 16, 0);
            assert_eq!(choice, Some(expected));
        }
        evidence.stages[0].measurements[1].output_sha256[0] = "e".repeat(64);
        assert!(evidence.select().is_err());
        Ok(())
    }
}
