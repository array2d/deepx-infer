use crate::{
    nn::{linear::float8, modules::transformer::deepseek},
    storage::Store,
};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::path::Path;

const ROOT: &str = "/execution/benchmarks/decoding/draft_limit_by_context_batch_budget/";
const LENGTHS: [usize; 5] = [100, 1_000, 10_000, 100_000, 1_000_000];

pub(crate) fn window(length: usize, output: usize) -> Result<usize> {
    use deepseek::index::{CONTEXT_TOKENS, MAXIMUM_OUTPUT_TOKENS};
    ensure!(
        (2..=MAXIMUM_OUTPUT_TOKENS).contains(&output),
        "invalid output limit"
    );
    let remaining = CONTEXT_TOKENS - output;
    ensure!(
        length <= remaining && (LENGTHS.contains(&length) || length == remaining.min(LENGTHS[4])),
        "invalid input length for context benchmark"
    );
    Ok(CONTEXT_TOKENS)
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
        .chain_update(serde_json::to_vec(&plan)?);
    for key in [
        deepseek::SHARED_HISTORY_PLAN,
        "/execution/graphs/reductions/float32/e8m23/order",
    ] {
        if store.contains(key)? {
            digest.update(store.read(key)?);
        }
    }
    Ok(hexadecimal(digest))
}

#[derive(Default)]
pub(crate) struct Calibration(Vec<[u32; 4]>);

impl Calibration {
    pub(super) fn active(&self) -> bool {
        !self.0.is_empty()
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
        let (records, tail) = source.array::<u32>(&key)?.as_chunks::<4>();
        ensure!(tail.is_empty(), "invalid draft limit table");
        let records = records.to_vec();
        ensure!(
            source.langtype(&key)? == format!("[{},4]uint32", records.len()),
            "invalid draft limit shape"
        );
        Ok(Self(records))
    }

    pub(super) fn limit(
        &self,
        batch: usize,
        budget: usize,
        position: usize,
        limit: usize,
    ) -> usize {
        let tier = LENGTHS.into_iter().rfind(|&length| length <= position);
        self.0
            .iter()
            .find(|&&[length, requests, tokens, _]| {
                tier == Some(length as usize)
                    && batch == requests as usize
                    && budget == tokens as usize
            })
            .map_or(limit, |row| limit.min(row[3] as usize))
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    profile: String,
    prefix: String,
    output_limit: usize,
    batches: Vec<usize>,
    widths: Vec<usize>,
    stages: Vec<Stage>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    prompt_tokens: usize,
    measurements: Vec<Measurement>,
}

#[derive(serde::Deserialize)]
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
    fn select(&self) -> Result<Calibration> {
        ensure!(
            valid_digest(&self.profile)
                && matches!(self.prefix.as_str(), "shared" | "independent")
                && self.output_limit > 2
                && !self.batches.is_empty()
                && self.batches.iter().all(|batch| matches!(batch, 1 | 8 | 32))
                && self.widths.len() > 1
                && self.widths[0] == 0
                && self.widths.last() <= Some(&5)
                && [&self.batches, &self.widths]
                    .iter()
                    .all(|values| values.windows(2).all(|pair| pair[0] < pair[1]))
                && (1..=LENGTHS.len()).contains(&self.stages.len()),
            "invalid context benchmark plan"
        );
        let mut selected = Vec::new();
        let mut previous = Vec::new();
        for (index, stage) in self.stages.iter().enumerate() {
            let length = LENGTHS[index];
            window(length, self.output_limit)?;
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
                selected.push([length as u32, batch as u32, budget as u32, best.1 as u32]);
            }
            let stop = previous
                .iter()
                .zip(&current)
                .any(|(prior, speed)| 5.0 * speed <= 4.0 * prior);
            ensure!(
                (stop || index + 1 == LENGTHS.len()) == (index + 1 == self.stages.len()),
                "invalid stop boundary at {length}"
            );
            previous = current;
        }
        Ok(Calibration(selected))
    }
}

pub fn record_context_benchmark(store: &mut Store, directory: &Path) -> Result<()> {
    let evidence: Evidence =
        serde_json::from_slice(&std::fs::read(directory.join("context-calibration.json"))?)?;
    let Calibration(records) = evidence.select()?;
    let key = format!("{ROOT}{}", evidence.profile);
    let _guard = store.lock("inference")?;
    store.write_typed(
        &key,
        bytemuck::cast_slice(&records),
        &format!("[{},4]uint32", records.len()),
    )?;
    println!("{key} {records:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_tiers_use_the_median_and_never_raise_a_limit() -> Result<()> {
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
            profile: "b".repeat(64),
            prefix: "shared".into(),
            output_limit: 16,
            batches: vec![1],
            widths: vec![0, 5],
            stages: vec![stage(100, 1.0), stage(1_000, 2.0)],
        };
        let plan = evidence.select()?;
        assert_eq!(plan.limit(1, 32, 100, 8), 5);
        assert_eq!(plan.limit(1, 32, 999, 2), 2);
        assert_eq!(plan.limit(1, 32, 1_000, 5), 0);
        for (batch, budget, position) in [
            (1, 32, 99),
            (1, 32, 10_000),
            (1, 32, 1_000_000),
            (1, 64, 1_000),
            (8, 32, 1_000),
        ] {
            assert_eq!(plan.limit(batch, budget, position, 4), 4);
        }
        evidence.stages.push(stage(10_000, 1.0));
        assert!(evidence.select().is_err());
        evidence.stages.pop();
        evidence.stages[0].measurements[1].output_sha256[0] = "e".repeat(64);
        assert!(evidence.select().is_err());
        Ok(())
    }
}
