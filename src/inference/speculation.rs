pub(super) mod calibration;
#[cfg(test)]
mod verification;
use super::{Prompt, configuration::PROPOSAL_LIMIT};
use crate::nn::modules::transformer::{DraftRequest, TokenBlock};
use crate::storage::session::Session;
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Default)]
enum Source {
    #[default]
    Prompt,
    Session,
    Model,
}

#[derive(Default)]
pub(super) struct Verification {
    indexes: [SuffixIndex; 2],
    input: [u32; PROPOSAL_LIMIT + 1],
    source: Source,
    pub(super) scores: usize,
}

impl Verification {
    pub(super) fn verify(
        &self,
        session: &mut Session,
        activity: &mut DecodingActivity,
        sample: impl FnMut(usize) -> Result<(u32, bool)>,
    ) -> Result<usize> {
        let consumed = self.consume(activity, sample)?;
        if self.scores > 1 {
            measure!("accept");
            session.accept(session.position() - self.scores + consumed);
        }
        Ok(self.scores)
    }

    fn consume(
        &self,
        activity: &mut DecodingActivity,
        mut sample: impl FnMut(usize) -> Result<(u32, bool)>,
    ) -> Result<usize> {
        let proposed = self.scores.saturating_sub(1);
        activity.proposed_tokens += proposed;
        match self.source {
            Source::Prompt => (),
            Source::Session => activity.session_proposals += proposed,
            Source::Model => activity.model_proposals += proposed,
        }
        for index in 0..self.scores {
            let (token, stopped) = sample(index)?;
            if index == proposed || token != self.input[index + 1] {
                return Ok(index + 1);
            }
            activity.accepted_tokens += 1;
            activity.model_accepted_tokens += usize::from(matches!(self.source, Source::Model));
            if stopped {
                return Ok(index + 1);
            }
        }
        Ok(0)
    }
}

impl Prompt {
    fn transient_prompt(&self) -> Option<usize> {
        (self.temporary && !self.configuration.reuse_prompt).then_some(self.prompt_tokens)
    }

    fn prepare<'a>(
        &'a mut self,
        allowance: usize,
        proposed: &'a mut usize,
        conditional: &'a mut [f32; PROPOSAL_LIMIT],
    ) -> Option<DraftRequest<'a>> {
        let position = self.session.position();
        let end = (position + allowance).min(self.history.len());
        let known = &self.history[position..end];
        let verification = &mut self.verification;
        verification.scores = usize::from(end == self.history.len());
        verification.source = Source::Prompt;
        if allowance > known.len() {
            let limit = allowance - 1;
            let (draft, from_session) = propose(
                &mut verification.indexes,
                &self.history,
                self.session.prior_tokens(),
                self.configuration.matching_tokens,
                limit,
            );
            verification.input[0] = known[0];
            let candidates = &mut verification.input[1..=limit];
            if !draft.is_empty() {
                verification.source = if from_session {
                    Source::Session
                } else {
                    Source::Prompt
                };
                candidates[..draft.len()].copy_from_slice(draft);
                *proposed = draft.len();
            } else if let Some(history) = &self.draft_history
                && position >= history.ready_at
            {
                verification.source = Source::Model;
                return Some(DraftRequest {
                    history,
                    anchor: known[0],
                    position,
                    candidates,
                    proposed,
                    conditional_acceptance: &mut conditional[..limit],
                });
            }
        }
        None
    }

    fn block(&mut self, rows: usize, calibrated: Option<usize>) -> TokenBlock<'_> {
        let position = self.session.position();
        let transient_prompt = self.transient_prompt();
        let verification = &mut self.verification;
        verification.scores = verification.scores.min(rows);
        let tokens = if verification.scores > 1 {
            self.session.begin_verification();
            &verification.input[..verification.scores]
        } else {
            &self.history[position..position + rows]
        };
        TokenBlock {
            session: &mut self.session,
            configuration: &self.configuration,
            tokens,
            score_from: tokens.len() - verification.scores,
            transient_prompt,
            draft_prompt_remaining: (self.configuration.speculative_tokens > 0
                && (calibrated != Some(0) || self.draft_history.is_some()))
            .then_some(self.prompt_tokens.saturating_sub(position + rows)),
            draft_history: &mut self.draft_history,
        }
    }
}

#[derive(Default)]
struct Budget {
    ranked: Vec<(f32, usize, usize)>,
}

impl Budget {
    fn offer(&mut self, request: usize, conditional: &[f32]) -> Result<()> {
        let mut survival = 1.0;
        for (position, &probability) in conditional.iter().enumerate() {
            ensure!(
                (0.0..=1.0).contains(&probability),
                "invalid conditional acceptance"
            );
            survival *= probability;
            if survival > 0.0 {
                self.ranked.push((survival, position, request));
            }
        }
        Ok(())
    }

    fn assign(mut self, rows: &mut [usize], available: usize) {
        self.ranked.sort_unstable_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then(left.1.cmp(&right.1))
                .then(left.2.cmp(&right.2))
        });
        for (_, _, request) in self.ranked.into_iter().take(available) {
            rows[request] += 1;
        }
    }
}

fn model_draft_depth(available: usize, limits: impl Iterator<Item = usize> + Clone) -> usize {
    let mut rows = 0;
    for depth in 0..PROPOSAL_LIMIT {
        let active = limits.clone().filter(|&limit| limit > depth).count();
        if rows >= available || active == 0 {
            return depth;
        }
        rows += active;
    }
    PROPOSAL_LIMIT
}

fn align_prefill(
    rows: &mut [usize],
    budget: usize,
    remaining: impl Iterator<Item = Option<usize>>,
) {
    let mut prefix = [0; super::configuration::ACTIVE_LIMIT];
    let share = budget / rows.len();
    let mut total = 0;
    for (index, distance) in remaining.enumerate() {
        let Some(distance) = distance else { return };
        if distance > rows[index] + share {
            return;
        }
        prefix[index] = distance.min(rows[index]);
        total += prefix[index];
    }
    if total >= budget {
        rows.copy_from_slice(&prefix[..rows.len()]);
    }
}

pub(super) fn schedule<'a>(
    prompts: &'a mut [Prompt],
    prefill: Option<super::configuration::PrefillPlan>,
    draft_limits: &[u8; super::configuration::BATCH_LIMIT],
    calibration: &calibration::Calibration,
    propose: impl FnOnce(&mut [DraftRequest<'_>]) -> Result<()>,
) -> Result<(Vec<TokenBlock<'a>>, u64, usize)> {
    let batch = prompts.len();
    ensure!(
        (1..=super::configuration::ACTIVE_LIMIT).contains(&batch),
        "invalid scheduler batch"
    );
    let mut limits = [0; super::configuration::ACTIVE_LIMIT];
    let rows = &mut limits[..batch];
    let mut budget = usize::MAX;
    let mut prefill_rows = usize::MAX;
    let mut decode_rows = usize::MAX;
    let mut decoding = 0u64;
    let mut arrivals = [prompts[0].started; super::configuration::ACTIVE_LIMIT];
    for (index, (prompt, limit)) in prompts.iter().zip(rows.iter_mut()).enumerate() {
        arrivals[index] = prompt.started;
        decoding |= u64::from(prompt.first_sample.is_some()) << index;
        prefill_rows = prefill_rows.min(prompt.configuration.prefill_rows);
        decode_rows = decode_rows.min(prompt.configuration.decode_rows);
        *limit = prefill_demand(
            prompt.session.position(),
            &prompt.history,
            prompt.session.prior_tokens(),
            &prompt.configuration,
        );
        budget = budget.min(prompt.configuration.maximum_batch_tokens);
    }
    let mut group_requests = batch;
    if let Some(plan) = prefill
        && decoding.count_ones() as usize != batch
    {
        ensure!(
            batch <= plan.maximum_tokens,
            "prefill plan too small for active batch"
        );
        budget = plan.maximum_tokens;
        prefill_rows = plan.rows;
        if prompts
            .iter()
            .all(|prompt| prompt.session.position() >= prompt.prefill_boundary)
        {
            group_requests = plan.group_requests;
        }
    }
    if decoding == 0 && batch > 1 {
        align_prefill(
            rows,
            budget.min(prefill_rows),
            prompts.iter().map(|prompt| {
                prompt
                    .transient_prompt()
                    .filter(|_| prompt.prefill_boundary > 0)?;
                prompt
                    .prefill_boundary
                    .checked_sub(prompt.session.position())
            }),
        );
    }
    super::distribute(
        rows,
        &arrivals,
        decoding,
        budget,
        prefill_rows,
        group_requests,
    );
    let batch = rows.iter().filter(|&&count| count != 0).count();
    let available =
        (budget - rows.iter().sum::<usize>()).min(decode_rows - decoding.count_ones() as usize);
    let calibrated = calibration.choice(prompts, budget.min(decode_rows));
    let draft_limit = available
        .min(usize::from(
            draft_limits.get(batch - 1).copied().unwrap_or(0),
        ))
        .min(calibrated.unwrap_or(PROPOSAL_LIMIT));
    let mut outputs = [(0, [1.; PROPOSAL_LIMIT]); super::configuration::ACTIVE_LIMIT];
    let mut requests = Vec::new();
    for ((prompt, &count), (proposed, conditional)) in
        prompts.iter_mut().zip(rows.iter()).zip(&mut outputs)
    {
        if count == 0 {
            continue;
        }
        let allowance = if prompt.session.position() + 1 == prompt.history.len() {
            let remaining = prompt.configuration.maximum_new_tokens
                - (prompt.history.len() - prompt.prompt_tokens);
            let limit = draft_limit.min(prompt.configuration.speculative_tokens);
            remaining.min(1 + limit)
        } else {
            count
        };
        if let Some(request) = prompt.prepare(allowance, proposed, conditional) {
            requests.push(request);
        }
    }
    if !requests.is_empty() {
        let depth = model_draft_depth(
            available,
            requests.iter().map(|request| request.candidates.len()),
        );
        for request in &mut requests {
            let limit = depth.min(request.candidates.len());
            request.candidates = &mut std::mem::take(&mut request.candidates)[..limit];
            request.conditional_acceptance =
                &mut std::mem::take(&mut request.conditional_acceptance)[..limit];
        }
        measure!("draft");
        propose(&mut requests)?;
        for request in requests {
            ensure!(
                *request.proposed <= request.candidates.len(),
                "invalid model proposal length"
            );
        }
    }
    let mut selected = 0u64;
    let mut candidates = Budget::default();
    for (index, (prompt, (count, conditional))) in prompts.iter_mut().zip(&outputs).enumerate() {
        if rows[index] == 0 {
            continue;
        }
        selected |= 1 << index;
        prompt.verification.scores += *count;
        candidates.offer(index, &conditional[..*count])?;
    }
    candidates.assign(rows, available);
    Ok((
        prompts
            .iter_mut()
            .zip(rows.iter())
            .filter(|(_, count)| **count > 0)
            .map(|(prompt, &count)| prompt.block(count, calibrated))
            .collect(),
        selected,
        (selected & decoding).count_ones() as usize,
    ))
}

#[derive(Default, Serialize)]
pub struct DecodingActivity {
    pub iterations: usize,
    pub prefill_iterations: usize,
    pub mixed_decode_iterations: usize,
    pub peak_batch_requests: usize,
    pub first_sample_batch_requests: usize,
    pub first_sample_batch_positions: usize,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    pub session_proposals: usize,
    pub model_proposals: usize,
    pub model_accepted_tokens: usize,
}

impl DecodingActivity {
    pub(super) fn record_batch(
        &mut self,
        requests: usize,
        positions: usize,
        decoding: usize,
        scores: usize,
    ) {
        self.iterations += 1;
        self.peak_batch_requests = self.peak_batch_requests.max(requests);
        if self.first_sample_batch_requests != 0 {
            self.mixed_decode_iterations += usize::from(decoding < requests);
            return;
        }
        self.prefill_iterations += 1;
        if scores != 0 {
            self.first_sample_batch_requests = requests;
            self.first_sample_batch_positions = positions;
        }
    }
}

fn prefill_demand(
    position: usize,
    history: &[u32],
    prior: &[u32],
    configuration: &super::configuration::Configuration,
) -> usize {
    let pending = history.len() - position;
    let reserve_anchor = pending > 1
        && configuration.speculative_tokens > 0
        && pending <= configuration.prefill_chunk
        && prior.len() > history.len()
        && prior.starts_with(history);
    (pending - usize::from(reserve_anchor)).min(configuration.prefill_chunk)
}

#[derive(Default)]
struct SuffixIndex {
    latest: Vec<u32>,
    previous: Vec<u32>,
}

impl SuffixIndex {
    fn find(&mut self, tokens: &[u32], suffix: &[u32]) -> Option<usize> {
        let length = suffix.len();
        const RECENT: usize = 128;
        let windows = tokens.len().saturating_sub(length + RECENT);
        if let Some(start) = tokens[windows..]
            .windows(length + 1)
            .rposition(|row| row.starts_with(suffix))
        {
            return Some(windows + start + length);
        }
        if windows == 0 {
            return None;
        }
        let bucket = |row: &[u32]| {
            let key = row[0] ^ row[length / 2].rotate_left(11) ^ row[length - 1].rotate_left(22);
            (key.wrapping_mul(0x9e37_79b9) >> 16) as usize
        };
        self.latest.resize(1 << 16, 0);
        self.previous
            .reserve_exact(windows.next_power_of_two() - self.previous.len());
        for start in self.previous.len()..windows {
            let head = &mut self.latest[bucket(&tokens[start..])];
            self.previous
                .push(std::mem::replace(head, u32::try_from(start + 1).unwrap()));
        }
        let mut cursor = self.latest[bucket(suffix)];
        while cursor != 0 {
            let start = cursor as usize - 1;
            if tokens[start..].starts_with(suffix) {
                return Some(start + length);
            }
            cursor = self.previous[start];
        }
        None
    }
}

fn propose<'a>(
    indexes: &mut [SuffixIndex; 2],
    history: &'a [u32],
    prior: &'a [u32],
    matching: usize,
    limit: usize,
) -> (&'a [u32], bool) {
    if limit == 0 {
        return (&[], false);
    }
    if prior.len() > history.len() && prior.starts_with(history) {
        return (
            &prior[history.len()..prior.len().min(history.len() + limit)],
            true,
        );
    }
    let Some(start) = history.len().checked_sub(matching) else {
        return (&[], false);
    };
    let suffix = &history[start..];
    for (index, (tokens, from_session)) in indexes.iter_mut().zip([(history, false), (prior, true)])
    {
        if let Some(next) = index.find(tokens, suffix) {
            return (&tokens[next..tokens.len().min(next + limit)], from_session);
        }
    }
    (&[], false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_activity_tracks_only_the_first_scoring_step_and_mixed_decode() {
        let mut activity = DecodingActivity::default();
        activity.record_batch(4, 4096, 0, 0);
        activity.record_batch(8, 2048, 2, 3);
        activity.record_batch(16, 1024, 8, 1);
        activity.record_batch(16, 32, 16, 2);
        assert_eq!(activity.iterations, 4);
        assert_eq!(activity.prefill_iterations, 2);
        assert_eq!(activity.mixed_decode_iterations, 1);
        assert_eq!(activity.peak_batch_requests, 16);
        assert_eq!(activity.first_sample_batch_requests, 8);
        assert_eq!(activity.first_sample_batch_positions, 2048);
    }

    #[test]
    fn prefill_aligns_only_full_batches_near_a_shared_transition() {
        for (distances, expected) in [
            ([Some(0), Some(1024)], [0, 1024]),
            ([Some(1), Some(1023)], [1, 1023]),
            ([Some(1), Some(1022)], [512, 512]),
            ([Some(1), Some(1537)], [512, 512]),
            ([None, Some(1024)], [512, 512]),
            ([Some(0), None], [512, 512]),
        ] {
            let mut rows = [1024; 2];
            align_prefill(&mut rows, 1024, distances.into_iter());
            super::super::distribute(&mut rows, &[std::time::Instant::now(); 2], 0, 1024, 1024, 2);
            assert_eq!(rows, expected);
        }
    }
    #[test]
    fn shared_budget_ranks_prefix_survival_and_preserves_mandatory_rows() -> Result<()> {
        let mut budget = Budget::default();
        budget.offer(0, &[0.75, 0.8, 0.9])?;
        budget.offer(1, &[0.7, 0.8, 1.0])?;
        budget.offer(2, &[0.0, 1.0])?;
        let mut rows = [1, 1, 1, 7];
        budget.assign(&mut rows, 3);
        assert_eq!(rows, [3, 2, 1, 7]);
        let mut ties = Budget::default();
        for index in 0..2 {
            ties.offer(index, &[1., 1.])?;
        }
        ties.assign(&mut rows, 2);
        assert_eq!(rows, [4, 3, 1, 7]);
        assert!(Budget::default().offer(0, &[f32::NAN]).is_err());
        Ok(())
    }

    #[test]
    fn full_batch_spends_only_spare_rows_on_drafts() -> Result<()> {
        for (budget, expected) in [(32, 1), (64, 2), (96, 3)] {
            let mut rows = [1; 32];
            let depth = model_draft_depth(budget - 32, [5; 32].into_iter());
            assert_eq!(depth, expected - 1);
            let mut candidates = Budget::default();
            for index in 0..rows.len() {
                candidates.offer(index, &[0.9; 5][..depth])?;
            }
            candidates.assign(&mut rows, budget - 32);
            assert_eq!(rows, [expected; 32]);
        }
        Ok(())
    }

    #[test]
    fn shortest_model_prefix_fills_the_budget_with_mixed_limits() {
        for limits in [&[1, 2, 5, 5][..], &[8], &[1, 3, 8], &[5; 8]] {
            let demand = |depth: usize| {
                limits
                    .iter()
                    .map(|&length| length.min(depth))
                    .sum::<usize>()
            };
            for available in 1..=64 {
                let depth = model_draft_depth(available, limits.iter().copied());
                let expected = available.min(demand(PROPOSAL_LIMIT));
                assert!(demand(depth) >= expected && demand(depth - 1) < expected);
            }
        }
    }

    #[test]
    fn every_source_stops_on_the_first_disagreement_or_end_token() -> Result<()> {
        for source in [Source::Prompt, Source::Session, Source::Model] {
            let mut verification = Verification {
                scores: 4,
                source,
                ..Default::default()
            };
            verification.input[..4].copy_from_slice(&[7, 8, 9, 10]);
            for (target, stop, accepted) in [
                (&[3][..], false, 0),
                (&[8, 4], false, 1),
                (&[8, 9], true, 2),
                (&[8, 9, 10, 11], false, 3),
            ] {
                let mut activity = DecodingActivity::default();
                let mut draws = 0;
                let consumed = verification.consume(&mut activity, |index| {
                    draws += 1;
                    Ok((target[index], stop && draws == target.len()))
                })?;
                assert_eq!((consumed, draws), (target.len(), target.len()));
                assert_eq!(activity.accepted_tokens, accepted);
                assert_eq!(activity.proposed_tokens, 3);
                assert_eq!(
                    activity.session_proposals,
                    3 * usize::from(matches!(verification.source, Source::Session))
                );
                let model = usize::from(matches!(verification.source, Source::Model));
                assert_eq!(activity.model_proposals, 3 * model);
                assert_eq!(activity.model_accepted_tokens, accepted * model);
            }
        }
        Ok(())
    }

    #[test]
    fn chunked_prefill_preserves_the_first_verification_position() {
        let configuration = crate::inference::configuration::Configuration {
            speculative_tokens: 4,
            prefill_chunk: 4,
            ..Default::default()
        };
        let prior = [1, 2, 3, 4, 5, 6, 7, 8];
        let history = &prior[..6];
        assert_eq!(prefill_demand(5, history, &prior, &configuration), 1);
        assert_eq!(prefill_demand(0, history, &prior, &configuration), 4);
        assert_eq!(prefill_demand(4, history, &[], &configuration), 2);
        let mut requests = [prefill_demand(4, history, &prior, &configuration), 8];
        super::super::distribute(&mut requests, &[std::time::Instant::now(); 2], 0, 6, 6, 2);
        assert_eq!(requests, [1, 5]);
    }

    #[test]
    fn indexed_suffix_matches_the_latest_verified_occurrence() {
        let tokens: Vec<_> = (0..2048u32).map(|i| i * i % 431).collect();
        for length in [1, 2, 3, 5, 128] {
            let mut index = SuffixIndex::default();
            for end in (length..=tokens.len()).step_by(3) {
                let history = &tokens[..end];
                let suffix = &history[end - length..];
                let expected = history
                    .windows(length + 1)
                    .rposition(|window| window.starts_with(suffix))
                    .map(|start| start + length);
                assert_eq!(index.find(history, suffix), expected);
            }
        }
        let tokens: Vec<_> = [91, 92, 93, 94, 95, 91, 96, 93, 97, 95]
            .into_iter()
            .chain([0; 129])
            .collect();
        let mut index = SuffixIndex::default();
        assert_eq!(index.find(&tokens, &tokens[..5]), Some(5));
        assert_eq!(index.find(&tokens, &tokens[5..10]), Some(10));
    }

    #[test]
    fn proposals_prefer_verified_history_and_stop_at_its_end() {
        for (history, prior, matching, limit, expected, session) in [
            (
                &[1, 2, 3][..],
                &[7, 2, 3, 4, 5, 2, 3][..],
                2,
                2,
                &[4, 5][..],
                true,
            ),
            (&[2, 3], &[7, 2, 3], 2, 2, &[], false),
            (&[1, 2, 3], &[1, 2, 3, 4, 5, 6], 2, 2, &[4, 5], true),
            (&[1, 2, 3, 4, 1, 2], &[1, 2, 5], 2, 3, &[3, 4, 1], false),
            (&[1, 2], &[1, 3], 2, 5, &[], false),
            (&[1, 1, 1], &[], 1, 0, &[], false),
        ] {
            assert_eq!(
                propose(&mut Default::default(), history, prior, matching, limit),
                (expected, session)
            );
        }
    }
}
