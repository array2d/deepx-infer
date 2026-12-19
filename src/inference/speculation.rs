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
    input: [u32; PROPOSAL_LIMIT + 1],
    source: Source,
    scores: usize,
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
    pub(super) fn demand(&self) -> usize {
        let position = self.session.position();
        if position + 1 == self.history.len() {
            let remaining =
                self.configuration.maximum_new_tokens - (self.history.len() - self.prompt_tokens);
            remaining.min(1 + self.configuration.speculative_tokens)
        } else {
            prefill_demand(
                position,
                &self.history,
                self.session.prior_tokens(),
                &self.configuration,
            )
        }
    }

    pub(super) fn block(
        &mut self,
        batch: usize,
        allowance: usize,
        propose_model: impl FnOnce(DraftRequest<'_>) -> Result<usize>,
    ) -> Result<TokenBlock<'_>> {
        self.activity.iterations += 1;
        self.activity.peak_batch_requests = self.activity.peak_batch_requests.max(batch);
        let position = self.session.position();
        let end = (position + allowance).min(self.history.len());
        let known = &self.history[position..end];
        let verification = &mut self.verification;
        verification.scores = usize::from(end == self.history.len());
        verification.source = Source::Prompt;
        if allowance > known.len() {
            let limit = allowance - 1;
            let (draft, from_session) = propose(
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
                verification.scores += draft.len();
            } else if let Some(history) = &self.draft_history {
                let count = propose_model(DraftRequest {
                    history,
                    anchor: known[0],
                    position,
                    candidates,
                })?;
                ensure!(
                    (1..=limit).contains(&count),
                    "invalid model proposal length"
                );
                verification.source = Source::Model;
                verification.scores += count;
            }
        }
        let tokens = if verification.scores > 1 {
            self.session.begin_verification();
            &verification.input[..verification.scores]
        } else {
            known
        };
        Ok(TokenBlock {
            session: &mut self.session,
            configuration: &self.configuration,
            tokens,
            score_from: tokens.len() - verification.scores,
            draft_history: &mut self.draft_history,
        })
    }
}

#[derive(Default, Serialize)]
pub struct DecodingActivity {
    pub iterations: usize,
    pub peak_batch_requests: usize,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    pub session_proposals: usize,
    pub model_proposals: usize,
    pub model_accepted_tokens: usize,
}

fn prefill_demand(
    position: usize,
    history: &[u32],
    prior: &[u32],
    configuration: &super::configuration::Configuration,
) -> usize {
    let pending = history.len() - position;
    let reserve_anchor = configuration.speculative_tokens > 0
        && pending <= configuration.prefill_chunk
        && prior.len() > history.len()
        && prior.starts_with(history);
    (pending - usize::from(reserve_anchor)).min(configuration.prefill_chunk)
}

fn propose<'a>(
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
    for (tokens, from_session) in [(history, false), (prior, true)] {
        if let Some(index) = tokens
            .windows(matching + 1)
            .rposition(|window| window.starts_with(suffix))
        {
            let next = index + matching;
            return (&tokens[next..tokens.len().min(next + limit)], from_session);
        }
    }
    (&[], false)
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert_eq!(prefill_demand(0, history, &prior, &configuration), 4);
        assert_eq!(prefill_demand(4, history, &[], &configuration), 2);
        let mut requests = [prefill_demand(4, history, &prior, &configuration), 8];
        super::super::distribute(&mut requests, 6);
        assert_eq!(requests, [1, 5]);
    }

    #[test]
    fn suffix_can_reuse_a_divergent_session() {
        assert_eq!(
            propose(&[1, 2, 3], &[7, 2, 3, 4, 5, 2, 3], 2, 2),
            (&[4, 5][..], true)
        );
        assert_eq!(propose(&[2, 3], &[7, 2, 3], 2, 2), (&[][..], false));
    }

    #[test]
    fn candidates_are_bounded_by_verified_history() {
        assert_eq!(
            propose(&[1, 2, 3], &[1, 2, 3, 4, 5, 6], 2, 2),
            (&[4, 5][..], true)
        );
        assert_eq!(
            propose(&[1, 2, 3, 4, 1, 2], &[], 2, 3),
            (&[3, 4, 1][..], false)
        );
        assert_eq!(propose(&[1, 2], &[1, 3], 2, 5), (&[][..], false));
        assert!(propose(&[1, 1, 1], &[], 1, 0).0.is_empty());
    }
}
