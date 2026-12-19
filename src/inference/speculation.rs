use serde::Serialize;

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

pub(super) fn prefill_demand(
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

pub fn propose<'a>(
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
