use serde::Serialize;

#[derive(Default, Serialize)]
pub struct DecodingActivity {
    pub iterations: usize,
    pub peak_batch_requests: usize,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    pub session_proposals: usize,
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
    if history.len() <= matching {
        return (&[], false);
    }
    let suffix = &history[history.len() - matching..];
    let Some(start) = history[..history.len() - 1]
        .windows(matching)
        .rposition(|window| window == suffix)
    else {
        return (&[], false);
    };
    let next = start + matching;
    (&history[next..history.len().min(next + limit)], false)
}

#[cfg(test)]
mod tests {
    use super::*;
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
