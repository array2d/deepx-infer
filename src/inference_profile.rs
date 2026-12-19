use serde::Serialize;
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

#[derive(Default, Serialize)]
struct Total {
    calls: usize,
    bytes: usize,
    nanoseconds: u128,
}

thread_local! {
    static TOTALS: RefCell<BTreeMap<&'static str, Total>> = const { RefCell::new(BTreeMap::new()) };
}

pub(crate) struct Measurement {
    name: &'static str,
    bytes: usize,
    start: Instant,
}

impl Measurement {
    pub(crate) fn start(name: &'static str, bytes: usize) -> Self {
        Self {
            name,
            bytes,
            start: Instant::now(),
        }
    }
}

impl Drop for Measurement {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_nanos();
        TOTALS.with_borrow_mut(|totals| {
            let total = totals.entry(self.name).or_default();
            total.calls += 1;
            total.bytes += self.bytes;
            total.nanoseconds += elapsed;
        });
    }
}

pub(crate) fn begin() -> Instant {
    TOTALS.with_borrow_mut(BTreeMap::clear);
    Instant::now()
}

pub(crate) fn finish(
    start: Instant,
    requests: usize,
    positions: usize,
    scores: usize,
    decoding: usize,
    verification: usize,
) {
    let nanoseconds = start.elapsed().as_nanos();
    TOTALS.with_borrow(|totals| {
        let record = serde_json::json!({
            "requests": requests,
            "positions": positions,
            "scores": scores,
            "prefill_positions": positions - decoding - verification,
            "decode_positions": decoding,
            "verification_positions": verification,
            "nanoseconds": nanoseconds,
            "inclusive": totals
        });
        eprintln!("inference-profile {record}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_measurements_accumulate_for_one_step() {
        begin();
        {
            let _outer = Measurement::start("forward", 0);
            for bytes in [32, 128] {
                let _copy = Measurement::start("upload", bytes);
            }
        }
        TOTALS.with_borrow(|totals| {
            assert_eq!(totals["upload"].calls, 2);
            assert_eq!(totals["upload"].bytes, 160);
            assert!(totals["forward"].nanoseconds >= totals["upload"].nanoseconds);
        });
        begin();
        TOTALS.with_borrow(|totals| assert!(totals.is_empty()));
    }
}
