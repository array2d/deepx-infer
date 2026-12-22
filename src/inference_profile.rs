use serde::Serialize;
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

use crate::storage::{
    cuda_graph::{Handle, Recording},
    cuda_memory::{check, current_device, on_device},
};
use anyhow::Result;
use std::ptr::null_mut;

unsafe extern "C" {
    fn cudaEventCreate(event: *mut Handle) -> i32;
    fn cudaEventDestroy(event: Handle) -> i32;
    fn cudaGraphAddEventRecordNode(
        node: *mut Handle,
        graph: Handle,
        dependencies: *const Handle,
        count: usize,
        event: Handle,
    ) -> i32;
    fn cudaEventElapsedTime(milliseconds: *mut f32, start: Handle, end: Handle) -> i32;
}

struct Marker {
    section: bool,
    name: &'static str,
    event: Handle,
}

impl Drop for Marker {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.event) };
    }
}

pub(crate) struct Timeline {
    device: i32,
    markers: Vec<Marker>,
}

impl Recording {
    pub(crate) fn start_profile(&self) -> Result<()> {
        self.timeline.replace(Some(Timeline {
            device: current_device()?,
            markers: Vec::new(),
        }));
        self.mark("start")
    }

    pub(crate) fn section(&self, name: &'static str) -> Result<()> {
        self.record_interval(name, true)
    }

    pub(crate) fn mark(&self, name: &'static str) -> Result<()> {
        self.record_interval(name, false)
    }

    fn record_interval(&self, name: &'static str, section: bool) -> Result<()> {
        if let Some(timeline) = self.timeline.borrow_mut().as_mut() {
            on_device(timeline.device, || timeline.append(self, name, section))?;
        }
        Ok(())
    }
}

impl Timeline {
    fn append(&mut self, recording: &Recording, name: &'static str, section: bool) -> Result<()> {
        let mut event = null_mut();
        check(unsafe { cudaEventCreate(&mut event) })?;
        self.markers.push(Marker {
            name,
            event,
            section,
        });
        let previous = recording.last();
        let mut node = null_mut();
        check(unsafe {
            cudaGraphAddEventRecordNode(
                &mut node,
                recording.graph,
                &previous,
                usize::from(!previous.is_null()),
                event,
            )
        })?;
        recording.resume(node);
        Ok(())
    }

    pub(crate) fn collect(&self) -> Result<()> {
        TOTALS.with_borrow_mut(|totals| {
            let mut block = 0;
            for pair in self.markers.windows(2) {
                let mut milliseconds = 0.;
                check(unsafe {
                    cudaEventElapsedTime(&mut milliseconds, pair[0].event, pair[1].event)
                })?;
                let total = totals.entry(pair[1].name).or_default();
                total.calls += 1;
                let elapsed = (milliseconds * 1_000_000.).round() as u128;
                block += elapsed;
                total.nanoseconds += if pair[1].section {
                    elapsed
                } else {
                    std::mem::take(&mut block)
                };
            }
            assert!(!self.markers.last().unwrap().section);
            Ok(())
        })
    }
}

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
    fn graph_markers_follow_each_replay() -> Result<()> {
        use crate::storage::{cuda_graph::Graph, cuda_memory};
        cuda_memory::select(0)?;
        let mut input = cuda_memory::DeviceBuffer::new(65536)?;
        input.upload(0, &vec![1.; input.size])?;
        let output = cuda_memory::DeviceBuffer::new(input.size)?;
        let mut timeline = None;
        let graph = Graph::define(|recording| {
            recording.start_profile()?;
            for index in 0..6 {
                check(unsafe {
                    crate::rwkernel::quantize_vector(
                        input.address,
                        output.address,
                        input.size as i32,
                    )
                })?;
                if index % 3 < 2 {
                    recording.section("gpu_substage")?;
                } else {
                    recording.mark("gpu_stage")?;
                }
            }
            timeline = recording.timeline.take();
            Ok(())
        })?;
        for _ in 0..2 {
            begin();
            graph.launch()?;
            cuda_memory::synchronize()?;
            timeline.as_ref().unwrap().collect()?;
            TOTALS.with_borrow(|totals| {
                assert_eq!(totals["gpu_stage"].calls, 2);
                assert_eq!(totals["gpu_substage"].calls, 4);
                assert!(totals["gpu_substage"].nanoseconds <= totals["gpu_stage"].nanoseconds);
                assert!(totals["gpu_stage"].nanoseconds > 0);
                assert!(!totals.contains_key("start"));
            });
        }
        Ok(())
    }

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
