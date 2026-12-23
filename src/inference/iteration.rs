//! A pair of events per engine, outside the captured graphs. Time the interval
//! from the scheduled forward pass through sampling, including any mixed decode.
use crate::storage::{
    cuda_graph::{Handle, Stream},
    cuda_memory::{check, current_device, on_device},
};
use anyhow::Result;
use std::{ptr::null_mut, time::Instant};

unsafe extern "C" {
    fn cudaEventCreate(event: *mut Handle) -> i32;
    fn cudaEventDestroy(event: Handle) -> i32;
    fn cudaEventRecord(event: Handle, stream: Stream) -> i32;
    fn cudaEventSynchronize(event: Handle) -> i32;
    fn cudaEventElapsedTime(milliseconds: *mut f32, start: Handle, end: Handle) -> i32;
}

struct Event(Handle);

impl Event {
    fn create() -> Result<Self> {
        let mut event = null_mut();
        check(unsafe { cudaEventCreate(&mut event) })?;
        Ok(Self(event))
    }

    fn record(&self) -> Result<()> {
        check(unsafe { cudaEventRecord(self.0, null_mut()) })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cudaEventDestroy(self.0) };
    }
}

pub(super) struct Timer {
    device: i32,
    start: Event,
    end: Event,
}

impl Timer {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            device: current_device()?,
            start: Event::create()?,
            end: Event::create()?,
        })
    }

    pub(super) fn start(&self) -> Result<Instant> {
        on_device(self.device, || self.start.record())?;
        Ok(Instant::now())
    }

    fn elapsed(&self) -> Result<f32> {
        on_device(self.device, || {
            self.end.record()?;
            let mut ms = 0.;
            // DeepSeek already waits for the graph before consuming routing
            // metadata. Wait only on this stream's trailing timing event.
            check(unsafe { cudaEventSynchronize(self.end.0) })?;
            check(unsafe { cudaEventElapsedTime(&mut ms, self.start.0, self.end.0) })?;
            Ok(ms)
        })
    }

    pub(super) fn report(
        &self,
        start: Instant,
        requests: usize,
        positions: usize,
        decoding: usize,
        verification: usize,
    ) -> Result<()> {
        let wall_ns = start.elapsed().as_nanos();
        let gpu_ms = self.elapsed()?;
        let record = serde_json::json!({
            "context_requests": requests - decoding,
            "context_tokens": positions - decoding - verification,
            "generation_requests": decoding,
            "verification_tokens": verification,
            "wall_ns": wall_ns,
            "gpu_ms": gpu_ms
        });
        eprintln!("prefill-iteration {record}");
        Ok(())
    }
}

#[test]
fn events_can_be_reused_between_iterations() -> Result<()> {
    use crate::storage::cuda_memory::{self, DeviceBuffer};
    cuda_memory::select(0)?;
    let timer = Timer::new()?;
    let mut x = DeviceBuffer::new(65536)?;
    x.upload(0, &vec![1.; x.size])?;
    let y = DeviceBuffer::new(x.size)?;
    for _ in 0..2 {
        timer.start()?;
        check(unsafe { crate::rwkernel::quantize_vector(x.address, y.address, x.size as i32) })?;
        assert!(timer.elapsed()? > 0.);
    }
    Ok(())
}
