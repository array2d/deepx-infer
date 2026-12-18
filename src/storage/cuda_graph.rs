use super::cuda_memory::check;
use anyhow::Result;
use std::{ffi::c_void, ptr::null_mut};

pub(crate) type Stream = *mut c_void;
type Handle = *mut c_void;

unsafe extern "C" {
    fn cudaStreamCreateWithFlags(stream: *mut Stream, flags: u32) -> i32;
    fn cudaStreamBeginCapture(stream: Stream, mode: i32) -> i32;
    fn cudaStreamEndCapture(stream: Stream, graph: *mut Handle) -> i32;
    fn cudaStreamDestroy(stream: Stream) -> i32;
    fn cudaGraphInstantiateWithFlags(executable: *mut Handle, graph: Handle, flags: u64) -> i32;
    fn cudaGraphDestroy(graph: Handle) -> i32;
    fn cudaGraphExecDestroy(executable: Handle) -> i32;
    fn cudaGraphLaunch(executable: Handle, stream: Stream) -> i32;
}

pub(crate) struct Graph(Handle);

impl Graph {
    pub(crate) fn capture(record: impl FnOnce(Stream) -> Result<()>) -> Result<Self> {
        let mut stream = null_mut();
        let mut graph = null_mut();
        let mut executable = null_mut();
        unsafe {
            check(cudaStreamCreateWithFlags(&mut stream, 1))?;
            let capture = check(cudaStreamBeginCapture(stream, 1)).and_then(|_| {
                let result = record(stream);
                let finish = check(cudaStreamEndCapture(stream, &mut graph));
                result.and(finish)
            });
            cudaStreamDestroy(stream);
            let result = capture
                .and_then(|_| check(cudaGraphInstantiateWithFlags(&mut executable, graph, 0)));
            if !graph.is_null() {
                cudaGraphDestroy(graph);
            }
            result?;
        }
        Ok(Self(executable))
    }

    pub(crate) fn launch(&self) -> Result<()> {
        check(unsafe { cudaGraphLaunch(self.0, null_mut()) })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            cudaGraphExecDestroy(self.0);
        }
    }
}
