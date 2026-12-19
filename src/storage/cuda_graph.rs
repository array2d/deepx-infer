use super::cuda_memory::check;
use anyhow::Result;
use std::{ffi::c_void, ptr::null_mut};

pub(crate) type Stream = *mut c_void;
pub(crate) type Handle = *mut c_void;

unsafe extern "C" {
    fn cudaGraphAddEmptyNode(
        node: *mut Handle,
        graph: Handle,
        dependencies: *const Handle,
        count: usize,
    ) -> i32;
    fn cudaGraphCreate(graph: *mut Handle, flags: u32) -> i32;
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
    fn instantiate(create: impl FnOnce(&mut Handle) -> Result<()>) -> Result<Self> {
        let mut graph = null_mut();
        let mut executable = null_mut();
        let result = create(&mut graph).and_then(|_| {
            check(unsafe { cudaGraphInstantiateWithFlags(&mut executable, graph, 0) })
        });
        if !graph.is_null() {
            unsafe { cudaGraphDestroy(graph) };
        }
        result?;
        Ok(Self(executable))
    }

    pub(crate) fn join(graph: Handle, dependencies: &[Handle]) -> Result<Handle> {
        let mut barrier = null_mut();
        check(unsafe {
            cudaGraphAddEmptyNode(
                &mut barrier,
                graph,
                dependencies.as_ptr(),
                dependencies.len(),
            )
        })?;
        Ok(barrier)
    }

    pub(crate) fn define(nodes: impl FnOnce(Handle) -> Result<()>) -> Result<Self> {
        Self::instantiate(|graph| {
            check(unsafe { cudaGraphCreate(graph, 0) })?;
            nodes(*graph)
        })
    }

    pub(crate) fn capture(record: impl FnOnce(Stream) -> Result<()>) -> Result<Self> {
        Self::instantiate(|graph| unsafe {
            let mut stream = null_mut();
            check(cudaStreamCreateWithFlags(&mut stream, 1))?;
            let capture = check(cudaStreamBeginCapture(stream, 1)).and_then(|_| {
                let result = record(stream);
                let finish = check(cudaStreamEndCapture(stream, graph));
                result.and(finish)
            });
            cudaStreamDestroy(stream);
            capture
        })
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
