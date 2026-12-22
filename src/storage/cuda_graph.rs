use super::cuda_memory::check;
use anyhow::Result;
use std::{ffi::c_void, ptr::null_mut};

pub(crate) type Stream = *mut c_void;
pub(crate) type Handle = *mut c_void;

#[repr(C)]
pub(crate) struct KernelChain {
    pub graph: Handle,
    pub previous: Handle,
}

impl KernelChain {
    pub(crate) fn depends_on(&self, source: Handle) -> Result<()> {
        check(unsafe { cudaGraphAddDependencies(self.graph, &source, &self.previous, 1) })
    }
}

use crate::rwkernel::{last_kernel, record_kernels};
unsafe extern "C" {
    fn cudaGraphAddDependencies(
        graph: Handle,
        from: *const Handle,
        to: *const Handle,
        count: usize,
    ) -> i32;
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

    pub(crate) fn define(nodes: impl FnOnce(&Recording) -> Result<()>) -> Result<Self> {
        Self::instantiate(|graph| {
            check(unsafe { cudaGraphCreate(graph, 0) })?;
            let recording = Recording {
                graph: *graph,
                #[cfg(feature = "inference-profile")]
                timeline: Default::default(),
            };
            recording.resume(null_mut());
            nodes(&recording)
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

pub(crate) struct Recording {
    #[cfg(feature = "inference-profile")]
    pub(crate) timeline: std::cell::RefCell<Option<crate::inference_profile::Timeline>>,
    pub(crate) graph: Handle,
}

impl Recording {
    pub(crate) fn last(&self) -> Handle {
        unsafe { last_kernel() }
    }

    pub(crate) fn resume(&self, node: Handle) {
        unsafe { record_kernels(self.graph, node) }
    }

    pub(crate) fn join(&self, dependencies: &[Handle]) -> Result<()> {
        let mut barrier = null_mut();
        check(unsafe {
            cudaGraphAddEmptyNode(
                &mut barrier,
                self.graph,
                dependencies.as_ptr(),
                dependencies.len(),
            )
        })?;
        self.resume(barrier);
        Ok(())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        unsafe { record_kernels(null_mut(), null_mut()) }
    }
}
