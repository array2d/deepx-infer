use anyhow::{Result, ensure};
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    ptr,
};

unsafe extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaDeviceGetPCIBusId(identity: *mut c_char, length: c_int, device: c_int) -> c_int;
    fn cudaDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
    fn cudaMemcpyPeerAsync(
        destination: *mut f32,
        destination_device: c_int,
        source: *const f32,
        source_device: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaHostAlloc(host: *mut *mut f32, bytes: usize, flags: u32) -> c_int;
    fn cudaHostGetDevicePointer(device: *mut *mut f32, host: *mut f32, flags: u32) -> c_int;
    fn cudaFreeHost(host: *mut f32) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    fn cudaMalloc(address: *mut *mut f32, bytes: usize) -> c_int;
    fn cudaFree(address: *mut f32) -> c_int;
    fn cudaMemcpy2DAsync(
        destination: *mut f32,
        pitch: usize,
        source: *const f32,
        source_pitch: usize,
        width: usize,
        height: usize,
        direction: c_int,
        stream: super::cuda_graph::Stream,
    ) -> c_int;
    fn cudaMemcpy2D(
        destination: *mut f32,
        pitch: usize,
        source: *const f32,
        source_pitch: usize,
        width: usize,
        height: usize,
        direction: c_int,
    ) -> c_int;
    fn cudaMemcpy(
        destination: *mut f32,
        source: *const f32,
        bytes: usize,
        direction: c_int,
    ) -> c_int;
    fn cudaGetErrorString(status: c_int) -> *const c_char;
}
pub(crate) fn check(status: c_int) -> Result<()> {
    ensure!(status == 0, "CUDA {:?}", unsafe {
        CStr::from_ptr(cudaGetErrorString(status))
    });
    Ok(())
}

pub fn select(device: i32) -> Result<()> {
    check(unsafe { cudaSetDevice(device) })
}

pub fn identity(device: i32) -> Result<String> {
    let mut bus = [0; 32];
    check(unsafe { cudaDeviceGetPCIBusId(bus.as_mut_ptr(), bus.len() as i32, device) })?;
    Ok(unsafe { CStr::from_ptr(bus.as_ptr()) }.to_str()?.into())
}

pub fn connect(primary: i32, peer: i32) -> Result<()> {
    for (device, remote) in [(primary, peer), (peer, primary)] {
        select(device)?;
        check(unsafe { cudaDeviceEnablePeerAccess(remote, 0) })?;
    }
    Ok(())
}

pub(crate) fn initialize() -> Result<()> {
    check(unsafe { cudaFree(ptr::null_mut()) })
}

pub(crate) unsafe fn upload<T>(destination: *mut T, source: &[T]) -> Result<()> {
    measure!("upload", std::mem::size_of_val(source));
    check(unsafe {
        cudaMemcpy(
            destination.cast(),
            source.as_ptr().cast(),
            std::mem::size_of_val(source),
            1,
        )
    })
}

pub struct DeviceBuffer<T = f32> {
    pub(crate) address: *mut T,
    host: Option<ptr::NonNull<T>>,
    pub(crate) size: usize,
}

impl<T> DeviceBuffer<T> {
    pub fn new(size: usize) -> Result<Self> {
        let mut address = ptr::null_mut();
        check(unsafe { cudaMalloc(&mut address, size * size_of::<T>()) })?;
        Ok(Self {
            address: address.cast(),
            host: None,
            size,
        })
    }

    pub fn upload(&mut self, offset: usize, source: &[T]) -> Result<()> {
        ensure!(
            offset + source.len() <= self.size,
            "device upload exceeds allocation"
        );
        unsafe { upload(self.address.wrapping_add(offset), source) }
    }
}

impl DeviceBuffer {
    pub(crate) fn mapped(size: usize) -> Result<Self> {
        let mut host = ptr::null_mut();
        check(unsafe { cudaHostAlloc(&mut host, size * size_of::<f32>(), 2) })?;
        let mut buffer = Self {
            address: ptr::null_mut(),
            host: ptr::NonNull::new(host),
            size,
        };
        check(unsafe { cudaHostGetDevicePointer(&mut buffer.address, host, 0) })?;
        unsafe { host.write_bytes(0, size) };
        Ok(buffer)
    }

    pub(crate) fn host_mut(&mut self, length: usize) -> Result<&mut [f32]> {
        assert!(length <= self.size);
        let host = self.host.unwrap();
        check(unsafe { cudaStreamSynchronize(ptr::null_mut()) })?;
        Ok(unsafe { std::slice::from_raw_parts_mut(host.as_ptr(), length) })
    }

    pub(crate) fn capture_columns(
        &mut self,
        input: &Self,
        width: usize,
        batch: usize,
        index: usize,
        count: usize,
        stream: super::cuda_graph::Stream,
    ) -> Result<()> {
        ensure!(
            index < count && batch * width <= input.size && batch * width * count <= self.size,
            "hidden state capture dimensions"
        );
        check(unsafe {
            cudaMemcpy2DAsync(
                self.address.wrapping_add(width * index),
                width * count * 4,
                input.address,
                width * 4,
                width * 4,
                batch,
                3,
                stream,
            )
        })
    }

    pub(crate) fn copy_from_peer(
        &mut self,
        device: i32,
        source: &Self,
        peer: i32,
        elements: usize,
    ) -> Result<()> {
        ensure!(
            elements <= self.size && elements <= source.size,
            "peer transfer length"
        );
        measure!("peer_copy", elements * 4);
        check(unsafe {
            cudaMemcpyPeerAsync(
                self.address,
                device,
                source.address,
                peer,
                elements * 4,
                ptr::null_mut(),
            )
        })
    }

    pub(crate) fn download(&self, length: usize) -> Result<Vec<f32>> {
        ensure!(length <= self.size, "device download exceeds allocation");
        let mut values = vec![0.0; length];
        measure!("download", length * 4);
        check(unsafe { cudaMemcpy(values.as_mut_ptr(), self.address, length * 4, 2) })?;
        Ok(values)
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            match self.host {
                Some(host) => {
                    cudaFreeHost(host.as_ptr().cast());
                }
                None => {
                    cudaFree(self.address.cast());
                }
            }
        }
    }
}

pub(crate) fn download_layers(
    page: &super::DeviceMapping,
    stride: usize,
    start: usize,
    count: usize,
    layers: usize,
) -> Result<Vec<f32>> {
    let pitch = page.elements() / layers;
    ensure!(start + count <= pitch / stride, "cache page range");
    let width = count * stride;
    let mut values = vec![0.0; layers * width];
    measure!("download", layers * width * 4);
    check(unsafe {
        cudaMemcpy2D(
            values.as_mut_ptr(),
            width * 4,
            page.address().wrapping_add(start * stride),
            pitch * 4,
            width * 4,
            layers,
            2,
        )
    })?;
    Ok(values)
}

pub(crate) struct Completion(*mut c_void);

impl Completion {
    pub(crate) fn new() -> Result<Self> {
        let mut event = ptr::null_mut();
        check(unsafe { cudaEventCreateWithFlags(&mut event, 2) })?;
        Ok(Self(event))
    }

    pub(crate) fn record(&self) -> Result<()> {
        check(unsafe { cudaEventRecord(self.0, ptr::null_mut()) })
    }

    pub(crate) fn wait(&self) -> Result<()> {
        check(unsafe { cudaStreamWaitEvent(ptr::null_mut(), self.0, 0) })
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        unsafe {
            cudaEventDestroy(self.0);
        }
    }
}
