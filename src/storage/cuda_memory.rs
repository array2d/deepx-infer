use anyhow::{Result, ensure};
use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_int, c_void},
    panic::Location,
    ptr,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Readback {
    OutsideInference,
    Inference,
    RejectInference,
    Checkpoint,
}

thread_local! {
    static READBACK: Cell<Readback> = const { Cell::new(Readback::OutsideInference) };
}

#[must_use]
pub(crate) struct ReadbackScope(Readback);

impl Readback {
    pub(crate) fn enter(self) -> ReadbackScope {
        ReadbackScope(READBACK.replace(self))
    }
}

impl Drop for ReadbackScope {
    fn drop(&mut self) {
        READBACK.set(self.0);
    }
}

#[repr(i32)]
enum Transfer {
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

unsafe extern "C" {
    fn cudaGetDeviceCount(count: *mut c_int) -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaDeviceGetPCIBusId(identity: *mut c_char, length: c_int, device: c_int) -> c_int;
    fn cudaDeviceCanAccessPeer(available: *mut c_int, device: c_int, peer: c_int) -> c_int;
    fn cudaDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
    fn cudaHostAlloc(host: *mut *mut c_void, bytes: usize, flags: u32) -> c_int;
    fn cudaHostGetDevicePointer(device: *mut *mut c_void, host: *mut c_void, flags: u32) -> c_int;
    fn cudaFreeHost(host: *mut c_void) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    fn cudaMalloc(address: *mut *mut f32, bytes: usize) -> c_int;
    fn cudaFree(address: *mut f32) -> c_int;
    fn cudaMemcpy2D(
        destination: *mut f32,
        pitch: usize,
        source: *const f32,
        source_pitch: usize,
        width: usize,
        height: usize,
        direction: Transfer,
    ) -> c_int;
    fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        direction: Transfer,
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
    check(unsafe { cudaSetDevice(device) })?;
    crate::rwkernel::select(device);
    Ok(())
}

pub(crate) fn on_device<T>(device: i32, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let previous = current_device()?;
    if previous == device {
        return run();
    }
    select(device)?;
    let result = run();
    select(previous)?;
    result
}

pub(crate) fn device_count() -> Result<usize> {
    let mut count = 0;
    check(unsafe { cudaGetDeviceCount(&mut count) })?;
    Ok(count.try_into()?)
}

pub(crate) fn compute_capability(device: i32) -> Result<i32> {
    const MAJOR: i32 = 75;
    const MINOR: i32 = 76;
    Ok(attribute(device, MAJOR)? * 10 + attribute(device, MINOR)?)
}

pub(super) fn attribute(device: i32, attribute: i32) -> Result<i32> {
    let mut value = 0;
    check(unsafe { cudaDeviceGetAttribute(&mut value, attribute, device) })?;
    Ok(value)
}

pub(super) fn direct_access(device: i32, peer: i32) -> Result<bool> {
    let mut available = 0;
    check(unsafe { cudaDeviceCanAccessPeer(&mut available, device, peer) })?;
    Ok(available == 1)
}

pub fn identity(device: i32) -> Result<String> {
    let mut bus = [0; 32];
    check(unsafe { cudaDeviceGetPCIBusId(bus.as_mut_ptr(), bus.len() as i32, device) })?;
    Ok(unsafe { CStr::from_ptr(bus.as_ptr()) }.to_str()?.into())
}

#[cfg(test)]
pub(crate) fn eight_peer_devices() -> Result<[i32; 8]> {
    const DEVICES: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    static CONNECT: std::sync::Once = std::sync::Once::new();
    CONNECT.call_once(|| connect(&DEVICES).expect("eight peer-connected CUDA devices"));
    select(0)?;
    Ok(DEVICES)
}

pub fn connect(devices: &[i32]) -> Result<()> {
    for &device in devices {
        for &peer in devices.iter().filter(|&&peer| peer != device) {
            ensure!(
                direct_access(device, peer)?,
                "direct access required from GPU {device} to GPU {peer}"
            );
        }
    }
    for &device in devices {
        select(device)?;
        for &peer in devices.iter().filter(|&&peer| peer != device) {
            check(unsafe { cudaDeviceEnablePeerAccess(peer, 0) })?;
        }
    }
    Ok(())
}

pub(crate) fn available_bytes() -> Result<usize> {
    let (mut free, mut total) = (0, 0);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
    Ok(free)
}

pub(crate) fn current_device() -> Result<i32> {
    let mut device = 0;
    check(unsafe { cudaGetDevice(&mut device) })?;
    Ok(device)
}

pub(crate) fn initialize() -> Result<i32> {
    check(unsafe { cudaFree(ptr::null_mut()) })?;
    current_device()
}

pub(crate) fn synchronize() -> Result<()> {
    check(unsafe { cudaStreamSynchronize(ptr::null_mut()) })
}

pub(crate) unsafe fn copy_device(
    destination: *mut u8,
    source: *const u8,
    bytes: usize,
) -> Result<()> {
    check(unsafe {
        cudaMemcpy(
            destination.cast(),
            source.cast(),
            bytes,
            Transfer::DeviceToDevice,
        )
    })
}

pub(crate) fn copy_shard(
    destination: &super::DeviceMapping,
    offset: usize,
    source: &[(*const u8, usize)],
) -> Result<()> {
    let mut cursor = offset;
    for &(address, bytes) in source {
        assert!(cursor + bytes <= destination.bytes());
        unsafe {
            copy_device(
                destination.address().cast::<u8>().add(cursor),
                address,
                bytes,
            )?
        };
        cursor += bytes;
    }
    synchronize()
}

pub(crate) unsafe fn upload<T>(destination: *mut T, source: &[T]) -> Result<()> {
    measure!("upload", std::mem::size_of_val(source));
    check(unsafe {
        cudaMemcpy(
            destination.cast(),
            source.as_ptr().cast(),
            std::mem::size_of_val(source),
            Transfer::HostToDevice,
        )
    })
}

pub(super) unsafe fn upload_layers(
    destination: *mut u8,
    pitch: usize,
    source: &[u8],
    width: usize,
    layers: usize,
) -> Result<()> {
    let source_pitch = source.len() / layers;
    ensure!(width <= source_pitch, "cache upload exceeds source");
    measure!("upload", width * layers);
    check(unsafe {
        cudaMemcpy2D(
            destination.cast(),
            pitch,
            source.as_ptr().cast(),
            source_pitch,
            width,
            layers,
            Transfer::HostToDevice,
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

impl<T: bytemuck::Pod> DeviceBuffer<T> {
    #[track_caller]
    pub(crate) fn download(&self, length: usize) -> Result<Vec<T>> {
        ensure!(length <= self.size, "device download exceeds allocation");
        let mut values = vec![T::zeroed(); length];
        self.download_into(0, &mut values)?;
        Ok(values)
    }

    #[track_caller]
    pub(crate) fn download_into(&self, offset: usize, values: &mut [T]) -> Result<()> {
        ensure!(
            offset + values.len() <= self.size,
            "device download exceeds allocation"
        );
        let bytes = bytemuck::cast_slice_mut(values);
        unsafe {
            read_device(
                self.address.add(offset).cast(),
                bytes.len(),
                bytes,
                1,
                bytes.len(),
                bytes.len(),
            )
        }
    }

    pub(crate) fn mapped(size: usize) -> Result<Self> {
        let mut host = ptr::null_mut();
        check(unsafe { cudaHostAlloc(&mut host, size * size_of::<T>(), 2) })?;
        let mut buffer = Self {
            address: ptr::null_mut(),
            host: ptr::NonNull::new(host.cast()),
            size,
        };
        let mut device = ptr::null_mut();
        check(unsafe { cudaHostGetDevicePointer(&mut device, host, 0) })?;
        buffer.address = device.cast();
        unsafe { host.cast::<T>().write_bytes(0, size) };
        Ok(buffer)
    }

    pub(crate) fn host_mut(&mut self, length: usize) -> Result<&mut [T]> {
        assert!(length <= self.size);
        let host = self.host.unwrap();
        synchronize()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(host.as_ptr(), length) })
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

#[track_caller]
pub(super) unsafe fn read_device(
    source: *const u8,
    pitch: usize,
    destination: &mut [u8],
    rows: usize,
    width: usize,
    destination_pitch: usize,
) -> Result<()> {
    ensure!(
        width <= pitch
            && width <= destination_pitch
            && (rows - 1) * destination_pitch + width <= destination.len(),
        "readback bounds"
    );
    let bytes = width * rows;
    let phase = READBACK.get();
    let caller = Location::caller();
    eprintln!("warning CUDA D2H phase={phase:?} bytes={bytes} rows={rows} caller={caller}");
    ensure!(
        phase != Readback::RejectInference,
        "CUDA D2H forbidden in inference at {caller}"
    );
    measure!("download", bytes);
    let target = destination.as_mut_ptr();
    check(unsafe {
        if pitch == width && destination_pitch == width {
            cudaMemcpy(target.cast(), source.cast(), bytes, Transfer::DeviceToHost)
        } else {
            cudaMemcpy2D(
                target.cast(),
                destination_pitch,
                source.cast(),
                pitch,
                width,
                rows,
                Transfer::DeviceToHost,
            )
        }
    })
}

#[track_caller]
pub(crate) fn download_bytes(mapping: &super::DeviceMapping, destination: &mut [u8]) -> Result<()> {
    ensure!(
        destination.len() <= mapping.bytes(),
        "mapping download range"
    );
    unsafe {
        read_device(
            mapping.address().cast(),
            destination.len(),
            destination,
            1,
            destination.len(),
            destination.len(),
        )
    }
}

#[track_caller]
pub(crate) fn download_layers_into(
    page: &super::DeviceMapping,
    row_bytes: usize,
    start: usize,
    layers: usize,
    destination: &mut [u8],
) -> Result<()> {
    let pitch = page.bytes() / layers;
    let offset = start * row_bytes;
    ensure!(
        destination.len().is_multiple_of(layers * row_bytes)
            && offset + destination.len() / layers <= pitch,
        "cache page range"
    );
    unsafe {
        read_device(
            page.address().cast::<u8>().add(offset),
            pitch,
            destination,
            layers,
            destination.len() / layers,
            destination.len() / layers,
        )
    }
}

#[track_caller]
pub(crate) fn download_page_rows(
    page: &super::DeviceMapping,
    row_bytes: usize,
    start: usize,
    count: usize,
    layers: usize,
    destination: &mut [u8],
) -> Result<()> {
    let pitch = page.bytes() / layers;
    let offset = start * row_bytes;
    let width = count * row_bytes;
    ensure!(
        destination.len() == page.bytes() && offset + width <= pitch,
        "cache page range"
    );
    unsafe {
        read_device(
            page.address().cast::<u8>().add(offset),
            pitch,
            &mut destination[offset..],
            layers,
            width,
            pitch,
        )
    }
}

#[cfg(test)]
#[track_caller]
pub(crate) fn download_layers(
    page: &super::DeviceMapping,
    stride: usize,
    start: usize,
    count: usize,
    layers: usize,
) -> Result<Vec<u16>> {
    let mut values = vec![0u16; layers * count * stride];
    download_layers_into(
        page,
        stride * size_of::<u16>(),
        start,
        layers,
        bytemuck::cast_slice_mut(&mut values),
    )?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_readback_before_copy_and_restore_outer_scope() -> Result<()> {
        let mut source = DeviceBuffer::new(4)?;
        source.upload(0, &[10u32, 20, 30, 40])?;
        let page = super::super::DeviceMapping::allocate(8)?;
        let mut destination = [0u8; 16];
        let _step = Readback::RejectInference.enter();
        assert!(source.download(4).is_err());
        assert!(download_bytes(&page, &mut destination).is_err());
        assert!(download_layers_into(&page, 4, 1, 2, &mut destination).is_err());
        assert_eq!(destination, [0; 16]);
        {
            let _checkpoint = Readback::Checkpoint.enter();
            assert_eq!(source.download(4)?, [10, 20, 30, 40]);
        }
        assert!(source.download(4).is_err());
        Ok(())
    }
}
