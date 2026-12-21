use super::Region;
use crate::storage::cuda_memory;
use anyhow::{Result, ensure};
use std::{
    ffi::{CStr, c_void},
    io::{Read, Write},
    net::TcpStream,
    ptr,
    time::Instant,
};

#[repr(C)]
struct Identifier([u8; 128]);

type Communicator = *mut c_void;

#[link(name = "libnccl.so.2", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn ncclGetUniqueId(identifier: *mut Identifier) -> i32;
    fn ncclGetErrorString(status: i32) -> *const std::ffi::c_char;
    fn ncclCommInitRank(
        output: *mut Communicator,
        count: i32,
        identifier: Identifier,
        rank: i32,
    ) -> i32;
    fn ncclCommAbort(communicator: Communicator) -> i32;
    fn ncclCommDestroy(communicator: Communicator) -> i32;
    fn ncclCommGetAsyncError(communicator: Communicator, status: *mut i32) -> i32;
    fn ncclGroupStart() -> i32;
    fn ncclGroupEnd() -> i32;
    fn ncclBroadcast(
        source: *const u8,
        destination: *mut u8,
        count: usize,
        datatype: i32,
        root: i32,
        communicator: Communicator,
        stream: *mut c_void,
    ) -> i32;
    fn cudaStreamQuery(stream: *mut c_void) -> i32;
}

fn check(status: i32) -> Result<()> {
    ensure!(status == 0, "NCCL {:?}", unsafe {
        CStr::from_ptr(ncclGetErrorString(status))
    });
    Ok(())
}

pub(super) struct Channel {
    communicator: Communicator,
    device: i32,
    active: bool,
}

impl Channel {
    fn create(device: i32, rank: i32, count: i32, identifier: Identifier) -> Result<Self> {
        cuda_memory::on_device(device, || {
            let mut communicator = ptr::null_mut();
            check(unsafe { ncclCommInitRank(&mut communicator, count, identifier, rank) })?;
            Ok(Self {
                communicator,
                device,
                active: false,
            })
        })
    }

    pub(super) fn connect(device: i32, rank: i32, control: &mut TcpStream) -> Result<Self> {
        let mut identifier = Identifier([0; 128]);
        if rank == 0 {
            check(unsafe { ncclGetUniqueId(&mut identifier) })?;
            control.write_all(&identifier.0)?;
        } else {
            control.read_exact(&mut identifier.0)?;
        }
        Self::create(device, rank, 2, identifier)
    }

    pub(super) fn transfer(&mut self, regions: &[Region], deadline: Instant) -> Result<()> {
        const UNSIGNED_BYTE: i32 = 1;
        const NOT_READY: i32 = 600;
        self.active = true;
        cuda_memory::on_device(self.device, || {
            check(unsafe { ncclGroupStart() })?;
            let queued = regions
                .iter()
                .filter(|region| region.device == self.device)
                .try_for_each(|region| {
                    check(unsafe {
                        ncclBroadcast(
                            region.address,
                            region.address,
                            region.bytes,
                            UNSIGNED_BYTE,
                            0,
                            self.communicator,
                            ptr::null_mut(),
                        )
                    })
                });
            let submitted = unsafe { ncclGroupEnd() };
            queued?;
            check(submitted)?;
            loop {
                let mut status = 0;
                check(unsafe { ncclCommGetAsyncError(self.communicator, &mut status) })?;
                check(status)?;
                let ready = unsafe { cudaStreamQuery(ptr::null_mut()) };
                if ready != NOT_READY {
                    return cuda_memory::check(ready);
                }
                ensure!(Instant::now() < deadline, "GPU handoff timed out");
                std::thread::yield_now();
            }
        })?;
        self.active = false;
        Ok(())
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        let _ = cuda_memory::on_device(self.device, || {
            check(unsafe {
                if self.active {
                    ncclCommAbort(self.communicator)
                } else {
                    ncclCommDestroy(self.communicator)
                }
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::DeviceMapping;
    use std::time::Duration;

    #[test]
    fn grouped_broadcast_accepts_local_device_mappings() -> Result<()> {
        let mut identifier = Identifier([0; 128]);
        check(unsafe { ncclGetUniqueId(&mut identifier) })?;
        let mut channel = Channel::create(0, 0, 1, identifier)?;
        let mapping = DeviceMapping::allocate_bytes(128 * 1024)?;
        let data = vec![71u8; mapping.bytes()];
        unsafe { cuda_memory::upload(mapping.address().cast(), &data)? };
        let regions = (0..128)
            .map(|index| Region {
                device: 0,
                address: mapping.address().cast::<u8>().wrapping_add(index * 1024),
                bytes: 1024,
            })
            .collect::<Vec<_>>();
        channel.transfer(&regions, Instant::now() + Duration::from_secs(10))?;
        let mut output = vec![0; data.len()];
        cuda_memory::download_bytes(&mapping, &mut output)?;
        assert_eq!(output, data);
        Ok(())
    }
}
