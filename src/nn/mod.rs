pub mod functional;
pub mod modules;
pub use modules::*;

use crate::storage::cuda_memory::DeviceBuffer;
use anyhow::Result;

pub struct Workspace {
    input: DeviceBuffer,
    output: DeviceBuffer,
}

impl Workspace {
    pub fn new(maximum: usize) -> Result<Self> {
        Ok(Self {
            input: DeviceBuffer::new(maximum)?,
            output: DeviceBuffer::new(maximum)?,
        })
    }
}
