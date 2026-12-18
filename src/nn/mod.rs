pub mod functional;
pub mod modules;
pub use modules::*;

use crate::storage::cuda_memory::DeviceBuffer;
use anyhow::Result;

pub struct Workspace {
    input: DeviceBuffer,
    output: DeviceBuffer,
    record: DeviceBuffer<u64>,
}

impl Workspace {
    fn reserve(&mut self, input: usize, output: usize) -> Result<()> {
        if input > self.input.size {
            self.input = DeviceBuffer::new(input)?;
        }
        if output > self.output.size {
            self.output = DeviceBuffer::new(output)?;
        }
        Ok(())
    }

    pub fn new(maximum: usize) -> Result<Self> {
        Ok(Self {
            input: DeviceBuffer::new(maximum)?,
            output: DeviceBuffer::new(maximum)?,
            record: DeviceBuffer::new(3)?,
        })
    }
}
