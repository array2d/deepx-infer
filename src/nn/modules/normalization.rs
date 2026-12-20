use super::activation::Activation;
use crate::storage::{
    cuda_graph::Stream,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;

use crate::rwkernel::residual_normalization;

pub struct RMSNorm {
    weight: DeviceBuffer,
    epsilon: f32,
}

impl RMSNorm {
    pub(crate) fn new(weight: &[f32], epsilon: f32) -> Result<Self> {
        let mut buffer = DeviceBuffer::new(weight.len())?;
        buffer.upload(0, weight)?;
        Ok(Self {
            weight: buffer,
            epsilon,
        })
    }

    pub(crate) fn forward<T: Activation>(
        &self,
        state: &mut Residual<T>,
        accumulate: bool,
        select_rows: bool,
        capture: Option<(&mut DeviceBuffer, usize)>,
        stream: Stream,
    ) -> Result<()> {
        let (features, slot) = match capture {
            Some((features, slot)) => {
                assert!(
                    T::HALF != 0 && slot < 5 && features.size >= state.batch * self.weight.size * 5
                );
                (features.address, slot as i32)
            }
            None => (std::ptr::null_mut(), 0),
        };
        check(unsafe {
            residual_normalization(
                state.hidden.address,
                state.update.address,
                self.weight.address,
                state.records.address,
                state.normalized.address.cast(),
                state.batch.try_into()?,
                self.weight.size.try_into()?,
                self.epsilon,
                accumulate.into(),
                select_rows.into(),
                T::HALF,
                features,
                slot,
                stream,
            )
        })
    }
}

pub(crate) struct Residual<T> {
    pub hidden: DeviceBuffer,
    pub update: DeviceBuffer,
    pub normalized: DeviceBuffer<T>,
    pub records: DeviceBuffer<u64>,
    pub batch: usize,
}
