use super::activation::Activation;
use crate::storage::{
    cuda_graph::Stream,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;

unsafe extern "C" {
    fn residual_normalization(
        hidden: *mut f32,
        residual: *const f32,
        weight: *const f32,
        records: *const u64,
        output: *mut std::ffi::c_void,
        batch: i32,
        columns: i32,
        epsilon: f32,
        accumulate: i32,
        select_rows: i32,
        half_precision: i32,
        stream: Stream,
    ) -> i32;
}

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
        stream: Stream,
    ) -> Result<()> {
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
