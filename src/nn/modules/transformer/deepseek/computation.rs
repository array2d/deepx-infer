use crate::storage::DeviceMapping;
use crate::{
    nn::modules::linear::project,
    storage::cuda_memory::{self, DeviceBuffer, check},
};
use anyhow::{Context, Result, ensure};
use std::ffi::c_int;

unsafe extern "C" {
    pub(super) fn quantize_vector(source: *const f32, result: *mut f32, columns: c_int) -> c_int;
    pub(super) fn project_quantized(
        weight: *const u8,
        scale: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: c_int,
        columns: c_int,
        packed: bool,
    ) -> c_int;
    fn gate_expert(
        gate: *const f32,
        up: *const f32,
        result: *mut f32,
        coefficient: f32,
        columns: c_int,
    ) -> c_int;
    fn add_vector(partial: *const f32, result: *mut f32, columns: c_int) -> c_int;
}

pub struct ExpertWorkspace {
    device: i32,
    input: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    hidden: DeviceBuffer,
    activated: DeviceBuffer,
    partial: DeviceBuffer,
    sum: DeviceBuffer,
}

impl ExpertWorkspace {
    pub fn new(device: i32, width: usize, intermediate: usize) -> Result<Self> {
        cuda_memory::select(device)?;
        ensure!(
            width.is_multiple_of(32) && intermediate.is_multiple_of(32),
            "expert block width"
        );
        Ok(Self {
            device,
            input: DeviceBuffer::new(width)?,
            gate: DeviceBuffer::new(intermediate)?,
            up: DeviceBuffer::new(intermediate)?,
            hidden: DeviceBuffer::new(intermediate)?,
            activated: DeviceBuffer::new(intermediate)?,
            partial: DeviceBuffer::new(width)?,
            sum: DeviceBuffer::new(width)?,
        })
    }

    pub fn scores(
        &mut self,
        weights: &DeviceMapping,
        input: &[f32],
        count: usize,
    ) -> Result<Vec<f32>> {
        cuda_memory::select(self.device)?;
        let width = self.input.size;
        ensure!(input.len() == width && count <= width, "router shape");
        let offset = weights
            .elements()
            .checked_sub(width * count)
            .context("router weights")?;
        self.partial.upload(0, input)?;
        check(unsafe {
            project(
                weights.address().add(offset),
                self.partial.address,
                self.sum.address,
                count as i32,
                width as i32,
                1,
            )
        })?;
        check(unsafe { quantize_vector(self.partial.address, self.input.address, width as i32) })?;
        self.sum.download(count)
    }

    pub fn receive(&mut self, primary: &Self) -> Result<()> {
        cuda_memory::select(self.device)?;
        self.input
            .copy_from_peer(self.device, &primary.input, primary.device)
    }

    pub fn merge(&mut self, peer: &Self) -> Result<()> {
        cuda_memory::select(self.device)?;
        self.partial
            .copy_from_peer(self.device, &peer.sum, peer.device)?;
        self.accumulate()
    }

    fn accumulate(&mut self) -> Result<()> {
        check(unsafe { add_vector(self.partial.address, self.sum.address, self.sum.size as i32) })
    }

    pub fn apply(
        &mut self,
        weights: &DeviceMapping,
        offset: usize,
        packed: bool,
        coefficient: f32,
        first: bool,
    ) -> Result<()> {
        measure!("expert_application");
        let width = self.input.size;
        let intermediate = self.gate.size;
        let matrix = width * intermediate;
        let bytes = if packed { matrix / 2 } else { matrix };
        let stride = bytes + if packed { matrix / 32 } else { matrix / 1024 };
        ensure!(
            offset + 3 * stride <= weights.elements() * 4,
            "expert weight range"
        );
        let projection = |index: usize, input: &DeviceBuffer, output: &DeviceBuffer| {
            let address = weights
                .address()
                .cast::<u8>()
                .wrapping_add(offset + stride * index);
            check(unsafe {
                project_quantized(
                    address,
                    address.add(bytes),
                    input.address,
                    output.address,
                    output.size as i32,
                    input.size as i32,
                    packed,
                )
            })
        };
        projection(0, &self.input, &self.gate)?;
        projection(2, &self.input, &self.up)?;
        check(unsafe {
            gate_expert(
                self.gate.address,
                self.up.address,
                self.hidden.address,
                coefficient,
                intermediate as i32,
            )
        })?;
        check(unsafe {
            quantize_vector(
                self.hidden.address,
                self.activated.address,
                intermediate as i32,
            )
        })?;
        if first {
            projection(1, &self.activated, &self.sum)
        } else {
            projection(1, &self.activated, &self.partial)?;
            self.accumulate()
        }
    }

    pub fn output(&self) -> Result<Vec<f32>> {
        self.sum.download(self.sum.size)
    }
}
