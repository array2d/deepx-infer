use super::{
    experts::{ACTIVE, COUNT, INTERMEDIATE, WIDTH},
    projection::project_grouped,
};
use crate::{
    nn::modules::linear::project,
    storage::{
        DeviceMapping,
        cuda_memory::{self, Completion, DeviceBuffer, check},
    },
};
use anyhow::{Context, Result, ensure};

unsafe extern "C" {
    pub(super) fn quantize_vector(source: *const f32, result: *mut f32, columns: i32) -> i32;
    fn project_routed(
        records: *const u64,
        input: *const f32,
        output: *mut f32,
        part: i32,
        assignments: i32,
        batch: i32,
    ) -> i32;
    fn gate_expert(
        gate: *const f32,
        up: *const f32,
        records: *const u64,
        result: *mut f32,
        assignments: i32,
        shared: i32,
    ) -> i32;
    fn sum_experts(
        partial: *const f32,
        indices: *const i32,
        result: *mut f32,
        assignments: i32,
        batch: i32,
        shared: i32,
    ) -> i32;
    fn add_vector(partial: *const f32, result: *mut f32, columns: i32) -> i32;
}

pub(super) struct ExpertWorkspace {
    device: i32,
    ready: Completion,
    records: DeviceBuffer<u64>,
    indices: DeviceBuffer<i32>,
    input: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    hidden: DeviceBuffer,
    activated: DeviceBuffer,
    partial: DeviceBuffer,
    sum: DeviceBuffer,
}

impl ExpertWorkspace {
    pub(super) fn new(device: i32, batch: usize) -> Result<Self> {
        cuda_memory::select(device)?;
        let assignments = batch * ACTIVE;
        Ok(Self {
            device,
            ready: Completion::new()?,
            records: DeviceBuffer::new(assignments * 3)?,
            indices: DeviceBuffer::new(assignments)?,
            input: DeviceBuffer::new(batch * WIDTH)?,
            gate: DeviceBuffer::new(assignments * INTERMEDIATE)?,
            up: DeviceBuffer::new(assignments * INTERMEDIATE)?,
            hidden: DeviceBuffer::new(assignments * INTERMEDIATE)?,
            activated: DeviceBuffer::new(assignments * INTERMEDIATE)?,
            partial: DeviceBuffer::new(assignments * WIDTH)?,
            sum: DeviceBuffer::new(batch * WIDTH)?,
        })
    }

    pub(super) fn reserve(&mut self, batch: usize) -> Result<()> {
        if batch * WIDTH > self.input.size {
            *self = Self::new(self.device, batch)?;
        }
        Ok(())
    }

    pub(super) fn scores(&mut self, weights: &DeviceMapping, input: &[f32]) -> Result<Vec<f32>> {
        cuda_memory::select(self.device)?;
        let batch = input.len() / WIDTH;
        let offset = weights
            .elements()
            .checked_sub(WIDTH * COUNT)
            .context("router weights")?;
        self.partial.upload(0, input)?;
        check(unsafe {
            project(
                weights.address().add(offset),
                self.partial.address,
                self.sum.address,
                COUNT as i32,
                WIDTH as i32,
                batch.try_into()?,
            )
        })?;
        check(unsafe {
            quantize_vector(
                self.partial.address,
                self.input.address,
                input.len().try_into()?,
            )
        })?;
        self.sum.download(batch * COUNT)
    }

    pub(super) fn receive(&mut self, primary: &Self, batch: usize) -> Result<()> {
        self.input
            .copy_from_peer(self.device, &primary.input, primary.device, batch * WIDTH)
    }

    pub(super) fn complete(&self) -> Result<()> {
        self.ready.record()
    }

    pub(super) fn merge(&mut self, peer: &Self, batch: usize) -> Result<()> {
        measure!("peer_merge");
        peer.ready.wait()?;
        self.partial
            .copy_from_peer(self.device, &peer.sum, peer.device, batch * WIDTH)?;
        check(unsafe {
            add_vector(
                self.partial.address,
                self.sum.address,
                (batch * WIDTH).try_into()?,
            )
        })
    }

    fn activate(&mut self, count: usize, shared: bool) -> Result<()> {
        check(unsafe {
            gate_expert(
                self.gate.address,
                self.up.address,
                self.records.address,
                self.hidden.address,
                count.try_into()?,
                shared.into(),
            )
        })?;
        check(unsafe {
            quantize_vector(
                self.hidden.address,
                self.activated.address,
                (count * INTERMEDIATE).try_into()?,
            )
        })
    }

    pub(super) fn shared(
        &mut self,
        weights: &DeviceMapping,
        offset: usize,
        batch: usize,
    ) -> Result<()> {
        measure!("shared_expert");
        let elements = WIDTH * INTERMEDIATE;
        let stride = elements + elements / 1024;
        ensure!(
            offset + 3 * stride <= weights.bytes(),
            "shared expert range"
        );
        let projection = |part: usize,
                          input: &DeviceBuffer,
                          output: &DeviceBuffer,
                          rows: usize,
                          columns: usize| {
            let weight = weights
                .address()
                .cast::<u8>()
                .wrapping_add(offset + part * stride);
            let scale = weight.wrapping_add(elements);
            check(unsafe {
                project_grouped(
                    weight,
                    scale,
                    input.address,
                    output.address,
                    rows as i32,
                    columns as i32,
                    1,
                    batch as i32,
                )
            })
        };
        projection(0, &self.input, &self.gate, INTERMEDIATE, WIDTH)?;
        projection(2, &self.input, &self.up, INTERMEDIATE, WIDTH)?;
        self.activate(batch, true)?;
        projection(1, &self.activated, &self.sum, WIDTH, INTERMEDIATE)
    }

    pub(super) fn prepare(
        &mut self,
        records: &[[u64; 3]],
        indices: &[[i32; ACTIVE]],
    ) -> Result<()> {
        self.records.upload(0, records.as_flattened())?;
        self.indices.upload(0, indices.as_flattened())
    }

    pub(super) fn routed(&mut self, batch: usize, assignments: usize, shared: bool) -> Result<()> {
        measure!("routed_experts");
        let count = assignments.try_into()?;
        let rows = batch.try_into()?;
        check(unsafe {
            project_routed(
                self.records.address,
                self.input.address,
                self.gate.address,
                0,
                count,
                rows,
            )
        })?;
        check(unsafe {
            project_routed(
                self.records.address,
                self.input.address,
                self.up.address,
                2,
                count,
                rows,
            )
        })?;
        self.activate(assignments, false)?;
        check(unsafe {
            project_routed(
                self.records.address,
                self.activated.address,
                self.partial.address,
                1,
                count,
                count,
            )
        })?;
        check(unsafe {
            sum_experts(
                self.partial.address,
                self.indices.address,
                self.sum.address,
                count,
                rows,
                shared.into(),
            )
        })
    }

    pub(super) fn output(&self, batch: usize) -> Result<Vec<f32>> {
        self.sum.download(batch * WIDTH)
    }
}
