use super::dspark;
use super::experts::{ACTIVE, COUNT, ExpertTile, INTERMEDIATE, WIDTH};
use crate::{
    nn::modules::linear::float8::{Plan, project_grouped_float8},
    storage::{
        DeviceMapping,
        cuda_memory::{self, DeviceBuffer, check},
    },
};
use anyhow::{Context, Result, ensure};

pub(super) use crate::rwkernel::quantize_vector;
use crate::rwkernel::{
    gate_expert, project_grouped_down, project_grouped_gate_up, project_router,
    project_tiled_experts_bfloat16_16, project_tiled_experts_bfloat16_32, sum_experts,
};

fn route_words(assignments: usize) -> usize {
    let groups = |rows| (COUNT.min(assignments) + assignments.div_ceil(rows)) * (rows + 1);
    (assignments + 1) * 3 + groups(16).max(groups(32)).div_ceil(2)
}

pub(super) struct ExpertWorkspace<const ROUTES: usize = ACTIVE> {
    device: i32,
    pub(super) records: DeviceBuffer<u64>,
    pub(super) indices: DeviceBuffer<i32>,
    pub(super) endpoints: DeviceBuffer<u64>,
    pub(super) input: DeviceBuffer<u16>,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    activated: DeviceBuffer,
    partial: DeviceBuffer,
    pub(super) sum: DeviceBuffer,
}

impl<const ROUTES: usize> ExpertWorkspace<ROUTES> {
    pub(super) fn new(device: i32, batch: usize) -> Result<Self> {
        cuda_memory::select(device)?;
        let assignments = batch * ROUTES;
        Ok(Self {
            device,
            records: DeviceBuffer::new(route_words(assignments))?,
            indices: DeviceBuffer::new(batch * ACTIVE)?,
            endpoints: DeviceBuffer::new(batch * 8 * 2)?,
            input: DeviceBuffer::new(batch * WIDTH)?,
            gate: DeviceBuffer::new(assignments * INTERMEDIATE)?,
            up: DeviceBuffer::new(assignments * INTERMEDIATE)?,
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

    pub(super) fn scores(
        &mut self,
        weights: &DeviceMapping,
        input: &DeviceBuffer,
        batch: usize,
    ) -> Result<&DeviceBuffer> {
        cuda_memory::select(self.device)?;
        ensure!(batch * WIDTH <= input.size, "router input length");
        let offset = weights
            .elements()
            .checked_sub(WIDTH * COUNT)
            .context("router weights")?;
        check(unsafe {
            project_router(
                weights.address().add(offset),
                input.address,
                self.sum.address,
                batch.try_into()?,
            )
        })?;
        Ok(&self.sum)
    }

    fn activate(&mut self, count: i32, shared: bool) -> Result<()> {
        check(unsafe {
            gate_expert(
                self.gate.address,
                self.up.address,
                self.records.address,
                self.activated.address,
                count,
                shared.into(),
            )
        })
    }

    pub(super) fn shared(
        &mut self,
        weights: &DeviceMapping,
        offset: usize,
        batch: usize,
        plan: &Plan,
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
                project_grouped_float8(
                    weight,
                    scale,
                    input.address,
                    output.address,
                    rows as i32,
                    columns as i32,
                    1,
                    batch as i32,
                    plan.kernel(rows, columns, 1, batch).0,
                )
            })
        };
        projection(0, &self.sum, &self.gate, INTERMEDIATE, WIDTH)?;
        projection(2, &self.sum, &self.up, INTERMEDIATE, WIDTH)?;
        self.activate(batch.try_into()?, true)?;
        projection(1, &self.activated, &self.sum, WIDTH, INTERMEDIATE)
    }

    pub(super) fn destinations(&self) -> [u64; 6] {
        [
            self.records.address as u64,
            self.indices.address as u64,
            self.endpoints.address as u64,
            self.input.address as u64,
            self.sum.address as u64,
            self.partial.address as u64,
        ]
    }

    pub(super) fn project_routes(&mut self, batch: usize, tile: ExpertTile) -> Result<()> {
        measure!("routed_experts");
        const { assert!(ROUTES == dspark::ROUTES || ROUTES == ACTIVE) }
        let assignments = batch * ROUTES;
        let count = assignments.try_into()?;
        let project = match tile {
            ExpertTile::Scalar => return self.project_scalar(count),
            ExpertTile::Rows16 => project_tiled_experts_bfloat16_16,
            ExpertTile::Rows32 => project_tiled_experts_bfloat16_32,
        };
        check(unsafe {
            project(
                self.records.address,
                self.input.address,
                self.gate.address.cast(),
                self.up.address.cast(),
                self.activated.address.cast(),
                self.partial.address,
                count,
            )
        })
    }

    fn project_scalar(&mut self, count: i32) -> Result<()> {
        check(unsafe {
            project_grouped_gate_up(
                self.records.address,
                self.input.address,
                self.gate.address,
                self.up.address,
                count,
            )
        })?;
        self.activate(count, false)?;
        check(unsafe {
            project_grouped_down(
                self.records.address,
                self.activated.address,
                self.partial.address,
                count,
            )
        })
    }

    pub(super) fn reduce(&mut self, batch: usize, shared: bool, tile: ExpertTile) -> Result<()> {
        self.project_routes(batch, tile)?;
        check(unsafe {
            sum_experts(
                self.partial.address,
                self.indices.address,
                self.sum.address,
                (batch * ROUTES).try_into()?,
                batch.try_into()?,
                shared.into(),
            )
        })
    }
}

#[test]
fn route_words_cover_each_expert_tail() {
    for batch in 1..=4096 {
        let assignments = batch * ACTIVE;
        let available = (route_words(assignments) - (assignments + 1) * 3) * 2;
        for rows in [16, 32] {
            for experts in 1..=COUNT.min(assignments) {
                let tiles = experts + (assignments - experts) / rows;
                assert!(tiles * (rows + 1) <= available);
            }
        }
    }
}
