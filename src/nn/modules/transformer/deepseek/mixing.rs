use super::{
    attention::normalize_projection,
    experts::{LAYERS, WIDTH},
    projection::Projections,
    text::vector,
};
use crate::storage::{
    Store,
    cuda_memory::{DeviceBuffer, check},
};
use anyhow::Result;

unsafe extern "C" {
    fn collapse_streams(
        hidden: *const f32,
        coefficients: *const f32,
        indices: *const i32,
        output: *mut f32,
        batch: i32,
        rows: i32,
        first: i32,
        select_rows: i32,
    ) -> i32;
    fn mix_coefficients(
        hidden: *const f32,
        coefficients: *mut f32,
        parameters: *const f32,
        batch: i32,
    ) -> i32;
    fn expand_streams(
        hidden: *mut f32,
        coefficients: *const f32,
        update: *const f32,
        batch: i32,
    ) -> i32;
    fn inject_engram(
        hidden: *mut f32,
        projection: *const f32,
        weights: *const f32,
        batch: i32,
    ) -> i32;
}

pub(super) struct Streams {
    hidden: DeviceBuffer,
    coefficients: DeviceBuffer,
    parameters: DeviceBuffer,
    gains: DeviceBuffer,
    indices: DeviceBuffer<i32>,
    batch: usize,
    scored: usize,
}

impl Streams {
    pub(super) fn load(store: &mut Store) -> Result<Self> {
        let mut parameters = Vec::new();
        let mut gains = Vec::new();
        for layer in 0..LAYERS {
            for name in ["attn", "ffn"] {
                for (part, length) in [("scale", 3), ("base", 24)] {
                    let key = format!("deepseek/layers/{layer}/hc_{name}_{part}");
                    let data = store.weight_page(&key, 0)?;
                    anyhow::ensure!(data.len() == length * 4, "invalid mixing parameter {key}");
                    parameters.extend_from_slice(bytemuck::cast_slice::<_, f32>(data));
                }
                gains.extend(vector(
                    store,
                    &format!("layers/{layer}/{name}_norm/weight"),
                    WIDTH,
                )?);
            }
        }
        gains.extend(vector(store, "norm/weight", WIDTH)?);
        let upload = |data: &[f32]| -> Result<DeviceBuffer> {
            let mut buffer = DeviceBuffer::new(data.len())?;
            buffer.upload(0, data)?;
            Ok(buffer)
        };
        Ok(Self {
            hidden: DeviceBuffer::new(4 * WIDTH)?,
            coefficients: DeviceBuffer::new(24)?,
            parameters: upload(&parameters)?,
            gains: upload(&gains)?,
            indices: DeviceBuffer::new(1)?,
            batch: 0,
            scored: 0,
        })
    }

    pub(super) fn begin(&mut self, hidden: &[f32], indices: &[i32]) -> Result<()> {
        self.batch = hidden.len() / (4 * WIDTH);
        self.scored = indices.len();
        if self.batch > self.indices.size {
            self.hidden = DeviceBuffer::new(self.batch * 4 * WIDTH)?;
            self.coefficients = DeviceBuffer::new(self.batch * 24)?;
            self.indices = DeviceBuffer::new(self.batch)?;
        }
        self.hidden.upload(0, hidden)?;
        if !indices.is_empty() {
            self.indices.upload(0, indices)?;
        }
        Ok(())
    }

    pub(super) fn inject(&mut self, projection: &DeviceBuffer, gate: &DeviceBuffer) -> Result<()> {
        check(unsafe {
            inject_engram(
                self.hidden.address,
                projection.address,
                gate.address,
                self.batch.try_into()?,
            )
        })
    }

    pub(super) fn collapse(&self, output: &mut DeviceBuffer, stage: usize) -> Result<()> {
        let final_stage = stage == LAYERS * 2;
        let rows = if final_stage { self.scored } else { self.batch };
        check(unsafe {
            collapse_streams(
                self.hidden.address,
                self.coefficients.address,
                self.indices.address,
                output.address,
                self.batch.try_into()?,
                rows.try_into()?,
                (stage == 0).into(),
                final_stage.into(),
            )
        })?;
        check(unsafe {
            normalize_projection(
                output.address,
                self.gains.address.add(stage * WIDTH),
                rows.try_into()?,
                WIDTH as i32,
            )
        })
    }

    pub(super) fn mix(
        &mut self,
        projections: &Projections,
        stage: usize,
        name: &str,
    ) -> Result<()> {
        projections.project(
            name,
            &self.hidden,
            &mut self.coefficients,
            self.batch * 4 * WIDTH,
        )?;
        check(unsafe {
            mix_coefficients(
                self.hidden.address,
                self.coefficients.address,
                self.parameters.address.add(stage * 27),
                self.batch.try_into()?,
            )
        })
    }

    pub(super) fn expand(&mut self, output: &DeviceBuffer) -> Result<()> {
        measure!("mix_output");
        check(unsafe {
            expand_streams(
                self.hidden.address,
                self.coefficients.address,
                output.address,
                self.batch.try_into()?,
            )
        })
    }
}
