pub mod float8;
use super::activation::Activation;
use crate::{
    nn::Workspace,
    storage::{
        DeviceMapping,
        cuda_graph::Stream,
        cuda_memory::{DeviceBuffer, check},
    },
};
use anyhow::{Result, ensure};
use std::{ffi::c_int, rc::Rc};

unsafe extern "C" {
    fn gather_embedding(
        weight: *const u8,
        inputs: *const i32,
        previous: *const u32,
        output: *mut f32,
        format: i32,
        batch: i32,
        capacity: i32,
        columns: i32,
        vocabulary: i32,
        stream: Stream,
    ) -> i32;

    pub(crate) fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
        batch: c_int,
    ) -> c_int;

    fn project_stream(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        stream: Stream,
    ) -> i32;
    fn project_float16_e8m7_stream(
        weight: *const u16,
        vector: *const f32,
        result: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        stream: Stream,
    ) -> i32;
    fn project_quantized8_float16(
        weight: *const u8,
        input: *const u16,
        result: *mut u16,
        rows: i32,
        columns: i32,
        batch: i32,
        stream: Stream,
    ) -> i32;
    fn project_quantized8_float32(
        weight: *const u8,
        input: *const u16,
        result: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        stream: Stream,
    ) -> i32;
    fn project_signed8_stream(
        weight: *const u8,
        vector: *const f32,
        result: *mut f32,
        rows: i32,
        columns: i32,
        batch: i32,
        stream: Stream,
    ) -> i32;

}

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum ProjectionFormat {
    Float32E8M23,
    Quantized8,
    Float16E8M7,
}

impl ProjectionFormat {
    pub fn stride(self, columns: usize) -> usize {
        match self {
            Self::Float32E8M23 => columns * 4,
            Self::Float16E8M7 => columns * 2,
            Self::Quantized8 => columns / 32 * 34,
        }
    }
}

#[derive(Clone)]
pub struct Linear {
    format: ProjectionFormat,
    data: Rc<DeviceMapping>,
    offset: usize,
    columns: usize,
    rows: usize,
}

impl Linear {
    pub fn view(
        data: Rc<DeviceMapping>,
        offset: usize,
        format: ProjectionFormat,
        columns: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            columns > 0
                && rows > 0
                && columns * rows <= i32::MAX as usize
                && match format {
                    ProjectionFormat::Float32E8M23 => offset.is_multiple_of(4),
                    ProjectionFormat::Float16E8M7 => offset.is_multiple_of(2),
                    ProjectionFormat::Quantized8 => {
                        offset.is_multiple_of(2) && columns.is_multiple_of(32)
                    }
                }
                && offset + format.stride(columns) * rows <= data.bytes(),
            "invalid matrix"
        );
        Ok(Self {
            data,
            offset,
            format,
            columns,
            rows,
        })
    }

    pub(crate) fn gather(
        &self,
        inputs: &DeviceBuffer<i32>,
        previous: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer,
        batch: usize,
        stream: Stream,
    ) -> Result<()> {
        ensure!(
            batch <= inputs.size && batch * self.columns <= output.size,
            "embedding shape"
        );
        check(unsafe {
            gather_embedding(
                self.data.address().cast::<u8>().add(self.offset),
                inputs.address,
                previous.address,
                output.address,
                self.format as i32,
                batch.try_into()?,
                previous.size.try_into()?,
                self.columns.try_into()?,
                self.rows.try_into()?,
                stream,
            )
        })
    }

    pub fn forward(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let rows = self.rows;
        let batch = input.len() / self.columns;
        ensure!(
            batch > 0
                && input.len() == batch * self.columns
                && batch * rows <= i32::MAX as usize
                && input.len() <= i32::MAX as usize,
            "projection shape"
        );
        work.reserve(input.len(), batch * rows)?;
        work.input.upload(0, input)?;
        self.forward_device(&work.input, &mut work.output, batch, std::ptr::null_mut())?;
        work.output.download(batch * rows)
    }

    pub(crate) fn forward_device<Input: Activation, Output: Activation>(
        &self,
        input: &DeviceBuffer<Input>,
        output: &mut DeviceBuffer<Output>,
        batch: usize,
        stream: Stream,
    ) -> Result<()> {
        ensure!(
            batch > 0 && batch * self.columns <= input.size && batch * self.rows <= output.size,
            "projection buffers"
        );
        let weight = self.data.address().cast::<u8>().wrapping_add(self.offset);
        let rows = self.rows as i32;
        let columns = self.columns as i32;
        let batch = batch.try_into()?;
        if Input::HALF != 0 {
            ensure!(
                matches!(self.format, ProjectionFormat::Quantized8),
                "float16/e5m10 activation requires Q8_0"
            );
            return check(unsafe {
                if Output::HALF != 0 {
                    project_quantized8_float16(
                        weight,
                        input.address.cast(),
                        output.address.cast(),
                        rows,
                        columns,
                        batch,
                        stream,
                    )
                } else {
                    project_quantized8_float32(
                        weight,
                        input.address.cast(),
                        output.address.cast(),
                        rows,
                        columns,
                        batch,
                        stream,
                    )
                }
            });
        }
        assert_eq!(Output::HALF, 0);
        check(unsafe {
            match self.format {
                ProjectionFormat::Float32E8M23 => project_stream(
                    weight.cast(),
                    input.address.cast(),
                    output.address.cast(),
                    rows,
                    columns,
                    batch,
                    stream,
                ),
                ProjectionFormat::Float16E8M7 => project_float16_e8m7_stream(
                    weight.cast(),
                    input.address.cast(),
                    output.address.cast(),
                    rows,
                    columns,
                    batch,
                    stream,
                ),
                ProjectionFormat::Quantized8 => project_signed8_stream(
                    weight,
                    input.address.cast(),
                    output.address.cast(),
                    rows,
                    columns,
                    batch,
                    stream,
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_preserves_partial_warp() -> Result<()> {
        let mut work = Workspace::new(65)?;
        let values: Vec<_> = (0..130).map(|number| number as f32).collect();
        let mut data = DeviceMapping::allocate(values.len())?;
        data.upload(0, &values)?;
        let matrix = Linear::view(Rc::new(data), 0, ProjectionFormat::Float32E8M23, 65, 2)?;
        let result = matrix.forward(&[1.0; 65], &mut work)?;
        assert_eq!(result, [2080.0, 6305.0]);
        for count in [2, 3, 4, 5, 8] {
            let input: Vec<_> = (1..=count).flat_map(|number| [number as f32; 65]).collect();
            let expected: Vec<_> = (1..=count)
                .flat_map(|number| [2080.0 * number as f32, 6305.0 * number as f32])
                .collect();
            assert_eq!(matrix.forward(&input, &mut work)?, expected);
        }
        Ok(())
    }

    #[test]
    fn quantized_projection_preserves_partial_block_groups_and_batches() -> Result<()> {
        let columns = 17 * 32;
        let mut work = Workspace::new(columns)?;
        let mut bytes = vec![0; 2];
        let mut weights = Vec::new();
        for block in 0..34 {
            let scale = [0.5, 2.0, -1.0, 0.25][block % 4];
            bytes.extend(half::f16::from_f32(scale).to_le_bytes());
            for lane in 0..32 {
                let code = (block * 31 + lane) as i8;
                bytes.push(code as u8);
                weights.push(scale * code as f32);
            }
        }
        let mut data = DeviceMapping::allocate_bytes(bytes.len())?;
        data.upload_bytes(0, &bytes)?;
        let data = Rc::new(data);
        let format = ProjectionFormat::Quantized8;
        assert!(Linear::view(data.clone(), 1, format, columns, 2).is_err());
        let matrix = Linear::view(data, 2, format, columns, 2)?;
        for batch in [1, 2, 3, 4, 5, 8] {
            let input: Vec<_> = (0..batch * columns)
                .map(|index| (index % 13) as f32)
                .collect();
            let mut expected = Vec::new();
            for vector in input.chunks_exact(columns) {
                for row in weights.chunks_exact(columns) {
                    expected.push(row.iter().zip(vector).map(|(a, b)| a * b).sum::<f32>());
                }
            }
            assert_eq!(matrix.forward(&input, &mut work)?, expected);
        }
        Ok(())
    }
}
