use crate::{
    nn::Workspace,
    storage::{DeviceMapping, cuda_memory::check},
};
use anyhow::{Result, ensure};
use std::{ffi::c_int, rc::Rc};

unsafe extern "C" {
    pub(crate) fn project(
        weight: *const f32,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
    ) -> c_int;

    fn project_signed8(
        weight: *const u8,
        vector: *const f32,
        result: *mut f32,
        rows: c_int,
        columns: c_int,
    ) -> c_int;

}

#[derive(Clone, Copy)]
pub enum ProjectionFormat {
    Float32E8M23,
    Quantized8,
}

impl ProjectionFormat {
    pub fn stride(self, columns: usize) -> usize {
        match self {
            Self::Float32E8M23 => columns * 4,
            Self::Quantized8 => columns / 32 * 34,
        }
    }
}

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
                    ProjectionFormat::Quantized8 => columns.is_multiple_of(32),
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

    pub fn forward(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let rows = self.rows;
        ensure!(
            input.len() == self.columns && rows <= work.output.size,
            "projection shape"
        );
        work.input.upload(0, input)?;
        let weight = self.data.address().cast::<u8>().wrapping_add(self.offset);
        let vector = work.input.address;
        let output = work.output.address;
        let columns = self.columns as i32;
        check(unsafe {
            match self.format {
                ProjectionFormat::Float32E8M23 => {
                    project(weight.cast(), vector, output, rows as i32, columns)
                }
                ProjectionFormat::Quantized8 => {
                    project_signed8(weight, vector, output, rows as i32, columns)
                }
            }
        })?;
        work.output.download(rows)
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
        Ok(())
    }

    #[test]
    fn quantized_projection_reads_signed_blocks_at_byte_offset() -> Result<()> {
        let mut work = Workspace::new(64)?;
        let mut bytes = vec![0; 2];
        for (scale, code) in [(0x3800u16, -3i8), (0x4000, 2), (0xbc00, 4), (0x3400, -8)] {
            bytes.extend(scale.to_le_bytes());
            bytes.extend([code as u8; 32]);
        }
        let mut data = DeviceMapping::allocate_bytes(bytes.len())?;
        data.upload_bytes(0, &bytes)?;
        let matrix = Linear::view(Rc::new(data), 2, ProjectionFormat::Quantized8, 64, 2)?;
        let input = std::array::from_fn::<_, 64, _>(|index| index as f32);
        assert_eq!(matrix.forward(&input, &mut work)?, [5336.0, -5024.0]);
        Ok(())
    }
}
