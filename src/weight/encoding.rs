use Encoding::*;
use anyhow::Result;
use half::{bf16 as Float16E8M7, f16 as Float16E5M10};

#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) enum Encoding {
    Float32E8M23,
    Float16E5M10,
    Float16E8M7,
    Float8E4M3,
    Float8E8M0,
    Quantized8,
    Quantized4K,
    Quantized5K,
    Quantized6K,
    Nonlinear4,
}

impl Encoding {
    pub(super) fn block(self) -> (usize, usize) {
        match self {
            Float32E8M23 => (1, 4),
            Float8E4M3 | Float8E8M0 => (1, 1),
            Float16E5M10 | Float16E8M7 => (1, 2),
            Quantized8 => (32, 34),
            Quantized4K => (256, 144),
            Quantized5K => (256, 176),
            Quantized6K => (256, 210),
            Nonlinear4 => (32, 18),
        }
    }
}

pub(crate) fn float8_e4_m3(code: u8) -> f32 {
    let magnitude = code & 127;
    let value = match magnitude {
        0..=7 => f32::from(magnitude) / 512.0,
        127 => f32::NAN,
        _ => f32::from_bits((u32::from(magnitude) << 20) + (120 << 23)),
    };
    f32::from_bits(value.to_bits() | (u32::from(code & 128) << 24))
}

pub(super) fn float8_e8_m0(exponent: u8) -> f32 {
    match exponent {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(exponent) << 23),
    }
}

fn float16_e5_m10(bytes: &[u8]) -> f32 {
    Float16E5M10::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

pub(super) fn dequantize(format: Encoding, bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    let (elements, length) = format.block();
    for data in bytes.chunks_exact(length) {
        match format {
            Float8E4M3 => output.push(float8_e4_m3(data[0])),
            Float8E8M0 => output.push(float8_e8_m0(data[0])),
            Float32E8M23 => output.push(f32::from_le_bytes(data.try_into()?)),
            Float16E5M10 => output.push(float16_e5_m10(data)),
            Float16E8M7 => output.push(Float16E8M7::from_le_bytes(data.try_into()?).to_f32()),
            Quantized8 => output.extend(
                data[2..]
                    .iter()
                    .map(|&code| float16_e5_m10(data) * code as i8 as f32),
            ),
            Nonlinear4 => {
                let levels = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                for shift in [0, 4] {
                    output.extend(data[2..].iter().map(|&code| {
                        float16_e5_m10(data) * levels[((code >> shift) & 15) as usize] as f32
                    }));
                }
            }
            Quantized4K | Quantized5K => {
                let scales = &data[4..16];
                let codes = &data[length - 128..];
                for group in 0..8 {
                    let (scale, minimum) = if group < 4 {
                        (scales[group] & 63, scales[group + 4] & 63)
                    } else {
                        (
                            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
                            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
                        )
                    };
                    for lane in 0..32 {
                        let low = (codes[group / 2 * 32 + lane] >> (group % 2 * 4)) & 15;
                        let high = if format == Quantized5K {
                            ((data[16 + lane] >> group) & 1) << 4
                        } else {
                            0
                        };
                        output.push(
                            float16_e5_m10(data) * scale as f32 * (low | high) as f32
                                - float16_e5_m10(&data[2..]) * minimum as f32,
                        );
                    }
                }
            }
            Quantized6K => {
                for index in 0..elements {
                    let group = index / 32;
                    let lane = index % 32;
                    let low =
                        (data[group / 4 * 64 + group % 2 * 32 + lane] >> (group % 4 / 2 * 4)) & 15;
                    let high = (data[128 + group / 4 * 32 + lane] >> (group % 4 * 2)) & 3;
                    let code = (low | (high << 4)) as i32 - 32;
                    output.push(
                        float16_e5_m10(&data[208..])
                            * data[192 + index / 16] as i8 as f32
                            * code as f32,
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_planes() -> Result<()> {
        for format in [
            Quantized8,
            Quantized4K,
            Quantized5K,
            Quantized6K,
            Nonlinear4,
        ] {
            let (elements, size) = format.block();
            let mut data = vec![0; size];
            let offset = if format == Quantized6K { 208 } else { 0 };
            data[offset..offset + 2].copy_from_slice(&Float16E5M10::ONE.to_le_bytes());
            let mut values = Vec::new();
            match format {
                Quantized8 => data[2] = 252,
                Quantized4K | Quantized5K => {
                    data[4] = 65;
                    data[12] = 3;
                    data[size - 128] = 5;
                    data[size - 64] = 3;
                    if format == Quantized5K {
                        data[16] = 17;
                    }
                }
                Quantized6K => {
                    data[0] = 0x51;
                    data[128] = 0x22;
                    data[192] = 255;
                    data[196] = 3;
                }
                Nonlinear4 => data[2] = 0xf0,
                _ => unreachable!(),
            }
            dequantize(format, &data, &mut values)?;
            assert_eq!(values.len(), elements);
            match format {
                Quantized8 => assert_eq!(values[0], -4.0),
                Quantized4K => assert_eq!((values[0], values[128]), (5.0, 57.0)),
                Quantized5K => assert_eq!((values[0], values[128]), (21.0, 361.0)),
                Quantized6K => assert_eq!((values[0], values[64]), (-1.0, 15.0)),
                Nonlinear4 => assert_eq!((values[0], values[16]), (-127.0, 113.0)),
                _ => unreachable!(),
            }
        }
        Ok(())
    }
}
