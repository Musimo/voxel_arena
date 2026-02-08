// animations/wave_animation.rs

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary, types::WorldDimensions};

pub struct WaveAnimation {
    speed: f32,
    amplitude: f32,
    wavelength: f32,
}

impl WaveAnimation {
    pub fn new() -> Self {
        Self {
            speed: 1.5,
            amplitude: 10.0,
            wavelength: 40.0,
        }
    }
}

impl WorldAnimation for WaveAnimation {
    fn name(&self) -> &str {
        "🌊 Sine Wave"
    }

    fn update(
        &mut self,
        chunks: &mut Vec<Vec<Vec<ChunkBinary>>>,
        dims: &WorldDimensions,
        time: f32,
        _delta: f32,
    ) -> bool {
        // Flatten to parallel iteration over all chunks
        // let size_y = dims.size_y;
        // let size_z = dims.size_z;
        let speed = self.speed;
        let amplitude = self.amplitude;
        let wavelength = self.wavelength;

        chunks
            .par_iter_mut()
            .enumerate()
            .for_each(|(cx, y_slices)| {
                y_slices.par_iter_mut().enumerate().for_each(|(cy, z_row)| {
                    z_row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                        for x in 0..32 {
                            for z in 0..32 {
                                let wx = (cx * 32 + x) as f32;
                                let wz = (cz * 32 + z) as f32;

                                let world_h = amplitude
                                    * ((wx / wavelength + time * speed).sin()
                                        + (wz / wavelength + time * speed * 0.7).cos())
                                    + 16.0;

                                // Для 3D мира: world_h может превышать 32
                                // cy-й чанк покрывает блоки [cy*32 .. cy*32+31]
                                let chunk_y_start = (cy * 32) as f32;
                                let local_h = world_h - chunk_y_start;

                                let height = if local_h <= 0.0 {
                                    0
                                } else {
                                    (local_h as usize).clamp(0, 32)
                                };

                                chunk.set_column_height(x, z, height);
                            }
                        }
                    });
                });
            });

        true
    }

    fn camera_position(&self, time: f32) -> Option<glam::Vec3> {
        let r = 200.0;
        Some(glam::Vec3::new(
            256.0 + r * (time * 0.1).cos(),
            80.0,
            256.0 + r * (time * 0.1).sin(),
        ))
    }
}
