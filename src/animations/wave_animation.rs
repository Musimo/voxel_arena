use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary};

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

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], time: f32, _delta: f32) -> bool {
        let size_x = chunks.len();
        let size_z = chunks[0].len();

        // Параллельно обновляем все чанки
        chunks.par_iter_mut().enumerate().for_each(|(cx, row)| {
            row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                for x in 0..32 {
                    for z in 0..32 {
                        let wx = (cx * 32 + x) as f32;
                        let wz = (cz * 32 + z) as f32;

                        let h = self.amplitude
                            * ((wx / self.wavelength + time * self.speed).sin()
                                + (wz / self.wavelength + time * self.speed * 0.7).cos())
                            + 16.0;

                        let height = (h as usize).clamp(1, 31);
                        chunk.set_column_height(x, z, height);
                    }
                }
            });
        });

        true // всегда изменён
    }

    fn camera_position(&self, time: f32) -> Option<glam::Vec3> {
        // Камера летает по кругу
        let r = 200.0;
        Some(glam::Vec3::new(
            256.0 + r * (time * 0.1).cos(),
            80.0,
            256.0 + r * (time * 0.1).sin(),
        ))
    }
}
