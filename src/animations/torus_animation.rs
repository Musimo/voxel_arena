use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary};

pub struct TorusAnimation {
    major_radius: f32,
    minor_radius: f32,
    rotation_speed: f32,
}

impl TorusAnimation {
    pub fn new() -> Self {
        Self {
            major_radius: 60.0,
            minor_radius: 20.0,
            rotation_speed: 0.8,
        }
    }
}

impl WorldAnimation for TorusAnimation {
    fn name(&self) -> &str {
        "🍩 Spinning Torus"
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], time: f32, _delta: f32) -> bool {
        let size = chunks.len();
        let center = (size * 16) as f32;
        let angle = time * self.rotation_speed;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        let r1 = self.major_radius;
        let r2 = self.minor_radius + (time * 0.5).sin() * 3.0; // пульсация

        chunks.par_iter_mut().enumerate().for_each(|(cx, row)| {
            row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                for x in 0..32 {
                    for z in 0..32 {
                        let wx = (cx * 32 + x) as f32 - center;
                        let wz = (cz * 32 + z) as f32 - center;

                        let mut col = 0u32;
                        for y in 0..32 {
                            let wy = y as f32 - 16.0;

                            // Вращение вокруг Y
                            let rx = wx * cos_a - wz * sin_a;
                            let rz = wx * sin_a + wz * cos_a;

                            // Расстояние до кольца тора
                            let q = ((rx * rx + rz * rz).sqrt() - r1).powi(2) + wy * wy;

                            if q < r2 * r2 {
                                col |= 1 << y;
                            }
                        }
                        chunk.set_column_raw(x, z, col);
                    }
                }
            });
        });

        true
    }
}
