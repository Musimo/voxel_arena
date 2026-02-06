use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary};

pub struct PulsarAnimation {
    pulse_time: f32,
    ring_speed: f32,
    ring_count: usize,
}

impl PulsarAnimation {
    pub fn new() -> Self {
        Self {
            pulse_time: 0.0,
            ring_speed: 50.0,
            ring_count: 5,
        }
    }
}

impl WorldAnimation for PulsarAnimation {
    fn name(&self) -> &str {
        "💫 Pulsar Rings"
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], time: f32, _delta: f32) -> bool {
        let size = chunks.len();
        let center = (size * 32) as f32 / 2.0;

        chunks.par_iter_mut().enumerate().for_each(|(cx, row)| {
            row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                for x in 0..32 {
                    for z in 0..32 {
                        let wx = (cx * 32 + x) as f32;
                        let wz = (cz * 32 + z) as f32;
                        let dist = ((wx - center).powi(2) + (wz - center).powi(2)).sqrt();

                        // Несколько расходящихся колец
                        let mut height = 2.0f32;
                        for ring in 0..self.ring_count {
                            let ring_pos = (time * self.ring_speed - ring as f32 * 30.0)
                                .rem_euclid(center * 2.0);
                            let ring_dist = (dist - ring_pos).abs();

                            if ring_dist < 8.0 {
                                let intensity = 1.0 - ring_dist / 8.0;
                                height += intensity * 20.0;
                            }
                        }

                        chunk.set_column_height(x, z, (height as usize).clamp(1, 31));
                    }
                }
            });
        });

        true
    }
}
