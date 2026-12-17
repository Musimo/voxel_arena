// animations/pulsar_animation.rs

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary, types::WorldDimensions};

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

    fn update(
        &mut self,
        chunks: &mut Vec<Vec<Vec<ChunkBinary>>>,
        dims: &WorldDimensions,
        time: f32,
        _delta: f32,
    ) -> bool {
        let center_xz = (dims.size_x * 32) as f32 / 2.0;
        let ring_speed = self.ring_speed;
        let ring_count = self.ring_count;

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
                                let dist =
                                    ((wx - center_xz).powi(2) + (wz - center_xz).powi(2)).sqrt();

                                let mut world_height = 2.0f32;
                                for ring in 0..ring_count {
                                    let ring_pos = (time * ring_speed - ring as f32 * 30.0)
                                        .rem_euclid(center_xz * 2.0);
                                    let ring_dist = (dist - ring_pos).abs();

                                    if ring_dist < 8.0 {
                                        let intensity = 1.0 - ring_dist / 8.0;
                                        world_height += intensity * 20.0;
                                    }
                                }

                                let chunk_y_start = (cy * 32) as f32;
                                let local_h = world_height - chunk_y_start;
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
}
