// animations/matrix_rain_animation.rs

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary, types::WorldDimensions};

pub struct MatrixRainAnimation {
    drops: Vec<Vec<f32>>,
    drop_speeds: Vec<Vec<f32>>,
    world_size: usize,
}

impl MatrixRainAnimation {
    pub fn new(render_distance: usize) -> Self {
        let world_size = render_distance * 32;
        let mut drops = Vec::with_capacity(world_size);
        let mut drop_speeds = Vec::with_capacity(world_size);

        for x in 0..world_size {
            let mut col_drops = Vec::with_capacity(world_size);
            let mut col_speeds = Vec::with_capacity(world_size);
            for z in 0..world_size {
                let initial_y = -((x * 7 + z * 13) as f32 % 35.0);
                let speed = 8.0 + ((x * 3 ^ z * 5) as f32 % 12.0);
                col_drops.push(initial_y);
                col_speeds.push(speed);
            }
            drops.push(col_drops);
            drop_speeds.push(col_speeds);
        }

        Self {
            drops,
            drop_speeds,
            world_size,
        }
    }
}

impl WorldAnimation for MatrixRainAnimation {
    fn name(&self) -> &str {
        "🟩 Matrix Rain"
    }

    fn update(
        &mut self,
        chunks: &mut Vec<Vec<Vec<ChunkBinary>>>,
        dims: &WorldDimensions,
        _time: f32,
        delta: f32,
    ) -> bool {
        let world_w = dims.size_x * 32;
        let world_d = dims.size_z * 32;
        let world_h = dims.size_y * 32;

        // Обновляем капли
        for x in 0..world_w.min(self.world_size) {
            for z in 0..world_d.min(self.world_size) {
                self.drops[x][z] += self.drop_speeds[x][z] * delta;

                if self.drops[x][z] > (world_h as f32 + 10.0) {
                    self.drops[x][z] = -((x * 7 + z * 13) as f32 % 20.0);
                    self.drop_speeds[x][z] = 8.0 + ((x ^ z) as f32 % 12.0);
                }
            }
        }

        let drops_ref = &self.drops;

        chunks
            .par_iter_mut()
            .enumerate()
            .for_each(|(cx, y_slices)| {
                y_slices.par_iter_mut().enumerate().for_each(|(cy, z_row)| {
                    z_row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                        for x in 0..32 {
                            for z in 0..32 {
                                let wx = cx * 32 + x;
                                let wz = cz * 32 + z;
                                if wx >= drops_ref.len() || wz >= drops_ref[wx].len() {
                                    chunk.set_column_raw(x, z, 0);
                                    continue;
                                }
                                let drop_y = drops_ref[wx][wz];

                                let chunk_y_start = (cy * 32) as i32;
                                let mut col = 0u32;
                                let tail_len = 5;
                                for dy in 0..tail_len {
                                    let world_y = (drop_y as i32) - dy;
                                    let local_y = world_y - chunk_y_start;
                                    if local_y >= 0 && local_y < 32 {
                                        col |= 1 << local_y;
                                    }
                                }
                                chunk.set_column_raw(x, z, col);
                            }
                        }
                    });
                });
            });

        true
    }
}
