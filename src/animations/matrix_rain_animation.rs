use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary};

pub struct MatrixRainAnimation {
    /// Для каждого столбца (world_x, world_z): текущая высота "капли"
    drops: Vec<Vec<f32>>,
    drop_speeds: Vec<Vec<f32>>,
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
                // Стартовые позиции разбросаны чтобы не все капли падали одновременно
                let initial_y = -((x * 7 + z * 13) as f32 % 35.0);
                let speed = 8.0 + ((x * 3 ^ z * 5) as f32 % 12.0);
                col_drops.push(initial_y);
                col_speeds.push(speed);
            }
            drops.push(col_drops);
            drop_speeds.push(col_speeds);
        }

        Self { drops, drop_speeds }
    }
}

impl WorldAnimation for MatrixRainAnimation {
    fn name(&self) -> &str {
        "🟩 Matrix Rain"
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], _time: f32, delta: f32) -> bool {
        let size_x = chunks.len();
        let size_z = chunks[0].len();
        let world_w = size_x * 32;
        let world_d = size_z * 32;

        // Обновляем капли
        for x in 0..world_w {
            for z in 0..world_d {
                self.drops[x][z] += self.drop_speeds[x][z] * delta;

                // Респавн наверху
                if self.drops[x][z] > 40.0 {
                    self.drops[x][z] = -((x * 7 + z * 13) as f32 % 20.0);
                    self.drop_speeds[x][z] = 8.0 + ((x ^ z) as f32 % 12.0);
                }
            }
        }

        // Записываем в чанки
        chunks.par_iter_mut().enumerate().for_each(|(cx, row)| {
            row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                for x in 0..32 {
                    for z in 0..32 {
                        let wx = cx * 32 + x;
                        let wz = cz * 32 + z;
                        let drop_y = self.drops[wx][wz];

                        let mut col = 0u32;
                        // "Хвост" капли — 4-6 блоков
                        let tail_len = 5;
                        for dy in 0..tail_len {
                            let y = (drop_y as i32) - dy;
                            if y >= 0 && y < 32 {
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
