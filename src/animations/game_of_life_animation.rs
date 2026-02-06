use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary};

pub struct GameOfLife3DAnimation {
    step_interval: f32,
    timer: f32,
    buffer: Vec<Vec<ChunkBinary>>, // double buffer
}

impl GameOfLife3DAnimation {
    pub fn new(chunks: &[Vec<ChunkBinary>]) -> Self {
        // Клонируем мир как double buffer
        let buffer: Vec<Vec<ChunkBinary>> = chunks
            .iter()
            .map(|row| row.iter().map(|c| c.clone()).collect())
            .collect();

        Self {
            step_interval: 0.1, // 10 поколений в секунду
            timer: 0.0,
            buffer,
        }
    }
}

// animations/game_of_life_animation.rs

impl WorldAnimation for GameOfLife3DAnimation {
    fn name(&self) -> &str {
        "🧬 3D Game of Life"
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], _time: f32, delta: f32) -> bool {
        self.timer += delta;
        if self.timer < self.step_interval {
            return false;
        }
        self.timer -= self.step_interval;

        let size_x = chunks.len();
        let size_z = if size_x > 0 {
            chunks[0].len()
        } else {
            return false;
        };

        // Вычисляем следующее поколение в buffer
        self.buffer
            .par_iter_mut()
            .enumerate()
            .for_each(|(cx, row)| {
                row.par_iter_mut().enumerate().for_each(|(cz, new_chunk)| {
                    for x in 0..32usize {
                        for z in 0..32usize {
                            let col = chunks[cx][cz].get_column(x, z);

                            let up = col << 1;
                            let down = col >> 1;
                            let xp = if x < 31 {
                                chunks[cx][cz].get_column(x + 1, z)
                            } else if cx + 1 < size_x {
                                chunks[cx + 1][cz].get_column(0, z)
                            } else {
                                0
                            };
                            let xn = if x > 0 {
                                chunks[cx][cz].get_column(x - 1, z)
                            } else if cx > 0 {
                                chunks[cx - 1][cz].get_column(31, z)
                            } else {
                                0
                            };
                            let zp = if z < 31 {
                                chunks[cx][cz].get_column(x, z + 1)
                            } else if cz + 1 < size_z {
                                chunks[cx][cz + 1].get_column(x, 0)
                            } else {
                                0
                            };
                            let zn = if z > 0 {
                                chunks[cx][cz].get_column(x, z - 1)
                            } else if cz > 0 {
                                chunks[cx][cz - 1].get_column(x, 31)
                            } else {
                                0
                            };

                            let new_col = bitwise_life_step(col, up, down, xp, xn, zp, zn);
                            new_chunk.set_column_raw(x, z, new_col);
                        }
                    }
                });
            });

        // Копируем buffer → chunks, затем chunks → buffer для следующего шага
        for cx in 0..size_x {
            for cz in 0..size_z {
                std::mem::swap(&mut chunks[cx][cz], &mut self.buffer[cx][cz]);
            }
        }

        true
    }
}

/// Битовый параллельный подсчёт соседей для всех 32 Y одновременно
fn bitwise_life_step(alive: u32, n0: u32, n1: u32, n2: u32, n3: u32, n4: u32, n5: u32) -> u32 {
    // Складываем 6 соседей побитово (результат 0-6 на каждую позицию)
    // Используем full adder circuit
    let (s1_0, c1_0) = half_add(n0, n1);
    let (s1_1, c1_1) = half_add(n2, n3);
    let (s1_2, c1_2) = half_add(n4, n5);

    let (s2_0, c2_0) = full_add(s1_0, s1_1, s1_2);
    let (s2_1, c2_1) = full_add(c1_0, c1_1, c1_2);

    let (bit0, carry) = (s2_0, c2_0);
    let (bit1, carry2) = half_add(s2_1, carry);
    let bit2 = c2_1 ^ carry2;

    // count = bit2*4 + bit1*2 + bit0
    // Рождение: count == 4 → bit2=1, bit1=0, bit0=0
    // Выживание: count ∈ {3,4,5}
    let is_3 = !bit2 & bit1 & bit0;
    let is_4 = bit2 & !bit1 & !bit0;
    let is_5 = bit2 & !bit1 & bit0;

    let birth = is_4;
    let survive = is_3 | is_4 | is_5;

    (alive & survive) | (!alive & birth)
}

#[inline]
fn half_add(a: u32, b: u32) -> (u32, u32) {
    (a ^ b, a & b)
}

#[inline]
fn full_add(a: u32, b: u32, c: u32) -> (u32, u32) {
    let (s1, c1) = half_add(a, b);
    let (s2, c2) = half_add(s1, c);
    (s2, c1 | c2)
}
