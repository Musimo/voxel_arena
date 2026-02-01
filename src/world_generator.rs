use crate::chunk::{CHUNK_SIZE, ChunkBinary};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub enum GenerationMode {
    Flat {
        height: usize,
    },
    Noise {
        density: f32,
    },
    RandomRects {
        count: usize,
        max_size: usize,
    },
    Spheres {
        count: usize,
        max_radius: usize,
    },
    Hills {
        base_height: usize,
        amplitude: usize,
        noise: f32,
    },
    Caves {
        density: f32,
    },
    Checkerboard {
        cell_size: usize,
    },
    PerlinTerrain {
        scale: f32,
        height_scale: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum PlaneGenerationMode {
    Noise { density: f32 },
    RandomRects { count: usize, max_size: usize },
    Circles { count: usize, max_radius: usize },
    Lines { count: usize, thickness: usize },
}

/// Список режимов генерации
const CHUNK_MODES: &[GenerationMode] = &[
    GenerationMode::Flat { height: 16 },
    GenerationMode::Noise { density: 0.3 },
    GenerationMode::RandomRects {
        count: 10,
        max_size: 8,
    },
    GenerationMode::Spheres {
        count: 5,
        max_radius: 8,
    },
    GenerationMode::Hills {
        base_height: 8,
        amplitude: 16,
        noise: 0.2,
    },
    GenerationMode::Caves { density: 0.4 },
    GenerationMode::Checkerboard { cell_size: 4 },
    GenerationMode::PerlinTerrain {
        scale: 1.0,
        height_scale: 24,
    },
];

const PLANE_MODES: &[PlaneGenerationMode] = &[
    PlaneGenerationMode::Noise { density: 0.35 },
    PlaneGenerationMode::RandomRects {
        count: 6,
        max_size: 10,
    },
    PlaneGenerationMode::Circles {
        count: 5,
        max_radius: 8,
    },
    PlaneGenerationMode::Lines {
        count: 8,
        thickness: 2,
    },
];

pub struct WorldGenerator {
    rng: rand::rngs::StdRng,
}

impl WorldGenerator {
    pub fn new(seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(s) => rand::rngs::StdRng::seed_from_u64(s),
            None => rand::rngs::StdRng::from_os_rng(),
        };
        WorldGenerator { rng }
    }

    pub fn random_chunk_mode(&mut self) -> GenerationMode {
        CHUNK_MODES[self.rng.random_range(0..CHUNK_MODES.len())]
    }

    pub fn random_plane_mode(&mut self) -> PlaneGenerationMode {
        PLANE_MODES[self.rng.random_range(0..PLANE_MODES.len())]
    }

    pub fn generate_chunk(&mut self, mode: GenerationMode) -> ChunkBinary {
        generate_chunk_with_rng(&mut self.rng, mode)
    }

    pub fn generate_plane(&mut self, mode: PlaneGenerationMode) -> [u32; 32] {
        generate_plane_with_rng(&mut self.rng, mode)
    }
}

/// Генерация чанка с переданным RNG (для параллельного использования)
fn generate_chunk_with_rng(rng: &mut impl Rng, mode: GenerationMode) -> ChunkBinary {
    let mut chunk = ChunkBinary::new();

    match mode {
        GenerationMode::Flat { height } => {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    chunk.set_column_height(x, z, height);
                }
            }
        }

        GenerationMode::Noise { density } => {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let mut column = 0u32;
                    for y in 0..CHUNK_SIZE {
                        if rng.random::<f32>() < density {
                            column |= 1 << y;
                        }
                    }
                    chunk.set_column_raw(x, z, column);
                }
            }
        }

        GenerationMode::RandomRects { count, max_size } => {
            for _ in 0..count {
                let rx = rng.random_range(0..CHUNK_SIZE);
                let ry = rng.random_range(0..CHUNK_SIZE);
                let rz = rng.random_range(0..CHUNK_SIZE);
                let rw = rng.random_range(1..=max_size).min(CHUNK_SIZE - rx);
                let rh = rng.random_range(1..=max_size).min(CHUNK_SIZE - ry);
                let rd = rng.random_range(1..=max_size).min(CHUNK_SIZE - rz);

                for x in rx..(rx + rw) {
                    for z in rz..(rz + rd) {
                        let mask = if rh >= 32 {
                            u32::MAX
                        } else {
                            ((1u32 << rh) - 1) << ry
                        };
                        let idx = ChunkBinary::column_index(x, z);
                        chunk.cubes[idx] |= mask;
                    }
                }
            }
        }

        GenerationMode::Spheres { count, max_radius } => {
            for _ in 0..count {
                let cx = rng.random_range(0..CHUNK_SIZE as i32);
                let cy = rng.random_range(0..CHUNK_SIZE as i32);
                let cz = rng.random_range(0..CHUNK_SIZE as i32);
                let r = rng.random_range(1..=max_radius as i32);
                let r2 = r * r;

                for x in 0..CHUNK_SIZE as i32 {
                    for z in 0..CHUNK_SIZE as i32 {
                        let dx = x - cx;
                        let dz = z - cz;
                        let dxz2 = dx * dx + dz * dz;

                        if dxz2 <= r2 {
                            for y in 0..CHUNK_SIZE as i32 {
                                let dy = y - cy;
                                if dx * dx + dy * dy + dz * dz <= r2 {
                                    chunk.set_cube(x as usize, y as usize, z as usize, true);
                                }
                            }
                        }
                    }
                }
            }
        }

        GenerationMode::Hills {
            base_height,
            amplitude,
            noise,
        } => {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let fx = x as f32 / CHUNK_SIZE as f32 * std::f32::consts::PI * 2.0;
                    let fz = z as f32 / CHUNK_SIZE as f32 * std::f32::consts::PI * 2.0;

                    let hill = (fx.sin() * fz.cos() + 1.0) / 2.0;
                    let noise_val: f32 = rng.random::<f32>() * noise;

                    let height = base_height + ((hill + noise_val) * amplitude as f32) as usize;
                    let height = height.min(CHUNK_SIZE);

                    chunk.set_column_height(x, z, height);
                }
            }
        }

        GenerationMode::Caves { density } => {
            chunk.fill(true);
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let mut column = chunk.cubes[ChunkBinary::column_index(x, z)];
                    for y in 0..CHUNK_SIZE {
                        if rng.random::<f32>() < density {
                            column &= !(1 << y);
                        }
                    }
                    chunk.set_column_raw(x, z, column);
                }
            }
        }

        GenerationMode::Checkerboard { cell_size } => {
            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    for y in 0..CHUNK_SIZE {
                        let cx = x / cell_size;
                        let cy = y / cell_size;
                        let cz = z / cell_size;
                        if (cx + cy + cz) % 2 == 0 {
                            chunk.set_cube(x, y, z, true);
                        }
                    }
                }
            }
        }

        GenerationMode::PerlinTerrain {
            scale,
            height_scale,
        } => {
            let grid_size = 4;
            let mut grid = [[0.0f32; 5]; 5];
            for i in 0..5 {
                for j in 0..5 {
                    grid[i][j] = rng.random::<f32>();
                }
            }

            for x in 0..CHUNK_SIZE {
                for z in 0..CHUNK_SIZE {
                    let fx = (x as f32 * scale) / (CHUNK_SIZE as f32 / grid_size as f32);
                    let fz = (z as f32 * scale) / (CHUNK_SIZE as f32 / grid_size as f32);

                    let ix = (fx as usize).min(3);
                    let iz = (fz as usize).min(3);

                    let tx = fx - ix as f32;
                    let tz = fz - iz as f32;

                    let v00 = grid[ix][iz];
                    let v10 = grid[ix + 1][iz];
                    let v01 = grid[ix][iz + 1];
                    let v11 = grid[ix + 1][iz + 1];

                    let v0 = v00 * (1.0 - tx) + v10 * tx;
                    let v1 = v01 * (1.0 - tx) + v11 * tx;
                    let value = v0 * (1.0 - tz) + v1 * tz;

                    let height = (value * height_scale as f32) as usize;
                    let height = height.clamp(1, CHUNK_SIZE);

                    chunk.set_column_height(x, z, height);
                }
            }
        }
    }

    chunk
}

fn generate_plane_with_rng(rng: &mut impl Rng, mode: PlaneGenerationMode) -> [u32; 32] {
    let mut plane = [0u32; 32];

    match mode {
        PlaneGenerationMode::Noise { density } => {
            for x in 0..32 {
                for y in 0..32 {
                    if rng.random::<f32>() < density {
                        plane[x] |= 1 << y;
                    }
                }
            }
        }

        PlaneGenerationMode::RandomRects { count, max_size } => {
            for _ in 0..count {
                let rx = rng.random_range(0..32);
                let ry = rng.random_range(0..32);
                let rw = rng.random_range(1..=max_size).min(32 - rx);
                let rh = rng.random_range(1..=max_size).min(32 - ry);

                for x in rx..(rx + rw) {
                    for y in ry..(ry + rh) {
                        plane[x] |= 1 << y;
                    }
                }
            }
        }

        PlaneGenerationMode::Circles { count, max_radius } => {
            for _ in 0..count {
                let cx = rng.random_range(0..32) as i32;
                let cy = rng.random_range(0..32) as i32;
                let r = rng.random_range(1..=max_radius) as i32;

                for x in 0..32i32 {
                    for y in 0..32i32 {
                        let dx = x - cx;
                        let dy = y - cy;
                        if dx * dx + dy * dy <= r * r {
                            plane[x as usize] |= 1 << y;
                        }
                    }
                }
            }
        }

        PlaneGenerationMode::Lines { count, thickness } => {
            for _ in 0..count {
                let horizontal = rng.random_bool(0.5);
                let pos = rng.random_range(0..32);
                let start = rng.random_range(0..16);
                let end = rng.random_range(start..32);

                for t in 0..thickness {
                    let p = (pos + t).min(31);
                    for i in start..end {
                        if horizontal {
                            plane[i] |= 1 << p;
                        } else {
                            plane[p] |= 1 << i;
                        }
                    }
                }
            }
        }
    }

    plane
}

// === ПАРАЛЛЕЛЬНЫЕ ФУНКЦИИ ===

/// Параллельная генерация чанков
pub fn generate_chunks_parallel(count: usize, base_seed: u64) -> Vec<ChunkBinary> {
    (0..count)
        .into_par_iter()
        .map(|i| {
            // Каждый поток получает свой уникальный seed
            let mut rng = rand::rngs::StdRng::seed_from_u64(base_seed.wrapping_add(i as u64));
            let mode = CHUNK_MODES[rng.random_range(0..CHUNK_MODES.len())];
            generate_chunk_with_rng(&mut rng, mode)
        })
        .collect()
}

/// Параллельная генерация planes
pub fn generate_planes_parallel(count: usize, base_seed: u64) -> Vec<[u32; 32]> {
    (0..count)
        .into_par_iter()
        .map(|i| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(base_seed.wrapping_add(i as u64));
            let mode = PLANE_MODES[rng.random_range(0..PLANE_MODES.len())];
            generate_plane_with_rng(&mut rng, mode)
        })
        .collect()
}

/// Параллельное извлечение Y-слайсов
pub fn extract_y_slices_parallel(chunks: &[ChunkBinary], y: usize) -> Vec<[u32; 32]> {
    chunks.par_iter().map(|c| c.extract_y_slice(y)).collect()
}

/// Параллельный подсчёт кубов
pub fn count_cubes_parallel(chunks: &[ChunkBinary]) -> u64 {
    chunks.par_iter().map(|c| c.count_cubes() as u64).sum()
}

/// Параллельный подсчёт пикселей в planes
pub fn count_pixels_parallel(planes: &[[u32; 32]]) -> u64 {
    planes
        .par_iter()
        .map(|p| p.iter().map(|x| x.count_ones() as u64).sum::<u64>())
        .sum()
}
