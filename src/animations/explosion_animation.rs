use crate::animations::WorldAnimation;
use crate::chunk::ChunkBinary;
use crate::simplex_noise::SimplexNoise;
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

pub struct ExplosionAnimation {
    center: Vec3,
    radius: f32,
    speed: f32,
    max_radius: f32,
    phase: ExplosionPhase,
    terrain_noise: SimplexNoise,
    rng: StdRng,
}

enum ExplosionPhase {
    Expanding,
    Rebuilding,
    Waiting(f32),
}

impl ExplosionAnimation {
    pub fn new(chunks: &[Vec<ChunkBinary>]) -> Self {
        let size_x = chunks.len();
        let size_z = if size_x > 0 { chunks[0].len() } else { 1 };
        let world_w = (size_x * 32) as f32;
        let world_d = (size_z * 32) as f32;

        Self {
            center: Vec3::new(world_w / 2.0, 16.0, world_d / 2.0),
            radius: 0.0,
            speed: 40.0,
            max_radius: (world_w.min(world_d) * 0.4).min(120.0),
            phase: ExplosionPhase::Expanding,
            terrain_noise: SimplexNoise::new(42),
            rng: StdRng::from_os_rng(),
        }
    }

    /// Генерирует высоту террейна для данной мировой координаты (wx, wz).
    /// Используется для восстановления блоков после взрыва.
    fn terrain_height(&self, wx: f32, wz: f32) -> f32 {
        // Основной рельеф — крупные холмы
        let base = self.terrain_noise.generate_point_2d(
            wx as i32, wz as i32, 4,    // octaves
            0.5,  // persistence
            0.01, // frequency — плавный рельеф
            8,    // min height
            26,   // max height
        ) as f32;

        // Мелкая детализация
        let detail = self.terrain_noise.generate_point_2d(
            wx as i32, wz as i32, 2,    // octaves
            0.3,  // persistence
            0.05, // frequency — мелкие бугры
            -2,   // min
            2,    // max
        ) as f32;

        (base + detail).clamp(1.0, 31.0)
    }

    /// Выбирает случайный центр взрыва в пределах мира.
    /// Центр всегда находится внутри террейна (не в воздухе).
    fn random_center(&mut self, chunks: &[Vec<ChunkBinary>]) -> Vec3 {
        let size_x = chunks.len();
        let size_z = if size_x > 0 { chunks[0].len() } else { 1 };
        let world_w = (size_x * 32) as f32;
        let world_d = (size_z * 32) as f32;

        // Отступаем от краёв чтобы взрыв не был обрезан
        let margin = self.max_radius * 0.3;

        let wx = self.rng.random_range(margin..(world_w - margin));
        let wz = self.rng.random_range(margin..(world_d - margin));

        // Y — на уровне террейна или чуть ниже (чтобы взрыв был в земле)
        let ground = self.terrain_height(wx, wz);
        let wy = self.rng.random_range((ground * 0.3)..(ground * 0.8));

        Vec3::new(wx, wy, wz)
    }
}

impl WorldAnimation for ExplosionAnimation {
    fn name(&self) -> &str {
        "💥 Explosion"
    }

    fn recommended_rd(&self) -> usize {
        16
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], _time: f32, delta: f32) -> bool {
        match &mut self.phase {
            ExplosionPhase::Expanding => {
                self.radius += self.speed * delta;
                if self.radius > self.max_radius {
                    self.phase = ExplosionPhase::Rebuilding;
                }
            }
            ExplosionPhase::Rebuilding => {
                self.radius -= self.speed * delta * 0.5;
                if self.radius <= 0.0 {
                    self.phase = ExplosionPhase::Waiting(1.5);
                    self.center = self.random_center(chunks);
                }
            }
            ExplosionPhase::Waiting(t) => {
                *t -= delta;
                if *t <= 0.0 {
                    self.phase = ExplosionPhase::Expanding;
                    self.radius = 0.0;
                }
                return false; // мир не изменился — не нужен ремеш
            }
        }

        let r2 = self.radius * self.radius;
        let cx = self.center;
        let expanding = matches!(self.phase, ExplosionPhase::Expanding);

        // Копируем данные для замыкания (SimplexNoise нужен внутри par_iter)
        let noise = &self.terrain_noise;

        chunks
            .par_iter_mut()
            .enumerate()
            .for_each(|(chunk_x, row)| {
                row.par_iter_mut().enumerate().for_each(|(chunk_z, chunk)| {
                    let base_x = (chunk_x * 32) as f32;
                    let base_z = (chunk_z * 32) as f32;

                    // ═══════════════════════════════════════════════
                    // Быстрый AABB-отсев: если весь чанк далеко от
                    // сферы взрыва — пропускаем полностью
                    // ═══════════════════════════════════════════════
                    let nearest_x = cx.x.clamp(base_x, base_x + 32.0);
                    let nearest_y = cx.y.clamp(0.0, 32.0);
                    let nearest_z = cx.z.clamp(base_z, base_z + 32.0);
                    let dist2_nearest = (nearest_x - cx.x).powi(2)
                        + (nearest_y - cx.y).powi(2)
                        + (nearest_z - cx.z).powi(2);

                    // Чанк полностью за пределами сферы — skip
                    if dist2_nearest > (self.radius + 2.0).powi(2) {
                        // При восстановлении далёкие чанки уже корректны
                        return;
                    }

                    for x in 0..32u32 {
                        for z in 0..32u32 {
                            let wx = base_x + x as f32;
                            let wz = base_z + z as f32;
                            let mut col = chunk.get_column(x as usize, z as usize);

                            let dx = wx - cx.x;
                            let dz = wz - cx.z;
                            let dxz2 = dx * dx + dz * dz;

                            // Если столбец далеко по XZ — skip
                            if dxz2 > (self.radius + 32.0).powi(2) {
                                continue;
                            }

                            let ground = noise
                                .generate_point_2d(wx as i32, wz as i32, 4, 0.5, 0.01, 8, 26)
                                as f32;

                            for y in 0..32u32 {
                                let dy = y as f32 - cx.y;
                                let d2 = dxz2 + dy * dy;

                                if expanding {
                                    // Удаляем блоки внутри сферы
                                    if d2 < r2 {
                                        col &= !(1 << y);
                                    }
                                } else {
                                    // Восстанавливаем блоки за пределами
                                    // сферы, но только если они должны
                                    // быть по террейну
                                    if d2 > r2 && (y as f32) <= ground {
                                        col |= 1 << y;
                                    }
                                }
                            }

                            chunk.set_column_raw(x as usize, z as usize, col);
                        }
                    }
                });
            });

        true
    }

    fn camera_position(&self, time: f32) -> Option<Vec3> {
        // Камера смотрит на центр взрыва с расстояния
        let orbit_r = self.max_radius * 2.5;
        let angle = time * 0.15;
        Some(Vec3::new(
            self.center.x + orbit_r * angle.cos(),
            self.center.y + self.max_radius * 1.2,
            self.center.z + orbit_r * angle.sin(),
        ))
    }
}
