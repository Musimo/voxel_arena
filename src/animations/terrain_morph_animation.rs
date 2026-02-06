use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::{animations::WorldAnimation, chunk::ChunkBinary, simplex_noise::SimplexNoise};

pub struct TerrainMorphAnimation {
    noise_a: SimplexNoise,
    noise_b: SimplexNoise,
    noise_c: SimplexNoise,
    morph_speed: f32,
}

impl TerrainMorphAnimation {
    pub fn new() -> Self {
        Self {
            noise_a: SimplexNoise::new(1),
            noise_b: SimplexNoise::new(2),
            noise_c: SimplexNoise::new(3),
            morph_speed: 0.3,
        }
    }
}

impl WorldAnimation for TerrainMorphAnimation {
    fn name(&self) -> &str {
        "🏔️ Terrain Morph"
    }

    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], time: f32, _delta: f32) -> bool {
        // Циклическая интерполяция между 3 террейнами
        let cycle = (time * self.morph_speed) % 3.0;
        let (from, to, t) = if cycle < 1.0 {
            (0, 1, cycle)
        } else if cycle < 2.0 {
            (1, 2, cycle - 1.0)
        } else {
            (2, 0, cycle - 2.0)
        };

        // Smooth hermite interpolation
        let t = t * t * (3.0 - 2.0 * t);

        let noises = [&self.noise_a, &self.noise_b, &self.noise_c];

        chunks.par_iter_mut().enumerate().for_each(|(cx, row)| {
            row.par_iter_mut().enumerate().for_each(|(cz, chunk)| {
                for x in 0..32 {
                    for z in 0..32 {
                        let wx = (cx * 32 + x) as i32;
                        let wz = (cz * 32 + z) as i32;

                        let h_from =
                            noises[from].generate_point_2d(wx, wz, 4, 0.5, 0.008, 5, 28) as f32;
                        let h_to =
                            noises[to].generate_point_2d(wx, wz, 4, 0.5, 0.008, 5, 28) as f32;

                        let h = h_from * (1.0 - t) + h_to * t;
                        chunk.set_column_height(x, z, (h as usize).clamp(1, 31));
                    }
                }
            });
        });

        true
    }

    fn recommended_rd(&self) -> usize {
        32
    }
}
