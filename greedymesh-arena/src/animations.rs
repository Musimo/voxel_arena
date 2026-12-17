// animations.rs

use crate::chunk::ChunkBinary;
use crate::types::WorldDimensions;

pub mod city_growth_animation;
pub mod gpu_morph_animation;
pub mod matrix_rain_animation;
pub mod mesh_voxelizer;
pub mod pulsar_animation;
pub mod wave_animation;

/// Трейт для всех анимаций
pub trait WorldAnimation: Send {
    /// Название для UI
    fn name(&self) -> &str;

    /// Вызывается каждый кадр. Возвращает true если мир изменился
    fn update(
        &mut self,
        chunks: &mut Vec<Vec<Vec<ChunkBinary>>>,
        dims: &WorldDimensions,
        time: f32,
        delta: f32,
    ) -> bool;

    /// Рекомендуемый render distance
    fn recommended_rd(&self) -> usize {
        16
    }

    /// Рекомендуемая позиция камеры
    fn camera_position(&self, _time: f32) -> Option<glam::Vec3> {
        None
    }
}
