use crate::chunk::ChunkBinary;
use std::f32::consts::PI;

pub mod explosion_animation;
pub mod game_of_life_animation;
pub mod matrix_rain_animation;
pub mod pulsar_animation;
pub mod terrain_morph_animation;
pub mod torus_animation;
pub mod wave_animation;

/// Трейт для всех анимаций
pub trait WorldAnimation: Send {
    /// Название для UI
    fn name(&self) -> &str;

    /// Вызывается каждый кадр. Возвращает true если мир изменился
    fn update(
        &mut self,
        chunks: &mut [Vec<ChunkBinary>],
        time: f32,  // секунды с начала
        delta: f32, // секунды с прошлого кадра
    ) -> bool;

    /// Рекомендуемый render distance
    fn recommended_rd(&self) -> usize {
        16
    }

    /// Рекомендуемая позиция камеры
    fn camera_position(&self, time: f32) -> Option<glam::Vec3> {
        None
    }
}
