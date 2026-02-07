use crate::chunk::ChunkBinary;

pub mod matrix_rain_animation;
pub mod pulsar_animation;
pub mod wave_animation;

/// Трейт для всех анимаций
pub trait WorldAnimation: Send {
    /// Название для UI
    fn name(&self) -> &str;

    /// Вызывается каждый кадр. Возвращает true если мир изменился
    fn update(&mut self, chunks: &mut [Vec<ChunkBinary>], time: f32, delta: f32) -> bool;

    /// Рекомендуемый render distance
    fn recommended_rd(&self) -> usize {
        16
    }

    /// Рекомендуемая позиция камеры
    fn camera_position(&self, _time: f32) -> Option<glam::Vec3> {
        None
    }
}
