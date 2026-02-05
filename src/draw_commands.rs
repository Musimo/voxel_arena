// draw_commands.rs — Структуры для Vulkan Indirect Drawing

use bytemuck::{Pod, Zeroable};

// Реэкспорт типа vulkano для совместимости
pub use vulkano::command_buffer::DrawIndexedIndirectCommand;

/// Данные чанка для SSBO (позиция + LOD)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ChunkGpuData {
    pub position: [f32; 3],
    pub lod: f32,
}

impl ChunkGpuData {
    #[inline]
    pub fn new(position: [f32; 3], lod: f32) -> Self {
        ChunkGpuData { position, lod }
    }

    #[inline]
    pub fn from_ivec3(pos: glam::IVec3, lod: u32) -> Self {
        ChunkGpuData {
            position: [pos.x as f32, pos.y as f32, pos.z as f32],
            lod: lod as f32,
        }
    }
}

/// Генерация 6 draw commands для одного чанка
pub fn generate_chunk_draw_commands(
    counts: &[u32; 6],
    instance_buffer_offset: u32,
) -> [DrawIndexedIndirectCommand; 6] {
    let mut commands = [DrawIndexedIndirectCommand {
        index_count: 6,
        instance_count: 0,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }; 6];

    let mut current_offset = instance_buffer_offset;

    for face in 0..6 {
        commands[face] = DrawIndexedIndirectCommand {
            index_count: 6,
            instance_count: counts[face],
            first_index: 0,
            vertex_offset: 0,
            first_instance: current_offset,
        };
        current_offset += counts[face];
    }

    commands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_draw_command_size() {
        // VkDrawIndexedIndirectCommand должен быть ровно 20 байт
        assert_eq!(std::mem::size_of::<DrawIndexedIndirectCommand>(), 20);
    }

    #[test]
    fn test_chunk_gpu_data_size() {
        // 4 floats = 16 байт
        assert_eq!(std::mem::size_of::<ChunkGpuData>(), 16);
    }

    #[test]
    fn test_generate_commands() {
        let counts = [10, 20, 30, 40, 50, 60];
        let commands = generate_chunk_draw_commands(&counts, 100);

        assert_eq!(commands[0].instance_count, 10);
        assert_eq!(commands[0].first_instance, 100);

        assert_eq!(commands[1].instance_count, 20);
        assert_eq!(commands[1].first_instance, 110);

        assert_eq!(commands[5].instance_count, 60);
        assert_eq!(commands[5].first_instance, 250);
    }
}
