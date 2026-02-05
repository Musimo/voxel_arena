// vertex.rs — Базовый вертекс для quad-а

use bytemuck::{Pod, Zeroable};
use vulkano::buffer::BufferContents;
use vulkano::pipeline::graphics::vertex_input::Vertex;

/// Вертекс базового quad-а (4 вертекса, инстансируется для каждого QuadData)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, Vertex)]
pub struct QuadVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
}

/// 4 вертекса единичного quad-а в плоскости XZ (Y=0)
pub const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex {
        position: [0.0, 0.0, 0.0],
    }, // 0: origin
    QuadVertex {
        position: [1.0, 0.0, 0.0],
    }, // 1: +X
    QuadVertex {
        position: [0.0, 0.0, 1.0],
    }, // 2: +Z
    QuadVertex {
        position: [1.0, 0.0, 1.0],
    }, // 3: +X +Z
];

/// 6 индексов для 2 треугольников
pub const QUAD_INDICES: [u16; 6] = [
    0, 1, 3, // первый треугольник
    0, 3, 2, // второй треугольник
];
