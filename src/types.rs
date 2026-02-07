// types.rs — Все GPU-типы данных

use bytemuck::{Pod, Zeroable};
use vulkano::pipeline::graphics::vertex_input::Vertex;

/// Вертекс базового quad-а (инстансируется)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, Vertex)]
pub struct QuadVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
}

pub const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex {
        position: [0.0, 0.0, 0.0],
    },
    QuadVertex {
        position: [1.0, 0.0, 0.0],
    },
    QuadVertex {
        position: [0.0, 0.0, 1.0],
    },
    QuadVertex {
        position: [1.0, 0.0, 1.0],
    },
];

pub const QUAD_INDICES: [u16; 6] = [0, 1, 3, 0, 3, 2];

/// Packed quad: x(5) y(5) z(5) w-1(5) h-1(5) face(3) = 28 бит
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, Vertex)]
pub struct QuadData {
    #[format(R32_UINT)]
    pub packed_data: u32,
    #[format(R32_UINT)]
    pub chunk_idx: u32,
}

impl QuadData {
    #[inline]
    pub const fn new(x: u32, y: u32, z: u32, w: u32, h: u32, face: u32, chunk_idx: u32) -> Self {
        Self {
            packed_data: (x & 31)
                | ((y & 31) << 5)
                | ((z & 31) << 10)
                | (((w - 1) & 31) << 15)
                | (((h - 1) & 31) << 20)
                | ((face & 7) << 25),
            chunk_idx,
        }
    }

    #[inline]
    pub const fn from_raw(packed_data: u32, chunk_idx: u32) -> Self {
        Self {
            packed_data,
            chunk_idx,
        }
    }
}

/// Позиция чанка для SSBO
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ChunkGpuData {
    pub position: [f32; 3],
    pub lod: f32,
}

impl ChunkGpuData {
    #[inline]
    pub fn new(position: [f32; 3], lod: f32) -> Self {
        Self { position, lod }
    }
}
