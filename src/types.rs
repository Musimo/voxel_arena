// types.rs — Все GPU-типы данных

use bytemuck::{Pod, Zeroable};
use vulkano::{buffer::Subbuffer, pipeline::graphics::vertex_input::Vertex};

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
    pub chunk_idx_ao: u32,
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
            chunk_idx_ao: chunk_idx & 0xFFFFF,
        }
    }

    #[inline]
    pub const fn from_raw(packed_data: u32, chunk_idx_ao: u32) -> Self {
        Self {
            packed_data,
            chunk_idx_ao,
        }
    }

    #[inline]
    pub const fn get_chunk_idx(&self) -> u32 {
        self.chunk_idx_ao & 0xFFFFF
    }

    #[inline]
    pub const fn get_ao(&self) -> [u32; 4] {
        [
            (self.chunk_idx_ao >> 20) & 3,
            (self.chunk_idx_ao >> 22) & 3,
            (self.chunk_idx_ao >> 24) & 3,
            (self.chunk_idx_ao >> 26) & 3,
        ]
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

/// Описание 3D-мира чанков
#[derive(Clone, Debug)]
pub struct WorldDimensions {
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
}

impl WorldDimensions {
    pub fn new(size_x: usize, size_y: usize, size_z: usize) -> Self {
        Self {
            size_x,
            size_y,
            size_z,
        }
    }

    pub fn total_chunks(&self) -> usize {
        self.size_x * self.size_y * self.size_z
    }

    /// Линейный индекс из 3D координат (X-major: x * size_y * size_z + y * size_z + z)
    #[inline]
    pub fn linear_index(&self, cx: usize, cy: usize, cz: usize) -> usize {
        cx * self.size_y * self.size_z + cy * self.size_z + cz
    }

    /// 3D координаты из линейного индекса
    #[inline]
    pub fn coords_from_index(&self, idx: usize) -> (usize, usize, usize) {
        let cx = idx / (self.size_y * self.size_z);
        let rem = idx % (self.size_y * self.size_z);
        let cy = rem / self.size_z;
        let cz = rem % self.size_z;
        (cx, cy, cz)
    }
}

/// Буферы для рендеринга — готовы к 1 draw call
pub struct GpuWorldBuffers {
    pub quad_buffer: Subbuffer<[QuadData]>,
    pub chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    pub total_quads: u32,
    pub chunk_count: u32,
}
