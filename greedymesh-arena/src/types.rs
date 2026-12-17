// types.rs — Shared GPU data types and world layout

use bytemuck::{Pod, Zeroable};
use vulkano::{buffer::Subbuffer, pipeline::graphics::vertex_input::Vertex};

/// Base instanced quad vertex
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

/// Packed quad instance consumed directly by `vertex.glsl` and `shadow_vertex.glsl`.
///
/// Bit layout of `packed_data` (28 bits used):
/// - bits  0..5  : `x`     (0..31)
/// - bits  5..10 : `y`     (0..31)
/// - bits 10..15 : `z`     (0..31)
/// - bits 15..20 : `w - 1` (0..31 -> width 1..=32)
/// - bits 20..25 : `h - 1` (0..31 -> height 1..=32)
/// - bits 25..28 : `face`  (0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z)
///
/// Bit layout of `chunk_idx_ao`:
/// - bits  0..32 : `chunk_idx` (full 32-bit chunk/slot index; lifts previous 20-bit 1M cap!)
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
            chunk_idx_ao: chunk_idx,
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
    pub const fn x(&self) -> u32 {
        self.packed_data & 31
    }

    #[inline]
    pub const fn y(&self) -> u32 {
        (self.packed_data >> 5) & 31
    }

    #[inline]
    pub const fn z(&self) -> u32 {
        (self.packed_data >> 10) & 31
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        ((self.packed_data >> 15) & 31) + 1
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        ((self.packed_data >> 20) & 31) + 1
    }

    #[inline]
    pub const fn face(&self) -> u32 {
        (self.packed_data >> 25) & 7
    }

    #[inline]
    pub const fn get_chunk_idx(&self) -> u32 {
        self.chunk_idx_ao
    }
}

/// Chunk world-space origin for SSBO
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

/// World dimensions info uniform for GPU fragment shader
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct WorldInfoGpu {
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub ao_enabled: u32,
}

/// 3D chunk grid dimensions
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldDimensions {
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
}

impl WorldDimensions {
    pub const fn new(size_x: usize, size_y: usize, size_z: usize) -> Self {
        Self {
            size_x,
            size_y,
            size_z,
        }
    }

    #[inline]
    pub const fn total_chunks(&self) -> usize {
        self.size_x * self.size_y * self.size_z
    }

    #[inline]
    pub const fn linear_index(&self, cx: usize, cy: usize, cz: usize) -> usize {
        cx * self.size_y * self.size_z + cy * self.size_z + cz
    }

    #[inline]
    pub const fn coords_from_index(&self, idx: usize) -> (usize, usize, usize) {
        let cx = idx / (self.size_y * self.size_z);
        let rem = idx % (self.size_y * self.size_z);
        let cy = rem / self.size_z;
        let cz = rem % self.size_z;
        (cx, cy, cz)
    }

    pub const fn to_gpu(&self) -> WorldInfoGpu {
        WorldInfoGpu {
            size_x: self.size_x as u32,
            size_y: self.size_y as u32,
            size_z: self.size_z as u32,
            ao_enabled: 1,
        }
    }
}

/// Parameters for procedural GPU terrain + cave generation
#[derive(Clone, Copy, Debug)]
pub struct WorldGenParams {
    pub seed: u32,
    pub surface_scale: f32,
    pub cave_scale: f32,
    pub cave_threshold: f32,
    pub surface_amplitude: f32,
}

impl Default for WorldGenParams {
    fn default() -> Self {
        Self {
            seed: 42,
            surface_scale: 0.005,
            cave_scale: 0.06,
            cave_threshold: 0.15,
            surface_amplitude: 40.0,
        }
    }
}

/// Render-ready GPU buffers for single instanced draw call
pub struct GpuWorldBuffers {
    pub quad_buffer: Subbuffer<[QuadData]>,
    pub chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    pub chunks_buffer: Subbuffer<[u32]>,
    pub sparse_page_table: Option<Subbuffer<[u32]>>,
    /// Optional per-face `(first_instance, instance_count)` buckets (`0=+X..5=-Z`) for O(1) GPU face culling!
    pub face_ranges: Option<[(u32, u32); 6]>,
    pub total_quads: u32,
    pub chunk_count: u32,
}
