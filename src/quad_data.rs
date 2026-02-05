// quad_data.rs — QuadData с face в packed_data

use bytemuck::{Pod, Zeroable};
use vulkano::pipeline::graphics::vertex_input::Vertex;

/// Формат packed_data (32 бита):
/// - bits 0-4:   x (5 bits, 0-31)
/// - bits 5-9:   y (5 bits, 0-31)
/// - bits 10-14: z (5 bits, 0-31)
/// - bits 15-19: w-1 (5 bits, 0-31 → w = 1-32)
/// - bits 20-24: h-1 (5 bits, 0-31 → h = 1-32)
/// - bits 25-27: face (3 bits, 0-5)
/// - bits 28-31: reserved (4 bits, для block_type и т.д.)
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
    pub const fn w(&self) -> u32 {
        ((self.packed_data >> 15) & 31) + 1
    }
    #[inline]
    pub const fn h(&self) -> u32 {
        ((self.packed_data >> 20) & 31) + 1
    }
    #[inline]
    pub const fn face(&self) -> u32 {
        (self.packed_data >> 25) & 7
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Face {
    XPos = 0,
    XNeg = 1,
    YPos = 2,
    YNeg = 3,
    ZPos = 4,
    ZNeg = 5,
}
