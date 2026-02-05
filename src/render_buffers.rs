// render_buffers.rs — Только статические буферы для базового quad

use std::sync::Arc;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
};

use crate::vertex::{QUAD_INDICES, QUAD_VERTICES, QuadVertex};

/// Статические буферы (создаются один раз)
pub struct StaticBuffers {
    pub vertex_buffer: Subbuffer<[QuadVertex]>,
    pub index_buffer: Subbuffer<[u16]>,
}

impl StaticBuffers {
    pub fn new(allocator: Arc<StandardMemoryAllocator>) -> Self {
        let vertex_buffer = Buffer::from_iter(
            allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            QUAD_VERTICES,
        )
        .expect("Failed to create vertex buffer");

        let index_buffer = Buffer::from_iter(
            allocator,
            BufferCreateInfo {
                usage: BufferUsage::INDEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            QUAD_INDICES,
        )
        .expect("Failed to create index buffer");

        StaticBuffers {
            vertex_buffer,
            index_buffer,
        }
    }
}
