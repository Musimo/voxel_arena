// gpu_batch_mesher.rs — Исправленная версия

use rayon::{
    iter::{
        IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
        IntoParallelRefMutIterator, ParallelIterator,
    },
    slice::ParallelSliceMut,
};
use std::sync::Arc;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::chunk::ChunkBinary;
use crate::draw_commands::ChunkGpuData;
use crate::quad_data::QuadData;

/// Буферы для рендеринга — готовы к 1 draw call
pub struct GpuWorldBuffers {
    pub quad_buffer: Subbuffer<[QuadData]>,
    pub chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    pub total_quads: u32,
    pub chunk_count: u32,
}

mod batch_mesh_shader {
    vulkano_shaders::shader! {
            ty: "compute",
            src: r"
#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer AllChunks {
    uint all_chunks[];
};

struct QuadData {
    uint packed_data;
    uint chunk_idx;
};

layout(set = 0, binding = 1) buffer OutputQuads {
    QuadData output_quads[];
};

layout(set = 0, binding = 2) buffer GlobalQuadCounter {
    uint global_quad_count;
};

layout(set = 0, binding = 3) readonly buffer AllNeighbors {
    uint all_neighbors[];
};

layout(push_constant) uniform PushConstants {
    uint chunk_count;
    uint max_total_quads;
} params;

shared uint s_plane[32];

uint packQuad(uint x, uint y, uint z, uint w, uint h, uint face) {
    return (x & 31u)
         | ((y & 31u) << 5)
         | ((z & 31u) << 10)
         | (((w - 1u) & 31u) << 15)
         | (((h - 1u) & 31u) << 20)
         | ((face & 7u) << 25);
}

uint getColumn(uint chunk_base, uint x, uint z) {
    return all_chunks[chunk_base + x + z * 32u];
}

uint getNeighbor(uint neighbor_base, uint offset) {
    return all_neighbors[neighbor_base + offset];
}

uint countTrailingOnes(uint x) {
    if (x == 0u) return 0u;
    if (x == 0xFFFFFFFFu) return 32u;
    int pos = findLSB(~x);
    return (pos < 0) ? 32u : uint(pos);
}

// Проверяет: начинается ли stripe на позиции y с высотой ровно h
bool hasExactStripe(uint bits, uint y, uint h) {
    // Бит y должен быть установлен
    if (((bits >> y) & 1u) == 0u) return false;

    // Бит y-1 должен быть 0 (или y == 0) — это начало stripe
    if (y > 0u && ((bits >> (y - 1u)) & 1u) == 1u) return false;

    // Высота stripe должна быть ровно h
    uint stripe_h = countTrailingOnes(bits >> y);
    return stripe_h == h;
}

void main() {
    uint chunk_face_idx = gl_WorkGroupID.x;
    uint chunk_idx = chunk_face_idx / 6u;
    uint face = chunk_face_idx % 6u;
    uint slice_idx = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;

    if (chunk_idx >= params.chunk_count) return;

    uint chunk_base = chunk_idx * 1024u;
    uint neighbor_base = chunk_idx * 192u;

    uint visible_bits = 0u;

    // Phase 1: Compute visible faces
    if (face == 0u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, slice_idx + 1u, tid)
            : getNeighbor(neighbor_base, tid);
        visible_bits = col_here & ~col_next;
    }
    else if (face == 1u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, slice_idx - 1u, tid)
            : getNeighbor(neighbor_base, 32u + tid);
        visible_bits = col_here & ~col_prev;
    }
    else if (face == 2u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint above = (slice_idx < 31u)
                ? ((column >> (slice_idx + 1u)) & 1u)
                : ((getNeighbor(neighbor_base, 64u + z) >> tid) & 1u);
            if (here == 1u && above == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 3u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint below = (slice_idx > 0u)
                ? ((column >> (slice_idx - 1u)) & 1u)
                : ((getNeighbor(neighbor_base, 96u + z) >> tid) & 1u);
            if (here == 1u && below == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 4u) {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, tid, slice_idx + 1u)
            : getNeighbor(neighbor_base, 128u + tid);
        visible_bits = col_here & ~col_next;
    }
    else {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, tid, slice_idx - 1u)
            : getNeighbor(neighbor_base, 160u + tid);
        visible_bits = col_here & ~col_prev;
    }

    s_plane[tid] = visible_bits;
    barrier();

    // ═══════════════════════════════════════════════════════════════
    // Phase 2: Greedy mesh с правильной проверкой stripe
    // ═══════════════════════════════════════════════════════════════

    uint bits = s_plane[tid];
    uint row = tid;

    while (bits != 0u) {
        int first = findLSB(bits);
        if (first < 0) break;

        uint y = uint(first);
        uint h = countTrailingOnes(bits >> y);

        if (h == 0u) {
            bits &= ~(1u << y);
            continue;
        }

        // Проверяем: есть ли слева ТОЧНО такой же stripe?
        bool is_left_edge = (row == 0u);
        if (!is_left_edge) {
            uint left_bits = s_plane[row - 1u];
            // Слева должен быть stripe начинающийся на y с высотой ровно h
            is_left_edge = !hasExactStripe(left_bits, y, h);
        }

        if (is_left_edge) {
            // Расширяемся вправо пока есть ТОЧНО такой же stripe
            uint w = 1u;
            while (row + w < 32u) {
                uint right_bits = s_plane[row + w];
                if (!hasExactStripe(right_bits, y, h)) break;
                w++;
            }

            // Координаты квада
            uint qx, qy, qz, qw, qh;

            if (face == 0u || face == 1u) {
                qx = slice_idx; qy = y; qz = row;
                qw = w; qh = h;
            }
            else if (face == 2u || face == 3u) {
                qx = row; qy = slice_idx; qz = y;
                qw = w; qh = h;
            }
            else {
                qx = row; qy = y; qz = slice_idx;
                qw = w; qh = h;
            }

            uint quad_idx = atomicAdd(global_quad_count, 1u);
            if (quad_idx < params.max_total_quads) {
                output_quads[quad_idx].packed_data = packQuad(qx, qy, qz, qw, qh, face);
                output_quads[quad_idx].chunk_idx = chunk_idx;
            }
        }

        // Очищаем обработанные биты
        uint h_mask = (h >= 32u) ? 0xFFFFFFFFu : ((1u << h) - 1u);
        bits &= ~(h_mask << y);
    }
}
"
        }
}

pub struct GpuBatchMesher {
    device: Arc<Device>,
    queue: Arc<Queue>,
    #[allow(dead_code)]
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,

    pipeline: Arc<ComputePipeline>,

    chunks_buffer: Subbuffer<[u32]>,
    neighbors_buffer: Subbuffer<[u32]>,
    output_quads_buffer: Subbuffer<[QuadData]>, // Теперь правильный тип!
    counter_buffer: Subbuffer<[u32]>,
    chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,

    chunks_staging: Subbuffer<[u32]>,
    neighbors_staging: Subbuffer<[u32]>,
    chunk_positions_staging: Subbuffer<[ChunkGpuData]>,
    counter_staging: Subbuffer<[u32]>,
    counter_readback: Subbuffer<[u32]>,

    descriptor_set: Arc<DescriptorSet>,

    max_chunks: usize,
    max_total_quads: usize,
}

impl GpuBatchMesher {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        max_chunks: usize,
    ) -> Self {
        let max_total_quads = max_chunks * 512;

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let shader = batch_mesh_shader::load(device.clone()).unwrap();
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        let pipeline = ComputePipeline::new(
            device.clone(),
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap();

        // GPU Buffers
        let chunks_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (max_chunks * 1024) as u64,
        )
        .unwrap();

        let neighbors_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (max_chunks * 192) as u64,
        )
        .unwrap();

        // Output buffer: теперь тип QuadData
        let output_quads_buffer: Subbuffer<[QuadData]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_total_quads as u64,
        )
        .unwrap();

        let counter_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::TRANSFER_DST
                    | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        let chunk_positions_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_chunks as u64,
        )
        .unwrap();

        // Staging buffers
        let chunks_staging = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            (max_chunks * 1024) as u64,
        )
        .unwrap();

        let neighbors_staging = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            (max_chunks * 192) as u64,
        )
        .unwrap();

        let chunk_positions_staging = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            max_chunks as u64,
        )
        .unwrap();

        let counter_staging = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        {
            let mut staging = counter_staging.write().unwrap();
            staging[0] = 0;
        }

        let counter_readback = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        let set_layout = &pipeline.layout().set_layouts()[0];
        let descriptor_set = DescriptorSet::new(
            descriptor_set_allocator,
            set_layout.clone(),
            [
                WriteDescriptorSet::buffer(0, chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            pipeline,
            chunks_buffer,
            neighbors_buffer,
            output_quads_buffer,
            counter_buffer,
            chunk_positions_buffer,
            chunks_staging,
            neighbors_staging,
            chunk_positions_staging,
            counter_staging,
            counter_readback,
            descriptor_set,
            max_chunks,
            max_total_quads,
        }
    }

    pub fn mesh_grid(&self, chunks: &[Vec<ChunkBinary>]) -> GpuWorldBuffers {
        let size_x = chunks.len();
        let size_z = if size_x > 0 { chunks[0].len() } else { 0 };
        let chunk_count = size_x * size_z;

        assert!(
            chunk_count <= self.max_chunks,
            "Too many chunks: {} > {}",
            chunk_count,
            self.max_chunks
        );

        let total_start = std::time::Instant::now();
        let cpu_start = std::time::Instant::now();

        // ═══════════════════════════════════════════════════════════════
        // 1. Chunks — прямая параллельная запись
        // ═══════════════════════════════════════════════════════════════
        let chunks_prep_start = std::time::Instant::now();
        {
            let mut staging = self.chunks_staging.write().unwrap();
            let staging_slice = &mut staging[..chunk_count * 1024];

            staging_slice
                .par_chunks_mut(1024)
                .enumerate()
                .for_each(|(idx, dest)| {
                    let cx = idx / size_z;
                    let cz = idx % size_z;
                    dest.copy_from_slice(&chunks[cx][cz].cubes);
                });
        }
        let chunks_prep_time = chunks_prep_start.elapsed();

        // ═══════════════════════════════════════════════════════════════
        // 2. Neighbors — прямая параллельная запись
        // ═══════════════════════════════════════════════════════════════
        let neighbors_prep_start = std::time::Instant::now();
        {
            let mut staging = self.neighbors_staging.write().unwrap();
            let staging_slice = &mut staging[..chunk_count * 192];

            staging_slice
                .par_chunks_mut(192)
                .enumerate()
                .for_each(|(idx, dest)| {
                    let cx = idx / size_z;
                    let cz = idx % size_z;

                    // Заполняем нулями
                    dest.fill(0);

                    // X+ neighbor
                    if cx + 1 < size_x {
                        for z in 0..32 {
                            dest[z] = chunks[cx + 1][cz].get_column(0, z);
                        }
                    }
                    // X- neighbor
                    if cx > 0 {
                        for z in 0..32 {
                            dest[32 + z] = chunks[cx - 1][cz].get_column(31, z);
                        }
                    }
                    // Z+ neighbor
                    if cz + 1 < size_z {
                        for x in 0..32 {
                            dest[128 + x] = chunks[cx][cz + 1].get_column(x, 0);
                        }
                    }
                    // Z- neighbor
                    if cz > 0 {
                        for x in 0..32 {
                            dest[160 + x] = chunks[cx][cz - 1].get_column(x, 31);
                        }
                    }
                });
        }
        let neighbors_prep_time = neighbors_prep_start.elapsed();

        // ═══════════════════════════════════════════════════════════════
        // 3. Positions — прямая параллельная запись
        // ═══════════════════════════════════════════════════════════════
        let positions_prep_start = std::time::Instant::now();
        {
            let mut staging = self.chunk_positions_staging.write().unwrap();
            let staging_slice = &mut staging[..chunk_count];

            staging_slice
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, dest)| {
                    let cx = idx / size_z;
                    let cz = idx % size_z;
                    *dest = ChunkGpuData::new([cx as f32 * 32.0, 0.0, cz as f32 * 32.0], 0.0);
                });
        }
        let positions_prep_time = positions_prep_start.elapsed();

        // ═══════════════════════════════════════════════════════════════
        // 4. Counter reset
        // ═══════════════════════════════════════════════════════════════
        {
            let mut staging = self.counter_staging.write().unwrap();
            staging[0] = 0;
        }

        let cpu_time = cpu_start.elapsed();

        // ═══════════════════════════════════════════════════════════════
        // GPU: Compute + Transfer
        // ═══════════════════════════════════════════════════════════════
        let gpu_start = std::time::Instant::now();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.chunks_staging
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
                self.chunks_buffer
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                self.neighbors_staging
                    .clone()
                    .slice(0..(chunk_count * 192) as u64),
                self.neighbors_buffer
                    .clone()
                    .slice(0..(chunk_count * 192) as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                self.chunk_positions_staging
                    .clone()
                    .slice(0..chunk_count as u64),
                self.chunk_positions_buffer
                    .clone()
                    .slice(0..chunk_count as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                self.counter_staging.clone(),
                self.counter_buffer.clone(),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                self.descriptor_set.clone(),
            )
            .unwrap()
            .push_constants(
                self.pipeline.layout().clone(),
                0,
                batch_mesh_shader::PushConstants {
                    chunk_count: chunk_count as u32,
                    max_total_quads: self.max_total_quads as u32,
                },
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32 * 6, 32, 1]).unwrap();
        }

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.counter_buffer.clone(),
                self.counter_readback.clone(),
            ))
            .unwrap();

        let command_buffer = builder.build().unwrap();

        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let gpu_time = gpu_start.elapsed();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };

        let total_time = total_start.elapsed();

        // ═══════════════════════════════════════════════════════════════
        // Тайминги
        // ═══════════════════════════════════════════════════════════════
        println!(
            "   ├─ CPU prep:    {:>6.2}ms ({:.1}%)",
            cpu_time.as_secs_f64() * 1000.0,
            cpu_time.as_secs_f64() / total_time.as_secs_f64() * 100.0
        );
        println!(
            "   │  ├─ chunks:   {:>6.2}ms",
            chunks_prep_time.as_secs_f64() * 1000.0
        );
        println!(
            "   │  ├─ neighbors:{:>6.2}ms",
            neighbors_prep_time.as_secs_f64() * 1000.0
        );
        println!(
            "   │  └─ positions:{:>6.2}ms",
            positions_prep_time.as_secs_f64() * 1000.0
        );
        println!(
            "   ├─ GPU exec:    {:>6.2}ms ({:.1}%)",
            gpu_time.as_secs_f64() * 1000.0,
            gpu_time.as_secs_f64() / total_time.as_secs_f64() * 100.0
        );
        println!(
            "   └─ Total:       {:>6.2}ms ({:.1}M chunks/sec)",
            total_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / total_time.as_secs_f64() / 1_000_000.0
        );

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            total_quads,
            chunk_count: chunk_count as u32,
        }
    }
}
