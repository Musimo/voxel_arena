// gpu_mesher.rs - с улучшенным CPU/GPU overlap

use std::sync::Arc;
use std::time::Instant;
use vulkano::{
    VulkanLibrary,
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo, PrimaryAutoCommandBuffer,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, Queue, QueueCreateInfo, QueueFlags,
        physical::PhysicalDeviceType,
    },
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use vulkano::sync::future::FenceSignalFuture;

use crate::visualizer::Rect;

mod unified_shader {
    vulkano_shaders::shader! {
                        ty: "compute",
                        src: r"
#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer ChunkData {
    uint chunk_columns[];
};

layout(set = 0, binding = 1) buffer OutputQuads {
    uint quads[];
};

layout(set = 0, binding = 2) buffer QuadCounts {
    uint counts[];
};

const uint MAX_QUADS_PER_FACE = 2048u;

shared uint s_plane[32];

// ═══════════════════════════════════════════════════════════════════════════
// ИЗМЕНЕНИЕ: packQuad БЕЗ face — освобождаем биты 25-31 для block_type/AO
// ═══════════════════════════════════════════════════════════════════════════
uint packQuad(uint x, uint y, uint z, uint w, uint h) {
    return (x & 31u)
         | ((y & 31u) << 5)
         | ((z & 31u) << 10)
         | (((w - 1u) & 31u) << 15)
         | (((h - 1u) & 31u) << 20);
    // bits 25-31: свободны (7 бит для block_type, AO, etc.)
}

uint trailingOnes(uint x) {
    if (x == 0xFFFFFFFFu) return 32u;
    if (x == 0u) return 0u;
    int pos = findLSB(~x);
    return (pos < 0) ? 32u : uint(pos);
}

void main() {
    uint face = gl_WorkGroupID.x;
    uint slice_idx = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;

    uint quads_base = face * MAX_QUADS_PER_FACE;

    // PHASE 1: Вычислить видимые грани
    uint visible_bits = 0u;

    if (face == 0u) {
        uint col_here = chunk_columns[slice_idx * 32u + tid];
        uint col_next = (slice_idx < 31u) ? chunk_columns[(slice_idx + 1u) * 32u + tid] : 0u;
        visible_bits = col_here & ~col_next;
    }
    else if (face == 1u) {
        uint col_here = chunk_columns[slice_idx * 32u + tid];
        uint col_prev = (slice_idx > 0u) ? chunk_columns[(slice_idx - 1u) * 32u + tid] : 0u;
        visible_bits = col_here & ~col_prev;
    }
    else if (face == 2u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = chunk_columns[tid * 32u + z];
            uint here = (column >> slice_idx) & 1u;
            uint above = (slice_idx < 31u) ? ((column >> (slice_idx + 1u)) & 1u) : 0u;
            if (here == 1u && above == 0u) {
                col_bits |= (1u << z);
            }
        }
        visible_bits = col_bits;
    }
    else if (face == 3u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = chunk_columns[tid * 32u + z];
            uint here = (column >> slice_idx) & 1u;
            uint below = (slice_idx > 0u) ? ((column >> (slice_idx - 1u)) & 1u) : 0u;
            if (here == 1u && below == 0u) {
                col_bits |= (1u << z);
            }
        }
        visible_bits = col_bits;
    }
    else if (face == 4u) {
        uint col_here = chunk_columns[tid * 32u + slice_idx];
        uint col_next = (slice_idx < 31u) ? chunk_columns[tid * 32u + (slice_idx + 1u)] : 0u;
        visible_bits = col_here & ~col_next;
    }
    else {
        uint col_here = chunk_columns[tid * 32u + slice_idx];
        uint col_prev = (slice_idx > 0u) ? chunk_columns[tid * 32u + (slice_idx - 1u)] : 0u;
        visible_bits = col_here & ~col_prev;
    }

    s_plane[tid] = visible_bits;
    barrier();

    // PHASE 2: Greedy mesh
    uint row = tid;
    uint bits = s_plane[row];

    while (bits != 0u) {
        int first_one = findLSB(bits);
        if (first_one < 0) break;

        uint y = uint(first_one);
        uint h = trailingOnes(bits >> y);
        if (h == 0u) break;

        uint h_mask = (h >= 32u) ? 0xFFFFFFFFu : ((1u << h) - 1u);
        uint mask = h_mask << y;

        bool is_left_edge = (row == 0u);
        if (!is_left_edge) {
            uint left_stripe = (s_plane[row - 1u] >> y) & h_mask;
            is_left_edge = (left_stripe != h_mask);
        }

        if (is_left_edge) {
            uint w = 1u;
            while (row + w < 32u) {
                uint right_stripe = (s_plane[row + w] >> y) & h_mask;
                if (right_stripe != h_mask) break;
                w++;
            }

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

            uint quad_idx = atomicAdd(counts[face], 1u);
            if (quad_idx < MAX_QUADS_PER_FACE) {
                // ═══════════════════════════════════════════════════════════
                // ИЗМЕНЕНИЕ: вызов packQuad без face
                // ═══════════════════════════════════════════════════════════
                quads[quads_base + quad_idx] = packQuad(qx, qy, qz, qw, qh);
            }
        }

        bits &= ~mask;
    }
}
"
                    }
}

#[derive(Debug, Clone, Default)]
pub struct DataStats {
    pub input_planes_bytes: usize,
    pub download_bytes: usize,
    pub total_transfer_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct MeshResult {
    pub rects: Vec<Rect>,
    pub rect_count: usize,
    pub gpu_time_ms: f64,
    pub total_time_ms: f64,
}

#[derive(Debug, Clone)]
pub struct BatchResult {
    pub total_rects: u64,
    pub total_rect_area: u64,
    pub gpu_time_ms: f64,
    pub total_time_ms: f64,
    pub upload_time_ms: f64,
    pub download_time_ms: f64,
    pub data_stats: DataStats,
}

pub const MAX_BATCH_SIZE: usize = 65536;

struct BufferSet {
    planes_buffer: Subbuffer<[u32]>,
    rects_buffer: Subbuffer<[[u32; 4]]>,
    counters_buffer: Subbuffer<[u32]>,
    area_sums_buffer: Subbuffer<[u32]>,

    planes_staging: Subbuffer<[u32]>,
    rects_staging: Subbuffer<[[u32; 4]]>,
    counters_staging: Subbuffer<[u32]>,
    area_sums_staging: Subbuffer<[u32]>,

    descriptor_set: Arc<DescriptorSet>,
}

pub struct GpuMesher {
    device: Arc<Device>,
    queue: Arc<Queue>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    pipeline: Arc<ComputePipeline>,
    buffer_sets: [BufferSet; 2],
    batch_size: usize,
}

impl GpuMesher {
    pub fn new() -> Self {
        Self::with_batch_size(MAX_BATCH_SIZE)
    }

    fn create_buffer_set(
        memory_allocator: &Arc<StandardMemoryAllocator>,
        descriptor_set_allocator: &Arc<StandardDescriptorSetAllocator>,
        pipeline: &Arc<ComputePipeline>,
        batch_size: usize,
    ) -> BufferSet {
        let planes_buffer: Subbuffer<[u32]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (batch_size * 32) as u64,
        )
        .unwrap();

        let rects_buffer: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (batch_size * 512) as u64,
        )
        .unwrap();

        let counters_buffer: Subbuffer<[u32]> = Buffer::new_slice(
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
            batch_size as u64,
        )
        .unwrap();

        let area_sums_buffer: Subbuffer<[u32]> = Buffer::new_slice(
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
            batch_size as u64,
        )
        .unwrap();

        let planes_staging: Subbuffer<[u32]> = Buffer::new_slice(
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
            (batch_size * 32) as u64,
        )
        .unwrap();

        let rects_staging: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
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
            512,
        )
        .unwrap();

        let counters_staging: Subbuffer<[u32]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            batch_size as u64,
        )
        .unwrap();

        let area_sums_staging: Subbuffer<[u32]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            batch_size as u64,
        )
        .unwrap();

        let set_layout = &pipeline.layout().set_layouts()[0];
        let descriptor_set = DescriptorSet::new(
            descriptor_set_allocator.clone(),
            set_layout.clone(),
            [
                WriteDescriptorSet::buffer(0, planes_buffer.clone()),
                WriteDescriptorSet::buffer(1, rects_buffer.clone()),
                WriteDescriptorSet::buffer(2, counters_buffer.clone()),
                WriteDescriptorSet::buffer(3, area_sums_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        BufferSet {
            planes_buffer,
            rects_buffer,
            counters_buffer,
            area_sums_buffer,
            planes_staging,
            rects_staging,
            counters_staging,
            area_sums_staging,
            descriptor_set,
        }
    }

    pub fn with_batch_size(batch_size: usize) -> Self {
        let batch_size = batch_size.min(MAX_BATCH_SIZE);

        let library = VulkanLibrary::new().expect("Failed to load Vulkan library");

        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                ..Default::default()
            },
        )
        .expect("Failed to create Vulkan instance");

        let device_extensions = DeviceExtensions {
            khr_storage_buffer_storage_class: true,
            ..DeviceExtensions::empty()
        };

        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .position(|q| q.queue_flags.intersects(QueueFlags::COMPUTE))
                    .map(|i| (p, i as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                PhysicalDeviceType::Other => 4,
                _ => 5,
            })
            .expect("No suitable GPU found");

        println!(
            "🖥️  GPU: {} ({:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type,
        );

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                enabled_extensions: device_extensions,
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .expect("Failed to create device");

        let queue = queues.next().unwrap();

        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let shader = unified_shader::load(device.clone()).expect("Failed to load shader");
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
        .expect("Failed to create pipeline");

        let buffer_set_0 = Self::create_buffer_set(
            &memory_allocator,
            &descriptor_set_allocator,
            &pipeline,
            batch_size,
        );
        let buffer_set_1 = Self::create_buffer_set(
            &memory_allocator,
            &descriptor_set_allocator,
            &pipeline,
            batch_size,
        );

        let gpu_mem = Self::calculate_gpu_memory(batch_size);
        println!("📦 Batch size: {}", batch_size);
        println!(
            "💾 GPU Memory: {:.2} MB (x2 for double buffering)",
            gpu_mem as f64 / 1024.0 / 1024.0
        );

        GpuMesher {
            device,
            queue,
            command_buffer_allocator,
            pipeline,
            buffer_sets: [buffer_set_0, buffer_set_1],
            batch_size,
        }
    }

    fn calculate_gpu_memory(batch_size: usize) -> usize {
        let planes = batch_size * 32 * 4;
        let rects = batch_size * 512 * 16;
        let counters = batch_size * 4;
        let area_sums = batch_size * 4;
        let staging = planes + 512 * 16 + counters + area_sums;
        (planes + rects + counters + area_sums + staging) * 2
    }

    fn build_command_buffer_batch(
        &self,
        buffer_set: &BufferSet,
        batch_size: usize,
    ) -> Arc<PrimaryAutoCommandBuffer> {
        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set
                    .planes_staging
                    .clone()
                    .slice(0..(batch_size * 32) as u64),
                buffer_set
                    .planes_buffer
                    .clone()
                    .slice(0..(batch_size * 32) as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set
                    .counters_staging
                    .clone()
                    .slice(0..batch_size as u64),
                buffer_set
                    .counters_buffer
                    .clone()
                    .slice(0..batch_size as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set
                    .area_sums_staging
                    .clone()
                    .slice(0..batch_size as u64),
                buffer_set
                    .area_sums_buffer
                    .clone()
                    .slice(0..batch_size as u64),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                buffer_set.descriptor_set.clone(),
            )
            .unwrap();
        unsafe { builder.dispatch([batch_size as u32, 1, 1]) }.unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set
                    .counters_buffer
                    .clone()
                    .slice(0..batch_size as u64),
                buffer_set
                    .counters_staging
                    .clone()
                    .slice(0..batch_size as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set
                    .area_sums_buffer
                    .clone()
                    .slice(0..batch_size as u64),
                buffer_set
                    .area_sums_staging
                    .clone()
                    .slice(0..batch_size as u64),
            ))
            .unwrap();

        builder.build().unwrap()
    }

    fn build_command_buffer_single(&self, buffer_set: &BufferSet) -> Arc<PrimaryAutoCommandBuffer> {
        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.planes_staging.clone().slice(0..32),
                buffer_set.planes_buffer.clone().slice(0..32),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.counters_staging.clone().slice(0..1),
                buffer_set.counters_buffer.clone().slice(0..1),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.area_sums_staging.clone().slice(0..1),
                buffer_set.area_sums_buffer.clone().slice(0..1),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                buffer_set.descriptor_set.clone(),
            )
            .unwrap();
        unsafe { builder.dispatch([1, 1, 1]) }.unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.counters_buffer.clone().slice(0..1),
                buffer_set.counters_staging.clone().slice(0..1),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.area_sums_buffer.clone().slice(0..1),
                buffer_set.area_sums_staging.clone().slice(0..1),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                buffer_set.rects_buffer.clone().slice(0..512),
                buffer_set.rects_staging.clone().slice(0..512),
            ))
            .unwrap();

        builder.build().unwrap()
    }

    fn upload_to_buffer_set(&self, buffer_set: &BufferSet, planes: &[[u32; 32]]) {
        let batch_size = planes.len();

        {
            let mut staging = buffer_set.planes_staging.write().unwrap();
            let src: &[u32] = unsafe {
                std::slice::from_raw_parts(planes.as_ptr() as *const u32, batch_size * 32)
            };
            staging[..batch_size * 32].copy_from_slice(src);
        }

        {
            let mut staging = buffer_set.counters_staging.write().unwrap();
            staging[..batch_size].fill(0);
        }

        {
            let mut staging = buffer_set.area_sums_staging.write().unwrap();
            staging[..batch_size].fill(0);
        }
    }

    fn read_from_buffer_set(&self, buffer_set: &BufferSet, batch_size: usize) -> (u64, u64) {
        let counters = buffer_set.counters_staging.read().unwrap();
        let areas = buffer_set.area_sums_staging.read().unwrap();

        let total_rects: u64 = counters[..batch_size].iter().map(|&x| x as u64).sum();
        let total_area: u64 = areas[..batch_size].iter().map(|&x| x as u64).sum();

        (total_rects, total_area)
    }

    pub fn process_plane(&self, plane: &[u32; 32]) -> MeshResult {
        let total_start = Instant::now();

        let buffer_set = &self.buffer_sets[0];

        {
            let mut staging = buffer_set.planes_staging.write().unwrap();
            staging[..32].copy_from_slice(plane);
        }
        {
            let mut staging = buffer_set.counters_staging.write().unwrap();
            staging[0] = 0;
        }
        {
            let mut staging = buffer_set.area_sums_staging.write().unwrap();
            staging[0] = 0;
        }

        let command_buffer = self.build_command_buffer_single(buffer_set);

        let gpu_start = Instant::now();

        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();

        future.wait(None).unwrap();

        let gpu_time = gpu_start.elapsed();

        let rect_count = buffer_set.counters_staging.read().unwrap()[0] as usize;
        let rect_count = rect_count.min(512);

        let rects_data = buffer_set.rects_staging.read().unwrap();
        let rects: Vec<Rect> = rects_data[..rect_count].iter().copied().collect();

        let total_time = total_start.elapsed();

        MeshResult {
            rects,
            rect_count,
            gpu_time_ms: gpu_time.as_secs_f64() * 1000.0,
            total_time_ms: total_time.as_secs_f64() * 1000.0,
        }
    }

    /// Улучшенный pipeline с лучшим CPU/GPU overlap
    pub fn process_all_benchmark(&self, planes: &[[u32; 32]]) -> BatchResult {
        let total_start = Instant::now();

        if planes.is_empty() {
            return BatchResult {
                total_rects: 0,
                total_rect_area: 0,
                gpu_time_ms: 0.0,
                total_time_ms: 0.0,
                upload_time_ms: 0.0,
                download_time_ms: 0.0,
                data_stats: DataStats::default(),
            };
        }

        let chunks: Vec<_> = planes.chunks(self.batch_size).collect();

        let mut total_rects = 0u64;
        let mut total_rect_area = 0u64;
        let mut upload_time_total = 0.0;
        let mut download_time_total = 0.0;

        type PendingFuture = FenceSignalFuture<Box<dyn GpuFuture>>;
        let mut pending: [Option<(PendingFuture, usize)>; 2] = [None, None];

        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let buffer_idx = chunk_idx % 2;
            let buffer_set = &self.buffer_sets[buffer_idx];
            let batch_size = chunk.len();

            // Ждём ТОЛЬКО если этот конкретный buffer занят
            if let Some((future, prev_size)) = pending[buffer_idx].take() {
                future.wait(None).unwrap();

                let read_start = Instant::now();
                let (rects, area) = self.read_from_buffer_set(buffer_set, prev_size);
                download_time_total += read_start.elapsed().as_secs_f64() * 1000.0;

                total_rects += rects;
                total_rect_area += area;
            }

            // Upload ПОКА другой buffer на GPU
            let upload_start = Instant::now();
            self.upload_to_buffer_set(buffer_set, chunk);
            upload_time_total += upload_start.elapsed().as_secs_f64() * 1000.0;

            // Submit сразу, не ждём
            let command_buffer = self.build_command_buffer_batch(buffer_set, batch_size);

            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), command_buffer)
                .unwrap()
                .boxed()
                .then_signal_fence_and_flush()
                .unwrap();

            pending[buffer_idx] = Some((future, batch_size));
        }

        // Дождаться оба pending
        for buffer_idx in 0..2 {
            if let Some((future, batch_size)) = pending[buffer_idx].take() {
                future.wait(None).unwrap();

                let read_start = Instant::now();
                let (rects, area) =
                    self.read_from_buffer_set(&self.buffer_sets[buffer_idx], batch_size);
                download_time_total += read_start.elapsed().as_secs_f64() * 1000.0;

                total_rects += rects;
                total_rect_area += area;
            }
        }

        let total_time = total_start.elapsed();

        let upload_bytes = planes.len() * 32 * 4;
        let download_bytes = planes.len() * 8;

        BatchResult {
            total_rects,
            total_rect_area,
            gpu_time_ms: total_time.as_secs_f64() * 1000.0,
            total_time_ms: total_time.as_secs_f64() * 1000.0,
            upload_time_ms: upload_time_total,
            download_time_ms: download_time_total,
            data_stats: DataStats {
                input_planes_bytes: upload_bytes,
                download_bytes,
                total_transfer_bytes: upload_bytes + download_bytes,
            },
        }
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
}

impl Default for GpuMesher {
    fn default() -> Self {
        Self::new()
    }
}
