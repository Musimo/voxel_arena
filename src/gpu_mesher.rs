// gpu_mesher.rs - полная версия с работающим visual режимом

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

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer Planes { uint planes[]; };
layout(set = 0, binding = 1) buffer Rects { uvec4 rects[]; };
layout(set = 0, binding = 2) buffer Counters { uint rect_counts[]; };
layout(set = 0, binding = 3) buffer AreaSums { uint area_sums[]; };

shared uint s_plane[32];
shared uint s_stripe_packed[32][16];
shared uint s_stripe_count[32];
shared uint s_area_partial[256];

void main() {
    uint plane_idx = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;

    // PHASE 0: Load plane data
    if (tid < 32) {
        s_plane[tid] = planes[plane_idx * 32 + tid];
        s_stripe_count[tid] = 0;
    }

    barrier();

    // PHASE 1: Vertical Scan
    if (tid < 32) {
        uint col = tid;
        uint bits = s_plane[col];
        uint y = 0;
        uint stripe_idx = 0;

        for (uint i = 0; i < 16; i++) {
            s_stripe_packed[col][i] = 0;
        }

        while (y < 32 && stripe_idx < 16) {
            if (bits == 0) break;

            uint shifted = bits >> y;
            if (shifted == 0) break;

            while (y < 32 && ((bits >> y) & 1u) == 0u) y++;
            if (y >= 32) break;

            uint start_y = y;

            while (y < 32 && ((bits >> y) & 1u) == 1u) y++;

            uint h = y - start_y;

            s_stripe_packed[col][stripe_idx] = (start_y << 8) | h;
            stripe_idx++;
        }
        s_stripe_count[col] = stripe_idx;
    }

    barrier();

    // PHASE 2: Horizontal Merge
    uint local_area = 0;

    for (uint iter = 0; iter < 2; iter++) {
        uint task_id = tid + iter * 256;
        uint col = task_id >> 4;
        uint stripe_idx = task_id & 15;

        if (col >= 32) continue;

        uint count = s_stripe_count[col];
        if (stripe_idx >= count) continue;

        uint packed = s_stripe_packed[col][stripe_idx];
        uint sy = packed >> 8;
        uint sh = packed & 0xFF;

        if (sh == 0 || sh > 32 || sy >= 32) continue;

        bool is_left_edge = true;

        if (col > 0) {
            uint left_count = s_stripe_count[col - 1];

            for (uint i = 0; i < left_count; i++) {
                uint left_packed = s_stripe_packed[col - 1][i];
                uint left_sy = left_packed >> 8;
                uint left_sh = left_packed & 0xFF;

                if (left_sy == sy && left_sh == sh) {
                    is_left_edge = false;
                    break;
                }
            }
        }

        if (!is_left_edge) continue;

        uint w = 1;

        while (col + w < 32) {
            uint right_count = s_stripe_count[col + w];
            bool found = false;

            for (uint i = 0; i < right_count; i++) {
                uint right_packed = s_stripe_packed[col + w][i];
                uint right_sy = right_packed >> 8;
                uint right_sh = right_packed & 0xFF;

                if (right_sy == sy && right_sh == sh) {
                    found = true;
                    break;
                }
            }

            if (!found) break;
            w++;
        }

        uint idx = atomicAdd(rect_counts[plane_idx], 1);
        if (idx < 512) {
            rects[plane_idx * 512 + idx] = uvec4(col, sy, w, sh);
        }

        local_area += w * sh;
    }

    // PHASE 3: Parallel Reduction
    s_area_partial[tid] = local_area;

    barrier();

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_area_partial[tid] += s_area_partial[tid + stride];
        }
        barrier();
    }

    if (tid == 0) {
        area_sums[plane_idx] = s_area_partial[0];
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
    rects_staging: Subbuffer<[[u32; 4]]>, // Для visual режима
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

        // rects_buffer теперь с TRANSFER_SRC для visual режима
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

        // Staging для rects (только для visual режима, маленький)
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
            512, // Достаточно для одного plane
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
        println!("🚀 Unified shader + fast memcpy staging");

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

    /// Command buffer для batch режима (без копирования rects обратно)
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

        // Upload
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

        // Compute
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

        // Download (только counters и area_sums)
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

    /// Command buffer для single plane режима (с копированием rects)
    fn build_command_buffer_single(&self, buffer_set: &BufferSet) -> Arc<PrimaryAutoCommandBuffer> {
        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        // Upload 1 plane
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

        // Compute 1 workgroup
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

        // Download counter, area_sum, И rects!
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

    /// Обработка одного plane с возвратом всех прямоугольников
    pub fn process_plane(&self, plane: &[u32; 32]) -> MeshResult {
        let total_start = Instant::now();

        let buffer_set = &self.buffer_sets[0];

        // Upload single plane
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

        // Build and execute
        let command_buffer = self.build_command_buffer_single(buffer_set);

        let gpu_start = Instant::now();

        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();

        future.wait(None).unwrap();

        let gpu_time = gpu_start.elapsed();

        // Read results
        let rect_count = buffer_set.counters_staging.read().unwrap()[0] as usize;
        let rect_count = rect_count.min(512);

        let rects_data = buffer_set.rects_staging.read().unwrap();
        let rects: Vec<Rect> = rects_data[..rect_count].iter().map(|r| *r).collect();

        let total_time = total_start.elapsed();

        MeshResult {
            rects,
            rect_count,
            gpu_time_ms: gpu_time.as_secs_f64() * 1000.0,
            total_time_ms: total_time.as_secs_f64() * 1000.0,
        }
    }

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
        let mut pending: Option<(PendingFuture, usize, usize)> = None;

        let gpu_start = Instant::now();

        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let buffer_idx = chunk_idx % 2;
            let buffer_set = &self.buffer_sets[buffer_idx];
            let batch_size = chunk.len();

            if let Some((future, prev_idx, prev_size)) = pending.take() {
                if prev_idx == buffer_idx {
                    future.wait(None).unwrap();

                    let read_start = Instant::now();
                    let (rects, area) =
                        self.read_from_buffer_set(&self.buffer_sets[prev_idx], prev_size);
                    download_time_total += read_start.elapsed().as_secs_f64() * 1000.0;

                    total_rects += rects;
                    total_rect_area += area;
                } else {
                    pending = Some((future, prev_idx, prev_size));
                }
            }

            let upload_start = Instant::now();
            self.upload_to_buffer_set(buffer_set, chunk);
            upload_time_total += upload_start.elapsed().as_secs_f64() * 1000.0;

            let command_buffer = self.build_command_buffer_batch(buffer_set, batch_size);

            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), command_buffer)
                .unwrap()
                .boxed()
                .then_signal_fence_and_flush()
                .unwrap();

            if let Some((prev_future, prev_idx, prev_size)) = pending.take() {
                prev_future.wait(None).unwrap();

                let read_start = Instant::now();
                let (rects, area) =
                    self.read_from_buffer_set(&self.buffer_sets[prev_idx], prev_size);
                download_time_total += read_start.elapsed().as_secs_f64() * 1000.0;

                total_rects += rects;
                total_rect_area += area;
            }

            pending = Some((future, buffer_idx, batch_size));
        }

        if let Some((future, buffer_idx, batch_size)) = pending {
            future.wait(None).unwrap();

            let read_start = Instant::now();
            let (rects, area) =
                self.read_from_buffer_set(&self.buffer_sets[buffer_idx], batch_size);
            download_time_total += read_start.elapsed().as_secs_f64() * 1000.0;

            total_rects += rects;
            total_rect_area += area;
        }

        let gpu_time = gpu_start.elapsed();
        let total_time = total_start.elapsed();

        let upload_bytes = planes.len() * 32 * 4;
        let download_bytes = planes.len() * 8;

        BatchResult {
            total_rects,
            total_rect_area,
            gpu_time_ms: gpu_time.as_secs_f64() * 1000.0,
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
