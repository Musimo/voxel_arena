//! GPU Greedy Meshing - MINIMAL TRANSFER VERSION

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

mod vs_shader {
    vulkano_shaders::shader! {
        ty: "compute",
        src: r"
#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer Planes { uint planes[]; };
layout(set = 0, binding = 1) buffer Stripes { uvec4 stripes[]; };
layout(set = 0, binding = 2) buffer Counts { uint counts[]; };

void main() {
    uint plane_idx = gl_WorkGroupID.x;
    uint col = gl_LocalInvocationID.x;

    uint bits = planes[plane_idx * 32 + col];
    uint y = 0;
    uint stripe_idx = 0;

    uint base_stripe = plane_idx * 512 + col * 16;

    for (uint i = 0; i < 16; i++) {
        stripes[base_stripe + i] = uvec4(0, 0, 0, 0);
    }

    while (y < 32 && stripe_idx < 16) {
        while (y < 32 && ((bits >> y) & 1u) == 0u) y++;
        if (y >= 32) break;

        uint start_y = y;
        while (y < 32 && ((bits >> y) & 1u) == 1u) y++;
        uint h = y - start_y;

        stripes[base_stripe + stripe_idx] = uvec4(col, start_y, h, 0);
        stripe_idx++;
    }

    counts[plane_idx * 32 + col] = stripe_idx;
}
        ",
    }
}

mod hm_shader {
    vulkano_shaders::shader! {
        ty: "compute",
        src: r"
#version 450

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer Planes { uint planes[]; };
layout(set = 0, binding = 1) buffer Stripes { uvec4 stripes[]; };
layout(set = 0, binding = 2) buffer Counts { uint counts[]; };
layout(set = 0, binding = 3) buffer Rects { uvec4 rects[]; };
layout(set = 0, binding = 4) buffer Counters { uint rect_counts[]; };
layout(set = 0, binding = 5) buffer AreaSums { uint area_sums[]; };

void main() {
    uint plane_idx = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;

    uint dummy = planes[plane_idx * 32];

    uint local_area = 0;

    for (uint iter = 0; iter < 2; iter++) {
        uint gid = tid + iter * 256;
        uint col = gid / 16;
        uint local_idx = gid % 16;

        if (col >= 32) continue;

        uint stripe_count = counts[plane_idx * 32 + col];
        if (local_idx >= stripe_count) continue;

        uint base_stripe = plane_idx * 512 + col * 16;
        uvec4 s = stripes[base_stripe + local_idx];
        uint sy = s.y;
        uint sh = s.z;

        if (sh == 0 || sh > 32 || sy >= 32) continue;

        bool is_left_edge = true;
        if (col > 0) {
            uint left_count = counts[plane_idx * 32 + (col - 1)];
            uint left_base = plane_idx * 512 + (col - 1) * 16;

            for (uint i = 0; i < left_count && i < 16; i++) {
                uvec4 left_s = stripes[left_base + i];
                if (left_s.y == sy && left_s.z == sh) {
                    is_left_edge = false;
                    break;
                }
            }
        }

        if (!is_left_edge) continue;

        uint w = 1;
        while (col + w < 32) {
            uint right_count = counts[plane_idx * 32 + (col + w)];
            uint right_base = plane_idx * 512 + (col + w) * 16;

            bool found = false;
            for (uint i = 0; i < right_count && i < 16; i++) {
                uvec4 right_s = stripes[right_base + i];
                if (right_s.y == sy && right_s.z == sh) {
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

        // Считаем площадь прямо в шейдере
        local_area += w * sh;
    }

    // Атомарно добавляем локальную площадь
    if (local_area > 0) {
        atomicAdd(area_sums[plane_idx], local_area);
    }

    if (dummy == 0xDEADBEEF) {
        rect_counts[plane_idx] = 0;
    }
}
        ",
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
    stripes_buffer: Subbuffer<[[u32; 4]]>,
    counts_buffer: Subbuffer<[u32]>,
    rects_buffer: Subbuffer<[[u32; 4]]>,
    counters_buffer: Subbuffer<[u32]>,
    area_sums_buffer: Subbuffer<[u32]>,
    planes_staging: Subbuffer<[u32]>,
    counters_staging: Subbuffer<[u32]>,
    area_sums_staging: Subbuffer<[u32]>,
    // rects_staging убран - не копируем обратно!
    vs_descriptor_set: Arc<DescriptorSet>,
    hm_descriptor_set: Arc<DescriptorSet>,
}

pub struct GpuMesher {
    device: Arc<Device>,
    queue: Arc<Queue>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    vs_pipeline: Arc<ComputePipeline>,
    hm_pipeline: Arc<ComputePipeline>,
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
        vs_pipeline: &Arc<ComputePipeline>,
        hm_pipeline: &Arc<ComputePipeline>,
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

        let stripes_buffer: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (batch_size * 512) as u64,
        )
        .unwrap();

        let counts_buffer: Subbuffer<[u32]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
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
                usage: BufferUsage::STORAGE_BUFFER, // Убрали TRANSFER_SRC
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

        let vs_set_layout = &vs_pipeline.layout().set_layouts()[0];
        let vs_descriptor_set = DescriptorSet::new(
            descriptor_set_allocator.clone(),
            vs_set_layout.clone(),
            [
                WriteDescriptorSet::buffer(0, planes_buffer.clone()),
                WriteDescriptorSet::buffer(1, stripes_buffer.clone()),
                WriteDescriptorSet::buffer(2, counts_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let hm_set_layout = &hm_pipeline.layout().set_layouts()[0];
        let hm_descriptor_set = DescriptorSet::new(
            descriptor_set_allocator.clone(),
            hm_set_layout.clone(),
            [
                WriteDescriptorSet::buffer(0, planes_buffer.clone()),
                WriteDescriptorSet::buffer(1, stripes_buffer.clone()),
                WriteDescriptorSet::buffer(2, counts_buffer.clone()),
                WriteDescriptorSet::buffer(3, rects_buffer.clone()),
                WriteDescriptorSet::buffer(4, counters_buffer.clone()),
                WriteDescriptorSet::buffer(5, area_sums_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        BufferSet {
            planes_buffer,
            stripes_buffer,
            counts_buffer,
            rects_buffer,
            counters_buffer,
            area_sums_buffer,
            planes_staging,
            counters_staging,
            area_sums_staging,
            vs_descriptor_set,
            hm_descriptor_set,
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

        let vs_shader = vs_shader::load(device.clone()).expect("Failed to load vs_shader");
        let vs_entry = vs_shader.entry_point("main").unwrap();
        let vs_stage = PipelineShaderStageCreateInfo::new(vs_entry);
        let vs_layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&vs_stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        let vs_pipeline = ComputePipeline::new(
            device.clone(),
            None,
            ComputePipelineCreateInfo::stage_layout(vs_stage, vs_layout),
        )
        .expect("Failed to create vs_pipeline");

        let hm_shader = hm_shader::load(device.clone()).expect("Failed to load hm_shader");
        let hm_entry = hm_shader.entry_point("main").unwrap();
        let hm_stage = PipelineShaderStageCreateInfo::new(hm_entry);
        let hm_layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&hm_stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        let hm_pipeline = ComputePipeline::new(
            device.clone(),
            None,
            ComputePipelineCreateInfo::stage_layout(hm_stage, hm_layout),
        )
        .expect("Failed to create hm_pipeline");

        let buffer_set_0 = Self::create_buffer_set(
            &memory_allocator,
            &descriptor_set_allocator,
            &vs_pipeline,
            &hm_pipeline,
            batch_size,
        );
        let buffer_set_1 = Self::create_buffer_set(
            &memory_allocator,
            &descriptor_set_allocator,
            &vs_pipeline,
            &hm_pipeline,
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
            vs_pipeline,
            hm_pipeline,
            buffer_sets: [buffer_set_0, buffer_set_1],
            batch_size,
        }
    }

    fn calculate_gpu_memory(batch_size: usize) -> usize {
        let planes = batch_size * 32 * 4;
        let stripes = batch_size * 512 * 16;
        let counts = batch_size * 32 * 4;
        let rects = batch_size * 512 * 16;
        let counters = batch_size * 4;
        let area_sums = batch_size * 4;
        // Staging: planes + counters + area_sums
        let staging = planes + counters * 2 + area_sums * 2;
        (planes + stripes + counts + rects + counters + area_sums + staging) * 2
    }

    fn build_command_buffer(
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

        // Upload planes и zero counters/area_sums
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

        // VS
        builder
            .bind_pipeline_compute(self.vs_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.vs_pipeline.layout().clone(),
                0,
                buffer_set.vs_descriptor_set.clone(),
            )
            .unwrap();
        unsafe { builder.dispatch([batch_size as u32, 1, 1]) }.unwrap();

        // HM
        builder
            .bind_pipeline_compute(self.hm_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.hm_pipeline.layout().clone(),
                0,
                buffer_set.hm_descriptor_set.clone(),
            )
            .unwrap();
        unsafe { builder.dispatch([batch_size as u32, 1, 1]) }.unwrap();

        // Download ТОЛЬКО counters и area_sums (НЕ rects!)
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

    fn upload_to_buffer_set(&self, buffer_set: &BufferSet, planes: &[[u32; 32]]) {
        let batch_size = planes.len();
        {
            let mut staging = buffer_set.planes_staging.write().unwrap();
            for (i, plane) in planes.iter().enumerate() {
                staging[i * 32..(i + 1) * 32].copy_from_slice(plane);
            }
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

    /// Benchmark mode - минимальный transfer, только статистика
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

            // Ждём если этот buffer занят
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

            // Upload
            let upload_start = Instant::now();
            self.upload_to_buffer_set(buffer_set, chunk);
            upload_time_total += upload_start.elapsed().as_secs_f64() * 1000.0;

            // Submit
            let command_buffer = self.build_command_buffer(buffer_set, batch_size);

            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), command_buffer)
                .unwrap()
                .boxed()
                .then_signal_fence_and_flush()
                .unwrap();

            // Ждём другой pending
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

        // Финальный wait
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
        let download_bytes = planes.len() * 8; // counters + area_sums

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

    pub fn process_plane(&self, plane: &[u32; 32]) -> MeshResult {
        // Для single plane используем старый путь с копированием rects
        // ... simplified for now
        MeshResult {
            rects: vec![],
            rect_count: 0,
            gpu_time_ms: 0.0,
            total_time_ms: 0.0,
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

// //! GPU Greedy Meshing - РАБОЧАЯ ВЕРСИЯ

// use std::sync::Arc;
// use std::time::Instant;
// use vulkano::{
//     VulkanLibrary,
//     buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
//     command_buffer::{
//         AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo,
//         allocator::StandardCommandBufferAllocator,
//     },
//     descriptor_set::{
//         DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
//     },
//     device::{
//         Device, DeviceCreateInfo, DeviceExtensions, Queue, QueueCreateInfo, QueueFlags,
//         physical::PhysicalDeviceType,
//     },
//     instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
//     memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
//     pipeline::{
//         ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
//         PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
//         layout::PipelineDescriptorSetLayoutCreateInfo,
//     },
//     sync::{self, GpuFuture},
// };

// use crate::visualizer::Rect;

// // === ШЕЙДЕРЫ ===

// mod vs_shader {
//     vulkano_shaders::shader! {
//         ty: "compute",
//         src: r"
// #version 450

// layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

// layout(set = 0, binding = 0) buffer Planes {
//     uint planes[];
// };

// layout(set = 0, binding = 1) buffer Stripes {
//     uvec4 stripes[];
// };

// layout(set = 0, binding = 2) buffer Counts {
//     uint counts[];
// };

// void main() {
//     uint plane_idx = gl_WorkGroupID.x;
//     uint col = gl_LocalInvocationID.x;

//     uint bits = planes[plane_idx * 32 + col];
//     uint y = 0;
//     uint stripe_idx = 0;

//     uint base_stripe = plane_idx * 512 + col * 16;

//     // Инициализируем stripe-ы нулями
//     for (uint i = 0; i < 16; i++) {
//         stripes[base_stripe + i] = uvec4(0, 0, 0, 0);
//     }

//     while (y < 32 && stripe_idx < 16) {
//         // Пропускаем нули
//         while (y < 32 && ((bits >> y) & 1u) == 0u) {
//             y++;
//         }
//         if (y >= 32) break;

//         // Считаем единицы
//         uint start_y = y;
//         while (y < 32 && ((bits >> y) & 1u) == 1u) {
//             y++;
//         }
//         uint h = y - start_y;

//         stripes[base_stripe + stripe_idx] = uvec4(col, start_y, h, 0);
//         stripe_idx++;
//     }

//     counts[plane_idx * 32 + col] = stripe_idx;
// }
//         ",
//     }
// }

// mod hm_shader {
//     vulkano_shaders::shader! {
//         ty: "compute",
//         src: r"
// #version 450

// layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

// layout(set = 0, binding = 0) buffer Planes {
//     uint planes[];
// };

// layout(set = 0, binding = 1) buffer Stripes {
//     uvec4 stripes[];
// };

// layout(set = 0, binding = 2) buffer Counts {
//     uint counts[];
// };

// layout(set = 0, binding = 3) buffer Rects {
//     uvec4 rects[];
// };

// layout(set = 0, binding = 4) buffer Counters {
//     uint rect_counts[];
// };

// void main() {
//     uint plane_idx = gl_WorkGroupID.x;
//     uint tid = gl_LocalInvocationID.x;

//     // Явно читаем из всех буферов чтобы компилятор их не удалил
//     uint dummy_planes = planes[plane_idx * 32];
//     uint dummy_counts = counts[plane_idx * 32];
//     uvec4 dummy_stripes = stripes[plane_idx * 512];

//     // 256 потоков обрабатывают 512 stripe-ов (2 итерации)
//     for (uint iter = 0; iter < 2; iter++) {
//         uint gid = tid + iter * 256;
//         uint col = gid / 16;
//         uint local_idx = gid % 16;

//         if (col >= 32) continue;

//         // Сколько stripe-ов в этом столбце?
//         uint stripe_count = counts[plane_idx * 32 + col];
//         if (local_idx >= stripe_count) continue;

//         // Читаем stripe
//         uint base_stripe = plane_idx * 512 + col * 16;
//         uvec4 s = stripes[base_stripe + local_idx];
//         uint sy = s.y;   // y координата
//         uint sh = s.z;   // высота

//         if (sh == 0 || sh > 32 || sy >= 32) continue;

//         // Проверка левой границы:
//         // Ищем в столбце col-1 stripe с такими же (y, h)
//         bool is_left_edge = true;
//         if (col > 0) {
//             uint left_count = counts[plane_idx * 32 + (col - 1)];
//             uint left_base = plane_idx * 512 + (col - 1) * 16;

//             for (uint i = 0; i < left_count && i < 16; i++) {
//                 uvec4 left_s = stripes[left_base + i];
//                 if (left_s.y == sy && left_s.z == sh) {
//                     is_left_edge = false;
//                     break;
//                 }
//             }
//         }

//         if (!is_left_edge) continue;

//         // Расширяемся вправо, пока есть совпадающие stripe-ы
//         uint w = 1;
//         while (col + w < 32) {
//             uint right_count = counts[plane_idx * 32 + (col + w)];
//             uint right_base = plane_idx * 512 + (col + w) * 16;

//             bool found = false;
//             for (uint i = 0; i < right_count && i < 16; i++) {
//                 uvec4 right_s = stripes[right_base + i];
//                 if (right_s.y == sy && right_s.z == sh) {
//                     found = true;
//                     break;
//                 }
//             }

//             if (!found) break;
//             w++;
//         }

//         // Записываем прямоугольник
//         uint idx = atomicAdd(rect_counts[plane_idx], 1);
//         if (idx < 512) {
//             uint rect_base = plane_idx * 512;
//             rects[rect_base + idx] = uvec4(col, sy, w, sh);
//         }
//     }

//     // Используем dummy чтобы компилятор не удалил буферы
//     if (dummy_planes == 0xFFFFFFFF && dummy_counts == 0xFFFFFFFF && dummy_stripes.x == 0xFFFFFFFF) {
//         rect_counts[0] = 0;
//     }
// }
//         ",
//     }
// }

// /// Статистика
// #[derive(Debug, Clone, Default)]
// pub struct DataStats {
//     pub input_planes_bytes: usize,
//     pub stripes_buffer_bytes: usize,
//     pub counts_buffer_bytes: usize,
//     pub rects_buffer_bytes: usize,
//     pub counters_buffer_bytes: usize,
//     pub total_gpu_memory_bytes: usize,
//     pub transfer_to_gpu_bytes: usize,
//     pub transfer_from_gpu_bytes: usize,
// }

// #[derive(Debug, Clone)]
// pub struct MeshResult {
//     pub rects: Vec<Rect>,
//     pub rect_count: usize,
//     pub gpu_time_ms: f64,
//     pub total_time_ms: f64,
// }

// #[derive(Debug, Clone)]
// pub struct BatchResult {
//     pub results: Vec<(usize, Vec<Rect>)>,
//     pub total_rects: usize,
//     pub total_rect_area: u64,
//     pub gpu_dispatch_time_ms: f64,
//     pub gpu_total_time_ms: f64,
//     pub total_time_ms: f64,
//     pub data_stats: DataStats,
// }

// pub const MAX_BATCH_SIZE: usize = 8192;

// pub struct GpuMesher {
//     device: Arc<Device>,
//     queue: Arc<Queue>,
//     command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
//     vs_pipeline: Arc<ComputePipeline>,
//     hm_pipeline: Arc<ComputePipeline>,

//     planes_buffer: Subbuffer<[u32]>,
//     stripes_buffer: Subbuffer<[[u32; 4]]>,
//     counts_buffer: Subbuffer<[u32]>,
//     rects_buffer: Subbuffer<[[u32; 4]]>,
//     counters_buffer: Subbuffer<[u32]>,

//     planes_staging: Subbuffer<[u32]>,
//     counters_staging: Subbuffer<[u32]>,
//     rects_staging: Subbuffer<[[u32; 4]]>,

//     vs_descriptor_set: Arc<DescriptorSet>,
//     hm_descriptor_set: Arc<DescriptorSet>,

//     batch_size: usize,
// }

// impl GpuMesher {
//     pub fn new() -> Self {
//         Self::with_batch_size(MAX_BATCH_SIZE)
//     }

//     pub fn with_batch_size(batch_size: usize) -> Self {
//         let batch_size = batch_size.min(MAX_BATCH_SIZE);

//         let library = VulkanLibrary::new().expect("Failed to load Vulkan library");

//         let instance = Instance::new(
//             library,
//             InstanceCreateInfo {
//                 flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
//                 ..Default::default()
//             },
//         )
//         .expect("Failed to create Vulkan instance");

//         let device_extensions = DeviceExtensions {
//             khr_storage_buffer_storage_class: true,
//             ..DeviceExtensions::empty()
//         };

//         let (physical_device, queue_family_index) = instance
//             .enumerate_physical_devices()
//             .unwrap()
//             .filter(|p| p.supported_extensions().contains(&device_extensions))
//             .filter_map(|p| {
//                 p.queue_family_properties()
//                     .iter()
//                     .position(|q| q.queue_flags.intersects(QueueFlags::COMPUTE))
//                     .map(|i| (p, i as u32))
//             })
//             .min_by_key(|(p, _)| match p.properties().device_type {
//                 PhysicalDeviceType::DiscreteGpu => 0,
//                 PhysicalDeviceType::IntegratedGpu => 1,
//                 PhysicalDeviceType::VirtualGpu => 2,
//                 PhysicalDeviceType::Cpu => 3,
//                 PhysicalDeviceType::Other => 4,
//                 _ => 5,
//             })
//             .expect("No suitable GPU found");

//         println!(
//             "🖥️  GPU: {} ({:?})",
//             physical_device.properties().device_name,
//             physical_device.properties().device_type,
//         );

//         let (device, mut queues) = Device::new(
//             physical_device,
//             DeviceCreateInfo {
//                 enabled_extensions: device_extensions,
//                 queue_create_infos: vec![QueueCreateInfo {
//                     queue_family_index,
//                     ..Default::default()
//                 }],
//                 ..Default::default()
//             },
//         )
//         .expect("Failed to create device");

//         let queue = queues.next().unwrap();

//         let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));
//         let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
//             device.clone(),
//             Default::default(),
//         ));
//         let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
//             device.clone(),
//             Default::default(),
//         ));

//         // === БУФЕРЫ ===

//         let planes_buffer: Subbuffer<[u32]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
//                 ..Default::default()
//             },
//             (batch_size * 32) as u64,
//         )
//         .unwrap();

//         let stripes_buffer: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::STORAGE_BUFFER,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
//                 ..Default::default()
//             },
//             (batch_size * 512) as u64,
//         )
//         .unwrap();

//         let counts_buffer: Subbuffer<[u32]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::STORAGE_BUFFER,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
//                 ..Default::default()
//             },
//             (batch_size * 32) as u64,
//         )
//         .unwrap();

//         let rects_buffer: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
//                 ..Default::default()
//             },
//             (batch_size * 512) as u64,
//         )
//         .unwrap();

//         let counters_buffer: Subbuffer<[u32]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::STORAGE_BUFFER
//                     | BufferUsage::TRANSFER_DST
//                     | BufferUsage::TRANSFER_SRC,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
//                 ..Default::default()
//             },
//             batch_size as u64,
//         )
//         .unwrap();

//         let planes_staging: Subbuffer<[u32]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::TRANSFER_SRC,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_HOST
//                     | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
//                 ..Default::default()
//             },
//             (batch_size * 32) as u64,
//         )
//         .unwrap();

//         let counters_staging: Subbuffer<[u32]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_HOST
//                     | MemoryTypeFilter::HOST_RANDOM_ACCESS,
//                 ..Default::default()
//             },
//             batch_size as u64,
//         )
//         .unwrap();

//         let rects_staging: Subbuffer<[[u32; 4]]> = Buffer::new_slice(
//             memory_allocator.clone(),
//             BufferCreateInfo {
//                 usage: BufferUsage::TRANSFER_DST,
//                 ..Default::default()
//             },
//             AllocationCreateInfo {
//                 memory_type_filter: MemoryTypeFilter::PREFER_HOST
//                     | MemoryTypeFilter::HOST_RANDOM_ACCESS,
//                 ..Default::default()
//             },
//             (batch_size * 512) as u64,
//         )
//         .unwrap();

//         // === PIPELINES ===

//         let vs_shader = vs_shader::load(device.clone()).expect("Failed to load vs_shader");
//         let vs_entry = vs_shader.entry_point("main").expect("No main in vs_shader");
//         let vs_stage = PipelineShaderStageCreateInfo::new(vs_entry);
//         let vs_layout = PipelineLayout::new(
//             device.clone(),
//             PipelineDescriptorSetLayoutCreateInfo::from_stages([&vs_stage])
//                 .into_pipeline_layout_create_info(device.clone())
//                 .unwrap(),
//         )
//         .unwrap();
//         let vs_pipeline = ComputePipeline::new(
//             device.clone(),
//             None,
//             ComputePipelineCreateInfo::stage_layout(vs_stage, vs_layout),
//         )
//         .expect("Failed to create vs_pipeline");

//         let hm_shader = hm_shader::load(device.clone()).expect("Failed to load hm_shader");
//         let hm_entry = hm_shader.entry_point("main").expect("No main in hm_shader");
//         let hm_stage = PipelineShaderStageCreateInfo::new(hm_entry);
//         let hm_layout = PipelineLayout::new(
//             device.clone(),
//             PipelineDescriptorSetLayoutCreateInfo::from_stages([&hm_stage])
//                 .into_pipeline_layout_create_info(device.clone())
//                 .unwrap(),
//         )
//         .unwrap();
//         let hm_pipeline = ComputePipeline::new(
//             device.clone(),
//             None,
//             ComputePipelineCreateInfo::stage_layout(hm_stage, hm_layout),
//         )
//         .expect("Failed to create hm_pipeline");

//         // === DESCRIPTOR SETS ===

//         // Debug: print bindings
//         let vs_set_layout = &vs_pipeline.layout().set_layouts()[0];
//         println!(
//             "📋 VS shader bindings: {:?}",
//             vs_set_layout.bindings().keys().collect::<Vec<_>>()
//         );

//         let hm_set_layout = &hm_pipeline.layout().set_layouts()[0];
//         println!(
//             "📋 HM shader bindings: {:?}",
//             hm_set_layout.bindings().keys().collect::<Vec<_>>()
//         );

//         let vs_descriptor_set = DescriptorSet::new(
//             descriptor_set_allocator.clone(),
//             vs_set_layout.clone(),
//             [
//                 WriteDescriptorSet::buffer(0, planes_buffer.clone()),
//                 WriteDescriptorSet::buffer(1, stripes_buffer.clone()),
//                 WriteDescriptorSet::buffer(2, counts_buffer.clone()),
//             ],
//             [],
//         )
//         .expect("Failed to create vs_descriptor_set");

//         let hm_descriptor_set = DescriptorSet::new(
//             descriptor_set_allocator.clone(),
//             hm_set_layout.clone(),
//             [
//                 WriteDescriptorSet::buffer(0, planes_buffer.clone()),
//                 WriteDescriptorSet::buffer(1, stripes_buffer.clone()),
//                 WriteDescriptorSet::buffer(2, counts_buffer.clone()),
//                 WriteDescriptorSet::buffer(3, rects_buffer.clone()),
//                 WriteDescriptorSet::buffer(4, counters_buffer.clone()),
//             ],
//             [],
//         )
//         .expect("Failed to create hm_descriptor_set");

//         println!("📦 Batch size: {}", batch_size);
//         println!(
//             "💾 GPU Memory: {:.2} MB",
//             Self::calculate_gpu_memory(batch_size) as f64 / 1024.0 / 1024.0
//         );

//         GpuMesher {
//             device,
//             queue,
//             command_buffer_allocator,
//             vs_pipeline,
//             hm_pipeline,
//             planes_buffer,
//             stripes_buffer,
//             counts_buffer,
//             rects_buffer,
//             counters_buffer,
//             planes_staging,
//             counters_staging,
//             rects_staging,
//             vs_descriptor_set,
//             hm_descriptor_set,
//             batch_size,
//         }
//     }

//     fn calculate_gpu_memory(batch_size: usize) -> usize {
//         let planes = batch_size * 32 * 4;
//         let stripes = batch_size * 512 * 16;
//         let counts = batch_size * 32 * 4;
//         let rects = batch_size * 512 * 16;
//         let counters = batch_size * 4;
//         (planes + stripes + counts + rects + counters) * 2
//     }

//     pub fn get_data_stats(&self, actual_batch_size: usize, actual_rects: usize) -> DataStats {
//         let planes_bytes = actual_batch_size * 32 * 4;
//         let stripes_bytes = actual_batch_size * 512 * 16;
//         let counts_bytes = actual_batch_size * 32 * 4;
//         let rects_bytes = actual_rects * 16;
//         let counters_bytes = actual_batch_size * 4;

//         DataStats {
//             input_planes_bytes: planes_bytes,
//             stripes_buffer_bytes: stripes_bytes,
//             counts_buffer_bytes: counts_bytes,
//             rects_buffer_bytes: rects_bytes,
//             counters_buffer_bytes: counters_bytes,
//             total_gpu_memory_bytes: planes_bytes
//                 + stripes_bytes
//                 + counts_bytes
//                 + rects_bytes
//                 + counters_bytes,
//             transfer_to_gpu_bytes: planes_bytes + counters_bytes,
//             transfer_from_gpu_bytes: counters_bytes + rects_bytes,
//         }
//     }

//     pub fn process_batch(&self, planes: &[[u32; 32]]) -> BatchResult {
//         let total_start = Instant::now();
//         let batch_size = planes.len().min(self.batch_size);

//         if batch_size == 0 {
//             return BatchResult {
//                 results: vec![],
//                 total_rects: 0,
//                 total_rect_area: 0,
//                 gpu_dispatch_time_ms: 0.0,
//                 gpu_total_time_ms: 0.0,
//                 total_time_ms: 0.0,
//                 data_stats: DataStats::default(),
//             };
//         }

//         // Upload
//         {
//             let mut staging_write = self.planes_staging.write().unwrap();
//             for (i, plane) in planes.iter().take(batch_size).enumerate() {
//                 staging_write[i * 32..(i + 1) * 32].copy_from_slice(plane);
//             }
//         }

//         {
//             let mut counters_write = self.counters_staging.write().unwrap();
//             counters_write[..batch_size].fill(0);
//         }

//         // Command buffer
//         let mut builder = AutoCommandBufferBuilder::primary(
//             self.command_buffer_allocator.clone(),
//             self.queue.queue_family_index(),
//             CommandBufferUsage::OneTimeSubmit,
//         )
//         .unwrap();

//         builder
//             .copy_buffer(CopyBufferInfo::buffers(
//                 self.planes_staging
//                     .clone()
//                     .slice(0..(batch_size * 32) as u64),
//                 self.planes_buffer
//                     .clone()
//                     .slice(0..(batch_size * 32) as u64),
//             ))
//             .unwrap()
//             .copy_buffer(CopyBufferInfo::buffers(
//                 self.counters_staging.clone().slice(0..batch_size as u64),
//                 self.counters_buffer.clone().slice(0..batch_size as u64),
//             ))
//             .unwrap();

//         // Vertical Scan
//         builder
//             .bind_pipeline_compute(self.vs_pipeline.clone())
//             .unwrap()
//             .bind_descriptor_sets(
//                 PipelineBindPoint::Compute,
//                 self.vs_pipeline.layout().clone(),
//                 0,
//                 self.vs_descriptor_set.clone(),
//             )
//             .unwrap();

//         unsafe { builder.dispatch([batch_size as u32, 1, 1]) }.unwrap();

//         // Horizontal Merge
//         builder
//             .bind_pipeline_compute(self.hm_pipeline.clone())
//             .unwrap()
//             .bind_descriptor_sets(
//                 PipelineBindPoint::Compute,
//                 self.hm_pipeline.layout().clone(),
//                 0,
//                 self.hm_descriptor_set.clone(),
//             )
//             .unwrap();

//         unsafe { builder.dispatch([batch_size as u32, 1, 1]) }.unwrap();

//         // Copy back
//         builder
//             .copy_buffer(CopyBufferInfo::buffers(
//                 self.counters_buffer.clone().slice(0..batch_size as u64),
//                 self.counters_staging.clone().slice(0..batch_size as u64),
//             ))
//             .unwrap()
//             .copy_buffer(CopyBufferInfo::buffers(
//                 self.rects_buffer
//                     .clone()
//                     .slice(0..(batch_size * 512) as u64),
//                 self.rects_staging
//                     .clone()
//                     .slice(0..(batch_size * 512) as u64),
//             ))
//             .unwrap();

//         let command_buffer = builder.build().unwrap();

//         // Execute
//         let gpu_start = Instant::now();

//         let future = sync::now(self.device.clone())
//             .then_execute(self.queue.clone(), command_buffer)
//             .unwrap()
//             .then_signal_fence_and_flush()
//             .unwrap();

//         future.wait(None).unwrap();

//         let gpu_time = gpu_start.elapsed();

//         // Read results
//         let counters_guard = self.counters_staging.read().unwrap();
//         let rects_guard = self.rects_staging.read().unwrap();

//         let mut results = Vec::with_capacity(batch_size);
//         let mut total_rects = 0;
//         let mut total_rect_area: u64 = 0;

//         for i in 0..batch_size {
//             let count = (counters_guard[i] as usize).min(512);
//             total_rects += count;

//             let rect_start = i * 512;
//             let rects: Vec<Rect> = rects_guard[rect_start..rect_start + count]
//                 .iter()
//                 .copied()
//                 .collect();

//             for r in &rects {
//                 total_rect_area += (r[2] * r[3]) as u64;
//             }

//             results.push((count, rects));
//         }

//         let total_time = total_start.elapsed();
//         let data_stats = self.get_data_stats(batch_size, total_rects);

//         BatchResult {
//             results,
//             total_rects,
//             total_rect_area,
//             gpu_dispatch_time_ms: gpu_time.as_secs_f64() * 1000.0,
//             gpu_total_time_ms: gpu_time.as_secs_f64() * 1000.0,
//             total_time_ms: total_time.as_secs_f64() * 1000.0,
//             data_stats,
//         }
//     }

//     pub fn process_plane(&self, plane: &[u32; 32]) -> MeshResult {
//         let result = self.process_batch(&[*plane]);
//         let (rect_count, rects) = result.results.into_iter().next().unwrap_or((0, vec![]));

//         MeshResult {
//             rects,
//             rect_count,
//             gpu_time_ms: result.gpu_dispatch_time_ms,
//             total_time_ms: result.total_time_ms,
//         }
//     }

//     pub fn process_all(&self, planes: &[[u32; 32]]) -> (Vec<BatchResult>, f64, f64) {
//         let mut all_results = Vec::new();
//         let mut total_gpu_time = 0.0;

//         let start = Instant::now();

//         for chunk in planes.chunks(self.batch_size) {
//             let result = self.process_batch(chunk);
//             total_gpu_time += result.gpu_dispatch_time_ms;
//             all_results.push(result);
//         }

//         let total_time = start.elapsed().as_secs_f64() * 1000.0;

//         (all_results, total_gpu_time, total_time)
//     }

//     pub fn batch_size(&self) -> usize {
//         self.batch_size
//     }
// }

// impl Default for GpuMesher {
//     fn default() -> Self {
//         Self::new()
//     }
// }
