// world_pipeline.rs — World generation, chunk positions, CPU/GPU transfers, and pluggable meshing

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::sync::Arc;
use std::time::{Duration, Instant};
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
use crate::mesher::{MeshInput, Mesher, MesherContext};
use crate::shaders::{compute_count_voxels, compute_positions, compute_worldgen};
use crate::types::{ChunkGpuData, GpuWorldBuffers, QuadData, WorldDimensions, WorldGenParams};

#[derive(Clone, Copy, Debug)]
pub struct PipelineRunTimings {
    pub worldgen_time: Duration,
    pub positions_time: Duration,
    pub meshing_time: Duration,
    pub total_quads: u32,
    pub overflow: bool,
}

pub struct WorldPipeline {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    worldgen_pipeline: Arc<ComputePipeline>,
    positions_pipeline: Arc<ComputePipeline>,
    count_voxels_pipeline: Arc<ComputePipeline>,

    chunks_buffer: Subbuffer<[u32]>,
    output_quads_buffer: Subbuffer<[QuadData]>,
    chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    voxel_count_gpu: Subbuffer<[u32]>,
    voxel_count_readback: Subbuffer<[u32]>,

    max_chunks: usize,
    max_total_quads: usize,
}

impl WorldPipeline {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        max_chunks: usize,
        max_total_quads: usize,
    ) -> Self {
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let worldgen_pipeline = Self::create_pipeline(
            device.clone(),
            compute_worldgen::load(device.clone()).unwrap(),
        );
        let positions_pipeline = Self::create_pipeline(
            device.clone(),
            compute_positions::load(device.clone()).unwrap(),
        );
        let count_voxels_pipeline = Self::create_pipeline(
            device.clone(),
            compute_count_voxels::load(device.clone()).unwrap(),
        );

        let chunks_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::TRANSFER_SRC
                    | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (max_chunks * 1024) as u64,
        )
        .expect("Failed to allocate chunks_buffer");

        let output_quads_buffer: Subbuffer<[QuadData]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::VERTEX_BUFFER
                    | BufferUsage::TRANSFER_SRC
                    | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_total_quads as u64,
        )
        .expect("Failed to allocate output_quads_buffer");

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
        .expect("Failed to allocate chunk_positions_buffer");

        let voxel_count_gpu: Subbuffer<[u32]> = Buffer::new_slice(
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
            3,
        )
        .expect("Failed to allocate voxel_count_gpu");

        let voxel_count_readback: Subbuffer<[u32]> = Buffer::new_slice(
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
            3,
        )
        .expect("Failed to allocate voxel_count_readback");

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            worldgen_pipeline,
            positions_pipeline,
            count_voxels_pipeline,
            chunks_buffer,
            output_quads_buffer,
            chunk_positions_buffer,
            voxel_count_gpu,
            voxel_count_readback,
            max_chunks,
            max_total_quads,
        }
    }

    pub fn mesher_context(&self) -> MesherContext {
        MesherContext {
            device: self.device.clone(),
            queue: self.queue.clone(),
            memory_allocator: self.memory_allocator.clone(),
            command_buffer_allocator: self.command_buffer_allocator.clone(),
            descriptor_set_allocator: self.descriptor_set_allocator.clone(),
        }
    }

    pub fn max_total_quads(&self) -> usize {
        self.max_total_quads
    }

    pub fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    pub fn chunks_buffer(&self) -> &Subbuffer<[u32]> {
        &self.chunks_buffer
    }

    pub fn output_quads_buffer(&self) -> &Subbuffer<[QuadData]> {
        &self.output_quads_buffer
    }

    fn create_pipeline(
        device: Arc<Device>,
        shader: Arc<vulkano::shader::ShaderModule>,
    ) -> Arc<ComputePipeline> {
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        ComputePipeline::new(
            device,
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap()
    }

    /// Run procedural GPU worldgen into `chunks_buffer` and compute `chunk_positions_buffer`.
    pub fn generate_world_gpu(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
    ) -> (Duration, Duration) {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        // 1. Worldgen
        let gen_start = Instant::now();
        {
            let worldgen_ds = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                self.worldgen_pipeline.layout().set_layouts()[0].clone(),
                [WriteDescriptorSet::buffer(0, self.chunks_buffer.clone())],
                [],
            )
            .unwrap();

            let mut builder = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            builder
                .bind_pipeline_compute(self.worldgen_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.worldgen_pipeline.layout().clone(),
                    0,
                    worldgen_ds,
                )
                .unwrap()
                .push_constants(
                    self.worldgen_pipeline.layout().clone(),
                    0,
                    compute_worldgen::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                        seed: gen_params.seed,
                        surface_scale: gen_params.surface_scale,
                        cave_scale: gen_params.cave_scale,
                        cave_threshold: gen_params.cave_threshold,
                        surface_amplitude: gen_params.surface_amplitude,
                    },
                )
                .unwrap();

            unsafe {
                builder.dispatch([chunk_count as u32, 1, 1]).unwrap();
            }

            let cb = builder.build().unwrap();
            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }
        let worldgen_time = gen_start.elapsed();

        // 2. Chunk positions
        let positions_time = self.update_chunk_positions(dims);

        (worldgen_time, positions_time)
    }

    /// Compute `chunk_positions_buffer` on GPU for the given `dims`.
    pub fn update_chunk_positions(&self, dims: &WorldDimensions) -> Duration {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let pos_start = Instant::now();
        let positions_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.positions_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(
                0,
                self.chunk_positions_buffer.clone(),
            )],
            [],
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .bind_pipeline_compute(self.positions_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.positions_pipeline.layout().clone(),
                0,
                positions_ds,
            )
            .unwrap()
            .push_constants(
                self.positions_pipeline.layout().clone(),
                0,
                compute_positions::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    total_chunks: chunk_count as u32,
                },
            )
            .unwrap();

        unsafe {
            builder
                .dispatch([(chunk_count as u32 + 255) / 256, 1, 1])
                .unwrap();
        }

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        pos_start.elapsed()
    }

    /// Upload flat raw chunk columns (`dims.total_chunks() * 1024` u32s) to `chunks_buffer`
    /// and update `chunk_positions_buffer`.
    pub fn upload_raw_chunks(&self, raw_chunks: &[u32], dims: &WorldDimensions) {
        let chunk_count = dims.total_chunks();
        let u32_count = chunk_count * 1024;
        assert_eq!(raw_chunks.len(), u32_count);
        assert!(chunk_count <= self.max_chunks);

        let staging: Subbuffer<[u32]> = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            raw_chunks.iter().copied(),
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                staging,
                self.chunks_buffer.clone().slice(0..u32_count as u64),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        self.update_chunk_positions(dims);
    }

    /// Upload 3D `ChunkBinary` grid to GPU `chunks_buffer`.
    pub fn upload_cpu_chunks(&self, chunks: &[Vec<Vec<ChunkBinary>>], dims: &WorldDimensions) {
        let chunk_count = dims.total_chunks();
        let u32_count = chunk_count * 1024;
        assert!(chunk_count <= self.max_chunks);

        let chunks_staging: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            u32_count as u64,
        )
        .unwrap();

        {
            let mut staging = chunks_staging.write().unwrap();
            let staging_slice = &mut staging[..u32_count];
            staging_slice
                .par_chunks_mut(1024)
                .enumerate()
                .for_each(|(idx, dest)| {
                    let (cx, cy, cz) = dims.coords_from_index(idx);
                    dest.copy_from_slice(&chunks[cx][cy][cz].cubes);
                });
        }

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                chunks_staging,
                self.chunks_buffer.clone().slice(0..u32_count as u64),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();
    }

    /// Fill `output_quads_buffer` with an invalid sentinel pattern so stale data from
    /// previous runs can never masquerade as valid quads during verification.
    pub fn poison_output_quads(&self) {
        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .fill_buffer(
                self.output_quads_buffer.clone().reinterpret::<[u32]>(),
                0xFFFF_FFFFu32,
            )
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();
    }

    /// Run the pluggable `mesher` on the current GPU `chunks_buffer`.
    pub fn mesh_gpu_buffer(
        &self,
        dims: &WorldDimensions,
        mesher: &mut dyn Mesher,
    ) -> (GpuWorldBuffers, Duration, u32, bool) {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let input = MeshInput {
            chunks_buffer: self
                .chunks_buffer
                .clone()
                .slice(0..(chunk_count * 1024) as u64),
            dims: *dims,
            output_quads_buffer: self.output_quads_buffer.clone(),
            max_total_quads: self.max_total_quads,
        };

        let start = Instant::now();
        let output = mesher.mesh(&input);
        let mesh_time = start.elapsed();

        let overflow = (output.total_quads as usize) > self.max_total_quads;
        let clamped = (output.total_quads as usize).min(self.max_total_quads) as u32;

        let buffers = GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            chunks_buffer: self
                .chunks_buffer
                .clone()
                .slice(0..(chunk_count * 1024) as u64),
            sparse_page_table: None,
            face_ranges: None,
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        };

        (buffers, mesh_time, output.total_quads, overflow)
    }

    /// Full generate + mesh helper used by the interactive viewer.
    pub fn generate_and_mesh(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
        mesher: &mut dyn Mesher,
    ) -> (GpuWorldBuffers, PipelineRunTimings) {
        let chunk_count = dims.total_chunks();
        let (worldgen_time, positions_time) = self.generate_world_gpu(dims, gen_params);
        let (buffers, meshing_time, raw_quads, overflow) = self.mesh_gpu_buffer(dims, mesher);

        if overflow {
            println!(
                "   WARNING: OVERFLOW: {} quads > {} buffer. Clamped.",
                raw_quads, self.max_total_quads
            );
        }

        let total_time = worldgen_time + positions_time + meshing_time;
        println!("   ├─ Mesher:      {}", mesher.info().name);
        println!(
            "   ├─ Worldgen:    {:>6.2}ms ({:.2}M chunks/sec)",
            worldgen_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / worldgen_time.as_secs_f64().max(1e-9) / 1_000_000.0
        );
        println!(
            "   ├─ Meshing:     {:>6.2}ms ({:.2}M chunks/sec)",
            meshing_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / meshing_time.as_secs_f64().max(1e-9) / 1_000_000.0
        );
        println!(
            "   ├─ Quads:       {}{}",
            buffers.total_quads,
            if overflow {
                format!(" (clamped from {})", raw_quads)
            } else {
                String::new()
            }
        );
        println!(
            "   └─ Total:       {:>6.2}ms ({:.2}M chunks/sec)",
            total_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / total_time.as_secs_f64().max(1e-9) / 1_000_000.0
        );

        let timings = PipelineRunTimings {
            worldgen_time,
            positions_time,
            meshing_time,
            total_quads: buffers.total_quads,
            overflow,
        };

        (buffers, timings)
    }

    /// Upload CPU chunks and run mesher (used by CPU animations).
    pub fn mesh_from_cpu(
        &self,
        chunks: &[Vec<Vec<ChunkBinary>>],
        dims: &WorldDimensions,
        mesher: &mut dyn Mesher,
    ) -> (GpuWorldBuffers, Duration) {
        self.upload_cpu_chunks(chunks, dims);
        let (buffers, mesh_time, _raw, _overflow) = self.mesh_gpu_buffer(dims, mesher);
        (buffers, mesh_time)
    }

    /// Count exact `(solid_voxels, active_non_empty_chunks)` currently in `chunks_buffer` on GPU.
    pub fn count_scene_stats(&self, dims: &WorldDimensions) -> (u64, u32) {
        let chunk_count = dims.total_chunks();
        if chunk_count == 0 {
            return (0, 0);
        }
        assert!(chunk_count <= self.max_chunks);

        let ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.count_voxels_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(
                    0,
                    self.chunks_buffer
                        .clone()
                        .slice(0..(chunk_count * 1024) as u64),
                ),
                WriteDescriptorSet::buffer(1, self.voxel_count_gpu.clone()),
            ],
            [],
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .fill_buffer(self.voxel_count_gpu.clone(), 0u32)
            .unwrap()
            .bind_pipeline_compute(self.count_voxels_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.count_voxels_pipeline.layout().clone(),
                0,
                ds,
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32, 1, 1]).unwrap();
        }

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.voxel_count_gpu.clone(),
                self.voxel_count_readback.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let data = self.voxel_count_readback.read().unwrap();
        let solid_voxels = (data[0] as u64) | ((data[1] as u64) << 32);
        let active_chunks = data[2];
        (solid_voxels, active_chunks)
    }

    /// Count exact number of solid (filled) voxels currently in `chunks_buffer` on GPU.
    pub fn count_solid_voxels(&self, dims: &WorldDimensions) -> u64 {
        self.count_scene_stats(dims).0
    }

    /// Read back raw `u32` columns from GPU `chunks_buffer`.
    pub fn readback_raw_chunks(&self, dims: &WorldDimensions) -> Vec<u32> {
        let u32_count = dims.total_chunks() * 1024;
        let readback: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            u32_count as u64,
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.chunks_buffer.clone().slice(0..u32_count as u64),
                readback.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let data = readback.read().unwrap();
        data.to_vec()
    }

    /// Read back `ChunkBinary` 3D grid from GPU (used when activating CPU animations).
    pub fn readback_chunks(&self, dims: &WorldDimensions) -> Vec<Vec<Vec<ChunkBinary>>> {
        let raw = self.readback_raw_chunks(dims);
        let mut chunks = Vec::with_capacity(dims.size_x);
        for cx in 0..dims.size_x {
            let mut y_slices = Vec::with_capacity(dims.size_y);
            for cy in 0..dims.size_y {
                let mut z_row = Vec::with_capacity(dims.size_z);
                for cz in 0..dims.size_z {
                    let idx = dims.linear_index(cx, cy, cz);
                    let offset = idx * 1024;
                    let mut chunk = ChunkBinary::new();
                    chunk.cubes.copy_from_slice(&raw[offset..offset + 1024]);
                    z_row.push(chunk);
                }
                y_slices.push(z_row);
            }
            chunks.push(y_slices);
        }
        chunks
    }

    /// Read back emitted `QuadData` slice `[0..quad_count]` from GPU (used for verification).
    pub fn readback_quads(&self, quad_count: u32) -> Vec<QuadData> {
        let count = (quad_count as usize).min(self.max_total_quads);
        if count == 0 {
            return Vec::new();
        }

        let readback: Subbuffer<[QuadData]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            count as u64,
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.output_quads_buffer.clone().slice(0..count as u64),
                readback.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let data = readback.read().unwrap();
        data.to_vec()
    }
}
