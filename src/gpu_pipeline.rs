// gpu_pipeline.rs — Unified GPU pipeline: worldgen → meshing

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::sync::Arc;
use std::time::Instant;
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

use crate::shaders::{compute_mesh, compute_neighbors, compute_positions, compute_worldgen};
use crate::types::GpuWorldBuffers;
use crate::{
    chunk::ChunkBinary,
    gpu_world_gen::WorldGenParams,
    types::{ChunkGpuData, QuadData, WorldDimensions},
};

pub struct GpuPipeline {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    worldgen_pipeline: Arc<ComputePipeline>,
    neighbor_pipeline: Arc<ComputePipeline>,
    positions_pipeline: Arc<ComputePipeline>,
    mesh_pipeline: Arc<ComputePipeline>,

    chunks_buffer: Subbuffer<[u32]>,
    neighbors_buffer: Subbuffer<[u32]>,
    output_quads_buffer: Subbuffer<[QuadData]>,
    counter_buffer: Subbuffer<[u32]>,
    chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    counter_readback: Subbuffer<[u32]>,
    chunks_readback: Subbuffer<[u32]>,

    max_chunks: usize,
    max_total_quads: usize,
}

impl GpuPipeline {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        max_chunks: usize,
    ) -> Self {
        // ~1500 quads/chunk average, ×2 safety margin
        let max_total_quads = max_chunks * 3000;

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
        let neighbor_pipeline = Self::create_pipeline(
            device.clone(),
            compute_neighbors::load(device.clone()).unwrap(),
        );
        let positions_pipeline = Self::create_pipeline(
            device.clone(),
            compute_positions::load(device.clone()).unwrap(),
        );
        let mesh_pipeline =
            Self::create_pipeline(device.clone(), compute_mesh::load(device.clone()).unwrap());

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

        let chunks_readback = Buffer::new_slice(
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
            (max_chunks * 1024) as u64,
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            worldgen_pipeline,
            neighbor_pipeline,
            positions_pipeline,
            mesh_pipeline,
            chunks_buffer,
            neighbors_buffer,
            output_quads_buffer,
            counter_buffer,
            chunk_positions_buffer,
            counter_readback,
            chunks_readback,
            max_chunks,
            max_total_quads,
        }
    }

    /// Expose max_total_quads for memory reporting
    pub fn max_total_quads(&self) -> usize {
        self.max_total_quads
    }

    /// Expose max_chunks for memory reporting
    pub fn max_chunks(&self) -> usize {
        self.max_chunks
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

    pub fn generate_and_mesh(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
    ) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let total_start = Instant::now();

        // Stage 1: World generation
        let gen_start = Instant::now();

        let worldgen_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.worldgen_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(0, self.chunks_buffer.clone())],
            [],
        )
        .unwrap();

        {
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

        let gen_time = gen_start.elapsed();

        // Stage 2: Neighbors + Positions + Meshing
        let mesh_start = Instant::now();

        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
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
            [0u32],
        )
        .unwrap();

        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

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

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        {
            let mut builder = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            builder
                .copy_buffer(CopyBufferInfo::buffers(
                    counter_staging,
                    self.counter_buffer.clone(),
                ))
                .unwrap();

            builder
                .bind_pipeline_compute(self.neighbor_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.neighbor_pipeline.layout().clone(),
                    0,
                    neighbor_ds,
                )
                .unwrap()
                .push_constants(
                    self.neighbor_pipeline.layout().clone(),
                    0,
                    compute_neighbors::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                    },
                )
                .unwrap();

            unsafe {
                builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
            }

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

            builder
                .bind_pipeline_compute(self.mesh_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.mesh_pipeline.layout().clone(),
                    0,
                    mesh_ds,
                )
                .unwrap()
                .push_constants(
                    self.mesh_pipeline.layout().clone(),
                    0,
                    compute_mesh::PushConstants {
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

            let cb = builder.build().unwrap();
            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }

        let mesh_time = mesh_start.elapsed();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };

        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        if total_quads as usize > self.max_total_quads {
            println!(
                "   ⚠️  OVERFLOW: {} quads > {} buffer. Clamped.",
                total_quads, self.max_total_quads
            );
        }

        let total_time = total_start.elapsed();

        println!(
            "   ├─ Worldgen:    {:>6.2}ms ({:.1}M chunks/sec)",
            gen_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / gen_time.as_secs_f64() / 1_000_000.0
        );
        println!(
            "   ├─ Meshing:     {:>6.2}ms ({:.1}M chunks/sec)",
            mesh_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / mesh_time.as_secs_f64() / 1_000_000.0
        );
        println!(
            "   ├─ Quads:       {}{}",
            clamped,
            if total_quads as usize > self.max_total_quads {
                format!(" (clamped from {})", total_quads)
            } else {
                String::new()
            }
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
            chunks_buffer: self
                .chunks_buffer
                .clone()
                .slice(0..(chunk_count * 1024) as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    pub fn readback_chunks(&self, dims: &WorldDimensions) -> Vec<Vec<Vec<ChunkBinary>>> {
        let chunk_count = dims.total_chunks();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.chunks_buffer
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
                self.chunks_readback
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let data = self.chunks_readback.read().unwrap();

        let mut chunks = Vec::with_capacity(dims.size_x);
        for cx in 0..dims.size_x {
            let mut y_slices = Vec::with_capacity(dims.size_y);
            for cy in 0..dims.size_y {
                let mut z_row = Vec::with_capacity(dims.size_z);
                for cz in 0..dims.size_z {
                    let idx = dims.linear_index(cx, cy, cz);
                    let offset = idx * 1024;
                    let mut chunk = ChunkBinary::new();
                    chunk.cubes.copy_from_slice(&data[offset..offset + 1024]);
                    z_row.push(chunk);
                }
                y_slices.push(z_row);
            }
            chunks.push(y_slices);
        }

        chunks
    }

    pub fn mesh_from_cpu(
        &self,
        chunks: &[Vec<Vec<ChunkBinary>>],
        dims: &WorldDimensions,
    ) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let start = Instant::now();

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
            (chunk_count * 1024) as u64,
        )
        .unwrap();

        {
            let mut staging = chunks_staging.write().unwrap();
            let staging_slice = &mut staging[..chunk_count * 1024];
            staging_slice
                .par_chunks_mut(1024)
                .enumerate()
                .for_each(|(idx, dest)| {
                    let (cx, cy, cz) = dims.coords_from_index(idx);
                    dest.copy_from_slice(&chunks[cx][cy][cz].cubes);
                });
        }

        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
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
            [0u32],
        )
        .unwrap();

        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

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

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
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
            .copy_buffer(CopyBufferInfo::buffers(
                chunks_staging.slice(0..(chunk_count * 1024) as u64),
                self.chunks_buffer
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                counter_staging,
                self.counter_buffer.clone(),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.neighbor_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_ds,
            )
            .unwrap()
            .push_constants(
                self.neighbor_pipeline.layout().clone(),
                0,
                compute_neighbors::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                },
            )
            .unwrap();
        unsafe {
            builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
        }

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

        builder
            .bind_pipeline_compute(self.mesh_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_ds,
            )
            .unwrap()
            .push_constants(
                self.mesh_pipeline.layout().clone(),
                0,
                compute_mesh::PushConstants {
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

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };
        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        let elapsed = start.elapsed();
        println!(
            "   ⚡ GPU mesh (from CPU): {:>6.2}ms | {} quads",
            elapsed.as_secs_f64() * 1000.0,
            clamped
        );

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            chunks_buffer: self
                .chunks_buffer
                .clone()
                .slice(0..(chunk_count * 1024) as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    pub fn mesh_from_gpu_buffer(&self, dims: &WorldDimensions) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();

        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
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
            [0u32],
        )
        .unwrap();

        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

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

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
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
            .copy_buffer(CopyBufferInfo::buffers(
                counter_staging,
                self.counter_buffer.clone(),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.neighbor_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_ds,
            )
            .unwrap()
            .push_constants(
                self.neighbor_pipeline.layout().clone(),
                0,
                compute_neighbors::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                },
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
        }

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

        builder
            .bind_pipeline_compute(self.mesh_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_ds,
            )
            .unwrap()
            .push_constants(
                self.mesh_pipeline.layout().clone(),
                0,
                compute_mesh::PushConstants {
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

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };
        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            chunks_buffer: self
                .chunks_buffer
                .clone()
                .slice(0..(chunk_count * 1024) as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    pub fn chunks_buffer(&self) -> &Subbuffer<[u32]> {
        &self.chunks_buffer
    }
}
