// meshers/warp_greedy/mod.rs — Sparse-Compacted 1-Warp-Per-Face 4KB GPU Binary Greedy Mesher
//
// 3-stage single-submission indirect compute pipeline:
//   1. `classify.comp`  : 1 vectorized uvec4 sweep per chunk -> 0 (empty), 1 (partial), 2 (full solid)
//   2. `compact.comp`   : Drops ALL empty chunks & buried solid faces; directly emits 32x32 quads for
//                         solid faces bordering air/world bounds; compacts active (chunk, face) tasks
//                         into `active_tasks[]` and writes `DispatchIndirectCommand.x`.
//   3. `greedy.comp`    : Launched via `dispatch_indirect` — ZERO empty chunks ever occupy GPU slots!

use std::sync::Arc;
use vulkano::{
    Handle, VulkanObject,
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo, DispatchIndirectCommand,
        PrimaryAutoCommandBuffer,
    },
    descriptor_set::{DescriptorSet, WriteDescriptorSet},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::mesher::{
    ConstructibleMesher, MeshInput, MeshOutput, Mesher, MesherContext, MesherInfo,
};

mod classify_cs {
    vulkano_shaders::shader! {
        ty: "compute",
        vulkan_version: "1.1",
        spirv_version: "1.3",
        path: "src/meshers/warp_greedy/classify.comp",
    }
}

mod compact_cs {
    vulkano_shaders::shader! {
        ty: "compute",
        vulkan_version: "1.1",
        spirv_version: "1.3",
        path: "src/meshers/warp_greedy/compact.comp",
    }
}

mod greedy_cs {
    vulkano_shaders::shader! {
        ty: "compute",
        vulkan_version: "1.1",
        spirv_version: "1.3",
        path: "src/meshers/warp_greedy/greedy.comp",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CommandCacheKey {
    chunks_handle: u64,
    chunks_offset: u64,
    chunks_size: u64,
    output_handle: u64,
    output_offset: u64,
    output_size: u64,
    size_x: usize,
    size_y: usize,
    size_z: usize,
    max_total_quads: usize,
}

pub struct WarpGreedyMesher {
    ctx: MesherContext,
    classify_pipeline: Arc<ComputePipeline>,
    compact_pipeline: Arc<ComputePipeline>,
    greedy_pipeline: Arc<ComputePipeline>,

    chunk_state_buf: Subbuffer<[u32]>,
    active_tasks_buf: Subbuffer<[u32]>,
    indirect_buf: Subbuffer<[DispatchIndirectCommand]>,
    counter_gpu: Subbuffer<[u32]>,
    counter_readback: Subbuffer<[u32]>,

    cached_cb: Option<(CommandCacheKey, Arc<PrimaryAutoCommandBuffer>)>,
    max_chunks: usize,
    extra_bytes: u64,
}

impl WarpGreedyMesher {
    fn create_pipeline(
        ctx: &MesherContext,
        shader: Arc<vulkano::shader::ShaderModule>,
    ) -> Arc<ComputePipeline> {
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            ctx.device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(ctx.device.clone())
                .unwrap(),
        )
        .unwrap();
        ComputePipeline::new(
            ctx.device.clone(),
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap()
    }
}

impl ConstructibleMesher for WarpGreedyMesher {
    fn static_info() -> MesherInfo {
        MesherInfo {
            id: "warp_greedy",
            name: "WarpGreedy (GPU)",
            description: "Indirect stream-compacted 4KB 1-warp-per-face binary greedy mesher (0 empty-chunk GPU slots)",
        }
    }

    fn new(ctx: &MesherContext, max_chunks: usize, _max_total_quads: usize) -> Self {
        let classify_pipeline = Self::create_pipeline(
            ctx,
            classify_cs::load(ctx.device.clone()).expect("Failed to load warp_greedy classify"),
        );
        let compact_pipeline = Self::create_pipeline(
            ctx,
            compact_cs::load(ctx.device.clone()).expect("Failed to load warp_greedy compact"),
        );
        let greedy_pipeline = Self::create_pipeline(
            ctx,
            greedy_cs::load(ctx.device.clone()).expect("Failed to load warp_greedy greedy"),
        );

        let alloc_chunks = max_chunks.max(1);

        let chunk_state_buf: Subbuffer<[u32]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            alloc_chunks as u64,
        )
        .unwrap();

        let active_tasks_buf: Subbuffer<[u32]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (alloc_chunks * 6) as u64,
        )
        .unwrap();

        let indirect_buf: Subbuffer<[DispatchIndirectCommand]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::INDIRECT_BUFFER
                    | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        let counter_gpu: Subbuffer<[u32]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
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

        let counter_readback: Subbuffer<[u32]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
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

        let extra_bytes = (chunk_state_buf.size()
            + active_tasks_buf.size()
            + indirect_buf.size()
            + counter_gpu.size()
            + counter_readback.size()) as u64;

        Self {
            ctx: ctx.clone(),
            classify_pipeline,
            compact_pipeline,
            greedy_pipeline,
            chunk_state_buf,
            active_tasks_buf,
            indirect_buf,
            counter_gpu,
            counter_readback,
            cached_cb: None,
            max_chunks: alloc_chunks,
            extra_bytes,
        }
    }
}

impl Mesher for WarpGreedyMesher {
    fn info(&self) -> MesherInfo {
        Self::static_info()
    }

    fn extra_vram_bytes(&self) -> u64 {
        self.extra_bytes
    }

    fn mesh(&mut self, input: &MeshInput) -> MeshOutput {
        let chunk_count = input.dims.total_chunks();
        if chunk_count == 0 {
            return MeshOutput { total_quads: 0 };
        }
        assert!(
            chunk_count <= self.max_chunks,
            "chunk_count ({}) exceeds max_chunks ({})",
            chunk_count,
            self.max_chunks
        );

        let key = CommandCacheKey {
            chunks_handle: input.chunks_buffer.buffer().handle().as_raw(),
            chunks_offset: input.chunks_buffer.offset(),
            chunks_size: input.chunks_buffer.size(),
            output_handle: input.output_quads_buffer.buffer().handle().as_raw(),
            output_offset: input.output_quads_buffer.offset(),
            output_size: input.output_quads_buffer.size(),
            size_x: input.dims.size_x,
            size_y: input.dims.size_y,
            size_z: input.dims.size_z,
            max_total_quads: input.max_total_quads,
        };

        let cb = match &self.cached_cb {
            Some((k, cb)) if *k == key => cb.clone(),
            _ => {
                let classify_ds = DescriptorSet::new(
                    self.ctx.descriptor_set_allocator.clone(),
                    self.classify_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, input.chunks_buffer.clone()),
                        WriteDescriptorSet::buffer(1, self.chunk_state_buf.clone()),
                    ],
                    [],
                )
                .unwrap();

                let compact_ds = DescriptorSet::new(
                    self.ctx.descriptor_set_allocator.clone(),
                    self.compact_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.chunk_state_buf.clone()),
                        WriteDescriptorSet::buffer(1, self.active_tasks_buf.clone()),
                        WriteDescriptorSet::buffer(2, self.indirect_buf.clone()),
                        WriteDescriptorSet::buffer(3, input.output_quads_buffer.clone()),
                        WriteDescriptorSet::buffer(4, self.counter_gpu.clone()),
                    ],
                    [],
                )
                .unwrap();

                let greedy_ds = DescriptorSet::new(
                    self.ctx.descriptor_set_allocator.clone(),
                    self.greedy_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, input.chunks_buffer.clone()),
                        WriteDescriptorSet::buffer(1, input.output_quads_buffer.clone()),
                        WriteDescriptorSet::buffer(2, self.counter_gpu.clone()),
                        WriteDescriptorSet::buffer(3, self.active_tasks_buf.clone()),
                    ],
                    [],
                )
                .unwrap();

                let mut builder = AutoCommandBufferBuilder::primary(
                    self.ctx.command_buffer_allocator.clone(),
                    self.ctx.queue.queue_family_index(),
                    CommandBufferUsage::MultipleSubmit,
                )
                .unwrap();

                let max_quads_u32 = input.max_total_quads.min(u32::MAX as usize) as u32;

                // Reset counters & indirect dispatch args (x = 0, y = 1, z = 1)
                const INIT_INDIRECT: [DispatchIndirectCommand; 1] =
                    [DispatchIndirectCommand { x: 0, y: 1, z: 1 }];
                builder
                    .fill_buffer(self.counter_gpu.clone(), 0u32)
                    .unwrap()
                    .update_buffer(self.indirect_buf.clone(), &INIT_INDIRECT[..])
                    .unwrap();

                // Pass 1: Classify chunks (0 = empty, 1 = partial, 2 = full solid)
                builder
                    .bind_pipeline_compute(self.classify_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.classify_pipeline.layout().clone(),
                        0,
                        classify_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.classify_pipeline.layout().clone(),
                        0,
                        classify_cs::PushConstants {
                            chunk_count: chunk_count as u32,
                        },
                    )
                    .unwrap();

                unsafe {
                    builder
                        .dispatch([((chunk_count + 3) / 4) as u32, 1, 1])
                        .unwrap();
                }

                // Pass 2: Compact active (chunk, face) tasks & emit solid air-border 32x32 quads
                builder
                    .bind_pipeline_compute(self.compact_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.compact_pipeline.layout().clone(),
                        0,
                        compact_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.compact_pipeline.layout().clone(),
                        0,
                        compact_cs::PushConstants {
                            size_x: input.dims.size_x as u32,
                            size_y: input.dims.size_y as u32,
                            size_z: input.dims.size_z as u32,
                            max_total_quads: max_quads_u32,
                        },
                    )
                    .unwrap();

                unsafe {
                    builder
                        .dispatch([((chunk_count + 255) / 256) as u32, 1, 1])
                        .unwrap();
                }

                // Pass 3: Indirect greedy mesh — ONLY active non-empty, non-occluded faces!
                builder
                    .bind_pipeline_compute(self.greedy_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.greedy_pipeline.layout().clone(),
                        0,
                        greedy_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.greedy_pipeline.layout().clone(),
                        0,
                        greedy_cs::PushConstants {
                            size_x: input.dims.size_x as u32,
                            size_y: input.dims.size_y as u32,
                            size_z: input.dims.size_z as u32,
                            max_total_quads: max_quads_u32,
                        },
                    )
                    .unwrap();

                unsafe {
                    builder.dispatch_indirect(self.indirect_buf.clone()).unwrap();
                }

                builder
                    .copy_buffer(CopyBufferInfo::buffers(
                        self.counter_gpu.clone(),
                        self.counter_readback.clone(),
                    ))
                    .unwrap();

                let new_cb = builder.build().unwrap();
                self.cached_cb = Some((key, new_cb.clone()));
                new_cb
            }
        };

        let mut future = sync::now(self.ctx.device.clone())
            .then_execute(self.ctx.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();

        for _ in 0..1024u32 {
            if future.is_signaled().unwrap_or(false) {
                break;
            }
            for _ in 0..8u32 {
                std::hint::spin_loop();
            }
        }
        future.wait(None).unwrap();
        future.cleanup_finished();

        let total_quads = self.counter_readback.read().unwrap()[0];
        MeshOutput { total_quads }
    }
}
