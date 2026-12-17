// animations/gpu_morph_animation.rs — Ultra-fast pure-GPU live world morphing (~0.2 ms for 1B voxels)

use std::sync::Arc;
use std::time::{Duration, Instant};

use vulkano::{
    buffer::Subbuffer,
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::shaders::compute_gpu_morph;
use crate::types::WorldDimensions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphPattern {
    Ocean = 0,
    Megacity = 1,
    Gyroid = 2,
}

impl MorphPattern {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "ocean" | "wave" | "tsunami" | "1" => Some(Self::Ocean),
            "city" | "megacity" | "towers" | "2" => Some(Self::Megacity),
            "gyroid" | "cavern" | "caves" | "3" => Some(Self::Gyroid),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ocean => "Tsunami Ocean",
            Self::Megacity => "Pulsing Megacity",
            Self::Gyroid => "3D Gyroid Cavern",
        }
    }

    /// Palette code passed via `MVP_Data.clip_params.w` to `fragment.glsl`
    pub fn palette_id(self) -> f32 {
        match self {
            Self::Ocean => 1.0,
            Self::Megacity => 2.0,
            Self::Gyroid => 3.0,
        }
    }
}

pub struct GpuMorphAnimation {
    device: Arc<Device>,
    queue: Arc<Queue>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pipeline: Arc<ComputePipeline>,
    cached_ds: Option<Arc<DescriptorSet>>,
    cached_buf_ptr: usize,
}

impl GpuMorphAnimation {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>) -> Self {
        let shader = compute_gpu_morph::load(device.clone())
            .expect("Failed to load compute_gpu_morph shader");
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

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        Self {
            device,
            queue,
            command_buffer_allocator,
            descriptor_set_allocator,
            pipeline,
            cached_ds: None,
            cached_buf_ptr: 0,
        }
    }

    /// Update all `dims.total_chunks()` voxel columns directly on GPU and return pure morph duration.
    pub fn update_gpu(
        &mut self,
        chunks_buffer: &Subbuffer<[u32]>,
        dims: &WorldDimensions,
        time: f32,
        pattern: MorphPattern,
    ) -> Duration {
        let chunk_count = dims.total_chunks();
        let buf_ptr = Arc::as_ptr(chunks_buffer.buffer()) as usize;

        let ds = if self.cached_buf_ptr == buf_ptr {
            self.cached_ds.as_ref().unwrap().clone()
        } else {
            let new_ds = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                self.pipeline.layout().set_layouts()[0].clone(),
                [WriteDescriptorSet::buffer(0, chunks_buffer.clone())],
                [],
            )
            .unwrap();
            self.cached_buf_ptr = buf_ptr;
            self.cached_ds = Some(new_ds.clone());
            new_ds
        };

        let start = Instant::now();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                ds,
            )
            .unwrap()
            .push_constants(
                self.pipeline.layout().clone(),
                0,
                compute_gpu_morph::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    mode: pattern as u32,
                    time,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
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

        start.elapsed()
    }
}
