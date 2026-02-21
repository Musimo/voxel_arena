// animations/city_growth_animation.rs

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

use crate::shaders::compute_city;
use crate::types::WorldDimensions;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSeed {
    x: f32,
    z: f32,
    max_height: f32,
    width: f32,
    style: f32,
    growth_start: f32,
    road_target: f32,
    _pad: f32,
}

pub struct CityGrowthAnimation {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pipeline: Arc<ComputePipeline>,

    seeds: Vec<GpuSeed>,
    seed_buffer: Subbuffer<[GpuSeed]>,

    next_seed_time: f32,
    seed_interval: f32,
    max_seeds: usize,
    world_size_xz: f32,
    growth_speed: f32,
    road_width: f32,
    rng_state: u32,
}

impl CityGrowthAnimation {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        world_size_xz: usize,
    ) -> Self {
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let shader = compute_city::load(device.clone()).unwrap();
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

        let max_seeds = 512;

        let seed_buffer: Subbuffer<[GpuSeed]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_seeds as u64,
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            pipeline,
            seeds: Vec::new(),
            seed_buffer,
            next_seed_time: 0.0,
            seed_interval: 0.3,
            max_seeds,
            world_size_xz: (world_size_xz * 32) as f32,
            growth_speed: 15.0,
            road_width: 2.0,
            rng_state: 12345,
        }
    }

    fn rng_next(&mut self) -> u32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 17;
        self.rng_state ^= self.rng_state << 5;
        self.rng_state = self.rng_state.wrapping_mul(0x45d9f3b);
        self.rng_state
    }

    fn rng_float(&mut self) -> f32 {
        (self.rng_next() & 0xFFFF) as f32 / 65535.0
    }

    fn find_nearest_seed(&self, x: f32, z: f32, exclude: usize) -> usize {
        let mut best_idx = 0;
        let mut best_dist = f32::MAX;
        for (i, s) in self.seeds.iter().enumerate() {
            if i == exclude {
                continue;
            }
            let dx = s.x - x;
            let dz = s.z - z;
            let dist = dx * dx + dz * dz;
            if dist < best_dist {
                best_dist = dist;
                best_idx = i;
            }
        }
        best_idx
    }

    fn spawn_seed(&mut self, time: f32) {
        if self.seeds.len() >= self.max_seeds {
            return;
        }

        let margin = 20.0;
        let x = margin + self.rng_float() * (self.world_size_xz - margin * 2.0);
        let z = margin + self.rng_float() * (self.world_size_xz - margin * 2.0);

        let min_dist = 15.0;
        for s in &self.seeds {
            let dx = s.x - x;
            let dz = s.z - z;
            if dx * dx + dz * dz < min_dist * min_dist {
                return;
            }
        }

        let style_roll = self.rng_float();
        let (style, max_height, width) = if style_roll < 0.4 {
            (
                0.0,
                4.0 + self.rng_float() * 6.0,
                3.0 + self.rng_float() * 3.0,
            )
        } else if style_roll < 0.7 {
            (
                1.0,
                15.0 + self.rng_float() * 25.0,
                3.0 + self.rng_float() * 2.0,
            )
        } else if style_roll < 0.9 {
            (
                2.0,
                30.0 + self.rng_float() * 50.0,
                5.0 + self.rng_float() * 4.0,
            )
        } else {
            (
                3.0,
                10.0 + self.rng_float() * 20.0,
                6.0 + self.rng_float() * 6.0,
            )
        };

        let current_idx = self.seeds.len();
        let road_target = if current_idx > 0 {
            self.find_nearest_seed(x, z, current_idx) as f32
        } else {
            0.0
        };

        self.seeds.push(GpuSeed {
            x,
            z,
            max_height,
            width,
            style,
            growth_start: time,
            road_target,
            _pad: 0.0,
        });
    }

    fn upload_seeds(&self) {
        if self.seeds.is_empty() {
            return;
        }

        let staging: Subbuffer<[GpuSeed]> = Buffer::from_iter(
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
            self.seeds.iter().copied(),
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
                staging.slice(0..self.seeds.len() as u64),
                self.seed_buffer.clone().slice(0..self.seeds.len() as u64),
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

    pub fn update_gpu(
        &mut self,
        chunks_buffer: &Subbuffer<[u32]>,
        dims: &WorldDimensions,
        time: f32,
    ) -> bool {
        let mut spawned = false;
        while time >= self.next_seed_time && self.seeds.len() < self.max_seeds {
            self.spawn_seed(self.next_seed_time);
            self.next_seed_time += self.seed_interval;
            spawned = true;
            self.seed_interval = (self.seed_interval * 0.995).max(0.05);
        }

        if self.seeds.is_empty() {
            return false;
        }

        if spawned {
            self.upload_seeds();
        }

        let chunk_count = dims.total_chunks();

        let ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.seed_buffer.clone()),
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
                compute_city::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    seed_count: self.seeds.len() as u32,
                    time,
                    growth_speed: self.growth_speed,
                    world_seed: 42,
                    road_width: self.road_width,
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

        true
    }
}
