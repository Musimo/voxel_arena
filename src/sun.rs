// sun.rs — Sun + Shadow Map, single cascade, camera-following, stable

use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, RenderPassBeginInfo, SubpassBeginInfo,
        SubpassContents, allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    format::Format,
    image::{
        Image, ImageCreateInfo, ImageType, ImageUsage,
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode},
        view::ImageView,
    },
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            depth_stencil::{DepthState, DepthStencilState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::{CullMode, DepthBiasState, FrontFace, RasterizationState},
            vertex_input::{Vertex, VertexDefinition},
            viewport::{Viewport, ViewportState},
        },
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass, Subpass},
    sync::GpuFuture,
};

use crate::shaders::shadow_vs;
use crate::types::{GpuWorldBuffers, QuadData, QuadVertex};

const SHADOW_MAP_SIZE: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SunGpuData {
    pub light_space_matrix: [[f32; 4]; 4],
    pub sun_direction: [f32; 4],
    pub sun_color: [f32; 4],
    pub shadow_map_size: f32,
    pub shadow_bias: f32,
    pub shadow_strength: f32,
    pub sun_intensity: f32,
}

pub struct Sun {
    pub azimuth: f32,
    pub elevation: f32,
    pub speed: f32,
    pub paused: bool,
    pub speed_multiplier: f32,
    pub shadow_strength: f32,
    pub shadow_bias: f32,
    pub shadow_radius: f32,
}

impl Sun {
    pub fn new() -> Self {
        Self {
            azimuth: 0.0,
            elevation: std::f32::consts::FRAC_PI_4,
            speed: 0.05,
            paused: false,
            speed_multiplier: 1.0,
            shadow_strength: 1.0,
            shadow_bias: 0.001,
            shadow_radius: 300.0,
        }
    }

    pub fn update(&mut self, delta: f32) {
        if !self.paused {
            self.azimuth += self.speed * self.speed_multiplier * delta;
            self.azimuth %= std::f32::consts::TAU;
        }
    }

    pub fn direction(&self) -> Vec3 {
        Vec3::new(
            self.azimuth.cos() * self.elevation.cos(),
            self.elevation.sin(),
            self.azimuth.sin() * self.elevation.cos(),
        )
        .normalize()
    }

    pub fn light_space_matrix(&self, camera_pos: Vec3) -> Mat4 {
        let sun_dir = self.direction();
        let radius = self.shadow_radius;

        // Шаг 1: Вычисляем view матрицу солнца БЕЗ привязки к позиции
        // Направление солнца фиксировано, меняется только "где мы смотрим"
        let up = if sun_dir.y.abs() > 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };

        // Позиция солнечной камеры — далеко по направлению солнца от камеры
        let light_pos = camera_pos + sun_dir * radius * 2.0;
        let view = Mat4::look_at_rh(light_pos, camera_pos, up);

        let ortho = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.1, radius * 4.0);

        let mut m = ortho * view;

        // Шаг 2: Texel snapping — КРИТИЧНО для устранения мерцания
        // Привязываем translation к сетке текселей shadow map
        let sm = SHADOW_MAP_SIZE as f32;
        let texel_world_size = (radius * 2.0) / sm;

        // Проецируем начало координат в light space
        let origin = m * Vec4::new(0.0, 0.0, 0.0, 1.0);

        // Переводим в текстурные координаты (0..shadow_map_size)
        let texel_x = origin.x / origin.w * sm * 0.5;
        let texel_y = origin.y / origin.w * sm * 0.5;

        // Вычисляем дробную часть — это то что нужно убрать
        let fract_x = texel_x - texel_x.floor();
        let fract_y = texel_y - texel_y.floor();

        // Компенсируем в NDC space
        m.w_axis.x -= fract_x * 2.0 / sm;
        m.w_axis.y -= fract_y * 2.0 / sm;

        m
    }

    pub fn gpu_data(&self, camera_pos: Vec3) -> SunGpuData {
        let dir = self.direction();
        let lsm = self.light_space_matrix(camera_pos);

        SunGpuData {
            light_space_matrix: lsm.to_cols_array_2d(),
            sun_direction: [dir.x, dir.y, dir.z, 0.0],
            sun_color: [1.0, 0.95, 0.85, 1.0],
            shadow_map_size: SHADOW_MAP_SIZE as f32,
            shadow_bias: self.shadow_bias,
            shadow_strength: self.shadow_strength,
            sun_intensity: self.elevation.sin().max(0.05),
        }
    }
}

pub struct ShadowMapSystem {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    render_pass: Arc<RenderPass>,
    pipeline: Arc<GraphicsPipeline>,
    framebuffer: Arc<Framebuffer>,

    pub shadow_image_view: Arc<ImageView>,
    pub sampler: Arc<Sampler>,
}

impl ShadowMapSystem {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
    ) -> Self {
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let render_pass = vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                depth: {
                    format: Format::D32_SFLOAT,
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                }
            },
            pass: {
                color: [],
                depth_stencil: {depth}
            }
        )
        .unwrap();

        let shadow_image = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .unwrap();

        let shadow_image_view = ImageView::new_default(shadow_image).unwrap();

        let framebuffer = Framebuffer::new(
            render_pass.clone(),
            FramebufferCreateInfo {
                attachments: vec![shadow_image_view.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToBorder; 3],
                border_color: vulkano::image::sampler::BorderColor::FloatOpaqueWhite,
                ..Default::default()
            },
        )
        .unwrap();

        let pipeline = Self::create_pipeline(device.clone(), render_pass.clone());

        println!(
            "🌑 Shadow map: {}×{} radius={:.0} ({:.1} MB, {:.2} blocks/texel)",
            SHADOW_MAP_SIZE,
            SHADOW_MAP_SIZE,
            300.0,
            (SHADOW_MAP_SIZE as f64 * SHADOW_MAP_SIZE as f64 * 4.0) / (1024.0 * 1024.0),
            300.0 * 2.0 / SHADOW_MAP_SIZE as f64
        );

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            render_pass,
            pipeline,
            framebuffer,
            shadow_image_view,
            sampler,
        }
    }

    fn create_pipeline(device: Arc<Device>, render_pass: Arc<RenderPass>) -> Arc<GraphicsPipeline> {
        let vs = shadow_vs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

        let vertex_input_state = [QuadVertex::per_vertex(), QuadData::per_instance()]
            .definition(&vs)
            .unwrap();

        let stages = [PipelineShaderStageCreateInfo::new(vs)];

        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();

        let subpass = Subpass::from(render_pass, 0).unwrap();

        GraphicsPipeline::new(
            device,
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(vertex_input_state),
                input_assembly_state: Some(InputAssemblyState::default()),
                viewport_state: Some(ViewportState::default()),
                rasterization_state: Some(RasterizationState {
                    cull_mode: CullMode::None,
                    front_face: FrontFace::CounterClockwise,
                    depth_bias: Some(DepthBiasState {
                        constant_factor: 2.0,
                        clamp: 0.0,
                        slope_factor: 2.0,
                    }),
                    ..Default::default()
                }),
                depth_stencil_state: Some(DepthStencilState {
                    depth: Some(DepthState::simple()),
                    ..Default::default()
                }),
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: None,
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(layout)
            },
        )
        .unwrap()
    }

    pub fn render_shadow_map(
        &self,
        before_future: Box<dyn GpuFuture>,
        world_buffers: &GpuWorldBuffers,
        sun_data: &SunGpuData,
        static_vertex_buffer: Subbuffer<[QuadVertex]>,
        static_index_buffer: Subbuffer<[u16]>,
    ) -> Box<dyn GpuFuture> {
        let light_mvp = shadow_vs::LightMVP {
            light_space_matrix: sun_data.light_space_matrix,
        };

        let light_mvp_buffer: Subbuffer<shadow_vs::LightMVP> = Buffer::from_data(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            light_mvp,
        )
        .unwrap();

        let layout = self.pipeline.layout().set_layouts().first().unwrap();
        let descriptor_set = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            layout.clone(),
            [
                WriteDescriptorSet::buffer(0, light_mvp_buffer),
                WriteDescriptorSet::buffer(1, world_buffers.chunk_positions_buffer.clone()),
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
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![Some(1.0f32.into())],
                    ..RenderPassBeginInfo::framebuffer(self.framebuffer.clone())
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .bind_pipeline_graphics(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                self.pipeline.layout().clone(),
                0,
                descriptor_set,
            )
            .unwrap()
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, 0.0],
                    extent: [SHADOW_MAP_SIZE as f32, SHADOW_MAP_SIZE as f32],
                    depth_range: 0.0..=1.0,
                }]
                .into_iter()
                .collect(),
            )
            .unwrap()
            .bind_vertex_buffers(0, static_vertex_buffer)
            .unwrap()
            .bind_vertex_buffers(1, world_buffers.quad_buffer.clone())
            .unwrap()
            .bind_index_buffer(static_index_buffer)
            .unwrap();

        let draw_quads = world_buffers
            .total_quads
            .min(world_buffers.quad_buffer.len() as u32);

        unsafe {
            builder.draw_indexed(6, draw_quads, 0, 0, 0).unwrap();
        }

        builder.end_render_pass(Default::default()).unwrap();
        let command_buffer = builder.build().unwrap();

        before_future
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed()
    }
}
