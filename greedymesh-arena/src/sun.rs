use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, RenderPassBeginInfo, SubpassBeginInfo,
        SubpassContents, allocator::StandardCommandBufferAllocator,
        auto::PrimaryAutoCommandBuffer,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
        layout::DescriptorSetLayout,
    },
    device::{Device, Queue},
    format::Format,
    image::{
        Image, ImageAspects, ImageCreateInfo, ImageSubresourceRange, ImageType, ImageUsage,
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode},
        view::{ImageView, ImageViewCreateInfo, ImageViewType},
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

use crate::shaders::{blur_frag, blur_vert, shadow_fs, shadow_vs};
use crate::types::{GpuWorldBuffers, QuadData, QuadVertex};

pub const SHADOW_MAP_SIZE: u32 = 2048;
pub const NUM_CASCADES: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SunGpuData {
    pub light_space_matrices: [[[f32; 4]; 4]; 3],
    pub sun_direction: [f32; 4],
    pub sun_color: [f32; 4],
    pub cascade_splits: [f32; 4],
    pub shadow_map_size: f32,
    pub shadow_bias: f32,
    pub shadow_strength: f32,
    pub sun_intensity: f32,
    pub extra_body: [f32; 4],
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

    // CSM stabilization cache
    cached_data: Option<SunGpuData>,
    last_cam_pos: Vec3,
    last_cam_forward: Vec3,
    last_azimuth: f32,
    last_elevation: f32,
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
            cached_data: None,
            last_cam_pos: Vec3::ZERO,
            last_cam_forward: Vec3::Z,
            last_azimuth: 0.0,
            last_elevation: std::f32::consts::FRAC_PI_4,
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

    pub fn gpu_data(&mut self, camera_pos: Vec3, camera_forward: Vec3, aspect: f32) -> SunGpuData {
        let pos_delta = (camera_pos - self.last_cam_pos).length();
        let dir_changed = 1.0 - camera_forward.dot(self.last_cam_forward).clamp(-1.0, 1.0) > 0.0002;
        let sun_moved = (self.azimuth - self.last_azimuth).abs() > 0.001
            || (self.elevation - self.last_elevation).abs() > 0.001;
        let recompute = pos_delta > 5.0 || dir_changed || sun_moved
            || self.cached_data.is_none();

        if !recompute {
            if let Some(ref cached) = self.cached_data {
                let mut data = *cached;
                data.sun_direction = [self.direction().x, self.direction().y, self.direction().z, 0.0];
                data.sun_intensity = self.elevation.sin().max(0.05);
                data.shadow_bias = self.shadow_bias;
                data.shadow_strength = self.shadow_strength;
                return data;
            }
        }

        self.last_cam_pos = camera_pos;
        self.last_cam_forward = camera_forward;
        self.last_azimuth = self.azimuth;
        self.last_elevation = self.elevation;

        let sun_dir = self.direction();
        let near: f32 = 0.1;
        let far: f32 = 10000.0;
        let fov = std::f32::consts::FRAC_PI_2;
        let num = NUM_CASCADES as usize;
        let lambda: f32 = 0.9;

        let mut splits = [0.0f32; 4];
        for i in 0..num {
            let frac = (i + 1) as f32 / num as f32;
            let log_split: f32 = near * (far / near).powf(frac);
            let uniform_split: f32 = near + (far - near) * frac;
            splits[i] = lambda * log_split + (1.0 - lambda) * uniform_split;
        }
        splits[3] = far;

        let sm = SHADOW_MAP_SIZE as f32;

        let up = if sun_dir.y.abs() > 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };

        let tan_hf = (fov * 0.5).tan();

        let fwd = camera_forward.normalize();
        let right = if fwd.y.abs() > 0.99 {
            Vec3::X
        } else {
            fwd.cross(Vec3::Y).normalize()
        };
        let up_v = right.cross(fwd);

        let mut matrices = [Mat4::IDENTITY; 3];
        let mut prev_split = near;

        for i in 0..num {
            let split = splits[i];

            let yn = tan_hf * prev_split;
            let xn = yn * aspect;
            let yf = tan_hf * split;
            let xf = yf * aspect;

            let corners_ws = [
                camera_pos + right * (-xn) + up_v * (-yn) + fwd * prev_split,
                camera_pos + right * ( xn) + up_v * (-yn) + fwd * prev_split,
                camera_pos + right * (-xn) + up_v * ( yn) + fwd * prev_split,
                camera_pos + right * ( xn) + up_v * ( yn) + fwd * prev_split,
                camera_pos + right * (-xf) + up_v * (-yf) + fwd * split,
                camera_pos + right * ( xf) + up_v * (-yf) + fwd * split,
                camera_pos + right * (-xf) + up_v * ( yf) + fwd * split,
                camera_pos + right * ( xf) + up_v * ( yf) + fwd * split,
            ];

            let center = corners_ws.iter().sum::<Vec3>() / 8.0;

            // Bounding sphere radius — rotation-invariant, устраняет swimming
            let radius = corners_ws.iter()
                .map(|c| (*c - center).length())
                .fold(0.0f32, f32::max);

            let light_dist = (split * 2.0).max(self.shadow_radius * 2.0);
            let light_pos = center + sun_dir * light_dist;
            let light_view = Mat4::look_at_rh(light_pos, center, up);

            // Project center into light space for centering
            let ls_center = light_view * Vec4::new(center.x, center.y, center.z, 1.0);

            // Z-range still from actual corners (depth precision)
            let mut min_ls_z = f32::MAX;
            let mut max_ls_z = f32::MIN;
            for cw in &corners_ws {
                let lz = (light_view * Vec4::new(cw.x, cw.y, cw.z, 1.0)).z;
                min_ls_z = min_ls_z.min(lz);
                max_ls_z = max_ls_z.max(lz);
            }

            let border = 10.0;
            let near_ls = ((-max_ls_z) - border).max(0.1);
            let far_ls = ((-min_ls_z) + border).max(near_ls + 1.0);

            let hs = radius + border;

            let mut ortho = Mat4::orthographic_rh(
                ls_center.x - hs, ls_center.x + hs,
                ls_center.y - hs, ls_center.y + hs,
                near_ls, far_ls,
            );

            let light_mvp = ortho * light_view;
            let origin = light_mvp * Vec4::new(0.0, 0.0, 0.0, 1.0);
            let texel_x = origin.x / origin.w * sm * 0.5;
            let texel_y = origin.y / origin.w * sm * 0.5;
            let fract_x = texel_x - texel_x.floor();
            let fract_y = texel_y - texel_y.floor();
            ortho.w_axis.x -= fract_x * 2.0 / sm;
            ortho.w_axis.y -= fract_y * 2.0 / sm;

            matrices[i] = ortho * light_view;
            prev_split = split;
        }

        let data = SunGpuData {
            light_space_matrices: std::array::from_fn(|i| matrices[i].to_cols_array_2d()),
            sun_direction: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            sun_color: [1.0, 0.95, 0.85, 1.0],
            cascade_splits: splits,
            shadow_map_size: sm,
            shadow_bias: self.shadow_bias,
            shadow_strength: self.shadow_strength,
            sun_intensity: self.elevation.sin().max(0.05),
            extra_body: [0.0; 4],
        };
        self.cached_data = Some(data);
        data
    }
}

pub struct ShadowMapSystem {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    shadow_render_pass: Arc<RenderPass>,
    shadow_pipeline: Arc<GraphicsPipeline>,
    shadow_pipeline_layout: Arc<PipelineLayout>,

    pub shadow_image_view: Arc<ImageView>,
    pub sampler: Arc<Sampler>,

    shadow_layer_views: Vec<Arc<ImageView>>,
    cascade_framebuffers: Vec<Arc<Framebuffer>>,

    blur_render_pass: Arc<RenderPass>,
    blur_pipeline: Arc<GraphicsPipeline>,
    blur_pipeline_layout: Arc<PipelineLayout>,
    blur_ds_layout: Arc<vulkano::descriptor_set::layout::DescriptorSetLayout>,

    temp_layer_views: Vec<Arc<ImageView>>,
    blur_fb_temp: Vec<Arc<Framebuffer>>,
    blur_fb_shadow: Vec<Arc<Framebuffer>>,
    blur_ds_shadow: Vec<Arc<DescriptorSet>>,
    blur_ds_temp: Vec<Arc<DescriptorSet>>,

    descriptor_set_layout: Arc<vulkano::descriptor_set::layout::DescriptorSetLayout>,
    cached_descriptor_set: Option<DescriptorSet>,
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

        let shadow_render_pass = Self::create_shadow_render_pass(device.clone());
        let blur_render_pass = Self::create_blur_render_pass(device.clone());

        let (shadow_image, depth_image, temp_image) = Self::create_images(
            memory_allocator.clone(),
            device.clone(),
        );

        let shadow_image_view = ImageView::new_default(shadow_image.clone()).unwrap();

        let sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .unwrap();

        let blur_sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .unwrap();

        let nc = NUM_CASCADES as usize;

        let mut shadow_layer_views = Vec::with_capacity(nc);
        let mut depth_layer_views = Vec::with_capacity(nc);
        let mut temp_layer_views = Vec::with_capacity(nc);
        let mut cascade_framebuffers = Vec::with_capacity(nc);

        for ci in 0..nc {
            let sv = ImageView::new(
                shadow_image.clone(),
                ImageViewCreateInfo {
                    view_type: ImageViewType::Dim2d,
                    format: Format::R32G32_SFLOAT,
                    subresource_range: ImageSubresourceRange {
                        aspects: ImageAspects::COLOR,
                        mip_levels: 0..1,
                        array_layers: ci as u32..ci as u32 + 1,
                    },
                    ..Default::default()
                },
            )
            .unwrap();

            let dv = ImageView::new(
                depth_image.clone(),
                ImageViewCreateInfo {
                    view_type: ImageViewType::Dim2d,
                    format: Format::D32_SFLOAT,
                    subresource_range: ImageSubresourceRange {
                        aspects: ImageAspects::DEPTH,
                        mip_levels: 0..1,
                        array_layers: ci as u32..ci as u32 + 1,
                    },
                    ..Default::default()
                },
            )
            .unwrap();

            let tv = ImageView::new(
                temp_image.clone(),
                ImageViewCreateInfo {
                    view_type: ImageViewType::Dim2d,
                    format: Format::R32G32_SFLOAT,
                    subresource_range: ImageSubresourceRange {
                        aspects: ImageAspects::COLOR,
                        mip_levels: 0..1,
                        array_layers: ci as u32..ci as u32 + 1,
                    },
                    ..Default::default()
                },
            )
            .unwrap();

            let fb = Framebuffer::new(
                shadow_render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![sv.clone(), dv.clone()],
                    ..Default::default()
                },
            )
            .unwrap();

            shadow_layer_views.push(sv);
            depth_layer_views.push(dv);
            temp_layer_views.push(tv);
            cascade_framebuffers.push(fb);
        }

        let (shadow_pipeline, shadow_pipeline_layout) = Self::create_shadow_pipeline(
            device.clone(),
            shadow_render_pass.clone(),
        );

        let (blur_pipeline, blur_pipeline_layout, blur_ds_layout) = Self::create_blur_pipeline(
            device.clone(),
            blur_render_pass.clone(),
        );

        let mut blur_fb_temp = Vec::with_capacity(nc);
        let mut blur_fb_shadow = Vec::with_capacity(nc);
        let mut blur_ds_shadow = Vec::with_capacity(nc);
        let mut blur_ds_temp = Vec::with_capacity(nc);

        for cj in 0..nc {
            let fb_t = Framebuffer::new(
                blur_render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![temp_layer_views[cj].clone()],
                    ..Default::default()
                },
            )
            .unwrap();

            let fb_s = Framebuffer::new(
                blur_render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![shadow_layer_views[cj].clone()],
                    ..Default::default()
                },
            )
            .unwrap();

            let ds_s = DescriptorSet::new(
                descriptor_set_allocator.clone(),
                blur_ds_layout.clone(),
                [WriteDescriptorSet::image_view_sampler(
                    0,
                    shadow_layer_views[cj].clone(),
                    blur_sampler.clone(),
                )],
                [],
            )
            .unwrap();

            let ds_t = DescriptorSet::new(
                descriptor_set_allocator.clone(),
                blur_ds_layout.clone(),
                [WriteDescriptorSet::image_view_sampler(
                    0,
                    temp_layer_views[cj].clone(),
                    blur_sampler.clone(),
                )],
                [],
            )
            .unwrap();

            blur_fb_temp.push(fb_t);
            blur_fb_shadow.push(fb_s);
            blur_ds_shadow.push(ds_s);
            blur_ds_temp.push(ds_t);
        }

        let descriptor_set_layout = shadow_pipeline_layout.set_layouts().first().unwrap().clone();

        println!(
            " VSM CSM: {}×{} × {} cascades ({:.1} MB total)",
            SHADOW_MAP_SIZE,
            SHADOW_MAP_SIZE,
            NUM_CASCADES,
            (SHADOW_MAP_SIZE as f64 * SHADOW_MAP_SIZE as f64 * NUM_CASCADES as f64 * 8.0)
                / (1024.0 * 1024.0),
        );

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            shadow_render_pass,
            shadow_pipeline,
            shadow_pipeline_layout,
            shadow_image_view,
            sampler,
            shadow_layer_views,
            cascade_framebuffers,
            blur_render_pass,
            blur_pipeline,
            blur_pipeline_layout,
            blur_ds_layout,
            temp_layer_views,
            blur_fb_temp,
            blur_fb_shadow,
            blur_ds_shadow,
            blur_ds_temp,
            descriptor_set_layout,
            cached_descriptor_set: None,
        }
    }

    fn create_shadow_render_pass(device: Arc<Device>) -> Arc<RenderPass> {
        vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                vsm_color: {
                    format: Format::R32G32_SFLOAT,
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                },
                depth: {
                    format: Format::D32_SFLOAT,
                    samples: 1,
                    load_op: Clear,
                    store_op: DontCare,
                }
            },
            pass: {
                color: [vsm_color],
                depth_stencil: {depth}
            }
        )
        .unwrap()
    }

    fn create_blur_render_pass(device: Arc<Device>) -> Arc<RenderPass> {
        vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                color: {
                    format: Format::R32G32_SFLOAT,
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                }
            },
            pass: {
                color: [color],
                depth_stencil: {}
            }
        )
        .unwrap()
    }

    fn create_images(
        memory_allocator: Arc<StandardMemoryAllocator>,
        device: Arc<Device>,
    ) -> (Arc<Image>, Arc<Image>, Arc<Image>) {
        let vsm = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::R32G32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
                array_layers: NUM_CASCADES,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .unwrap();

        let depth = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                array_layers: NUM_CASCADES,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .unwrap();

        let temp = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::R32G32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
                array_layers: NUM_CASCADES,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .unwrap();

        (vsm, depth, temp)
    }

    fn create_shadow_pipeline(
        device: Arc<Device>,
        render_pass: Arc<RenderPass>,
    ) -> (Arc<GraphicsPipeline>, Arc<PipelineLayout>) {
        let vs = shadow_vs::load(device.clone()).unwrap().entry_point("main").unwrap();
        let fs = shadow_fs::load(device.clone()).unwrap().entry_point("main").unwrap();

        let vertex_input_state = [QuadVertex::per_vertex(), QuadData::per_instance()]
            .definition(&vs)
            .unwrap();

        let stages = [
            PipelineShaderStageCreateInfo::new(vs),
            PipelineShaderStageCreateInfo::new(fs),
        ];

        let pipeline_layout_create_info =
            PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                .into_pipeline_layout_create_info(device.clone())
                .unwrap();

        let pipeline_layout = PipelineLayout::new(device.clone(), pipeline_layout_create_info)
            .unwrap();

        let subpass = Subpass::from(render_pass, 0).unwrap();

        let pipeline = GraphicsPipeline::new(
            device,
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(vertex_input_state),
                input_assembly_state: Some(InputAssemblyState::default()),
                viewport_state: Some(ViewportState::default()),
                rasterization_state: Some(RasterizationState {
                    front_face: FrontFace::CounterClockwise,
                    cull_mode: CullMode::Back,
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
                color_blend_state: Some(vulkano::pipeline::graphics::color_blend::ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    vulkano::pipeline::graphics::color_blend::ColorBlendAttachmentState::default(),
                )),
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(pipeline_layout.clone())
            },
        )
        .unwrap();

        (pipeline, pipeline_layout)
    }

    fn create_blur_pipeline(
        device: Arc<Device>,
        render_pass: Arc<RenderPass>,
    ) -> (
        Arc<GraphicsPipeline>,
        Arc<PipelineLayout>,
        Arc<DescriptorSetLayout>,
    ) {
        let vs = blur_vert::load(device.clone()).unwrap().entry_point("main").unwrap();
        let fs = blur_frag::load(device.clone()).unwrap().entry_point("main").unwrap();

        let stages = [
            PipelineShaderStageCreateInfo::new(vs),
            PipelineShaderStageCreateInfo::new(fs),
        ];

        let pipeline_layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();

        let ds_layout = pipeline_layout.set_layouts().first().unwrap().clone();

        let subpass = Subpass::from(render_pass, 0).unwrap();

        let pipeline = GraphicsPipeline::new(
            device,
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(vulkano::pipeline::graphics::vertex_input::VertexInputState::default()),
                input_assembly_state: Some(InputAssemblyState {
                    topology: vulkano::pipeline::graphics::input_assembly::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                }),
                viewport_state: Some(ViewportState::default()),
                rasterization_state: Some(RasterizationState::default()),
                depth_stencil_state: None,
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: Some(vulkano::pipeline::graphics::color_blend::ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    vulkano::pipeline::graphics::color_blend::ColorBlendAttachmentState::default(),
                )),
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(pipeline_layout.clone())
            },
        )
        .unwrap();

        (pipeline, pipeline_layout, ds_layout)
    }

    pub fn render_shadow_map(
        &mut self,
        before_future: Box<dyn GpuFuture>,
        world_buffers: &GpuWorldBuffers,
        sun_data: &SunGpuData,
        static_vertex_buffer: Subbuffer<[QuadVertex]>,
        static_index_buffer: Subbuffer<[u16]>,
    ) -> Box<dyn GpuFuture> {
        let layout = &self.descriptor_set_layout;
        let descriptor_set = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            layout.clone(),
            [WriteDescriptorSet::buffer(
                0,
                world_buffers.chunk_positions_buffer.clone(),
            )],
            [],
        )
        .unwrap();

        let draw_quads = world_buffers
            .total_quads
            .min(world_buffers.quad_buffer.len() as u32);

        if draw_quads == 0 {
            return before_future;
        }

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: [SHADOW_MAP_SIZE as f32, SHADOW_MAP_SIZE as f32],
            depth_range: 0.0..=1.0,
        };

        let texel_size = 1.0 / SHADOW_MAP_SIZE as f32;

        for i in 0..NUM_CASCADES as usize {
            // Kernel radius per cascade: small for near (sharp), large for far (smooth)
            let blur_radius: u32 = match i {
                0 => 1,  // 3 taps — почти без размытия, чёткие тени
                1 => 3,  // 7 taps
                _ => 5,  // 11 taps для дальнего каскада
            };
            let do_double_pass = i >= 2;

            let light_mvp = shadow_vs::LightMVP {
                light_space_matrix: sun_data.light_space_matrices[i],
            };

            // Shadow render
            builder
                .begin_render_pass(
                    RenderPassBeginInfo {
                        clear_values: vec![
                            Some([1.0f32, 1.0f32].into()),
                            Some(1.0f32.into()),
                        ],
                        ..RenderPassBeginInfo::framebuffer(
                            self.cascade_framebuffers[i].clone(),
                        )
                    },
                    SubpassBeginInfo {
                        contents: SubpassContents::Inline,
                        ..Default::default()
                    },
                )
                .unwrap()
                .bind_pipeline_graphics(self.shadow_pipeline.clone())
                .unwrap()
                .push_constants(self.shadow_pipeline_layout.clone(), 0, light_mvp)
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    self.shadow_pipeline_layout.clone(),
                    0,
                    descriptor_set.clone(),
                )
                .unwrap()
                .set_viewport(0, [viewport.clone()].into_iter().collect())
                .unwrap()
                .bind_vertex_buffers(0, static_vertex_buffer.clone())
                .unwrap()
                .bind_vertex_buffers(1, world_buffers.quad_buffer.clone())
                .unwrap()
                .bind_index_buffer(static_index_buffer.clone())
                .unwrap();

            unsafe {
                builder.draw_indexed(6, draw_quads, 0, 0, 0).unwrap();
            }

            builder.end_render_pass(Default::default()).unwrap();

            // Pass 1: H blur (shadow → temp)
            Self::add_blur_pass(&mut builder, &self.blur_pipeline, &self.blur_pipeline_layout,
                &self.blur_ds_shadow[i], &self.blur_fb_temp[i], texel_size, 0, blur_radius);

            // Pass 2: V blur (temp → shadow)
            Self::add_blur_pass(&mut builder, &self.blur_pipeline, &self.blur_pipeline_layout,
                &self.blur_ds_temp[i], &self.blur_fb_shadow[i], texel_size, 1, blur_radius);

            // Second iteration for far cascade only
            if do_double_pass {
                Self::add_blur_pass(&mut builder, &self.blur_pipeline, &self.blur_pipeline_layout,
                    &self.blur_ds_shadow[i], &self.blur_fb_temp[i], texel_size, 0, blur_radius);
                Self::add_blur_pass(&mut builder, &self.blur_pipeline, &self.blur_pipeline_layout,
                    &self.blur_ds_temp[i], &self.blur_fb_shadow[i], texel_size, 1, blur_radius);
            }
        }

        let command_buffer = builder.build().unwrap();

        before_future
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed()
    }

    fn add_blur_pass(
        builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
        pipeline: &Arc<GraphicsPipeline>,
        pipeline_layout: &Arc<PipelineLayout>,
        ds: &Arc<DescriptorSet>,
        framebuffer: &Arc<Framebuffer>,
        texel_size: f32,
        direction: u32,
        kernel_radius: u32,
    ) {
        builder
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![Some([0.0f32, 0.0f32].into())],
                    ..RenderPassBeginInfo::framebuffer(framebuffer.clone())
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .bind_pipeline_graphics(pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                pipeline_layout.clone(),
                0,
                ds.clone(),
            )
            .unwrap()
            .push_constants(
                pipeline_layout.clone(),
                0,
                blur_frag::BlurPC {
                    texel_size,
                    direction,
                    kernel_radius,
                },
            )
            .unwrap()
            .set_viewport(0, [Viewport {
                offset: [0.0, 0.0],
                extent: [SHADOW_MAP_SIZE as f32, SHADOW_MAP_SIZE as f32],
                depth_range: 0.0..=1.0,
            }].into_iter().collect())
            .unwrap();

        unsafe {
            builder.draw(4, 1, 0, 0).unwrap();
        }

        builder.end_render_pass(Default::default()).unwrap();
    }
}
