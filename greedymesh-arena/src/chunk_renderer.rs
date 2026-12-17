// chunk_renderer.rs — Рендерер с shadow map поддержкой и multi-batch режимом для 3D-гонки

use glam::Mat4;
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
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo},
        view::ImageView,
    },
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{
                AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState,
            },
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::{CullMode, FrontFace, RasterizationState},
            vertex_input::{Vertex, VertexDefinition, VertexInputState},
            viewport::{Viewport, ViewportState},
        },
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass, Subpass},
    sync::GpuFuture,
};

use crate::render_buffers::StaticBuffers;
use crate::shaders::{fs, impact_glow_fs, lens_flare_fs, space_sky_fs, space_sky_vs, vs};
use crate::sun::{ShadowMapSystem, SunGpuData};
use crate::types::{GpuWorldBuffers, QuadData, QuadVertex, WorldInfoGpu};

pub struct RenderBatch<'a> {
    pub mvp: vs::MVP_Data,
    pub buffers: &'a GpuWorldBuffers,
    pub world_info: WorldInfoGpu,
}

pub struct ChunkRenderer {
    queue: Arc<Queue>,
    render_pass: Arc<RenderPass>,
    post_render_pass: Arc<RenderPass>,
    pipeline: Arc<GraphicsPipeline>,
    space_sky_pipeline: Arc<GraphicsPipeline>,
    impact_glow_pipeline: Arc<GraphicsPipeline>,
    lens_flare_pipeline: Arc<GraphicsPipeline>,
    depth_sampler: Arc<Sampler>,
    dummy_page_table: Subbuffer<[u32]>,
    pub static_buffers: StaticBuffers,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    memory_allocator: Arc<StandardMemoryAllocator>,
}

impl ChunkRenderer {
    pub fn new(
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        image_format: Format,
    ) -> Self {
        let device = queue.device().clone();

        let render_pass = vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                color: {
                    format: image_format,
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                },
                depth: {
                    format: Format::D32_SFLOAT,
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                }
            },
            pass: {
                color: [color],
                depth_stencil: {depth}
            }
        )
        .unwrap();

        let post_render_pass = vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                color: {
                    format: image_format,
                    samples: 1,
                    load_op: Load,
                    store_op: Store,
                }
            },
            pass: {
                color: [color],
                depth_stencil: {}
            }
        )
        .unwrap();

        let pipeline = Self::create_pipeline(device.clone(), render_pass.clone());
        let space_sky_pipeline = Self::create_space_sky_pipeline(device.clone(), render_pass.clone());
        let impact_glow_pipeline =
            Self::create_impact_glow_pipeline(device.clone(), render_pass.clone());
        let lens_flare_pipeline =
            Self::create_lens_flare_pipeline(device.clone(), post_render_pass.clone());
        let depth_sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .unwrap();
        let dummy_page_table = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [0xFFFFFFFFu32],
        )
        .unwrap();
        let static_buffers = StaticBuffers::new(memory_allocator.clone());

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device,
            Default::default(),
        ));

        ChunkRenderer {
            queue,
            render_pass,
            post_render_pass,
            pipeline,
            space_sky_pipeline,
            impact_glow_pipeline,
            lens_flare_pipeline,
            depth_sampler,
            dummy_page_table,
            static_buffers,
            command_buffer_allocator,
            descriptor_set_allocator,
            memory_allocator,
        }
    }

    fn create_pipeline(device: Arc<Device>, render_pass: Arc<RenderPass>) -> Arc<GraphicsPipeline> {
        let vs = vs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        let fs = fs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

        let vertex_input_state = [QuadVertex::per_vertex(), QuadData::per_instance()]
            .definition(&vs)
            .unwrap();

        let stages = [
            PipelineShaderStageCreateInfo::new(vs),
            PipelineShaderStageCreateInfo::new(fs),
        ];

        use vulkano::descriptor_set::layout::{
            DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo,
            DescriptorType,
        };
        use vulkano::shader::ShaderStages;

        let set_layout = DescriptorSetLayout::new(
            device.clone(),
            DescriptorSetLayoutCreateInfo {
                bindings: [
                    (
                        0,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::UniformBuffer,
                            )
                        },
                    ),
                    (
                        1,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::VERTEX,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::StorageBuffer,
                            )
                        },
                    ),
                    (
                        2,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::StorageBuffer,
                            )
                        },
                    ),
                    (
                        3,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::UniformBuffer,
                            )
                        },
                    ),
                    (
                        4,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::UniformBuffer,
                            )
                        },
                    ),
                    (
                        5,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::CombinedImageSampler,
                            )
                        },
                    ),
                    (
                        6,
                        DescriptorSetLayoutBinding {
                            stages: ShaderStages::FRAGMENT,
                            ..DescriptorSetLayoutBinding::descriptor_type(
                                DescriptorType::StorageBuffer,
                            )
                        },
                    ),
                ]
                .into(),
                ..Default::default()
            },
        )
        .unwrap();

        let pipeline_layout = PipelineLayout::new(
            device.clone(),
            vulkano::pipeline::layout::PipelineLayoutCreateInfo {
                set_layouts: vec![set_layout],
                ..Default::default()
            },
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
                    ..Default::default()
                }),
                depth_stencil_state: Some(DepthStencilState {
                    depth: Some(DepthState::simple()),
                    ..Default::default()
                }),
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: Some(ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    ColorBlendAttachmentState::default(),
                )),
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(pipeline_layout)
            },
        )
        .unwrap()
    }

    fn create_space_sky_pipeline(
        device: Arc<Device>,
        render_pass: Arc<RenderPass>,
    ) -> Arc<GraphicsPipeline> {
        let vs = space_sky_vs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        let fs = space_sky_fs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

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

        let subpass = Subpass::from(render_pass, 0).unwrap();

        GraphicsPipeline::new(
            device,
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(VertexInputState::new()),
                input_assembly_state: Some(InputAssemblyState::default()),
                viewport_state: Some(ViewportState::default()),
                rasterization_state: Some(RasterizationState {
                    cull_mode: CullMode::None,
                    ..Default::default()
                }),
                depth_stencil_state: Some(DepthStencilState {
                    depth: Some(DepthState {
                        write_enable: false,
                        compare_op: CompareOp::LessOrEqual,
                    }),
                    ..Default::default()
                }),
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: Some(ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    ColorBlendAttachmentState::default(),
                )),
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(pipeline_layout)
            },
        )
        .unwrap()
    }

    fn create_impact_glow_pipeline(
        device: Arc<Device>,
        render_pass: Arc<RenderPass>,
    ) -> Arc<GraphicsPipeline> {
        let fs = impact_glow_fs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        Self::create_fullscreen_additive_pipeline(device, render_pass, fs, true)
    }

    fn create_lens_flare_pipeline(
        device: Arc<Device>,
        post_render_pass: Arc<RenderPass>,
    ) -> Arc<GraphicsPipeline> {
        let fs = lens_flare_fs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        Self::create_fullscreen_additive_pipeline(device, post_render_pass, fs, false)
    }

    fn create_fullscreen_additive_pipeline(
        device: Arc<Device>,
        render_pass: Arc<RenderPass>,
        fs: vulkano::shader::EntryPoint,
        has_depth_attachment: bool,
    ) -> Arc<GraphicsPipeline> {
        let vs = space_sky_vs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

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

        let subpass = Subpass::from(render_pass, 0).unwrap();

        let additive_blend = AttachmentBlend {
            src_color_blend_factor: BlendFactor::One,
            dst_color_blend_factor: BlendFactor::One,
            color_blend_op: BlendOp::Add,
            src_alpha_blend_factor: BlendFactor::Zero,
            dst_alpha_blend_factor: BlendFactor::One,
            alpha_blend_op: BlendOp::Add,
        };

        GraphicsPipeline::new(
            device,
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(VertexInputState::new()),
                input_assembly_state: Some(InputAssemblyState::default()),
                viewport_state: Some(ViewportState::default()),
                rasterization_state: Some(RasterizationState {
                    cull_mode: CullMode::None,
                    ..Default::default()
                }),
                depth_stencil_state: if has_depth_attachment {
                    Some(DepthStencilState {
                        depth: None,
                        ..Default::default()
                    })
                } else {
                    None
                },
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: Some(ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    ColorBlendAttachmentState {
                        blend: Some(additive_blend),
                        ..Default::default()
                    },
                )),
                dynamic_state: [vulkano::pipeline::DynamicState::Viewport]
                    .into_iter()
                    .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(pipeline_layout)
            },
        )
        .unwrap()
    }

    pub fn render(
        &self,
        before_future: Box<dyn GpuFuture>,
        color_image: Arc<ImageView>,
        depth_image: Arc<ImageView>,
        mvp_data: vs::MVP_Data,
        world_buffers: &GpuWorldBuffers,
        world_info: &WorldInfoGpu,
        sun_data: &SunGpuData,
        shadow_system: &ShadowMapSystem,
    ) -> Box<dyn GpuFuture> {
        let batch = RenderBatch {
            mvp: mvp_data,
            buffers: world_buffers,
            world_info: *world_info,
        };
        self.render_batches(
            before_future,
            color_image,
            depth_image,
            &[batch],
            sun_data,
            shadow_system,
        )
    }

    pub fn render_batches(
        &self,
        before_future: Box<dyn GpuFuture>,
        color_image: Arc<ImageView>,
        depth_image: Arc<ImageView>,
        batches: &[RenderBatch<'_>],
        sun_data: &SunGpuData,
        shadow_system: &ShadowMapSystem,
    ) -> Box<dyn GpuFuture> {
        let dimensions = color_image.image().extent();

        let framebuffer = Framebuffer::new(
            self.render_pass.clone(),
            FramebufferCreateInfo {
                attachments: vec![color_image.clone(), depth_image.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let sun_buffer: Subbuffer<SunGpuData> = Buffer::from_data(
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
            *sun_data,
        )
        .unwrap();

        let layout = self.pipeline.layout().set_layouts().first().unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        let palette_id = batches
            .first()
            .map(|b| b.mvp.clip_params[3])
            .unwrap_or(0.0);
        let is_space = palette_id > 3.5;

        let (sky_r, sky_g, sky_b) = if is_space {
            (0.004, 0.006, 0.012)
        } else {
            let sky_intensity = sun_data.sun_intensity;
            (
                0.15 + 0.45 * sky_intensity,
                0.15 + 0.55 * sky_intensity,
                0.3 + 0.7 * sky_intensity,
            )
        };

        builder
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![Some([sky_r, sky_g, sky_b, 1.0].into()), Some(1.0.into())],
                    ..RenderPassBeginInfo::framebuffer(framebuffer)
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .bind_pipeline_graphics(self.pipeline.clone())
            .unwrap()
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, 0.0],
                    extent: [dimensions[0] as f32, dimensions[1] as f32],
                    depth_range: 0.0..=1.0,
                }]
                .into_iter()
                .collect(),
            )
            .unwrap()
            .bind_vertex_buffers(0, self.static_buffers.vertex_buffer.clone())
            .unwrap()
            .bind_index_buffer(self.static_buffers.index_buffer.clone())
            .unwrap();

        for batch in batches {
            let max_quads = batch.buffers.quad_buffer.len() as u32;
            let draw_quads = batch.buffers.total_quads.min(max_quads);
            if draw_quads == 0 {
                continue;
            }

            let mvp_buffer: Subbuffer<vs::MVP_Data> = Buffer::from_data(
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
                batch.mvp,
            )
            .unwrap();

            let world_info_buffer: Subbuffer<WorldInfoGpu> = Buffer::from_data(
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
                batch.world_info,
            )
            .unwrap();

            let page_table_buf = batch
                .buffers
                .sparse_page_table
                .clone()
                .unwrap_or_else(|| self.dummy_page_table.clone());

            let descriptor_set = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                layout.clone(),
                [
                    WriteDescriptorSet::buffer(0, mvp_buffer),
                    WriteDescriptorSet::buffer(1, batch.buffers.chunk_positions_buffer.clone()),
                    WriteDescriptorSet::buffer(2, batch.buffers.chunks_buffer.clone()),
                    WriteDescriptorSet::buffer(3, world_info_buffer),
                    WriteDescriptorSet::buffer(4, sun_buffer.clone()),
                    WriteDescriptorSet::image_view_sampler(
                        5,
                        shadow_system.shadow_image_view.clone(),
                        shadow_system.sampler.clone(),
                    ),
                    WriteDescriptorSet::buffer(6, page_table_buf),
                ],
                [],
            )
            .unwrap();

            builder
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    self.pipeline.layout().clone(),
                    0,
                    descriptor_set,
                )
                .unwrap()
                .bind_vertex_buffers(1, batch.buffers.quad_buffer.clone())
                .unwrap();

            if let Some(ranges) = batch.buffers.face_ranges {
                // Skip entire face buckets that are 100% back-facing from outside the world volume!
                let cam = batch.mvp.camera_pos;
                let wx = (batch.world_info.size_x * 32) as f32;
                let wy = (batch.world_info.size_y * 32) as f32;
                let wz = (batch.world_info.size_z * 32) as f32;
                let face_can_be_visible = [
                    cam[0] > 0.0,
                    cam[0] < wx,
                    cam[1] > 0.0,
                    cam[1] < wy,
                    cam[2] > 0.0,
                    cam[2] < wz,
                ];
                for f in 0..6 {
                    let (first, count) = ranges[f];
                    if face_can_be_visible[f] && count > 0 {
                        unsafe {
                            builder.draw_indexed(6, count, 0, 0, first).unwrap();
                        }
                    }
                }
            } else {
                unsafe {
                    builder.draw_indexed(6, draw_quads, 0, 0, 0).unwrap();
                }
            }
        }

        let aspect = (dimensions[0] as f32) / (dimensions[1].max(1) as f32);

        // Draw procedural 3D deep-space starfield + Milky Way + distant Sun behind voxel models
        if let Some(first) = batches.first() {
            let view_full = Mat4::from_cols_array_2d(&first.mvp.view);
            let mut view_rot = view_full;
            // Strip translation so starfield & solar projection are infinitely distant & jitter-free
            view_rot.w_axis = glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
            let proj = Mat4::from_cols_array_2d(&first.mvp.projection);
            let rot_proj = proj * view_rot;
            let inv_rot_proj = rot_proj.inverse().to_cols_array_2d();

            let mut impact_flash_source: Option<([f32; 2], f32, f32)> = None;

            if is_space {
                builder
                    .bind_pipeline_graphics(self.space_sky_pipeline.clone())
                    .unwrap()
                    .push_constants(
                        self.space_sky_pipeline.layout().clone(),
                        0,
                        space_sky_fs::PushConstants {
                            inv_rot_proj,
                            sun_dir: sun_data.sun_direction,
                        },
                    )
                    .unwrap();

                unsafe {
                    builder.draw(3, 1, 0, 0).unwrap();
                }

                // Volumetric additive impact bloom, expanding vapor shockwave ring & anamorphic flare
                // for Moon Collision (palette == 6.0, heat in clip_params[1], dt in clip_params[2])
                let heat = first.mvp.clip_params[1];
                if first.mvp.clip_params[3] > 5.5 && heat > 0.001 {
                    let dt = first.mvp.clip_params[2];
                    let imp_pos = glam::Vec3::new(
                        first.mvp.tint_color[0],
                        first.mvp.tint_color[1],
                        first.mvp.tint_color[2],
                    );
                    let scale_vox = first.mvp.tint_color[3].max(1.0);
                    let clip = proj * view_full * imp_pos.extend(1.0);
                    let ndc_xy = if clip.w > 0.001 {
                        [clip.x / clip.w, clip.y / clip.w]
                    } else {
                        [99.0, 99.0]
                    };
                    let imp_depth = if clip.w > 0.001 {
                        (clip.z / clip.w).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    // Slower, monumental planetary flash buildup & decay matching 20s timescale
                    let flash_peak = (dt / 0.25).clamp(0.0, 1.0) * (-dt * 0.95).exp() * heat;
                    if clip.w > 0.001 && flash_peak > 0.005 {
                        impact_flash_source = Some((ndc_xy, flash_peak, imp_depth));
                    }

                    builder
                        .bind_pipeline_graphics(self.impact_glow_pipeline.clone())
                        .unwrap()
                        .push_constants(
                            self.impact_glow_pipeline.layout().clone(),
                            0,
                            impact_glow_fs::PushConstants {
                                inv_rot_proj,
                                camera_pos_scale: [
                                    first.mvp.camera_pos[0],
                                    first.mvp.camera_pos[1],
                                    first.mvp.camera_pos[2],
                                    scale_vox,
                                ],
                                impact_pos_heat: [imp_pos.x, imp_pos.y, imp_pos.z, heat],
                                params: [dt, flash_peak, ndc_xy[0], ndc_xy[1]],
                            },
                        )
                        .unwrap();

                    unsafe {
                        builder.draw(3, 1, 0, 0).unwrap();
                    }
                }
            }

            // Close main geometry+sky render pass so `depth_image` can be sampled cleanly in the
            // depth-occluded lens flare post-pass (zero feedback loop, 100% Vulkan-spec valid!)
            builder.end_render_pass(Default::default()).unwrap();

            // Photographic camera optical lens flare (pentagon aperture ghosts + chromatic circles/rings)
            // Sampled against the scene depth buffer so neither the Sun nor its halo/flare glows through geometry!
            let sun_dir_v = glam::Vec3::new(
                sun_data.sun_direction[0],
                sun_data.sun_direction[1],
                sun_data.sun_direction[2],
            )
            .normalize_or_zero();
            let sun_clip = rot_proj * sun_dir_v.extend(0.0);
            let mut sun_flare_intensity = 0.0_f32;
            let mut sun_ndc = [0.0_f32, 0.0_f32];
            if sun_clip.w > 0.001 {
                sun_ndc = [sun_clip.x / sun_clip.w, sun_clip.y / sun_clip.w];
                let edge_dist = sun_ndc[0].abs().max(sun_ndc[1].abs());
                // Strong inside frame, soft cinematic edge-entry flare up to ~1.55 NDC
                let edge_fade = 1.0 - ((edge_dist - 0.92) / (1.58 - 0.92)).clamp(0.0, 1.0);
                let edge_fade = edge_fade * edge_fade * (3.0 - 2.0 * edge_fade);
                let horizon_fade = if is_space {
                    1.0
                } else {
                    ((sun_dir_v.y + 0.05) / 0.25).clamp(0.0, 1.0) * 0.72
                };
                sun_flare_intensity = edge_fade * horizon_fade;
            }

            // 2) From the blinding Moon Collision impact flash (warm fiery-gold optical ghosts!)
            let impact_flare = impact_flash_source.and_then(|(ndc, flash, depth)| {
                let edge_dist = ndc[0].abs().max(ndc[1].abs());
                let edge_fade = 1.0 - ((edge_dist - 0.95) / (1.55 - 0.95)).clamp(0.0, 1.0);
                let strength = flash * edge_fade * 0.95;
                if strength > 0.005 {
                    Some((ndc, strength, depth))
                } else {
                    None
                }
            });

            if sun_flare_intensity > 0.003 || impact_flare.is_some() {
                let post_fb = Framebuffer::new(
                    self.post_render_pass.clone(),
                    FramebufferCreateInfo {
                        attachments: vec![color_image],
                        ..Default::default()
                    },
                )
                .unwrap();
                let flare_ds_layout = self
                    .lens_flare_pipeline
                    .layout()
                    .set_layouts()
                    .first()
                    .unwrap()
                    .clone();
                let flare_ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    flare_ds_layout,
                    [WriteDescriptorSet::image_view_sampler(
                        0,
                        depth_image,
                        self.depth_sampler.clone(),
                    )],
                    [],
                )
                .unwrap();

                let post_viewport = Viewport {
                    offset: [0.0, 0.0],
                    extent: [dimensions[0] as f32, dimensions[1] as f32],
                    depth_range: 0.0..=1.0,
                };
                builder
                    .begin_render_pass(
                        RenderPassBeginInfo {
                            clear_values: vec![None],
                            ..RenderPassBeginInfo::framebuffer(post_fb)
                        },
                        SubpassBeginInfo {
                            contents: SubpassContents::Inline,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .set_viewport(0, [post_viewport].into_iter().collect())
                    .unwrap()
                    .bind_pipeline_graphics(self.lens_flare_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Graphics,
                        self.lens_flare_pipeline.layout().clone(),
                        0,
                        flare_ds,
                    )
                    .unwrap();

                if sun_flare_intensity > 0.003 {
                    let sun_tint = if is_space {
                        [1.00, 0.97, 0.92, 1.0]
                    } else {
                        [1.00, 0.93, 0.80, 0.85]
                    };
                    builder
                        .push_constants(
                            self.lens_flare_pipeline.layout().clone(),
                            0,
                            lens_flare_fs::PushConstants {
                                source_params: [
                                    sun_ndc[0],
                                    sun_ndc[1],
                                    aspect,
                                    sun_flare_intensity,
                                ],
                                tint_starburst: sun_tint,
                                occl_params: [1.0, 0.015, 0.00005, 1.0],
                            },
                        )
                        .unwrap();
                    unsafe {
                        builder.draw(3, 1, 0, 0).unwrap();
                    }
                }

                if let Some((imp_ndc, imp_strength, imp_depth)) = impact_flare {
                    builder
                        .push_constants(
                            self.lens_flare_pipeline.layout().clone(),
                            0,
                            lens_flare_fs::PushConstants {
                                source_params: [imp_ndc[0], imp_ndc[1], aspect, imp_strength],
                                tint_starburst: [1.00, 0.78, 0.48, 0.42],
                                occl_params: [imp_depth, 0.025, 0.015, 0.0],
                            },
                        )
                        .unwrap();
                    unsafe {
                        builder.draw(3, 1, 0, 0).unwrap();
                    }
                }

                builder.end_render_pass(Default::default()).unwrap();
            }
        } else {
            builder.end_render_pass(Default::default()).unwrap();
        }

        let command_buffer = builder.build().unwrap();

        before_future
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed()
    }
}
