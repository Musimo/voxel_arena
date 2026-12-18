// chunk_renderer.rs — Рендерер с shadow map поддержкой и multi-batch режимом для 3D-гонки

use glam::{DVec3, Mat4};
use std::sync::Arc;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, ClearColorImageInfo, CommandBufferUsage, CopyBufferInfo,
        DrawIndexedIndirectCommand, RenderPassBeginInfo, SubpassBeginInfo, SubpassContents,
        allocator::StandardCommandBufferAllocator, auto::PrimaryAutoCommandBuffer,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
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
        ComputePipeline, GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        compute::ComputePipelineCreateInfo,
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
use crate::shaders::{
    cull_mdi_hiz, fs, hiz_reduce, impact_glow_fs, lens_flare_fs, space_sky_fs, space_sky_vs, vs,
};
use crate::sparse_voxel::SparseMdiData;
use crate::sun::{ShadowMapSystem, SunGpuData};
use crate::types::{GpuWorldBuffers, QuadData, QuadVertex, WorldInfoGpu};

pub struct RenderBatch<'a> {
    pub mvp: vs::MVP_Data,
    pub buffers: &'a GpuWorldBuffers,
    pub world_info: WorldInfoGpu,
}

struct HizPyramid {
    src_extent: [u32; 2],
    hiz_w: u32,
    hiz_h: u32,
    mip_count: u32,
    full_view: Arc<ImageView>,
    mip_views: Vec<Arc<ImageView>>,
    dummy_mips: [Arc<ImageView>; 4],
    initialized: bool,
}

impl HizPyramid {
    fn new(
        memory_allocator: &Arc<StandardMemoryAllocator>,
        src_w: u32,
        src_h: u32,
    ) -> Self {
        let prev_pow2 = |v: u32| -> u32 {
            let v = v.max(1);
            1u32 << (31 - v.leading_zeros())
        };
        // Half-res power-of-two Hi-Z (1024x512 for 2K -> 4x fewer mip0 texels + 3-dispatch SPD!)
        let hiz_w = prev_pow2((src_w / 2).max(1)).clamp(1, 1024);
        let hiz_h = prev_pow2((src_h / 2).max(1)).clamp(1, 512);
        let max_dim = hiz_w.max(hiz_h);
        let mip_count = 32 - max_dim.leading_zeros();

        let img = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::R32_SFLOAT,
                extent: [hiz_w, hiz_h, 1],
                mip_levels: mip_count,
                usage: ImageUsage::SAMPLED | ImageUsage::STORAGE | ImageUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .expect("Failed to allocate Hi-Z depth pyramid");

        let full_view = ImageView::new(
            img.clone(),
            ImageViewCreateInfo {
                view_type: ImageViewType::Dim2d,
                format: Format::R32_SFLOAT,
                subresource_range: ImageSubresourceRange {
                    aspects: ImageAspects::COLOR,
                    mip_levels: 0..mip_count,
                    array_layers: 0..1,
                },
                ..Default::default()
            },
        )
        .unwrap();

        let mut mip_views = Vec::with_capacity(mip_count as usize);
        for m in 0..mip_count {
            let mv = ImageView::new(
                img.clone(),
                ImageViewCreateInfo {
                    view_type: ImageViewType::Dim2d,
                    format: Format::R32_SFLOAT,
                    subresource_range: ImageSubresourceRange {
                        aspects: ImageAspects::COLOR,
                        mip_levels: m..(m + 1),
                        array_layers: 0..1,
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            mip_views.push(mv);
        }

        let dummy_mips = std::array::from_fn(|_| {
            let d = Image::new(
                memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::R32_SFLOAT,
                    extent: [1, 1, 1],
                    usage: ImageUsage::STORAGE,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .expect("Failed to allocate dummy Hi-Z storage mip");
            ImageView::new_default(d).unwrap()
        });

        Self {
            src_extent: [src_w, src_h],
            hiz_w,
            hiz_h,
            mip_count,
            full_view,
            mip_views,
            dummy_mips,
            initialized: false,
        }
    }
}

pub struct ChunkRenderer {
    queue: Arc<Queue>,
    render_pass: Arc<RenderPass>,
    render_pass_load: Arc<RenderPass>,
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

    // Two-Pass Hi-Z Occlusion Culling + GPU-Driven MDI (Item 2)
    mdi_supported: bool,
    hiz_pipeline: Arc<ComputePipeline>,
    cull_pipeline: Arc<ComputePipeline>,
    hiz_sampler: Arc<Sampler>,
    hiz_pyramid: Option<HizPyramid>,
    pass1_cmds: Subbuffer<[DrawIndexedIndirectCommand]>,
    pass2_cmds: Subbuffer<[DrawIndexedIndirectCommand]>,
    occluded_list: Subbuffer<[u32]>,
    cull_counters: Subbuffer<[u32]>,
    cull_counters_rb: Subbuffer<[u32]>,
    cull_params: Subbuffer<cull_mdi_hiz::CullParams>,
    prev_vp: Mat4,
    prev_origin_d: DVec3,
    has_prev_frame: bool,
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

        let render_pass_load = vulkano::single_pass_renderpass!(
            device.clone(),
            attachments: {
                color: {
                    format: image_format,
                    samples: 1,
                    load_op: Load,
                    store_op: Store,
                },
                depth: {
                    format: Format::D32_SFLOAT,
                    samples: 1,
                    load_op: Load,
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
            device.clone(),
            Default::default(),
        ));

        let mdi_supported = device.enabled_features().multi_draw_indirect
            && device.enabled_features().draw_indirect_count;
        let create_compute = |shader: Arc<vulkano::shader::ShaderModule>| {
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
                device.clone(),
                None,
                ComputePipelineCreateInfo::stage_layout(stage, layout),
            )
            .unwrap()
        };
        let hiz_pipeline =
            create_compute(hiz_reduce::load(device.clone()).expect("Failed to load hiz_reduce"));
        let cull_pipeline = create_compute(
            cull_mdi_hiz::load(device.clone()).expect("Failed to load cull_mdi_hiz"),
        );
        let hiz_sampler = Sampler::new(
            device,
            SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                lod: 0.0..=16.0,
                ..Default::default()
            },
        )
        .unwrap();
        let alloc_cmds = |cap: u64| {
            Buffer::new_slice::<DrawIndexedIndirectCommand>(
                memory_allocator.clone(),
                BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER | BufferUsage::INDIRECT_BUFFER,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                cap,
            )
            .expect("Failed to allocate MDI cmds buffer")
        };
        let pass1_cmds = alloc_cmds(65_536 * 8);
        let pass2_cmds = alloc_cmds(65_536);
        let occluded_list = Buffer::new_slice::<u32>(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            65_536,
        )
        .expect("Failed to allocate occluded_list");
        let cull_counters = Buffer::new_slice::<u32>(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::INDIRECT_BUFFER
                    | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            32,
        )
        .expect("Failed to allocate cull_counters");
        let cull_counters_rb = Buffer::from_iter(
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
            [0u32; 32],
        )
        .expect("Failed to allocate cull_counters_rb");
        let cull_params = Buffer::from_data(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            cull_mdi_hiz::CullParams {
                cur_vp: Mat4::IDENTITY.to_cols_array_2d(),
                prev_vp: Mat4::IDENTITY.to_cols_array_2d(),
                cam_or_origin: [0.0; 4],
                dir_or_delta: [0.0; 4],
                meta: [0; 4],
                hiz_info: [1.0, 1.0, 0.0, 1e-5],
            },
        )
        .expect("Failed to allocate cull_params");

        ChunkRenderer {
            queue,
            render_pass,
            render_pass_load,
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
            mdi_supported,
            hiz_pipeline,
            cull_pipeline,
            hiz_sampler,
            hiz_pyramid: None,
            pass1_cmds,
            pass2_cmds,
            occluded_list,
            cull_counters,
            cull_counters_rb,
            cull_params,
            prev_vp: Mat4::IDENTITY,
            prev_origin_d: DVec3::ZERO,
            has_prev_frame: false,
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
                    depth: Some(DepthState {
                        write_enable: true,
                        compare_op: CompareOp::GreaterOrEqual,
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
                        compare_op: CompareOp::GreaterOrEqual,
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

    /// Reset Hi-Z previous-frame history (e.g., on teleport / preset switch).
    pub fn reset_hiz_history(&mut self) {
        self.has_prev_frame = false;
    }

    /// Read last Two-Pass Hi-Z MDI stats after GPU fence completes:
    /// `(pass1_draws, occluded_draws, pass2_draws, pass1_quads, pass2_quads, occluded_quads)`.
    pub fn last_hiz_mdi_stats(&self) -> (u32, u32, u32, u32, u32, u32) {
        let g = self.cull_counters_rb.read().unwrap();
        (g[0], g[1], g[2], g[3], g[4], g[5])
    }

    fn record_hiz_build(
        &self,
        builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
        depth_image: &Arc<ImageView>,
        hiz: &HizPyramid,
    ) {
        let src_w = hiz.src_extent[0];
        let src_h = hiz.src_extent[1];

        builder
            .bind_pipeline_compute(self.hiz_pipeline.clone())
            .unwrap();

        // Single-Pass Shared-Memory SPD: builds 5 mips per dispatch (3 dispatches total for 1024x512!)
        let mut base_mip: usize = 0;
        let total_mips = hiz.mip_count as usize;
        while base_mip < total_mips {
            let out_mips = (total_mips - base_mip).min(5);
            let is_first = base_mip == 0;
            let (cur_src_w, cur_src_h, src_view, src_sampler) = if is_first {
                (src_w, src_h, depth_image.clone(), self.depth_sampler.clone())
            } else {
                let pm = base_mip - 1;
                (
                    (hiz.hiz_w >> pm).max(1),
                    (hiz.hiz_h >> pm).max(1),
                    hiz.mip_views[pm].clone(),
                    self.hiz_sampler.clone(),
                )
            };
            let dst_w = (hiz.hiz_w >> base_mip).max(1);
            let dst_h = (hiz.hiz_h >> base_mip).max(1);

            let mv = |k: usize| -> Arc<ImageView> {
                if k < out_mips {
                    hiz.mip_views[base_mip + k].clone()
                } else {
                    hiz.dummy_mips[k - 1].clone()
                }
            };
            let ds = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                self.hiz_pipeline.layout().set_layouts()[0].clone(),
                [
                    WriteDescriptorSet::image_view_sampler(0, src_view, src_sampler),
                    WriteDescriptorSet::image_view(1, mv(0)),
                    WriteDescriptorSet::image_view(2, mv(1)),
                    WriteDescriptorSet::image_view(3, mv(2)),
                    WriteDescriptorSet::image_view(4, mv(3)),
                    WriteDescriptorSet::image_view(5, mv(4)),
                ],
                [],
            )
            .unwrap();
            builder
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.hiz_pipeline.layout().clone(),
                    0,
                    ds,
                )
                .unwrap()
                .push_constants(
                    self.hiz_pipeline.layout().clone(),
                    0,
                    hiz_reduce::HizPC {
                        src_w: cur_src_w,
                        src_h: cur_src_h,
                        dst_w,
                        dst_h,
                        stage: if is_first { 0 } else { 1 },
                        out_mips: out_mips as u32,
                    },
                )
                .unwrap();
            unsafe {
                builder
                    .dispatch([(dst_w + 15) / 16, (dst_h + 15) / 16, 1])
                    .unwrap();
            }
            base_mip += out_mips;
        }
    }

    /// GPU-Driven Two-Pass Hi-Z Occlusion Culling + Multi-Draw-Indirect render path (Item 2).
    /// Falls back seamlessly to `self.render(...)` when `mdi` is `None` or unsupported.
    pub fn render_with_mdi(
        &mut self,
        before_future: Box<dyn GpuFuture>,
        color_image: Arc<ImageView>,
        depth_image: Arc<ImageView>,
        mvp_data: vs::MVP_Data,
        world_buffers: &GpuWorldBuffers,
        world_info: &WorldInfoGpu,
        sun_data: &SunGpuData,
        shadow_system: &ShadowMapSystem,
        mdi: Option<&SparseMdiData>,
        floating_origin_d: DVec3,
    ) -> Box<dyn GpuFuture> {
        let Some(mdi) = mdi.filter(|m| self.mdi_supported && m.draw_meta_count > 0) else {
            self.has_prev_frame = false;
            return self.render(
                before_future,
                color_image,
                depth_image,
                mvp_data,
                world_buffers,
                world_info,
                sun_data,
                shadow_system,
            );
        };

        let dimensions = color_image.image().extent();
        let (src_w, src_h) = (dimensions[0], dimensions[1]);
        let need_new_hiz = match &self.hiz_pyramid {
            Some(h) => h.src_extent != [src_w, src_h],
            None => true,
        };
        if need_new_hiz {
            self.hiz_pyramid = Some(HizPyramid::new(&self.memory_allocator, src_w, src_h));
            self.has_prev_frame = false;
        }

        // Auto-grow indirect command & occluded index buffers if draw_meta_count grew
        // `pass1_cmds` holds 8 logarithmic Front-to-Back buckets of size `bucket_cap` each!
        if (mdi.draw_meta_count as u64) > self.pass2_cmds.len() {
            let new_cap = (mdi.draw_meta_count as u64).next_power_of_two().max(65_536);
            let alloc_cmds = |cap: u64| {
                Buffer::new_slice::<DrawIndexedIndirectCommand>(
                    self.memory_allocator.clone(),
                    BufferCreateInfo {
                        usage: BufferUsage::STORAGE_BUFFER | BufferUsage::INDIRECT_BUFFER,
                        ..Default::default()
                    },
                    AllocationCreateInfo {
                        memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                        ..Default::default()
                    },
                    cap,
                )
                .expect("Failed to grow MDI cmds")
            };
            self.pass1_cmds = alloc_cmds(new_cap * 8);
            self.pass2_cmds = alloc_cmds(new_cap);
            self.occluded_list = Buffer::new_slice::<u32>(
                self.memory_allocator.clone(),
                BufferCreateInfo {
                    usage: BufferUsage::STORAGE_BUFFER,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                new_cap,
            )
            .expect("Failed to grow occluded_list");
        }
        let max_cmds = self.pass2_cmds.len() as u32;

        let hiz = self.hiz_pyramid.as_ref().unwrap();
        let has_prev_hiz = self.has_prev_frame && hiz.initialized;

        let view_full = Mat4::from_cols_array_2d(&mvp_data.view);
        let proj = Mat4::from_cols_array_2d(&mvp_data.projection);
        let cur_vp = proj * view_full;
        // Reversed-Z Infinite Far: proj[3][2] == near directly!
        let near_est = proj.w_axis.z.abs().max(0.01);
        let bucket_base_d = (near_est * 32.0).max(64.0);
        let cam_rel = [
            mvp_data.camera_pos[0] + mvp_data.camera_pos_lo[0],
            mvp_data.camera_pos[1] + mvp_data.camera_pos_lo[1],
            mvp_data.camera_pos[2] + mvp_data.camera_pos_lo[2],
            bucket_base_d,
        ];
        // Reprojection offset from current Floating Origin into previous Floating Origin:
        // p_prev_rel = p_cur_rel + (cur_origin_d - prev_origin_d)
        let origin_delta = (floating_origin_d - self.prev_origin_d).as_vec3();
        {
            let mut p = self.cull_params.write().unwrap();
            *p = cull_mdi_hiz::CullParams {
                cur_vp: cur_vp.to_cols_array_2d(),
                prev_vp: if has_prev_hiz {
                    self.prev_vp.to_cols_array_2d()
                } else {
                    cur_vp.to_cols_array_2d()
                },
                cam_or_origin: cam_rel,
                dir_or_delta: [origin_delta.x, origin_delta.y, origin_delta.z, 0.0],
                meta: [0, mdi.draw_meta_count, max_cmds, 1],
                hiz_info: [
                    hiz.hiz_w as f32,
                    hiz.hiz_h as f32,
                    (hiz.mip_count.saturating_sub(1)) as f32,
                    1.0e-4,
                ],
            };
        }

        let fb_pass1 = Framebuffer::new(
            self.render_pass.clone(),
            FramebufferCreateInfo {
                attachments: vec![color_image.clone(), depth_image.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let fb_pass2 = Framebuffer::new(
            self.render_pass_load.clone(),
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
            mvp_data,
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
            *world_info,
        )
        .unwrap();
        let page_table_buf = world_buffers
            .sparse_page_table
            .clone()
            .unwrap_or_else(|| self.dummy_page_table.clone());
        let gfx_layout = self.pipeline.layout().set_layouts().first().unwrap();
        let gfx_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            gfx_layout.clone(),
            [
                WriteDescriptorSet::buffer(0, mvp_buffer),
                WriteDescriptorSet::buffer(1, world_buffers.chunk_positions_buffer.clone()),
                WriteDescriptorSet::buffer(2, world_buffers.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(3, world_info_buffer),
                WriteDescriptorSet::buffer(4, sun_buffer),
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

        let cull_ds_pass1 = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.cull_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, mdi.draw_meta.clone()),
                WriteDescriptorSet::buffer(1, world_buffers.chunk_positions_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.pass1_cmds.clone()),
                WriteDescriptorSet::buffer(3, self.cull_counters.clone()),
                WriteDescriptorSet::buffer(4, self.occluded_list.clone()),
                WriteDescriptorSet::image_view_sampler(
                    5,
                    hiz.full_view.clone(),
                    self.hiz_sampler.clone(),
                ),
                WriteDescriptorSet::buffer(6, self.cull_params.clone()),
            ],
            [],
        )
        .unwrap();
        let cull_ds_pass2 = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.cull_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, mdi.draw_meta.clone()),
                WriteDescriptorSet::buffer(1, world_buffers.chunk_positions_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.pass2_cmds.clone()),
                WriteDescriptorSet::buffer(3, self.cull_counters.clone()),
                WriteDescriptorSet::buffer(4, self.occluded_list.clone()),
                WriteDescriptorSet::image_view_sampler(
                    5,
                    hiz.full_view.clone(),
                    self.hiz_sampler.clone(),
                ),
                WriteDescriptorSet::buffer(6, self.cull_params.clone()),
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

        // First-time init of Hi-Z image layout (0.0 = Reversed-Z infinite far plane)
        if !hiz.initialized {
            builder
                .clear_color_image(ClearColorImageInfo {
                    clear_value: [0.0f32, 0.0, 0.0, 0.0].into(),
                    ..ClearColorImageInfo::image(hiz.full_view.image().clone())
                })
                .unwrap();
        }

        // 1) Pass-1 GPU MDI Cull (backface + tight 6-plane frustum + prev-frame Hi-Z)
        let wgs = (mdi.draw_meta_count + 255) / 256;
        builder
            .bind_pipeline_compute(self.cull_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.cull_pipeline.layout().clone(),
                0,
                cull_ds_pass1,
            )
            .unwrap()
            .push_constants(
                self.cull_pipeline.layout().clone(),
                0,
                cull_mdi_hiz::ModePC { mode: 3, has_hiz: 0 },
            )
            .unwrap();
        unsafe {
            builder.dispatch([1, 1, 1]).unwrap();
        }
        builder
            .push_constants(
                self.cull_pipeline.layout().clone(),
                0,
                cull_mdi_hiz::ModePC {
                    mode: 1,
                    has_hiz: if has_prev_hiz { 1 } else { 0 },
                },
            )
            .unwrap();
        unsafe {
            builder.dispatch([wgs.max(1), 1, 1]).unwrap();
        }

        let palette_id = mvp_data.clip_params[3];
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
        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: [dimensions[0] as f32, dimensions[1] as f32],
            depth_range: 0.0..=1.0,
        };

        // 2) Render Pass 1 (Clear): draw only Pass-1 unoccluded chunks!
        builder
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![Some([sky_r, sky_g, sky_b, 1.0].into()), Some(0.0.into())],
                    ..RenderPassBeginInfo::framebuffer(fb_pass1)
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .bind_pipeline_graphics(self.pipeline.clone())
            .unwrap()
            .set_viewport(0, [viewport.clone()].into_iter().collect())
            .unwrap()
            .bind_vertex_buffers(0, self.static_buffers.vertex_buffer.clone())
            .unwrap()
            .bind_vertex_buffers(1, world_buffers.quad_buffer.clone())
            .unwrap()
            .bind_index_buffer(self.static_buffers.index_buffer.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                self.pipeline.layout().clone(),
                0,
                gfx_ds.clone(),
            )
            .unwrap();
        // Draw 8 Front-to-Back distance buckets in strict nearest-first order -> maximal Early-Z rejection!
        let bcap = max_cmds as u64;
        for bi in 0..8u64 {
            let base = bi * bcap;
            unsafe {
                builder
                    .draw_indexed_indirect_count(
                        self.pass1_cmds.clone().slice(base..base + bcap),
                        self.cull_counters.clone().index(16 + bi),
                        max_cmds,
                    )
                    .unwrap();
            }
        }
        builder.end_render_pass(Default::default()).unwrap();

        // 3) Build fresh Hi-Z pyramid from Pass-1 depth buffer!
        self.record_hiz_build(&mut builder, &depth_image, hiz);

        // 4) Pass-2 GPU Disocclusion Catch-Up against fresh Hi-Z (0% popping!)
        if has_prev_hiz {
            builder
                .bind_pipeline_compute(self.cull_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.cull_pipeline.layout().clone(),
                    0,
                    cull_ds_pass2,
                )
                .unwrap()
                .push_constants(
                    self.cull_pipeline.layout().clone(),
                    0,
                    cull_mdi_hiz::ModePC { mode: 4, has_hiz: 1 },
                )
                .unwrap();
            unsafe {
                builder.dispatch([1, 1, 1]).unwrap();
            }
            builder
                .push_constants(
                    self.cull_pipeline.layout().clone(),
                    0,
                    cull_mdi_hiz::ModePC { mode: 2, has_hiz: 1 },
                )
                .unwrap();
            unsafe {
                builder
                    .dispatch_indirect(
                        self.cull_counters
                            .clone()
                            .slice(6..9)
                            .reinterpret::<[vulkano::command_buffer::DispatchIndirectCommand]>(),
                    )
                    .unwrap();
            }
        }

        // 5) Render Pass 2 (Load): draw disoccluded chunks + deep-space sky + volumetric impact glow!
        builder
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![None, None],
                    ..RenderPassBeginInfo::framebuffer(fb_pass2)
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .set_viewport(0, [viewport.clone()].into_iter().collect())
            .unwrap();

        if has_prev_hiz {
            builder
                .bind_pipeline_graphics(self.pipeline.clone())
                .unwrap()
                .bind_vertex_buffers(0, self.static_buffers.vertex_buffer.clone())
                .unwrap()
                .bind_vertex_buffers(1, world_buffers.quad_buffer.clone())
                .unwrap()
                .bind_index_buffer(self.static_buffers.index_buffer.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    self.pipeline.layout().clone(),
                    0,
                    gfx_ds,
                )
                .unwrap();
            unsafe {
                builder
                    .draw_indexed_indirect_count(
                        self.pass2_cmds.clone(),
                        self.cull_counters.clone().index(2),
                        max_cmds,
                    )
                    .unwrap();
            }
        }

        let aspect = (dimensions[0] as f32) / (dimensions[1].max(1) as f32);
        let mut view_rot = view_full;
        view_rot.w_axis = glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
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

            let heat = mvp_data.clip_params[1];
            if mvp_data.clip_params[3] > 5.5 && heat > 0.001 {
                let dt = mvp_data.clip_params[2];
                let imp_pos = glam::Vec3::new(
                    mvp_data.tint_color[0],
                    mvp_data.tint_color[1],
                    mvp_data.tint_color[2],
                );
                let scale_vox = mvp_data.tint_color[3].max(1.0);
                let clip = proj * view_full * imp_pos.extend(1.0);
                let ndc_xy = if clip.w > 0.001 {
                    [clip.x / clip.w, clip.y / clip.w]
                } else {
                    [99.0, 99.0]
                };
                let imp_depth = if clip.w > 0.001 {
                    (clip.z / clip.w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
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
                            camera_pos_scale: [cam_rel[0], cam_rel[1], cam_rel[2], scale_vox],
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
        builder.end_render_pass(Default::default()).unwrap();

        // 6) Final Hi-Z refresh after Pass 2 so next frame sees 100% of Pass 1 + Pass 2 occluders!
        if has_prev_hiz {
            self.record_hiz_build(&mut builder, &depth_image, hiz);
        }

        // 7) Copy 64-byte Hi-Z MDI stats for diagnostics/tests
        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.cull_counters.clone(),
                self.cull_counters_rb.clone(),
            ))
            .unwrap();

        // 8) Depth-occluded optical lens flare post-pass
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
            let edge_fade = 1.0 - ((edge_dist - 0.92) / (1.58 - 0.92)).clamp(0.0, 1.0);
            let edge_fade = edge_fade * edge_fade * (3.0 - 2.0 * edge_fade);
            let horizon_fade = if is_space {
                1.0
            } else {
                ((sun_dir_v.y + 0.05) / 0.25).clamp(0.0, 1.0) * 0.72
            };
            sun_flare_intensity = edge_fade * horizon_fade;
        }
        let impact_flare = impact_flash_source.and_then(|(ndc, peak, depth)| {
            let edge_dist = ndc[0].abs().max(ndc[1].abs());
            let edge_fade = 1.0 - ((edge_dist - 0.95) / (1.60 - 0.95)).clamp(0.0, 1.0);
            let s = (peak * 1.35 * edge_fade * edge_fade).min(1.5);
            if s > 0.01 { Some((ndc, s, depth)) } else { None }
        });
        if sun_flare_intensity > 0.003 || impact_flare.is_some() {
            let post_fb = Framebuffer::new(
                self.post_render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![color_image.clone()],
                    ..Default::default()
                },
            )
            .unwrap();
            let flare_ds = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                self.lens_flare_pipeline.layout().set_layouts()[0].clone(),
                [WriteDescriptorSet::image_view_sampler(
                    0,
                    depth_image,
                    self.depth_sampler.clone(),
                )],
                [],
            )
            .unwrap();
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
                .set_viewport(0, [viewport].into_iter().collect())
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
                            occl_params: [0.0, 0.015, 0.0, 1.0],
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
                            occl_params: [imp_depth, 0.025, imp_depth * 0.04 + 1e-6, 0.0],
                        },
                    )
                    .unwrap();
                unsafe {
                    builder.draw(3, 1, 0, 0).unwrap();
                }
            }
            builder.end_render_pass(Default::default()).unwrap();
        }

        if let Some(h) = self.hiz_pyramid.as_mut() {
            h.initialized = true;
        }
        self.prev_vp = cur_vp;
        self.prev_origin_d = floating_origin_d;
        self.has_prev_frame = true;

        let command_buffer = builder.build().unwrap();
        before_future
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed()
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
                    clear_values: vec![Some([sky_r, sky_g, sky_b, 1.0].into()), Some(0.0.into())],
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
                // In Floating-Origin Clipmap LOD mode (`ao_enabled & 4 != 0`), chunks are camera-relative
                // rather than [0..wx], so draw all non-empty buckets (vertex.glsl does exact backface cull!).
                let is_floating_origin_lod = (batch.world_info.ao_enabled & 4) != 0;
                let cam = [
                    batch.mvp.camera_pos[0] + batch.mvp.camera_pos_lo[0],
                    batch.mvp.camera_pos[1] + batch.mvp.camera_pos_lo[1],
                    batch.mvp.camera_pos[2] + batch.mvp.camera_pos_lo[2],
                ];
                let wx = (batch.world_info.size_x * 32) as f32;
                let wy = (batch.world_info.size_y * 32) as f32;
                let wz = (batch.world_info.size_z * 32) as f32;
                let face_can_be_visible = if is_floating_origin_lod {
                    [true; 6]
                } else {
                    [
                        cam[0] > 0.0,
                        cam[0] < wx,
                        cam[1] > 0.0,
                        cam[1] < wy,
                        cam[2] > 0.0,
                        cam[2] < wz,
                    ]
                };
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
                        0.0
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
                                    first.mvp.camera_pos[0] + first.mvp.camera_pos_lo[0],
                                    first.mvp.camera_pos[1] + first.mvp.camera_pos_lo[1],
                                    first.mvp.camera_pos[2] + first.mvp.camera_pos_lo[2],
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
                                occl_params: [0.0, 0.015, 0.0, 1.0],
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
                                occl_params: [imp_depth, 0.025, imp_depth * 0.04 + 1e-6, 0.0],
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
