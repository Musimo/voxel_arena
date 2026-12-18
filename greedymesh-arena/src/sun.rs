use glam::{Mat4, Vec3, Vec4};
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
        ComputePipeline, GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        compute::ComputePipelineCreateInfo,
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

use crate::shaders::{blur_frag, blur_vert, cull_mdi_hiz, shadow_fs, shadow_vs};
use crate::sparse_voxel::SparseMdiData;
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
    /// Origin subtracted BEFORE `light_space_matrices` to eliminate float32 shadow artifacts at 10M+ coords
    pub shadow_origin: [f32; 4],
    /// Mode 7 (`LunarBombardment`): up to 16 recent player craters (`xyz = world pos, w = radius vox`)
    pub craters_pos_r: [[f32; 4]; 16],
    /// Mode 7 (`LunarBombardment`): 16 crater incandescent heat levels packed into 4 vec4s
    pub craters_heat: [[f32; 4]; 4],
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

            // Camera-relative cascade corners (eliminates float32 cancellation at large world coords!)
            let corners_rel = [
                right * (-xn) + up_v * (-yn) + fwd * prev_split,
                right * ( xn) + up_v * (-yn) + fwd * prev_split,
                right * (-xn) + up_v * ( yn) + fwd * prev_split,
                right * ( xn) + up_v * ( yn) + fwd * prev_split,
                right * (-xf) + up_v * (-yf) + fwd * split,
                right * ( xf) + up_v * (-yf) + fwd * split,
                right * (-xf) + up_v * ( yf) + fwd * split,
                right * ( xf) + up_v * ( yf) + fwd * split,
            ];

            let center = corners_rel.iter().sum::<Vec3>() / 8.0;

            // Bounding sphere radius — rotation-invariant, устраняет swimming
            let radius = corners_rel.iter()
                .map(|c| (*c - center).length())
                .fold(0.0f32, f32::max);

            let light_dist = (split * 2.0).max(self.shadow_radius * 2.0);
            let light_pos = center + sun_dir * light_dist;
            let light_view = Mat4::look_to_rh(light_pos, -sun_dir, up);

            // Project center into light space for centering
            let ls_center = light_view * Vec4::new(center.x, center.y, center.z, 1.0);

            // Z-range still from actual corners (depth precision)
            let mut min_ls_z = f32::MAX;
            let mut max_ls_z = f32::MIN;
            for cw in &corners_rel {
                let lz = (light_view * Vec4::new(cw.x, cw.y, cw.z, 1.0)).z;
                min_ls_z = min_ls_z.min(lz);
                max_ls_z = max_ls_z.max(lz);
            }

            let border = 10.0;
            let near_ls = ((-max_ls_z) - border).max(0.1);
            let far_ls = ((-min_ls_z) + border).max(near_ls + 1.0);

            let hs = radius + border;

            let ortho = Mat4::orthographic_rh(
                ls_center.x - hs, ls_center.x + hs,
                ls_center.y - hs, ls_center.y + hs,
                near_ls, far_ls,
            );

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
            shadow_origin: [camera_pos.x, camera_pos.y, camera_pos.z, 0.0],
            craters_pos_r: [[0.0; 4]; 16],
            craters_heat: [[0.0; 4]; 4],
        };
        self.cached_data = Some(data);
        data
    }

    /// Tight single-cascade orthographic shadow frustum fitted directly around a 3D model volume.
    /// Built around `Vec3::ZERO` (with `shadow_origin = center`) -> ZERO f32 cancellation even at 32M+ coords!
    pub fn gpu_data_model(&self, center: Vec3, radius: f32) -> SunGpuData {
        let sun_dir = self.direction();
        let up = if sun_dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let hs = (radius * 1.18).max(32.0);
        let light_dist = hs * 2.5;
        let light_view = Mat4::look_to_rh(sun_dir * light_dist, -sun_dir, up);
        let near_ls = (hs * 0.05).max(0.1);
        let far_ls = (hs * 5.0).max(near_ls + 10.0);

        let sm = SHADOW_MAP_SIZE as f32;
        let ortho = Mat4::orthographic_rh(-hs, hs, -hs, hs, near_ls, far_ls);

        let mat = (ortho * light_view).to_cols_array_2d();
        SunGpuData {
            light_space_matrices: [mat, mat, mat],
            sun_direction: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            sun_color: [1.0, 0.95, 0.85, 1.0],
            // Single cascade covers the entire model volume -> 0 cascade blending overhead in fragment.glsl!
            cascade_splits: [1.0e30, 1.0e30, 1.0e30, 1.0e30],
            shadow_map_size: sm,
            shadow_bias: self.shadow_bias,
            shadow_strength: self.shadow_strength,
            sun_intensity: self.elevation.sin().max(0.05),
            extra_body: [0.0; 4],
            shadow_origin: [center.x, center.y, center.z, 0.0],
            craters_pos_r: [[0.0; 4]; 16],
            craters_heat: [[0.0; 4]; 4],
        }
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
    initialized_all_cascades: bool,

    // GPU-Driven Shadow Ortho MDI Culler (Item 2)
    mdi_supported: bool,
    cull_pipeline: Arc<ComputePipeline>,
    shadow_cmds_buf: Subbuffer<[DrawIndexedIndirectCommand]>,
    shadow_cull_counters: Subbuffer<[u32]>,
    shadow_cull_counters_rb: Subbuffer<[u32]>,
    shadow_dummy_occ: Subbuffer<[u32]>,
    shadow_dummy_hiz: Arc<ImageView>,
    shadow_hiz_sampler: Arc<Sampler>,
    shadow_cull_params: [Subbuffer<cull_mdi_hiz::CullParams>; 3],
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

        // GPU-Driven Shadow Ortho MDI Culling resources
        let mdi_supported = device.enabled_features().multi_draw_indirect
            && device.enabled_features().draw_indirect_count;
        let cull_pipeline = {
            let shader = cull_mdi_hiz::load(device.clone()).expect("Failed to load cull_mdi_hiz");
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
        let shadow_cmds_buf = Buffer::new_slice::<DrawIndexedIndirectCommand>(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::INDIRECT_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            65_536,
        )
        .expect("Failed to allocate shadow_cmds_buf");
        let shadow_cull_counters = Buffer::new_slice::<u32>(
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
            16,
        )
        .expect("Failed to allocate shadow_cull_counters");
        let shadow_cull_counters_rb = Buffer::from_iter(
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
            [0u32; 16],
        )
        .expect("Failed to allocate shadow_cull_counters_rb");
        let shadow_dummy_occ = Buffer::new_slice::<u32>(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            1,
        )
        .expect("Failed to allocate shadow_dummy_occ");
        let shadow_dummy_hiz_img = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::R32_SFLOAT,
                extent: [1, 1, 1],
                usage: ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .expect("Failed to allocate shadow_dummy_hiz");
        {
            let mut b = AutoCommandBufferBuilder::primary(
                command_buffer_allocator.clone(),
                queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();
            b.clear_color_image(ClearColorImageInfo {
                clear_value: [1.0f32, 0.0, 0.0, 0.0].into(),
                ..ClearColorImageInfo::image(shadow_dummy_hiz_img.clone())
            })
            .unwrap();
            vulkano::sync::now(device.clone())
                .then_execute(queue.clone(), b.build().unwrap())
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
        }
        let shadow_dummy_hiz = ImageView::new_default(shadow_dummy_hiz_img).unwrap();
        let shadow_hiz_sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .unwrap();
        let make_cull_ubo = || {
            Buffer::from_data(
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
                    hiz_info: [1.0, 1.0, 0.0, 0.0],
                },
            )
            .expect("Failed to allocate shadow_cull_params")
        };
        let shadow_cull_params = [make_cull_ubo(), make_cull_ubo(), make_cull_ubo()];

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
            initialized_all_cascades: false,
            mdi_supported,
            cull_pipeline,
            shadow_cmds_buf,
            shadow_cull_counters,
            shadow_cull_counters_rb,
            shadow_dummy_occ,
            shadow_dummy_hiz,
            shadow_hiz_sampler,
            shadow_cull_params,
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
                    // Exact analytical directional backface culling runs in shadow_vertex.glsl + 6-face buckets
                    cull_mode: CullMode::None,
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

    /// Read last shadow MDI cull stats `(surviving_draws, surviving_quads)` after GPU fence completes.
    pub fn last_shadow_mdi_stats(&self) -> (u32, u32) {
        let g = self.shadow_cull_counters_rb.read().unwrap();
        (g[0], g[3])
    }

    pub fn render_shadow_map(
        &mut self,
        before_future: Box<dyn GpuFuture>,
        world_buffers: &GpuWorldBuffers,
        sun_data: &SunGpuData,
        static_vertex_buffer: Subbuffer<[QuadVertex]>,
        static_index_buffer: Subbuffer<[u16]>,
        active_cascades: usize,
    ) -> Box<dyn GpuFuture> {
        self.render_shadow_map_with_mdi(
            before_future,
            world_buffers,
            sun_data,
            static_vertex_buffer,
            static_index_buffer,
            active_cascades,
            None,
        )
    }

    pub fn render_shadow_map_with_mdi(
        &mut self,
        before_future: Box<dyn GpuFuture>,
        world_buffers: &GpuWorldBuffers,
        sun_data: &SunGpuData,
        static_vertex_buffer: Subbuffer<[QuadVertex]>,
        static_index_buffer: Subbuffer<[u16]>,
        active_cascades: usize,
        mdi: Option<&SparseMdiData>,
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
        // First frame transitions all 3 array layers cleanly; subsequent Model-mode frames render only 1 cascade!
        let cascade_count = if !self.initialized_all_cascades {
            self.initialized_all_cascades = true;
            NUM_CASCADES as usize
        } else {
            active_cascades.clamp(1, NUM_CASCADES as usize)
        };

        let sd = sun_data.sun_direction;
        let sun_face_visible = [
            sd[0] > 0.0,
            sd[0] < 0.0,
            sd[1] > 0.0,
            sd[1] < 0.0,
            sd[2] > 0.0,
            sd[2] < 0.0,
        ];

        let use_mdi = self.mdi_supported
            && mdi.map(|m| m.draw_meta_count > 0).unwrap_or(false);
        if let Some(m) = mdi {
            if use_mdi && (m.draw_meta_count as u64) > self.shadow_cmds_buf.len() {
                let new_cap = (m.draw_meta_count as u64).next_power_of_two().max(65_536);
                self.shadow_cmds_buf = Buffer::new_slice::<DrawIndexedIndirectCommand>(
                    self.memory_allocator.clone(),
                    BufferCreateInfo {
                        usage: BufferUsage::STORAGE_BUFFER | BufferUsage::INDIRECT_BUFFER,
                        ..Default::default()
                    },
                    AllocationCreateInfo {
                        memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                        ..Default::default()
                    },
                    new_cap,
                )
                .expect("Failed to grow shadow_cmds_buf");
            }
        }
        let max_cmds = self.shadow_cmds_buf.len() as u32;

        for i in 0..cascade_count {
            let blur_radius: u32 = match i {
                0 => 1,
                1 => 3,
                _ => 5,
            };
            let do_double_pass = i >= 2;

            let light_mvp = shadow_vs::LightMVP {
                light_space_matrix: sun_data.light_space_matrices[i],
                sun_dir: sun_data.sun_direction,
                shadow_origin: sun_data.shadow_origin,
            };

            if let Some(m) = mdi.filter(|_| use_mdi) {
                {
                    let mut p = self.shadow_cull_params[i].write().unwrap();
                    *p = cull_mdi_hiz::CullParams {
                        cur_vp: sun_data.light_space_matrices[i],
                        prev_vp: Mat4::IDENTITY.to_cols_array_2d(),
                        cam_or_origin: sun_data.shadow_origin,
                        dir_or_delta: sun_data.sun_direction,
                        meta: [0, m.draw_meta_count, max_cmds, 0],
                        hiz_info: [1.0, 1.0, 0.0, 0.0],
                    };
                }
                let cull_ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.cull_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, m.draw_meta.clone()),
                        WriteDescriptorSet::buffer(1, world_buffers.chunk_positions_buffer.clone()),
                        WriteDescriptorSet::buffer(2, self.shadow_cmds_buf.clone()),
                        WriteDescriptorSet::buffer(3, self.shadow_cull_counters.clone()),
                        WriteDescriptorSet::buffer(4, self.shadow_dummy_occ.clone()),
                        WriteDescriptorSet::image_view_sampler(
                            5,
                            self.shadow_dummy_hiz.clone(),
                            self.shadow_hiz_sampler.clone(),
                        ),
                        WriteDescriptorSet::buffer(6, self.shadow_cull_params[i].clone()),
                    ],
                    [],
                )
                .unwrap();
                builder
                    .bind_pipeline_compute(self.cull_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.cull_pipeline.layout().clone(),
                        0,
                        cull_ds,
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
                        cull_mdi_hiz::ModePC { mode: 0, has_hiz: 0 },
                    )
                    .unwrap();
                let wgs = (m.draw_meta_count + 255) / 256;
                unsafe {
                    builder.dispatch([wgs.max(1), 1, 1]).unwrap();
                }
            }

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

            if use_mdi {
                unsafe {
                    builder
                        .draw_indexed_indirect_count(
                            self.shadow_cmds_buf.clone(),
                            self.shadow_cull_counters.clone().index(0),
                            max_cmds,
                        )
                        .unwrap();
                }
            } else if let Some(ranges) = world_buffers.face_ranges {
                // When 6-face buckets are available (Sparse Mode 7), skip the 3 back-facing face buckets
                // completely on CPU -> 50% of quads NEVER enter the GPU input assembler!
                for f in 0..6 {
                    let (first, count) = ranges[f];
                    if sun_face_visible[f] && count > 0 {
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

            builder.end_render_pass(Default::default()).unwrap();

            if use_mdi && i == 0 {
                builder
                    .copy_buffer(CopyBufferInfo::buffers(
                        self.shadow_cull_counters.clone(),
                        self.shadow_cull_counters_rb.clone(),
                    ))
                    .unwrap();
            }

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
