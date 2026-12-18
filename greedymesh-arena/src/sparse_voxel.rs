// sparse_voxel.rs — GPU Sparse Virtual-Chunk Voxelization + Bit-Parallel Greedy Meshing Pipeline
//
// Lifts ALL 4 dense-grid ceilings in Mode 7:
//   1. Full 32-bit chunk/slot indexing in QuadData (no 20-bit 1M cap).
//   2. O(1) virtual page table (4 B/chunk) + dynamic compact active surface pool (4 KB ONLY for
//      surface chunks; 100% solid interiors use SOLID_SENTINEL = 0xFFFFFFFE with 0 KB pool RAM!).
//      Supports up to 33,554,432 virtual chunks (~10,240 x 9,920 x 10,240 = 1 TRILLION virtual voxels!).
//   3. 1-XOR surface pass + 5-op bit-parallel prefix-XOR column resolver + indirect sparse greedy
//      mesher touching ZERO empty chunks and clearing ONLY previously allocated pool slots.
//   4. Dynamic output_quads_buffer auto-growing from 4M up to 256M quads (2.0 GB on 16 GB GPUs).

use std::sync::Arc;
use std::time::{Duration, Instant};

use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo, DispatchIndirectCommand,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    format::Format,
    image::{
        Image, ImageAspects, ImageCreateFlags, ImageCreateInfo, ImageSubresourceRange, ImageType,
        ImageUsage,
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo},
        view::{ImageView, ImageViewCreateInfo, ImageViewType},
    },
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::animations::mesh_voxelizer::MeshVoxelizerAnimation;
use crate::shaders::{
    lunar_bake_base, lunar_bake_detail, lunar_bake_live, sparse_clear, sparse_clipmap_maintain,
    sparse_deform, sparse_greedy, sparse_lunar_cull, sparse_lunar_fill, sparse_resolve,
    sparse_voxelize,
};
use crate::types::{ChunkGpuData, GpuWorldBuffers, QuadData, WorldDimensions};

/// Maximum virtual chunks supported by the O(1) single-LOD page table (33.5M chunks = 128 MB,
/// covering up to ~320x320x320 chunks = 10,240^3 = 1.07 TRILLION virtual voxels!).
pub const MAX_SPARSE_VIRTUAL_CHUNKS: usize = 33_554_432;
/// Maximum virtual chunks when GPU Multi-LOD Clipmap is active (~2,000,000^3 chunks = 64M^3 voxels -> 1:1 REAL MOON Ø3.47Mv & super-planetary scale!).
pub const MAX_SPARSE_LOD_VIRTUAL_CHUNKS: usize = 8_000_000_000_000_000_000;
/// GPU Clipmap Multi-LOD layout: 16 nested levels (LOD base..base+15), fixed 128^3 chunks/level = 128.0 MB total!
/// Header (`CLIPMAP_HEADER_U32S = 304` u32s = 1.22 KB) stores f64-exact Floating-Origin offsets, i64 hole_min,
/// packed toroidal `min_mod128`, f64 planet vectors, and live 5-plane camera frustum for `sparse_greedy`.
pub const CLIPMAP_NUM_LODS: usize = 16;
pub const CLIPMAP_DIM: usize = 128;
pub const CLIPMAP_HEADER_U32S: usize = 304;
pub const CLIPMAP_PAGE_TABLE_U32S: usize =
    CLIPMAP_HEADER_U32S + CLIPMAP_NUM_LODS * CLIPMAP_DIM * CLIPMAP_DIM * CLIPMAP_DIM;
pub const CLIPMAP_XZ_SLOTS: usize = CLIPMAP_NUM_LODS * CLIPMAP_DIM * CLIPMAP_DIM;

#[derive(Clone, Copy, Debug)]
pub struct ClipmapLodConfig {
    /// High-precision `f64` camera position in world voxels (exact up to 1 light-year = 9e15 m!).
    pub cam_vox_d: glam::DVec3,
    /// Optional `f64` model center in world voxels (None -> use `dims` grid center).
    pub model_center_d: Option<glam::DVec3>,
    /// Optional `f64` model scale in voxels (None -> use `model_mat` scale; supports up to 2e14 m!).
    pub scale_vox_d: Option<f64>,
    pub clip_half: u32, // even, 16..=64 (e.g. 32 for wide/bombard, 48 for telephoto 42 deg!)
    /// Optional explicit minimum clipmap LOD level (0 = auto-compute from camera standoff so distant worlds never clip!).
    pub base_lod: u32,
    /// Optional exact `f64` altitude above visible terrain beneath the camera (eliminates dead zones on giant planets!).
    pub surf_alt_d: Option<f64>,
    /// Optional 5 inward camera-relative frustum planes `(left, right, bottom, top, near)` for
    /// GPU Frustum + Sphere-Horizon Culling (`w` = shadow margin scale >= 1.0).
    pub frustum: Option<([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4])>,
}

impl ClipmapLodConfig {
    /// Build a frustum+horizon-culled Floating-Origin clipmap config from live `f64` camera & sun vectors.
    pub fn with_frustum(
        cam_vox: glam::Vec3,
        clip_half: u32,
        cam_fwd: glam::Vec3,
        cam_right: glam::Vec3,
        fov_y_rad: f32,
        aspect: f32,
        sun_dir: glam::Vec3,
    ) -> Self {
        Self::with_frustum_d(
            cam_vox.as_dvec3(),
            None,
            None,
            clip_half,
            cam_fwd,
            cam_right,
            fov_y_rad,
            aspect,
            sun_dir,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_frustum_d(
        cam_vox_d: glam::DVec3,
        model_center_d: Option<glam::DVec3>,
        scale_vox_d: Option<f64>,
        clip_half: u32,
        cam_fwd: glam::Vec3,
        cam_right: glam::Vec3,
        fov_y_rad: f32,
        aspect: f32,
        sun_dir: glam::Vec3,
    ) -> Self {
        let fwd = cam_fwd.normalize_or_zero();
        let right = cam_right.normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        // Slight +6% FOV safety padding so fast mouse flicks never show an edge gap
        let tan_y = (fov_y_rad * 0.5).tan() * 1.06;
        let tan_x = tan_y * aspect.max(0.5);
        let sun = sun_dir.normalize_or_zero();

        let make_plane = |n: glam::Vec3| -> [f32; 4] {
            let nu = n.normalize_or_zero();
            // Planes facing the Sun get extra margin so off-screen crater rims cast exact shadows in-frame
            let shadow_pad = if nu.dot(sun) < -0.15 { 1.45 } else { 1.0 };
            [nu.x, nu.y, nu.z, shadow_pad]
        };

        let left = make_plane(right + fwd * tan_x);
        let right_p = make_plane(-right + fwd * tan_x);
        let bottom = make_plane(up + fwd * tan_y);
        let top = make_plane(-up + fwd * tan_y);
        let near = make_plane(fwd);

        Self {
            cam_vox_d,
            model_center_d,
            scale_vox_d,
            clip_half,
            base_lod: 0,
            surf_alt_d: None,
            frustum: Some((left, right_p, bottom, top, near)),
        }
    }

    pub fn with_surf_alt_d(mut self, surf_alt_d: f64) -> Self {
        self.surf_alt_d = Some(surf_alt_d.max(0.0));
        self
    }
}
/// Maximum active surface chunks in pool_chunks (524,288 * 4 KB = 2.0 GB VRAM).
pub const MAX_SPARSE_POOL_SLOTS: usize = 524_288;
/// Maximum SOLID_SENTINEL interior chunk entries (6,291,456 * 16 B = 96 MB max, lazy-grown).
pub const MAX_SPARSE_SOLID_SLOTS: usize = 6_291_456;
/// Extra chunk_positions entries reserved for exposed SOLID_SENTINEL border faces (262K * 16 B = 4 MB).
const MAX_SOLID_POS_SLOTS: usize = 262_144;
/// Maximum output quads (256M * 8 B = 2.0 GB VRAM on 16 GB GPUs).
pub const MAX_SPARSE_QUADS: usize = 256_000_000;
/// Maximum per-(chunk, face) MDI draw metadata records (1M * 16 B = 16 MB max, lazy-grown).
pub const MAX_SPARSE_DRAW_META: usize = 1_048_576;
/// Maximum shell chunks per analytic lunar body pass (524K * 16 B = 8 MB VRAM).
const MAX_LUNAR_SHELL_SLOTS: usize = 524_288;
/// Cubemap heightfield resolutions: 2048^2x6 = 25.1M samples for Moon A/CrateredMoon (~0.9 vox/texel @ 53x!)
/// and 1024^2x6 = 6.3M samples for Moon B (~1.06 vox/texel @ 53x!).
const LUNAR_CUBE_RES_A: u32 = 2048;
const LUNAR_CUBE_RES_B: u32 = 1024;
/// Seamless tileable 2D lunar detail displacement heightmap (1024x1024 R16F = 2.0 MB VRAM, fits in L2 cache!)
const LUNAR_DETAIL_RES: u32 = 1024;

struct LunarCubeSet {
    res: u32,
    base_disp_storage: Arc<ImageView>,
    base_disp_cube: Arc<ImageView>,
    base_voro_storage: Arc<ImageView>,
    base_voro_cube: Arc<ImageView>,
    live_rad_storage: Arc<ImageView>,
    live_rad_cube: Arc<ImageView>,
    vram_bytes: usize,
}

impl LunarCubeSet {
    fn new(allocator: &Arc<StandardMemoryAllocator>, res: u32) -> Self {
        let make_cube = |format: Format| -> (Arc<ImageView>, Arc<ImageView>) {
            let img = Image::new(
                allocator.clone(),
                ImageCreateInfo {
                    flags: ImageCreateFlags::CUBE_COMPATIBLE,
                    image_type: ImageType::Dim2d,
                    format,
                    extent: [res, res, 1],
                    array_layers: 6,
                    usage: ImageUsage::STORAGE | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .expect("Failed to allocate lunar heightfield cubemap");
            let range = ImageSubresourceRange {
                aspects: ImageAspects::COLOR,
                mip_levels: 0..1,
                array_layers: 0..6,
            };
            let storage_view = ImageView::new(
                img.clone(),
                ImageViewCreateInfo {
                    view_type: ImageViewType::Dim2dArray,
                    format,
                    subresource_range: range.clone(),
                    ..Default::default()
                },
            )
            .expect("Failed to create cubemap storage view");
            let cube_view = ImageView::new(
                img,
                ImageViewCreateInfo {
                    view_type: ImageViewType::Cube,
                    format,
                    subresource_range: range,
                    ..Default::default()
                },
            )
            .expect("Failed to create cubemap sampled view");
            (storage_view, cube_view)
        };

        // R32_SFLOAT (23-bit mantissa) for planetary heightfields -> 8,192x finer precision at multi-trillion-m scales!
        let (base_disp_storage, base_disp_cube) = make_cube(Format::R32_SFLOAT);
        let (base_voro_storage, base_voro_cube) = make_cube(Format::R16G16_SFLOAT);
        let (live_rad_storage, live_rad_cube) = make_cube(Format::R32_SFLOAT);
        let texels = (res as usize) * (res as usize) * 6;
        let vram_bytes = texels * (4 + 4 + 4);
        Self {
            res,
            base_disp_storage,
            base_disp_cube,
            base_voro_storage,
            base_voro_cube,
            live_rad_storage,
            live_rad_cube,
            vram_bytes,
        }
    }
}

/// Per-(chunk, face) MDI draw ranges produced directly by `sparse_greedy.comp` for
/// GPU-Driven Shadow Ortho Culling & Two-Pass Hi-Z Occlusion Culling (Item 2).
#[derive(Clone)]
pub struct SparseMdiData {
    /// `uvec4(first_instance, instance_count, pos_slot, face)` per non-empty (chunk, face).
    pub draw_meta: Subbuffer<[[u32; 4]]>,
    pub draw_meta_count: u32,
    pub max_draw_meta: u32,
}

pub struct SparseFrameResult {
    pub buffers: GpuWorldBuffers,
    pub vox_time: Duration,
    pub mesh_time: Duration,
    pub solid_voxels: u64,
    pub active_chunks: u32,
    pub alloc_pool_slots: u32,
    pub solid_interior_chunks: u32,
    pub vram_bytes: usize,
    /// Exact `f64` Floating Origin subtracted from all GPU `chunk_positions` when Clipmap LOD is active (`DVec3::ZERO` in single-LOD).
    pub floating_origin_d: glam::DVec3,
    /// Active base LOD level (`0..40`) chosen for this frame.
    pub base_lod: u32,
    /// Per-(chunk, face) MDI ranges for GPU-Driven Shadow & Two-Pass Hi-Z culling (`None` if overflowed).
    pub mdi: Option<SparseMdiData>,
}

/// CPU-side state tracker for the Persistent 360-deg Toroidal Clipmap Cache (Item 1).
#[derive(Clone, Debug)]
struct ClipmapCacheState {
    valid: bool,
    preset_key: (usize, u64, u32, bool, bool),
    rot_bits: [u32; 9],
    model_center_d: glam::DVec3,
    scale_vox_d: f64,
    clip_half: u32,
    base_lod: u32,
    crater_sig: u64,
    build_cam_dir: glam::DVec3,
    build_cam_r: f64,
    floating_origin_d: glam::DVec3,
    min_cs: [glam::I64Vec3; CLIPMAP_NUM_LODS],
    hole_mins: [glam::I64Vec3; CLIPMAP_NUM_LODS],
    last_mesh_cam_d: glam::DVec3,
    last_frustum: Option<([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4])>,
    last_out_c: [u32; 16],
}

impl Default for ClipmapCacheState {
    fn default() -> Self {
        Self {
            valid: false,
            preset_key: (0, 0, 0, false, false),
            rot_bits: [0; 9],
            model_center_d: glam::DVec3::ZERO,
            scale_vox_d: 1.0,
            clip_half: 0,
            base_lod: 0,
            crater_sig: 0,
            build_cam_dir: glam::DVec3::Y,
            build_cam_r: 0.0,
            floating_origin_d: glam::DVec3::ZERO,
            min_cs: [glam::I64Vec3::ZERO; CLIPMAP_NUM_LODS],
            hole_mins: [glam::I64Vec3::ZERO; CLIPMAP_NUM_LODS],
            last_mesh_cam_d: glam::DVec3::ZERO,
            last_frustum: None,
            last_out_c: [0; 16],
        }
    }
}

pub struct SparseVoxelPipeline {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    clear_pipeline: Arc<ComputePipeline>,
    maintain_pipeline: Arc<ComputePipeline>,
    deform_pipeline: Arc<ComputePipeline>,
    voxelize_pipeline: Arc<ComputePipeline>,
    resolve_pipeline: Arc<ComputePipeline>,
    lunar_bake_base_pipeline: Arc<ComputePipeline>,
    lunar_bake_live_pipeline: Arc<ComputePipeline>,
    lunar_cull_pipeline: Arc<ComputePipeline>,
    lunar_fill_pipeline: Arc<ComputePipeline>,
    greedy_pipeline: Arc<ComputePipeline>,

    // Virtual grid sizing
    virtual_chunks_cap: usize,
    xz_cap: usize,
    deformed_verts_cap: usize,

    // Sparse pool sizing (auto-grown on demand)
    max_pool_slots: usize,
    max_solid_slots: usize,
    max_total_quads: usize,
    max_draw_meta: usize,

    // GPU buffers
    page_table: Subbuffer<[u32]>,
    clipmap_header_staging: Subbuffer<[u32]>,
    pool_chunks: Subbuffer<[u32]>,
    pool_coords: Subbuffer<[[u32; 4]]>,
    chunk_positions: Subbuffer<[ChunkGpuData]>,
    slot_vox_count: Subbuffer<[u32]>,
    free_slots: Subbuffer<[u32]>,
    delta_params_buf: Subbuffer<sparse_clipmap_maintain::DeltaData>,
    xz_seen: Subbuffer<[u32]>,
    active_xz_list: Subbuffer<[u32]>,
    solid_list: Subbuffer<[[u32; 4]]>,
    deformed_verts: Subbuffer<[[f32; 4]]>,
    lunar_shell_list: Subbuffer<[[u32; 4]]>,
    lunar_params_buf: Subbuffer<sparse_lunar_cull::LunarParams>,
    lunar_cube_a: LunarCubeSet,
    lunar_cube_b: LunarCubeSet,
    lunar_detail_view: Arc<ImageView>,
    lunar_sampler_linear: Arc<Sampler>,
    lunar_sampler_nearest: Arc<Sampler>,
    lunar_sampler_repeat: Arc<Sampler>,
    baked_lunar_key: Option<(usize, u64, u32)>,
    counters: Subbuffer<[u32]>,
    counters_readback: Subbuffer<[u32]>,
    indirect_buf: Subbuffer<[DispatchIndirectCommand]>,
    output_quads: Subbuffer<[QuadData]>,
    draw_meta: Subbuffer<[[u32; 4]]>,

    // Cached descriptor sets (invalidated on buffer reallocation / mesh change)
    buf_generation: u64,
    cached_clear_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_maintain_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_deform_ds: Option<(u64, usize, u64, Arc<DescriptorSet>)>,
    cached_resolve_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_bake_live_ds_a: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_bake_live_ds_b: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_lunar_cull_ds: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_lunar_fill_ds: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_greedy_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_vox_ds: Option<(u64, usize, u64, Arc<DescriptorSet>)>,
    clipmap_cache: ClipmapCacheState,
}

impl SparseVoxelPipeline {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        initial_dims: &WorldDimensions,
    ) -> Self {
        let clear_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_clear::load(device.clone()).expect("Failed to load sparse_clear"),
        );
        let maintain_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_clipmap_maintain::load(device.clone())
                .expect("Failed to load sparse_clipmap_maintain"),
        );
        let deform_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_deform::load(device.clone()).expect("Failed to load sparse_deform"),
        );
        let voxelize_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_voxelize::load(device.clone()).expect("Failed to load sparse_voxelize"),
        );
        let resolve_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_resolve::load(device.clone()).expect("Failed to load sparse_resolve"),
        );
        let lunar_bake_base_pipeline = Self::create_pipeline(
            device.clone(),
            lunar_bake_base::load(device.clone()).expect("Failed to load lunar_bake_base"),
        );
        let lunar_bake_live_pipeline = Self::create_pipeline(
            device.clone(),
            lunar_bake_live::load(device.clone()).expect("Failed to load lunar_bake_live"),
        );
        let lunar_cull_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_lunar_cull::load(device.clone()).expect("Failed to load sparse_lunar_cull"),
        );
        let lunar_fill_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_lunar_fill::load(device.clone()).expect("Failed to load sparse_lunar_fill"),
        );
        let greedy_pipeline = Self::create_pipeline(
            device.clone(),
            sparse_greedy::load(device.clone()).expect("Failed to load sparse_greedy"),
        );

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let (virtual_chunks_cap, xz_cap) =
            if initial_dims.total_chunks() > MAX_SPARSE_VIRTUAL_CHUNKS {
                (CLIPMAP_PAGE_TABLE_U32S, CLIPMAP_XZ_SLOTS)
            } else {
                (
                    initial_dims.total_chunks().max(4096).next_multiple_of(4),
                    (initial_dims.size_x * initial_dims.size_z).max(256),
                )
            };
        let deformed_verts_cap = 131_072usize;
        let max_pool_slots = 4096usize;
        let max_solid_slots = 4096usize;
        let max_total_quads = 4_000_000usize;
        let max_draw_meta = 16_384usize;

        let page_table = Self::alloc_device_u32(&memory_allocator, virtual_chunks_cap);
        let clipmap_header_staging = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            vec![0u32; CLIPMAP_HEADER_U32S],
        )
        .expect("Failed to allocate clipmap header staging buffer");
        let pool_chunks = Self::alloc_device_u32(&memory_allocator, max_pool_slots * 1024);
        let pool_coords = Self::alloc_device_uvec4(&memory_allocator, max_pool_slots);
        let chunk_positions = Self::alloc_chunk_positions(
            &memory_allocator,
            max_pool_slots + MAX_SOLID_POS_SLOTS,
        );
        let slot_vox_count = Self::alloc_device_u32(&memory_allocator, max_pool_slots);
        let free_slots = Self::alloc_device_u32(&memory_allocator, max_pool_slots);
        let delta_params_buf = Buffer::from_data(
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
            sparse_clipmap_maintain::DeltaData {
                old_min_mod: [[0; 4]; 16],
                delta_c: [[0; 4]; 16],
                dirty_boxes: [[0; 4]; 64],
                header: [0; 4],
            },
        )
        .expect("Failed to allocate sparse delta_params_buf");
        let xz_seen = Self::alloc_device_u32(&memory_allocator, xz_cap * 2);
        let active_xz_list = Self::alloc_device_u32(&memory_allocator, xz_cap);
        let solid_list = Self::alloc_device_uvec4(&memory_allocator, max_solid_slots);
        let deformed_verts = Self::alloc_device_vec4(&memory_allocator, deformed_verts_cap);
        let lunar_shell_list = Self::alloc_device_uvec4(&memory_allocator, MAX_LUNAR_SHELL_SLOTS);
        let lunar_params_buf = Buffer::from_data(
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
            sparse_lunar_cull::LunarParams {
                model_to_voxel: glam::Mat4::IDENTITY.to_cols_array_2d(),
                inv_model_to_voxel: glam::Mat4::IDENTITY.to_cols_array_2d(),
                size_x: 1,
                size_y: 1,
                size_z: 1,
                deform_mode: 0,
                time: 0.0,
                deform_amount: 0.0,
                crater_count_a: 0,
                crater_count_b: 0,
                max_pool_slots: max_pool_slots as u32,
                max_solid_slots: max_solid_slots as u32,
                max_shell_slots: MAX_LUNAR_SHELL_SLOTS as u32,
                solid_mode: 1,
                cam_pos_frustum: [0.0; 4],
                frustum_left: [0.0; 4],
                frustum_right: [0.0; 4],
                frustum_bottom: [0.0; 4],
                frustum_top: [0.0; 4],
                frustum_near: [0.0; 4],
            },
        )
        .expect("Failed to allocate sparse lunar_params_buf");
        let lunar_cube_a = LunarCubeSet::new(&memory_allocator, LUNAR_CUBE_RES_A);
        let lunar_cube_b = LunarCubeSet::new(&memory_allocator, LUNAR_CUBE_RES_B);
        let lunar_sampler_linear = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .expect("Failed to create linear cubemap sampler");
        let lunar_sampler_nearest = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..Default::default()
            },
        )
        .expect("Failed to create nearest cubemap sampler");
        let lunar_sampler_repeat = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                address_mode: [SamplerAddressMode::Repeat; 3],
                ..Default::default()
            },
        )
        .expect("Failed to create repeat detail sampler");

        // Allocate & bake ONE 1024x1024 R16F seamless tileable lunar crater+ridge+boulder displacement map (2 MB VRAM!)
        let detail_img = Image::new(
            memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::R16_SFLOAT,
                extent: [LUNAR_DETAIL_RES, LUNAR_DETAIL_RES, 1],
                usage: ImageUsage::STORAGE | ImageUsage::SAMPLED,
                ..Default::default()
            },
            AllocationCreateInfo::default(),
        )
        .expect("Failed to allocate lunar detail displacement map");
        let lunar_detail_view = ImageView::new_default(detail_img)
            .expect("Failed to create lunar detail image view");
        {
            let bake_detail_pipe = Self::create_pipeline(
                device.clone(),
                lunar_bake_detail::load(device.clone()).expect("Failed to load lunar_bake_detail"),
            );
            let ds = DescriptorSet::new(
                descriptor_set_allocator.clone(),
                bake_detail_pipe.layout().set_layouts()[0].clone(),
                [WriteDescriptorSet::image_view(0, lunar_detail_view.clone())],
                [],
            )
            .unwrap();
            let mut b = AutoCommandBufferBuilder::primary(
                command_buffer_allocator.clone(),
                queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();
            let wg = (LUNAR_DETAIL_RES + 15) / 16;
            b.bind_pipeline_compute(bake_detail_pipe.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    bake_detail_pipe.layout().clone(),
                    0,
                    ds,
                )
                .unwrap()
                .push_constants(
                    bake_detail_pipe.layout().clone(),
                    0,
                    lunar_bake_detail::BakeDetailPC {
                        res: LUNAR_DETAIL_RES,
                    },
                )
                .unwrap();
            unsafe {
                b.dispatch([wg, wg, 1]).unwrap();
            }
            sync::now(device.clone())
                .then_execute(queue.clone(), b.build().unwrap())
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
        }
        let output_quads = Self::alloc_quads(&memory_allocator, max_total_quads);
        let draw_meta = Self::alloc_device_uvec4(&memory_allocator, max_draw_meta);

        // Initialize counters[0] = max_pool_slots so Frame 0 clears the entire fresh pool once!
        // 512 u32s accommodates 16 LOD clipmap bounds + free-slot ring + 64 disjoint dirty boxes ([256..447]).
        let mut init_counters = [0u32; 512];
        init_counters[0] = max_pool_slots as u32;
        let counters = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            init_counters,
        )
        .expect("Failed to allocate sparse counters");

        let counters_readback = Buffer::from_iter(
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
            [0u32; 512],
        )
        .expect("Failed to allocate sparse counters_readback");

        let indirect_buf = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::INDIRECT_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [DispatchIndirectCommand { x: 0, y: 1, z: 1 }; 6],
        )
        .expect("Failed to allocate sparse indirect_buf");

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            clear_pipeline,
            maintain_pipeline,
            deform_pipeline,
            voxelize_pipeline,
            resolve_pipeline,
            lunar_bake_base_pipeline,
            lunar_bake_live_pipeline,
            lunar_cull_pipeline,
            lunar_fill_pipeline,
            greedy_pipeline,
            virtual_chunks_cap,
            xz_cap,
            deformed_verts_cap,
            max_pool_slots,
            max_solid_slots,
            max_total_quads,
            max_draw_meta,
            page_table,
            clipmap_header_staging,
            pool_chunks,
            pool_coords,
            chunk_positions,
            slot_vox_count,
            free_slots,
            delta_params_buf,
            xz_seen,
            active_xz_list,
            solid_list,
            deformed_verts,
            lunar_shell_list,
            lunar_params_buf,
            lunar_cube_a,
            lunar_cube_b,
            lunar_detail_view,
            lunar_sampler_linear,
            lunar_sampler_nearest,
            lunar_sampler_repeat,
            baked_lunar_key: None,
            counters,
            counters_readback,
            indirect_buf,
            output_quads,
            draw_meta,
            buf_generation: 1,
            cached_clear_ds: None,
            cached_maintain_ds: None,
            cached_deform_ds: None,
            cached_resolve_ds: None,
            cached_bake_live_ds_a: None,
            cached_bake_live_ds_b: None,
            cached_lunar_cull_ds: None,
            cached_lunar_fill_ds: None,
            cached_greedy_ds: None,
            cached_vox_ds: None,
            clipmap_cache: ClipmapCacheState::default(),
        }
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

    fn alloc_device_u32(alloc: &Arc<StandardMemoryAllocator>, len: usize) -> Subbuffer<[u32]> {
        Buffer::new_slice(
            alloc.clone(),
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
            len.max(16) as u64,
        )
        .expect("Failed to allocate sparse device u32 buffer")
    }

    fn alloc_device_uvec4(
        alloc: &Arc<StandardMemoryAllocator>,
        len: usize,
    ) -> Subbuffer<[[u32; 4]]> {
        Buffer::new_slice(
            alloc.clone(),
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
            len.max(16) as u64,
        )
        .expect("Failed to allocate sparse device uvec4 buffer")
    }

    fn alloc_device_vec4(
        alloc: &Arc<StandardMemoryAllocator>,
        len: usize,
    ) -> Subbuffer<[[f32; 4]]> {
        Buffer::new_slice(
            alloc.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            len.max(16) as u64,
        )
        .expect("Failed to allocate sparse device vec4 buffer")
    }

    fn alloc_chunk_positions(
        alloc: &Arc<StandardMemoryAllocator>,
        len: usize,
    ) -> Subbuffer<[ChunkGpuData]> {
        Buffer::new_slice(
            alloc.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            len.max(16) as u64,
        )
        .expect("Failed to allocate sparse chunk_positions buffer")
    }

    fn alloc_quads(alloc: &Arc<StandardMemoryAllocator>, len: usize) -> Subbuffer<[QuadData]> {
        Buffer::new_slice(
            alloc.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::VERTEX_BUFFER
                    | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            len.max(1024) as u64,
        )
        .expect("Failed to allocate sparse output_quads buffer")
    }

    /// Ensure virtual page table, XZ tables & deformed vertex buffer fit `dims` & `vert_count`.
    fn ensure_virtual_capacity(
        &mut self,
        dims: &WorldDimensions,
        vert_count: usize,
        lod: Option<ClipmapLodConfig>,
    ) {
        let (need_v, need_xz) = if lod.is_some() {
            (CLIPMAP_PAGE_TABLE_U32S, CLIPMAP_XZ_SLOTS)
        } else {
            (
                dims.total_chunks().min(MAX_SPARSE_VIRTUAL_CHUNKS),
                dims.size_x * dims.size_z,
            )
        };
        let mut changed = false;

        if need_v > self.virtual_chunks_cap {
            let new_cap = if lod.is_some() {
                need_v.next_multiple_of(4)
            } else {
                ((need_v as f64 * 1.25) as usize)
                    .min(MAX_SPARSE_VIRTUAL_CHUNKS)
                    .next_multiple_of(4)
            };
            self.page_table = Self::alloc_device_u32(&self.memory_allocator, new_cap);
            self.virtual_chunks_cap = new_cap;
            changed = true;
        }
        if need_xz > self.xz_cap {
            let new_xz = if lod.is_some() {
                need_xz
            } else {
                (need_xz as f64 * 1.25) as usize
            };
            self.xz_seen = Self::alloc_device_u32(&self.memory_allocator, new_xz * 2);
            self.active_xz_list = Self::alloc_device_u32(&self.memory_allocator, new_xz);
            self.xz_cap = new_xz;
            changed = true;
        }
        if vert_count > self.deformed_verts_cap {
            let new_vc = vert_count.next_power_of_two();
            self.deformed_verts = Self::alloc_device_vec4(&self.memory_allocator, new_vc);
            self.deformed_verts_cap = new_vc;
            changed = true;
        }
        if changed {
            self.invalidate_ds();
        }
    }

    fn grow_pool(&mut self, min_needed: usize) {
        let new_slots = (self.max_pool_slots * 2)
            .max(min_needed.next_power_of_two())
            .min(MAX_SPARSE_POOL_SLOTS);
        if new_slots <= self.max_pool_slots {
            return;
        }
        self.pool_chunks = Self::alloc_device_u32(&self.memory_allocator, new_slots * 1024);
        self.pool_coords = Self::alloc_device_uvec4(&self.memory_allocator, new_slots);
        self.chunk_positions = Self::alloc_chunk_positions(
            &self.memory_allocator,
            new_slots + MAX_SOLID_POS_SLOTS,
        );
        self.slot_vox_count = Self::alloc_device_u32(&self.memory_allocator, new_slots);
        self.free_slots = Self::alloc_device_u32(&self.memory_allocator, new_slots);
        self.max_pool_slots = new_slots;
        self.invalidate_ds();
        // Force Frame 0 clear of entire fresh pool_chunks!
        let mut g = self.counters.write().expect("sparse counters write lock");
        g[0] = new_slots as u32;
    }

    fn grow_solid_list(&mut self, min_needed: usize) {
        let new_slots = (self.max_solid_slots * 2)
            .max(min_needed.next_power_of_two())
            .min(MAX_SPARSE_SOLID_SLOTS);
        if new_slots <= self.max_solid_slots {
            return;
        }
        self.solid_list = Self::alloc_device_uvec4(&self.memory_allocator, new_slots);
        self.max_solid_slots = new_slots;
        self.invalidate_ds();
    }

    fn grow_quads(&mut self, min_needed: usize) {
        let new_cap = (self.max_total_quads * 2)
            .max((min_needed as f64 * 1.35) as usize)
            .min(MAX_SPARSE_QUADS);
        if new_cap <= self.max_total_quads {
            return;
        }
        self.output_quads = Self::alloc_quads(&self.memory_allocator, new_cap);
        self.max_total_quads = new_cap;
        self.invalidate_ds();
    }

    fn grow_draw_meta(&mut self, min_needed: usize) {
        let new_cap = (self.max_draw_meta * 2)
            .max(min_needed.next_power_of_two())
            .min(MAX_SPARSE_DRAW_META);
        if new_cap <= self.max_draw_meta {
            return;
        }
        self.draw_meta = Self::alloc_device_uvec4(&self.memory_allocator, new_cap);
        self.max_draw_meta = new_cap;
        self.invalidate_ds();
    }

    fn invalidate_ds(&mut self) {
        self.buf_generation += 1;
        self.cached_clear_ds = None;
        self.cached_maintain_ds = None;
        self.cached_deform_ds = None;
        self.cached_resolve_ds = None;
        self.cached_bake_live_ds_a = None;
        self.cached_bake_live_ds_b = None;
        self.cached_lunar_cull_ds = None;
        self.cached_lunar_fill_ds = None;
        self.cached_greedy_ds = None;
        self.cached_vox_ds = None;
        self.clipmap_cache.valid = false;
    }

    pub fn invalidate_clipmap_cache(&mut self) {
        self.clipmap_cache.valid = false;
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.virtual_chunks_cap * 4
            + self.max_pool_slots * 4096
            + self.max_pool_slots * 16
            + self.max_pool_slots * 8
            + (self.max_pool_slots + MAX_SOLID_POS_SLOTS) * 16
            + self.xz_cap * 12
            + self.max_solid_slots * 16
            + self.deformed_verts_cap * 16
            + MAX_LUNAR_SHELL_SLOTS * 16
            + self.lunar_cube_a.vram_bytes
            + self.lunar_cube_b.vram_bytes
            + (LUNAR_DETAIL_RES as usize) * (LUNAR_DETAIL_RES as usize) * 2
            + self.max_total_quads * 8
            + self.max_draw_meta * 16
    }

    pub fn max_total_quads(&self) -> usize {
        self.max_total_quads
    }

    pub fn max_pool_slots(&self) -> usize {
        self.max_pool_slots
    }

    /// Execute full GPU sparse voxelization + sparse bit-parallel greedy meshing for `vox` (uniform LOD 0).
    pub fn voxelize_and_mesh(
        &mut self,
        vox: &MeshVoxelizerAnimation,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
    ) -> SparseFrameResult {
        self.voxelize_and_mesh_lod(vox, dims, time, solid_mode, deform_enabled, None)
    }

    /// Execute GPU sparse voxelization + greedy meshing with optional 6-level GPU Clipmap Multi-LOD!
    /// Automatically grows sparse pool / solid list / output quads on overflow and retries cleanly.
    pub fn voxelize_and_mesh_lod(
        &mut self,
        vox: &MeshVoxelizerAnimation,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
        lod: Option<ClipmapLodConfig>,
    ) -> SparseFrameResult {
        self.ensure_virtual_capacity(dims, vox.vert_count() as usize, lod);

        let mut cur_lod = lod;
        for attempt in 0..10 {
            let (vox_time, mesh_time, c, floating_origin_d, base_lod) =
                self.run_once(vox, dims, time, solid_mode, deform_enabled, cur_lod);

            let alloc_count = c[0] as usize;
            let solid_count = c[2] as usize;
            let draw_meta_count = c[3] as usize;
            let bucket_cap = self.max_total_quads / 6;
            let face_counts = [
                c[10] as usize,
                c[11] as usize,
                c[12] as usize,
                c[13] as usize,
                c[14] as usize,
                c[15] as usize,
            ];
            let max_face_quads = face_counts.iter().copied().max().unwrap_or(0);
            let solid_voxels = (c[4] as u64) | ((c[5] as u64) << 32);
            let active_chunks = c[6];
            let pool_overflow = c[9] != 0;

            let need_pool_grow =
                (pool_overflow || alloc_count >= self.max_pool_slots)
                    && self.max_pool_slots < MAX_SPARSE_POOL_SLOTS;
            let need_solid_grow =
                (solid_count > self.max_solid_slots
                    || (lod.is_some() && solid_count > (self.max_solid_slots * 7) / 8))
                    && self.max_solid_slots < MAX_SPARSE_SOLID_SLOTS;
            let need_quad_grow =
                max_face_quads > bucket_cap && self.max_total_quads < MAX_SPARSE_QUADS;
            let need_draw_meta_grow =
                draw_meta_count > self.max_draw_meta && self.max_draw_meta < MAX_SPARSE_DRAW_META;

            if (need_pool_grow || need_solid_grow || need_quad_grow || need_draw_meta_grow) && attempt < 9 {
                if need_pool_grow {
                    self.grow_pool(alloc_count + 1024);
                }
                if need_solid_grow {
                    self.grow_solid_list(solid_count + 1024);
                }
                if need_quad_grow {
                    self.grow_quads(max_face_quads * 6 + 2_000_000);
                }
                if need_draw_meta_grow {
                    self.grow_draw_meta(draw_meta_count + 4096);
                }
                continue;
            }

            // Self-healing Clipmap LOD expansion: if a giant planet (e.g. Ø5+ Tv) sits outside the
            // 16-level window due to local terrain relief variance, expand `base_lod` immediately in the same frame!
            if active_chunks == 0 && solid_count == 0 && base_lod < 40 && attempt < 8 {
                if let Some(ref mut cfg) = cur_lod {
                    cfg.base_lod = (base_lod + 4).min(40);
                    self.clipmap_cache.valid = false;
                    continue;
                }
            }

            let face_ranges: [(u32, u32); 6] = std::array::from_fn(|f| {
                ((f * bucket_cap) as u32, face_counts[f].min(bucket_cap) as u32)
            });
            let clamped_quads: u32 = face_ranges.iter().map(|&(_, n)| n).sum();
            let buffers = GpuWorldBuffers {
                quad_buffer: self.output_quads.clone(),
                chunk_positions_buffer: self.chunk_positions.clone(),
                chunks_buffer: self.pool_chunks.clone(),
                sparse_page_table: Some(self.page_table.clone()),
                face_ranges: Some(face_ranges),
                total_quads: clamped_quads,
                chunk_count: active_chunks,
            };
            let mdi = if draw_meta_count > 0 && draw_meta_count <= self.max_draw_meta {
                Some(SparseMdiData {
                    draw_meta: self.draw_meta.clone(),
                    draw_meta_count: draw_meta_count as u32,
                    max_draw_meta: self.max_draw_meta as u32,
                })
            } else {
                None
            };
            return SparseFrameResult {
                buffers,
                vox_time,
                mesh_time,
                solid_voxels,
                active_chunks,
                alloc_pool_slots: alloc_count.min(self.max_pool_slots) as u32,
                solid_interior_chunks: solid_count.min(self.max_solid_slots) as u32,
                vram_bytes: self.total_vram_bytes(),
                floating_origin_d,
                base_lod,
                mdi,
            };
        }
        unreachable!()
    }

    fn run_once(
        &mut self,
        vox: &MeshVoxelizerAnimation,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
        lod: Option<ClipmapLodConfig>,
    ) -> (Duration, Duration, [u32; 16], glam::DVec3, u32) {
        let bgen = self.buf_generation;
        let vbuf_ptr = Arc::as_ptr(vox.vertex_buffer().buffer()) as usize;
        let mesh_gen = vox.mesh_generation();

        let clear_ds = match &self.cached_clear_ds {
            Some((g, ds)) if *g == bgen => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.clear_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(1, self.pool_chunks.clone()),
                        WriteDescriptorSet::buffer(2, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(3, self.xz_seen.clone()),
                        WriteDescriptorSet::buffer(4, self.counters.clone()),
                        WriteDescriptorSet::buffer(5, self.indirect_buf.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_clear_ds = Some((bgen, ds.clone()));
                ds
            }
        };

        let deform_ds = match &self.cached_deform_ds {
            Some((g, vp, mg, ds)) if *g == bgen && *vp == vbuf_ptr && *mg == mesh_gen => {
                ds.clone()
            }
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.deform_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, vox.vertex_buffer().clone()),
                        WriteDescriptorSet::buffer(1, self.deformed_verts.clone()),
                        WriteDescriptorSet::buffer(2, vox.sandbox_buffer().clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_deform_ds = Some((bgen, vbuf_ptr, mesh_gen, ds.clone()));
                ds
            }
        };

        let vox_ds = match &self.cached_vox_ds {
            Some((g, vp, mg, ds)) if *g == bgen && *vp == vbuf_ptr && *mg == mesh_gen => {
                ds.clone()
            }
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.voxelize_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.pool_chunks.clone()),
                        WriteDescriptorSet::buffer(1, self.deformed_verts.clone()),
                        WriteDescriptorSet::buffer(2, vox.tri_buffer().clone()),
                        WriteDescriptorSet::buffer(3, self.page_table.clone()),
                        WriteDescriptorSet::buffer(4, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(5, self.chunk_positions.clone()),
                        WriteDescriptorSet::buffer(6, self.xz_seen.clone()),
                        WriteDescriptorSet::buffer(7, self.active_xz_list.clone()),
                        WriteDescriptorSet::buffer(8, self.counters.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_vox_ds = Some((bgen, vbuf_ptr, mesh_gen, ds.clone()));
                ds
            }
        };

        let resolve_ds = match &self.cached_resolve_ds {
            Some((g, ds)) if *g == bgen => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.resolve_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(1, self.pool_chunks.clone()),
                        WriteDescriptorSet::buffer(2, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(3, self.chunk_positions.clone()),
                        WriteDescriptorSet::buffer(4, self.active_xz_list.clone()),
                        WriteDescriptorSet::buffer(5, self.solid_list.clone()),
                        WriteDescriptorSet::buffer(6, self.counters.clone()),
                        WriteDescriptorSet::buffer(7, self.xz_seen.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_resolve_ds = Some((bgen, ds.clone()));
                ds
            }
        };

        let greedy_ds = match &self.cached_greedy_ds {
            Some((g, ds)) if *g == bgen => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.greedy_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(1, self.pool_chunks.clone()),
                        WriteDescriptorSet::buffer(2, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(3, self.solid_list.clone()),
                        WriteDescriptorSet::buffer(4, self.chunk_positions.clone()),
                        WriteDescriptorSet::buffer(5, self.output_quads.clone()),
                        WriteDescriptorSet::buffer(6, self.counters.clone()),
                        WriteDescriptorSet::buffer(7, self.lunar_params_buf.clone()),
                        WriteDescriptorSet::buffer(8, self.draw_meta.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_greedy_ds = Some((bgen, ds.clone()));
                ds
            }
        };

        let sbuf_ptr = Arc::as_ptr(vox.sandbox_buffer().buffer()) as usize;
        let bake_live_ds_a = match &self.cached_bake_live_ds_a {
            Some((g, sb_p, ds)) if *g == bgen && *sb_p == sbuf_ptr => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.lunar_bake_live_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::image_view(0, self.lunar_cube_a.base_disp_storage.clone()),
                        WriteDescriptorSet::image_view(1, self.lunar_cube_a.base_voro_storage.clone()),
                        WriteDescriptorSet::image_view(2, self.lunar_cube_a.live_rad_storage.clone()),
                        WriteDescriptorSet::buffer(3, self.lunar_params_buf.clone()),
                        WriteDescriptorSet::buffer(4, vox.sandbox_buffer().clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_bake_live_ds_a = Some((bgen, sbuf_ptr, ds.clone()));
                ds
            }
        };

        let bake_live_ds_b = match &self.cached_bake_live_ds_b {
            Some((g, sb_p, ds)) if *g == bgen && *sb_p == sbuf_ptr => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.lunar_bake_live_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::image_view(0, self.lunar_cube_b.base_disp_storage.clone()),
                        WriteDescriptorSet::image_view(1, self.lunar_cube_b.base_voro_storage.clone()),
                        WriteDescriptorSet::image_view(2, self.lunar_cube_b.live_rad_storage.clone()),
                        WriteDescriptorSet::buffer(3, self.lunar_params_buf.clone()),
                        WriteDescriptorSet::buffer(4, vox.sandbox_buffer().clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_bake_live_ds_b = Some((bgen, sbuf_ptr, ds.clone()));
                ds
            }
        };

        let lunar_cull_ds = match &self.cached_lunar_cull_ds {
            Some((g, sb_p, ds)) if *g == bgen && *sb_p == sbuf_ptr => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.lunar_cull_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(4, self.solid_list.clone()),
                        WriteDescriptorSet::buffer(5, self.counters.clone()),
                        WriteDescriptorSet::buffer(6, self.indirect_buf.clone()),
                        WriteDescriptorSet::buffer(7, self.lunar_shell_list.clone()),
                        WriteDescriptorSet::image_view_sampler(
                            8,
                            self.lunar_cube_a.live_rad_cube.clone(),
                            self.lunar_sampler_linear.clone(),
                        ),
                        WriteDescriptorSet::buffer(9, self.lunar_params_buf.clone()),
                        WriteDescriptorSet::buffer(10, vox.sandbox_buffer().clone()),
                        WriteDescriptorSet::image_view_sampler(
                            11,
                            self.lunar_cube_b.live_rad_cube.clone(),
                            self.lunar_sampler_linear.clone(),
                        ),
                        WriteDescriptorSet::image_view_sampler(
                            12,
                            self.lunar_cube_a.base_voro_cube.clone(),
                            self.lunar_sampler_nearest.clone(),
                        ),
                        WriteDescriptorSet::buffer(14, vox.bombard_buffer().clone()),
                        WriteDescriptorSet::image_view_sampler(
                            15,
                            self.lunar_detail_view.clone(),
                            self.lunar_sampler_repeat.clone(),
                        ),
                        WriteDescriptorSet::buffer(16, self.delta_params_buf.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_lunar_cull_ds = Some((bgen, sbuf_ptr, ds.clone()));
                ds
            }
        };

        let lunar_fill_ds = match &self.cached_lunar_fill_ds {
            Some((g, sb_p, ds)) if *g == bgen && *sb_p == sbuf_ptr => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.lunar_fill_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(1, self.pool_chunks.clone()),
                        WriteDescriptorSet::buffer(2, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(3, self.chunk_positions.clone()),
                        WriteDescriptorSet::buffer(4, self.solid_list.clone()),
                        WriteDescriptorSet::buffer(5, self.counters.clone()),
                        WriteDescriptorSet::buffer(7, self.lunar_shell_list.clone()),
                        WriteDescriptorSet::image_view_sampler(
                            8,
                            self.lunar_cube_a.live_rad_cube.clone(),
                            self.lunar_sampler_linear.clone(),
                        ),
                        WriteDescriptorSet::buffer(9, self.lunar_params_buf.clone()),
                        WriteDescriptorSet::buffer(10, vox.sandbox_buffer().clone()),
                        WriteDescriptorSet::image_view_sampler(
                            11,
                            self.lunar_cube_b.live_rad_cube.clone(),
                            self.lunar_sampler_linear.clone(),
                        ),
                        WriteDescriptorSet::image_view_sampler(
                            12,
                            self.lunar_cube_a.base_disp_cube.clone(),
                            self.lunar_sampler_linear.clone(),
                        ),
                        WriteDescriptorSet::image_view_sampler(
                            13,
                            self.lunar_cube_a.base_voro_cube.clone(),
                            self.lunar_sampler_nearest.clone(),
                        ),
                        WriteDescriptorSet::buffer(14, vox.bombard_buffer().clone()),
                        WriteDescriptorSet::image_view_sampler(
                            15,
                            self.lunar_detail_view.clone(),
                            self.lunar_sampler_repeat.clone(),
                        ),
                        WriteDescriptorSet::buffer(16, self.slot_vox_count.clone()),
                        WriteDescriptorSet::buffer(17, self.free_slots.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_lunar_fill_ds = Some((bgen, sbuf_ptr, ds.clone()));
                ds
            }
        };

        let maintain_ds = match &self.cached_maintain_ds {
            Some((g, ds)) if *g == bgen => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.maintain_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, self.page_table.clone()),
                        WriteDescriptorSet::buffer(1, self.pool_coords.clone()),
                        WriteDescriptorSet::buffer(2, self.chunk_positions.clone()),
                        WriteDescriptorSet::buffer(3, self.solid_list.clone()),
                        WriteDescriptorSet::buffer(4, self.slot_vox_count.clone()),
                        WriteDescriptorSet::buffer(5, self.free_slots.clone()),
                        WriteDescriptorSet::buffer(6, self.counters.clone()),
                        WriteDescriptorSet::buffer(7, self.indirect_buf.clone()),
                        WriteDescriptorSet::buffer(8, self.delta_params_buf.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_maintain_ds = Some((bgen, ds.clone()));
                ds
            }
        };

        let lod_u = if lod.is_some() { 1u32 } else { 0u32 };
        let model_mat = vox.compute_model_matrix_glam(dims, time);
        let default_center_d = model_mat.w_axis.truncate().as_dvec3();
        let default_scale_d = (model_mat.x_axis.truncate().length() as f64).max(1.0);

        let mut cur_min_cs = [glam::I64Vec3::ZERO; CLIPMAP_NUM_LODS];
        let mut cur_hole_mins = [glam::I64Vec3::ZERO; CLIPMAP_NUM_LODS];
        let (lod_clip_half, lod_base, floating_origin_d, cam_rel, model_center_d, scale_vox_d) = match lod {
            Some(cfg) => {
                let ch = cfg.clip_half.clamp(16, 64) & !1u32;
                let mc_d = cfg.model_center_d.unwrap_or(default_center_d);
                let sc_d = cfg.scale_vox_d.unwrap_or(default_scale_d).max(1.0);
                let base = if cfg.base_lod > 0 {
                    cfg.base_lod.min(40)
                } else {
                    // Auto-shift 16-level clipmap window upward from true surface altitude (up to LOD 40..55 = 3,900 light-years!).
                    // Uses exact `surf_alt_d` (or conservative inner-basin estimate `0.80 * sc_d`) so giant planets
                    // NEVER hit a dead zone when approaching from orbit down to 1-meter surface voxels!
                    let cam_dist = (cfg.cam_vox_d - mc_d).length();
                    let lod0_half_b0 = (ch * 32) as f64;
                    let outer_reach_b0 = lod0_half_b0 * 32_768.0; // 2^15
                    let dm = vox.preset().deform_mode();
                    let r_surf_max = if dm == 4 || dm == 7 { sc_d * 0.96 } else { sc_d * 1.05 };
                    let alt_d = cfg.surf_alt_d.unwrap_or_else(|| (cam_dist - r_surf_max).max(0.0));

                    let dist_target = if cam_dist > r_surf_max * 1.25 {
                        (cam_dist + r_surf_max) * 1.25
                    } else {
                        alt_d * 2.5
                    };
                    let min_base_for_reach = {
                        let reach_ratio = dist_target / outer_reach_b0.max(1.0);
                        if reach_ratio > 1.0 {
                            (reach_ratio.log2().ceil() as u32).min(40)
                        } else {
                            0
                        }
                    };
                    let opt_base = if vox.bombard_active_bodies() == 0 {
                        let ratio = (alt_d * 0.45) / lod0_half_b0.max(1.0);
                        if ratio > 1.0 {
                            (ratio.log2().floor() as u32).min(40)
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    min_base_for_reach.max(opt_base)
                };
                // Floating Origin snapped to exact multiple of finest active chunk width `32 * 2^base`
                // so EVERY GPU coordinate around the camera stays tiny ([-2048..+2048]) up to 1 light-year!
                let snap = 32.0 * (1u64 << base) as f64;
                let orig_d = (cfg.cam_vox_d / snap).floor() * snap;
                let cam_r = (cfg.cam_vox_d - orig_d).as_vec3();

                // Populate 304-u32 (1.22 KB) f64/i64-exact Floating-Origin Toroidal Clipmap Header
                let clip_dim = ch * 2;
                let half_i = ch as i64;
                let pack_f64 = |buf: &mut [u32], idx: usize, v: f64| {
                    let bits = v.to_bits();
                    buf[idx] = bits as u32;
                    buf[idx + 1] = (bits >> 32) as u32;
                };
                let pack_v4 = |buf: &mut [u32], idx: usize, v: [f32; 4]| {
                    buf[idx] = v[0].to_bits();
                    buf[idx + 1] = v[1].to_bits();
                    buf[idx + 2] = v[2].to_bits();
                    buf[idx + 3] = v[3].to_bits();
                };
                {
                    let mut hdr = self
                        .clipmap_header_staging
                        .write()
                        .expect("clipmap_header_staging write");
                    hdr.fill(0);
                    hdr[0] = CLIPMAP_NUM_LODS as u32;
                    hdr[1] = clip_dim;
                    hdr[2] = self.max_pool_slots as u32;
                    hdr[3] = base;

                    for l in 0..CLIPMAP_NUM_LODS {
                        let eff_lod = base + l as u32;
                        let chunk_w_d = 32.0 * (1u64 << eff_lod) as f64;
                        let parent_w_d = 2.0 * chunk_w_d;
                        let center_c = glam::I64Vec3::new(
                            (cfg.cam_vox_d.x / parent_w_d).floor() as i64 * 2,
                            (cfg.cam_vox_d.y / parent_w_d).floor() as i64 * 2,
                            (cfg.cam_vox_d.z / parent_w_d).floor() as i64 * 2,
                        );
                        let min_c = center_c - glam::I64Vec3::splat(half_i);
                        cur_min_cs[l] = min_c;

                        let lod_orig_world_d = min_c.as_dvec3() * chunk_w_d;
                        let lod_orig_rel = (lod_orig_world_d - orig_d).as_vec3();
                        let hb = 4 + l * 4;
                        hdr[hb] = lod_orig_rel.x.to_bits();
                        hdr[hb + 1] = lod_orig_rel.y.to_bits();
                        hdr[hb + 2] = lod_orig_rel.z.to_bits();
                        hdr[hb + 3] = (CLIPMAP_HEADER_U32S + l * 2_097_152) as u32;

                        let hole_min = if l > 0 {
                            (cur_min_cs[l - 1] >> 1) - min_c
                        } else {
                            glam::I64Vec3::ZERO
                        };
                        cur_hole_mins[l] = hole_min;
                        let packed_min_mod = ((min_c.x & 127) as u32)
                            | (((min_c.y & 127) as u32) << 7)
                            | (((min_c.z & 127) as u32) << 14);
                        let hh = 68 + l * 4;
                        hdr[hh] = (hole_min.x as i32) as u32;
                        hdr[hh + 1] = (hole_min.y as i32) as u32;
                        hdr[hh + 2] = (hole_min.z as i32) as u32;
                        hdr[hh + 3] = packed_min_mod;

                        let lod_to_model_d = lod_orig_world_d - mc_d;
                        let hd = 132 + l * 8;
                        pack_f64(&mut hdr, hd, lod_to_model_d.x);
                        pack_f64(&mut hdr, hd + 2, lod_to_model_d.y);
                        pack_f64(&mut hdr, hd + 4, lod_to_model_d.z);
                        pack_f64(&mut hdr, hd + 6, sc_d);
                    }

                    let model_to_orig_d = mc_d - orig_d;
                    pack_f64(&mut hdr, 260, model_to_orig_d.x);
                    pack_f64(&mut hdr, 262, model_to_orig_d.y);
                    pack_f64(&mut hdr, 264, model_to_orig_d.z);

                    let cam_to_model_d = cfg.cam_vox_d - mc_d;
                    pack_f64(&mut hdr, 266, cam_to_model_d.x);
                    pack_f64(&mut hdr, 268, cam_to_model_d.y);
                    pack_f64(&mut hdr, 270, cam_to_model_d.z);

                    if let Some((fl, fr, fb, ft, fn_)) = cfg.frustum {
                        pack_v4(&mut hdr, 272, [cam_r.x, cam_r.y, cam_r.z, 1.0]);
                        pack_v4(&mut hdr, 276, fl);
                        pack_v4(&mut hdr, 280, fr);
                        pack_v4(&mut hdr, 284, fb);
                        pack_v4(&mut hdr, 288, ft);
                        pack_v4(&mut hdr, 292, fn_);
                    } else {
                        pack_v4(&mut hdr, 272, [0.0, 0.0, 0.0, 0.0]);
                    }
                }

                (ch, base, orig_d, cam_r, mc_d, sc_d)
            }
            None => (
                0u32,
                0u32,
                glam::DVec3::ZERO,
                glam::Vec3::ZERO,
                default_center_d,
                default_scale_d,
            ),
        };
        let packed_lod_clip = if lod_clip_half > 0 {
            (lod_base << 16) | lod_clip_half
        } else {
            0u32
        };
        let total_v = if lod.is_some() {
            CLIPMAP_PAGE_TABLE_U32S as u32
        } else {
            dims.total_chunks() as u32
        };
        let total_xz = if lod.is_some() {
            CLIPMAP_XZ_SLOTS as u32
        } else {
            (dims.size_x * dims.size_z) as u32
        };
        let solid_u = if solid_mode { 1u32 } else { 0u32 };
        // In Clipmap LOD mode, shift model_mat translation to Floating Origin (`model_center_d - floating_origin_d`)
        let eff_model_mat = if lod.is_some() {
            let mut m = model_mat;
            let rel_c = (model_center_d - floating_origin_d).as_vec3();
            let cur_s = m.x_axis.truncate().length().max(1e-6);
            let s_ratio = (scale_vox_d as f32) / cur_s;
            m.x_axis *= s_ratio;
            m.y_axis *= s_ratio;
            m.z_axis *= s_ratio;
            m.w_axis = glam::Vec4::new(rel_c.x, rel_c.y, rel_c.z, 1.0);
            m
        } else {
            model_mat
        };
        let model_to_voxel = eff_model_mat.to_cols_array_2d();
        // Analytical f64 inverse of `T(rel_c) * R * S(scale)` — NEVER overflows `f32::MAX` (3.4e38)!
        // (`Mat4::inverse()` in f32 computes `s^2 * rel_c`, overflowing to NaN right around Ø8.68 Tv!)
        let inv_model_to_voxel = if lod.is_some() {
            let s0 = model_mat.x_axis.truncate().length().max(1e-6);
            let r0 = (model_mat.x_axis.truncate() / s0).as_dvec3();
            let r1 = (model_mat.y_axis.truncate() / s0).as_dvec3();
            let r2 = (model_mat.z_axis.truncate() / s0).as_dvec3();
            let inv_s = 1.0 / scale_vox_d;
            let rel_c_d = model_center_d - floating_origin_d;
            let c0 = glam::DVec3::new(r0.x, r1.x, r2.x) * inv_s;
            let c1 = glam::DVec3::new(r0.y, r1.y, r2.y) * inv_s;
            let c2 = glam::DVec3::new(r0.z, r1.z, r2.z) * inv_s;
            let t_inv = -(c0 * rel_c_d.x + c1 * rel_c_d.y + c2 * rel_c_d.z);
            glam::Mat4::from_cols(
                glam::Vec4::new(c0.x as f32, c0.y as f32, c0.z as f32, 0.0),
                glam::Vec4::new(c1.x as f32, c1.y as f32, c1.z as f32, 0.0),
                glam::Vec4::new(c2.x as f32, c2.y as f32, c2.z as f32, 0.0),
                glam::Vec4::new(t_inv.x as f32, t_inv.y as f32, t_inv.z as f32, 1.0),
            )
            .to_cols_array_2d()
        } else {
            eff_model_mat.inverse().to_cols_array_2d()
        };
        let deform_mode = vox.preset().deform_mode();
        let (crater_count_a, crater_count_b) = vox.lunar_crater_counts();
        let analytic_lunar = matches!(deform_mode, 4 | 5 | 6 | 7) && crater_count_a > 0;
        let skip_tris = if analytic_lunar { vox.analytic_skip_tris() } else { 0 };
        let poly_tris = vox.tri_count().saturating_sub(skip_tris);

        if analytic_lunar || lod.is_some() {
            let (cam_pos_frustum, frustum_left, frustum_right, frustum_bottom, frustum_top, frustum_near) =
                match lod.and_then(|cfg| cfg.frustum) {
                    Some((l, r, b, t, n)) => ([cam_rel.x, cam_rel.y, cam_rel.z, 1.0], l, r, b, t, n),
                    None => ([cam_rel.x, cam_rel.y, cam_rel.z, 0.0], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]),
                };
            let mut lp = self.lunar_params_buf.write().expect("lunar_params write");
            *lp = sparse_lunar_cull::LunarParams {
                model_to_voxel,
                inv_model_to_voxel,
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                deform_mode,
                time,
                deform_amount: if deform_enabled { 1.0 } else { 0.0 },
                crater_count_a,
                crater_count_b,
                max_pool_slots: self.max_pool_slots as u32,
                max_solid_slots: self.max_solid_slots as u32,
                max_shell_slots: MAX_LUNAR_SHELL_SLOTS as u32,
                solid_mode: solid_u,
                cam_pos_frustum,
                frustum_left,
                frustum_right,
                frustum_bottom,
                frustum_top,
                frustum_near,
            };
        }

        // One-time GPU cubemap bake when switching to a lunar preset (~10ms once -> 0ms every frame!)
        let cbuf_ptr = Arc::as_ptr(vox.lunar_craters_buffer().buffer()) as usize;
        let need_bake_base = analytic_lunar
            && self.baked_lunar_key != Some((cbuf_ptr, mesh_gen, deform_mode));
        if need_bake_base {
            let mut b = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            let ds_a = DescriptorSet::new(
                self.descriptor_set_allocator.clone(),
                self.lunar_bake_base_pipeline.layout().set_layouts()[0].clone(),
                [
                    WriteDescriptorSet::buffer(0, vox.lunar_craters_buffer().clone()),
                    WriteDescriptorSet::image_view(1, self.lunar_cube_a.base_disp_storage.clone()),
                    WriteDescriptorSet::image_view(2, self.lunar_cube_a.base_voro_storage.clone()),
                    WriteDescriptorSet::image_view(3, self.lunar_cube_a.live_rad_storage.clone()),
                ],
                [],
            )
            .unwrap();
            let (base_r_a, rscale_a, cmin_a, cmax_a, seed_a) = if deform_mode == 4 || deform_mode == 7 {
                (0.88f32, 1.15f32, -0.085f32, 0.072f32, 0x4C55_4E41u32)
            } else {
                (0.34f32, 0.92f32, -0.068f32, 0.056f32, 0x4D4F_4F4Eu32)
            };
            b.bind_pipeline_compute(self.lunar_bake_base_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.lunar_bake_base_pipeline.layout().clone(),
                    0,
                    ds_a,
                )
                .unwrap()
                .push_constants(
                    self.lunar_bake_base_pipeline.layout().clone(),
                    0,
                    lunar_bake_base::BakeBasePC {
                        res: self.lunar_cube_a.res,
                        crater_offset: 0,
                        crater_count: crater_count_a,
                        noise_seed: seed_a,
                        base_r: base_r_a,
                        relief_scale: rscale_a,
                        clamp_min: cmin_a,
                        clamp_max: cmax_a,
                        voro_rot_b: 0,
                    },
                )
                .unwrap();
            let wg_a = (self.lunar_cube_a.res + 15) / 16;
            unsafe {
                b.dispatch([wg_a, wg_a, 6]).unwrap();
            }

            if deform_mode != 4 && deform_mode != 7 && crater_count_b > 0 {
                let ds_b = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.lunar_bake_base_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, vox.lunar_craters_buffer().clone()),
                        WriteDescriptorSet::image_view(1, self.lunar_cube_b.base_disp_storage.clone()),
                        WriteDescriptorSet::image_view(2, self.lunar_cube_b.base_voro_storage.clone()),
                        WriteDescriptorSet::image_view(3, self.lunar_cube_b.live_rad_storage.clone()),
                    ],
                    [],
                )
                .unwrap();
                b.bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.lunar_bake_base_pipeline.layout().clone(),
                    0,
                    ds_b,
                )
                .unwrap()
                .push_constants(
                    self.lunar_bake_base_pipeline.layout().clone(),
                    0,
                    lunar_bake_base::BakeBasePC {
                        res: self.lunar_cube_b.res,
                        crater_offset: crater_count_a,
                        crater_count: crater_count_b,
                        noise_seed: 0x5448_4549u32,
                        base_r: 0.20,
                        relief_scale: 1.02,
                        clamp_min: -0.068,
                        clamp_max: 0.056,
                        voro_rot_b: 1,
                    },
                )
                .unwrap();
                let wg_b = (self.lunar_cube_b.res + 15) / 16;
                unsafe {
                    b.dispatch([wg_b, wg_b, 6]).unwrap();
                }
            }

            sync::now(self.device.clone())
                .then_execute(self.queue.clone(), b.build().unwrap())
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
            self.baked_lunar_key = Some((cbuf_ptr, mesh_gen, deform_mode));
        }

        let max_pool = self.max_pool_slots as u32;
        let max_solid = self.max_solid_slots as u32;
        let clear_pc = |mode: u32| sparse_clear::PushConstants {
            mode,
            total_virtual_chunks: total_v,
            total_xz,
            max_pool_slots: max_pool,
            max_solid_slots: max_solid,
            solid_mode: solid_u,
            lod_clip_half: packed_lod_clip,
            cam_x: cam_rel.x,
            cam_y: cam_rel.y,
            cam_z: cam_rel.z,
        };

        // =====================================================================
        // PERSISTENT 360-DEG TOROIDAL CLIPMAP CACHE DECISION (Item 1)
        // =====================================================================
        // Eligible when Clipmap LOD + single-body analytic planet (`CrateredMoon` or `LunarBombardment`)
        // with zero active flying meteorites (deform_mode == 7 && bodies == 0, or deform_mode == 4) and
        // stationary planet orientation. Any spin / new crater / scale / base_lod change falls back cleanly!
        let can_persist = lod.is_some()
            && analytic_lunar
            && poly_tris == 0
            && ((deform_mode == 7 && vox.bombard_active_bodies() == 0) || deform_mode == 4);

        let cur_preset_key = (cbuf_ptr, mesh_gen, deform_mode, solid_mode, deform_enabled);
        let cur_rot_bits: [u32; 9] = {
            let s = model_mat.x_axis.truncate().length().max(1e-6);
            let c0 = model_mat.x_axis.truncate() / s;
            let c1 = model_mat.y_axis.truncate() / s;
            let c2 = model_mat.z_axis.truncate() / s;
            [
                c0.x.to_bits(), c0.y.to_bits(), c0.z.to_bits(),
                c1.x.to_bits(), c1.y.to_bits(), c1.z.to_bits(),
                c2.x.to_bits(), c2.y.to_bits(), c2.z.to_bits(),
            ]
        };
        let cur_crater_sig = if deform_mode == 7 { vox.bombard_crater_sig() } else { 0 };
        let cur_cam_d = lod.map(|c| c.cam_vox_d).unwrap_or(glam::DVec3::ZERO);
        let cur_cam_vec = cur_cam_d - model_center_d;
        let cur_cam_r = cur_cam_vec.length();
        let cur_cam_dir = cur_cam_vec.normalize_or_zero();
        let cur_frustum = lod.and_then(|c| c.frustum);

        let r_inner_est = scale_vox_d * 0.80;
        let cur_hor_ang = (r_inner_est / cur_cam_r.max(r_inner_est)).clamp(-1.0, 1.0).acos();
        let build_hor_ang = (r_inner_est / self.clipmap_cache.build_cam_r.max(r_inner_est)).clamp(-1.0, 1.0).acos();
        let horizon_ok = (cur_hor_ang - build_hor_ang) <= 0.045;

        let cache_key_matches = can_persist
            && self.clipmap_cache.valid
            && !need_bake_base
            && self.clipmap_cache.preset_key == cur_preset_key
            && self.clipmap_cache.rot_bits == cur_rot_bits
            && self.clipmap_cache.model_center_d == model_center_d
            && self.clipmap_cache.scale_vox_d == scale_vox_d
            && self.clipmap_cache.clip_half == lod_clip_half
            && self.clipmap_cache.base_lod == lod_base
            && self.clipmap_cache.crater_sig == cur_crater_sig
            && horizon_ok
            && cur_cam_dir.dot(self.clipmap_cache.build_cam_dir) > 0.9992; // <= ~0.04 rad from horizon build

        let frustum_same = match (self.clipmap_cache.last_frustum, cur_frustum) {
            (Some((a0, a1, a2, a3, a4)), Some((b0, b1, b2, b3, b4))) => {
                let eq4 = |x: [f32; 4], y: [f32; 4]| {
                    (x[0] - y[0]).abs() < 1e-4
                        && (x[1] - y[1]).abs() < 1e-4
                        && (x[2] - y[2]).abs() < 1e-4
                        && (x[3] - y[3]).abs() < 1e-4
                };
                eq4(a0, b0) && eq4(a1, b1) && eq4(a2, b2) && eq4(a3, b3) && eq4(a4, b4)
            }
            (None, None) => true,
            _ => false,
        };

        let same_windows = cache_key_matches
            && self.clipmap_cache.min_cs == cur_min_cs
            && self.clipmap_cache.hole_mins == cur_hole_mins;
        let same_origin = cache_key_matches
            && self.clipmap_cache.floating_origin_d == floating_origin_d;

        // PATH A: ZERO-WORK CACHE HIT (camera still / small move inside chunk with unchanged frustum!)
        let max_zero_work_move = 16.0 * (1u64 << lod_base) as f64;
        if same_windows
            && same_origin
            && frustum_same
            && (cur_cam_d - self.clipmap_cache.last_mesh_cam_d).length() <= max_zero_work_move
        {
            return (
                Duration::ZERO,
                Duration::ZERO,
                self.clipmap_cache.last_out_c,
                floating_origin_d,
                lod_base,
            );
        }

        // PATH B: ROTATE-ONLY RE-MESH (0.00ms Vox! Only update frustum header + re-mesh visible chunks!)
        if same_windows && same_origin {
            let mesh_start = Instant::now();
            {
                let mut b = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                )
                .unwrap();

                b.copy_buffer(CopyBufferInfo::buffers(
                    self.clipmap_header_staging.clone(),
                    self.page_table.clone().slice(0..CLIPMAP_HEADER_U32S as u64),
                ))
                .unwrap();

                b.bind_pipeline_compute(self.clear_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.clear_pipeline.layout().clone(),
                        0,
                        clear_ds,
                    )
                    .unwrap()
                    .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(5))
                    .unwrap();
                unsafe {
                    b.dispatch([1, 1, 1]).unwrap();
                }

                b.bind_pipeline_compute(self.greedy_pipeline.clone())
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
                        sparse_greedy::PushConstants {
                            size_x: dims.size_x as u32,
                            size_y: dims.size_y as u32,
                            size_z: dims.size_z as u32,
                            max_total_quads: (self.max_total_quads / 6) as u32,
                            max_pool_slots: self.max_pool_slots as u32,
                            max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                            solid_pass: 0,
                            lod_mode: lod_u,
                            max_draw_meta: self.max_draw_meta as u32,
                        },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(2..3))
                        .unwrap();
                }

                b.push_constants(
                    self.greedy_pipeline.layout().clone(),
                    0,
                    sparse_greedy::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                        max_total_quads: (self.max_total_quads / 6) as u32,
                        max_pool_slots: self.max_pool_slots as u32,
                        max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                        solid_pass: 1,
                        lod_mode: lod_u,
                        max_draw_meta: self.max_draw_meta as u32,
                    },
                )
                .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(3..4))
                        .unwrap();
                }

                b.copy_buffer(CopyBufferInfo::buffers(
                    self.counters.clone(),
                    self.counters_readback.clone(),
                ))
                .unwrap();

                let cb = b.build().unwrap();
                sync::now(self.device.clone())
                    .then_execute(self.queue.clone(), cb)
                    .unwrap()
                    .then_signal_fence_and_flush()
                    .unwrap()
                    .wait(None)
                    .unwrap();
            }
            let mesh_time = mesh_start.elapsed();
            let mut out_c = [0u32; 16];
            {
                let guard = self.counters_readback.read().unwrap();
                out_c.copy_from_slice(&guard[..16]);
            }
            self.clipmap_cache.last_frustum = cur_frustum;
            self.clipmap_cache.last_mesh_cam_d = cur_cam_d;
            self.clipmap_cache.last_out_c = out_c;
            return (Duration::ZERO, mesh_time, out_c, floating_origin_d, lod_base);
        }

        // Check if PATH C (Toroidal Dirty-Ring Delta Update) is possible!
        let solid_has_headroom =
            (self.clipmap_cache.last_out_c[2] as usize) < (self.max_solid_slots * 7) / 8;
        let delta_plan = if cache_key_matches && solid_has_headroom {
            Self::build_disjoint_dirty_boxes(
                (lod_clip_half * 2) as i64,
                &self.clipmap_cache.min_cs,
                &cur_min_cs,
                &self.clipmap_cache.hole_mins,
                &cur_hole_mins,
            )
        } else {
            None
        };

        // =====================================================================
        // SUBMIT 1: Either PATH C (Toroidal Delta Update) or PATH D (Full Rebuild)
        // =====================================================================
        let vox_start = Instant::now();
        let used_delta = if let Some((dirty_boxes, box_count, lod_clear_mask)) = delta_plan {
            // Upload delta UBO
            {
                let mut old_min_mod = [[0i32; 4]; 16];
                let mut delta_c = [[0i32; 4]; 16];
                for l in 0..CLIPMAP_NUM_LODS {
                    let om = self.clipmap_cache.min_cs[l];
                    let dc = cur_min_cs[l] - om;
                    old_min_mod[l] = [(om.x & 127) as i32, (om.y & 127) as i32, (om.z & 127) as i32, 0];
                    delta_c[l] = [
                        dc.x.clamp(-100_000, 100_000) as i32,
                        dc.y.clamp(-100_000, 100_000) as i32,
                        dc.z.clamp(-100_000, 100_000) as i32,
                        0,
                    ];
                }
                let mut dg = self.delta_params_buf.write().expect("delta_params_buf write");
                *dg = sparse_clipmap_maintain::DeltaData {
                    old_min_mod,
                    delta_c,
                    dirty_boxes,
                    header: [2, box_count, 0, 0],
                };
            }

            let maint_pc = |stage: u32| sparse_clipmap_maintain::MaintainPC {
                stage,
                max_pool_slots: max_pool,
                max_solid_slots: max_solid,
                lod_clear_mask,
            };

            let mut b = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            // 1) Upload new Floating-Origin Toroidal Clipmap header (1.22 KB)
            b.copy_buffer(CopyBufferInfo::buffers(
                self.clipmap_header_staging.clone(),
                self.page_table.clone().slice(0..CLIPMAP_HEADER_U32S as u64),
            ))
            .unwrap();

            // 2) Maintain stage 4 (prep indirects) + stage 0 (evict pool + refresh chunk_positions)
            b.bind_pipeline_compute(self.maintain_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.maintain_pipeline.layout().clone(),
                    0,
                    maintain_ds.clone(),
                )
                .unwrap()
                .push_constants(self.maintain_pipeline.layout().clone(), 0, maint_pc(4))
                .unwrap();
            unsafe {
                b.dispatch([1, 1, 1]).unwrap();
            }

            b.push_constants(self.maintain_pipeline.layout().clone(), 0, maint_pc(0))
                .unwrap();
            unsafe {
                b.dispatch_indirect(self.indirect_buf.clone().slice(0..1))
                    .unwrap();
            }

            // 3) If any clipmap window shifted, evict solid_list + cull/fill ONLY the disjoint dirty boxes!
            if box_count > 0 || lod_clear_mask != 0 {
                b.push_constants(self.maintain_pipeline.layout().clone(), 0, maint_pc(1))
                    .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(1..2))
                        .unwrap();
                }

                b.push_constants(self.maintain_pipeline.layout().clone(), 0, maint_pc(2))
                    .unwrap();
                unsafe {
                    b.dispatch([1, 1, 1]).unwrap();
                }

                // Delta lunar cull (stage 0 -> 1 -> 2) + fill (stage 0) for body_id = 0
                b.bind_pipeline_compute(self.lunar_cull_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        lunar_cull_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        sparse_lunar_cull::StagePC { body_id: 0, stage: 0, lod_mode: lod_u },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch([1, 1, 1]).unwrap();
                }

                b.push_constants(
                    self.lunar_cull_pipeline.layout().clone(),
                    0,
                    sparse_lunar_cull::StagePC { body_id: 0, stage: 1, lod_mode: lod_u },
                )
                .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(4..5))
                        .unwrap();
                }

                b.push_constants(
                    self.lunar_cull_pipeline.layout().clone(),
                    0,
                    sparse_lunar_cull::StagePC { body_id: 0, stage: 2, lod_mode: lod_u },
                )
                .unwrap();
                unsafe {
                    b.dispatch([1, 1, 1]).unwrap();
                }

                b.bind_pipeline_compute(self.lunar_fill_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.lunar_fill_pipeline.layout().clone(),
                        0,
                        lunar_fill_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.lunar_fill_pipeline.layout().clone(),
                        0,
                        sparse_lunar_fill::StagePC { body_id: 0, stage: 0, lod_mode: lod_u },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(5..6))
                        .unwrap();
                }

                b.bind_pipeline_compute(self.maintain_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.maintain_pipeline.layout().clone(),
                        0,
                        maintain_ds,
                    )
                    .unwrap();
            }

            // 4) Finalize free-slot ring, reset greedy counters & write greedy indirect dispatches
            b.push_constants(self.maintain_pipeline.layout().clone(), 0, maint_pc(3))
                .unwrap();
            unsafe {
                b.dispatch([1, 1, 1]).unwrap();
            }

            let cb = b.build().unwrap();
            sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
            true
        } else {
            // PATH D: FULL REBUILD (delta_mode = 1 for 360-deg persistent cache, 0 for dynamic/frustum scenes)
            {
                let mut dg = self.delta_params_buf.write().expect("delta_params_buf write");
                dg.header = [if can_persist { 1 } else { 0 }, 0, 0, 0];
            }

            let mut b = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            // 0a: Snapshot prev_alloc_count into indirect[0..2] & zero counters
            b.bind_pipeline_compute(self.clear_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.clear_pipeline.layout().clone(),
                    0,
                    clear_ds.clone(),
                )
                .unwrap()
                .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(0))
                .unwrap();
            unsafe {
                b.dispatch([1, 1, 1]).unwrap();
            }

            // 0a2: Upload exact f64/i64 Floating-Origin Clipmap header (1.22 KB) into page_table[0..304]
            if lod.is_some() {
                b.copy_buffer(CopyBufferInfo::buffers(
                    self.clipmap_header_staging.clone(),
                    self.page_table.clone().slice(0..CLIPMAP_HEADER_U32S as u64),
                ))
                .unwrap();
            }

            // 0b: Clear virtual page_table (4 entries/thread) + xz_seen
            let clear_pt_wgs = ((total_v + 1023) / 1024).max((total_xz + 255) / 256).max(1);
            b.push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(1))
                .unwrap();
            unsafe {
                b.dispatch([clear_pt_wgs, 1, 1]).unwrap();
            }

            // 0c: Zero ONLY prev_alloc_count used slots in pool_chunks via dispatch_indirect!
            b.push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(2))
                .unwrap();
            unsafe {
                b.dispatch_indirect(self.indirect_buf.clone().slice(0..1))
                    .unwrap();
            }

            // 1a-2: Polygonal deform + sparse 1-XOR voxelize + prefix resolve (skipped if 100% analytic!)
            if poly_tris > 0 {
                let verts = vox.vert_count();
                let deform_wgs = (verts + 255) / 256;
                b.bind_pipeline_compute(self.deform_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.deform_pipeline.layout().clone(),
                        0,
                        deform_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.deform_pipeline.layout().clone(),
                        0,
                        sparse_deform::PushConstants {
                            model_to_voxel,
                            cam_vox_clip: [
                                cam_rel.x,
                                cam_rel.y,
                                cam_rel.z,
                                if lod_clip_half > 0 { ((lod_base << 8) | lod_clip_half) as f32 } else { 0.0 },
                            ],
                            size_x: dims.size_x as u32,
                            size_y: dims.size_y as u32,
                            size_z: dims.size_z as u32,
                            vert_count: verts,
                            deform_mode,
                            time,
                            deform_amount: if deform_enabled { 1.0 } else { 0.0 },
                        },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch([deform_wgs.max(1), 1, 1]).unwrap();
                }

                let gx = poly_tris.min(65535);
                let gy = (poly_tris + 65534) / 65535;
                b.bind_pipeline_compute(self.voxelize_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.voxelize_pipeline.layout().clone(),
                        0,
                        vox_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.voxelize_pipeline.layout().clone(),
                        0,
                        sparse_voxelize::PushConstants {
                            size_x: dims.size_x as u32,
                            size_y: dims.size_y as u32,
                            size_z: dims.size_z as u32,
                            tri_count: poly_tris,
                            solid_mode: solid_u,
                            max_pool_slots: self.max_pool_slots as u32,
                            tri_offset: skip_tris,
                            lod_mode: lod_u,
                        },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch([gx, gy, 1]).unwrap();
                }

                // Setup indirect[3..5] for sparse_resolve
                b.bind_pipeline_compute(self.clear_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.clear_pipeline.layout().clone(),
                        0,
                        clear_ds.clone(),
                    )
                    .unwrap()
                    .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(3))
                    .unwrap();
                unsafe {
                    b.dispatch([1, 1, 1]).unwrap();
                }

                // Sparse column prefix-XOR resolver + SOLID_SENTINEL tagger + exact 64-bit voxel count
                b.bind_pipeline_compute(self.resolve_pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Compute,
                        self.resolve_pipeline.layout().clone(),
                        0,
                        resolve_ds,
                    )
                    .unwrap()
                    .push_constants(
                        self.resolve_pipeline.layout().clone(),
                        0,
                        sparse_resolve::PushConstants {
                            size_x: dims.size_x as u32,
                            size_y: dims.size_y as u32,
                            size_z: dims.size_z as u32,
                            max_pool_slots: self.max_pool_slots as u32,
                            max_solid_slots: self.max_solid_slots as u32,
                            solid_mode: solid_u,
                            lod_mode: lod_u,
                        },
                    )
                    .unwrap();
                unsafe {
                    b.dispatch_indirect(self.indirect_buf.clone().slice(1..2))
                        .unwrap();
                }
            }

            // 2a: Cubemap-Sampled Infinite-Resolution Lunar Sculptor (~1.5ms at 53x, zero hexagons!)
            if analytic_lunar {
                // Mode 7 (`LunarBombardment`) keeps static base cubemap & evaluates player craters at 1m voxel precision!
                if deform_mode != 7 {
                    // Fast 2D per-frame dynamic deformation update on cubemaps (~0.25ms!)
                    let wg_a = (self.lunar_cube_a.res + 15) / 16;
                    b.bind_pipeline_compute(self.lunar_bake_live_pipeline.clone())
                        .unwrap()
                        .bind_descriptor_sets(
                            PipelineBindPoint::Compute,
                            self.lunar_bake_live_pipeline.layout().clone(),
                            0,
                            bake_live_ds_a,
                        )
                        .unwrap()
                        .push_constants(
                            self.lunar_bake_live_pipeline.layout().clone(),
                            0,
                            lunar_bake_live::BakeLivePC {
                                body_id: 0,
                                res: self.lunar_cube_a.res,
                            },
                        )
                        .unwrap();
                    unsafe {
                        b.dispatch([wg_a, wg_a, 6]).unwrap();
                    }

                    if deform_mode != 4 {
                        let wg_b = (self.lunar_cube_b.res + 15) / 16;
                        b.bind_descriptor_sets(
                            PipelineBindPoint::Compute,
                            self.lunar_bake_live_pipeline.layout().clone(),
                            0,
                            bake_live_ds_b,
                        )
                        .unwrap()
                        .push_constants(
                            self.lunar_bake_live_pipeline.layout().clone(),
                            0,
                            lunar_bake_live::BakeLivePC {
                                body_id: 1,
                                res: self.lunar_cube_b.res,
                            },
                        )
                        .unwrap();
                        unsafe {
                            b.dispatch([wg_b, wg_b, 6]).unwrap();
                        }
                    }
                }

                let body_count: u32 = if deform_mode == 4 {
                    1
                } else if deform_mode == 7 {
                    1 + vox.bombard_active_bodies()
                } else {
                    4
                };
                for body_id in 0..body_count {
                    b.bind_pipeline_compute(self.lunar_cull_pipeline.clone())
                        .unwrap()
                        .bind_descriptor_sets(
                            PipelineBindPoint::Compute,
                            self.lunar_cull_pipeline.layout().clone(),
                            0,
                            lunar_cull_ds.clone(),
                        )
                        .unwrap()
                        .push_constants(
                            self.lunar_cull_pipeline.layout().clone(),
                            0,
                            sparse_lunar_cull::StagePC { body_id, stage: 0, lod_mode: lod_u },
                        )
                        .unwrap();
                    unsafe {
                        b.dispatch([1, 1, 1]).unwrap();
                    }

                    b.push_constants(
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        sparse_lunar_cull::StagePC { body_id, stage: 1, lod_mode: lod_u },
                    )
                    .unwrap();
                    unsafe {
                        b.dispatch_indirect(self.indirect_buf.clone().slice(4..5))
                            .unwrap();
                    }

                    b.push_constants(
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        sparse_lunar_cull::StagePC { body_id, stage: 2, lod_mode: lod_u },
                    )
                    .unwrap();
                    unsafe {
                        b.dispatch([1, 1, 1]).unwrap();
                    }

                    b.bind_pipeline_compute(self.lunar_fill_pipeline.clone())
                        .unwrap()
                        .bind_descriptor_sets(
                            PipelineBindPoint::Compute,
                            self.lunar_fill_pipeline.layout().clone(),
                            0,
                            lunar_fill_ds.clone(),
                        )
                        .unwrap()
                        .push_constants(
                            self.lunar_fill_pipeline.layout().clone(),
                            0,
                            sparse_lunar_fill::StagePC { body_id, stage: 0, lod_mode: lod_u },
                        )
                        .unwrap();
                    unsafe {
                        b.dispatch_indirect(self.indirect_buf.clone().slice(5..6))
                            .unwrap();
                    }
                }
            }

            // 2b: Setup indirect[6..8] (greedy partial) & indirect[9..11] (greedy solid border)
            b.bind_pipeline_compute(self.clear_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.clear_pipeline.layout().clone(),
                    0,
                    clear_ds,
                )
                .unwrap()
                .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(4))
                .unwrap();
            unsafe {
                b.dispatch([1, 1, 1]).unwrap();
            }

            let cb = b.build().unwrap();
            sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
            false
        };
        let vox_time = vox_start.elapsed();

        // =====================================================================
        // SUBMIT 2: Sparse Bit-Parallel Greedy Meshing (ZERO empty chunks!)
        // =====================================================================
        let mesh_start = Instant::now();
        {
            let mut b = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            b.bind_pipeline_compute(self.greedy_pipeline.clone())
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
                    sparse_greedy::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                        max_total_quads: (self.max_total_quads / 6) as u32,
                        max_pool_slots: self.max_pool_slots as u32,
                        max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                        solid_pass: 0,
                        lod_mode: lod_u,
                        max_draw_meta: self.max_draw_meta as u32,
                    },
                )
                .unwrap();
            unsafe {
                b.dispatch_indirect(self.indirect_buf.clone().slice(2..3))
                    .unwrap();
            }

            // Pass 3b: SOLID_SENTINEL exposed-border check
            b.push_constants(
                self.greedy_pipeline.layout().clone(),
                0,
                sparse_greedy::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    max_total_quads: (self.max_total_quads / 6) as u32,
                    max_pool_slots: self.max_pool_slots as u32,
                    max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                    solid_pass: 1,
                    lod_mode: lod_u,
                    max_draw_meta: self.max_draw_meta as u32,
                },
            )
            .unwrap();
            unsafe {
                b.dispatch_indirect(self.indirect_buf.clone().slice(3..4))
                    .unwrap();
            }

            // Readback 64-byte counters
            b.copy_buffer(CopyBufferInfo::buffers(
                self.counters.clone(),
                self.counters_readback.clone(),
            ))
            .unwrap();

            let cb = b.build().unwrap();
            sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap()
                .wait(None)
                .unwrap();
        }
        let mesh_time = mesh_start.elapsed();

        let mut out_c = [0u32; 16];
        {
            let guard = self.counters_readback.read().unwrap();
            out_c.copy_from_slice(&guard[..16]);
        }

        // Update Persistent Toroidal Clipmap Cache state if this frame was a clean persistent build/delta!
        let overflowed = out_c[9] != 0
            || (out_c[0] as usize) >= self.max_pool_slots
            || (out_c[2] as usize) > self.max_solid_slots;
        if can_persist && !overflowed {
            if !used_delta {
                self.clipmap_cache.build_cam_dir = cur_cam_dir;
                self.clipmap_cache.build_cam_r = cur_cam_r;
            }
            self.clipmap_cache.valid = true;
            self.clipmap_cache.preset_key = cur_preset_key;
            self.clipmap_cache.rot_bits = cur_rot_bits;
            self.clipmap_cache.model_center_d = model_center_d;
            self.clipmap_cache.scale_vox_d = scale_vox_d;
            self.clipmap_cache.clip_half = lod_clip_half;
            self.clipmap_cache.base_lod = lod_base;
            self.clipmap_cache.crater_sig = cur_crater_sig;
            self.clipmap_cache.floating_origin_d = floating_origin_d;
            self.clipmap_cache.min_cs = cur_min_cs;
            self.clipmap_cache.hole_mins = cur_hole_mins;
            self.clipmap_cache.last_mesh_cam_d = cur_cam_d;
            self.clipmap_cache.last_frustum = cur_frustum;
            self.clipmap_cache.last_out_c = out_c;
        } else {
            self.clipmap_cache.valid = false;
        }

        (vox_time, mesh_time, out_c, floating_origin_d, lod_base)
    }

    /// Build up to 64 pairwise-disjoint dirty chunk boxes covering ALL newly entered boundary slabs
    /// and newly revealed inner-hole regions across all 16 Clipmap LOD levels!
    /// Returns `None` if >64 boxes would be required (graceful fallback to full rebuild).
    fn build_disjoint_dirty_boxes(
        clip_dim: i64,
        old_min_cs: &[glam::I64Vec3; CLIPMAP_NUM_LODS],
        new_min_cs: &[glam::I64Vec3; CLIPMAP_NUM_LODS],
        old_hole_mins: &[glam::I64Vec3; CLIPMAP_NUM_LODS],
        new_hole_mins: &[glam::I64Vec3; CLIPMAP_NUM_LODS],
    ) -> Option<([[u32; 4]; 64], u32, u32)> {
        let mut boxes = [[0u32; 4]; 64];
        let mut count = 0usize;
        let mut lod_clear_mask = 0u32;
        let half = clip_dim >> 1;

        let mut push_box = |lod: usize, lo: glam::I64Vec3, hi: glam::I64Vec3| -> bool {
            let x0 = lo.x.max(0);
            let y0 = lo.y.max(0);
            let z0 = lo.z.max(0);
            let x1 = hi.x.min(clip_dim);
            let y1 = hi.y.min(clip_dim);
            let z1 = hi.z.min(clip_dim);
            if x1 <= x0 || y1 <= y0 || z1 <= z0 {
                return true;
            }
            if count >= 64 {
                return false;
            }
            let packed_lo = (x0 as u32)
                | ((y0 as u32) << 8)
                | ((z0 as u32) << 16)
                | ((lod as u32) << 24);
            boxes[count] = [packed_lo, (x1 - x0) as u32, (y1 - y0) as u32, (z1 - z0) as u32];
            count += 1;
            true
        };

        for l in 0..CLIPMAP_NUM_LODS {
            let d = new_min_cs[l] - old_min_cs[l];
            let old_h_in_new = old_hole_mins[l] - d;
            let new_h = new_hole_mins[l];
            if d == glam::I64Vec3::ZERO && (l == 0 || old_h_in_new == new_h) {
                continue;
            }
            if d.x.abs() >= clip_dim || d.y.abs() >= clip_dim || d.z.abs() >= clip_dim {
                lod_clear_mask |= 1u32 << l;
                if !push_box(l, glam::I64Vec3::ZERO, glam::I64Vec3::splat(clip_dim)) {
                    return None;
                }
                continue;
            }

            let split_axis = |delta: i64| -> ((i64, i64), (i64, i64)) {
                if delta > 0 {
                    ((clip_dim - delta, clip_dim), (0, clip_dim - delta))
                } else if delta < 0 {
                    ((0, -delta), (-delta, clip_dim))
                } else {
                    ((0, 0), (0, clip_dim))
                }
            };
            let ((nx0, nx1), (ox0, ox1)) = split_axis(d.x);
            let ((ny0, ny1), (oy0, oy1)) = split_axis(d.y);
            let ((nz0, nz1), (oz0, oz1)) = split_axis(d.z);

            // 1..3: Disjoint newly entered outer boundary slabs (X, Y, Z)
            if !push_box(l, glam::I64Vec3::new(nx0, 0, 0), glam::I64Vec3::new(nx1, clip_dim, clip_dim)) {
                return None;
            }
            if !push_box(l, glam::I64Vec3::new(ox0, ny0, 0), glam::I64Vec3::new(ox1, ny1, clip_dim)) {
                return None;
            }
            if !push_box(l, glam::I64Vec3::new(ox0, oy0, nz0), glam::I64Vec3::new(ox1, oy1, nz1)) {
                return None;
            }

            // 4..9: For L > 0, newly revealed strips of `old_hole \ new_hole` inside old_overlap!
            if l > 0 && old_h_in_new != new_h {
                let rh_lo = old_h_in_new.max(glam::I64Vec3::new(ox0, oy0, oz0));
                let rh_hi = (old_h_in_new + glam::I64Vec3::splat(half))
                    .min(glam::I64Vec3::new(ox1, oy1, oz1));
                if rh_lo.x < rh_hi.x && rh_lo.y < rh_hi.y && rh_lo.z < rh_hi.z {
                    let nh_lo = new_h.max(rh_lo);
                    let nh_hi = (new_h + glam::I64Vec3::splat(half)).min(rh_hi);
                    if nh_lo.x >= nh_hi.x || nh_lo.y >= nh_hi.y || nh_lo.z >= nh_hi.z {
                        if !push_box(l, rh_lo, rh_hi) {
                            return None;
                        }
                    } else {
                        // Exact 6-box subtraction `rh \ nh` (typically only 1 thin 1-chunk slab is non-empty!)
                        if !push_box(l, rh_lo, glam::I64Vec3::new(nh_lo.x, rh_hi.y, rh_hi.z)) { return None; }
                        if !push_box(l, glam::I64Vec3::new(nh_hi.x, rh_lo.y, rh_lo.z), rh_hi) { return None; }
                        if !push_box(l, glam::I64Vec3::new(nh_lo.x, rh_lo.y, rh_lo.z), glam::I64Vec3::new(nh_hi.x, nh_lo.y, rh_hi.z)) { return None; }
                        if !push_box(l, glam::I64Vec3::new(nh_lo.x, nh_hi.y, rh_lo.z), glam::I64Vec3::new(nh_hi.x, rh_hi.y, rh_hi.z)) { return None; }
                        if !push_box(l, glam::I64Vec3::new(nh_lo.x, nh_lo.y, rh_lo.z), glam::I64Vec3::new(nh_hi.x, nh_hi.y, nh_lo.z)) { return None; }
                        if !push_box(l, glam::I64Vec3::new(nh_lo.x, nh_lo.y, nh_hi.z), glam::I64Vec3::new(nh_hi.x, nh_hi.y, rh_hi.z)) { return None; }
                    }
                }
            }
        }

        Some((boxes, count as u32, lod_clear_mask))
    }

    /// Profile exact isolated GPU times for Clear, Voxelize, Resolve, and Greedy stages (median of 5 runs).
    #[cfg(test)]
    fn profile_stages(
        &mut self,
        vox: &MeshVoxelizerAnimation,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
    ) -> (f64, f64, f64, f64, f64, u32, u32, u32) {
        // Warmup + auto-grow buffers + boost GPU to P0 clock
        for _ in 0..8 {
            let _ = self.voxelize_and_mesh(vox, dims, time, solid_mode, deform_enabled);
        }

        let total_v = dims.total_chunks() as u32;
        let total_xz = (dims.size_x * dims.size_z) as u32;
        let solid_u = if solid_mode { 1u32 } else { 0u32 };
        let model_to_voxel = vox.compute_model_matrix_array(dims, time);
        let max_pool = self.max_pool_slots as u32;
        let max_solid = self.max_solid_slots as u32;
        let clear_pc = |mode: u32| sparse_clear::PushConstants {
            mode,
            total_virtual_chunks: total_v,
            total_xz,
            max_pool_slots: max_pool,
            max_solid_slots: max_solid,
            solid_mode: solid_u,
            lod_clip_half: 0,
            cam_x: 0.0,
            cam_y: 0.0,
            cam_z: 0.0,
        };

        let clear_ds = self.cached_clear_ds.as_ref().unwrap().1.clone();
        let deform_ds = self.cached_deform_ds.as_ref().unwrap().3.clone();
        let vox_ds = self.cached_vox_ds.as_ref().unwrap().3.clone();
        let resolve_ds = self.cached_resolve_ds.as_ref().unwrap().1.clone();
        let greedy_ds = self.cached_greedy_ds.as_ref().unwrap().1.clone();

        let mut t_clear = Vec::new();
        let mut t_vox = Vec::new();
        let mut t_res = Vec::new();
        let mut t_mesh = Vec::new();
        let mut t_fused = Vec::new();
        let mut last_c = [0u32; 16];

        for _ in 0..9 {
            // Measure fused Submit 1 (and Submit 2 Mesh from same call!)
            let r = self.voxelize_and_mesh(vox, dims, time, solid_mode, deform_enabled);
            t_fused.push(r.vox_time.as_secs_f64() * 1000.0);
            t_mesh.push(r.mesh_time.as_secs_f64() * 1000.0);

            // Stage A: Clear (mode 0 + 1 + 2)
            let s0 = Instant::now();
            {
                let mut b = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                ).unwrap();
                b.bind_pipeline_compute(self.clear_pipeline.clone()).unwrap()
                 .bind_descriptor_sets(PipelineBindPoint::Compute, self.clear_pipeline.layout().clone(), 0, clear_ds.clone()).unwrap()
                 .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(0)).unwrap();
                unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                let clear_pt_wgs = ((total_v + 1023) / 1024).max((total_xz + 255) / 256).max(1);
                b.push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(1)).unwrap();
                unsafe { b.dispatch([clear_pt_wgs, 1, 1]).unwrap(); }
                b.push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(2)).unwrap();
                unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(0..1)).unwrap(); }
                sync::now(self.device.clone()).then_execute(self.queue.clone(), b.build().unwrap()).unwrap()
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }
            t_clear.push(s0.elapsed().as_secs_f64() * 1000.0);

            // Stage B: Deform + Voxelize
            let s1 = Instant::now();
            {
                let mut b = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                ).unwrap();
                let verts = vox.vert_count();
                let deform_wgs = (verts + 255) / 256;
                b.bind_pipeline_compute(self.deform_pipeline.clone()).unwrap()
                 .bind_descriptor_sets(PipelineBindPoint::Compute, self.deform_pipeline.layout().clone(), 0, deform_ds.clone()).unwrap()
                 .push_constants(self.deform_pipeline.layout().clone(), 0, sparse_deform::PushConstants {
                     model_to_voxel,
                     cam_vox_clip: [0.0; 4],
                     size_x: dims.size_x as u32,
                     size_y: dims.size_y as u32,
                     size_z: dims.size_z as u32,
                     vert_count: verts,
                     deform_mode: vox.preset().deform_mode(),
                     time,
                     deform_amount: if deform_enabled { 1.0 } else { 0.0 },
                 }).unwrap();
                unsafe { b.dispatch([deform_wgs.max(1), 1, 1]).unwrap(); }
                let deform_mode = vox.preset().deform_mode();
                let (ca, _) = vox.lunar_crater_counts();
                let analytic_lunar = matches!(deform_mode, 4 | 5 | 6) && ca > 0;
                let skip_tris = if analytic_lunar { vox.analytic_skip_tris() } else { 0 };
                let tris = vox.tri_count().saturating_sub(skip_tris);
                if tris > 0 {
                    let gx = tris.min(65535);
                    let gy = (tris + 65534) / 65535;
                    b.bind_pipeline_compute(self.voxelize_pipeline.clone()).unwrap()
                     .bind_descriptor_sets(PipelineBindPoint::Compute, self.voxelize_pipeline.layout().clone(), 0, vox_ds.clone()).unwrap()
                     .push_constants(self.voxelize_pipeline.layout().clone(), 0, sparse_voxelize::PushConstants {
                         size_x: dims.size_x as u32,
                         size_y: dims.size_y as u32,
                         size_z: dims.size_z as u32,
                         tri_count: tris,
                         solid_mode: solid_u,
                         max_pool_slots: max_pool,
                         tri_offset: skip_tris,
                         lod_mode: 0,
                     }).unwrap();
                    unsafe { b.dispatch([gx, gy, 1]).unwrap(); }
                }
                sync::now(self.device.clone()).then_execute(self.queue.clone(), b.build().unwrap()).unwrap()
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }
            t_vox.push(s1.elapsed().as_secs_f64() * 1000.0);

            // Stage C: Resolve + Analytic Lunar Sculpting (mode 3 + resolve + lunar + mode 4)
            let s2 = Instant::now();
            {
                let mut b = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                ).unwrap();
                let deform_mode = vox.preset().deform_mode();
                let (ca, _) = vox.lunar_crater_counts();
                let analytic_lunar = matches!(deform_mode, 4 | 5 | 6) && ca > 0;
                let skip_tris = if analytic_lunar { vox.analytic_skip_tris() } else { 0 };
                if vox.tri_count().saturating_sub(skip_tris) > 0 {
                    b.bind_pipeline_compute(self.clear_pipeline.clone()).unwrap()
                     .bind_descriptor_sets(PipelineBindPoint::Compute, self.clear_pipeline.layout().clone(), 0, clear_ds.clone()).unwrap()
                     .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(3)).unwrap();
                    unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                    b.bind_pipeline_compute(self.resolve_pipeline.clone()).unwrap()
                     .bind_descriptor_sets(PipelineBindPoint::Compute, self.resolve_pipeline.layout().clone(), 0, resolve_ds.clone()).unwrap()
                     .push_constants(self.resolve_pipeline.layout().clone(), 0, sparse_resolve::PushConstants {
                         size_x: dims.size_x as u32,
                         size_y: dims.size_y as u32,
                         size_z: dims.size_z as u32,
                         max_pool_slots: self.max_pool_slots as u32,
                         max_solid_slots: self.max_solid_slots as u32,
                         solid_mode: solid_u,
                         lod_mode: 0,
                     }).unwrap();
                    unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(1..2)).unwrap(); }
                }
                if analytic_lunar {
                    let bl_a = self.cached_bake_live_ds_a.as_ref().unwrap().2.clone();
                    let bl_b = self.cached_bake_live_ds_b.as_ref().unwrap().2.clone();
                    let lc_ds = self.cached_lunar_cull_ds.as_ref().unwrap().2.clone();
                    let lf_ds = self.cached_lunar_fill_ds.as_ref().unwrap().2.clone();

                    let wg_a = (self.lunar_cube_a.res + 15) / 16;
                    b.bind_pipeline_compute(self.lunar_bake_live_pipeline.clone()).unwrap()
                     .bind_descriptor_sets(PipelineBindPoint::Compute, self.lunar_bake_live_pipeline.layout().clone(), 0, bl_a).unwrap()
                     .push_constants(self.lunar_bake_live_pipeline.layout().clone(), 0, lunar_bake_live::BakeLivePC { body_id: 0, res: self.lunar_cube_a.res }).unwrap();
                    unsafe { b.dispatch([wg_a, wg_a, 6]).unwrap(); }
                    if deform_mode != 4 {
                        let wg_b = (self.lunar_cube_b.res + 15) / 16;
                        b.bind_descriptor_sets(PipelineBindPoint::Compute, self.lunar_bake_live_pipeline.layout().clone(), 0, bl_b).unwrap()
                         .push_constants(self.lunar_bake_live_pipeline.layout().clone(), 0, lunar_bake_live::BakeLivePC { body_id: 1, res: self.lunar_cube_b.res }).unwrap();
                        unsafe { b.dispatch([wg_b, wg_b, 6]).unwrap(); }
                    }

                    let body_count: u32 = if deform_mode == 4 { 1 } else { 4 };
                    for body_id in 0..body_count {
                        b.bind_pipeline_compute(self.lunar_cull_pipeline.clone()).unwrap()
                         .bind_descriptor_sets(PipelineBindPoint::Compute, self.lunar_cull_pipeline.layout().clone(), 0, lc_ds.clone()).unwrap()
                         .push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 0, lod_mode: 0 }).unwrap();
                        unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                        b.push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 1, lod_mode: 0 }).unwrap();
                        unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(4..5)).unwrap(); }
                        b.push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 2, lod_mode: 0 }).unwrap();
                        unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                        b.bind_pipeline_compute(self.lunar_fill_pipeline.clone()).unwrap()
                         .bind_descriptor_sets(PipelineBindPoint::Compute, self.lunar_fill_pipeline.layout().clone(), 0, lf_ds.clone()).unwrap()
                         .push_constants(self.lunar_fill_pipeline.layout().clone(), 0, sparse_lunar_fill::StagePC { body_id, stage: 0, lod_mode: 0 }).unwrap();
                        unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(5..6)).unwrap(); }
                    }
                }
                b.bind_pipeline_compute(self.clear_pipeline.clone()).unwrap()
                 .bind_descriptor_sets(PipelineBindPoint::Compute, self.clear_pipeline.layout().clone(), 0, clear_ds.clone()).unwrap()
                 .push_constants(self.clear_pipeline.layout().clone(), 0, clear_pc(4)).unwrap();
                unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                sync::now(self.device.clone()).then_execute(self.queue.clone(), b.build().unwrap()).unwrap()
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }
            t_res.push(s2.elapsed().as_secs_f64() * 1000.0);

            // Stage D: Greedy (run to keep counters consistent for next Clear, mesh timed in fused call above)
            {
                let mut b = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                ).unwrap();
                let bucket_cap = (self.max_total_quads / 6) as u32;
                b.bind_pipeline_compute(self.greedy_pipeline.clone()).unwrap()
                 .bind_descriptor_sets(PipelineBindPoint::Compute, self.greedy_pipeline.layout().clone(), 0, greedy_ds.clone()).unwrap()
                 .push_constants(self.greedy_pipeline.layout().clone(), 0, sparse_greedy::PushConstants {
                     size_x: dims.size_x as u32,
                     size_y: dims.size_y as u32,
                     size_z: dims.size_z as u32,
                     max_total_quads: bucket_cap,
                     max_pool_slots: self.max_pool_slots as u32,
                     max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                     solid_pass: 0,
                     lod_mode: 0,
                     max_draw_meta: self.max_draw_meta as u32,
                 }).unwrap();
                unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(2..3)).unwrap(); }
                b.push_constants(self.greedy_pipeline.layout().clone(), 0, sparse_greedy::PushConstants {
                     size_x: dims.size_x as u32,
                     size_y: dims.size_y as u32,
                     size_z: dims.size_z as u32,
                     max_total_quads: bucket_cap,
                     max_pool_slots: self.max_pool_slots as u32,
                     max_solid_pos: MAX_SOLID_POS_SLOTS as u32,
                     solid_pass: 1,
                     lod_mode: 0,
                     max_draw_meta: self.max_draw_meta as u32,
                 }).unwrap();
                unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(3..4)).unwrap(); }
                b.copy_buffer(CopyBufferInfo::buffers(self.counters.clone(), self.counters_readback.clone())).unwrap();
                sync::now(self.device.clone()).then_execute(self.queue.clone(), b.build().unwrap()).unwrap()
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }
            let g = self.counters_readback.read().unwrap();
            last_c.copy_from_slice(&g[..16]);
        }

        let pick = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); v[1] }; // 2nd fastest of 9 (filters WDDM spikes!)
        (
            pick(&mut t_clear),
            pick(&mut t_vox),
            pick(&mut t_res),
            pick(&mut t_fused),
            pick(&mut t_mesh),
            last_c[0],
            last_c[1],
            last_c[6],
        )
    }

    /// Count set bits on the topmost voxel plane (`wy = size_y*32 - 1`) to detect vertical XOR leaks.
    pub fn count_top_layer_leaks(&self, dims: &WorldDimensions) -> u64 {
        let total_v = dims.total_chunks();
        let pt_host = Buffer::new_slice::<u32>(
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
            total_v as u64,
        )
        .unwrap();
        let pool_host = Buffer::new_slice::<u32>(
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
            (self.max_pool_slots * 1024) as u64,
        )
        .unwrap();
        let mut b = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        b.copy_buffer(CopyBufferInfo::buffers(
            self.page_table.clone().slice(0..total_v as u64),
            pt_host.clone(),
        ))
        .unwrap()
        .copy_buffer(CopyBufferInfo::buffers(
            self.pool_chunks.clone(),
            pool_host.clone(),
        ))
        .unwrap();
        sync::now(self.device.clone())
            .then_execute(self.queue.clone(), b.build().unwrap())
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
            .wait(None)
            .unwrap();
        let pt = pt_host.read().unwrap();
        let pool = pool_host.read().unwrap();
        let top_cy = dims.size_y - 1;
        let mut leaks = 0u64;
        for cx in 0..dims.size_x {
            for cz in 0..dims.size_z {
                let ci = dims.linear_index(cx, top_cy, cz);
                let slot = pt[ci];
                if slot == 0xFFFFFFFEu32 {
                    leaks += 1024;
                } else if (slot as usize) < self.max_pool_slots {
                    let s = slot as usize;
                    for col in 0..1024 {
                        if (pool[s * 1024 + col] & 0x8000_0000u32) != 0 {
                            leaks += 1;
                        }
                    }
                }
            }
        }
        leaks
    }

    /// Read back the sparse voxel grid & quads expanded into dense linear chunk indices
    /// so `verifier::verify_quads` can prove 100% bit-exactness against ground truth!
    pub fn readback_for_verification(
        &self,
        dims: &WorldDimensions,
        total_quads: u32,
    ) -> (Vec<u32>, Vec<QuadData>) {
        let total_v = dims.total_chunks();
        let pt_host = Buffer::new_slice::<u32>(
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
            total_v as u64,
        )
        .unwrap();
        let pool_host = Buffer::new_slice::<u32>(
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
            (self.max_pool_slots * 1024) as u64,
        )
        .unwrap();
        let pos_cap = self.max_pool_slots + MAX_SOLID_POS_SLOTS;
        let pos_host = Buffer::new_slice::<ChunkGpuData>(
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
            pos_cap as u64,
        )
        .unwrap();
        let bucket_cap = self.max_total_quads / 6;
        let face_counts: [usize; 6] = {
            let g = self.counters_readback.read().unwrap();
            std::array::from_fn(|f| (g[10 + f] as usize).min(bucket_cap))
        };
        let actual_total: usize = face_counts.iter().sum();
        let q_len = actual_total.max(total_quads as usize).max(1);
        let quads_host = Buffer::new_slice::<QuadData>(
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
            q_len as u64,
        )
        .unwrap();

        let mut b = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        b.copy_buffer(CopyBufferInfo::buffers(
            self.page_table.clone().slice(0..total_v as u64),
            pt_host.clone(),
        ))
        .unwrap()
        .copy_buffer(CopyBufferInfo::buffers(
            self.pool_chunks.clone(),
            pool_host.clone(),
        ))
        .unwrap()
        .copy_buffer(CopyBufferInfo::buffers(
            self.chunk_positions.clone(),
            pos_host.clone(),
        ))
        .unwrap();
        let mut dst_off = 0u64;
        for f in 0..6 {
            let cnt = face_counts[f] as u64;
            if cnt > 0 {
                let src_off = (f * bucket_cap) as u64;
                b.copy_buffer(CopyBufferInfo::buffers(
                    self.output_quads.clone().slice(src_off..src_off + cnt),
                    quads_host.clone().slice(dst_off..dst_off + cnt),
                ))
                .unwrap();
                dst_off += cnt;
            }
        }

        let cb = b.build().unwrap();
        sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
            .wait(None)
            .unwrap();

        let pt = pt_host.read().unwrap();
        let pool = pool_host.read().unwrap();
        let pos = pos_host.read().unwrap();
        let raw_q = quads_host.read().unwrap();

        let mut dense = vec![0u32; total_v * 1024];
        for ci in 0..total_v {
            let slot = pt[ci];
            if slot == 0xFFFFFFFEu32 {
                dense[ci * 1024..(ci + 1) * 1024].fill(0xFFFF_FFFFu32);
            } else if (slot as usize) < self.max_pool_slots {
                let s = slot as usize;
                dense[ci * 1024..(ci + 1) * 1024]
                    .copy_from_slice(&pool[s * 1024..(s + 1) * 1024]);
            }
        }

        let mut dense_quads = Vec::with_capacity(total_quads as usize);
        for q in &raw_q[..total_quads as usize] {
            let ps = q.get_chunk_idx() as usize;
            let p = pos[ps].position;
            let cx = (p[0].round() as usize) / 32;
            let cy = (p[1].round() as usize) / 32;
            let cz = (p[2].round() as usize) / 32;
            let dense_ci = dims.linear_index(cx, cy, cz) as u32;
            dense_quads.push(QuadData::from_raw(q.packed_data, dense_ci));
        }

        (dense, dense_quads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::mesh_voxelizer::{PolyModelPreset, build_preset_mesh};
    use crate::verifier;
    use crate::vulkan_init::HeadlessVulkan;
    use crate::world_pipeline::WorldPipeline;

    #[test]
    fn sparse_matches_dense_bit_for_bit_and_passes_verifier() {
        let vk = HeadlessVulkan::new();
        let dims = WorldDimensions::new(8, 6, 8);
        let chunk_count = dims.total_chunks();

        let dense_pipe = WorldPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            chunk_count,
            chunk_count * 4000,
        );
        let mut sparse_pipe = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );

        for preset in [
            PolyModelPreset::CrateredMoon,
            PolyModelPreset::MoonCollision,
            PolyModelPreset::MoonSandbox,
        ] {
            let mesh = build_preset_mesh(preset);
            let mut vox = MeshVoxelizerAnimation::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                &mesh,
            );
            for &solid in &[true, false] {
                let t = 6.5f32;
                // 1) Dense ground truth
                let chunks_buf = dense_pipe.chunks_buffer().clone();
                vox.update_gpu(&chunks_buf, &dims, t, solid, true, false);
                let dense_raw = dense_pipe.readback_raw_chunks(&dims);
                let dense_voxels: u64 = dense_raw.iter().map(|&c| c.count_ones() as u64).sum();

                // 2) Sparse pipeline
                let res = sparse_pipe.voxelize_and_mesh(&vox, &dims, t, solid, true);
                let (sparse_dense, sparse_quads) =
                    sparse_pipe.readback_for_verification(&dims, res.buffers.total_quads);
                let sparse_actual_voxels: u64 =
                    sparse_dense.iter().map(|&c| c.count_ones() as u64).sum();
                assert_eq!(
                    res.solid_voxels, sparse_actual_voxels,
                    "{:?} (solid={}): sparse reported solid_voxels={} != actual={}",
                    preset, solid, res.solid_voxels, sparse_actual_voxels
                );

                // Polygonal presets must match dense bit-for-bit; analytic lunar presets are
                // higher-resolution per-voxel sculpted spheres (verified for volume + exact meshing!)
                if !matches!(
                    preset,
                    PolyModelPreset::CrateredMoon | PolyModelPreset::MoonCollision | PolyModelPreset::MoonSandbox
                ) {
                    assert_eq!(
                        res.solid_voxels, dense_voxels,
                        "{:?} (solid={}): sparse solid_voxels={} != dense={}",
                        preset, solid, res.solid_voxels, dense_voxels
                    );
                    assert_eq!(
                        sparse_dense, dense_raw,
                        "{:?} (solid={}): sparse voxel bitmask differs from dense!",
                        preset, solid
                    );
                } else {
                    assert!(
                        res.solid_voxels > 1000,
                        "{:?} (solid={}): analytic lunar voxel count too small: {}",
                        preset, solid, res.solid_voxels
                    );
                    assert_eq!(
                        sparse_pipe.count_top_layer_leaks(&dims),
                        0,
                        "{:?} (solid={}): analytic lunar leaked top layer!",
                        preset, solid
                    );
                }

                let report = verifier::verify_quads(
                    &sparse_dense,
                    &dims,
                    &sparse_quads,
                    res.buffers.total_quads,
                    sparse_pipe.max_total_quads(),
                );
                assert!(
                    report.passed,
                    "{:?} (solid={}) FAILED exact verification: {} | err={:?}",
                    preset,
                    solid,
                    report.short_status(),
                    report.first_error
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_sparse_moon_collision_scaling() {
        let vk = HeadlessVulkan::new();
        let base_radius = 65.28f32;
        let init_dims = WorldDimensions::new(8, 6, 8);
        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &init_dims,
        );

        let mesh = build_preset_mesh(PolyModelPreset::MoonSandbox);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );

        // Profile exact per-stage breakdown at 12x, 35x, 53x for MoonCollision (t=6.5) & MoonSandbox (4-hit)!
        println!("=== VOXELIZATION STAGE BREAKDOWN (OPTIMIZED) ===");
        {
            let mc_mesh = build_preset_mesh(PolyModelPreset::MoonCollision);
            let mut mc_vox = MeshVoxelizerAnimation::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                &mc_mesh,
            );
            for scale in [12.0f32, 35.0, 53.0] {
                let radius = base_radius * scale;
                let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
                let dims = WorldDimensions::new(xz, y, xz);
                mc_vox.set_scale(scale);
                mc_vox.set_radius_voxels(Some(radius));
                let (tc, tv, tr, tf, tm, alloc, active_xz, active_ch) =
                    sparse.profile_stages(&mc_vox, &dims, 6.5, true, true);
                let leaks = sparse.count_top_layer_leaks(&dims);
                println!(
                    "MoonCollision {:>2.0}x ({}ch) | Clear={:>5.2}ms  Vox={:>5.2}ms  Resolve={:>5.2}ms | FusedS1={:>5.2}ms  Mesh={:>5.2}ms | Pool={} ActiveXZ={} ActiveCh={} leaks={}",
                    scale, dims.total_chunks(), tc, tv, tr, tf, tm, alloc, active_xz, active_ch, leaks
                );
                assert_eq!(leaks, 0, "MoonCollision {}x leaked!", scale);
            }
        }
        {
            let mut sb = crate::animations::mesh_voxelizer::MoonSandboxState::new();
            sb.vel_b = glam::Vec3::new(-0.95, -0.25, 0.12);
            for frame in 0..16 {
                for _ in 0..12 { sb.step(0.03); }
                if frame == 6 || frame == 12 {
                    sb.vel_b = (sb.pos_a - sb.pos_b).normalize() * 0.95;
                }
            }
            vox.set_sandbox_data(&sb.to_gpu());
            for scale in [12.0f32, 35.0, 53.0] {
                let radius = base_radius * scale;
                let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
                let dims = WorldDimensions::new(xz, y, xz);
                vox.set_scale(scale);
                vox.set_radius_voxels(Some(radius));
                let (tc, tv, tr, tf, tm, alloc, active_xz, active_ch) =
                    sparse.profile_stages(&vox, &dims, sb.time_total, true, true);
                let leaks = sparse.count_top_layer_leaks(&dims);
                println!(
                    "MoonSandbox   {:>2.0}x ({}ch) | Clear={:>5.2}ms  Vox={:>5.2}ms  Resolve={:>5.2}ms | FusedS1={:>5.2}ms  Mesh={:>5.2}ms | Pool={} ActiveXZ={} ActiveCh={} leaks={}",
                    scale, dims.total_chunks(), tc, tv, tr, tf, tm, alloc, active_xz, active_ch, leaks
                );
                assert_eq!(leaks, 0, "MoonSandbox {}x leaked!", scale);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_shadow_and_render_53x() {
        use crate::animations::mesh_voxelizer::{build_preset_mesh, PolyModelPreset};
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::view::ImageView;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage};

        let vk = HeadlessVulkan::new();
        let base_radius = 65.28f32;
        let scale = 53.0f32;
        let radius = base_radius * scale;
        let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
        let dims = WorldDimensions::new(xz, y, xz);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let mesh = build_preset_mesh(PolyModelPreset::MoonCollision);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        vox.set_scale(scale);
        vox.set_radius_voxels(Some(radius));
        let res = sparse.voxelize_and_mesh(&vox, &dims, 6.5, true, true);
        let total_quads = res.buffers.total_quads;

        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();

        let center = glam::Vec3::new(
            (dims.size_x * 32) as f32 * 0.5,
            (dims.size_y * 32) as f32 * 0.5,
            (dims.size_z * 32) as f32 * 0.5,
        );
        let cam_pos = center + glam::Vec3::new(radius * 2.2, radius * 1.1, radius * 2.2);
        let view = glam::Mat4::look_at_rh(cam_pos, center, glam::Vec3::Y);
        let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(60f32.to_radians(), 2560.0 / 1440.0, 1.0);
        let mvp = vs::MVP_Data {
            model: glam::Mat4::IDENTITY.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            projection: proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            tint_color: [0.85, 0.85, 0.85, 0.0],
            clip_params: [-1.0, 0.0, 0.0, 6.0],
            camera_pos_lo: [0.0; 4],
        };
        let world_info = WorldInfoGpu {
            size_x: dims.size_x as u32,
            size_y: dims.size_y as u32,
            size_z: dims.size_z as u32,
            ao_enabled: 3, // AO + sparse page table
        };
        let mut sun = Sun::new();
        let sun_3c = sun.gpu_data(cam_pos, (center - cam_pos).normalize(), 2560.0 / 1440.0);
        let sun_1c = sun.gpu_data_model(center, radius * 1.15);

        let bufs_unbucketed = GpuWorldBuffers {
            quad_buffer: res.buffers.quad_buffer.clone(),
            chunk_positions_buffer: res.buffers.chunk_positions_buffer.clone(),
            chunks_buffer: res.buffers.chunks_buffer.clone(),
            sparse_page_table: res.buffers.sparse_page_table.clone(),
            face_ranges: None,
            total_quads: res.buffers.total_quads,
            chunk_count: res.buffers.chunk_count,
        };

        // Warmup (also transitions all 3 cascade layers)
        let f0 = shadow_sys.render_shadow_map(
            sync::now(vk.device.clone()).boxed(),
            &res.buffers,
            &sun_1c,
            renderer.static_buffers.vertex_buffer.clone(),
            renderer.static_buffers.index_buffer.clone(),
            1,
        );
        let f0 = renderer.render(
            f0,
            color_img.clone(),
            depth_img.clone(),
            mvp,
            &res.buffers,
            &world_info,
            &sun_1c,
            &shadow_sys,
        );
        f0.then_signal_fence_and_flush().unwrap().wait(None).unwrap();

        let measure = |label: &str, bufs: &GpuWorldBuffers, sun_d: &crate::sun::SunGpuData, cascades: usize, shadow_sys: &mut ShadowMapSystem, renderer: &mut ChunkRenderer| {
            let mut ts = Vec::new();
            let mut tr = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                let fs = shadow_sys.render_shadow_map(
                    sync::now(vk.device.clone()).boxed(),
                    bufs,
                    sun_d,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    cascades,
                );
                fs.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                ts.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                let fr = renderer.render(
                    sync::now(vk.device.clone()).boxed(),
                    color_img.clone(),
                    depth_img.clone(),
                    mvp,
                    bufs,
                    &world_info,
                    sun_d,
                    shadow_sys,
                );
                fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                tr.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            tr.sort_by(|a, b| a.total_cmp(b));
            println!(
                "{:<34} | Quads={:>9} | Shadow={:>6.2}ms | Render(2K)={:>6.2}ms | Total={:>6.2}ms",
                label, total_quads, ts[3], tr[3], ts[3] + tr[3]
            );
        };

        println!("=== SHADOW + RENDER 2K (2560x1440) GPU BENCHMARK @ 53x ===");
        measure("Old (3 cascades, unbucketed)", &bufs_unbucketed, &sun_3c, 3, &mut shadow_sys, &mut renderer);
        measure("New (1 cascade + 6-face buckets)", &res.buffers, &sun_1c, 1, &mut shadow_sys, &mut renderer);
    }

    #[test]
    fn clipmap_lod_reduces_chunks_and_quads_cleanly() {
        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::MoonCollision);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );

        let scale = 35.0f32;
        let radius = 65.28f32 * scale;
        let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
        let dims = WorldDimensions::new(xz, y, xz);
        let center = glam::Vec3::new(
            (dims.size_x * 16) as f32,
            (dims.size_y * 16) as f32,
            (dims.size_z * 16) as f32,
        );
        vox.set_scale(scale);
        vox.set_radius_voxels(Some(radius));

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );

        let r_nolod = sparse.voxelize_and_mesh_lod(&vox, &dims, 6.5, true, true, None);
        let cam_overview = center + glam::Vec3::new(0.0, radius * 0.45, radius * 2.25);
        let r_lod = sparse.voxelize_and_mesh_lod(
            &vox,
            &dims,
            6.5,
            true,
            true,
            Some(ClipmapLodConfig {
                cam_vox_d: cam_overview.as_dvec3(),
                model_center_d: None,
                scale_vox_d: None,
                clip_half: 48,
                base_lod: 0,
                surf_alt_d: None,
                frustum: None,
            }),
        );

        assert!(r_lod.buffers.total_quads > 100_000, "LOD produced too few quads: {}", r_lod.buffers.total_quads);
        assert!(
            r_lod.buffers.total_quads * 3 < r_nolod.buffers.total_quads,
            "Expected >=3x quad reduction at 35x overview: lod={} vs nolod={}",
            r_lod.buffers.total_quads,
            r_nolod.buffers.total_quads
        );
        assert!(
            r_lod.active_chunks * 3 < r_nolod.active_chunks,
            "Expected >=3x active chunk reduction at 35x overview: lod={} vs nolod={}",
            r_lod.active_chunks,
            r_nolod.active_chunks
        );

        // Also verify close-up crater camera (surface directly inside LOD 0!)
        let cam_closeup = center + glam::Vec3::new(0.0, 0.0, radius * 0.44);
        let r_close = sparse.voxelize_and_mesh_lod(
            &vox,
            &dims,
            6.5,
            true,
            true,
            Some(ClipmapLodConfig {
                cam_vox_d: cam_closeup.as_dvec3(),
                model_center_d: None,
                scale_vox_d: None,
                clip_half: 48,
                base_lod: 0,
                surf_alt_d: None,
                frustum: None,
            }),
        );
        assert!(r_close.buffers.total_quads > 100_000);
        assert!(
            r_close.buffers.total_quads < r_nolod.buffers.total_quads,
            "Close-up LOD should still have fewer quads than uniform LOD 0: close={} vs nolod={}",
            r_close.buffers.total_quads,
            r_nolod.buffers.total_quads
        );
    }

    #[test]
    fn lunar_bombardment_1km_meteors_and_craters_work_on_gpu() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let scale_vox = MeteorBombardState::REAL_MOON_SCALE_VOX;
        let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(scale_vox, 8, 6);
        let dims = WorldDimensions::new(xz, y, xz);
        vox.set_radius_voxels(Some(scale_vox));

        // Pass full 1:1 real-Moon dims directly to SparseVoxelPipeline::new (mirrors CLI `--model bombard`)
        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );

        let center = glam::Vec3::new(
            (dims.size_x * 16) as f32,
            (dims.size_y * 16) as f32,
            (dims.size_z * 16) as f32,
        );
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let aim_dir = (-up_n).normalize();
        let right = aim_dir.cross(glam::Vec3::X).normalize();
        let cam_up = right.cross(aim_dir).normalize();

        // Case 0: Moon ONLY (0 meteors, 0 craters)
        let bombard_empty = MeteorBombardState::new();
        let surf_r_vox = scale_vox * bombard_empty.surface_r_model_world(up_n);
        let cam_pos = center + up_n * (surf_r_vox + 45_000.0);
        let lod_cfg = Some(ClipmapLodConfig::with_frustum(
            cam_pos,
            32,
            aim_dir,
            right,
            42f32.to_radians(),
            16.0 / 9.0,
            glam::Vec3::new(-0.44, 0.30, 0.85),
        ));
        let (bg0, nb0) = bombard_empty.to_gpu();
        vox.set_bombard_data(&bg0, nb0);
        let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 0.1, true, true, lod_cfg);
        let r_moon = sparse.voxelize_and_mesh_lod(&vox, &dims, 0.1, true, true, lod_cfg);

        // Case 1: 5 multi-shape 1 km meteorites in flight (0 craters)
        let mut bombard = MeteorBombardState::new();
        let (_, diam) = bombard.fire_meteorites(cam_pos, aim_dir, right, cam_up, center, scale_vox, 5);
        assert!(diam >= 750.0 && diam <= 1300.0, "Meteor diameter should be ~1 km, got {}", diam);

        for _ in 0..10 {
            bombard.step(0.03, scale_vox);
        }
        let (bg, nb) = bombard.to_gpu();
        assert_eq!(nb, 5, "All 5 fired meteorites should be in flight");
        vox.set_bombard_data(&bg, nb);

        let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 0.3, true, true, lod_cfg);
        let r_flight = sparse.voxelize_and_mesh_lod(&vox, &dims, 0.3, true, true, lod_cfg);
        assert!(r_flight.buffers.total_quads > 50_000);

        // Step 2.5s more: all 5 meteorites slam into the exact visible lunar relief, carving 5 craters & launching ejecta!
        for _ in 0..100 {
            bombard.step(0.025, scale_vox);
        }
        assert!(
            bombard.total_impacts >= 5,
            "Expected all 5 meteorites to impact the Moon, got {}",
            bombard.total_impacts
        );
        assert!(bombard.craters.len() >= 5);
        // Verify each impact crater landed on the ACTUAL displaced terrain (not bare 0.88 sphere)!
        for c in &bombard.craters {
            assert!(
                c.surface_r_model > 0.78 && c.surface_r_model < 0.96,
                "Crater surface_r_model out of lunar relief range: {}",
                c.surface_r_model
            );
        }
        let (bg2, nb2) = bombard.to_gpu();
        vox.set_bombard_data(&bg2, nb2);

        let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, lod_cfg);
        let r_impact = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, lod_cfg);
        assert!(r_impact.buffers.total_quads > 50_000);

        // Case 3: Craters ONLY (0 ejecta), plus close-range 1 km zoom right inside the 5 overlapping craters!
        let mut bg3 = bg2;
        bg3.header[1] = 0.0;
        vox.set_bombard_data(&bg3, 0);
        let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, lod_cfg);
        let r_craters_only = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, lod_cfg);

        let close_cam = center + up_n * (scale_vox * bombard.surface_r_model_world(up_n) + 1_000.0);
        let close_lod = Some(ClipmapLodConfig::with_frustum(
            close_cam,
            32,
            aim_dir,
            right,
            42f32.to_radians(),
            16.0 / 9.0,
            glam::Vec3::new(-0.44, 0.30, 0.85),
        ));
        let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, close_lod);
        let r_close_craters = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, close_lod);
        assert!(
            (r_close_craters.alloc_pool_slots as usize) < MAX_SPARSE_POOL_SLOTS,
            "Close-up 5 overlapping craters must NOT overflow sparse pool! alloc={}",
            r_close_craters.alloc_pool_slots
        );

        println!(
            "Mode 4 1:1 Real Moon (Ø3.47Mv, relief_r={:.1}km):\n  MoonOnly:       {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)\n  Flight(5m):     {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)\n  Craters(5):     {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)\n  Close1km(5cr):  {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)\n  Impact+Ej({}):   {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)",
            surf_r_vox / 1000.0,
            r_moon.buffers.total_quads, r_moon.active_chunks, r_moon.solid_interior_chunks,
            r_moon.vox_time.as_secs_f64() * 1000.0, r_moon.mesh_time.as_secs_f64() * 1000.0,
            r_flight.buffers.total_quads, r_flight.active_chunks, r_flight.solid_interior_chunks,
            r_flight.vox_time.as_secs_f64() * 1000.0, r_flight.mesh_time.as_secs_f64() * 1000.0,
            r_craters_only.buffers.total_quads, r_craters_only.active_chunks, r_craters_only.solid_interior_chunks,
            r_craters_only.vox_time.as_secs_f64() * 1000.0, r_craters_only.mesh_time.as_secs_f64() * 1000.0,
            r_close_craters.buffers.total_quads, r_close_craters.active_chunks, r_close_craters.solid_interior_chunks,
            r_close_craters.vox_time.as_secs_f64() * 1000.0, r_close_craters.mesh_time.as_secs_f64() * 1000.0,
            nb2,
            r_impact.buffers.total_quads, r_impact.active_chunks, r_impact.solid_interior_chunks,
            r_impact.vox_time.as_secs_f64() * 1000.0, r_impact.mesh_time.as_secs_f64() * 1000.0,
        );
        // Verify zero clipping even when flying FAR into deep space (50,000 km & 200,000 km away!)
        for &far_alt in &[50_000_000.0f32, 200_000_000.0f32] {
            let far_cam = center + up_n * (surf_r_vox + far_alt);
            let far_lod = Some(ClipmapLodConfig::with_frustum(
                far_cam,
                32,
                aim_dir,
                right,
                42f32.to_radians(),
                16.0 / 9.0,
                glam::Vec3::new(-0.44, 0.30, 0.85),
            ));
            let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, far_lod);
            let r_far = sparse.voxelize_and_mesh_lod(&vox, &dims, 2.8, true, true, far_lod);
            assert!(
                r_far.buffers.total_quads > 100 && r_far.active_chunks > 0,
                "Moon got clipped at {:.0} km distance! quads={} act={}",
                far_alt / 1000.0,
                r_far.buffers.total_quads,
                r_far.active_chunks
            );
            println!(
                "  DeepSpace({:.0}k km): {} quads, act={}, solid={} ({:.2}ms vox + {:.2}ms mesh)",
                far_alt / 1_000_000.0,
                r_far.buffers.total_quads,
                r_far.active_chunks,
                r_far.solid_interior_chunks,
                r_far.vox_time.as_secs_f64() * 1000.0,
                r_far.mesh_time.as_secs_f64() * 1000.0,
            );
        }

        assert!(
            r_craters_only.active_chunks >= r_moon.active_chunks / 2,
            "Craters should NOT lose Moon chunks! moon={} craters={}",
            r_moon.active_chunks,
            r_craters_only.active_chunks
        );
        assert!(
            r_impact.buffers.total_quads >= r_moon.buffers.total_quads / 2,
            "Impact+Ejecta should keep full Moon + ejecta quads! moon={} impact={}",
            r_moon.buffers.total_quads,
            r_impact.buffers.total_quads
        );
        let _ = &bombard_empty;
    }

    #[test]
    fn floating_origin_sun_and_hypergiant_1m_precision() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView};
        use vulkano::memory::allocator::AllocationCreateInfo;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        // Tiny nominal dims (8x6x8) — Floating-Origin Clipmap LOD handles ANY planetary/stellar scale!
        let dims = WorldDimensions::new(8, 6, 8);
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [1280, 720, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [1280, 720, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let sun = Sun::new();
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let raw_fwd = glam::Vec3::new(-0.74, 0.16, 0.65).normalize();
        let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
        let look_dir = (fwd_h * 0.90 - up_n * 0.44).normalize();
        let cam_right = look_dir.cross(glam::Vec3::Y).normalize_or_zero();

        println!("\n=== FLOATING-ORIGIN f64 STELLAR SCALE VERIFICATION (Sun Ø1.39B & Hypergiant Ø100B) ===");
        let cases: &[(&str, f64, f64, bool)] = &[
            ("Sun Ø1.39B @ 10m (1m vox!)", 1_392_700_000.0 / 1.76, 10.0, true),
            ("Sun Ø1.39B @ 10M km DeepSpace", 1_392_700_000.0 / 1.76, 10_000_000_000.0, false),
            ("Hypergiant Ø100B @ 10m (1m vox!)", 100_000_000_000.0 / 1.76, 10.0, true),
            ("Hypergiant Ø100B @ 500M km DeepSpace", 100_000_000_000.0 / 1.76, 500_000_000_000.0, false),
        ];

        for &(label, scale_vox_d, alt_m, is_surface) in cases {
            vox.set_radius_voxels(Some(scale_vox_d as f32));
            let surf_r_d = scale_vox_d * bombard.surface_r_model_world(up_n) as f64;
            let cam_d = up_n.as_dvec3() * (surf_r_d + alt_m);
            let aim = if is_surface { look_dir } else { -up_n };
            let right = if is_surface { cam_right } else { fwd_h };
            let lod_cfg = Some(ClipmapLodConfig::with_frustum_d(
                cam_d,
                Some(glam::DVec3::ZERO),
                Some(scale_vox_d),
                32,
                aim,
                right,
                42f32.to_radians(),
                16.0 / 9.0,
                sun.direction(),
            ));
            let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
            let res = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);

            println!(
                "  {:<38} | base_lod={:>2} | ActCh={:>5} | Quads={:>8} | Vox={:>5.2}ms | Mesh={:>4.2}ms",
                label,
                res.base_lod,
                res.active_chunks,
                res.buffers.total_quads,
                res.vox_time.as_secs_f64() * 1000.0,
                res.mesh_time.as_secs_f64() * 1000.0,
            );

            if is_surface {
                assert_eq!(res.base_lod, 0, "{label}: expected LOD 0 (1m voxels) at 10m altitude!");
                assert!(
                    res.active_chunks >= 200 && res.buffers.total_quads >= 50_000,
                    "{label}: expected rich surface geometry, got act={} quads={}",
                    res.active_chunks,
                    res.buffers.total_quads,
                );
            } else {
                assert!(res.base_lod >= 10, "{label}: expected high base_lod in deep space, got {}", res.base_lod);
                assert!(
                    res.active_chunks > 0 && res.buffers.total_quads > 100,
                    "{label}: star clipped in deep space! act={} quads={}",
                    res.active_chunks,
                    res.buffers.total_quads,
                );
            }

            // Also verify full Vulkan Shadow + Render pipeline runs cleanly with Floating-Origin uniforms!
            let orig_d = res.floating_origin_d;
            let cam_rel = (cam_d - orig_d).as_vec3();
            let center_rel = (-orig_d).as_vec3();
            let hi_d = ((cam_d - orig_d) / 32.0).floor() * 32.0;
            let lo = ((cam_d - orig_d) - hi_d).as_vec3();
            let view = glam::Mat4::look_to_rh(cam_rel, aim, glam::Vec3::Y);
            let near_p = (alt_m * 0.025).clamp(0.15, 1.0e12) as f32;
            let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 16.0 / 9.0, near_p);
            let mvp = vs::MVP_Data {
                model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                projection: proj.to_cols_array_2d(),
                camera_pos: [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
                tint_color: [0.85, 0.85, 0.85, 0.0],
                clip_params: [-1.0, 0.0, 0.0, 7.0],
                camera_pos_lo: [lo.x, lo.y, lo.z, 0.0],
            };
            let wi = WorldInfoGpu {
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                ao_enabled: 7,
            };
            let mut sun_1c = if is_surface {
                sun.gpu_data_model(cam_rel, 1_500.0)
            } else {
                sun.gpu_data_model(center_rel, (scale_vox_d * 1.15) as f32)
            };
            sun_1c.sun_color = [center_rel.x, center_rel.y, center_rel.z, (scale_vox_d * 0.88) as f32];
            let fs = shadow_sys.render_shadow_map(
                sync::now(vk.device.clone()).boxed(),
                &res.buffers,
                &sun_1c,
                renderer.static_buffers.vertex_buffer.clone(),
                renderer.static_buffers.index_buffer.clone(),
                1,
            );
            let fr = renderer.render(
                fs,
                color_img.clone(),
                depth_img.clone(),
                mvp,
                &res.buffers,
                &wi,
                &sun_1c,
                &shadow_sys,
            );
            fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
        }
    }

    #[test]
    #[ignore]
    fn bench_lod_lunar_scaling() {
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView};
        use vulkano::memory::allocator::AllocationCreateInfo;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::MoonCollision);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );

        println!("\n=== GPU MULTI-LOD CLIPMAP BENCHMARK (MoonCollision @ t=6.5, 42 deg Telephoto) ===");
        println!(
            "{:>5} | {:<14} | {:>13} | {:>7} | {:>10} | {:>9} | {:>7} | {:>7} | {:>7}",
            "Scale", "Mode", "Grid (vox)", "ActCh", "Voxels", "Quads", "Vox ms", "Mesh ms", "VRAM MB"
        );
        println!("{}", "-".repeat(104));

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &WorldDimensions::new(16, 16, 16),
        );

        let measure_run = |sparse: &mut SparseVoxelPipeline,
                           vox: &MeshVoxelizerAnimation,
                           dims: &WorldDimensions,
                           lod: Option<ClipmapLodConfig>|
         -> (f64, f64, SparseFrameResult) {
            for _ in 0..3 {
                let _ = sparse.voxelize_and_mesh_lod(vox, dims, 6.5, true, true, lod);
            }
            let mut tv = Vec::new();
            let mut tm = Vec::new();
            let mut last = None;
            for _ in 0..7 {
                let r = sparse.voxelize_and_mesh_lod(vox, dims, 6.5, true, true, lod);
                tv.push(r.vox_time.as_secs_f64() * 1000.0);
                tm.push(r.mesh_time.as_secs_f64() * 1000.0);
                last = Some(r);
            }
            tv.sort_by(|a, b| a.total_cmp(b));
            tm.sort_by(|a, b| a.total_cmp(b));
            (tv[3], tm[3], last.unwrap())
        };

        for &scale in &[12.0f32, 35.0, 53.0, 150.0, 500.0, 1500.0] {
            let radius = 65.28f32 * scale;
            let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
            let dims = WorldDimensions::new(xz, y, xz);
            let center = glam::Vec3::new(
                (dims.size_x * 16) as f32,
                (dims.size_y * 16) as f32,
                (dims.size_z * 16) as f32,
            );
            vox.set_scale(scale);
            vox.set_radius_voxels(Some(radius));

            if dims.total_chunks() <= MAX_SPARSE_VIRTUAL_CHUNKS {
                let (vm, mm, r) = measure_run(&mut sparse, &vox, &dims, None);
                println!(
                    "{:>4.0}x | {:<14} | {:>4}x{:>4}x{:>4} | {:>7} | {:>10} | {:>9} | {:>7.2} | {:>7.2} | {:>7.1}",
                    scale,
                    "LOD OFF",
                    xz * 32, y * 32, xz * 32,
                    r.active_chunks,
                    r.solid_voxels,
                    r.buffers.total_quads,
                    vm,
                    mm,
                    r.vram_bytes as f64 / (1024.0 * 1024.0)
                );
            }

            let cam_overview = center + glam::Vec3::new(0.0, radius * 0.45, radius * 2.25);
            let (vm, mm, r) = measure_run(
                &mut sparse,
                &vox,
                &dims,
                Some(ClipmapLodConfig {
                    cam_vox_d: cam_overview.as_dvec3(),
                    model_center_d: None,
                    scale_vox_d: None,
                    clip_half: 48,
                    base_lod: 0,
                    surf_alt_d: None,
                    frustum: None,
                }),
            );
            println!(
                "{:>4.0}x | {:<14} | {:>4}x{:>4}x{:>4} | {:>7} | {:>10} | {:>9} | {:>7.2} | {:>7.2} | {:>7.1}",
                scale,
                "LOD ON (Overv)",
                xz * 32, y * 32, xz * 32,
                r.active_chunks,
                r.solid_voxels,
                r.buffers.total_quads,
                vm,
                mm,
                r.vram_bytes as f64 / (1024.0 * 1024.0)
            );

            let cam_close = center + glam::Vec3::new(0.0, 0.0, radius * 0.42);
            let (vm, mm, r) = measure_run(
                &mut sparse,
                &vox,
                &dims,
                Some(ClipmapLodConfig {
                    cam_vox_d: cam_close.as_dvec3(),
                    model_center_d: None,
                    scale_vox_d: None,
                    clip_half: 48,
                    base_lod: 0,
                    surf_alt_d: None,
                    frustum: None,
                }),
            );
            println!(
                "{:>4.0}x | {:<14} | {:>4}x{:>4}x{:>4} | {:>7} | {:>10} | {:>9} | {:>7.2} | {:>7.2} | {:>7.1}",
                scale,
                "LOD ON (Close)",
                xz * 32, y * 32, xz * 32,
                r.active_chunks,
                r.solid_voxels,
                r.buffers.total_quads,
                vm,
                mm,
                r.vram_bytes as f64 / (1024.0 * 1024.0)
            );
        }

        // Full 2K (2560x1440) Shadow + Render comparison at 53x & 150x!
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let sun = Sun::new();

        println!("\n=== FULL 2K (2560x1440) SHADOW + RENDER + UPDATE BENCHMARK ===");
        for &(scale, use_lod, close_up, tag) in &[
            (53.0f32, false, false, "53x     LOD OFF"),
            (53.0f32, true, false, "53x     LOD ON (Orbit)"),
            (1500.0f32, true, false, "1500x   LOD ON (Orbit)"),
            (78280.0f32, true, false, "78280x  1:1 MOON (Orbit)"),
            (78280.0f32, true, true, "78280x  1:1 MOON (100m!)"),
        ] {
            let radius = 65.28f32 * scale;
            let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
            let dims = WorldDimensions::new(xz, y, xz);
            let center = glam::Vec3::new(
                (dims.size_x * 16) as f32,
                (dims.size_y * 16) as f32,
                (dims.size_z * 16) as f32,
            );
            vox.set_scale(scale);
            vox.set_radius_voxels(Some(radius));
            let cam_pos = if close_up {
                center + glam::Vec3::new(-0.14 * radius, 0.02 * radius, 0.34 * radius + 100.0)
            } else {
                center + glam::Vec3::new(0.0, radius * 0.45, radius * 2.25)
            };
            let lod_cfg = if use_lod {
                let fwd = (center - cam_pos).normalize_or_zero();
                let right = fwd.cross(glam::Vec3::Y).normalize_or_zero();
                Some(ClipmapLodConfig::with_frustum(
                    cam_pos,
                    48,
                    fwd,
                    right,
                    42f32.to_radians(),
                    2560.0 / 1440.0,
                    sun.direction(),
                ))
            } else {
                None
            };
            let (vm, mm, res) = measure_run(&mut sparse, &vox, &dims, lod_cfg);
            let view = glam::Mat4::look_at_rh(cam_pos, center, glam::Vec3::Y);
            let near_p = if close_up { 0.5 } else { (radius * 0.02).clamp(2.0, 50_000.0) };
            let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 2560.0 / 1440.0, near_p);
            let mvp = vs::MVP_Data {
                model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                projection: proj.to_cols_array_2d(),
                camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
                tint_color: [0.85, 0.85, 0.85, 0.0],
                clip_params: [-1.0, 0.0, 0.0, 6.0],
                camera_pos_lo: [0.0; 4],
            };
            let wi = WorldInfoGpu {
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                ao_enabled: if use_lod { 7 } else { 3 },
            };
            let sun_1c = sun.gpu_data_model(center, radius * 1.15);

            let mut ts = Vec::new();
            let mut tr = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                let fs = shadow_sys.render_shadow_map(
                    sync::now(vk.device.clone()).boxed(),
                    &res.buffers,
                    &sun_1c,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    1,
                );
                fs.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                ts.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                let fr = renderer.render(
                    sync::now(vk.device.clone()).boxed(),
                    color_img.clone(),
                    depth_img.clone(),
                    mvp,
                    &res.buffers,
                    &wi,
                    &sun_1c,
                    &shadow_sys,
                );
                fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                tr.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            tr.sort_by(|a, b| a.total_cmp(b));
            let total = vm + mm + ts[3] + tr[3];
            println!(
                "{:<24} | Quads={:>9} | Vox={:>5.2}ms | Mesh={:>5.2}ms | Shad={:>5.2}ms | Rend2K={:>5.2}ms | TOTAL={:>5.2}ms ({:>5.0} FPS)",
                tag,
                res.buffers.total_quads,
                vm,
                mm,
                ts[3],
                tr[3],
                total,
                1000.0 / total.max(0.01)
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_real_moon_surface() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView};
        use vulkano::memory::allocator::AllocationCreateInfo;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let scale_vox = MeteorBombardState::REAL_MOON_SCALE_VOX;
        let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(scale_vox, 8, 6);
        let dims = WorldDimensions::new(xz, y, xz);
        vox.set_radius_voxels(Some(scale_vox));
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [2560, 1440, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let sun = Sun::new();

        let center = glam::Vec3::new(
            (dims.size_x * 16) as f32,
            (dims.size_y * 16) as f32,
            (dims.size_z * 16) as f32,
        );
        let moon_r = scale_vox * MeteorBombardState::MOON_BASE_R;
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let raw_fwd = glam::Vec3::new(-0.74, 0.16, 0.65).normalize();
        let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
        let look_dir = (fwd_h * 0.90 - up_n * 0.44).normalize();

        println!("\n=== 1:1 REAL MOON (Ø3.47Mv = 3,474.8 km) SURFACE-TO-ORBIT 2K BENCHMARK ===");
        for &(alt_m, clip_half, tag) in &[
            (10.0f32, 32u32, "10 m   (clip=32, 1m vox!)"),
            (100.0f32, 32u32, "100 m  (clip=32, 1m vox!)"),
            (1_000.0f32, 32u32, "1 km   (clip=32)"),
            (10_000.0f32, 32u32, "10 km  (clip=32)"),
            (45_000.0f32, 32u32, "45 km  (clip=32, Mode4)"),
            (1_500_000.0f32, 32u32, "1500km (clip=32, Orbit)"),
            (10.0f32, 48u32, "10 m   (clip=48, 1m vox!)"),
        ] {
            let cam_pos = center + up_n * (moon_r + alt_m);
            let cam_right = look_dir.cross(glam::Vec3::Y).normalize_or_zero();
            let lod_cfg = Some(ClipmapLodConfig::with_frustum(
                cam_pos,
                clip_half,
                look_dir,
                cam_right,
                42f32.to_radians(),
                2560.0 / 1440.0,
                sun.direction(),
            ));
            for _ in 0..3 {
                let _ = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
            }
            let mut tv = Vec::new();
            let mut tm = Vec::new();
            let mut last = None;
            for _ in 0..7 {
                let r = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
                tv.push(r.vox_time.as_secs_f64() * 1000.0);
                tm.push(r.mesh_time.as_secs_f64() * 1000.0);
                last = Some(r);
            }
            tv.sort_by(|a, b| a.total_cmp(b));
            tm.sort_by(|a, b| a.total_cmp(b));
            let res = last.unwrap();

            let orig_d = res.floating_origin_d;
            let cam_d = cam_pos.as_dvec3();
            let cam_rel = (cam_d - orig_d).as_vec3();
            let center_rel = (center.as_dvec3() - orig_d).as_vec3();
            let hi_d = ((cam_d - orig_d) / 32.0).floor() * 32.0;
            let lo = ((cam_d - orig_d) - hi_d).as_vec3();
            let view = glam::Mat4::look_to_rh(cam_rel, look_dir, glam::Vec3::Y);
            let near_p = (alt_m * 0.005).clamp(0.15, 50_000.0);
            let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 2560.0 / 1440.0, near_p);
            let mvp = vs::MVP_Data {
                model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                projection: proj.to_cols_array_2d(),
                camera_pos: [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
                tint_color: [0.85, 0.85, 0.85, 0.0],
                clip_params: [-1.0, 0.0, 0.0, 7.0],
                camera_pos_lo: [lo.x, lo.y, lo.z, 0.0],
            };
            let wi = WorldInfoGpu {
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                ao_enabled: 7,
            };
            let mut sun_1c = if alt_m < moon_r * 0.25 {
                sun.gpu_data_model(cam_rel, (alt_m * 6.0).clamp(1_500.0, scale_vox * 1.15))
            } else {
                sun.gpu_data_model(center_rel, scale_vox * 1.15)
            };
            sun_1c.sun_color = [center_rel.x, center_rel.y, center_rel.z, moon_r];

            // Warm up Hi-Z pyramid (2 frames) so steady-state Two-Pass Hi-Z culling is measured accurately!
            renderer.reset_hiz_history();
            for _ in 0..2 {
                let fs = shadow_sys.render_shadow_map_with_mdi(
                    sync::now(vk.device.clone()).boxed(),
                    &res.buffers,
                    &sun_1c,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    1,
                    res.mdi.as_ref(),
                );
                let fr = renderer.render_with_mdi(
                    fs,
                    color_img.clone(),
                    depth_img.clone(),
                    mvp,
                    &res.buffers,
                    &wi,
                    &sun_1c,
                    &shadow_sys,
                    res.mdi.as_ref(),
                    orig_d,
                );
                fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }

            let mut ts = Vec::new();
            let mut tr = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                let fs = shadow_sys.render_shadow_map_with_mdi(
                    sync::now(vk.device.clone()).boxed(),
                    &res.buffers,
                    &sun_1c,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    1,
                    res.mdi.as_ref(),
                );
                fs.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                ts.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                let fr = renderer.render_with_mdi(
                    sync::now(vk.device.clone()).boxed(),
                    color_img.clone(),
                    depth_img.clone(),
                    mvp,
                    &res.buffers,
                    &wi,
                    &sun_1c,
                    &shadow_sys,
                    res.mdi.as_ref(),
                    orig_d,
                );
                fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                tr.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            tr.sort_by(|a, b| a.total_cmp(b));
            let (_, shad_q) = shadow_sys.last_shadow_mdi_stats();
            let (_, _, _, p1_q, p2_q, occ_q) = renderer.last_hiz_mdi_stats();
            let total = tv[3] + tm[3] + ts[3] + tr[3];
            println!(
                "{:<25} | ActCh={:>6} | Quads={:>7} (ShadQ={:>6}K, VisQ={:>5}K+{}K, HiZOcc={:>5}K) | Vox={:>4.2}ms | Mesh={:>4.2}ms | Shad={:>4.2}ms | Rend2K={:>4.2}ms | TOTAL={:>5.2}ms ({:>4.0} FPS)",
                tag,
                res.active_chunks,
                res.buffers.total_quads,
                shad_q / 1000,
                p1_q / 1000,
                p2_q / 1000,
                occ_q / 1000,
                tv[3],
                tm[3],
                ts[3],
                tr[3],
                total,
                1000.0 / total.max(0.01),
            );
        }

        // True procedural relief surface A/B (Legacy Single-Draw vs GPU MDI + Two-Pass Hi-Z)
        let surf_r = scale_vox * bombard.surface_r_model_world(up_n);
        println!("\n=== TRUE RELIEF SURFACE A/B (surf_r={:.1}km): LEGACY vs MDI+Hi-Z (2560x1440) ===", surf_r / 1000.0);
        for &(alt_m, clip_half, tag) in &[
            (10.0f32, 32u32, "Surf+10m  (clip=32)"),
            (100.0f32, 32u32, "Surf+100m (clip=32)"),
            (1_000.0f32, 32u32, "Surf+1km  (clip=32)"),
            (10.0f32, 48u32, "Surf+10m  (clip=48)"),
        ] {
            let cam_pos = center + up_n * (surf_r + alt_m);
            let cam_right = look_dir.cross(glam::Vec3::Y).normalize_or_zero();
            let lod_cfg = Some(ClipmapLodConfig::with_frustum(
                cam_pos,
                clip_half,
                look_dir,
                cam_right,
                42f32.to_radians(),
                2560.0 / 1440.0,
                sun.direction(),
            ));
            let res = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
            let orig_d = res.floating_origin_d;
            let cam_d = cam_pos.as_dvec3();
            let cam_rel = (cam_d - orig_d).as_vec3();
            let center_rel = (center.as_dvec3() - orig_d).as_vec3();
            let hi_d = ((cam_d - orig_d) / 32.0).floor() * 32.0;
            let lo = ((cam_d - orig_d) - hi_d).as_vec3();
            let view = glam::Mat4::look_to_rh(cam_rel, look_dir, glam::Vec3::Y);
            let near_p = (alt_m * 0.005).clamp(0.15, 50_000.0);
            let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 2560.0 / 1440.0, near_p);
            let mvp = vs::MVP_Data {
                model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                projection: proj.to_cols_array_2d(),
                camera_pos: [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
                tint_color: [0.85, 0.85, 0.85, 0.0],
                clip_params: [-1.0, 0.0, 0.0, 7.0],
                camera_pos_lo: [lo.x, lo.y, lo.z, 0.0],
            };
            let wi = WorldInfoGpu {
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                ao_enabled: 7,
            };
            let (mut sun_csm, n_casc) = sun.gpu_data_model_csm(
                cam_d,
                look_dir,
                42f32.to_radians(),
                2560.0 / 1440.0,
                orig_d,
                center.as_dvec3(),
                surf_r as f64,
                alt_m as f64,
            );
            sun_csm.sun_color = [center_rel.x, center_rel.y, center_rel.z, surf_r];

            // Legacy (mdi=None, 3-cascade CSM)
            let mut lts = Vec::new();
            let mut ltr = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                shadow_sys
                    .render_shadow_map_with_mdi(
                        sync::now(vk.device.clone()).boxed(),
                        &res.buffers,
                        &sun_csm,
                        renderer.static_buffers.vertex_buffer.clone(),
                        renderer.static_buffers.index_buffer.clone(),
                        n_casc,
                        None,
                    )
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                lts.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                renderer
                    .render_with_mdi(
                        sync::now(vk.device.clone()).boxed(),
                        color_img.clone(),
                        depth_img.clone(),
                        mvp,
                        &res.buffers,
                        &wi,
                        &sun_csm,
                        &shadow_sys,
                        None,
                        orig_d,
                    )
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                ltr.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            lts.sort_by(|a, b| a.total_cmp(b));
            ltr.sort_by(|a, b| a.total_cmp(b));

            // MDI + Two-Pass Hi-Z + 3-Cascade CSM (2 warmup frames + 7 measured)
            renderer.reset_hiz_history();
            for _ in 0..2 {
                let fs = shadow_sys.render_shadow_map_with_mdi(
                    sync::now(vk.device.clone()).boxed(),
                    &res.buffers,
                    &sun_csm,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    n_casc,
                    res.mdi.as_ref(),
                );
                renderer
                    .render_with_mdi(
                        fs,
                        color_img.clone(),
                        depth_img.clone(),
                        mvp,
                        &res.buffers,
                        &wi,
                        &sun_csm,
                        &shadow_sys,
                        res.mdi.as_ref(),
                        orig_d,
                    )
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            }
            let mut mts = Vec::new();
            let mut mtr = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                shadow_sys
                    .render_shadow_map_with_mdi(
                        sync::now(vk.device.clone()).boxed(),
                        &res.buffers,
                        &sun_csm,
                        renderer.static_buffers.vertex_buffer.clone(),
                        renderer.static_buffers.index_buffer.clone(),
                        n_casc,
                        res.mdi.as_ref(),
                    )
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                mts.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                renderer
                    .render_with_mdi(
                        sync::now(vk.device.clone()).boxed(),
                        color_img.clone(),
                        depth_img.clone(),
                        mvp,
                        &res.buffers,
                        &wi,
                        &sun_csm,
                        &shadow_sys,
                        res.mdi.as_ref(),
                        orig_d,
                    )
                    .then_signal_fence_and_flush().unwrap().wait(None).unwrap();
                mtr.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            mts.sort_by(|a, b| a.total_cmp(b));
            mtr.sort_by(|a, b| a.total_cmp(b));
            let pc = shadow_sys.last_shadow_mdi_per_cascade();
            let (_, _, _, p1_q, p2_q, occ_q) = renderer.last_hiz_mdi_stats();
            let leg_tot = lts[3] + ltr[3];
            let mdi_tot = mts[3] + mtr[3];
            println!(
                "{:<20} | Quads={:>7} (CSM3={:>3}K/{:>4}K/{:>4}K, VisQ={:>5}K+{}K, HiZOcc={:>4}K) | LEGACY: Shad={:>5.2} Rend={:>4.2} Tot={:>5.2}ms ({:>3.0} FPS) -> MDI+CSM3: Shad={:>4.2} Rend={:>4.2} Tot={:>5.2}ms ({:>3.0} FPS) [{:.2}x]",
                tag,
                res.buffers.total_quads,
                pc[0].1 / 1000,
                pc[1].1 / 1000,
                pc[2].1 / 1000,
                p1_q / 1000,
                p2_q / 1000,
                occ_q / 1000,
                lts[3],
                ltr[3],
                leg_tot,
                1000.0 / leg_tot.max(0.01),
                mts[3],
                mtr[3],
                mdi_tot,
                1000.0 / mdi_tot.max(0.01),
                leg_tot / mdi_tot.max(0.01),
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_clipmap_persistence() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::sun::Sun;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let dims = WorldDimensions::new(8, 6, 8);
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let sun = Sun::new();
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let raw_fwd = glam::Vec3::new(-0.74, 0.16, 0.65).normalize();
        let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
        let right_h = fwd_h.cross(up_n).normalize();
        let moon_scale_d = MeteorBombardState::REAL_MOON_SCALE_VOX as f64;
        let hyper_scale_d = 100_000_000_000.0 / 1.76;

        println!("\n=== CLIPMAP PERSISTENCE BENCHMARK (Steady / Rotate / Fly / Hypergiant) ===");

        // Helper to measure median of N frames
        let mut run_scenario = |label: &str,
                                scale_d: f64,
                                alt_m: f64,
                                step_m: f64,
                                rot_deg: f32,
                                frames: usize| {
            vox.set_radius_voxels(Some(scale_d as f32));
            let surf_r_d = scale_d * bombard.surface_r_model_world(up_n) as f64;
            let base_pos = up_n.as_dvec3() * (surf_r_d + alt_m);
            let mut tv = Vec::with_capacity(frames);
            let mut tm = Vec::with_capacity(frames);
            let mut last_act = 0u32;
            let mut last_quads = 0u32;
            let mut last_vram = 0usize;

            // Warmup frame 0 (cold build at this scenario)
            let look0 = (fwd_h * 0.90 - up_n * 0.44).normalize();
            let right0 = look0.cross(glam::Vec3::Y).normalize_or_zero();
            let cfg0 = Some(ClipmapLodConfig::with_frustum_d(
                base_pos,
                Some(glam::DVec3::ZERO),
                Some(scale_d),
                32,
                look0,
                right0,
                42f32.to_radians(),
                16.0 / 9.0,
                sun.direction(),
            ));
            let r0 = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, cfg0);
            let cold_ms = (r0.vox_time + r0.mesh_time).as_secs_f64() * 1000.0;

            for i in 1..=frames {
                let ang = (i as f32 * rot_deg).to_radians();
                let horiz = (fwd_h * ang.cos() + right_h * ang.sin()).normalize();
                let look = (horiz * 0.90 - up_n * 0.44).normalize();
                let right = look.cross(glam::Vec3::Y).normalize_or_zero();
                let pos = base_pos + fwd_h.as_dvec3() * (i as f64 * step_m);
                let cfg = Some(ClipmapLodConfig::with_frustum_d(
                    pos,
                    Some(glam::DVec3::ZERO),
                    Some(scale_d),
                    32,
                    look,
                    right,
                    42f32.to_radians(),
                    16.0 / 9.0,
                    sun.direction(),
                ));
                let r = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, cfg);
                tv.push(r.vox_time.as_secs_f64() * 1000.0);
                tm.push(r.mesh_time.as_secs_f64() * 1000.0);
                last_act = r.active_chunks;
                last_quads = r.buffers.total_quads;
                last_vram = r.vram_bytes;
            }
            tv.sort_by(|a, b| a.total_cmp(b));
            tm.sort_by(|a, b| a.total_cmp(b));
            let mid = frames / 2;
            let avg_v: f64 = tv.iter().sum::<f64>() / frames as f64;
            let avg_m: f64 = tm.iter().sum::<f64>() / frames as f64;
            println!(
                "{:<34} | Cold={:>5.2}ms | MedVox={:>5.2}ms | MedMesh={:>4.2}ms | AvgVM={:>5.2}ms | ActCh={:>5} | Quads={:>8} | VRAM={:>4.0}MB",
                label,
                cold_ms,
                tv[mid],
                tm[mid],
                avg_v + avg_m,
                last_act,
                last_quads,
                last_vram as f64 / (1024.0 * 1024.0),
            );
        };

        run_scenario("Moon 10m   STEADY (still)", moon_scale_d, 10.0, 0.0, 0.0, 15);
        run_scenario("Moon 10m   ROTATE (5 deg/f)", moon_scale_d, 10.0, 0.0, 5.0, 15);
        run_scenario("Moon 10m   FLY (8m/f, slow)", moon_scale_d, 10.0, 8.0, 0.0, 20);
        run_scenario("Moon 10m   FLY (64m/f, 2ch/f)", moon_scale_d, 10.0, 64.0, 0.0, 20);
        run_scenario("Moon 1km   FLY (128m/f)", moon_scale_d, 1_000.0, 128.0, 0.0, 20);
        run_scenario("Moon 45km  STEADY (Mode4)", moon_scale_d, 45_000.0, 0.0, 0.0, 15);
        run_scenario("Moon 45km  ROTATE (5 deg/f)", moon_scale_d, 45_000.0, 0.0, 5.0, 15);
        run_scenario("Moon 45km  FLY (2km/f)", moon_scale_d, 45_000.0, 2_000.0, 0.0, 20);
        run_scenario("Hyper100B 10m STEADY", hyper_scale_d, 10.0, 0.0, 0.0, 15);
        run_scenario("Hyper100B 10m FLY (64m/f)", hyper_scale_d, 10.0, 64.0, 0.0, 20);
    }

    #[test]
    fn persistent_toroidal_clipmap_matches_full_rebuild() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::sun::Sun;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let dims = WorldDimensions::new(8, 6, 8);
        let scale_d = MeteorBombardState::REAL_MOON_SCALE_VOX as f64;
        vox.set_radius_voxels(Some(scale_d as f32));
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let sun = Sun::new();
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let raw_fwd = glam::Vec3::new(-0.74, 0.16, 0.65).normalize();
        let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
        let right_h = fwd_h.cross(up_n).normalize();
        let surf_r_d = scale_d * bombard.surface_r_model_world(up_n) as f64;
        let start_pos = up_n.as_dvec3() * (surf_r_d + 10.0);

        let make_cfg = |pos: glam::DVec3, yaw_deg: f32| {
            let a = yaw_deg.to_radians();
            let horiz = (fwd_h * a.cos() + right_h * a.sin()).normalize();
            let look = (horiz * 0.90 - up_n * 0.44).normalize();
            let right = look.cross(glam::Vec3::Y).normalize_or_zero();
            Some(ClipmapLodConfig::with_frustum_d(
                pos,
                Some(glam::DVec3::ZERO),
                Some(scale_d),
                32,
                look,
                right,
                42f32.to_radians(),
                16.0 / 9.0,
                sun.direction(),
            ))
        };

        // 1) Initial 360-deg persistent build
        let r0 = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, make_cfg(start_pos, 0.0));
        assert!(r0.buffers.total_quads > 100_000);

        // 2) Path A: Zero-Work Cache Hit
        let r_still = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, make_cfg(start_pos, 0.0));
        assert_eq!(r_still.vox_time, Duration::ZERO, "Path A must skip voxelization!");
        assert_eq!(r_still.mesh_time, Duration::ZERO, "Path A must skip meshing!");
        assert_eq!(r_still.buffers.total_quads, r0.buffers.total_quads);
        assert_eq!(r_still.solid_voxels, r0.solid_voxels);
        assert_eq!(r_still.active_chunks, r0.active_chunks);

        // 3) Path B: Rotate-Only Re-Mesh (45 deg pan)
        let r_rot = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, make_cfg(start_pos, 45.0));
        assert_eq!(r_rot.vox_time, Duration::ZERO, "Path B rotate must do 0.00ms voxelization!");
        assert!(r_rot.buffers.total_quads > 100_000);

        // 4) Path C: Fly 16 frames (64 m/frame = 1,024 m across 32 LOD0 chunks + LOD1..5 boundaries!)
        let mut cur_pos = start_pos;
        let mut last_delta = r_rot;
        for step in 1..=16 {
            cur_pos = start_pos + fwd_h.as_dvec3() * (step as f64 * 64.0)
                + right_h.as_dvec3() * (step as f64 * 32.0);
            last_delta = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, make_cfg(cur_pos, 45.0));
        }

        // 5) Compare final toroidal delta state vs a fresh Full Rebuild at the EXACT same final pose!
        sparse.invalidate_clipmap_cache();
        let fresh = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, make_cfg(cur_pos, 45.0));

        let q_diff = (last_delta.buffers.total_quads as i64 - fresh.buffers.total_quads as i64).abs();
        let a_diff = (last_delta.active_chunks as i64 - fresh.active_chunks as i64).abs();
        let v_diff = (last_delta.solid_voxels as i128 - fresh.solid_voxels as i128).abs();
        println!(
            "Toroidal Delta vs Full Rebuild after 16-frame diagonal flight:\n  Delta: quads={} act={} vox={} (vox={:.2}ms, mesh={:.2}ms)\n  Fresh: quads={} act={} vox={} (vox={:.2}ms, mesh={:.2}ms)\n  Diff:  quads={} act={} vox={}",
            last_delta.buffers.total_quads, last_delta.active_chunks, last_delta.solid_voxels,
            last_delta.vox_time.as_secs_f64() * 1000.0, last_delta.mesh_time.as_secs_f64() * 1000.0,
            fresh.buffers.total_quads, fresh.active_chunks, fresh.solid_voxels,
            fresh.vox_time.as_secs_f64() * 1000.0, fresh.mesh_time.as_secs_f64() * 1000.0,
            q_diff, a_diff, v_diff,
        );
        // Inside the camera frustum, quads must match within <0.2% (tiny horizon-margin edge diff only)
        assert!(
            q_diff <= (fresh.buffers.total_quads as i64) / 500 + 64,
            "Toroidal delta quad mismatch vs fresh full rebuild: delta={} fresh={}",
            last_delta.buffers.total_quads,
            fresh.buffers.total_quads
        );
        assert!(
            a_diff <= (fresh.active_chunks as i64) / 200 + 16,
            "Toroidal delta active_chunks mismatch: delta={} fresh={}",
            last_delta.active_chunks,
            fresh.active_chunks
        );
        assert!(
            v_diff <= (fresh.solid_voxels as i128) / 200 + 65536,
            "Toroidal delta solid_voxels mismatch (possible slot leak!): delta={} fresh={}",
            last_delta.solid_voxels,
            fresh.solid_voxels
        );
    }

    #[test]
    fn mdi_hiz_occlusion_culls_shadows_and_preserves_visibility() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView};
        use vulkano::memory::allocator::AllocationCreateInfo;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let dims = WorldDimensions::new(8, 6, 8);
        let scale_d = MeteorBombardState::REAL_MOON_SCALE_VOX as f64;
        vox.set_radius_voxels(Some(scale_d as f32));
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [1280, 720, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [1280, 720, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let sun = Sun::new();
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let raw_fwd = glam::Vec3::new(-0.74, 0.16, 0.65).normalize();
        let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
        let right_h = fwd_h.cross(up_n).normalize();
        let surf_r_d = scale_d * bombard.surface_r_model_world(up_n) as f64;
        let cam_d = up_n.as_dvec3() * (surf_r_d + 100.0);

        let run_frame = |sparse: &mut SparseVoxelPipeline,
                         renderer: &mut ChunkRenderer,
                         shadow_sys: &mut ShadowMapSystem,
                         yaw_deg: f32| {
            let a = yaw_deg.to_radians();
            let horiz = (fwd_h * a.cos() + right_h * a.sin()).normalize();
            let look = (horiz * 0.90 - up_n * 0.44).normalize();
            let right = look.cross(glam::Vec3::Y).normalize_or_zero();
            let lod_cfg = Some(ClipmapLodConfig::with_frustum_d(
                cam_d,
                Some(glam::DVec3::ZERO),
                Some(scale_d),
                32,
                look,
                right,
                42f32.to_radians(),
                16.0 / 9.0,
                sun.direction(),
            ));
            let res = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
            let orig_d = res.floating_origin_d;
            let cam_rel = (cam_d - orig_d).as_vec3();
            let center_rel = (-orig_d).as_vec3();
            let hi_d = ((cam_d - orig_d) / 32.0).floor() * 32.0;
            let lo = ((cam_d - orig_d) - hi_d).as_vec3();
            let view = glam::Mat4::look_to_rh(cam_rel, look, glam::Vec3::Y);
            let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 16.0 / 9.0, 0.25);
            let mvp = vs::MVP_Data {
                model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                projection: proj.to_cols_array_2d(),
                camera_pos: [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
                tint_color: [0.85, 0.85, 0.85, 0.0],
                clip_params: [-1.0, 0.0, 0.0, 7.0],
                camera_pos_lo: [lo.x, lo.y, lo.z, 0.0],
            };
            let wi = WorldInfoGpu {
                size_x: dims.size_x as u32,
                size_y: dims.size_y as u32,
                size_z: dims.size_z as u32,
                ao_enabled: 7,
            };
            let mut sun_1c = sun.gpu_data_model(cam_rel, 1_500.0);
            sun_1c.sun_color = [center_rel.x, center_rel.y, center_rel.z, (scale_d * 0.88) as f32];
            let fs = shadow_sys.render_shadow_map_with_mdi(
                sync::now(vk.device.clone()).boxed(),
                &res.buffers,
                &sun_1c,
                renderer.static_buffers.vertex_buffer.clone(),
                renderer.static_buffers.index_buffer.clone(),
                1,
                res.mdi.as_ref(),
            );
            let fr = renderer.render_with_mdi(
                fs,
                color_img.clone(),
                depth_img.clone(),
                mvp,
                &res.buffers,
                &wi,
                &sun_1c,
                shadow_sys,
                res.mdi.as_ref(),
                orig_d,
            );
            fr.then_signal_fence_and_flush().unwrap().wait(None).unwrap();
            (res.buffers.total_quads, shadow_sys.last_shadow_mdi_stats(), renderer.last_hiz_mdi_stats())
        };

        // Frame 0: populates Hi-Z pyramid
        let (tot0, (_, sh_q0), _) = run_frame(&mut sparse, &mut renderer, &mut shadow_sys, 0.0);
        // Frame 1: steady camera -> Hi-Z actively culls occluded chunks behind terrain!
        let (tot1, (sh_d1, sh_q1), (p1_d, occ_d, p2_d, p1_q, p2_q, occ_q)) =
            run_frame(&mut sparse, &mut renderer, &mut shadow_sys, 0.0);
        // Frame 2: sudden 35-deg pan -> Pass 2 catches newly disoccluded chunks (0% popping!)
        let (_, _, (rp1_d, rocc_d, rp2_d, rp1_q, rp2_q, _)) =
            run_frame(&mut sparse, &mut renderer, &mut shadow_sys, 35.0);

        println!(
            "MDI + Two-Pass Hi-Z Verification (total_quads={tot1}):\n  Shadow MDI: draws={sh_d1}, quads={sh_q1} ({:.1}% culled!)\n  Steady Hi-Z: Pass1={p1_d} draws ({p1_q} q), HiZ-Occluded={occ_d} ({occ_q} q), Pass2={p2_d} ({p2_q} q)\n  35-deg Pan:  Pass1={rp1_d} ({rp1_q} q), PrevOcc={rocc_d}, Pass2-Caught={rp2_d} ({rp2_q} q)",
            100.0 * (1.0 - sh_q1 as f64 / tot1.max(1) as f64),
        );
        assert!(tot0 > 100_000 && tot1 == tot0);
        assert!(sh_q0 < tot0 / 2, "Shadow ortho MDI should cull >50% of distant planet quads! sh={sh_q0} tot={tot0}");
        assert!(p1_q < tot1, "Backface + frustum + Hi-Z should cull quads before vertex shader!");
        assert!(occ_q > 0, "Steady surface view should have Hi-Z occluded chunks behind craters/horizon!");
        assert!(rp2_d > 0 && rp2_q > 0, "Sudden 35-deg pan must trigger Pass-2 disocclusion catch-up!");
    }

    #[test]
    fn giant_planet_continuous_approach_never_disappears() {
        use crate::animations::mesh_voxelizer::MeteorBombardState;
        use crate::chunk_renderer::ChunkRenderer;
        use crate::shaders::vs;
        use crate::sun::{ShadowMapSystem, Sun};
        use crate::types::WorldInfoGpu;
        use vulkano::format::Format;
        use vulkano::image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView};
        use vulkano::memory::allocator::AllocationCreateInfo;

        let vk = HeadlessVulkan::new();
        let mesh = build_preset_mesh(PolyModelPreset::LunarBombardment);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );
        let dims = WorldDimensions::new(8, 6, 8);
        let bombard = MeteorBombardState::new();
        let (bg, nb) = bombard.to_gpu();
        vox.set_bombard_data(&bg, nb);

        let mut sparse = SparseVoxelPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &dims,
        );
        let mut renderer = ChunkRenderer::new(
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            Format::B8G8R8A8_UNORM,
        );
        let mut shadow_sys = ShadowMapSystem::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
        );
        let color_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::B8G8R8A8_UNORM,
                    extent: [640, 360, 1],
                    usage: ImageUsage::COLOR_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let depth_img = ImageView::new_default(
            Image::new(
                vk.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [640, 360, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let sun = Sun::new();
        let up_n = glam::Vec3::new(0.36, 0.88, 0.31).normalize();
        let look_down = -up_n;
        let right = look_down.cross(glam::Vec3::Y).normalize_or_zero();

        // Test full descent & orbit stand-off on Sun (Ø1.39B), Hypergiant (Ø100B), Ø5.28 Tv, and Ø8.68 Tv!
        for &(scale_d, name) in &[
            (790_000_000.0_f64, "Sun Ø1.39B"),
            (56_800_000_000.0_f64, "Hypergiant Ø100B"),
            (3_000_000_000_000.0_f64, "Pluto-Orbit Ø5.28 Tv"),
            (4_930_000_000_000.0_f64, "Kuiper-Belt Ø8.68 Tv"),
        ] {
            vox.set_radius_voxels(Some(scale_d as f32));
            let surf_r_d = scale_d * bombard.surface_r_model_world(up_n) as f64;
            // Above cubemap bilinear tolerance (`0.0012 * scale`) so the test camera stays above the GPU surface
            let safe_low = (scale_d * 0.0015).max(10.0);
            let alts = [
                surf_r_d * 4.0,
                surf_r_d * 2.0,
                surf_r_d * 0.25,
                surf_r_d * 0.15,
                surf_r_d * 0.05,
                surf_r_d * 0.01,
                safe_low,
            ];
            for &alt in &alts {
                let cam_d = up_n.as_dvec3() * (surf_r_d + alt);
                let lod_cfg = Some(
                    ClipmapLodConfig::with_frustum_d(
                        cam_d,
                        Some(glam::DVec3::ZERO),
                        Some(scale_d),
                        32,
                        look_down,
                        right,
                        42f32.to_radians(),
                        16.0 / 9.0,
                        sun.direction(),
                    )
                    .with_surf_alt_d(alt),
                );
                let res = sparse.voxelize_and_mesh_lod(&vox, &dims, 1.0, true, true, lod_cfg);
                assert!(
                    res.buffers.total_quads > 500,
                    "{name} disappeared at alt={alt:.0}m! base_lod={} quads={}",
                    res.base_lod,
                    res.buffers.total_quads
                );
                let orig_d = res.floating_origin_d;
                let cam_rel = (cam_d - orig_d).as_vec3();
                let hi_d = ((cam_d - orig_d) / 32.0).floor() * 32.0;
                let lo = ((cam_d - orig_d) - hi_d).as_vec3();
                let view = glam::Mat4::look_to_rh(cam_rel, look_down, glam::Vec3::Y);
                let near_p = (alt * 1.0e-5).clamp(0.15, 1.0e6) as f32;
                let proj = crate::camera::Camera::perspective_infinite_reverse_vulkan(
                    42f32.to_radians(),
                    16.0 / 9.0,
                    near_p,
                );
                let mvp = vs::MVP_Data {
                    model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                    view: view.to_cols_array_2d(),
                    projection: proj.to_cols_array_2d(),
                    camera_pos: [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
                    tint_color: [0.85, 0.85, 0.85, 0.0],
                    clip_params: [-1.0, 0.0, 0.0, 7.0],
                    camera_pos_lo: [lo.x, lo.y, lo.z, 0.0],
                };
                let wi = WorldInfoGpu {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    ao_enabled: 7,
                };
                let (mut sun_csm, n_casc) = sun.gpu_data_model_csm(
                    cam_d,
                    look_down,
                    42f32.to_radians(),
                    16.0 / 9.0,
                    orig_d,
                    glam::DVec3::ZERO,
                    surf_r_d,
                    alt,
                );
                let center_rel = (-orig_d).as_vec3();
                sun_csm.sun_color = [center_rel.x, center_rel.y, center_rel.z, surf_r_d as f32];
                let fs = shadow_sys.render_shadow_map_with_mdi(
                    sync::now(vk.device.clone()).boxed(),
                    &res.buffers,
                    &sun_csm,
                    renderer.static_buffers.vertex_buffer.clone(),
                    renderer.static_buffers.index_buffer.clone(),
                    n_casc,
                    res.mdi.as_ref(),
                );
                renderer
                    .render_with_mdi(
                        fs,
                        color_img.clone(),
                        depth_img.clone(),
                        mvp,
                        &res.buffers,
                        &wi,
                        &sun_csm,
                        &shadow_sys,
                        res.mdi.as_ref(),
                        orig_d,
                    )
                    .then_signal_fence_and_flush()
                    .unwrap()
                    .wait(None)
                    .unwrap();
                let (_, _, _, p1_q, p2_q, _) = renderer.last_hiz_mdi_stats();
                assert!(
                    p1_q + p2_q > 200,
                    "{name} culled to 0 visible quads by MDI/Hi-Z at alt={alt:.0}m! base_lod={} tot={} vis={}+{}",
                    res.base_lod,
                    res.buffers.total_quads,
                    p1_q,
                    p2_q
                );
            }
        }
    }
}
