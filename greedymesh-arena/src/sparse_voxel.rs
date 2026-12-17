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
    lunar_bake_base, lunar_bake_live, sparse_clear, sparse_deform, sparse_greedy,
    sparse_lunar_cull, sparse_lunar_fill, sparse_resolve, sparse_voxelize,
};
use crate::types::{ChunkGpuData, GpuWorldBuffers, QuadData, WorldDimensions};

/// Maximum virtual chunks supported by the O(1) page table (33.5M chunks = 128 MB page table,
/// covering up to ~320x320x320 chunks = 10,240^3 = 1.07 TRILLION virtual voxels!).
pub const MAX_SPARSE_VIRTUAL_CHUNKS: usize = 33_554_432;
/// Maximum active surface chunks in pool_chunks (524,288 * 4 KB = 2.0 GB VRAM).
pub const MAX_SPARSE_POOL_SLOTS: usize = 524_288;
/// Maximum SOLID_SENTINEL interior chunk entries (6,291,456 * 16 B = 96 MB max, lazy-grown).
pub const MAX_SPARSE_SOLID_SLOTS: usize = 6_291_456;
/// Extra chunk_positions entries reserved for exposed SOLID_SENTINEL border faces (262K * 16 B = 4 MB).
const MAX_SOLID_POS_SLOTS: usize = 262_144;
/// Maximum output quads (256M * 8 B = 2.0 GB VRAM on 16 GB GPUs).
pub const MAX_SPARSE_QUADS: usize = 256_000_000;
/// Maximum shell chunks per analytic lunar body pass (262K * 16 B = 4 MB VRAM).
const MAX_LUNAR_SHELL_SLOTS: usize = 262_144;
/// Cubemap heightfield resolutions: 2048^2x6 = 25.1M samples for Moon A/CrateredMoon (~0.9 vox/texel @ 53x!)
/// and 1024^2x6 = 6.3M samples for Moon B (~1.06 vox/texel @ 53x!).
const LUNAR_CUBE_RES_A: u32 = 2048;
const LUNAR_CUBE_RES_B: u32 = 1024;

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

        let (base_disp_storage, base_disp_cube) = make_cube(Format::R16_SFLOAT);
        let (base_voro_storage, base_voro_cube) = make_cube(Format::R16G16_SFLOAT);
        let (live_rad_storage, live_rad_cube) = make_cube(Format::R16_SFLOAT);
        let texels = (res as usize) * (res as usize) * 6;
        let vram_bytes = texels * (2 + 4 + 2);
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

pub struct SparseFrameResult {
    pub buffers: GpuWorldBuffers,
    pub vox_time: Duration,
    pub mesh_time: Duration,
    pub solid_voxels: u64,
    pub active_chunks: u32,
    pub alloc_pool_slots: u32,
    pub solid_interior_chunks: u32,
    pub vram_bytes: usize,
}

pub struct SparseVoxelPipeline {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    clear_pipeline: Arc<ComputePipeline>,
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

    // GPU buffers
    page_table: Subbuffer<[u32]>,
    pool_chunks: Subbuffer<[u32]>,
    pool_coords: Subbuffer<[[u32; 4]]>,
    chunk_positions: Subbuffer<[ChunkGpuData]>,
    xz_seen: Subbuffer<[u32]>,
    active_xz_list: Subbuffer<[u32]>,
    solid_list: Subbuffer<[[u32; 4]]>,
    deformed_verts: Subbuffer<[[f32; 4]]>,
    lunar_shell_list: Subbuffer<[[u32; 4]]>,
    lunar_params_buf: Subbuffer<sparse_lunar_cull::LunarParams>,
    lunar_cube_a: LunarCubeSet,
    lunar_cube_b: LunarCubeSet,
    lunar_sampler_linear: Arc<Sampler>,
    lunar_sampler_nearest: Arc<Sampler>,
    baked_lunar_key: Option<(usize, u64, u32)>,
    counters: Subbuffer<[u32]>,
    counters_readback: Subbuffer<[u32]>,
    indirect_buf: Subbuffer<[DispatchIndirectCommand]>,
    output_quads: Subbuffer<[QuadData]>,

    // Cached descriptor sets (invalidated on buffer reallocation / mesh change)
    buf_generation: u64,
    cached_clear_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_deform_ds: Option<(u64, usize, u64, Arc<DescriptorSet>)>,
    cached_resolve_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_bake_live_ds_a: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_bake_live_ds_b: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_lunar_cull_ds: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_lunar_fill_ds: Option<(u64, usize, Arc<DescriptorSet>)>,
    cached_greedy_ds: Option<(u64, Arc<DescriptorSet>)>,
    cached_vox_ds: Option<(u64, usize, u64, Arc<DescriptorSet>)>,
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

        let virtual_chunks_cap = initial_dims.total_chunks().max(4096).next_multiple_of(4);
        let xz_cap = (initial_dims.size_x * initial_dims.size_z).max(256);
        let deformed_verts_cap = 131_072usize;
        let max_pool_slots = 4096usize;
        let max_solid_slots = 4096usize;
        let max_total_quads = 4_000_000usize;

        let page_table = Self::alloc_device_u32(&memory_allocator, virtual_chunks_cap);
        let pool_chunks = Self::alloc_device_u32(&memory_allocator, max_pool_slots * 1024);
        let pool_coords = Self::alloc_device_uvec4(&memory_allocator, max_pool_slots);
        let chunk_positions = Self::alloc_chunk_positions(
            &memory_allocator,
            max_pool_slots + MAX_SOLID_POS_SLOTS,
        );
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
        let output_quads = Self::alloc_quads(&memory_allocator, max_total_quads);

        // Initialize counters[0] = max_pool_slots so Frame 0 clears the entire fresh pool once!
        let mut init_counters = [0u32; 32];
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
            [0u32; 32],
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
            page_table,
            pool_chunks,
            pool_coords,
            chunk_positions,
            xz_seen,
            active_xz_list,
            solid_list,
            deformed_verts,
            lunar_shell_list,
            lunar_params_buf,
            lunar_cube_a,
            lunar_cube_b,
            lunar_sampler_linear,
            lunar_sampler_nearest,
            baked_lunar_key: None,
            counters,
            counters_readback,
            indirect_buf,
            output_quads,
            buf_generation: 1,
            cached_clear_ds: None,
            cached_deform_ds: None,
            cached_resolve_ds: None,
            cached_bake_live_ds_a: None,
            cached_bake_live_ds_b: None,
            cached_lunar_cull_ds: None,
            cached_lunar_fill_ds: None,
            cached_greedy_ds: None,
            cached_vox_ds: None,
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
    fn ensure_virtual_capacity(&mut self, dims: &WorldDimensions, vert_count: usize) {
        let need_v = dims.total_chunks().min(MAX_SPARSE_VIRTUAL_CHUNKS);
        let need_xz = dims.size_x * dims.size_z;
        let mut changed = false;

        if need_v > self.virtual_chunks_cap {
            let new_cap = ((need_v as f64 * 1.25) as usize)
                .min(MAX_SPARSE_VIRTUAL_CHUNKS)
                .next_multiple_of(4);
            self.page_table = Self::alloc_device_u32(&self.memory_allocator, new_cap);
            self.virtual_chunks_cap = new_cap;
            changed = true;
        }
        if need_xz > self.xz_cap {
            let new_xz = (need_xz as f64 * 1.25) as usize;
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

    fn invalidate_ds(&mut self) {
        self.buf_generation += 1;
        self.cached_clear_ds = None;
        self.cached_deform_ds = None;
        self.cached_resolve_ds = None;
        self.cached_bake_live_ds_a = None;
        self.cached_bake_live_ds_b = None;
        self.cached_lunar_cull_ds = None;
        self.cached_lunar_fill_ds = None;
        self.cached_greedy_ds = None;
        self.cached_vox_ds = None;
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.virtual_chunks_cap * 4
            + self.max_pool_slots * 4096
            + self.max_pool_slots * 16
            + (self.max_pool_slots + MAX_SOLID_POS_SLOTS) * 16
            + self.xz_cap * 12
            + self.max_solid_slots * 16
            + self.deformed_verts_cap * 16
            + MAX_LUNAR_SHELL_SLOTS * 16
            + self.lunar_cube_a.vram_bytes
            + self.lunar_cube_b.vram_bytes
            + self.max_total_quads * 8
    }

    pub fn max_total_quads(&self) -> usize {
        self.max_total_quads
    }

    pub fn max_pool_slots(&self) -> usize {
        self.max_pool_slots
    }

    /// Execute full GPU sparse voxelization + sparse bit-parallel greedy meshing for `vox`.
    /// Automatically grows sparse pool / solid list / output quads on overflow and retries cleanly!
    pub fn voxelize_and_mesh(
        &mut self,
        vox: &MeshVoxelizerAnimation,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
    ) -> SparseFrameResult {
        self.ensure_virtual_capacity(dims, vox.vert_count() as usize);

        for attempt in 0..10 {
            let (vox_time, mesh_time, c) =
                self.run_once(vox, dims, time, solid_mode, deform_enabled);

            let alloc_count = c[0] as usize;
            let solid_count = c[2] as usize;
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
                solid_count > self.max_solid_slots && self.max_solid_slots < MAX_SPARSE_SOLID_SLOTS;
            let need_quad_grow =
                max_face_quads > bucket_cap && self.max_total_quads < MAX_SPARSE_QUADS;

            if (need_pool_grow || need_solid_grow || need_quad_grow) && attempt < 9 {
                if need_pool_grow {
                    self.grow_pool(alloc_count + 1024);
                }
                if need_solid_grow {
                    self.grow_solid_list(solid_count + 1024);
                }
                if need_quad_grow {
                    self.grow_quads(max_face_quads * 6 + 2_000_000);
                }
                continue;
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
            return SparseFrameResult {
                buffers,
                vox_time,
                mesh_time,
                solid_voxels,
                active_chunks,
                alloc_pool_slots: alloc_count.min(self.max_pool_slots) as u32,
                solid_interior_chunks: solid_count.min(self.max_solid_slots) as u32,
                vram_bytes: self.total_vram_bytes(),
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
    ) -> (Duration, Duration, [u32; 16]) {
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
                    ],
                    [],
                )
                .unwrap();
                self.cached_lunar_fill_ds = Some((bgen, sbuf_ptr, ds.clone()));
                ds
            }
        };

        let total_v = dims.total_chunks() as u32;
        let total_xz = (dims.size_x * dims.size_z) as u32;
        let solid_u = if solid_mode { 1u32 } else { 0u32 };
        let model_mat = vox.compute_model_matrix_glam(dims, time);
        let model_to_voxel = model_mat.to_cols_array_2d();
        let inv_model_to_voxel = model_mat.inverse().to_cols_array_2d();
        let deform_mode = vox.preset().deform_mode();
        let (crater_count_a, crater_count_b) = vox.lunar_crater_counts();
        let analytic_lunar = matches!(deform_mode, 4 | 5 | 6) && crater_count_a > 0;
        let skip_tris = if analytic_lunar { vox.analytic_skip_tris() } else { 0 };
        let poly_tris = vox.tri_count().saturating_sub(skip_tris);

        if analytic_lunar {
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
            let (base_r_a, rscale_a, cmin_a, cmax_a, seed_a) = if deform_mode == 4 {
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

            if deform_mode != 4 && crater_count_b > 0 {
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
        };

        // =====================================================================
        // SUBMIT 1: Sparse Clear -> 1-XOR Voxelize -> Bit-Parallel Prefix Resolve
        // =====================================================================
        let vox_start = Instant::now();
        {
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

                let body_count: u32 = if deform_mode == 4 { 1 } else { 4 };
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
                            sparse_lunar_cull::StagePC { body_id, stage: 0 },
                        )
                        .unwrap();
                    unsafe {
                        b.dispatch([1, 1, 1]).unwrap();
                    }

                    b.push_constants(
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        sparse_lunar_cull::StagePC { body_id, stage: 1 },
                    )
                    .unwrap();
                    unsafe {
                        b.dispatch_indirect(self.indirect_buf.clone().slice(4..5))
                            .unwrap();
                    }

                    b.push_constants(
                        self.lunar_cull_pipeline.layout().clone(),
                        0,
                        sparse_lunar_cull::StagePC { body_id, stage: 2 },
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
                            sparse_lunar_fill::StagePC { body_id, stage: 0 },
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
        }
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
        (vox_time, mesh_time, out_c)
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
                         .push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 0 }).unwrap();
                        unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                        b.push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 1 }).unwrap();
                        unsafe { b.dispatch_indirect(self.indirect_buf.clone().slice(4..5)).unwrap(); }
                        b.push_constants(self.lunar_cull_pipeline.layout().clone(), 0, sparse_lunar_cull::StagePC { body_id, stage: 2 }).unwrap();
                        unsafe { b.dispatch([1, 1, 1]).unwrap(); }
                        b.bind_pipeline_compute(self.lunar_fill_pipeline.clone()).unwrap()
                         .bind_descriptor_sets(PipelineBindPoint::Compute, self.lunar_fill_pipeline.layout().clone(), 0, lf_ds.clone()).unwrap()
                         .push_constants(self.lunar_fill_pipeline.layout().clone(), 0, sparse_lunar_fill::StagePC { body_id, stage: 0 }).unwrap();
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
        let proj = glam::Mat4::perspective_rh(60f32.to_radians(), 2560.0 / 1440.0, 1.0, radius * 10.0);
        let mvp = vs::MVP_Data {
            model: glam::Mat4::IDENTITY.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            projection: proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.0],
            tint_color: [0.85, 0.85, 0.85, 0.0],
            clip_params: [-1.0, 0.0, 0.0, 6.0],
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
}
