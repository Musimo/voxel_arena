// app.rs — Interactive 3D Vulkan viewer, Unthrottled 1B-Voxel Live Mega-World & 3D Mesher Race

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{DVec3, Vec3};
use vulkano::{
    Validated, VulkanError, VulkanLibrary, VulkanObject,
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo,
        QueueFlags, physical::PhysicalDeviceType,
    },
    format::Format,
    image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView},
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, StandardMemoryAllocator},
    swapchain::{self, PresentMode, Surface, Swapchain, SwapchainCreateInfo, SwapchainPresentInfo},
    sync::{self, GpuFuture},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::animations::gpu_morph_animation::{GpuMorphAnimation, MorphPattern};
use crate::animations::mesh_voxelizer::{
    MeshVoxelizerAnimation, MeteorBombardState, MoonSandboxState, PolyMesh, PolyModelPreset,
    build_preset_mesh,
};
use crate::bench::BenchmarkSystem;
use crate::camera::Camera;
use crate::chunk_renderer::ChunkRenderer;
use crate::mesher::{Mesher, MesherRegistration};
use crate::race::{RaceArena, RaceScenario};
use crate::shaders::vs;
use crate::sparse_voxel::{
    ClipmapLodConfig, MAX_SPARSE_VIRTUAL_CHUNKS, SparseMdiData, SparseVoxelPipeline,
};
use crate::sun::{ShadowMapSystem, Sun};
use crate::types::{GpuWorldBuffers, WorldDimensions, WorldGenParams, WorldInfoGpu};
use crate::verifier;
use crate::vulkan_init::select_device_features;
use crate::world_pipeline::WorldPipeline;

struct VulkanContext {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    surface: Arc<Surface>,
    swapchain: Arc<Swapchain>,
    swapchain_images: Vec<Arc<ImageView>>,
    depth_buffer: Arc<ImageView>,
    renderer: ChunkRenderer,
}

pub struct App {
    vulkan: Option<VulkanContext>,
    window: Option<Arc<Window>>,

    world_buffers: Option<GpuWorldBuffers>,
    world_pipeline: Option<WorldPipeline>,

    registry: Vec<MesherRegistration>,
    active_mesher_idx: usize,
    active_mesher: Option<Box<dyn Mesher>>,

    world_dims: Option<WorldDimensions>,
    world_info: WorldInfoGpu,

    // 3D Live Mesher Race mode
    start_in_race: bool,
    race_only_ids: Option<Vec<String>>,
    race_scenario: RaceScenario,
    race_arena: Option<RaceArena>,

    // Unthrottled 1-Billion-Voxel Live GPU Mega-World mode
    start_in_live: bool,
    live_mode: bool,
    live_rd_xz: usize,
    live_rd_y: usize,
    live_pattern: MorphPattern,
    live_paused: bool,
    gpu_morph: Option<GpuMorphAnimation>,
    last_morph_ms: f64,

    // Live 3D Polygonal Model Voxelizer mode
    start_in_model: bool,
    model_mode: bool,
    model_rd_xz: usize,
    model_rd_y: usize,
    model_base_rd_xz: usize,
    model_base_rd_y: usize,
    model_base_radius: f32,
    model_preset: PolyModelPreset,
    model_custom_mesh: Option<PolyMesh>,
    model_solid: bool,
    model_deform: bool,
    model_floor: bool,
    model_paused: bool,
    model_spin_enabled: bool,
    model_rot_time: f32,
    model_scale: f64,
    model_telephoto: bool,
    model_lod: bool,
    last_floating_origin_d: DVec3,
    last_base_lod: u32,
    last_mdi: Option<SparseMdiData>,
    moon_sandbox: MoonSandboxState,
    moon_bombard: MeteorBombardState,
    cursor_pos: (f64, f64),
    rmb_looking: bool,
    mesh_voxelizer: Option<MeshVoxelizerAnimation>,
    sparse_voxel: Option<SparseVoxelPipeline>,
    last_voxelize_ms: f64,

    // Throttled window title & exact GPU solid-voxel / active-chunk counter (refreshed every 0.5s)
    last_title_update: Instant,
    title_dirty: bool,
    cached_solid_voxels: u64,
    cached_active_chunks: u32,

    // Swapchain VSync control (false => PresentMode::Immediate / Mailbox for unlocked FPS)
    vsync: bool,

    camera: Camera,
    cursor_captured: bool,

    last_frame_time: Instant,
    recreate_swapchain: bool,
    previous_frame_end: Option<Box<dyn GpuFuture>>,
    initialized: bool,
    render_distance_xz: usize,
    render_distance_y: usize,
    animation_time: f32,
    gen_params: WorldGenParams,

    bench: BenchmarkSystem,
    ao_enabled: bool,

    sun: Sun,
    shadow_system: Option<ShadowMapSystem>,
    shadows_enabled: bool,
}

impl App {
    pub fn new(
        render_distance_xz: usize,
        render_distance_y: usize,
        mesher_id: Option<&str>,
        registry: Vec<MesherRegistration>,
    ) -> Self {
        assert!(
            !registry.is_empty(),
            "No meshers registered in src/meshers/mod.rs!"
        );

        let active_mesher_idx = if let Some(id) = mesher_id {
            registry
                .iter()
                .position(|r| r.info.id == id)
                .unwrap_or_else(|| {
                    let available: Vec<_> = registry.iter().map(|r| r.info.id).collect();
                    panic!(
                        "Unknown mesher '{}'. Available meshers: {}",
                        id,
                        available.join(", ")
                    );
                })
        } else {
            // Default to `warp_greedy` so Sparse GPU Clipmap LOD works out of the box without CLI flags!
            registry
                .iter()
                .position(|r| r.info.id == "warp_greedy")
                .unwrap_or(0)
        };

        App {
            vulkan: None,
            window: None,
            world_buffers: None,
            world_pipeline: None,
            registry,
            active_mesher_idx,
            active_mesher: None,
            world_dims: None,
            world_info: WorldInfoGpu::default(),
            start_in_race: false,
            race_only_ids: None,
            race_scenario: RaceScenario::TerrainLarge,
            race_arena: None,
            start_in_live: false,
            live_mode: false,
            live_rd_xz: 192,
            live_rd_y: 2,
            live_pattern: MorphPattern::Ocean,
            live_paused: false,
            gpu_morph: None,
            last_morph_ms: 0.0,
            start_in_model: false,
            model_mode: false,
            model_rd_xz: 8,
            model_rd_y: 6,
            model_base_rd_xz: 8,
            model_base_rd_y: 6,
            model_base_radius: 65.28,
            model_preset: PolyModelPreset::CrateredMoon,
            model_custom_mesh: None,
            model_solid: true,
            model_deform: true,
            model_floor: false,
            model_paused: false,
            model_spin_enabled: true,
            model_rot_time: 0.0,
            model_scale: 1.0,
            model_telephoto: true,
            model_lod: true,
            last_floating_origin_d: DVec3::ZERO,
            last_base_lod: 0,
            last_mdi: None,
            moon_sandbox: MoonSandboxState::new(),
            moon_bombard: MeteorBombardState::new(),
            cursor_pos: (0.0, 0.0),
            rmb_looking: false,
            mesh_voxelizer: None,
            sparse_voxel: None,
            last_voxelize_ms: 0.0,
            last_title_update: Instant::now() - Duration::from_secs(1),
            title_dirty: true,
            cached_solid_voxels: 0,
            cached_active_chunks: 0,
            vsync: true,
            camera: Camera::new(Vec3::new(32.0, 50.0, 32.0), 1.0),
            cursor_captured: false,
            last_frame_time: Instant::now(),
            recreate_swapchain: false,
            previous_frame_end: None,
            initialized: false,
            render_distance_xz,
            render_distance_y,
            animation_time: 0.0,
            gen_params: WorldGenParams::default(),
            bench: BenchmarkSystem::new(),
            ao_enabled: true,
            sun: Sun::new(),
            shadow_system: None,
            shadows_enabled: true,
        }
    }

    pub fn new_live(
        rd_xz: usize,
        rd_y: usize,
        mesher_id: Option<&str>,
        pattern: MorphPattern,
        registry: Vec<MesherRegistration>,
    ) -> Self {
        let mut app = Self::new(16, 2, mesher_id, registry);
        app.start_in_live = true;
        app.live_rd_xz = rd_xz.clamp(16, 256);
        app.live_rd_y = rd_y.clamp(1, 4);
        app.live_pattern = pattern;
        app.vsync = false;
        app
    }

    pub fn new_race(
        only_ids: Option<Vec<String>>,
        scenario: RaceScenario,
        registry: Vec<MesherRegistration>,
    ) -> Self {
        let mut app = Self::new(16, 2, None, registry);
        app.start_in_race = true;
        app.race_only_ids = only_ids;
        app.race_scenario = scenario;
        app
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_model(
        rd_xz: usize,
        rd_y: usize,
        mesher_id: Option<&str>,
        preset: PolyModelPreset,
        custom_mesh: Option<PolyMesh>,
        solid: bool,
        deform: bool,
        floor: bool,
        registry: Vec<MesherRegistration>,
    ) -> Self {
        let mut app = Self::new(16, 2, mesher_id, registry);
        app.start_in_model = true;
        app.model_rd_xz = rd_xz.max(4);
        app.model_rd_y = rd_y.max(3);
        app.model_base_rd_xz = app.model_rd_xz;
        app.model_base_rd_y = app.model_rd_y;
        app.model_base_radius = (app.model_rd_xz.min(app.model_rd_y) * 32) as f32 * 0.34;
        app.model_preset = if custom_mesh.is_some() {
            PolyModelPreset::CustomObj
        } else {
            preset
        };
        app.model_custom_mesh = custom_mesh;
        app.model_solid = solid;
        app.model_deform = deform;
        app.model_floor = floor;
        app
    }

    fn current_mesher_id(&self) -> &'static str {
        self.registry[self.active_mesher_idx].info.id
    }

    fn choose_present_mode(
        device: &Arc<Device>,
        surface: &Arc<Surface>,
        vsync: bool,
    ) -> PresentMode {
        if vsync {
            return PresentMode::Fifo;
        }
        let modes: Vec<PresentMode> = device
            .physical_device()
            .surface_present_modes(surface, Default::default())
            
            .unwrap_or_default();

        if modes.contains(&PresentMode::Immediate) {
            PresentMode::Immediate
        } else if modes.contains(&PresentMode::Mailbox) {
            PresentMode::Mailbox
        } else {
            PresentMode::Fifo
        }
    }

    fn wait_gpu_idle(&mut self) {
        if let Some(vulkan) = &self.vulkan {
            unsafe {
                let _ = (vulkan.device.fns().v1_0.device_wait_idle)(vulkan.device.handle());
            }
        }
        if let Some(mut future) = self.previous_frame_end.take() {
            future.cleanup_finished();
        }
    }

    fn apply_live_overview_camera(&mut self) {
        let world_x = (self.live_rd_xz * 32) as f32;
        let world_z = (self.live_rd_xz * 32) as f32;
        let pos = Vec3::new(world_x * 0.12, 340.0 + world_x * 0.055, world_z * 0.12);
        let target = Vec3::new(world_x * 0.52, 24.0, world_z * 0.52);
        let dir = (target - pos).normalize();
        self.camera.set_position(pos);
        self.camera.pitch = dir.y.asin();
        self.camera.yaw = dir.z.atan2(dir.x);
        self.camera.speed = 320.0;
    }

    fn compute_live_max_quads(chunk_count: usize) -> usize {
        // Tsunami Ocean produces ~120-350 quads/chunk.
        // Cap at 96M quads so up to 256x2x256 fits comfortably.
        (chunk_count * 1400).clamp(12_000_000, 96_000_000)
    }

    fn enter_live_mode(&mut self, rd_xz: usize, rd_y: usize, pattern: MorphPattern) {
        self.wait_gpu_idle();
        self.race_arena = None;
        self.model_mode = false;
        self.sparse_voxel = None;
        self.camera.fov = std::f32::consts::FRAC_PI_2;
        self.camera.near = 0.1;
        self.camera.far = 10000.0;

        self.live_mode = true;
        self.live_rd_xz = rd_xz.clamp(16, 256);
        self.live_rd_y = rd_y.clamp(1, 4);
        self.live_pattern = pattern;
        self.live_paused = false;

        // Unlock FPS (VSync OFF) & disable shadow pass so raw meshing throughput drives FPS directly
        if self.vsync {
            self.vsync = false;
            self.recreate_swapchain = true;
        }
        self.shadows_enabled = false;
        self.ao_enabled = false;

        let dims = WorldDimensions::new(self.live_rd_xz, self.live_rd_y, self.live_rd_xz);
        let chunk_count = dims.total_chunks();
        let total_voxels = (chunk_count as u64) * 32 * 32 * 32;
        let max_quads = Self::compute_live_max_quads(chunk_count);

        println!();
        println!("===============================================================");
        println!("  GREEDYMESH ARENA — LIVE UNTHROTTLED MEGA-WORLD");
        println!(
            "  World:   {}x{}x{} = {} chunks ({:.2}B voxels) — RE-MESHED EVERY FRAME!",
            dims.size_x,
            dims.size_y,
            dims.size_z,
            chunk_count,
            total_voxels as f64 / 1_000_000_000.0
        );
        println!(
            "  Pattern: {} | Mesher: [{}] | VSync: OFF",
            pattern.name(),
            self.current_mesher_id()
        );
        println!("===============================================================");

        // Release old buffers before allocating new mega-world
        self.active_mesher = None;
        self.world_buffers = None;
        self.world_pipeline = None;
        self.last_mdi = None;

        let vulkan = self.vulkan.as_ref().unwrap();
        let pipeline = WorldPipeline::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
            chunk_count,
            max_quads,
        );
        pipeline.update_chunk_positions(&dims);

        if self.gpu_morph.is_none() {
            self.gpu_morph = Some(GpuMorphAnimation::new(
                vulkan.device.clone(),
                vulkan.queue.clone(),
            ));
        }

        self.world_pipeline = Some(pipeline);
        self.rebuild_active_mesher();
        self.bench.reset_mesh_history();

        let mut wi = dims.to_gpu();
        wi.ao_enabled = 0;
        self.world_info = wi;
        self.world_dims = Some(dims);

        // Initial morph + mesh frame
        let (buffers, morph_dt, mesh_dt, extra_vram, mesher_name) = {
            let pipeline = self.world_pipeline.as_ref().unwrap();
            let morph = self.gpu_morph.as_mut().unwrap();
            let mesher = self.active_mesher.as_mut().unwrap();
            let chunks_buf = pipeline.chunks_buffer().clone();
            let m_dt = morph.update_gpu(&chunks_buf, &dims, self.animation_time, self.live_pattern);
            let (bufs, mesh_t, _, _) = pipeline.mesh_gpu_buffer(&dims, mesher.as_mut());
            (
                bufs,
                m_dt,
                mesh_t,
                mesher.extra_vram_bytes(),
                mesher.info().name,
            )
        };
        self.last_morph_ms = morph_dt.as_secs_f64() * 1000.0;
        self.bench
            .record_mesh_only(mesher_name, mesh_dt, chunk_count, buffers.total_quads);

        let vulkan = self.vulkan.as_ref().unwrap();
        let extent = vulkan.swapchain.image_extent();
        self.bench.record_buffer_sizes(
            chunk_count,
            max_quads,
            extra_vram,
            extent,
            vulkan.swapchain_images.len(),
        );
        self.bench.record_memory(
            chunk_count,
            buffers.total_quads,
            false,
            chunk_count,
            max_quads,
            extra_vram,
        );
        self.world_buffers = Some(buffers);
        self.title_dirty = true;

        self.apply_live_overview_camera();
        self.sun.paused = true;
        self.sun.elevation = 0.62;
        self.sun.azimuth = 0.75;

        println!("  LIVE OCEAN WAVES CONTROLS:");
        println!("     Tab / M           - INSTANTLY switch mesher live (feel the FPS jump!)");
        println!("     + / -             - Scale live ocean size (32..256 XZ chunks)");
        println!("     U                 - Toggle VSync (Immediate unlocked vs Fifo)");
        println!("     P                 - Pause / Resume wave motion");
        println!("     C                 - Reset panoramic overview camera");
        println!("     V                 - Verify current live mesh correctness");
        println!("     7                 - Switch to Space Lunar Voxelizer");
        println!("     F6 / F12          - Toggle AO / Shadows");
        println!("     0                 - Exit Live Mode -> Normal 3D Viewer");
        println!("===============================================================");
    }

    fn enter_race_mode(&mut self, scenario: RaceScenario) {
        self.wait_gpu_idle();
        self.live_mode = false;
        self.model_mode = false;
        self.sparse_voxel = None;
        self.camera.fov = std::f32::consts::FRAC_PI_2;
        self.camera.near = 0.1;
        self.camera.far = 10000.0;
        self.active_mesher = None;
        self.world_buffers = None;
        self.world_pipeline = None;
        self.last_mdi = None;
        self.race_arena = None;

        self.race_scenario = scenario;
        let vulkan = self.vulkan.as_ref().unwrap();
        let arena = RaceArena::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
            &self.registry,
            self.race_only_ids.as_deref(),
            scenario,
        );
        arena.apply_overview_camera(&mut self.camera);
        self.race_arena = Some(arena);

        self.sun.paused = true;
        self.sun.elevation = 0.72;
        self.sun.azimuth = 0.7;

        self.print_race_controls();
    }

    fn print_race_controls(&self) {
        println!();
        println!("===============================================================");
        println!("  3D RACE CONTROLS:");
        println!("     WASD/Space/Shift  - Free-fly camera around the race tracks");
        println!("     Mouse / Escape    - Look (click to capture / Esc release)");
        println!("     C                 - Reset camera to Broadcast Overview");
        println!("     R                 - Restart & recalibrate race");
        println!("     P                 - Pause / Resume race");
        println!("     Up / Down         - Speed up / Slow down time scale");
        println!("     1 / 2 / 3 / 4     - Workload: Medium(32) / Large(64) / Caves / Flat");
        println!("     F6                - Toggle AO");
        println!("     0 / G             - Exit Race Mode -> Normal 3D Viewer");
        println!("===============================================================");
    }

    fn is_floating_lod_active(&self) -> bool {
        self.model_mode && self.model_lod && self.current_mesher_id() == "warp_greedy"
    }

    /// Single source of truth for `(model_center_d, scale_vox_d)` in full `f64` world space.
    /// In Floating-Origin Clipmap LOD mode the planet stays anchored at `DVec3::ZERO` up to `10^{15}` m;
    /// in finite single-LOD/dense mode it is centered inside `[0..dims]`.
    fn active_model_center_and_scale_d(&self) -> (DVec3, f64) {
        let scale_vox_d = (self.model_base_radius as f64 * self.model_scale).max(8.0);
        if self.is_floating_lod_active() {
            (DVec3::ZERO, scale_vox_d)
        } else if let Some(dims) = &self.world_dims {
            (
                DVec3::new(
                    (dims.size_x * 16) as f64,
                    (dims.size_y * 16) as f64,
                    (dims.size_z * 16) as f64,
                ),
                scale_vox_d,
            )
        } else {
            (
                DVec3::new(
                    (self.model_rd_xz * 16) as f64,
                    (self.model_rd_y * 16) as f64,
                    (self.model_rd_xz * 16) as f64,
                ),
                scale_vox_d,
            )
        }
    }

    fn apply_model_overview_camera(&mut self) {
        let (center_d, scale_vox_d) = self.active_model_center_and_scale_d();
        let wx_d = (scale_vox_d * 2.85 + 24.0).max((self.model_rd_xz * 32) as f64);
        let wy_d = (scale_vox_d * 2.75 + 24.0).max((self.model_rd_y * 32) as f64);
        let fov_scale = (std::f32::consts::FRAC_PI_4.tan() / (self.camera.fov * 0.5).tan()) as f64;

        if self.model_preset == PolyModelPreset::LunarBombardment {
            // Dramatic low-mid lunar orbit (~45 km on Moon, scales cleanly to Sun/Hypergiant!)
            let up_n = Vec3::new(0.36, 0.88, 0.31).normalize();
            let surf_r_d = scale_vox_d * self.moon_bombard.surface_r_model_world(up_n) as f64;
            let raw_fwd = Vec3::new(-0.74, 0.16, 0.65).normalize();
            let fwd_h = (raw_fwd - up_n * raw_fwd.dot(up_n)).normalize();
            let alt_d = (surf_r_d * 0.026).clamp(48.0, (surf_r_d * 0.12).max(48_000.0));
            let pos_d = center_d + up_n.as_dvec3() * (surf_r_d + alt_d);
            let look_dir = (fwd_h * 0.90 - up_n * 0.44).normalize();
            self.camera.set_position_d(pos_d);
            self.camera.pitch = look_dir.y.asin();
            self.camera.yaw = look_dir.z.atan2(look_dir.x);
            // Reversed-Z Infinite Far: no far plane at all; keep near tight (`0.15m` near surface!)
            self.camera.near = (alt_d * 0.005).clamp(0.15, 1.0e12) as f32;
            self.camera.far = f32::INFINITY;
            self.camera.speed = (alt_d * 0.65).clamp(60.0, 1.0e12) as f32;
            return;
        }

        // Telephoto 42-deg cinema lens compresses perspective for colossal planetary scale;
        // scale camera standoff by tan(45 deg) / tan(fov / 2) so framing stays identical at any FOV.
        let target_d = center_d + DVec3::new(0.0, -wy_d * 0.04, 0.0);
        let base_offset = DVec3::new(-wx_d * 0.42, wy_d * 0.22, -wx_d * 0.42);
        let pos_d = target_d + base_offset * fov_scale;
        let dir = (target_d - pos_d).normalize().as_vec3();
        self.camera.set_position_d(pos_d);
        self.camera.pitch = dir.y.asin();
        self.camera.yaw = dir.z.atan2(dir.x);
        self.camera.near = (wx_d * 0.001).clamp(0.15, 1.0e12) as f32;
        self.camera.far = f32::INFINITY;
        self.camera.speed = (wx_d * 0.55 * fov_scale.sqrt()).clamp(60.0, 1.0e12) as f32;
    }

    fn compute_model_max_quads(chunk_count: usize) -> usize {
        chunk_count.saturating_mul(4000).clamp(4_000_000, 128_000_000)
    }

    fn is_sparse_model_active(&self) -> bool {
        self.model_mode && self.sparse_voxel.is_some()
    }

    /// Exact `f64` altitude of the camera above the visible planetary/model surface beneath it.
    fn compute_model_surf_dist_d(&self, center_d: DVec3, scale_vox_d: f64, orig_d: DVec3) -> f64 {
        let rel_cam_d = self.camera.position_d - center_d;
        let rel_len_d = rel_cam_d.length();
        let rel_dir = (rel_cam_d / rel_len_d.max(1e-6)).as_vec3();
        match self.model_preset {
            PolyModelPreset::CrateredMoon => {
                let surf_r = scale_vox_d * MeteorBombardState::base_surface_r_model(rel_dir) as f64;
                (rel_len_d - surf_r).max(0.5)
            }
            PolyModelPreset::LunarBombardment => {
                let surf_r = scale_vox_d * self.moon_bombard.surface_r_model_world(rel_dir) as f64;
                let mut d_min = (rel_len_d - surf_r).max(0.5);
                for b in &self.moon_bombard.bodies {
                    if b.active {
                        let bp_d = center_d + b.pos_model.as_dvec3() * scale_vox_d;
                        let db = (self.camera.position_d - bp_d).length()
                            - b.radius_vox as f64 * 1.7;
                        d_min = d_min.min(db.max(0.5));
                    }
                }
                d_min
            }
            PolyModelPreset::MoonSandbox => {
                let ca_d = center_d + self.moon_sandbox.pos_a.as_dvec3() * scale_vox_d;
                let cb_d = center_d + self.moon_sandbox.pos_b.as_dvec3() * scale_vox_d;
                let da = (self.camera.position_d - ca_d).length() - scale_vox_d * 0.42;
                let db = (self.camera.position_d - cb_d).length()
                    - scale_vox_d * 0.24 * self.moon_sandbox.scale_b as f64;
                da.min(db).max(0.5)
            }
            PolyModelPreset::MoonCollision => {
                if let Some(vox) = &self.mesh_voxelizer {
                    let (_, ca, cb, rb, _) = vox.collision_impact_world_pos_rel(
                        self.animation_time,
                        center_d,
                        orig_d,
                        scale_vox_d,
                    );
                    let cam_rel = (self.camera.position_d - orig_d).as_vec3();
                    let da = (cam_rel - ca).length() as f64 - scale_vox_d * 0.44;
                    let db = (cam_rel - cb).length() as f64 - rb as f64 * 1.2;
                    da.min(db).max(0.5)
                } else {
                    (rel_len_d - scale_vox_d * 0.5).max(0.5)
                }
            }
            PolyModelPreset::CustomObj => (rel_len_d - scale_vox_d * 1.1).max(0.5),
        }
    }

    fn active_lod_config(&self) -> Option<ClipmapLodConfig> {
        if !self.model_lod {
            return None;
        }
        let (center_d, scale_vox_d) = self.active_model_center_and_scale_d();
        let surf_alt_d = self.compute_model_surf_dist_d(center_d, scale_vox_d, self.last_floating_origin_d);
        // Telephoto 42 deg -> clip_half=48 (~1.2 px/vox at 2K, crisp & fast close-ups!);
        // Mode 4 1:1 Real Moon low-orbit -> clip_half=32 (2.25x fewer horizon chunks -> buttery 60-150+ FPS!);
        // Wide 75 deg -> clip_half=32 (~1.1 px/vox at 2K!).
        let clip_half = if self.model_preset == PolyModelPreset::LunarBombardment {
            32
        } else if self.model_telephoto {
            48
        } else {
            32
        };
        Some(
            ClipmapLodConfig::with_frustum_d(
                self.camera.position_d,
                Some(center_d),
                Some(scale_vox_d),
                clip_half,
                self.camera.forward(),
                self.camera.right(),
                self.camera.fov,
                self.camera.aspect_ratio,
                self.sun.direction(),
            )
            .with_surf_alt_d(surf_alt_d),
        )
    }

    fn compute_ao_flags(&self) -> u32 {
        let mut flags = if self.ao_enabled { 1u32 } else { 0u32 };
        if self.is_sparse_model_active() {
            flags |= 2;
            if self.model_lod {
                flags |= 4;
            }
        }
        flags
    }

    fn resize_model_volume_preserving_camera(&mut self, new_xz: usize, new_y: usize) {
        let old_center = Vec3::new(
            (self.model_rd_xz * 16) as f32,
            (self.model_rd_y * 16) as f32,
            (self.model_rd_xz * 16) as f32,
        );
        let new_center = Vec3::new(
            (new_xz * 16) as f32,
            (new_y * 16) as f32,
            (new_xz * 16) as f32,
        );

        self.wait_gpu_idle();
        self.model_rd_xz = new_xz;
        self.model_rd_y = new_y;

        let dims = WorldDimensions::new(self.model_rd_xz, self.model_rd_y, self.model_rd_xz);
        let chunk_count = dims.total_chunks();

        // Keep exact relative camera offset to the model center & update far clip for huge scales
        self.camera.translate(new_center - old_center);
        let wx = (new_xz * 32) as f32;
        let fov_scale = std::f32::consts::FRAC_PI_4.tan() / (self.camera.fov * 0.5).tan();
        self.camera.near = (wx * 0.001).clamp(0.15, 50_000.0);
        self.camera.far = f32::INFINITY;
        self.camera.speed = (wx * 0.55 * fov_scale.sqrt()).clamp(60.0, 15_000_000.0);

        if self.sparse_voxel.is_some() {
            // Ultra-fast sparse resize: zero WorldPipeline destroy/recreate!
            let lod_cfg = self.active_lod_config();
            let mut wi = dims.to_gpu();
            wi.ao_enabled = self.compute_ao_flags();
            self.world_info = wi;
            self.world_dims = Some(dims);
            self.bench.reset_mesh_history();

            let res = {
                let sparse = self.sparse_voxel.as_mut().unwrap();
                let vox = self.mesh_voxelizer.as_mut().unwrap();
                if self.model_preset == PolyModelPreset::MoonSandbox {
                    vox.set_sandbox_data(&self.moon_sandbox.to_gpu());
                } else if self.model_preset == PolyModelPreset::LunarBombardment {
                    let (bg, nb) = self.moon_bombard.to_gpu();
                    vox.set_bombard_data(&bg, nb);
                }
                sparse.voxelize_and_mesh_lod(
                    vox,
                    &dims,
                    self.animation_time,
                    self.model_solid,
                    self.model_deform,
                    lod_cfg,
                )
            };
            self.last_floating_origin_d = res.floating_origin_d;
            self.last_base_lod = res.base_lod;
            self.last_mdi = res.mdi;
            self.last_voxelize_ms = res.vox_time.as_secs_f64() * 1000.0;
            self.cached_solid_voxels = res.solid_voxels;
            self.cached_active_chunks = res.active_chunks;
            self.bench.record_mesh_only(
                "Warp-Greedy (Sparse)",
                res.mesh_time,
                (res.active_chunks as usize).max(1),
                res.buffers.total_quads,
            );
            self.world_buffers = Some(res.buffers);
            return;
        }

        let max_quads = Self::compute_model_max_quads(chunk_count);

        self.active_mesher = None;
        self.world_buffers = None;
        self.world_pipeline = None;
        self.last_mdi = None;

        let vulkan = self.vulkan.as_ref().unwrap();
        let pipeline = WorldPipeline::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
            chunk_count,
            max_quads,
        );
        pipeline.update_chunk_positions(&dims);

        self.world_pipeline = Some(pipeline);
        self.rebuild_active_mesher();
        self.bench.reset_mesh_history();

        let mut wi = dims.to_gpu();
        wi.ao_enabled = if self.ao_enabled { 1 } else { 0 };
        self.world_info = wi;
        self.world_dims = Some(dims);

        let (buffers, vox_dt, mesh_dt, extra_vram, mesher_name) = {
            let pipeline = self.world_pipeline.as_ref().unwrap();
            let vox = self.mesh_voxelizer.as_mut().unwrap();
            let mesher = self.active_mesher.as_mut().unwrap();
            let chunks_buf = pipeline.chunks_buffer().clone();
            if self.model_preset == PolyModelPreset::MoonSandbox {
                vox.set_sandbox_data(&self.moon_sandbox.to_gpu());
            }
            let v_dt = vox.update_gpu(
                &chunks_buf,
                &dims,
                self.animation_time,
                self.model_solid,
                self.model_deform,
                self.model_floor,
            );
            let (bufs, m_dt, _, _) = pipeline.mesh_gpu_buffer(&dims, mesher.as_mut());
            (
                bufs,
                v_dt,
                m_dt,
                mesher.extra_vram_bytes(),
                mesher.info().name,
            )
        };
        self.last_voxelize_ms = vox_dt.as_secs_f64() * 1000.0;
        self.bench
            .record_mesh_only(mesher_name, mesh_dt, chunk_count, buffers.total_quads);
        self.bench.record_memory(
            chunk_count,
            buffers.total_quads,
            false,
            chunk_count,
            max_quads,
            extra_vram,
        );
        self.world_buffers = Some(buffers);
    }

    fn apply_model_scale(&mut self, new_scale: f64) {
        let base_r = (self.model_base_radius as f64).max(1.0);
        let max_scale = 2.0e14 / base_r; // Up to Ø3.52e14 m (~2,350 AU) with 1-meter voxel accuracy!
        let clamped_scale = new_scale.clamp(0.10, max_scale);
        let radius_d = base_r * clamped_scale;
        let old_scale = self.model_scale.max(0.01);

        // Auto-enable Floating-Origin 16-level GPU Clipmap LOD when scaling past single-LOD 33.5M cap!
        if self.is_sparse_model_active() && !self.model_lod {
            let (req_xz, req_y) = MeshVoxelizerAnimation::required_chunks_for_radius(
                radius_d.min(1.0e9) as f32,
                self.model_base_rd_xz,
                self.model_base_rd_y,
            );
            let req_chunks = req_xz.saturating_mul(req_y).saturating_mul(req_xz);
            if radius_d > 1.0e8 || req_chunks > MAX_SPARSE_VIRTUAL_CHUNKS {
                let old_center_d = DVec3::new(
                    (self.model_rd_xz * 16) as f64,
                    (self.model_rd_y * 16) as f64,
                    (self.model_rd_xz * 16) as f64,
                );
                self.model_lod = true;
                self.camera.translate_d(-old_center_d);
                self.world_info.ao_enabled = self.compute_ao_flags();
                println!("Auto-enabled Floating-Origin GPU Clipmap LOD (infinite scale up to 10^14+ m)!");
            }
        }

        if self.is_floating_lod_active() {
            // Infinite Floating-Origin LOD path: ZERO grid reallocation, ZERO usize chunk-cap ceiling!
            let old_radius_d = base_r * old_scale;
            self.model_scale = clamped_scale;
            let scale_ratio = clamped_scale / old_scale;
            // Prevent an expanding giant planet from swallowing the camera inside its solid interior!
            let rel_cam = self.camera.position_d;
            let rel_len = rel_cam.length();
            if rel_len > 1e-6 && matches!(self.model_preset, PolyModelPreset::CrateredMoon | PolyModelPreset::LunarBombardment) {
                let dir = (rel_cam / rel_len).as_vec3();
                let surf_r_m = if self.model_preset == PolyModelPreset::LunarBombardment {
                    self.moon_bombard.surface_r_model_world(dir) as f64
                } else {
                    MeteorBombardState::base_surface_r_model(dir) as f64
                };
                let old_alt = (rel_len - old_radius_d * surf_r_m).max(20.0);
                let new_surf_r = radius_d * surf_r_m;
                let min_cam_r = new_surf_r + old_alt.min(new_surf_r * 0.05).max(20.0);
                if rel_len < min_cam_r {
                    self.camera.set_position_d(dir.as_dvec3() * min_cam_r);
                }
            }
            self.camera.speed = (self.camera.speed as f64 * scale_ratio).clamp(0.25, 1.0e13) as f32;
            if let Some(vox) = &mut self.mesh_voxelizer {
                vox.set_scale(clamped_scale.min(1.0e30) as f32);
                vox.set_radius_voxels(Some(radius_d.min(1.0e30) as f32));
            }
            self.title_dirty = true;
            println!(
                "Model scale: {}x (radius {} m | Floating-Origin LOD, 1m voxel precision)",
                BenchmarkSystem::format_voxel_count_f64(self.model_scale),
                BenchmarkSystem::format_voxel_count_f64(radius_d),
            );
            return;
        }

        let radius = radius_d as f32;
        let (req_xz, req_y) = MeshVoxelizerAnimation::required_chunks_for_radius(
            radius,
            self.model_base_rd_xz,
            self.model_base_rd_y,
        );
        let req_chunks = req_xz.saturating_mul(req_y).saturating_mul(req_xz);
        let max_chunks_cap = if self.is_sparse_model_active() {
            MAX_SPARSE_VIRTUAL_CHUNKS
        } else {
            524_288
        };
        if req_chunks > max_chunks_cap {
            println!(
                "Reached single-LOD virtual chunk limit ({}x{}x{} = {} chunks > {} max)",
                req_xz, req_y, req_xz, req_chunks, max_chunks_cap
            );
            return;
        }

        self.model_scale = clamped_scale;
        if let Some(vox) = &mut self.mesh_voxelizer {
            vox.set_scale(self.model_scale as f32);
            vox.set_radius_voxels(Some(radius));
        }

        let needs_grow = req_xz > self.model_rd_xz || req_y > self.model_rd_y;
        let can_shrink =
            (req_xz + 4 <= self.model_rd_xz || req_y + 4 <= self.model_rd_y)
                && (self.model_rd_xz > self.model_base_rd_xz
                    || self.model_rd_y > self.model_base_rd_y);

        if needs_grow {
            let mut target_xz = req_xz + 2;
            let mut target_y = req_y + 2;
            if target_xz.saturating_mul(target_y).saturating_mul(target_xz) > max_chunks_cap {
                target_xz = req_xz;
                target_y = req_y;
            }
            self.resize_model_volume_preserving_camera(target_xz, target_y);
        } else if can_shrink {
            self.resize_model_volume_preserving_camera(req_xz, req_y);
        }

        self.title_dirty = true;
        println!(
            "Model scale: {:.2}x (radius {:.0} vox | grid {}x{}x{} vox = {} ch)",
            self.model_scale,
            radius,
            self.model_rd_xz * 32,
            self.model_rd_y * 32,
            self.model_rd_xz * 32,
            self.model_rd_xz * self.model_rd_y * self.model_rd_xz,
        );
    }

    fn resolve_model_mesh(&self, preset: PolyModelPreset) -> PolyMesh {
        if preset == PolyModelPreset::CustomObj {
            if let Some(ref custom) = self.model_custom_mesh {
                return custom.clone();
            }
        }
        build_preset_mesh(preset)
    }

    fn switch_model_preset(&mut self, preset: PolyModelPreset) {
        self.wait_gpu_idle();
        let mesh = self.resolve_model_mesh(preset);
        self.model_preset = mesh.preset;
        if self.model_preset == PolyModelPreset::MoonCollision {
            // Start right from the beginning of the dramatic sequence
            self.animation_time = 0.0;
            self.model_rot_time = 0.0;
        } else if self.model_preset == PolyModelPreset::MoonSandbox {
            self.moon_sandbox.reset();
            self.moon_sandbox.spin_enabled = self.model_spin_enabled;
            self.rmb_looking = false;
            self.release_cursor();
            println!(
                "  SANDBOX CONTROLS: LMB Drag/Fling = Grab & Smash Moons | RMB Hold = Look | R = Reset | K = Toggle Spin"
            );
        } else if self.model_preset == PolyModelPreset::LunarBombardment {
            self.moon_bombard.reset();
            self.model_spin_enabled = false;
            self.moon_bombard.spin_enabled = false;
            self.rmb_looking = false;
            self.release_cursor();
            if self.is_sparse_model_active() {
                self.model_lod = true;
                self.world_info.ao_enabled = self.compute_ao_flags();
            }
            println!(
                "  BOMBARDMENT CONTROLS (1:1 REAL MOON Ø3.47Mv): LMB = Shoot 1 km Meteorite | MMB / J = 5-Meteor Salvo | RMB Hold = Look | R = Reset | C = Orbit Cam | K = Spin"
            );
        }
        if let Some(vox) = &mut self.mesh_voxelizer {
            vox.set_mesh(&mesh);
            vox.set_rotation_time(Some(self.model_rot_time));
            if self.model_preset == PolyModelPreset::MoonSandbox {
                vox.set_sandbox_data(&self.moon_sandbox.to_gpu());
            } else if self.model_preset == PolyModelPreset::LunarBombardment {
                let (bg, nb) = self.moon_bombard.to_gpu();
                vox.set_bombard_data(&bg, nb);
            }
            println!(
                "Polygonal 3D Model -> {} ({} verts, {} tris)",
                vox.mesh_name(),
                vox.vert_count(),
                vox.tri_count()
            );
        }
        if self.model_preset == PolyModelPreset::LunarBombardment && self.is_sparse_model_active() {
            let real_moon_scale =
                MeteorBombardState::REAL_MOON_SCALE_VOX as f64 / self.model_base_radius as f64;
            self.apply_model_scale(real_moon_scale);
            self.apply_model_overview_camera();
        }
        self.bench.reset_mesh_history();
        self.title_dirty = true;
    }

    fn enter_model_mode(&mut self, rd_xz: usize, rd_y: usize, preset: PolyModelPreset) {
        self.wait_gpu_idle();
        self.race_arena = None;
        self.live_mode = false;

        self.model_mode = true;
        self.model_base_rd_xz = rd_xz.max(4);
        self.model_base_rd_y = rd_y.max(3);
        self.model_base_radius = (self.model_base_rd_xz.min(self.model_base_rd_y) * 32) as f32 * 0.34;
        let use_sparse_init = self.current_mesher_id() == "warp_greedy";
        if preset == PolyModelPreset::LunarBombardment && use_sparse_init {
            self.model_lod = true;
            self.model_scale =
                MeteorBombardState::REAL_MOON_SCALE_VOX as f64 / self.model_base_radius as f64;
        } else {
            self.model_scale = 1.0;
        }
        let init_radius_d = self.model_base_radius as f64 * self.model_scale;
        if use_sparse_init && self.model_lod {
            // Floating-Origin Clipmap LOD never needs an oversized finite grid!
            self.model_rd_xz = self.model_base_rd_xz;
            self.model_rd_y = self.model_base_rd_y;
        } else {
            let (init_xz, init_y) = MeshVoxelizerAnimation::required_chunks_for_radius(
                init_radius_d as f32,
                self.model_base_rd_xz,
                self.model_base_rd_y,
            );
            self.model_rd_xz = init_xz;
            self.model_rd_y = init_y;
        }
        self.model_paused = false;
        self.model_rot_time = self.animation_time;

        self.ao_enabled = true;
        self.shadows_enabled = true;

        let mesh = self.resolve_model_mesh(preset);
        self.model_preset = mesh.preset;
        if self.model_preset == PolyModelPreset::MoonSandbox {
            self.moon_sandbox.reset();
            self.moon_sandbox.spin_enabled = self.model_spin_enabled;
            self.rmb_looking = false;
            self.release_cursor();
        } else if self.model_preset == PolyModelPreset::LunarBombardment {
            self.moon_bombard.reset();
            self.model_spin_enabled = false;
            self.moon_bombard.spin_enabled = false;
            self.rmb_looking = false;
            self.release_cursor();
        }

        let dims = WorldDimensions::new(self.model_rd_xz, self.model_rd_y, self.model_rd_xz);
        let chunk_count = dims.total_chunks();
        let max_quads = Self::compute_model_max_quads(chunk_count);

        println!();
        println!("===============================================================");
        println!("  GREEDYMESH ARENA — LIVE 3D POLYGONAL MODEL VOXELIZER");
        println!(
            "  Model:      {} ({} verts, {} tris)",
            mesh.name,
            mesh.vertices.len(),
            mesh.triangles.len()
        );
        println!(
            "  Voxel Grid: {}x{}x{} voxels ({}x{}x{} = {} chunks)",
            dims.size_x * 32,
            dims.size_y * 32,
            dims.size_z * 32,
            dims.size_x,
            dims.size_y,
            dims.size_z,
            chunk_count,
        );
        println!(
            "  Mode:       {} | Deform: {} | Mesher: [{}]",
            if self.model_solid {
                "Solid (Watertight XOR)"
            } else {
                "Surface Shell"
            },
            if self.model_deform { "ON" } else { "OFF" },
            self.current_mesher_id(),
        );
        println!("===============================================================");

        self.active_mesher = None;
        self.world_buffers = None;
        self.world_pipeline = None;
        self.last_mdi = None;

        let use_sparse = self.current_mesher_id() == "warp_greedy";
        let vulkan = self.vulkan.as_ref().unwrap();

        match &mut self.mesh_voxelizer {
            Some(vox) => {
                vox.set_mesh(&mesh);
                vox.set_scale(self.model_scale as f32);
                vox.set_radius_voxels(Some(init_radius_d as f32));
                vox.set_rotation_time(Some(self.model_rot_time));
            }
            None => {
                let mut vox = MeshVoxelizerAnimation::new(
                    vulkan.device.clone(),
                    vulkan.queue.clone(),
                    vulkan.memory_allocator.clone(),
                    &mesh,
                );
                vox.set_scale(self.model_scale as f32);
                vox.set_radius_voxels(Some(init_radius_d as f32));
                vox.set_rotation_time(Some(self.model_rot_time));
                self.mesh_voxelizer = Some(vox);
            }
        }

        self.camera.fov = if self.model_telephoto {
            42.0_f32.to_radians()
        } else {
            75.0_f32.to_radians()
        };
        self.world_dims = Some(dims);
        self.apply_model_overview_camera();

        let vulkan = self.vulkan.as_ref().unwrap();
        let device = vulkan.device.clone();
        let queue = vulkan.queue.clone();
        let mem_alloc = vulkan.memory_allocator.clone();

        if use_sparse {
            let mut sparse = SparseVoxelPipeline::new(
                device,
                queue,
                mem_alloc,
                &dims,
            );
            let lod_cfg = self.active_lod_config();
            let res = {
                let vox = self.mesh_voxelizer.as_mut().unwrap();
                if self.model_preset == PolyModelPreset::MoonSandbox {
                    vox.set_sandbox_data(&self.moon_sandbox.to_gpu());
                } else if self.model_preset == PolyModelPreset::LunarBombardment {
                    let (bg, nb) = self.moon_bombard.to_gpu();
                    vox.set_bombard_data(&bg, nb);
                }
                sparse.voxelize_and_mesh_lod(
                    vox,
                    &dims,
                    self.animation_time,
                    self.model_solid,
                    self.model_deform,
                    lod_cfg,
                )
            };
            self.sparse_voxel = Some(sparse);
            let mut wi = dims.to_gpu();
            wi.ao_enabled = self.compute_ao_flags();
            self.world_info = wi;
            self.world_dims = Some(dims);
            self.last_floating_origin_d = res.floating_origin_d;
            self.last_base_lod = res.base_lod;
            self.last_mdi = res.mdi;
            self.last_voxelize_ms = res.vox_time.as_secs_f64() * 1000.0;
            self.cached_solid_voxels = res.solid_voxels;
            self.cached_active_chunks = res.active_chunks;
            self.bench.reset_mesh_history();
            self.bench.record_mesh_only(
                if self.model_lod { "Warp-Greedy (Sparse+LOD)" } else { "Warp-Greedy (Sparse)" },
                res.mesh_time,
                (res.active_chunks as usize).max(1),
                res.buffers.total_quads,
            );
            self.world_buffers = Some(res.buffers);
            println!(
                "  Backend:    FLOATING-ORIGIN GPU CLIPMAP LOD (16 sliding levels, f64 chunk basis, 1m precision to 10^14+ m!)"
            );
        } else {
            self.sparse_voxel = None;
            self.last_mdi = None;
            let pipeline = WorldPipeline::new(
                vulkan.device.clone(),
                vulkan.queue.clone(),
                vulkan.memory_allocator.clone(),
                chunk_count,
                max_quads,
            );
            pipeline.update_chunk_positions(&dims);

            self.world_pipeline = Some(pipeline);
            self.rebuild_active_mesher();
            self.bench.reset_mesh_history();

            let mut wi = dims.to_gpu();
            wi.ao_enabled = if self.ao_enabled { 1 } else { 0 };
            self.world_info = wi;
            self.world_dims = Some(dims);

            let (buffers, vox_dt, mesh_dt, extra_vram, mesher_name) = {
                let pipeline = self.world_pipeline.as_ref().unwrap();
                let vox = self.mesh_voxelizer.as_mut().unwrap();
                let mesher = self.active_mesher.as_mut().unwrap();
                let chunks_buf = pipeline.chunks_buffer().clone();
                if self.model_preset == PolyModelPreset::MoonSandbox {
                    vox.set_sandbox_data(&self.moon_sandbox.to_gpu());
                }
                let v_dt = vox.update_gpu(
                    &chunks_buf,
                    &dims,
                    self.animation_time,
                    self.model_solid,
                    self.model_deform,
                    self.model_floor,
                );
                let (bufs, m_dt, _, _) = pipeline.mesh_gpu_buffer(&dims, mesher.as_mut());
                (
                    bufs,
                    v_dt,
                    m_dt,
                    mesher.extra_vram_bytes(),
                    mesher.info().name,
                )
            };
            self.last_voxelize_ms = vox_dt.as_secs_f64() * 1000.0;
            self.bench
                .record_mesh_only(mesher_name, mesh_dt, chunk_count, buffers.total_quads);

            let vulkan = self.vulkan.as_ref().unwrap();
            let extent = vulkan.swapchain.image_extent();
            self.bench.record_buffer_sizes(
                chunk_count,
                max_quads,
                extra_vram,
                extent,
                vulkan.swapchain_images.len(),
            );
            self.bench.record_memory(
                chunk_count,
                buffers.total_quads,
                false,
                chunk_count,
                max_quads,
                extra_vram,
            );
            self.world_buffers = Some(buffers);
        }
        self.title_dirty = true;
        self.sun.paused = true;
        // Dramatic NASA side-raking sunlight: crisp lunar terminator + glowing crescent background Earth!
        self.sun.elevation = 0.30;
        self.sun.azimuth = 2.05;

        println!("  SPACE LUNAR VOXELIZER CONTROLS:");
        println!("     Tab / M           - INSTANTLY switch greedy mesher live");
        println!("     1 / 2 / 3 / 4     - Scene: Cratered Moon / Collision / Sandbox / Lunar Bombardment (1km Meteors!)");
        if self.model_custom_mesh.is_some() {
            println!("     8                 - Custom loaded .obj model");
        }
        println!("     LMB / RMB / R     - (Sandbox #3) Drag/Fling | (Bombard #4) LMB Shoot 1km Meteor, MMB/J Salvo, R Reset");
        println!("     O                 - Toggle GPU Multi-LOD Clipmap ON/OFF (compare FPS/quads live!)");
        println!("     T                 - Toggle Cinema Telephoto FOV (42 deg) vs Wide (75 deg)");
        println!("     X                 - Toggle Shape Deformation / Impact Physics ON/OFF");
        println!("     F                 - Toggle Docking Floor ON/OFF");
        println!("     + / -             - Scale planetary size (auto-expands sparse volume, no clipping!)");
        println!("     ] / [             - Scale base voxel resolution");
        println!("     K                 - Stop / Resume planetary rotation (keeps Sandbox physics/drag active)");
        println!("     P                 - Pause / Resume all motion & physics");
        println!("     C                 - Reset overview camera");
        println!("     V                 - Verify current greedy mesh exactness");
        println!("     6 / L             - Switch to Live Ocean Waves");
        println!("     F6 / F12 / F9     - Toggle AO / Shadows / Sun rotation");
        println!("     0                 - Exit Space Mode -> Normal 3D Viewer");
        println!("===============================================================");
    }

    fn rebuild_active_mesher(&mut self) {
        let pipeline = self.world_pipeline.as_ref().unwrap();
        let ctx = pipeline.mesher_context();
        let max_chunks = pipeline.max_chunks();
        let max_quads = pipeline.max_total_quads();
        self.active_mesher = None;
        let reg = &self.registry[self.active_mesher_idx];
        self.active_mesher = Some((reg.create)(&ctx, max_chunks, max_quads));
    }

    fn initialize_vulkan(&mut self, event_loop: &ActiveEventLoop, window: Arc<Window>) {
        let library = VulkanLibrary::new().expect("Failed to load Vulkan");
        let required_extensions = Surface::required_extensions(event_loop).unwrap();

        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                enabled_extensions: required_extensions,
                ..Default::default()
            },
        )
        .expect("Failed to create Vulkan instance");

        let surface = Surface::from_window(instance.clone(), window.clone()).unwrap();

        let device_extensions = DeviceExtensions {
            khr_swapchain: true,
            ..DeviceExtensions::empty()
        };

        let required_features = DeviceFeatures {
            multi_draw_indirect: true,
            shader_draw_parameters: true,
            ..DeviceFeatures::empty()
        };

        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter(|p| p.supported_features().contains(&required_features))
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .enumerate()
                    .position(|(i, q)| {
                        q.queue_flags
                            .intersects(QueueFlags::GRAPHICS | QueueFlags::COMPUTE)
                            && p.surface_support(i as u32, &surface).unwrap_or(false)
                    })
                    .map(|i| (p, i as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                _ => 2,
            })
            .expect("No suitable GPU found");

        println!(
            "GPU: {} ({:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type
        );

        let enabled_features = select_device_features(&physical_device, required_features);

        let (device, mut queues) = Device::new(
            physical_device.clone(),
            DeviceCreateInfo {
                enabled_extensions: device_extensions,
                enabled_features,
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .expect("Failed to create device");

        let queue = queues.next().unwrap();
        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));

        let surface_capabilities = physical_device
            .surface_capabilities(&surface, Default::default())
            .unwrap();

        let image_format = physical_device
            .surface_formats(&surface, Default::default())
            .unwrap()[0]
            .0;

        let window_size = window.inner_size();
        let present_mode = Self::choose_present_mode(&device, &surface, self.vsync);

        let (swapchain, images) = Swapchain::new(
            device.clone(),
            surface.clone(),
            SwapchainCreateInfo {
                min_image_count: surface_capabilities.min_image_count.max(2),
                image_format,
                image_extent: window_size.into(),
                image_usage: ImageUsage::COLOR_ATTACHMENT,
                present_mode,
                composite_alpha: surface_capabilities
                    .supported_composite_alpha
                    .into_iter()
                    .next()
                    .unwrap(),
                ..Default::default()
            },
        )
        .expect("Failed to create swapchain");

        let swapchain_images: Vec<_> = images
            .into_iter()
            .map(|image| ImageView::new_default(image).unwrap())
            .collect();

        let depth_buffer = ImageView::new_default(
            Image::new(
                memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [window_size.width, window_size.height, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();

        self.camera.aspect_ratio = window_size.width as f32 / window_size.height as f32;

        let renderer = ChunkRenderer::new(queue.clone(), memory_allocator.clone(), image_format);

        self.vulkan = Some(VulkanContext {
            device,
            queue,
            memory_allocator,
            surface,
            swapchain,
            swapchain_images,
            depth_buffer,
            renderer,
        });

        self.window = Some(window);

        let vulkan = self.vulkan.as_ref().unwrap();
        self.shadow_system = Some(ShadowMapSystem::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
        ));
    }

    fn compute_max_quads(chunk_count: usize) -> usize {
        if chunk_count <= 2048 {
            chunk_count * 8000
        } else if chunk_count <= 8192 {
            chunk_count * 4000
        } else {
            chunk_count * 3000
        }
    }

    fn generate_world(&mut self) {
        self.wait_gpu_idle();
        self.race_arena = None;
        self.live_mode = false;
        self.model_mode = false;
        self.animation_time = 0.0;

        let chunks_xz = self.render_distance_xz;
        let chunks_y = self.render_distance_y;
        let dims = WorldDimensions::new(chunks_xz, chunks_y, chunks_xz);
        let chunk_count = dims.total_chunks();

        println!(
            "\nGenerating world ({}x{}x{} = {} chunks) with mesher [{}]...",
            chunks_xz,
            chunks_y,
            chunks_xz,
            chunk_count,
            self.current_mesher_id()
        );

        let vulkan = self.vulkan.as_ref().unwrap();
        let max_chunks = ((chunk_count as f64 * 1.2) as usize).max(64);
        let max_quads = Self::compute_max_quads(max_chunks);

        self.active_mesher = None;
        self.world_buffers = None;
        self.world_pipeline = Some(WorldPipeline::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
            max_chunks,
            max_quads,
        ));

        self.rebuild_active_mesher();

        let pipeline = self.world_pipeline.as_ref().unwrap();
        let mesher = self.active_mesher.as_mut().unwrap();
        let (buffers, timings) =
            pipeline.generate_and_mesh(&dims, &self.gen_params, mesher.as_mut());

        let extra_vram = mesher.extra_vram_bytes();
        let mesher_name = mesher.info().name;

        self.bench.record_generation(
            mesher_name,
            timings.worldgen_time,
            timings.positions_time,
            timings.meshing_time,
            chunk_count,
            buffers.total_quads,
        );

        let vulkan = self.vulkan.as_ref().unwrap();
        let extent = vulkan.swapchain.image_extent();
        self.bench.record_buffer_sizes(
            max_chunks,
            max_quads,
            extra_vram,
            extent,
            vulkan.swapchain_images.len(),
        );
        self.bench.record_memory(
            chunk_count,
            buffers.total_quads,
            false,
            max_chunks,
            max_quads,
            extra_vram,
        );
        self.bench.query_vulkan_heaps(&vulkan.device);

        self.world_info = dims.to_gpu();
        self.world_buffers = Some(buffers);
        self.world_dims = Some(dims);
        self.title_dirty = true;

        self.bench.print_full_report();
    }

    fn switch_mesher(&mut self) {
        if self.registry.len() <= 1 {
            println!(
                "Only 1 mesher registered ({}). Add more in src/meshers/mod.rs.",
                self.current_mesher_id()
            );
            return;
        }
        self.wait_gpu_idle();
        let next_idx = (self.active_mesher_idx + 1) % self.registry.len();
        if self.model_mode {
            let next_id = self.registry[next_idx].info.id;
            let cur_chunks = self.model_rd_xz * self.model_rd_y * self.model_rd_xz;
            if next_id != "warp_greedy" && cur_chunks > 65_536 {
                println!(
                    "Keeping [warp_greedy (Sparse)] — dense mesher [{}] exceeds 65K chunks at current scale ({} chunks). Zoom out with `-` to compare.",
                    next_id, cur_chunks
                );
                return;
            }
            self.active_mesher_idx = next_idx;
            self.enter_model_mode(self.model_base_rd_xz, self.model_base_rd_y, self.model_preset);
            return;
        }
        self.active_mesher_idx = next_idx;
        self.rebuild_active_mesher();
        self.bench.reset_mesh_history();

        let (Some(pipeline), Some(dims), Some(mesher)) = (
            self.world_pipeline.as_ref(),
            self.world_dims.as_ref(),
            self.active_mesher.as_mut(),
        ) else {
            return;
        };

        let (buffers, mesh_time, raw_quads, overflow) =
            pipeline.mesh_gpu_buffer(dims, mesher.as_mut());

        let info = mesher.info();
        let chunk_count = dims.total_chunks();
        let cps = chunk_count as f64 / mesh_time.as_secs_f64().max(1e-9);
        self.bench
            .record_mesh_only(info.name, mesh_time, chunk_count, buffers.total_quads);

        println!(
            "\nSwitched mesher -> [{}] {} | {:.2}ms ({}, pure mesh only) | {} quads ({:.1}/ch){}",
            info.id,
            info.name,
            mesh_time.as_secs_f64() * 1000.0,
            BenchmarkSystem::format_chunks_per_sec(cps),
            buffers.total_quads,
            buffers.total_quads as f64 / chunk_count.max(1) as f64,
            if overflow {
                format!(" [OVERFLOW from {}]", raw_quads)
            } else {
                String::new()
            }
        );

        let extra_vram = mesher.extra_vram_bytes();
        self.bench.record_memory(
            chunk_count,
            buffers.total_quads,
            false,
            pipeline.max_chunks(),
            pipeline.max_total_quads(),
            extra_vram,
        );
        self.world_buffers = Some(buffers);
        self.title_dirty = true;
    }

    fn verify_current_mesh(&self) {
        if let (Some(sparse), Some(dims), Some(buffers)) = (
            self.sparse_voxel.as_ref(),
            self.world_dims.as_ref(),
            self.world_buffers.as_ref(),
        ) {
            if self.model_lod {
                println!(
                    "\nGPU Clipmap Multi-LOD is ON — press 'O' to switch to uniform LOD-0 before running exact dense CPU verification."
                );
                return;
            }
            if dims.total_chunks() > 65_536 {
                println!(
                    "\nSparse grid ({} virtual chunks) is too huge for CPU dense readback verification — zoom out with `-` (<= 65K chunks) to verify on CPU.",
                    dims.total_chunks()
                );
                return;
            }
            println!(
                "\nVerifying current SPARSE mesh [warp_greedy] ({} virtual ch, {} quads)...",
                dims.total_chunks(),
                buffers.total_quads
            );
            let (raw_chunks, quads) = sparse.readback_for_verification(dims, buffers.total_quads);
            let report = verifier::verify_quads(
                &raw_chunks,
                dims,
                &quads,
                buffers.total_quads,
                sparse.max_total_quads(),
            );
            let ratio = if buffers.total_quads > 0 {
                report.expected_unit_faces as f64 / buffers.total_quads as f64
            } else {
                0.0
            };
            println!(
                "   Status: {} | Expected unit faces: {} | Output quads: {} | Compression: {:.2}x",
                report.short_status(),
                report.expected_unit_faces,
                buffers.total_quads,
                ratio
            );
            if let Some(err) = &report.first_error {
                println!("   First error: {}", err);
            }
            return;
        }

        let (Some(pipeline), Some(dims), Some(buffers)) = (
            self.world_pipeline.as_ref(),
            self.world_dims.as_ref(),
            self.world_buffers.as_ref(),
        ) else {
            return;
        };

        println!(
            "\nVerifying current mesh [{}] ({} chunks, {} quads)...",
            self.current_mesher_id(),
            dims.total_chunks(),
            buffers.total_quads
        );
        let raw_chunks = pipeline.readback_raw_chunks(dims);
        let quads = pipeline.readback_quads(buffers.total_quads);
        let report = verifier::verify_quads(
            &raw_chunks,
            dims,
            &quads,
            buffers.total_quads,
            pipeline.max_total_quads(),
        );
        let ratio = if buffers.total_quads > 0 {
            report.expected_unit_faces as f64 / buffers.total_quads as f64
        } else {
            0.0
        };
        println!(
            "   Status: {} | Expected unit faces: {} | Output quads: {} | Compression: {:.2}x",
            report.short_status(),
            report.expected_unit_faces,
            buffers.total_quads,
            ratio
        );
        if let Some(err) = &report.first_error {
            println!("   First error: {}", err);
        }
    }

    fn handle_keyboard(&mut self, key: KeyCode, pressed: bool) {
        match key {
            KeyCode::KeyW => {
                self.camera.move_forward = pressed;
                return;
            }
            KeyCode::KeyS => {
                self.camera.move_backward = pressed;
                return;
            }
            KeyCode::KeyA => {
                self.camera.move_left = pressed;
                return;
            }
            KeyCode::KeyD => {
                self.camera.move_right = pressed;
                return;
            }
            KeyCode::Space => {
                self.camera.move_up = pressed;
                return;
            }
            KeyCode::ShiftLeft => {
                self.camera.move_down = pressed;
                return;
            }
            KeyCode::KeyQ if pressed => {
                self.camera.speed = (self.camera.speed * 0.5).max(0.25);
                println!("Speed: {:.2} vox/s", self.camera.speed);
                return;
            }
            KeyCode::KeyE if pressed => {
                self.camera.speed = (self.camera.speed * 2.0).min(1.0e13);
                println!("Speed: {} vox/s", BenchmarkSystem::format_voxel_count_f64(self.camera.speed as f64));
                return;
            }
            KeyCode::Escape if pressed => {
                if let Some(window) = &self.window {
                    self.cursor_captured = false;
                    window.set_cursor_visible(true);
                    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                }
                return;
            }
            KeyCode::KeyU if pressed => {
                self.vsync = !self.vsync;
                self.recreate_swapchain = true;
                println!(
                    "VSync: {}",
                    if self.vsync {
                        "ON (Fifo)"
                    } else {
                        "OFF (Unlocked Immediate/Mailbox)"
                    }
                );
                return;
            }
            _ => {}
        }

        if !pressed {
            return;
        }

        // Race-mode specific controls
        if self.race_arena.is_some() {
            match key {
                KeyCode::KeyC => {
                    if let Some(race) = &self.race_arena {
                        race.apply_overview_camera(&mut self.camera);
                    }
                }
                KeyCode::KeyR => {
                    self.wait_gpu_idle();
                    if let Some(race) = &mut self.race_arena {
                        race.calibrate_and_restart();
                    }
                }
                KeyCode::KeyP => {
                    if let Some(race) = &mut self.race_arena {
                        race.toggle_pause();
                    }
                }
                KeyCode::ArrowUp => {
                    if let Some(race) = &mut self.race_arena {
                        race.adjust_speed(2.0);
                    }
                }
                KeyCode::ArrowDown => {
                    if let Some(race) = &mut self.race_arena {
                        race.adjust_speed(0.5);
                    }
                }
                KeyCode::Digit1 => self.enter_race_mode(RaceScenario::TerrainMedium),
                KeyCode::Digit2 => self.enter_race_mode(RaceScenario::TerrainLarge),
                KeyCode::Digit3 => self.enter_race_mode(RaceScenario::CavesDense),
                KeyCode::Digit4 => self.enter_race_mode(RaceScenario::FlatBest),
                KeyCode::Digit6 => {
                    self.enter_live_mode(self.live_rd_xz, self.live_rd_y, self.live_pattern)
                }
                KeyCode::Digit7 => {
                    self.enter_model_mode(
                        self.model_base_rd_xz,
                        self.model_base_rd_y,
                        self.model_preset,
                    )
                }
                KeyCode::F6 => {
                    self.ao_enabled = !self.ao_enabled;
                    println!("AO: {}", if self.ao_enabled { "ON" } else { "OFF" });
                }
                KeyCode::Digit0 | KeyCode::KeyG => {
                    println!("Exiting Race Mode -> Normal 3D Viewer");
                    self.camera.set_position(Vec3::new(32.0, 50.0, 32.0));
                    self.camera.speed = 50.0;
                    self.sun.paused = false;
                    self.generate_world();
                }
                _ => {}
            }
            return;
        }

        // Unthrottled 1-Billion-Voxel Live Mega-World controls
        if self.live_mode {
            match key {
                KeyCode::KeyM | KeyCode::Tab => self.switch_mesher(),
                KeyCode::KeyV => self.verify_current_mesh(),
                KeyCode::KeyB => self.bench.print_full_report(),
                KeyCode::KeyC => self.apply_live_overview_camera(),
                KeyCode::KeyP => {
                    self.live_paused = !self.live_paused;
                    println!(
                        "Live animation {}",
                        if self.live_paused {
                            "PAUSED"
                        } else {
                            "RUNNING"
                        }
                    );
                }
                KeyCode::Equal => {
                    let next = (self.live_rd_xz + 16).min(256);
                    self.enter_live_mode(next, self.live_rd_y, self.live_pattern);
                }
                KeyCode::Minus => {
                    let next = self.live_rd_xz.saturating_sub(16).max(32);
                    self.enter_live_mode(next, self.live_rd_y, self.live_pattern);
                }
                KeyCode::Digit5 => self.enter_race_mode(self.race_scenario),
                KeyCode::Digit7 => {
                    self.enter_model_mode(
                        self.model_base_rd_xz,
                        self.model_base_rd_y,
                        self.model_preset,
                    )
                }
                KeyCode::F6 => {
                    self.ao_enabled = !self.ao_enabled;
                    self.world_info.ao_enabled = self.compute_ao_flags();
                    println!("AO: {}", if self.ao_enabled { "ON" } else { "OFF" });
                }
                KeyCode::F12 => {
                    self.shadows_enabled = !self.shadows_enabled;
                    println!(
                        "Shadows: {}",
                        if self.shadows_enabled { "ON" } else { "OFF" }
                    );
                }
                KeyCode::F9 => {
                    self.sun.paused = !self.sun.paused;
                    println!("Sun {}", if self.sun.paused { "PAUSED" } else { "MOVING" });
                }
                KeyCode::Digit0 => {
                    println!("Exiting Live Mega-World -> Normal 3D Viewer");
                    self.live_mode = false;
                    self.vsync = true;
                    self.recreate_swapchain = true;
                    self.shadows_enabled = true;
                    self.ao_enabled = true;
                    self.camera.set_position(Vec3::new(32.0, 50.0, 32.0));
                    self.camera.speed = 50.0;
                    self.sun.paused = false;
                    self.generate_world();
                }
                _ => {}
            }
            return;
        }

        // Live 3D Polygonal Model Voxelizer controls
        if self.model_mode {
            match key {
                KeyCode::KeyM | KeyCode::Tab => self.switch_mesher(),
                KeyCode::KeyV => self.verify_current_mesh(),
                KeyCode::KeyB => self.bench.print_full_report(),
                KeyCode::KeyC => self.apply_model_overview_camera(),
                KeyCode::KeyT => {
                    self.model_telephoto = !self.model_telephoto;
                    self.camera.fov = if self.model_telephoto {
                        42.0_f32.to_radians()
                    } else {
                        75.0_f32.to_radians()
                    };
                    self.apply_model_overview_camera();
                    println!(
                        "Camera lens: {}",
                        if self.model_telephoto {
                            "Cinema Telephoto (42 deg FOV — planetary scale)"
                        } else {
                            "Wide (75 deg FOV)"
                        }
                    );
                }
                KeyCode::KeyK => {
                    self.model_spin_enabled = !self.model_spin_enabled;
                    self.moon_sandbox.spin_enabled = self.model_spin_enabled;
                    self.moon_bombard.spin_enabled = self.model_spin_enabled;
                    self.title_dirty = true;
                    println!(
                        "Planetary rotation: {}",
                        if self.model_spin_enabled {
                            "ON"
                        } else {
                            "STOPPED"
                        }
                    );
                }
                KeyCode::KeyP => {
                    self.model_paused = !self.model_paused;
                    self.title_dirty = true;
                    println!(
                        "Model animation {}",
                        if self.model_paused {
                            "PAUSED"
                        } else {
                            "RUNNING"
                        }
                    );
                }
                KeyCode::KeyX => {
                    self.model_deform = !self.model_deform;
                    self.title_dirty = true;
                    println!(
                        "Model shape deformation: {}",
                        if self.model_deform { "ON" } else { "OFF (Rigid)" }
                    );
                }
                KeyCode::KeyO => {
                    let (_, scale_vox_d) = self.active_model_center_and_scale_d();
                    if self.model_lod {
                        let (req_xz, req_y) = MeshVoxelizerAnimation::required_chunks_for_radius(
                            scale_vox_d.min(1.0e9) as f32,
                            self.model_base_rd_xz,
                            self.model_base_rd_y,
                        );
                        let req_chunks = req_xz.saturating_mul(req_y).saturating_mul(req_xz);
                        if scale_vox_d > 1.0e8 || req_chunks > MAX_SPARSE_VIRTUAL_CHUNKS {
                            println!(
                                "Cannot disable Floating-Origin GPU Clipmap LOD at {}x (exceeds 33.5M single-LOD cap) — zoom out with '-' first!",
                                BenchmarkSystem::format_voxel_count_f64(self.model_scale),
                            );
                            return;
                        }
                        self.model_lod = false;
                        self.last_floating_origin_d = DVec3::ZERO;
                        self.last_base_lod = 0;
                        let new_center_d = DVec3::new(
                            (req_xz * 16) as f64,
                            (req_y * 16) as f64,
                            (req_xz * 16) as f64,
                        );
                        self.camera.translate_d(new_center_d);
                        if req_xz != self.model_rd_xz || req_y != self.model_rd_y {
                            self.model_rd_xz = req_xz;
                            self.model_rd_y = req_y;
                            let dims = WorldDimensions::new(req_xz, req_y, req_xz);
                            self.world_dims = Some(dims);
                            self.world_info = dims.to_gpu();
                        }
                    } else {
                        let old_center_d = DVec3::new(
                            (self.model_rd_xz * 16) as f64,
                            (self.model_rd_y * 16) as f64,
                            (self.model_rd_xz * 16) as f64,
                        );
                        self.model_lod = true;
                        self.camera.translate_d(-old_center_d);
                    }
                    self.world_info.ao_enabled = self.compute_ao_flags();
                    self.bench.reset_mesh_history();
                    self.title_dirty = true;
                    println!(
                        "GPU Multi-LOD Clipmap: {}",
                        if self.model_lod { "ON (Floating-Origin 16 sliding levels)" } else { "OFF (uniform LOD 0)" }
                    );
                }
                KeyCode::KeyF => {
                    self.model_floor = !self.model_floor;
                    self.title_dirty = true;
                    println!(
                        "Studio floor: {}",
                        if self.model_floor { "ON" } else { "OFF" }
                    );
                }
                KeyCode::Digit1 => self.switch_model_preset(PolyModelPreset::CrateredMoon),
                KeyCode::Digit2 => self.switch_model_preset(PolyModelPreset::MoonCollision),
                KeyCode::Digit3 => self.switch_model_preset(PolyModelPreset::MoonSandbox),
                KeyCode::Digit4 => self.switch_model_preset(PolyModelPreset::LunarBombardment),
                KeyCode::Digit8 => {
                    if self.model_custom_mesh.is_some() {
                        self.switch_model_preset(PolyModelPreset::CustomObj);
                    }
                }
                KeyCode::KeyJ => {
                    if self.is_moon_bombardment() {
                        self.fire_bombard_meteor(5);
                    }
                }
                KeyCode::KeyR => {
                    if self.is_moon_sandbox() {
                        self.moon_sandbox.reset();
                        self.title_dirty = true;
                        println!("Moon Sandbox RESET — grab & fling either moon with LMB!");
                    } else if self.is_moon_bombardment() {
                        self.moon_bombard.reset();
                        self.title_dirty = true;
                        println!("Lunar Bombardment RESET — LMB to shoot 1 km meteorites, J/MMB for 5-meteor salvo!");
                    }
                }
                KeyCode::Digit5 | KeyCode::Digit9 => self.enter_race_mode(self.race_scenario),
                KeyCode::Digit6 | KeyCode::KeyL => {
                    self.enter_live_mode(self.live_rd_xz, self.live_rd_y, self.live_pattern)
                }
                KeyCode::Equal | KeyCode::NumpadAdd => {
                    self.apply_model_scale(self.model_scale * 1.18);
                }
                KeyCode::Minus | KeyCode::NumpadSubtract => {
                    self.apply_model_scale(self.model_scale / 1.18);
                }
                KeyCode::BracketRight => {
                    let next_xz = (self.model_base_rd_xz + 2).min(48);
                    let next_y = ((next_xz * 3) / 4).clamp(3, 36);
                    self.enter_model_mode(next_xz, next_y, self.model_preset);
                }
                KeyCode::BracketLeft => {
                    let next_xz = self.model_base_rd_xz.saturating_sub(2).max(4);
                    let next_y = ((next_xz * 3) / 4).clamp(3, 36);
                    self.enter_model_mode(next_xz, next_y, self.model_preset);
                }
                KeyCode::F6 => {
                    self.ao_enabled = !self.ao_enabled;
                    self.world_info.ao_enabled = self.compute_ao_flags();
                    println!("AO: {}", if self.ao_enabled { "ON" } else { "OFF" });
                }
                KeyCode::F12 => {
                    self.shadows_enabled = !self.shadows_enabled;
                    println!(
                        "Shadows: {}",
                        if self.shadows_enabled { "ON" } else { "OFF" }
                    );
                }
                KeyCode::F9 => {
                    self.sun.paused = !self.sun.paused;
                    println!("Sun {}", if self.sun.paused { "PAUSED" } else { "MOVING" });
                }
                KeyCode::Digit0 => {
                    println!("Exiting 3D Model Voxelizer -> Normal 3D Viewer");
                    self.model_mode = false;
                    self.sparse_voxel = None;
                    self.camera.fov = std::f32::consts::FRAC_PI_2;
                    self.camera.near = 0.1;
                    self.camera.far = 10000.0;
                    self.camera.set_position(Vec3::new(32.0, 50.0, 32.0));
                    self.camera.speed = 50.0;
                    self.sun.paused = false;
                    self.generate_world();
                }
                _ => {}
            }
            return;
        }

        // Normal 3D viewer controls
        match key {
            KeyCode::KeyM | KeyCode::Tab => self.switch_mesher(),
            KeyCode::KeyV => self.verify_current_mesh(),

            KeyCode::KeyR => {
                self.wait_gpu_idle();
                if let (Some(pipeline), Some(dims), Some(mesher)) = (
                    self.world_pipeline.as_ref(),
                    self.world_dims.as_ref(),
                    self.active_mesher.as_mut(),
                ) {
                    let (buffers, t, _, _) = pipeline.mesh_gpu_buffer(dims, mesher.as_mut());
                    let chunk_count = dims.total_chunks();
                    let cps = chunk_count as f64 / t.as_secs_f64().max(1e-9);
                    self.bench.record_mesh_only(
                        mesher.info().name,
                        t,
                        chunk_count,
                        buffers.total_quads,
                    );
                    println!(
                        "Remeshed [{}]: {:.2}ms ({}, pure mesh only) | {} quads",
                        mesher.info().id,
                        t.as_secs_f64() * 1000.0,
                        BenchmarkSystem::format_chunks_per_sec(cps),
                        buffers.total_quads
                    );
                    self.world_buffers = Some(buffers);
                }
            }

            KeyCode::KeyG => self.generate_world(),
            KeyCode::KeyB => self.bench.print_full_report(),

            KeyCode::Equal => {
                self.render_distance_xz += 2;
                println!(
                    "RD: {}x{}x{} - press G",
                    self.render_distance_xz, self.render_distance_y, self.render_distance_xz
                );
            }
            KeyCode::Minus => {
                self.render_distance_xz = self.render_distance_xz.saturating_sub(2).max(1);
                println!(
                    "RD: {}x{}x{} - press G",
                    self.render_distance_xz, self.render_distance_y, self.render_distance_xz
                );
            }
            KeyCode::BracketRight => {
                self.render_distance_y += 1;
                println!("Height: {} - press G", self.render_distance_y);
            }
            KeyCode::BracketLeft => {
                self.render_distance_y = self.render_distance_y.saturating_sub(1).max(1);
                println!("Height: {} - press G", self.render_distance_y);
            }

            KeyCode::Digit5 => {
                self.enter_race_mode(self.race_scenario);
            }
            KeyCode::Digit6 => {
                self.enter_live_mode(self.live_rd_xz, self.live_rd_y, self.live_pattern);
            }
            KeyCode::Digit7 => {
                self.enter_model_mode(
                    self.model_base_rd_xz,
                    self.model_base_rd_y,
                    self.model_preset,
                );
            }

            KeyCode::F1 => {
                self.gen_params.seed = self.gen_params.seed.wrapping_add(1);
                println!("Seed: {} — press G to regen", self.gen_params.seed);
            }
            KeyCode::F2 => {
                self.gen_params.cave_threshold = (self.gen_params.cave_threshold + 0.02).min(0.8);
                println!("Caves: {:.2}", self.gen_params.cave_threshold);
            }
            KeyCode::F3 => {
                self.gen_params.cave_threshold = (self.gen_params.cave_threshold - 0.02).max(0.0);
                println!("Caves: {:.2}", self.gen_params.cave_threshold);
            }
            KeyCode::F4 => {
                self.gen_params.surface_amplitude += 5.0;
                println!("Amplitude: {:.0}", self.gen_params.surface_amplitude);
            }
            KeyCode::F5 => {
                self.gen_params.surface_amplitude =
                    (self.gen_params.surface_amplitude - 5.0).max(5.0);
                println!("Amplitude: {:.0}", self.gen_params.surface_amplitude);
            }
            KeyCode::F6 => {
                self.ao_enabled = !self.ao_enabled;
                self.world_info.ao_enabled = if self.ao_enabled { 1 } else { 0 };
                println!("AO: {}", if self.ao_enabled { "ON" } else { "OFF" });
            }
            KeyCode::F7 => {
                self.sun.speed_multiplier *= 2.0;
                println!(
                    "Sun speed: {:.2}x (elevation: {:.0} deg)",
                    self.sun.speed_multiplier,
                    self.sun.elevation.to_degrees()
                );
            }
            KeyCode::F8 => {
                self.sun.speed_multiplier = (self.sun.speed_multiplier * 0.5).max(0.0);
                println!("Sun speed: {:.2}x", self.sun.speed_multiplier);
            }
            KeyCode::F9 => {
                self.sun.paused = !self.sun.paused;
                println!("Sun {}", if self.sun.paused { "PAUSED" } else { "MOVING" });
            }
            KeyCode::F10 => {
                self.sun.elevation =
                    (self.sun.elevation + 0.1).min(std::f32::consts::FRAC_PI_2 - 0.01);
                println!("Elevation: {:.0} deg", self.sun.elevation.to_degrees());
            }
            KeyCode::F11 => {
                self.sun.elevation = (self.sun.elevation - 0.1).max(0.05);
                println!("Elevation: {:.0} deg", self.sun.elevation.to_degrees());
            }
            KeyCode::F12 => {
                self.shadows_enabled = !self.shadows_enabled;
                println!(
                    "Shadows: {}",
                    if self.shadows_enabled { "ON" } else { "OFF" }
                );
            }

            _ => {}
        }
    }

    fn is_moon_sandbox(&self) -> bool {
        self.model_mode && self.model_preset == PolyModelPreset::MoonSandbox
    }

    fn is_moon_bombardment(&self) -> bool {
        self.model_mode && self.model_preset == PolyModelPreset::LunarBombardment
    }

    fn fire_bombard_meteor(&mut self, count: usize) {
        let ray_dir = if self.cursor_captured || self.rmb_looking {
            Some(self.camera.forward())
        } else {
            self.cursor_world_ray().map(|(_, rd)| rd)
        };
        if let Some(rd) = ray_dir {
            let (center_d, scale_vox_d) = self.active_model_center_and_scale_d();
            let fwd = self.camera.forward();
            let right = self.camera.right();
            let up = right.cross(fwd).normalize();
            let (shape_name, diam_vox) = self.moon_bombard.fire_meteorites_d(
                self.camera.position_d,
                rd,
                right,
                up,
                center_d,
                scale_vox_d,
                count,
            );
            self.title_dirty = true;
            if count > 1 {
                println!(
                    "Fired {}-meteorite salvo (~{:.2} km diameter, mixed shapes!)",
                    count,
                    diam_vox / 1000.0
                );
            } else {
                println!(
                    "Fired 1 km meteorite: {} (Ø{:.0} vox = {:.2} km)",
                    shape_name,
                    diam_vox,
                    diam_vox / 1000.0
                );
            }
        }
    }

    fn cursor_world_ray(&self) -> Option<(Vec3, Vec3)> {
        let window = self.window.as_ref()?;
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return None;
        }
        let ndc_x = (self.cursor_pos.0 as f32 / size.width as f32) * 2.0 - 1.0;
        let ndc_y = (self.cursor_pos.1 as f32 / size.height as f32) * 2.0 - 1.0;
        let tan_half_fov = (self.camera.fov * 0.5).tan();
        let fwd = self.camera.forward();
        let right = self.camera.right();
        let up = right.cross(fwd).normalize();
        let dir = (fwd
            + right * (ndc_x * tan_half_fov * self.camera.aspect_ratio)
            - up * (ndc_y * tan_half_fov))
            .normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        Some((self.camera.position, dir))
    }

    fn capture_cursor(&mut self) {
        if let Some(window) = &self.window {
            self.cursor_captured = true;
            window.set_cursor_visible(false);
            let _ = window
                .set_cursor_grab(winit::window::CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(winit::window::CursorGrabMode::Confined));
        }
    }

    fn release_cursor(&mut self) {
        self.cursor_captured = false;
        if let Some(window) = &self.window {
            window.set_cursor_visible(true);
            let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
        }
    }

    fn recreate_swapchain(&mut self) {
        self.wait_gpu_idle();
        let vulkan = self.vulkan.as_mut().unwrap();
        let window = self.window.as_ref().unwrap();
        let window_size = window.inner_size();

        if window_size.width == 0 || window_size.height == 0 {
            return;
        }

        let present_mode = Self::choose_present_mode(&vulkan.device, &vulkan.surface, self.vsync);

        let (new_swapchain, new_images) = vulkan
            .swapchain
            .recreate(SwapchainCreateInfo {
                image_extent: window_size.into(),
                present_mode,
                ..vulkan.swapchain.create_info()
            })
            .expect("Failed to recreate swapchain");

        vulkan.swapchain = new_swapchain;
        vulkan.swapchain_images = new_images
            .into_iter()
            .map(|image| ImageView::new_default(image).unwrap())
            .collect();

        vulkan.depth_buffer = ImageView::new_default(
            Image::new(
                vulkan.memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D32_SFLOAT,
                    extent: [window_size.width, window_size.height, 1],
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();

        self.camera.aspect_ratio = window_size.width as f32 / window_size.height as f32;
        self.recreate_swapchain = false;
    }

    fn render_race(&mut self) {
        if self.recreate_swapchain {
            self.recreate_swapchain();
            return;
        }

        let vulkan = match &mut self.vulkan {
            Some(v) => v,
            None => return,
        };
        let race = match &self.race_arena {
            Some(r) => r,
            None => return,
        };
        let shadow_system = match &self.shadow_system {
            Some(s) => s,
            None => return,
        };

        if let Some(mut future) = self.previous_frame_end.take() {
            future.cleanup_finished();
        }

        let (image_index, suboptimal, acquire_future) =
            match swapchain::acquire_next_image(vulkan.swapchain.clone(), None) {
                Ok(r) => r,
                Err(Validated::Error(VulkanError::OutOfDate)) => {
                    self.recreate_swapchain = true;
                    return;
                }
                Err(e) => panic!("Failed to acquire next image: {e}"),
            };

        if suboptimal {
            self.recreate_swapchain = true;
        }

        let mut sun_data = self.sun.gpu_data(
            self.camera.position,
            self.camera.forward(),
            self.camera.aspect_ratio,
        );
        sun_data.shadow_strength = 0.0;

        let batches = race.build_render_batches(&self.camera, self.ao_enabled);

        let after_render = vulkan.renderer.render_batches(
            acquire_future.boxed(),
            vulkan.swapchain_images[image_index as usize].clone(),
            vulkan.depth_buffer.clone(),
            &batches,
            &sun_data,
            shadow_system,
        );

        let present_future = after_render
            .then_swapchain_present(
                vulkan.queue.clone(),
                SwapchainPresentInfo::swapchain_image_index(vulkan.swapchain.clone(), image_index),
            )
            .then_signal_fence_and_flush();

        match present_future {
            Ok(future) => {
                self.previous_frame_end = Some(future.boxed());
            }
            Err(Validated::Error(VulkanError::OutOfDate)) => {
                self.recreate_swapchain = true;
                self.previous_frame_end = Some(sync::now(vulkan.device.clone()).boxed());
            }
            Err(e) => {
                println!("Present error: {e}");
                self.previous_frame_end = Some(sync::now(vulkan.device.clone()).boxed());
            }
        }

        if let Some(window) = &self.window {
            let title = race.title_string(self.bench.current_fps());
            window.set_title(&title);
        }
    }

    fn render(&mut self) {
        if self.race_arena.is_some() {
            self.render_race();
            return;
        }

        if self.recreate_swapchain {
            self.recreate_swapchain();
            return;
        }

        let is_floating_lod = self.is_floating_lod_active();
        let (model_center_d, model_scale_vox_d) = self.active_model_center_and_scale_d();
        let orig_d = if is_floating_lod {
            self.last_floating_origin_d
        } else {
            DVec3::ZERO
        };
        let model_surf_dist_d = if self.model_mode {
            let d = self.compute_model_surf_dist_d(model_center_d, model_scale_vox_d, orig_d);
            // Reversed-Z Infinite Far (`D32_SFLOAT`): uniform precision from 0.15m to 10^15m!
            // Keep `near` tiny so it NEVER clips terrain even when CPU/GPU heightfields differ slightly at multi-Tv scale!
            self.camera.near = (d * 1.0e-5).clamp(0.15, 1.0e6) as f32;
            self.camera.far = f32::INFINITY;
            d
        } else {
            1000.0_f64
        };

        let vulkan = match &mut self.vulkan {
            Some(v) => v,
            None => return,
        };

        let world_buffers = match &self.world_buffers {
            Some(b) => b,
            None => return,
        };

        let shadow_system = match &mut self.shadow_system {
            Some(s) => s,
            None => return,
        };

        self.bench.begin_phase();
        if let Some(mut future) = self.previous_frame_end.take() {
            future.cleanup_finished();
        }

        let (image_index, suboptimal, acquire_future) =
            match swapchain::acquire_next_image(vulkan.swapchain.clone(), None) {
                Ok(r) => r,
                Err(Validated::Error(VulkanError::OutOfDate)) => {
                    self.recreate_swapchain = true;
                    return;
                }
                Err(e) => panic!("Failed to acquire next image: {e}"),
            };
        self.bench.end_phase_gpu_wait();

        if suboptimal {
            self.recreate_swapchain = true;
        }

        let (mut sun_data, active_cascades) = if self.model_mode {
            let (center_d, scale_vox_d) = (model_center_d, model_scale_vox_d);
            let planet_r_d = scale_vox_d
                * match self.model_preset {
                    PolyModelPreset::CrateredMoon | PolyModelPreset::LunarBombardment => 1.05,
                    _ => 1.35,
                };
            if is_floating_lod {
                self.sun.gpu_data_model_csm(
                    self.camera.position_d,
                    self.camera.forward(),
                    self.camera.fov,
                    self.camera.aspect_ratio,
                    orig_d,
                    center_d,
                    planet_r_d,
                    model_surf_dist_d,
                )
            } else {
                let center_rel = (center_d - orig_d).as_vec3();
                let grid_r = self
                    .world_dims
                    .as_ref()
                    .map(|d| (d.size_x.max(d.size_y).max(d.size_z) * 16) as f64)
                    .unwrap_or(0.0);
                let scene_r = planet_r_d.max(grid_r) as f32;
                (self.sun.gpu_data_model(center_rel, scene_r), 1)
            }
        } else {
            (
                self.sun.gpu_data(
                    self.camera.position,
                    self.camera.forward(),
                    self.camera.aspect_ratio,
                ),
                3,
            )
        };
        if !self.shadows_enabled {
            sun_data.shadow_strength = 0.0;
        }

        let (palette_id, impact_heat, impact_dt, tint_color) = if self.live_mode {
            (self.live_pattern.palette_id(), 0.0, 0.0, [0.85, 0.85, 0.85, 0.0])
        } else if self.model_mode {
            let (center_d, scale_vox_d) = (model_center_d, model_scale_vox_d);
            let center_rel = (center_d - orig_d).as_vec3();
            let scale_vox = scale_vox_d as f32;
            match self.model_preset {
                PolyModelPreset::CrateredMoon => {
                    sun_data.sun_color =
                        [center_rel.x, center_rel.y, center_rel.z, scale_vox * 0.88];
                    (5.0, 0.0, 0.0, [0.85, 0.85, 0.85, 0.0])
                }
                PolyModelPreset::MoonCollision => {
                    // Synced to 20s heavy planetary cycle in compute_voxelize.glsl (IMPACT_T = 3.20)
                    let t_sim = self.animation_time.rem_euclid(20.0);
                    let dt = (t_sim - 3.16).max(0.0);
                    let heat = if self.model_deform && t_sim >= 3.16 {
                        let flash = (dt / 0.25).clamp(0.0, 1.0);
                        let cool = (-dt * 0.14).exp();
                        let end_fade = 1.0 - ((t_sim - 19.0) / 0.95).clamp(0.0, 1.0);
                        flash * cool * end_fade
                    } else {
                        0.0
                    };
                    let (imp_pos, moon_a_pos, moon_b_pos, moon_b_r, s_vox) =
                        match &self.mesh_voxelizer {
                            Some(vox) => vox.collision_impact_world_pos_rel(
                                self.animation_time,
                                center_d,
                                orig_d,
                                scale_vox_d,
                            ),
                            None => (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 12.8, scale_vox),
                        };
                    sun_data.sun_color =
                        [moon_a_pos.x, moon_a_pos.y, moon_a_pos.z, s_vox * 0.34];
                    sun_data.extra_body =
                        [moon_b_pos.x, moon_b_pos.y, moon_b_pos.z, moon_b_r];
                    (
                        6.0,
                        heat,
                        dt,
                        [imp_pos.x, imp_pos.y, imp_pos.z, s_vox],
                    )
                }
                PolyModelPreset::MoonSandbox => {
                    let (imp_pos, moon_a_pos, moon_b_pos, moon_b_r, heat, dt, cum_wave) =
                        self.moon_sandbox
                            .world_render_params_rel(center_d, orig_d, scale_vox_d);
                    let heat = if self.model_deform { heat } else { 0.0 };
                    sun_data.sun_direction[3] = cum_wave;
                    sun_data.sun_color =
                        [moon_a_pos.x, moon_a_pos.y, moon_a_pos.z, scale_vox * 0.34];
                    sun_data.extra_body =
                        [moon_b_pos.x, moon_b_pos.y, moon_b_pos.z, moon_b_r];
                    (
                        6.0,
                        heat,
                        dt,
                        [imp_pos.x, imp_pos.y, imp_pos.z, scale_vox],
                    )
                }
                PolyModelPreset::LunarBombardment => {
                    let (c_pos_r, c_heats, latest_pos, latest_r, latest_heat, latest_dt) =
                        self.moon_bombard
                            .render_glow_params_rel(center_d, orig_d, scale_vox_d);
                    sun_data.sun_color = [
                        center_rel.x,
                        center_rel.y,
                        center_rel.z,
                        (scale_vox_d * MeteorBombardState::MOON_BASE_R as f64) as f32,
                    ];
                    sun_data.craters_pos_r = c_pos_r;
                    sun_data.craters_heat = c_heats;
                    (
                        7.0,
                        latest_heat,
                        latest_dt,
                        [latest_pos.x, latest_pos.y, latest_pos.z, latest_r * 2.2],
                    )
                }
                PolyModelPreset::CustomObj => (4.0, 0.0, 0.0, [0.85, 0.85, 0.85, 0.0]),
            }
        } else {
            (0.0, 0.0, 0.0, [0.85, 0.85, 0.85, 0.0])
        };

        let (camera_pos, camera_pos_lo) = self.camera.pos_rel_hi_lo(orig_d);
        let mvp_data = vs::MVP_Data {
            model: self.camera.model_matrix().to_cols_array_2d(),
            view: self.camera.view_matrix_rel(orig_d).to_cols_array_2d(),
            projection: self.camera.projection_matrix().to_cols_array_2d(),
            camera_pos,
            tint_color,
            clip_params: [-1.0, impact_heat, impact_dt, palette_id],
            camera_pos_lo,
        };

        self.bench.begin_phase();
        let mdi_ref = if self.model_mode {
            self.last_mdi.as_ref()
        } else {
            None
        };
        let shadow_future: Box<dyn GpuFuture> = if self.shadows_enabled {
            shadow_system.render_shadow_map_with_mdi(
                sync::now(vulkan.device.clone()).boxed(),
                world_buffers,
                &sun_data,
                vulkan.renderer.static_buffers.vertex_buffer.clone(),
                vulkan.renderer.static_buffers.index_buffer.clone(),
                active_cascades,
                mdi_ref,
            )
        } else {
            sync::now(vulkan.device.clone()).boxed()
        };
        self.bench.end_phase_shadow();

        self.bench.begin_phase();
        let future = shadow_future.join(acquire_future).boxed();

        let after_render = vulkan.renderer.render_with_mdi(
            future,
            vulkan.swapchain_images[image_index as usize].clone(),
            vulkan.depth_buffer.clone(),
            mvp_data,
            world_buffers,
            &self.world_info,
            &sun_data,
            shadow_system,
            mdi_ref,
            orig_d,
        );
        self.bench.end_phase_render();

        self.bench.begin_phase();
        let present_future = after_render
            .then_swapchain_present(
                vulkan.queue.clone(),
                SwapchainPresentInfo::swapchain_image_index(vulkan.swapchain.clone(), image_index),
            )
            .then_signal_fence_and_flush();

        match present_future {
            Ok(future) => {
                self.previous_frame_end = Some(future.boxed());
            }
            Err(Validated::Error(VulkanError::OutOfDate)) => {
                self.recreate_swapchain = true;
                self.previous_frame_end = Some(sync::now(vulkan.device.clone()).boxed());
            }
            Err(e) => {
                println!("Present error: {e}");
                self.previous_frame_end = Some(sync::now(vulkan.device.clone()).boxed());
            }
        }
        self.bench.end_phase_present();

        if self.title_dirty || self.last_title_update.elapsed() >= Duration::from_millis(500) {
            if !self.is_sparse_model_active() {
                if let (Some(pipeline), Some(dims)) = (&self.world_pipeline, &self.world_dims) {
                    let (vox, act) = pipeline.count_scene_stats(dims);
                    self.cached_solid_voxels = vox;
                    self.cached_active_chunks = act;
                }
            }
            self.last_title_update = Instant::now();
            self.title_dirty = false;

            if let (Some(dims), Some(window), Some(wb)) =
                (&self.world_dims, &self.window, &self.world_buffers)
            {
                let vox_str = BenchmarkSystem::format_voxel_count(self.cached_solid_voxels);
                let act_ch = self.cached_active_chunks as usize;
                let tot_ch = dims.total_chunks();
                let act_ch_str = BenchmarkSystem::format_voxel_count(act_ch as u64);
                let tot_ch_str = BenchmarkSystem::format_voxel_count(tot_ch as u64);
                let quads_str = BenchmarkSystem::format_voxel_count(wb.total_quads as u64);
                let title = if self.live_mode {
                    let mesh_str = if let Some((ms, cps, _, _)) = self.bench.pure_mesh_stats() {
                        format!(
                            "Mesh:{:.2}ms ({})",
                            ms,
                            BenchmarkSystem::format_chunks_per_sec(cps)
                        )
                    } else {
                        "Mesh:-".to_string()
                    };
                    format!(
                        "LIVE [{}] {} FPS | Voxels:{} | Ch:{}/{} | {} | Morph:{:.2}ms | {} quads | {}",
                        self.current_mesher_id(),
                        self.bench.current_fps(),
                        vox_str,
                        act_ch_str,
                        tot_ch_str,
                        mesh_str,
                        self.last_morph_ms,
                        quads_str,
                        self.live_pattern.name(),
                    )
                } else if self.model_mode {
                    let mesh_str = if let Some((ms, _, _, _)) = self.bench.pure_mesh_stats() {
                        format!("Mesh:{:.2}ms", ms)
                    } else {
                        "Mesh:-".to_string()
                    };
                    let mname = self
                        .mesh_voxelizer
                        .as_ref()
                        .map(|v| v.mesh_name())
                        .unwrap_or("Model");
                    let (_, scale_vox_d) = self.active_model_center_and_scale_d();
                    let diam_str = match self.model_preset {
                        PolyModelPreset::CrateredMoon => {
                            let d = scale_vox_d * 0.88 * 2.0;
                            format!(" | Ø{}v", BenchmarkSystem::format_voxel_count_f64(d))
                        }
                        PolyModelPreset::LunarBombardment => {
                            let d = scale_vox_d * 0.88 * 2.0;
                            format!(
                                " | Ø{}v | Hits:{}",
                                BenchmarkSystem::format_voxel_count_f64(d),
                                self.moon_bombard.total_impacts,
                            )
                        }
                        PolyModelPreset::MoonCollision => {
                            let da = scale_vox_d * 0.34 * 2.0;
                            let db = scale_vox_d * 0.20 * 2.0;
                            format!(
                                " | Ø{}/{}v",
                                BenchmarkSystem::format_voxel_count_f64(da),
                                BenchmarkSystem::format_voxel_count_f64(db),
                            )
                        }
                        PolyModelPreset::MoonSandbox => {
                            let da = scale_vox_d * 0.34 * 2.0;
                            let db = scale_vox_d * 0.20 * self.moon_sandbox.scale_b as f64 * 2.0;
                            format!(
                                " | Ø{}/{}v",
                                BenchmarkSystem::format_voxel_count_f64(da),
                                BenchmarkSystem::format_voxel_count_f64(db),
                            )
                        }
                        PolyModelPreset::CustomObj => String::new(),
                    };
                    let scale_str = if self.model_scale >= 1_000.0 {
                        format!("{}x", BenchmarkSystem::format_voxel_count_f64(self.model_scale))
                    } else {
                        format!("{:.2}x", self.model_scale)
                    };
                    let mut flags: Vec<&str> = Vec::with_capacity(4);
                    if self.model_deform {
                        flags.push("Deform");
                    }
                    if self.is_sparse_model_active() && self.model_lod {
                        flags.push("LOD");
                    }
                    if !self.model_spin_enabled {
                        flags.push("NoSpin");
                    }
                    if self.model_paused {
                        flags.push("Paused");
                    }
                    let flags_str = if flags.is_empty() {
                        String::new()
                    } else {
                        format!(" | {}", flags.join("+"))
                    };
                    let sphere_vol = |r: f64| -> f64 { (4.0 / 3.0) * std::f64::consts::PI * r * r * r };
                    let pot_voxels_opt: Option<f64> = match self.model_preset {
                        PolyModelPreset::CrateredMoon => Some(sphere_vol(scale_vox_d * 0.88)),
                        PolyModelPreset::LunarBombardment => {
                            let mut v = sphere_vol(scale_vox_d * 0.88);
                            for b in &self.moon_bombard.bodies {
                                if b.active {
                                    v += sphere_vol(b.radius_vox as f64);
                                }
                            }
                            Some(v)
                        }
                        PolyModelPreset::MoonCollision => Some(
                            sphere_vol(scale_vox_d * 0.34)
                                + sphere_vol(scale_vox_d * 0.20),
                        ),
                        PolyModelPreset::MoonSandbox => Some(
                            sphere_vol(scale_vox_d * 0.34)
                                + sphere_vol(scale_vox_d * 0.20 * self.moon_sandbox.scale_b as f64),
                        ),
                        PolyModelPreset::CustomObj => None,
                    };
                    let vox_display = match pot_voxels_opt {
                        Some(pot) => format!(
                            "{} (Full:{})",
                            vox_str,
                            BenchmarkSystem::format_voxel_count_f64(pot)
                        ),
                        None => vox_str.clone(),
                    };
                    let ch_display = if self.is_floating_lod_active() {
                        format!("{} (L{}..{})", act_ch_str, self.last_base_lod, self.last_base_lod + 15)
                    } else {
                        format!("{}/{}", act_ch_str, tot_ch_str)
                    };
                    format!(
                        "MODEL [{}] {} FPS | Voxels:{} | Ch:{}{} | {} | Vox:{:.2}ms | {} ({}){} | {} quads",
                        self.current_mesher_id(),
                        self.bench.current_fps(),
                        vox_display,
                        ch_display,
                        diam_str,
                        mesh_str,
                        self.last_voxelize_ms,
                        mname,
                        scale_str,
                        flags_str,
                        quads_str,
                    )
                } else {
                    self.bench.title_string(
                        self.current_mesher_id(),
                        [
                            self.camera.position.x,
                            self.camera.position.y,
                            self.camera.position.z,
                        ],
                        act_ch,
                        tot_ch,
                        wb.total_quads,
                        self.cached_solid_voxels,
                        dims,
                    )
                };
                window.set_title(&title);
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.initialized {
            return;
        }

        let window_attributes = Window::default_attributes()
            .with_title("GreedyMesh Arena - Loading...")
            .with_inner_size(PhysicalSize::new(1400, 820));

        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());

        self.initialize_vulkan(event_loop, window);

        if self.start_in_live {
            self.enter_live_mode(self.live_rd_xz, self.live_rd_y, self.live_pattern);
        } else if self.start_in_model {
            self.enter_model_mode(self.model_rd_xz, self.model_rd_y, self.model_preset);
        } else if self.start_in_race {
            let scenario = self.race_scenario;
            self.enter_race_mode(scenario);
        } else {
            self.generate_world();
            println!();
            println!("===============================================================");
            println!("  CONTROLS:");
            println!("     WASD/Space/Shift  - Move");
            println!("     Q/E               - Speed +/-");
            println!("     Mouse             - Look (click to capture)");
            println!("     Escape            - Release cursor");
            println!("     M / Tab           - Switch active mesher implementation");
            println!("     V                 - Verify current mesh correctness");
            println!("     U                 - Toggle VSync (Immediate vs Fifo)");
            println!("     G                 - Regenerate world");
            println!("     R                 - Remesh current world");
            println!("     B                 - Print benchmark report");
            println!("     +/-               - XZ render distance");
            println!("     ]/[               - Y render distance");
            println!("     5                 - 3D Side-by-Side Mesher Race");
            println!("     6                 - LIVE 2.4-BILLION-VOXEL OCEAN WAVES!");
            println!("     7                 - SPACE LUNAR VOXELIZER (Moon / Collision / Sandbox)!");
            println!("     F1-F5             - World gen params");
            println!("     F6                - Toggle AO");
            println!("     F7/F8/F9/F10/F11  - Sun controls");
            println!("     F12               - Toggle shadows");
            println!("===============================================================");
        }

        self.initialized = true;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => self.recreate_swapchain = true,

            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state,
                        ..
                    },
                ..
            } => {
                self.handle_keyboard(key, state == ElementState::Pressed);
            }

            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                if self.is_moon_sandbox() && self.moon_sandbox.grabbed.is_some() {
                    if let Some((_, rd)) = self.cursor_world_ray() {
                        let (center_d, scale_vox_d) = self.active_model_center_and_scale_d();
                        let ro_m = ((self.camera.position_d - center_d) / scale_vox_d).as_vec3();
                        self.moon_sandbox.update_drag_ray(
                            ro_m,
                            rd,
                            self.camera.forward(),
                            Vec3::ZERO,
                            1.0,
                        );
                    }
                }
            }

            WindowEvent::MouseInput { state, button, .. } => {
                if self.is_moon_sandbox() {
                    match (button, state) {
                        (MouseButton::Left, ElementState::Pressed) => {
                            if let Some((_, rd)) = self.cursor_world_ray() {
                                let (center_d, scale_vox_d) = self.active_model_center_and_scale_d();
                                let ro_m = ((self.camera.position_d - center_d) / scale_vox_d).as_vec3();
                                self.moon_sandbox.try_grab(
                                    ro_m,
                                    rd,
                                    self.camera.forward(),
                                    Vec3::ZERO,
                                    1.0,
                                );
                            }
                        }
                        (MouseButton::Left, ElementState::Released) => {
                            self.moon_sandbox.release_grab();
                        }
                        (MouseButton::Right, ElementState::Pressed) => {
                            self.rmb_looking = true;
                            self.capture_cursor();
                        }
                        (MouseButton::Right, ElementState::Released) => {
                            self.rmb_looking = false;
                            self.release_cursor();
                        }
                        _ => {}
                    }
                } else if self.is_moon_bombardment() {
                    match (button, state) {
                        (MouseButton::Left, ElementState::Pressed) => {
                            self.fire_bombard_meteor(1);
                        }
                        (MouseButton::Middle, ElementState::Pressed) => {
                            self.fire_bombard_meteor(5);
                        }
                        (MouseButton::Right, ElementState::Pressed) => {
                            self.rmb_looking = true;
                            self.capture_cursor();
                        }
                        (MouseButton::Right, ElementState::Released) => {
                            self.rmb_looking = false;
                            self.release_cursor();
                        }
                        _ => {}
                    }
                } else if button == MouseButton::Left && state == ElementState::Pressed {
                    self.capture_cursor();
                }
            }

            WindowEvent::RedrawRequested => {
                self.bench.begin_frame();

                let now = Instant::now();
                let delta_time = now.duration_since(self.last_frame_time).as_secs_f32();
                self.last_frame_time = now;

                self.bench.begin_phase();
                self.camera.update(delta_time);
                self.sun.update(delta_time);
                self.bench.end_phase_sun();

                if self.race_arena.is_some() {
                    self.wait_gpu_idle();
                    if let Some(race) = &mut self.race_arena {
                        race.step(delta_time);
                    }
                    self.render_race();
                    self.bench.end_frame_with_print(false);
                    return;
                }

                if self.model_mode {
                    self.bench.begin_phase();
                    self.wait_gpu_idle();
                    self.bench.end_phase_gpu_wait();
                    self.bench.begin_phase();
                    if !self.model_paused {
                        self.animation_time += delta_time;
                        if self.model_spin_enabled {
                            self.model_rot_time += delta_time;
                        }
                        if self.model_preset == PolyModelPreset::MoonSandbox {
                            self.moon_sandbox.spin_enabled = self.model_spin_enabled;
                            if self.moon_sandbox.grabbed.is_some() {
                                if let Some((_, rd)) = self.cursor_world_ray() {
                                    let (center_d, scale_vox_d) =
                                        self.active_model_center_and_scale_d();
                                    let ro_m = ((self.camera.position_d - center_d) / scale_vox_d)
                                        .as_vec3();
                                    self.moon_sandbox.update_drag_ray(
                                        ro_m,
                                        rd,
                                        self.camera.forward(),
                                        Vec3::ZERO,
                                        1.0,
                                    );
                                }
                            }
                            self.moon_sandbox.step(delta_time);
                        } else if self.model_preset == PolyModelPreset::LunarBombardment {
                            self.moon_bombard.spin_enabled = self.model_spin_enabled;
                            let (_, scale_vox_d) = self.active_model_center_and_scale_d();
                            self.moon_bombard.step(delta_time, scale_vox_d as f32);
                        }
                    }
                    let time = self.animation_time;
                    let rot_time = self.model_rot_time;
                    let solid = self.model_solid;
                    let deform = self.model_deform;
                    let floor = self.model_floor;
                    let is_sandbox = self.model_preset == PolyModelPreset::MoonSandbox;
                    let is_bombard = self.model_preset == PolyModelPreset::LunarBombardment;
                    let sandbox_gpu = if is_sandbox {
                        Some(self.moon_sandbox.to_gpu())
                    } else {
                        None
                    };
                    let bombard_gpu = if is_bombard {
                        Some(self.moon_bombard.to_gpu())
                    } else {
                        None
                    };
                    let lod_cfg = self.active_lod_config();
                    let label = if self.model_lod {
                        "Warp-Greedy (Sparse+LOD)"
                    } else {
                        "Warp-Greedy (Sparse)"
                    };
                    if let (Some(sparse), Some(vox), Some(dims)) = (
                        &mut self.sparse_voxel,
                        &mut self.mesh_voxelizer,
                        &self.world_dims,
                    ) {
                        vox.set_rotation_time(Some(rot_time));
                        if let Some(ref sb) = sandbox_gpu {
                            vox.set_sandbox_data(sb);
                        }
                        if let Some((ref bg, nb)) = bombard_gpu {
                            vox.set_bombard_data(bg, nb);
                        }
                        let res = sparse.voxelize_and_mesh_lod(vox, dims, time, solid, deform, lod_cfg);
                        self.last_floating_origin_d = res.floating_origin_d;
                        self.last_base_lod = res.base_lod;
                        self.last_mdi = res.mdi;
                        self.last_voxelize_ms = res.vox_time.as_secs_f64() * 1000.0;
                        self.cached_solid_voxels = res.solid_voxels;
                        self.cached_active_chunks = res.active_chunks;
                        self.bench.record_mesh_only(
                            label,
                            res.mesh_time,
                            (res.active_chunks as usize).max(1),
                            res.buffers.total_quads,
                        );
                        self.world_buffers = Some(res.buffers);
                    } else if let (Some(vox), Some(pipeline), Some(dims), Some(mesher)) = (
                        &mut self.mesh_voxelizer,
                        &self.world_pipeline,
                        &self.world_dims,
                        &mut self.active_mesher,
                    ) {
                        vox.set_rotation_time(Some(rot_time));
                        if let Some(ref sb) = sandbox_gpu {
                            vox.set_sandbox_data(sb);
                        }
                        let chunks_buf = pipeline.chunks_buffer().clone();
                        let vox_dt = vox.update_gpu(&chunks_buf, dims, time, solid, deform, floor);
                        self.last_voxelize_ms = vox_dt.as_secs_f64() * 1000.0;

                        let (buffers, mesh_dt, _, _) =
                            pipeline.mesh_gpu_buffer(dims, mesher.as_mut());
                        let active_ch = self.cached_active_chunks as usize;
                        self.bench.record_mesh_only(
                            mesher.info().name,
                            mesh_dt,
                            active_ch.max(1),
                            buffers.total_quads,
                        );
                        self.world_buffers = Some(buffers);
                        self.last_mdi = None;
                    }
                    self.bench.end_phase_animation();

                    self.render();
                    self.bench.end_frame();
                    return;
                }

                if self.live_mode {
                    // Wait for previous frame render before overwriting shared quad buffer
                    // (guarantees zero data race AND pure isolated morph/mesh timings)
                    self.bench.begin_phase();
                    self.wait_gpu_idle();
                    self.bench.end_phase_gpu_wait();
                    self.bench.begin_phase();
                    if !self.live_paused {
                        self.animation_time += delta_time;
                    }
                    let time = self.animation_time;
                    let pattern = self.live_pattern;
                    if let (Some(morph), Some(pipeline), Some(dims), Some(mesher)) = (
                        &mut self.gpu_morph,
                        &self.world_pipeline,
                        &self.world_dims,
                        &mut self.active_mesher,
                    ) {
                        let chunks_buf = pipeline.chunks_buffer().clone();
                        let morph_dt = morph.update_gpu(&chunks_buf, dims, time, pattern);
                        self.last_morph_ms = morph_dt.as_secs_f64() * 1000.0;

                        let (buffers, mesh_dt, _, _) =
                            pipeline.mesh_gpu_buffer(dims, mesher.as_mut());
                        let active_ch = self.cached_active_chunks as usize;
                        self.bench.record_mesh_only(
                            mesher.info().name,
                            mesh_dt,
                            active_ch.max(1),
                            buffers.total_quads,
                        );
                        self.world_buffers = Some(buffers);
                        self.last_mdi = None;
                    }
                    self.bench.end_phase_animation();

                    self.render();
                    self.bench.end_frame();
                    return;
                }

                self.render();
                self.bench.end_frame();
            }

            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_captured {
                self.camera.process_mouse(dx, dy);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}
