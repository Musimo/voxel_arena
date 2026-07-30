// app.rs
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use vulkano::{
    Validated, VulkanError, VulkanLibrary,
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo,
        QueueFlags, physical::PhysicalDeviceType,
    },
    format::Format,
    image::{Image, ImageCreateInfo, ImageType, ImageUsage, view::ImageView},
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    swapchain::{self, PresentMode, Surface, Swapchain, SwapchainCreateInfo, SwapchainPresentInfo},
    sync::{self, GpuFuture},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::animations::pulsar_animation::PulsarAnimation;
use crate::animations::wave_animation::WaveAnimation;
use crate::animations::{
    city_growth_animation::CityGrowthAnimation, matrix_rain_animation::MatrixRainAnimation,
};
use crate::bench::BenchmarkSystem;
use crate::camera::Camera;
use crate::chunk::ChunkBinary;
use crate::chunk_renderer::ChunkRenderer;
use crate::gpu_pipeline::GpuPipeline;
use crate::gpu_world_gen::WorldGenParams;
use crate::shaders::vs;
use crate::sun::{ShadowMapSystem, Sun, SunGpuData}; // ★ НОВЫЙ ИМПОРТ
use crate::types::{WorldDimensions, WorldInfoGpu};
use crate::{animations::WorldAnimation, types::GpuWorldBuffers};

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
    gpu_pipeline: Option<GpuPipeline>,

    chunks: Option<Vec<Vec<Vec<ChunkBinary>>>>,
    world_dims: Option<WorldDimensions>,
    world_info: WorldInfoGpu,

    camera: Camera,
    cursor_captured: bool,

    last_frame_time: Instant,
    recreate_swapchain: bool,
    previous_frame_end: Option<Box<dyn GpuFuture>>,
    initialized: bool,
    render_distance_xz: usize,
    render_distance_y: usize,
    animation: Option<Box<dyn WorldAnimation>>,
    animation_time: f32,
    auto_camera: bool,
    gen_params: WorldGenParams,
    city_animation: Option<CityGrowthAnimation>,

    bench: BenchmarkSystem,
    ao_enabled: bool,

    // ★ НОВЫЕ ПОЛЯ
    sun: Sun,
    shadow_system: Option<ShadowMapSystem>,
    shadows_enabled: bool,
}

impl App {
    pub fn new(render_distance_xz: usize) -> Self {
        App {
            vulkan: None,
            window: None,
            world_buffers: None,
            gpu_pipeline: None,
            chunks: None,
            world_dims: None,
            world_info: WorldInfoGpu::default(),
            camera: Camera::new(Vec3::new(32.0, 50.0, 32.0), 1.0),
            cursor_captured: false,
            last_frame_time: Instant::now(),
            recreate_swapchain: false,
            previous_frame_end: None,
            initialized: false,
            render_distance_xz,
            render_distance_y: 2,
            animation: None,
            animation_time: 0.0,
            auto_camera: false,
            gen_params: WorldGenParams::default(),
            city_animation: None,
            bench: BenchmarkSystem::new(),
            ao_enabled: true,

            // ★ НОВЫЕ ИНИЦИАЛИЗАЦИИ
            sun: Sun::new(),
            shadow_system: None,
            shadows_enabled: true,
        }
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

        let device_features = DeviceFeatures {
            multi_draw_indirect: true,
            shader_draw_parameters: true,
            ..DeviceFeatures::empty()
        };

        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter(|p| p.supported_features().contains(&device_features))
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
            "🖥️  GPU: {} ({:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type
        );

        let (device, mut queues) = Device::new(
            physical_device.clone(),
            DeviceCreateInfo {
                enabled_extensions: device_extensions,
                enabled_features: device_features,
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

        let (swapchain, images) = Swapchain::new(
            device.clone(),
            surface.clone(),
            SwapchainCreateInfo {
                min_image_count: surface_capabilities.min_image_count.max(2),
                image_format,
                image_extent: window_size.into(),
                image_usage: ImageUsage::COLOR_ATTACHMENT,
                present_mode: PresentMode::Fifo,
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
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap(),
        )
        .unwrap();

        self.camera.aspect_ratio = window_size.width as f32 / window_size.height as f32;

        let renderer = ChunkRenderer::new(queue.clone(), memory_allocator.clone(), image_format);

        let max_chunks = self.render_distance_xz * self.render_distance_xz * self.render_distance_y;
        self.gpu_pipeline = Some(GpuPipeline::new(
            device.clone(),
            queue.clone(),
            memory_allocator.clone(),
            max_chunks.max(100_000),
        ));

        // ★ Сохраняем VulkanContext СНАЧАЛА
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

        // ★ Теперь создаём shadow system из сохранённого контекста
        let vulkan = self.vulkan.as_ref().unwrap();
        self.shadow_system = Some(ShadowMapSystem::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
        ));
    }

    fn generate_world(&mut self) {
        self.city_animation = None;
        self.animation = None;
        self.chunks = None;
        self.animation_time = 0.0;

        let chunks_xz = self.render_distance_xz;
        let chunks_y = self.render_distance_y;
        let dims = WorldDimensions::new(chunks_xz, chunks_y, chunks_xz);
        let chunk_count = dims.total_chunks();

        println!(
            "\n🌍 Generating world ({}x{}x{} = {} chunks)...",
            chunks_xz, chunks_y, chunks_xz, chunk_count
        );

        let vulkan = self.vulkan.as_ref().unwrap();

        let max_chunks = ((chunk_count as f64 * 1.2) as usize).max(64);

        self.gpu_pipeline = Some(GpuPipeline::new(
            vulkan.device.clone(),
            vulkan.queue.clone(),
            vulkan.memory_allocator.clone(),
            max_chunks,
        ));

        let pipeline = self.gpu_pipeline.as_ref().unwrap();
        let buffers = pipeline.generate_and_mesh(&dims, &self.gen_params);

        let max_quads = pipeline.max_total_quads();
        self.bench.record_memory(
            chunk_count,
            buffers.total_quads,
            false,
            max_chunks,
            max_quads,
        );

        let extent = vulkan.swapchain.image_extent();
        self.bench.record_buffer_sizes(
            max_chunks,
            max_quads,
            extent,
            vulkan.swapchain_images.len(),
        );
        self.bench.query_vulkan_heaps(&vulkan.device);

        self.world_info = dims.to_gpu();
        self.world_buffers = Some(buffers);
        self.world_dims = Some(dims);

        self.bench.print_full_report();
    }

    fn remesh_chunks(&mut self) {
        let pipeline = self.gpu_pipeline.as_ref().unwrap();
        let chunks = self.chunks.as_ref().unwrap();
        let dims = self.world_dims.as_ref().unwrap();

        let buffers = pipeline.mesh_from_cpu(chunks, dims);

        self.bench.record_memory(
            dims.total_chunks(),
            buffers.total_quads,
            true,
            pipeline.max_chunks(),
            pipeline.max_total_quads(),
        );

        self.world_buffers = Some(buffers);
    }

    fn handle_keyboard(&mut self, key: KeyCode, pressed: bool) {
        match key {
            KeyCode::KeyW => self.camera.move_forward = pressed,
            KeyCode::KeyS => self.camera.move_backward = pressed,
            KeyCode::KeyA => self.camera.move_left = pressed,
            KeyCode::KeyD => self.camera.move_right = pressed,
            KeyCode::Space => self.camera.move_up = pressed,
            KeyCode::ShiftLeft => self.camera.move_down = pressed,

            KeyCode::KeyQ if pressed => {
                self.camera.speed = (self.camera.speed * 0.5).max(1.0);
                println!("🚀 Speed: {:.1}", self.camera.speed);
            }
            KeyCode::KeyE if pressed => {
                self.camera.speed = (self.camera.speed * 2.0).min(10000.0);
                println!("🚀 Speed: {:.1}", self.camera.speed);
            }

            KeyCode::Escape if pressed => {
                if let Some(window) = &self.window {
                    self.cursor_captured = false;
                    window.set_cursor_visible(true);
                    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                }
            }

            KeyCode::KeyR if pressed => {
                if self.chunks.is_some() {
                    self.remesh_chunks();
                }
            }

            KeyCode::KeyG if pressed => self.generate_world(),

            KeyCode::KeyB if pressed => self.bench.print_full_report(),

            KeyCode::Equal if pressed => {
                self.render_distance_xz += 2;
                println!(
                    "📦 RD: {}x{}x{} - press G",
                    self.render_distance_xz, self.render_distance_y, self.render_distance_xz
                );
            }
            KeyCode::Minus if pressed => {
                self.render_distance_xz = self.render_distance_xz.saturating_sub(2).max(1);
                println!(
                    "📦 RD: {}x{}x{} - press G",
                    self.render_distance_xz, self.render_distance_y, self.render_distance_xz
                );
            }
            KeyCode::BracketRight if pressed => {
                self.render_distance_y += 1;
                println!("📦 Height: {} - press G", self.render_distance_y);
            }
            KeyCode::BracketLeft if pressed => {
                self.render_distance_y = self.render_distance_y.saturating_sub(1).max(1);
                println!("📦 Height: {} - press G", self.render_distance_y);
            }

            KeyCode::Digit1 if pressed => {
                self.animation = Some(Box::new(WaveAnimation::new()));
                self.animation_time = 0.0;
                if self.chunks.is_none() {
                    if let (Some(pipeline), Some(dims)) =
                        (self.gpu_pipeline.as_ref(), self.world_dims.as_ref())
                    {
                        self.chunks = Some(pipeline.readback_chunks(dims));
                    }
                }
                println!("🎬 Wave");
            }
            KeyCode::Digit2 if pressed => {
                self.animation = Some(Box::new(MatrixRainAnimation::new(self.render_distance_xz)));
                self.animation_time = 0.0;
                if self.chunks.is_none() {
                    if let (Some(pipeline), Some(dims)) =
                        (self.gpu_pipeline.as_ref(), self.world_dims.as_ref())
                    {
                        self.chunks = Some(pipeline.readback_chunks(dims));
                    }
                }
                println!("🎬 Matrix");
            }
            KeyCode::Digit3 if pressed => {
                self.animation = Some(Box::new(PulsarAnimation::new()));
                self.animation_time = 0.0;
                if self.chunks.is_none() {
                    if let (Some(pipeline), Some(dims)) =
                        (self.gpu_pipeline.as_ref(), self.world_dims.as_ref())
                    {
                        self.chunks = Some(pipeline.readback_chunks(dims));
                    }
                }
                println!("🎬 Pulsar");
            }
            KeyCode::Digit4 if pressed => {
                self.animation = None;
                self.chunks = None;
                let vulkan = self.vulkan.as_ref().unwrap();
                self.city_animation = Some(CityGrowthAnimation::new(
                    vulkan.device.clone(),
                    vulkan.queue.clone(),
                    vulkan.memory_allocator.clone(),
                    self.render_distance_xz,
                ));
                self.animation_time = 0.0;
                println!("🎬 City");
            }
            KeyCode::Digit0 if pressed => {
                self.animation = None;
                self.city_animation = None;
                self.chunks = None;
                println!("🎬 OFF");
            }

            KeyCode::F1 if pressed => {
                self.gen_params.seed = self.gen_params.seed.wrapping_add(1);
                println!("🌱 Seed: {} — G to regen", self.gen_params.seed);
            }
            KeyCode::F2 if pressed => {
                self.gen_params.cave_threshold = (self.gen_params.cave_threshold + 0.02).min(0.8);
                println!("🕳️  Caves: {:.2}", self.gen_params.cave_threshold);
            }
            KeyCode::F3 if pressed => {
                self.gen_params.cave_threshold = (self.gen_params.cave_threshold - 0.02).max(0.0);
                println!("🕳️  Caves: {:.2}", self.gen_params.cave_threshold);
            }
            KeyCode::F4 if pressed => {
                self.gen_params.surface_amplitude += 5.0;
                println!("⛰️  Amplitude: {:.0}", self.gen_params.surface_amplitude);
            }
            KeyCode::F5 if pressed => {
                self.gen_params.surface_amplitude =
                    (self.gen_params.surface_amplitude - 5.0).max(5.0);
                println!("⛰️  Amplitude: {:.0}", self.gen_params.surface_amplitude);
            }
            KeyCode::F6 if pressed => {
                self.ao_enabled = !self.ao_enabled;
                self.world_info.ao_enabled = if self.ao_enabled { 1 } else { 0 };
                println!("💡 AO: {}", if self.ao_enabled { "ON" } else { "OFF" });
            }

            // ★ УПРАВЛЕНИЕ СОЛНЦЕМ
            KeyCode::F7 if pressed => {
                self.sun.speed_multiplier *= 2.0;
                println!(
                    "☀️  Sun speed: {:.2}× (elevation: {:.0}°)",
                    self.sun.speed_multiplier,
                    self.sun.elevation.to_degrees()
                );
            }
            KeyCode::F8 if pressed => {
                self.sun.speed_multiplier = (self.sun.speed_multiplier * 0.5).max(0.0);
                println!("☀️  Sun speed: {:.2}×", self.sun.speed_multiplier);
            }
            KeyCode::F9 if pressed => {
                self.sun.paused = !self.sun.paused;
                println!(
                    "☀️  Sun {}",
                    if self.sun.paused { "PAUSED" } else { "MOVING" }
                );
            }
            KeyCode::F10 if pressed => {
                self.sun.elevation =
                    (self.sun.elevation + 0.1).min(std::f32::consts::FRAC_PI_2 - 0.01);
                println!("☀️  Elevation: {:.0}°", self.sun.elevation.to_degrees());
            }
            KeyCode::F11 if pressed => {
                self.sun.elevation = (self.sun.elevation - 0.1).max(0.05);
                println!("☀️  Elevation: {:.0}°", self.sun.elevation.to_degrees());
            }
            KeyCode::F12 if pressed => {
                self.shadows_enabled = !self.shadows_enabled;
                println!(
                    "🌑 Shadows: {}",
                    if self.shadows_enabled { "ON" } else { "OFF" }
                );
            }

            _ => {}
        }
    }

    fn capture_cursor(&mut self) {
        if let Some(window) = &self.window {
            self.cursor_captured = true;
            window.set_cursor_visible(false);
            let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Locked);
        }
    }

    fn recreate_swapchain(&mut self) {
        let vulkan = self.vulkan.as_mut().unwrap();
        let window = self.window.as_ref().unwrap();

        let window_size = window.inner_size();
        if window_size.width == 0 || window_size.height == 0 {
            return;
        }

        let (new_swapchain, new_images) = vulkan
            .swapchain
            .recreate(SwapchainCreateInfo {
                image_extent: window_size.into(),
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
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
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

    fn render(&mut self) {
        let vulkan = match &self.vulkan {
            Some(v) => v,
            None => return,
        };

        let world_buffers = match &self.world_buffers {
            Some(b) => b,
            None => return,
        };

        let shadow_system = match &self.shadow_system {
            Some(s) => s,
            None => return,
        };

        // GPU Wait
        self.bench.begin_phase();
        if let Some(mut future) = self.previous_frame_end.take() {
            future.cleanup_finished();
        }
        self.bench.end_phase_gpu_wait();

        if self.recreate_swapchain {
            self.recreate_swapchain();
            return;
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

        let mut sun_data = self.sun.gpu_data(self.camera.position);
        if !self.shadows_enabled {
            sun_data.shadow_strength = 0.0;
        }

        let mvp_data = vs::MVP_Data {
            model: self.camera.model_matrix().to_cols_array_2d(),
            view: self.camera.view_matrix().to_cols_array_2d(),
            projection: self.camera.projection_matrix().to_cols_array_2d(),
            camera_pos: [
                self.camera.position.x,
                self.camera.position.y,
                self.camera.position.z,
                0.0,
            ],
        };

        let mvp_buffer: Subbuffer<vs::MVP_Data> = Buffer::from_data(
            vulkan.memory_allocator.clone(),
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

        // ★ Shadow pass — отдельный submit + fence для замера GPU времени
        self.bench.begin_phase();
        if self.shadows_enabled {
            let shadow_future = shadow_system.render_shadow_map(
                sync::now(vulkan.device.clone()).boxed(),
                world_buffers,
                &sun_data,
                vulkan.renderer.static_buffers.vertex_buffer.clone(),
                vulkan.renderer.static_buffers.index_buffer.clone(),
            );
            let shadow_fence = shadow_future.then_signal_fence_and_flush().unwrap();
            shadow_fence.wait(None).unwrap();
        }
        self.bench.end_phase_shadow();

        // ★ Main render + present — в одной цепочке с acquire
        self.bench.begin_phase();

        let future = sync::now(vulkan.device.clone())
            .join(acquire_future)
            .boxed();

        let after_render = vulkan.renderer.render(
            future,
            vulkan.swapchain_images[image_index as usize].clone(),
            vulkan.depth_buffer.clone(),
            mvp_buffer,
            world_buffers,
            &self.world_info,
            &sun_data,
            shadow_system,
        );

        self.bench.end_phase_render();

        // Present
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

        // Title
        if let Some(dims) = &self.world_dims {
            if let Some(window) = &self.window {
                let title = self.bench.title_string(
                    [
                        self.camera.position.x,
                        self.camera.position.y,
                        self.camera.position.z,
                    ],
                    dims.total_chunks(),
                    dims,
                );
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
            .with_title("Chunk Renderer - Loading...")
            .with_inner_size(PhysicalSize::new(1280, 720));

        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());

        self.initialize_vulkan(event_loop, window);
        self.generate_world();
        self.initialized = true;

        println!();
        println!("═══════════════════════════════════════════════════════════════");
        println!("  🎮 CONTROLS:");
        println!("     WASD/Space/Shift  - Move");
        println!("     Q/E               - Speed ±");
        println!("     Mouse             - Look (click to capture)");
        println!("     Escape            - Release cursor");
        println!("     G                 - Regenerate world");
        println!("     R                 - Remesh (needs CPU chunks)");
        println!("     B                 - Print benchmark report");
        println!("     +/-               - XZ render distance");
        println!("     ]/[               - Y render distance");
        println!("     1/2/3/4/0         - Animations");
        println!("     F1-F5             - World params");
        println!("     F6                - Toggle AO");
        // ★ НОВЫЕ КОНТРОЛЫ
        println!("     F7/F8             - Sun speed ±");
        println!("     F9                - Pause sun");
        println!("     F10/F11           - Sun elevation ±");
        println!("     F12               - Toggle shadows");
        println!("═══════════════════════════════════════════════════════════════");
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

            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                self.capture_cursor();
            }

            WindowEvent::RedrawRequested => {
                self.bench.begin_frame();

                let now = Instant::now();
                let delta_time = now.duration_since(self.last_frame_time).as_secs_f32();
                self.last_frame_time = now;

                // ★ Phase: Sun + Camera
                self.bench.begin_phase();
                self.camera.update(delta_time);
                self.sun.update(delta_time);
                self.bench.end_phase_sun();

                // ★ Phase: Animation
                self.bench.begin_phase();

                // GPU City Animation
                if let (Some(city), Some(pipeline), Some(dims)) = (
                    &mut self.city_animation,
                    &self.gpu_pipeline,
                    &self.world_dims,
                ) {
                    self.animation_time += delta_time;
                    let time = self.animation_time;
                    let chunks_buf = pipeline.chunks_buffer().clone();
                    if city.update_gpu(&chunks_buf, dims, time) {
                        let buffers = pipeline.mesh_from_gpu_buffer(dims);
                        self.world_buffers = Some(buffers);
                    }
                }
                // CPU Animations
                else {
                    let mut needs_remesh = false;
                    let mut new_camera_pos = None;

                    if let (Some(anim), Some(chunks), Some(dims)) =
                        (&mut self.animation, &mut self.chunks, &self.world_dims)
                    {
                        self.animation_time += delta_time;
                        let anim_time = self.animation_time;
                        if anim.update(chunks, dims, anim_time, delta_time) {
                            needs_remesh = true;
                        }
                        if self.auto_camera {
                            new_camera_pos = anim.camera_position(anim_time);
                        }
                    }

                    if needs_remesh {
                        self.remesh_chunks();
                    }
                    if let Some(pos) = new_camera_pos {
                        self.camera.position = pos;
                    }
                }

                self.bench.end_phase_animation();

                // ★ Render (shadow + main + present замеряются внутри)
                self.render();

                self.bench.end_frame();
            }

            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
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

impl Default for App {
    fn default() -> Self {
        Self::new(100)
    }
}
