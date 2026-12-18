// race.rs — Live 3D Visual Mesher Race (pure meshing throughput, zero non-meshing bottlenecks)
//
// Each registered mesher races side-by-side on its own 3D voxel highway, building real
// greedy-meshed terrain from the starting gate toward the finish arch.
//
// Fairness & bottleneck isolation:
// - Voxel data is generated ONCE on GPU before the race starts (0 ms worldgen/upload during race).
// - Every frame, each racer receives the EXACT SAME pure-mesh time slice (`time_bank += slice`).
// - Each step executes a genuine, uncached `mesher.mesh(&input)` on the shared GPU world and
//   subtracts ONLY the pure measured `mesh_time` from that racer's `time_bank`.
// - VSync, FPS cap, shadow/scene rendering, and slow CPU competitors NEVER throttle or distort
//   the visual speed ratio between meshers.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Mat4, Quat, Vec3};
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo,
        allocator::StandardCommandBufferAllocator,
    },
    device::{Device, Queue},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    sync::{self, GpuFuture},
};

use crate::bench::BenchmarkSystem;
use crate::camera::Camera;
use crate::chunk_renderer::RenderBatch;
use crate::mesher::{Mesher, MesherRegistration};
use crate::shaders::vs;
use crate::types::{
    ChunkGpuData, GpuWorldBuffers, QuadData, WorldDimensions, WorldGenParams, WorldInfoGpu,
};
use crate::verifier;
use crate::world_pipeline::WorldPipeline;

pub const LANE_CHUNKS_X: usize = 4; // 128 blocks wide per lane
pub const LANE_CHUNKS_Y: usize = 2; // 64 blocks tall
pub const LANE_CHUNKS_Z: usize = 24; // 768 blocks long track
pub const LANE_WIDTH: f32 = (LANE_CHUNKS_X * 32) as f32;
pub const LANE_GAP: f32 = 44.0;
pub const LANE_STRIDE: f32 = LANE_WIDTH + LANE_GAP;
pub const TRACK_LEN: f32 = (LANE_CHUNKS_Z * 32) as f32;

const TARGET_RACE_SECS: f64 = 8.0;

const LANE_COLORS: &[[f32; 3]] = &[
    [0.24, 0.78, 0.98], // Electric Cyan
    [0.24, 0.92, 0.50], // Neon Emerald
    [0.98, 0.64, 0.20], // Warm Amber
    [0.92, 0.36, 0.96], // Vivid Magenta
    [0.98, 0.38, 0.38], // Coral Red
    [0.98, 0.88, 0.26], // Sun Gold
    [0.54, 0.62, 0.98], // Periwinkle
    [0.30, 0.94, 0.86], // Mint Teal
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaceScenario {
    TerrainMedium,
    TerrainLarge,
    CavesDense,
    FlatBest,
}

impl RaceScenario {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "medium" | "terrain_medium" | "1" => Some(Self::TerrainMedium),
            "large" | "terrain_large" | "2" => Some(Self::TerrainLarge),
            "caves" | "caves_dense" | "3" => Some(Self::CavesDense),
            "flat" | "flat_best" | "4" => Some(Self::FlatBest),
            _ => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::TerrainMedium => "Terrain Medium (32x2x32)",
            Self::TerrainLarge => "Terrain Large (64x2x64)",
            Self::CavesDense => "Dense Caves (32x4x32)",
            Self::FlatBest => "Flat Best-Case (32x2x32)",
        }
    }

    pub fn dims(self) -> WorldDimensions {
        match self {
            Self::TerrainMedium => WorldDimensions::new(32, 2, 32),
            Self::TerrainLarge => WorldDimensions::new(64, 2, 64),
            Self::CavesDense => WorldDimensions::new(32, 4, 32),
            Self::FlatBest => WorldDimensions::new(32, 2, 32),
        }
    }

    pub fn gen_params(self) -> WorldGenParams {
        match self {
            Self::TerrainMedium | Self::TerrainLarge => WorldGenParams::default(),
            Self::CavesDense => WorldGenParams {
                seed: 1337,
                surface_scale: 0.006,
                cave_scale: 0.08,
                cave_threshold: 0.25,
                surface_amplitude: 45.0,
            },
            Self::FlatBest => WorldGenParams {
                seed: 1,
                surface_scale: 0.005,
                cave_scale: 0.06,
                cave_threshold: 0.0,
                surface_amplitude: 0.0,
            },
        }
    }

    pub fn bench_max_quads(self) -> usize {
        match self {
            Self::TerrainMedium => 18_000_000,
            Self::TerrainLarge => 38_000_000,
            Self::CavesDense => 28_000_000,
            Self::FlatBest => 12_000_000,
        }
    }
}

struct Racer {
    id: &'static str,
    name: &'static str,
    color: [f32; 3],
    lane_x: f32,
    mesher: Box<dyn Mesher>,
    /// Genuine `QuadData` produced by THIS racer's own `mesher.mesh()` on the lane display terrain
    lane_buffers: GpuWorldBuffers,
    /// 3D voxel nameplate floating over this lane's start gate
    label_buffers: GpuWorldBuffers,
    label_width_voxels: f32,
    verified_ok: bool,

    // Pure-mesh time-bank state
    time_bank: f64,
    completed_passes: usize,
    completed_chunks: usize,
    total_mesh_secs: f64,
    last_mesh_ms: f64,
    last_bench_quads: u32,
    visual_progress: f32,
    finished: bool,
    finish_rank: Option<usize>,
    finish_wall_secs: Option<f64>,
    victory_beacon_height: f32,
}

impl Racer {
    fn real_progress(&self, target_chunks: usize) -> f32 {
        if target_chunks == 0 {
            return 1.0;
        }
        (self.completed_chunks as f64 / target_chunks as f64).min(1.0) as f32
    }

    fn avg_mesh_ms(&self) -> f64 {
        if self.completed_passes == 0 {
            self.last_mesh_ms
        } else {
            (self.total_mesh_secs / self.completed_passes as f64) * 1000.0
        }
    }

    fn chunks_per_sec(&self) -> f64 {
        if self.total_mesh_secs <= 1e-9 {
            0.0
        } else {
            self.completed_chunks as f64 / self.total_mesh_secs
        }
    }
}

pub struct RaceArena {
    scenario: RaceScenario,
    bench_dims: WorldDimensions,
    lane_dims: WorldDimensions,
    bench_pipeline: WorldPipeline,
    racers: Vec<Racer>,

    unit_cube: GpuWorldBuffers,

    target_passes: usize,
    target_chunks: usize,
    budget_rate: f64, // pure mesh seconds granted per 1.0 real second to EVERY racer
    speed_multiplier: f64,
    paused: bool,
    race_elapsed_secs: f64,
    next_finish_rank: usize,
    frame_counter: usize,
    last_console_print: Instant,
}

impl RaceArena {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        registry: &[MesherRegistration],
        only_ids: Option<&[String]>,
        scenario: RaceScenario,
    ) -> Self {
        let selected: Vec<&MesherRegistration> = if let Some(ids) = only_ids {
            registry
                .iter()
                .filter(|r| ids.iter().any(|id| id == r.info.id))
                .collect()
        } else {
            registry.iter().collect()
        };
        assert!(
            !selected.is_empty(),
            "No meshers matched for Race Mode! Check --only ids."
        );

        let bench_dims = scenario.dims();
        let bench_chunks = bench_dims.total_chunks();
        let bench_max_quads = scenario.bench_max_quads();
        let gen_params = scenario.gen_params();

        let lane_dims = WorldDimensions::new(LANE_CHUNKS_X, LANE_CHUNKS_Y, LANE_CHUNKS_Z);
        let lane_chunks = lane_dims.total_chunks();
        let lane_max_quads = lane_chunks * 12_000;

        println!();
        println!("===============================================================");
        println!("  GREEDYMESH ARENA — 3D LIVE MESHER RACE");
        println!("  Scenario: {} ({} chunks)", scenario.title(), bench_chunks);
        println!(
            "  Racers:   {}",
            selected
                .iter()
                .map(|r| r.info.id)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!("===============================================================");

        // 1. Pre-generate shared benchmark world ONCE on GPU
        let bench_pipeline = WorldPipeline::new(
            device.clone(),
            queue.clone(),
            memory_allocator.clone(),
            bench_chunks,
            bench_max_quads,
        );
        bench_pipeline.generate_world_gpu(&bench_dims, &gen_params);

        // 2. Pre-generate shared display lane terrain ONCE on GPU (using same style)
        let lane_pipeline = WorldPipeline::new(
            device.clone(),
            queue.clone(),
            memory_allocator.clone(),
            lane_chunks,
            lane_max_quads,
        );
        let lane_gen_params = if scenario == RaceScenario::FlatBest {
            // Subtle rolling hills on display strip for 3D depth while benchmarking pure flat
            WorldGenParams {
                seed: 42,
                surface_scale: 0.008,
                cave_scale: 0.06,
                cave_threshold: 0.0,
                surface_amplitude: 12.0,
            }
        } else {
            gen_params
        };
        lane_pipeline.generate_world_gpu(&lane_dims, &lane_gen_params);
        let lane_raw_chunks = lane_pipeline.readback_raw_chunks(&lane_dims);

        let cb_alloc = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let ctx = bench_pipeline.mesher_context();
        let max_chunks_needed = bench_chunks.max(lane_chunks);
        let max_quads_needed = bench_max_quads.max(lane_max_quads);

        let n = selected.len();
        let mut racers = Vec::with_capacity(n);

        for (i, reg) in selected.iter().enumerate() {
            let mut mesher = (reg.create)(&ctx, max_chunks_needed, max_quads_needed);

            // Build THIS racer's own 3D lane geometry using its real `mesher.mesh()`
            lane_pipeline.poison_output_quads();
            let (lane_tmp, _dt, raw_q, _ovf) =
                lane_pipeline.mesh_gpu_buffer(&lane_dims, mesher.as_mut());

            let quads_cpu = lane_pipeline.readback_quads(lane_tmp.total_quads);
            let verify_report = verifier::verify_quads(
                &lane_raw_chunks,
                &lane_dims,
                &quads_cpu,
                raw_q,
                lane_max_quads,
            );
            let verified_ok = verify_report.passed;

            // Copy lane quads into a compact dedicated GPU buffer for this racer
            let dedicated_quads = copy_quads_to_dedicated_buffer(
                &device,
                &queue,
                &memory_allocator,
                &cb_alloc,
                &lane_tmp.quad_buffer,
                lane_tmp.total_quads,
            );

            let lane_buffers = GpuWorldBuffers {
                quad_buffer: dedicated_quads,
                chunk_positions_buffer: lane_tmp.chunk_positions_buffer.clone(),
                chunks_buffer: lane_tmp.chunks_buffer.clone(),
                sparse_page_table: None,
                face_ranges: None,
                total_quads: lane_tmp.total_quads,
                chunk_count: lane_tmp.chunk_count,
            };

            // Place Lane 0 on screen-left (+X when looking along +Z)
            let lane_x = ((n - 1 - i) as f32) * LANE_STRIDE;
            let color = LANE_COLORS[i % LANE_COLORS.len()];

            let label_str = if verified_ok {
                reg.info.id.to_uppercase()
            } else {
                format!("{} FAIL", reg.info.id.to_uppercase())
            };
            let (label_buffers, label_width_voxels) =
                build_voxel_text_mesh(&memory_allocator, &label_str);

            println!(
                "  Lane {}: [{}] {} | Lane quads: {} | Verify: {}",
                i + 1,
                reg.info.id,
                reg.info.name,
                lane_buffers.total_quads,
                verify_report.short_status()
            );

            racers.push(Racer {
                id: reg.info.id,
                name: reg.info.name,
                color,
                lane_x,
                mesher,
                lane_buffers,
                label_buffers,
                label_width_voxels,
                verified_ok,
                time_bank: 0.0,
                completed_passes: 0,
                completed_chunks: 0,
                total_mesh_secs: 0.0,
                last_mesh_ms: 0.0,
                last_bench_quads: 0,
                visual_progress: 0.0,
                finished: false,
                finish_rank: None,
                finish_wall_secs: None,
                victory_beacon_height: 0.0,
            });
        }

        let unit_cube = build_unit_cube_mesh(&memory_allocator);

        let mut arena = Self {
            scenario,
            bench_dims,
            lane_dims,
            bench_pipeline,
            racers,
            unit_cube,
            target_passes: 180,
            target_chunks: bench_chunks * 180,
            budget_rate: 0.01,
            speed_multiplier: 1.0,
            paused: false,
            race_elapsed_secs: 0.0,
            next_finish_rank: 1,
            frame_counter: 0,
            last_console_print: Instant::now(),
        };

        arena.calibrate_and_restart();
        arena
    }

    pub fn scenario(&self) -> RaceScenario {
        self.scenario
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        println!("Race {}", if self.paused { "PAUSED" } else { "RESUMED" });
    }

    pub fn adjust_speed(&mut self, factor: f64) {
        self.speed_multiplier = (self.speed_multiplier * factor).clamp(0.125, 8.0);
        println!("Race time-scale: {:.2}x", self.speed_multiplier);
    }

    /// Position camera to frame all parallel race lanes cleanly from start to finish arch.
    pub fn apply_overview_camera(&self, camera: &mut Camera) {
        let n = self.racers.len().max(1) as f32;
        let total_w = (n - 1.0) * LANE_STRIDE + LANE_WIDTH;
        let center_x = total_w * 0.5;

        let pos = Vec3::new(center_x, 210.0 + n * 34.0, -210.0 - n * 48.0);
        let target = Vec3::new(center_x, 12.0, TRACK_LEN * 0.44);
        let dir = (target - pos).normalize();

        camera.set_position(pos);
        camera.pitch = dir.y.asin();
        camera.yaw = dir.z.atan2(dir.x);
        camera.speed = 180.0;
    }

    /// Run warmup + calibration on the shared GPU world so the fastest mesher finishes
    /// the entire 3D highway in ~8 real seconds while every racer gets the exact same pure-mesh budget.
    pub fn calibrate_and_restart(&mut self) {
        let bench_chunks = self.bench_dims.total_chunks();
        let mut fastest_secs = f64::MAX;

        println!(
            "\nCalibrating pure meshing speeds on {}...",
            self.scenario.title()
        );

        for r in &mut self.racers {
            // 2 warmup passes
            for _ in 0..2 {
                let _ = self
                    .bench_pipeline
                    .mesh_gpu_buffer(&self.bench_dims, r.mesher.as_mut());
            }
            // 2 timed calibration passes (take min for clean steady-state estimate)
            let mut best = f64::MAX;
            let mut last_q = 0u32;
            for _ in 0..2 {
                let (_, dt, raw_q, _) = self
                    .bench_pipeline
                    .mesh_gpu_buffer(&self.bench_dims, r.mesher.as_mut());
                best = best.min(dt.as_secs_f64());
                last_q = raw_q;
            }
            r.last_mesh_ms = best * 1000.0;
            r.last_bench_quads = last_q;
            fastest_secs = fastest_secs.min(best);

            let cps = bench_chunks as f64 / best.max(1e-9);
            println!(
                "  {:<14} warmup: {:>6.2} ms  ({})",
                r.id,
                best * 1000.0,
                BenchmarkSystem::format_chunks_per_sec(cps)
            );
        }

        // Choose target passes so fastest racer completes ~160-240 real meshes over TARGET_RACE_SECS
        // while keeping average per-frame GPU meshing overhead low (~0.3-1.5 ms/frame).
        let fastest_secs = fastest_secs.max(1e-5);
        let desired_passes = ((0.08 / fastest_secs).round() as usize).clamp(40, 240);
        self.target_passes = desired_passes;
        self.target_chunks = desired_passes * bench_chunks;
        self.budget_rate = (desired_passes as f64 * fastest_secs) / TARGET_RACE_SECS;

        for r in &mut self.racers {
            r.time_bank = 0.0;
            r.completed_passes = 0;
            r.completed_chunks = 0;
            r.total_mesh_secs = 0.0;
            r.visual_progress = 0.0;
            r.finished = false;
            r.finish_rank = None;
            r.finish_wall_secs = None;
            r.victory_beacon_height = 0.0;
        }

        self.race_elapsed_secs = 0.0;
        self.next_finish_rank = 1;
        self.frame_counter = 0;
        self.paused = false;
        self.last_console_print = Instant::now();

        println!(
            "\n>>> RACE STARTED! Goal: {} chunks ({} passes of {} ch) | Pure-mesh rate: {:.2} ms/real-sec <<<\n",
            self.target_chunks,
            self.target_passes,
            bench_chunks,
            self.budget_rate * 1000.0
        );
    }

    /// Advance the race using strictly pure `mesher.mesh()` timing and the fair time-bank.
    /// Caller should wait for previous frame rendering to finish before calling `step`
    /// so rendering work never bleeds into pure meshing measurements.
    pub fn step(&mut self, delta_time: f32) {
        // Clamp dt so a single slow CPU mesher frame never grants a huge bonus burst
        let real_dt = (delta_time as f64).clamp(0.0005, 0.033);
        let any_racing = self.racers.iter().any(|r| !r.finished);

        if !self.paused && any_racing {
            self.race_elapsed_secs += real_dt;
            let slice = real_dt * self.budget_rate * self.speed_multiplier;
            let bench_chunks = self.bench_dims.total_chunks();
            let n = self.racers.len();
            let start_idx = self.frame_counter % n.max(1);
            self.frame_counter += 1;

            let mut newly_finished = false;

            for offset in 0..n {
                let idx = (start_idx + offset) % n;
                let r = &mut self.racers[idx];
                if r.finished {
                    continue;
                }

                r.time_bank += slice;

                // Execute real GPU/CPU meshes strictly within this racer's pure-mesh time bank
                while r.time_bank > 0.0 && !r.finished {
                    let (_, mesh_time, raw_q, _) = self
                        .bench_pipeline
                        .mesh_gpu_buffer(&self.bench_dims, r.mesher.as_mut());
                    let dt_s = mesh_time.as_secs_f64();

                    r.time_bank -= dt_s;
                    r.total_mesh_secs += dt_s;
                    r.completed_passes += 1;
                    r.completed_chunks += bench_chunks;
                    r.last_mesh_ms = dt_s * 1000.0;
                    r.last_bench_quads = raw_q;

                    if r.completed_chunks >= self.target_chunks {
                        r.finished = true;
                        r.finish_rank = Some(self.next_finish_rank);
                        r.finish_wall_secs = Some(self.race_elapsed_secs);
                        self.next_finish_rank += 1;
                        newly_finished = true;
                    }

                    // Keep UI responsive when a slow CPU baseline is in the race:
                    // at most 1 slow call per frame; negative time_bank carries over fairly.
                    if dt_s >= 0.004 {
                        break;
                    }
                }
            }

            if newly_finished || self.last_console_print.elapsed() >= Duration::from_millis(1500) {
                self.print_ascii_standings();
                self.last_console_print = Instant::now();
            }
        }

        // Smooth visual easing strictly up to real completed progress (never ahead of real work)
        let ease = 1.0 - (-22.0 * delta_time.min(0.05)).exp();
        for r in &mut self.racers {
            let target = r.real_progress(self.target_chunks);
            r.visual_progress += (target - r.visual_progress) * ease;
            if (target - r.visual_progress).abs() < 0.0005 {
                r.visual_progress = target;
            }
            if r.finished {
                let target_h = if r.finish_rank == Some(1) {
                    180.0
                } else {
                    95.0
                };
                r.victory_beacon_height += (target_h - r.victory_beacon_height)
                    * (1.0 - (-4.5 * delta_time.min(0.05)).exp());
            }
        }
    }

    pub fn print_ascii_standings(&self) {
        println!();
        println!(
            "--- RACE STANDINGS: {} | Goal: {} ch ---",
            self.scenario.title(),
            self.target_chunks
        );

        let bar_w = 36usize;
        for r in &self.racers {
            let pct = r.real_progress(self.target_chunks);
            let filled = ((pct * bar_w as f32).round() as usize).min(bar_w);
            let bar: String = "#".repeat(filled) + &".".repeat(bar_w - filled);
            let rank_str = match r.finish_rank {
                Some(1) => " #1 WINNER!".to_string(),
                Some(k) => format!(" #{} DONE", k),
                None => String::new(),
            };
            let cps = r.chunks_per_sec();
            println!(
                "  {:<13} [{}] {:>5.1}% | {:>6.2}ms | {:>12}{}",
                r.id,
                bar,
                pct * 100.0,
                r.avg_mesh_ms(),
                BenchmarkSystem::format_chunks_per_sec(cps),
                rank_str
            );
        }
    }

    pub fn title_string(&self, fps: u32) -> String {
        let parts: Vec<String> = self
            .racers
            .iter()
            .map(|r| {
                let pct = r.real_progress(self.target_chunks) * 100.0;
                let cps = r.chunks_per_sec();
                let badge = if r.finish_rank == Some(1) { " *" } else { "" };
                format!(
                    "{}:{:.0}%({}){}",
                    r.id,
                    pct,
                    BenchmarkSystem::format_chunks_per_sec(cps),
                    badge
                )
            })
            .collect();

        format!(
            "RACE [{}] {} | {} | FPS:{}",
            self.scenario.title(),
            if self.paused { "[PAUSED]" } else { "" },
            parts.join(" | "),
            fps
        )
    }

    /// Build all 3D render batches for the Race Stadium (drawn in a single Vulkan render pass).
    pub fn build_render_batches(&self, camera: &Camera, ao_enabled: bool) -> Vec<RenderBatch<'_>> {
        let view = camera.view_matrix().to_cols_array_2d();
        let projection = camera.projection_matrix().to_cols_array_2d();
        let (camera_pos, camera_pos_lo) = camera.pos_hi_lo();

        let mut lane_world_info = self.lane_dims.to_gpu();
        lane_world_info.ao_enabled = if ao_enabled { 1 } else { 0 };

        let prop_world_info = WorldInfoGpu {
            size_x: 1,
            size_y: 1,
            size_z: 1,
            ao_enabled: 0,
        };

        let make_mvp = |model: Mat4, tint: [f32; 4], clip: [f32; 4]| vs::MVP_Data {
            model: model.to_cols_array_2d(),
            view,
            projection,
            camera_pos,
            tint_color: tint,
            clip_params: clip,
            camera_pos_lo,
        };

        let n = self.racers.len();
        let total_w = ((n.saturating_sub(1)) as f32) * LANE_STRIDE + LANE_WIDTH;
        let mut batches = Vec::with_capacity(n * 8 + 16);

        // 1. Stadium ground apron + distance lines (25%, 50%, 75%)
        batches.push(RenderBatch {
            mvp: make_mvp(
                Mat4::from_scale_rotation_translation(
                    Vec3::new(total_w + 80.0, 2.0, TRACK_LEN + 100.0),
                    Quat::IDENTITY,
                    Vec3::new(-40.0, -4.0, -50.0),
                ),
                [0.14, 0.16, 0.20, 0.25],
                [-1.0, 0.0, 0.0, 0.0],
            ),
            buffers: &self.unit_cube,
            world_info: prop_world_info,
        });

        // Start line (bright white)
        batches.push(RenderBatch {
            mvp: make_mvp(
                Mat4::from_scale_rotation_translation(
                    Vec3::new(total_w + 30.0, 1.5, 4.0),
                    Quat::IDENTITY,
                    Vec3::new(-15.0, -1.8, -4.0),
                ),
                [0.95, 0.95, 0.98, 0.75],
                [-1.0, 0.0, 0.0, 0.0],
            ),
            buffers: &self.unit_cube,
            world_info: prop_world_info,
        });

        // 25%, 50%, 75% distance marker lines across all lanes
        for &frac in &[0.25f32, 0.50, 0.75] {
            let z = TRACK_LEN * frac;
            batches.push(RenderBatch {
                mvp: make_mvp(
                    Mat4::from_scale_rotation_translation(
                        Vec3::new(total_w + 24.0, 1.2, 3.0),
                        Quat::IDENTITY,
                        Vec3::new(-12.0, -1.8, z - 1.5),
                    ),
                    [0.55, 0.60, 0.70, 0.55],
                    [-1.0, 0.0, 0.0, 0.0],
                ),
                buffers: &self.unit_cube,
                world_info: prop_world_info,
            });
        }

        // Finish Arch pillars + checkered crossbar at Z = TRACK_LEN
        let arch_h = 115.0;
        let arch_z = TRACK_LEN;
        for &pillar_x in &[-22.0f32, total_w + 10.0] {
            batches.push(RenderBatch {
                mvp: make_mvp(
                    Mat4::from_scale_rotation_translation(
                        Vec3::new(12.0, arch_h, 12.0),
                        Quat::IDENTITY,
                        Vec3::new(pillar_x, -2.0, arch_z - 6.0),
                    ),
                    [0.92, 0.92, 0.95, 0.45],
                    [-1.0, 0.0, 0.0, 0.0],
                ),
                buffers: &self.unit_cube,
                world_info: prop_world_info,
            });
        }
        // Checkered finish arch beam (alternating dark/white blocks)
        let seg_w = 24.0;
        let num_segs = ((total_w + 44.0) / seg_w).ceil() as usize;
        for s in 0..num_segs {
            let sx = -22.0 + s as f32 * seg_w;
            let w = seg_w.min(total_w + 22.0 - sx);
            if w <= 0.1 {
                continue;
            }
            let c = if s % 2 == 0 {
                [0.98, 0.98, 1.0, 0.85]
            } else {
                [0.10, 0.10, 0.14, 0.40]
            };
            batches.push(RenderBatch {
                mvp: make_mvp(
                    Mat4::from_scale_rotation_translation(
                        Vec3::new(w, 12.0, 10.0),
                        Quat::IDENTITY,
                        Vec3::new(sx, arch_h - 10.0, arch_z - 5.0),
                    ),
                    c,
                    [-1.0, 0.0, 0.0, 0.0],
                ),
                buffers: &self.unit_cube,
                world_info: prop_world_info,
            });
        }
        // Finish ground line
        batches.push(RenderBatch {
            mvp: make_mvp(
                Mat4::from_scale_rotation_translation(
                    Vec3::new(total_w + 30.0, 1.8, 8.0),
                    Quat::IDENTITY,
                    Vec3::new(-15.0, -1.6, arch_z - 4.0),
                ),
                [1.0, 0.86, 0.22, 0.85],
                [-1.0, 0.0, 0.0, 0.0],
            ),
            buffers: &self.unit_cube,
            world_info: prop_world_info,
        });

        // 2. Per-racer lane floor, growing 3D terrain, glowing frontier bar, 3D nameplate, victory beacon
        for r in &self.racers {
            let [cr, cg, cb] = r.color;
            let reveal_z = r.visual_progress * TRACK_LEN;

            // Colored lane rail borders along full track length
            for &rail_x in &[r.lane_x - 3.5, r.lane_x + LANE_WIDTH + 0.5] {
                batches.push(RenderBatch {
                    mvp: make_mvp(
                        Mat4::from_scale_rotation_translation(
                            Vec3::new(3.0, 2.5, TRACK_LEN),
                            Quat::IDENTITY,
                            Vec3::new(rail_x, -2.0, 0.0),
                        ),
                        [cr * 0.75, cg * 0.75, cb * 0.75, 0.55],
                        [-1.0, 0.0, 0.0, 0.0],
                    ),
                    buffers: &self.unit_cube,
                    world_info: prop_world_info,
                });
            }

            // Progress floor glow strip under built terrain
            if reveal_z > 0.5 {
                batches.push(RenderBatch {
                    mvp: make_mvp(
                        Mat4::from_scale_rotation_translation(
                            Vec3::new(LANE_WIDTH, 1.5, reveal_z),
                            Quat::IDENTITY,
                            Vec3::new(r.lane_x, -2.2, 0.0),
                        ),
                        [cr * 0.55, cg * 0.55, cb * 0.55, 0.40],
                        [-1.0, 0.0, 0.0, 0.0],
                    ),
                    buffers: &self.unit_cube,
                    world_info: prop_world_info,
                });
            }

            // THE REAL GREEDY-MESHED 3D TERRAIN LANE (progressively revealed up to `reveal_z`)
            if reveal_z > 0.1 {
                let glow_strength = if r.finished { 0.0 } else { 0.95 };
                batches.push(RenderBatch {
                    mvp: make_mvp(
                        Mat4::from_translation(Vec3::new(r.lane_x, 0.0, 0.0)),
                        [0.35 + cr * 0.65, 0.35 + cg * 0.65, 0.35 + cb * 0.65, 0.0],
                        [reveal_z, 26.0, glow_strength, 0.0],
                    ),
                    buffers: &r.lane_buffers,
                    world_info: lane_world_info,
                });
            }

            // Bright moving "builder laser frontier" bar at Z = reveal_z
            if !r.finished {
                batches.push(RenderBatch {
                    mvp: make_mvp(
                        Mat4::from_scale_rotation_translation(
                            Vec3::new(LANE_WIDTH + 6.0, 5.0, 5.0),
                            Quat::IDENTITY,
                            Vec3::new(r.lane_x - 3.0, 1.0, reveal_z - 2.5),
                        ),
                        [
                            (cr + 0.5).min(1.0),
                            (cg + 0.5).min(1.0),
                            (cb + 0.5).min(1.0),
                            0.95,
                        ],
                        [-1.0, 0.0, 0.0, 0.0],
                    ),
                    buffers: &self.unit_cube,
                    world_info: prop_world_info,
                });
            }

            // Giant 3D Voxel Nameplate hovering over the lane's start gate
            let label_scale = (LANE_WIDTH * 0.92 / r.label_width_voxels.max(1.0)).clamp(1.2, 3.2);
            let label_world_w = r.label_width_voxels * label_scale;
            let label_x = r.lane_x + (LANE_WIDTH - label_world_w) * 0.5;
            let label_color = if !r.verified_ok {
                [1.0, 0.22, 0.22, 0.95]
            } else if r.finish_rank == Some(1) {
                [1.0, 0.88, 0.25, 0.95]
            } else {
                [
                    (cr + 0.25).min(1.0),
                    (cg + 0.25).min(1.0),
                    (cb + 0.25).min(1.0),
                    0.90,
                ]
            };
            batches.push(RenderBatch {
                mvp: make_mvp(
                    Mat4::from_scale_rotation_translation(
                        Vec3::new(label_scale, label_scale, label_scale * 1.4),
                        Quat::IDENTITY,
                        Vec3::new(label_x, 58.0, -18.0),
                    ),
                    label_color,
                    [-1.0, 0.0, 0.0, 0.0],
                ),
                buffers: &r.label_buffers,
                world_info: prop_world_info,
            });

            // Rising 3D Victory Beacon / Pillar behind finish line when racer finishes
            if r.victory_beacon_height > 1.0 {
                let beacon_color = if r.finish_rank == Some(1) {
                    [1.0, 0.84, 0.16, 0.92] // Gold for #1 winner
                } else {
                    [cr, cg, cb, 0.80]
                };
                batches.push(RenderBatch {
                    mvp: make_mvp(
                        Mat4::from_scale_rotation_translation(
                            Vec3::new(26.0, r.victory_beacon_height, 26.0),
                            Quat::IDENTITY,
                            Vec3::new(r.lane_x + LANE_WIDTH * 0.5 - 13.0, -2.0, TRACK_LEN + 14.0),
                        ),
                        beacon_color,
                        [-1.0, 0.0, 0.0, 0.0],
                    ),
                    buffers: &self.unit_cube,
                    world_info: prop_world_info,
                });
            }
        }

        batches
    }
}

fn copy_quads_to_dedicated_buffer(
    device: &Arc<Device>,
    queue: &Arc<Queue>,
    memory_allocator: &Arc<StandardMemoryAllocator>,
    cb_alloc: &Arc<StandardCommandBufferAllocator>,
    src: &Subbuffer<[QuadData]>,
    quad_count: u32,
) -> Subbuffer<[QuadData]> {
    let count = (quad_count as u64).max(1);
    let dst: Subbuffer<[QuadData]> = Buffer::new_slice(
        memory_allocator.clone(),
        BufferCreateInfo {
            usage: BufferUsage::VERTEX_BUFFER | BufferUsage::TRANSFER_DST,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
            ..Default::default()
        },
        count,
    )
    .unwrap();

    if quad_count > 0 {
        let mut builder = AutoCommandBufferBuilder::primary(
            cb_alloc.clone(),
            queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        builder
            .copy_buffer(CopyBufferInfo::buffers(
                src.clone().slice(0..quad_count as u64),
                dst.clone().slice(0..quad_count as u64),
            ))
            .unwrap();
        let cb = builder.build().unwrap();
        let future = sync::now(device.clone())
            .then_execute(queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();
    }

    dst
}

fn build_unit_cube_mesh(memory_allocator: &Arc<StandardMemoryAllocator>) -> GpuWorldBuffers {
    let mut quads = Vec::with_capacity(6);
    for face in 0u32..6 {
        quads.push(QuadData::new(0, 0, 0, 1, 1, face, 0));
    }
    upload_static_quad_mesh(
        memory_allocator,
        &quads,
        &[ChunkGpuData::new([0.0, 0.0, 0.0], 0.0)],
    )
}

fn upload_static_quad_mesh(
    memory_allocator: &Arc<StandardMemoryAllocator>,
    quads: &[QuadData],
    chunk_positions: &[ChunkGpuData],
) -> GpuWorldBuffers {
    let quad_slice = if quads.is_empty() {
        vec![QuadData::default()]
    } else {
        quads.to_vec()
    };

    let quad_buffer = Buffer::from_iter(
        memory_allocator.clone(),
        BufferCreateInfo {
            usage: BufferUsage::VERTEX_BUFFER,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
            ..Default::default()
        },
        quad_slice,
    )
    .unwrap();

    let chunk_positions_buffer = Buffer::from_iter(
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
        chunk_positions.iter().copied(),
    )
    .unwrap();

    // Minimal dummy chunks buffer (AO disabled for props)
    let chunks_buffer = Buffer::from_iter(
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
        vec![0u32; 1024],
    )
    .unwrap();

    GpuWorldBuffers {
        quad_buffer,
        chunk_positions_buffer,
        chunks_buffer,
        sparse_page_table: None,
        face_ranges: None,
        total_quads: quads.len() as u32,
        chunk_count: chunk_positions.len() as u32,
    }
}

/// Build a 3D voxel text banner oriented to read left-to-right when viewed from `-Z` looking `+Z`.
fn build_voxel_text_mesh(
    memory_allocator: &Arc<StandardMemoryAllocator>,
    text: &str,
) -> (GpuWorldBuffers, f32) {
    let chars: Vec<char> = text.chars().take(20).collect();
    let total_w = (chars.len() * 6).saturating_sub(1).max(1);
    let num_chunks_x = (total_w + 31) / 32;

    let mut positions = Vec::with_capacity(num_chunks_x);
    for cx in 0..num_chunks_x {
        positions.push(ChunkGpuData::new([(cx * 32) as f32, 0.0, 0.0], 0.0));
    }

    let mut quads = Vec::new();

    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph_5x7(ch);
        for (row_idx, &bits) in rows.iter().enumerate() {
            let y = (6 - row_idx) as u32;
            for col in 0..5usize {
                if (bits & (1u8 << (4 - col))) != 0 {
                    // Flip X so text reads left-to-right when camera is at -Z looking toward +Z
                    let px = (total_w - 1) - (ci * 6 + col);
                    let chunk_idx = (px / 32) as u32;
                    let lx = (px % 32) as u32;
                    for face in 0u32..6 {
                        quads.push(QuadData::new(lx, y, 0, 1, 1, face, chunk_idx));
                    }
                }
            }
        }
    }

    (
        upload_static_quad_mesh(memory_allocator, &quads, &positions),
        total_w as f32,
    )
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '/' => [
            0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000,
        ],
        _ => [0; 7],
    }
}
