// bench.rs — Real-time performance & memory monitoring for interactive viewer

use std::collections::VecDeque;
use std::time::{Duration, Instant};
use vulkano::device::Device;

#[derive(Clone, Debug)]
pub struct GenerationStats {
    pub mesher_name: String,
    pub worldgen_time: Duration,
    pub positions_time: Duration,
    pub meshing_time: Duration,
    pub total_time: Duration,
    pub chunk_count: usize,
    pub quad_count: u32,
    pub chunks_per_sec: f64,
    pub quads_per_chunk: f32,
}

#[derive(Clone, Debug)]
pub struct MemoryStats {
    pub chunks_vram_mb: f64,
    pub quads_vram_mb: f64,
    pub positions_vram_mb: f64,
    pub mesher_extra_vram_mb: f64,
    pub tracked_vram_mb: f64,
    pub cpu_chunks_mb: f64,

    pub chunks_allocated_mb: f64,
    pub quads_allocated_mb: f64,
    pub positions_allocated_mb: f64,
    pub total_allocated_mb: f64,

    pub heaps: Vec<HeapInfo>,
}

#[derive(Clone, Debug)]
pub struct HeapInfo {
    pub index: usize,
    pub size_mb: f64,
    pub flags: String,
}

#[derive(Clone, Debug, Default)]
pub struct FrameTimings {
    pub gpu_wait_ms: f64,
    pub sun_update_ms: f64,
    pub animation_ms: f64,
    pub mesh_only_ms: f64,
    pub shadow_submit_ms: f64,
    pub render_submit_ms: f64,
    pub present_ms: f64,
    pub total_cpu_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BufferSizes {
    pub chunks_bytes: u64,
    pub quads_bytes: u64,
    pub positions_bytes: u64,
    pub mesher_extra_bytes: u64,
    pub swapchain_bytes: u64,
    pub depth_bytes: u64,
}

pub struct BenchmarkSystem {
    frame_times: Vec<Duration>,
    frame_start: Instant,
    fps_timer: Instant,
    frame_count: u32,
    current_fps: u32,

    last_gen_stats: Option<GenerationStats>,
    last_mem_stats: Option<MemoryStats>,
    buffer_sizes: BufferSizes,

    // Rolling pure-meshing stats (strictly `mesher.mesh()`, excluding worldgen / anim / upload / render)
    mesh_history: VecDeque<(Duration, usize)>,
    max_mesh_history: usize,
    last_mesh_mesher: String,
    last_mesh_quads: u32,

    max_history: usize,

    phase_timer: Instant,
    current_timings: FrameTimings,
    timing_history: VecDeque<FrameTimings>,
    timing_print_timer: Instant,
    timing_print_interval: f32,
}

impl BenchmarkSystem {
    pub fn new() -> Self {
        Self {
            frame_times: Vec::with_capacity(120),
            frame_start: Instant::now(),
            fps_timer: Instant::now(),
            frame_count: 0,
            current_fps: 0,
            last_gen_stats: None,
            last_mem_stats: None,
            buffer_sizes: BufferSizes::default(),
            mesh_history: VecDeque::with_capacity(60),
            max_mesh_history: 60,
            last_mesh_mesher: String::new(),
            last_mesh_quads: 0,
            max_history: 120,

            phase_timer: Instant::now(),
            current_timings: FrameTimings::default(),
            timing_history: VecDeque::with_capacity(120),
            timing_print_timer: Instant::now(),
            timing_print_interval: 3.0,
        }
    }

    pub fn format_chunks_per_sec(cps: f64) -> String {
        if cps >= 1_000_000_000.0 {
            format!("{:.2}B ch/s", cps / 1_000_000_000.0)
        } else if cps >= 1_000_000.0 {
            format!("{:.2}M ch/s", cps / 1_000_000.0)
        } else if cps >= 1_000.0 {
            format!("{:.2}K ch/s", cps / 1_000.0)
        } else {
            format!("{:.0} ch/s", cps)
        }
    }

    pub fn format_voxel_count(voxels: u64) -> String {
        Self::format_voxel_count_f64(voxels as f64)
    }

    pub fn format_voxel_count_f64(voxels: f64) -> String {
        if !voxels.is_finite() || voxels <= 0.0 {
            return "0".to_string();
        }
        if voxels >= 1e33 {
            format!("{:.2e}", voxels)
        } else if voxels >= 1e30 {
            format!("{:.2}Q", voxels / 1e30)
        } else if voxels >= 1e27 {
            format!("{:.2}R", voxels / 1e27)
        } else if voxels >= 1e24 {
            format!("{:.2}Y", voxels / 1e24)
        } else if voxels >= 1e21 {
            format!("{:.2}Z", voxels / 1e21)
        } else if voxels >= 1e18 {
            format!("{:.2}E", voxels / 1e18)
        } else if voxels >= 1e15 {
            format!("{:.2}P", voxels / 1e15)
        } else if voxels >= 1e12 {
            format!("{:.2}T", voxels / 1e12)
        } else if voxels >= 1e9 {
            format!("{:.2}B", voxels / 1e9)
        } else if voxels >= 1e6 {
            format!("{:.2}M", voxels / 1e6)
        } else if voxels >= 1e3 {
            format!("{:.2}K", voxels / 1e3)
        } else {
            format!("{:.0}", voxels)
        }
    }

    pub fn reset_mesh_history(&mut self) {
        self.mesh_history.clear();
    }

    /// Record a pure meshing execution (strictly `mesher.mesh()`, excluding worldgen,
    /// animation updates, CPU->GPU uploads, positions, shadows, and rendering).
    pub fn record_mesh_only(
        &mut self,
        mesher_name: &str,
        meshing: Duration,
        chunk_count: usize,
        quad_count: u32,
    ) {
        self.current_timings.mesh_only_ms = meshing.as_secs_f64() * 1000.0;
        self.last_mesh_mesher = mesher_name.to_string();
        self.last_mesh_quads = quad_count;

        self.mesh_history.push_back((meshing, chunk_count));
        if self.mesh_history.len() > self.max_mesh_history {
            self.mesh_history.pop_front();
        }
    }

    /// Returns `(avg_mesh_ms, pure_chunks_per_sec, last_chunk_count, sample_count)`.
    pub fn pure_mesh_stats(&self) -> Option<(f64, f64, usize, usize)> {
        if self.mesh_history.is_empty() {
            return None;
        }
        let samples = self.mesh_history.len();
        let total_secs: f64 = self.mesh_history.iter().map(|(d, _)| d.as_secs_f64()).sum();
        let total_chunks: f64 = self.mesh_history.iter().map(|(_, c)| *c as f64).sum();
        let last_chunks = self.mesh_history.back().map(|(_, c)| *c).unwrap_or(0);
        let avg_ms = (total_secs / samples as f64) * 1000.0;
        let cps = total_chunks / total_secs.max(1e-9);
        Some((avg_ms, cps, last_chunks, samples))
    }

    pub fn begin_frame(&mut self) {
        self.frame_start = Instant::now();
        self.current_timings = FrameTimings::default();
    }

    pub fn current_fps(&self) -> u32 {
        self.current_fps
    }

    pub fn end_frame_with_print(&mut self, print_periodic: bool) {
        let frame_time = self.frame_start.elapsed();
        self.current_timings.total_cpu_ms = frame_time.as_secs_f64() * 1000.0;

        self.frame_times.push(frame_time);
        if self.frame_times.len() > self.max_history {
            self.frame_times.remove(0);
        }

        self.timing_history.push_back(self.current_timings.clone());
        if self.timing_history.len() > self.max_history {
            self.timing_history.pop_front();
        }

        self.frame_count += 1;
        if self.fps_timer.elapsed().as_secs_f32() >= 1.0 {
            self.current_fps = self.frame_count;
            self.frame_count = 0;
            self.fps_timer = Instant::now();
        }

        if print_periodic && self.timing_print_timer.elapsed().as_secs_f32() >= self.timing_print_interval {
            self.print_phase_timings();
            self.timing_print_timer = Instant::now();
        }
    }

    pub fn end_frame(&mut self) {
        self.end_frame_with_print(true);
    }

    pub fn begin_phase(&mut self) {
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_gpu_wait(&mut self) {
        self.current_timings.gpu_wait_ms += self.phase_timer.elapsed().as_secs_f64() * 1000.0;
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_sun(&mut self) {
        self.current_timings.sun_update_ms = self.phase_timer.elapsed().as_secs_f64() * 1000.0;
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_animation(&mut self) {
        self.current_timings.animation_ms = self.phase_timer.elapsed().as_secs_f64() * 1000.0;
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_shadow(&mut self) {
        self.current_timings.shadow_submit_ms = self.phase_timer.elapsed().as_secs_f64() * 1000.0;
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_render(&mut self) {
        self.current_timings.render_submit_ms = self.phase_timer.elapsed().as_secs_f64() * 1000.0;
        self.phase_timer = Instant::now();
    }

    pub fn end_phase_present(&mut self) {
        self.current_timings.present_ms = self.phase_timer.elapsed().as_secs_f64() * 1000.0;
    }

    fn avg_timings(&self) -> FrameTimings {
        if self.timing_history.is_empty() {
            return FrameTimings::default();
        }
        let n = self.timing_history.len() as f64;
        let mut avg = FrameTimings::default();
        for t in &self.timing_history {
            avg.gpu_wait_ms += t.gpu_wait_ms;
            avg.sun_update_ms += t.sun_update_ms;
            avg.animation_ms += t.animation_ms;
            avg.mesh_only_ms += t.mesh_only_ms;
            avg.shadow_submit_ms += t.shadow_submit_ms;
            avg.render_submit_ms += t.render_submit_ms;
            avg.present_ms += t.present_ms;
            avg.total_cpu_ms += t.total_cpu_ms;
        }
        avg.gpu_wait_ms /= n;
        avg.sun_update_ms /= n;
        avg.animation_ms /= n;
        avg.mesh_only_ms /= n;
        avg.shadow_submit_ms /= n;
        avg.render_submit_ms /= n;
        avg.present_ms /= n;
        avg.total_cpu_ms /= n;
        avg
    }

    fn print_phase_timings(&self) {
        let avg = self.avg_timings();
        let total = avg.total_cpu_ms.max(0.001);

        println!();
        println!(
            "Frame breakdown (avg {:.1}ms = {} FPS):",
            total, self.current_fps
        );
        println!(
            "   GPU wait:  {:>6.2}ms ({:>4.1}%)",
            avg.gpu_wait_ms,
            avg.gpu_wait_ms / total * 100.0
        );
        println!(
            "   Shadow:    {:>6.2}ms ({:>4.1}%)",
            avg.shadow_submit_ms,
            avg.shadow_submit_ms / total * 100.0
        );
        println!(
            "   Render:    {:>6.2}ms ({:>4.1}%)",
            avg.render_submit_ms,
            avg.render_submit_ms / total * 100.0
        );
        println!(
            "   Present:   {:>6.2}ms ({:>4.1}%)",
            avg.present_ms,
            avg.present_ms / total * 100.0
        );
        if avg.animation_ms > 0.01 {
            let anim_other_ms = (avg.animation_ms - avg.mesh_only_ms).max(0.0);
            println!(
                "   Anim/Upd:  {:>6.2}ms ({:>4.1}%)  [anim + upload, excl. mesh]",
                anim_other_ms,
                anim_other_ms / total * 100.0
            );
            if let Some((mesh_ms, cps, chunks, _)) = self.pure_mesh_stats() {
                println!(
                    "   Meshing:   {:>6.2}ms ({:>4.1}%)  => {} ({} chunks, mesh only)",
                    mesh_ms,
                    avg.mesh_only_ms / total * 100.0,
                    Self::format_chunks_per_sec(cps),
                    chunks
                );
            }
        } else if let Some((mesh_ms, cps, chunks, _)) = self.pure_mesh_stats() {
            println!(
                "   Mesh only: {:>6.2}ms          => {} ({} chunks, excl. all other steps)",
                mesh_ms,
                Self::format_chunks_per_sec(cps),
                chunks
            );
        }
        println!("   Total:     {:>6.2}ms", total);
    }

    pub fn avg_frame_time_ms(&self) -> f64 {
        if self.frame_times.is_empty() {
            return 0.0;
        }
        let sum: Duration = self.frame_times.iter().sum();
        sum.as_secs_f64() * 1000.0 / self.frame_times.len() as f64
    }

    pub fn worst_frame_time_ms(&self) -> f64 {
        self.frame_times
            .iter()
            .max()
            .map(|d| d.as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    pub fn best_frame_time_ms(&self) -> f64 {
        self.frame_times
            .iter()
            .min()
            .map(|d| d.as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    pub fn p99_frame_time_ms(&self) -> f64 {
        if self.frame_times.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<_> = self
            .frame_times
            .iter()
            .map(|d| d.as_secs_f64() * 1000.0)
            .collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = (sorted.len() as f64 * 0.99) as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    pub fn record_generation(
        &mut self,
        mesher_name: &str,
        worldgen: Duration,
        positions: Duration,
        meshing: Duration,
        chunk_count: usize,
        quad_count: u32,
    ) {
        let total = worldgen + positions + meshing;
        self.last_gen_stats = Some(GenerationStats {
            mesher_name: mesher_name.to_string(),
            worldgen_time: worldgen,
            positions_time: positions,
            meshing_time: meshing,
            total_time: total,
            chunk_count,
            quad_count,
            chunks_per_sec: chunk_count as f64 / meshing.as_secs_f64().max(1e-9),
            quads_per_chunk: quad_count as f32 / chunk_count.max(1) as f32,
        });
        self.reset_mesh_history();
        self.record_mesh_only(mesher_name, meshing, chunk_count, quad_count);
    }

    pub fn record_buffer_sizes(
        &mut self,
        max_chunks: usize,
        max_total_quads: usize,
        mesher_extra_bytes: u64,
        swapchain_extent: [u32; 2],
        swapchain_image_count: usize,
    ) {
        self.buffer_sizes = BufferSizes {
            chunks_bytes: (max_chunks * 1024 * 4) as u64,
            quads_bytes: (max_total_quads * 8) as u64,
            positions_bytes: (max_chunks * 16) as u64,
            mesher_extra_bytes,
            swapchain_bytes: (swapchain_extent[0] as u64)
                * (swapchain_extent[1] as u64)
                * 4
                * swapchain_image_count as u64,
            depth_bytes: (swapchain_extent[0] as u64) * (swapchain_extent[1] as u64) * 4,
        };
    }

    pub fn record_memory(
        &mut self,
        chunk_count: usize,
        quad_count: u32,
        cpu_chunks: bool,
        max_chunks: usize,
        max_total_quads: usize,
        mesher_extra_bytes: u64,
    ) {
        let chunks_used = chunk_count * 1024 * 4;
        let quads_used = quad_count as usize * 8;
        let positions_used = chunk_count * 16;

        let chunks_alloc = max_chunks * 1024 * 4;
        let quads_alloc = max_total_quads * 8;
        let positions_alloc = max_chunks * 16;

        let cpu_bytes = if cpu_chunks { chunks_used } else { 0 };

        let tracked_total = chunks_used + quads_used + positions_used + mesher_extra_bytes as usize;
        let allocated_total = chunks_alloc
            + quads_alloc
            + positions_alloc
            + mesher_extra_bytes as usize
            + self.buffer_sizes.swapchain_bytes as usize
            + self.buffer_sizes.depth_bytes as usize;

        self.last_mem_stats = Some(MemoryStats {
            chunks_vram_mb: bytes_to_mb(chunks_used),
            quads_vram_mb: bytes_to_mb(quads_used),
            positions_vram_mb: bytes_to_mb(positions_used),
            mesher_extra_vram_mb: bytes_to_mb(mesher_extra_bytes as usize),
            tracked_vram_mb: bytes_to_mb(tracked_total),
            cpu_chunks_mb: bytes_to_mb(cpu_bytes),

            chunks_allocated_mb: bytes_to_mb(chunks_alloc),
            quads_allocated_mb: bytes_to_mb(quads_alloc),
            positions_allocated_mb: bytes_to_mb(positions_alloc),
            total_allocated_mb: bytes_to_mb(allocated_total),

            heaps: Vec::new(),
        });
    }

    pub fn query_vulkan_heaps(&mut self, device: &Device) {
        let physical = device.physical_device();
        let mem_props = physical.memory_properties();

        let mut heaps = Vec::new();
        for (i, heap) in mem_props.memory_heaps.iter().enumerate() {
            let flags = if heap
                .flags
                .intersects(vulkano::memory::MemoryHeapFlags::DEVICE_LOCAL)
            {
                "DEVICE_LOCAL (VRAM)"
            } else {
                "HOST (RAM)"
            };

            heaps.push(HeapInfo {
                index: i,
                size_mb: heap.size as f64 / (1024.0 * 1024.0),
                flags: flags.to_string(),
            });
        }

        if let Some(ref mut mem) = self.last_mem_stats {
            mem.heaps = heaps;
        }
    }

    pub fn process_memory_mb() -> f64 {
        #[cfg(target_os = "windows")]
        {
            use std::mem::MaybeUninit;
            #[repr(C)]
            struct ProcessMemoryCounters {
                cb: u32,
                page_fault_count: u32,
                peak_working_set_size: usize,
                working_set_size: usize,
                quota_peak_paged_pool_usage: usize,
                quota_paged_pool_usage: usize,
                quota_peak_non_paged_pool_usage: usize,
                quota_non_paged_pool_usage: usize,
                pagefile_usage: usize,
                peak_pagefile_usage: usize,
            }

            unsafe extern "system" {
                fn GetCurrentProcess() -> isize;
                fn K32GetProcessMemoryInfo(
                    process: isize,
                    ppsmemcounters: *mut ProcessMemoryCounters,
                    cb: u32,
                ) -> i32;
            }

            unsafe {
                let mut pmc = MaybeUninit::<ProcessMemoryCounters>::zeroed().assume_init();
                pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
                let handle = GetCurrentProcess();
                if K32GetProcessMemoryInfo(handle, &mut pmc, pmc.cb) != 0 {
                    return pmc.working_set_size as f64 / (1024.0 * 1024.0);
                }
            }
            0.0
        }

        #[cfg(target_os = "linux")]
        {
            if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
                for line in status.lines() {
                    if line.starts_with("VmRSS:") {
                        if let Some(kb_str) = line.split_whitespace().nth(1) {
                            if let Ok(kb) = kb_str.parse::<f64>() {
                                return kb / 1024.0;
                            }
                        }
                    }
                }
            }
            0.0
        }

        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            0.0
        }
    }

    pub fn print_full_report(&self) {
        let process_ram = Self::process_memory_mb();

        println!();
        println!("===============================================================");
        println!("                    VIEWER BENCHMARK REPORT");
        println!("===============================================================");

        println!("  Frame Performance:");
        println!("     FPS:          {}", self.current_fps);
        println!("     Avg frame:    {:.2} ms", self.avg_frame_time_ms());
        println!("     Best frame:   {:.2} ms", self.best_frame_time_ms());
        println!("     Worst frame:  {:.2} ms", self.worst_frame_time_ms());
        println!("     P99 frame:    {:.2} ms", self.p99_frame_time_ms());

        if let Some((mesh_ms, cps, chunks, samples)) = self.pure_mesh_stats() {
            println!();
            println!(
                "  Pure Meshing Only ({}, excl. worldgen/anim/upload/render):",
                self.last_mesh_mesher
            );
            println!(
                "     Mesh time:    {:>6.2} ms (avg over {} run{})",
                mesh_ms,
                samples,
                if samples == 1 { "" } else { "s" }
            );
            println!(
                "     Mesh speed:   {} ({:.0} chunks/sec)",
                Self::format_chunks_per_sec(cps),
                cps
            );
            println!("     Chunks:       {}", chunks);
            println!(
                "     Quads:        {} ({:.1}/ch)",
                self.last_mesh_quads,
                self.last_mesh_quads as f64 / chunks.max(1) as f64
            );
        }

        if let Some(ref stats) = self.last_gen_stats {
            let total_s = stats.total_time.as_secs_f64().max(1e-9);
            println!();
            println!("  Last Full World Generation ({}):", stats.mesher_name);
            println!(
                "     Worldgen:     {:>6.2} ms ({:.1}%)",
                stats.worldgen_time.as_secs_f64() * 1000.0,
                stats.worldgen_time.as_secs_f64() / total_s * 100.0
            );
            println!(
                "     Positions:    {:>6.2} ms ({:.1}%)",
                stats.positions_time.as_secs_f64() * 1000.0,
                stats.positions_time.as_secs_f64() / total_s * 100.0
            );
            println!(
                "     Meshing:      {:>6.2} ms ({:.1}%)",
                stats.meshing_time.as_secs_f64() * 1000.0,
                stats.meshing_time.as_secs_f64() / total_s * 100.0
            );
            println!("     Total:        {:>6.2} ms", total_s * 1000.0);
            println!("     Chunks:       {}", stats.chunk_count);
            println!("     Quads:        {}", stats.quad_count);
            println!("     Quads/chunk:  {:.1}", stats.quads_per_chunk);
            println!(
                "     Mesh speed:   {} ({:.0} chunks/sec)",
                Self::format_chunks_per_sec(stats.chunks_per_sec),
                stats.chunks_per_sec
            );
        }

        if let Some(ref mem) = self.last_mem_stats {
            println!();
            println!("  Memory — Used Data:");
            println!("     Chunks:       {:>8.2} MB", mem.chunks_vram_mb);
            println!("     Quads:        {:>8.2} MB", mem.quads_vram_mb);
            println!("     Positions:    {:>8.2} MB", mem.positions_vram_mb);
            println!("     Mesher extra: {:>8.2} MB", mem.mesher_extra_vram_mb);
            println!("     Tracked:      {:>8.2} MB", mem.tracked_vram_mb);

            println!();
            println!("  Memory — Allocated Buffers:");
            println!("     Chunks buf:   {:>8.2} MB", mem.chunks_allocated_mb);
            println!("     Quads buf:    {:>8.2} MB", mem.quads_allocated_mb);
            println!("     Positions buf:{:>8.2} MB", mem.positions_allocated_mb);
            println!("     Mesher extra: {:>8.2} MB", mem.mesher_extra_vram_mb);
            println!("     Total alloc:  {:>8.2} MB", mem.total_allocated_mb);

            if mem.cpu_chunks_mb > 0.0 {
                println!("     CPU chunks:   {:>8.2} MB (RAM)", mem.cpu_chunks_mb);
            }

            if !mem.heaps.is_empty() {
                println!();
                println!("  Vulkan Memory Heaps:");
                for heap in &mem.heaps {
                    println!(
                        "     Heap {}: {:>8.0} MB  [{}]",
                        heap.index, heap.size_mb, heap.flags
                    );
                }
            }
        }

        if process_ram > 0.0 {
            println!();
            println!("  Process Memory (OS):");
            println!("     Working set:  {:>8.1} MB", process_ram);
        }

        println!("===============================================================");
    }

    pub fn title_string(
        &self,
        mesher_id: &str,
        pos: [f32; 3],
        active_chunks: usize,
        total_chunks: usize,
        quad_count: u32,
        solid_voxels: u64,
        dims: &crate::types::WorldDimensions,
    ) -> String {
        let vram = self
            .last_mem_stats
            .as_ref()
            .map(|m| m.total_allocated_mb)
            .unwrap_or(0.0);

        let mesh_part = if let Some((mesh_ms, cps, _, _)) = self.pure_mesh_stats() {
            format!(
                "Mesh: {:.2}ms ({})",
                mesh_ms,
                Self::format_chunks_per_sec(cps)
            )
        } else {
            "Mesh: -".to_string()
        };

        let qpc = (quad_count as f64 / active_chunks.max(1) as f64).round() as u64;
        format!(
            "[{}] FPS:{} | Voxels:{} | {} | Quads:{} ({}/act.ch) | Ch:{}/{} ({}x{}x{}) | ({:.0},{:.0},{:.0}) | {:.0}MB",
            mesher_id,
            self.current_fps,
            Self::format_voxel_count(solid_voxels),
            mesh_part,
            Self::format_voxel_count(quad_count as u64),
            Self::format_voxel_count(qpc),
            Self::format_voxel_count(active_chunks as u64),
            Self::format_voxel_count(total_chunks as u64),
            dims.size_x,
            dims.size_y,
            dims.size_z,
            pos[0],
            pos[1],
            pos[2],
            vram,
        )
    }
}

impl Default for BenchmarkSystem {
    fn default() -> Self {
        Self::new()
    }
}

fn bytes_to_mb(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}
