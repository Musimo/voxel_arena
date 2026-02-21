// bench.rs — Performance monitoring system

use std::sync::Arc;
use std::time::{Duration, Instant};
use vulkano::device::Device;
use vulkano::device::physical::PhysicalDevice;

#[derive(Clone, Debug)]
pub struct FrameStats {
    pub frame_time: Duration,
    pub fps: f32,
}

#[derive(Clone, Debug)]
pub struct GenerationStats {
    pub worldgen_time: Duration,
    pub neighbor_time: Duration,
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
    // Tracked allocations (what we know about)
    pub chunks_vram_mb: f64,
    pub neighbors_vram_mb: f64,
    pub quads_vram_mb: f64,
    pub positions_vram_mb: f64,
    pub tracked_vram_mb: f64,
    pub cpu_chunks_mb: f64,

    // Allocated buffer sizes (including over-allocation)
    pub chunks_allocated_mb: f64,
    pub neighbors_allocated_mb: f64,
    pub quads_allocated_mb: f64,
    pub positions_allocated_mb: f64,
    pub readback_allocated_mb: f64,
    pub staging_allocated_mb: f64,
    pub total_allocated_mb: f64,

    // Vulkan heap info
    pub heaps: Vec<HeapInfo>,
}

#[derive(Clone, Debug)]
pub struct HeapInfo {
    pub index: usize,
    pub size_mb: f64,
    pub flags: String,
}

pub struct BenchmarkSystem {
    // Frame timing
    frame_times: Vec<Duration>,
    frame_start: Instant,
    fps_timer: Instant,
    frame_count: u32,
    current_fps: u32,

    // Generation stats
    last_gen_stats: Option<GenerationStats>,

    // Memory stats
    last_mem_stats: Option<MemoryStats>,

    // Buffer tracking
    buffer_sizes: BufferSizes,

    max_history: usize,
}

#[derive(Clone, Debug, Default)]
pub struct BufferSizes {
    pub chunks_bytes: u64,
    pub neighbors_bytes: u64,
    pub quads_bytes: u64,
    pub positions_bytes: u64,
    pub counter_bytes: u64,
    pub chunks_readback_bytes: u64,
    pub counter_readback_bytes: u64,
    pub swapchain_bytes: u64,
    pub depth_bytes: u64,
}

impl BufferSizes {
    pub fn total(&self) -> u64 {
        self.chunks_bytes
            + self.neighbors_bytes
            + self.quads_bytes
            + self.positions_bytes
            + self.counter_bytes
            + self.chunks_readback_bytes
            + self.counter_readback_bytes
            + self.swapchain_bytes
            + self.depth_bytes
    }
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
            max_history: 120,
        }
    }

    // ═══════════════════════════════════════════════════════════
    // Frame timing
    // ═══════════════════════════════════════════════════════════

    pub fn begin_frame(&mut self) {
        self.frame_start = Instant::now();
    }

    pub fn end_frame(&mut self) {
        let frame_time = self.frame_start.elapsed();
        self.frame_times.push(frame_time);
        if self.frame_times.len() > self.max_history {
            self.frame_times.remove(0);
        }

        self.frame_count += 1;
        if self.fps_timer.elapsed().as_secs_f32() >= 1.0 {
            self.current_fps = self.frame_count;
            self.frame_count = 0;
            self.fps_timer = Instant::now();
        }
    }

    pub fn fps(&self) -> u32 {
        self.current_fps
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

    // ═══════════════════════════════════════════════════════════
    // Generation stats
    // ═══════════════════════════════════════════════════════════

    pub fn record_generation(
        &mut self,
        worldgen: Duration,
        neighbor: Duration,
        positions: Duration,
        meshing: Duration,
        chunk_count: usize,
        quad_count: u32,
    ) {
        let total = worldgen + neighbor + positions + meshing;
        self.last_gen_stats = Some(GenerationStats {
            worldgen_time: worldgen,
            neighbor_time: neighbor,
            positions_time: positions,
            meshing_time: meshing,
            total_time: total,
            chunk_count,
            quad_count,
            chunks_per_sec: chunk_count as f64 / total.as_secs_f64(),
            quads_per_chunk: quad_count as f32 / chunk_count.max(1) as f32,
        });
    }

    // ═══════════════════════════════════════════════════════════
    // Real buffer tracking
    // ═══════════════════════════════════════════════════════════

    pub fn record_buffer_sizes(
        &mut self,
        max_chunks: usize,
        max_total_quads: usize,
        swapchain_extent: [u32; 2],
        swapchain_image_count: usize,
    ) {
        self.buffer_sizes = BufferSizes {
            // GPU buffers (actual allocated sizes)
            chunks_bytes: (max_chunks * 1024 * 4) as u64,
            neighbors_bytes: (max_chunks * 192 * 4) as u64,
            quads_bytes: (max_total_quads * 8) as u64, // QuadData = 2 × u32
            positions_bytes: (max_chunks * 16) as u64, // vec4
            counter_bytes: 4,

            // Readback buffers (host-visible)
            chunks_readback_bytes: (max_chunks * 1024 * 4) as u64,
            counter_readback_bytes: 4,

            // Swapchain + depth
            swapchain_bytes: (swapchain_extent[0] as u64)
                * (swapchain_extent[1] as u64)
                * 4  // RGBA8
                * swapchain_image_count as u64,
            depth_bytes: (swapchain_extent[0] as u64) * (swapchain_extent[1] as u64) * 4, // D32
        };
    }

    pub fn record_memory(
        &mut self,
        chunk_count: usize,
        quad_count: u32,
        cpu_chunks: bool,
        max_chunks: usize,
        max_total_quads: usize,
    ) {
        // Actually used data
        let chunks_used = chunk_count * 1024 * 4;
        let neighbors_used = chunk_count * 192 * 4;
        let quads_used = quad_count as usize * 8;
        let positions_used = chunk_count * 16;

        // Allocated sizes
        let chunks_alloc = max_chunks * 1024 * 4;
        let neighbors_alloc = max_chunks * 192 * 4;
        let quads_alloc = max_total_quads * 8;
        let positions_alloc = max_chunks * 16;
        let readback_alloc = max_chunks * 1024 * 4 + 4; // chunks_readback + counter_readback

        let cpu_bytes = if cpu_chunks { chunks_used } else { 0 };

        let tracked_total = chunks_used + neighbors_used + quads_used + positions_used;
        let allocated_total = chunks_alloc
            + neighbors_alloc
            + quads_alloc
            + positions_alloc
            + readback_alloc
            + self.buffer_sizes.swapchain_bytes as usize
            + self.buffer_sizes.depth_bytes as usize;

        self.last_mem_stats = Some(MemoryStats {
            chunks_vram_mb: bytes_to_mb(chunks_used),
            neighbors_vram_mb: bytes_to_mb(neighbors_used),
            quads_vram_mb: bytes_to_mb(quads_used),
            positions_vram_mb: bytes_to_mb(positions_used),
            tracked_vram_mb: bytes_to_mb(tracked_total),
            cpu_chunks_mb: bytes_to_mb(cpu_bytes),

            chunks_allocated_mb: bytes_to_mb(chunks_alloc),
            neighbors_allocated_mb: bytes_to_mb(neighbors_alloc),
            quads_allocated_mb: bytes_to_mb(quads_alloc),
            positions_allocated_mb: bytes_to_mb(positions_alloc),
            readback_allocated_mb: bytes_to_mb(readback_alloc),
            staging_allocated_mb: 0.0, // transient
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

    // ═══════════════════════════════════════════════════════════
    // Process memory (RAM from OS)
    // ═══════════════════════════════════════════════════════════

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

    // ═══════════════════════════════════════════════════════════
    // Reporting
    // ═══════════════════════════════════════════════════════════

    pub fn print_full_report(&self) {
        let process_ram = Self::process_memory_mb();

        println!();
        println!("═══════════════════════════════════════════════════════════════");
        println!("                    📊 BENCHMARK REPORT");
        println!("═══════════════════════════════════════════════════════════════");

        // Frame performance
        println!("  🎞️  Frame Performance:");
        println!("     FPS:          {}", self.current_fps);
        println!("     Avg frame:    {:.2} ms", self.avg_frame_time_ms());
        println!("     Best frame:   {:.2} ms", self.best_frame_time_ms());
        println!("     Worst frame:  {:.2} ms", self.worst_frame_time_ms());
        println!("     P99 frame:    {:.2} ms", self.p99_frame_time_ms());

        // Generation
        if let Some(ref stats) = self.last_gen_stats {
            println!();
            println!("  ⚙️  Generation Pipeline:");
            println!(
                "     Worldgen:     {:>6.2} ms ({:.1}%)",
                stats.worldgen_time.as_secs_f64() * 1000.0,
                stats.worldgen_time.as_secs_f64() / stats.total_time.as_secs_f64() * 100.0
            );
            println!(
                "     Neighbors:    {:>6.2} ms ({:.1}%)",
                stats.neighbor_time.as_secs_f64() * 1000.0,
                stats.neighbor_time.as_secs_f64() / stats.total_time.as_secs_f64() * 100.0
            );
            println!(
                "     Positions:    {:>6.2} ms ({:.1}%)",
                stats.positions_time.as_secs_f64() * 1000.0,
                stats.positions_time.as_secs_f64() / stats.total_time.as_secs_f64() * 100.0
            );
            println!(
                "     Meshing:      {:>6.2} ms ({:.1}%)",
                stats.meshing_time.as_secs_f64() * 1000.0,
                stats.meshing_time.as_secs_f64() / stats.total_time.as_secs_f64() * 100.0
            );
            println!(
                "     Total:        {:>6.2} ms",
                stats.total_time.as_secs_f64() * 1000.0
            );
            println!("     Chunks:       {}", stats.chunk_count);
            println!("     Quads:        {}", stats.quad_count);
            println!("     Quads/chunk:  {:.1}", stats.quads_per_chunk);
            println!(
                "     Throughput:   {:.2}M chunks/sec",
                stats.chunks_per_sec / 1_000_000.0
            );
        }

        // Memory
        if let Some(ref mem) = self.last_mem_stats {
            println!();
            println!("  💾 Memory — Used Data:");
            println!("     Chunks:       {:>8.2} MB", mem.chunks_vram_mb);
            println!("     Neighbors:    {:>8.2} MB", mem.neighbors_vram_mb);
            println!("     Quads:        {:>8.2} MB", mem.quads_vram_mb);
            println!("     Positions:    {:>8.2} MB", mem.positions_vram_mb);
            println!("     ─────────────────────────");
            println!("     Tracked:      {:>8.2} MB", mem.tracked_vram_mb);

            println!();
            println!("  📦 Memory — Allocated Buffers:");
            println!("     Chunks buf:   {:>8.2} MB", mem.chunks_allocated_mb);
            println!("     Neighbors buf:{:>8.2} MB", mem.neighbors_allocated_mb);
            println!("     Quads buf:    {:>8.2} MB", mem.quads_allocated_mb);
            println!("     Positions buf:{:>8.2} MB", mem.positions_allocated_mb);
            println!("     Readback:     {:>8.2} MB", mem.readback_allocated_mb);
            println!("     ─────────────────────────");
            println!("     Total alloc:  {:>8.2} MB", mem.total_allocated_mb);

            let waste = mem.total_allocated_mb - mem.tracked_vram_mb;
            let waste_pct = if mem.total_allocated_mb > 0.0 {
                waste / mem.total_allocated_mb * 100.0
            } else {
                0.0
            };
            println!("     Overhead:     {:>8.2} MB ({:.1}%)", waste, waste_pct);

            if mem.cpu_chunks_mb > 0.0 {
                println!();
                println!("     CPU chunks:   {:>8.2} MB (RAM)", mem.cpu_chunks_mb);
            }

            // Vulkan heaps
            if !mem.heaps.is_empty() {
                println!();
                println!("  🏔️  Vulkan Memory Heaps:");
                for heap in &mem.heaps {
                    println!(
                        "     Heap {}: {:>8.0} MB  [{}]",
                        heap.index, heap.size_mb, heap.flags
                    );
                }
            }
        }

        // Process memory
        if process_ram > 0.0 {
            println!();
            println!("  🖥️  Process Memory (OS):");
            println!("     Working set:  {:>8.1} MB", process_ram);
        }

        println!("═══════════════════════════════════════════════════════════════");
    }

    pub fn title_string(
        &self,
        pos: [f32; 3],
        chunk_count: usize,
        dims: &crate::types::WorldDimensions,
    ) -> String {
        let vram = self
            .last_mem_stats
            .as_ref()
            .map(|m| m.total_allocated_mb)
            .unwrap_or(0.0);

        format!(
            "FPS: {} ({:.1}ms) | Pos: ({:.0},{:.0},{:.0}) | {}x{}x{}={} | VRAM: {:.0}MB | RAM: {:.0}MB",
            self.current_fps,
            self.avg_frame_time_ms(),
            pos[0],
            pos[1],
            pos[2],
            dims.size_x,
            dims.size_y,
            dims.size_z,
            chunk_count,
            vram,
            Self::process_memory_mb(),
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
