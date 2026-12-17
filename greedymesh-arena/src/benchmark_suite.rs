// benchmark_suite.rs — Headless Vulkan benchmark runner, verifier, summary tables, and export/compare

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::animations::city_growth_animation::CityGrowthAnimation;
use crate::animations::mesh_voxelizer::{
    MeshVoxelizerAnimation, PolyModelPreset, build_preset_mesh,
};
use crate::mesher::MesherRegistration;
use crate::types::{WorldDimensions, WorldGenParams};
use crate::verifier::{self, VerificationReport};
use crate::vulkan_init::HeadlessVulkan;
use crate::world_pipeline::WorldPipeline;

#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub only_meshers: Option<Vec<String>>,
    pub only_scenarios: Option<Vec<String>>,
    pub quick: bool,
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub verify: bool,
    pub json_out: Option<String>,
    pub markdown_out: Option<String>,
    pub csv_out: Option<String>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            only_meshers: None,
            only_scenarios: None,
            quick: false,
            warmup_iters: 2,
            timed_iters: 7,
            verify: true,
            json_out: None,
            markdown_out: None,
            csv_out: None,
        }
    }
}

#[derive(Clone, Debug)]
enum WorldSource {
    GpuTerrain(WorldGenParams),
    FlatSlabs,
    Checkerboard3D,
    DynamicCity { frames: usize },
    DynamicModel { preset: PolyModelPreset, frames: usize },
}

#[derive(Clone, Debug)]
struct ScenarioSpec {
    id: &'static str,
    title: &'static str,
    dims: WorldDimensions,
    max_quads_per_chunk: usize,
    source: WorldSource,
    quick_included: bool,
}

fn all_scenarios() -> Vec<ScenarioSpec> {
    vec![
        ScenarioSpec {
            id: "terrain_small",
            title: "Terrain Small (8x2x8)",
            dims: WorldDimensions::new(8, 2, 8),
            max_quads_per_chunk: 16_000,
            source: WorldSource::GpuTerrain(WorldGenParams::default()),
            quick_included: true,
        },
        ScenarioSpec {
            id: "terrain_medium",
            title: "Terrain Medium (32x2x32)",
            dims: WorldDimensions::new(32, 2, 32),
            max_quads_per_chunk: 8_000,
            source: WorldSource::GpuTerrain(WorldGenParams::default()),
            quick_included: true,
        },
        ScenarioSpec {
            id: "terrain_large",
            title: "Terrain Large (64x2x64)",
            dims: WorldDimensions::new(64, 2, 64),
            max_quads_per_chunk: 4_000,
            source: WorldSource::GpuTerrain(WorldGenParams::default()),
            quick_included: false,
        },
        ScenarioSpec {
            id: "terrain_huge",
            title: "Terrain Huge (100x2x100)",
            dims: WorldDimensions::new(100, 2, 100),
            max_quads_per_chunk: 3_000,
            source: WorldSource::GpuTerrain(WorldGenParams::default()),
            quick_included: false,
        },
        ScenarioSpec {
            id: "caves_dense",
            title: "Dense Caves (32x4x32)",
            dims: WorldDimensions::new(32, 4, 32),
            max_quads_per_chunk: 8_000,
            source: WorldSource::GpuTerrain(WorldGenParams {
                seed: 1337,
                surface_scale: 0.007,
                cave_scale: 0.08,
                cave_threshold: 0.30,
                surface_amplitude: 90.0,
            }),
            quick_included: true,
        },
        ScenarioSpec {
            id: "flat_best",
            title: "Flat Best-Case (32x2x32)",
            dims: WorldDimensions::new(32, 2, 32),
            max_quads_per_chunk: 4_000,
            source: WorldSource::FlatSlabs,
            quick_included: true,
        },
        ScenarioSpec {
            id: "checkerboard",
            title: "Checkerboard Worst-Case (8x2x8)",
            dims: WorldDimensions::new(8, 2, 8),
            max_quads_per_chunk: 100_000,
            source: WorldSource::Checkerboard3D,
            quick_included: true,
        },
        ScenarioSpec {
            id: "dynamic_city",
            title: "Dynamic City Remesh (24x2x24)",
            dims: WorldDimensions::new(24, 2, 24),
            max_quads_per_chunk: 8_000,
            source: WorldSource::DynamicCity { frames: 8 },
            quick_included: false,
        },
        ScenarioSpec {
            id: "dynamic_model",
            title: "Dynamic 3D Model Voxelization (12x6x12)",
            dims: WorldDimensions::new(12, 6, 12),
            max_quads_per_chunk: 8_000,
            source: WorldSource::DynamicModel {
                preset: PolyModelPreset::TrefoilKnot,
                frames: 8,
            },
            quick_included: true,
        },
    ]
}

// ═════════════════════════════════════════════════════════════════════════════
// Serializable Benchmark Results
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenarioMeta {
    pub id: String,
    pub title: String,
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
    pub chunk_count: usize,
    pub expected_unit_faces: u64,
    pub max_total_quads: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MesherScenarioResult {
    pub mesher_id: String,
    pub mesher_name: String,
    pub scenario_id: String,
    pub init_ms: f64,
    pub min_ms: f64,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub mchunks_per_sec: f64,
    pub total_quads: u32,
    pub overflow: bool,
    pub quads_per_chunk: f64,
    pub compression_ratio: f64,
    pub quad_reduction_pct: f64,
    pub extra_vram_mb: f64,
    pub verified: bool,
    pub verification: Option<VerificationReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkRunReport {
    pub gpu_name: String,
    pub gpu_type: String,
    pub subgroup_size: u32,
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub scenarios: Vec<ScenarioMeta>,
    pub results: Vec<MesherScenarioResult>,
}

// ═════════════════════════════════════════════════════════════════════════════
// Synthetic World Builders
// ═════════════════════════════════════════════════════════════════════════════

fn build_flat_slabs(dims: &WorldDimensions) -> Vec<u32> {
    let total = dims.total_chunks();
    let mut raw = vec![0u32; total * 1024];
    raw.par_chunks_mut(1024)
        .enumerate()
        .for_each(|(idx, chunk)| {
            let (_cx, cy, _cz) = dims.coords_from_index(idx);
            let col = if cy == 0 {
                u32::MAX
            } else if cy == 1 {
                0x0000_00FFu32 // height 8
            } else {
                0u32
            };
            chunk.fill(col);
        });
    raw
}

fn build_checkerboard(dims: &WorldDimensions) -> Vec<u32> {
    let total = dims.total_chunks();
    let mut raw = vec![0u32; total * 1024];
    raw.par_chunks_mut(1024).for_each(|chunk| {
        for z in 0..32 {
            for x in 0..32 {
                let col = if ((x ^ z) & 1) == 0 {
                    0x5555_5555u32
                } else {
                    0xAAAA_AAAAu32
                };
                chunk[x + z * 32] = col;
            }
        }
    });
    raw
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

// ═════════════════════════════════════════════════════════════════════════════
// Runner
// ═════════════════════════════════════════════════════════════════════════════

pub fn run_benchmark_suite(
    registry: &[MesherRegistration],
    cfg: &BenchConfig,
) -> BenchmarkRunReport {
    let selected_meshers: Vec<&MesherRegistration> = registry
        .iter()
        .filter(|m| {
            if let Some(ref only) = cfg.only_meshers {
                only.iter().any(|id| id == m.info.id)
            } else {
                true
            }
        })
        .collect();

    if selected_meshers.is_empty() {
        let available: Vec<_> = registry.iter().map(|m| m.info.id).collect();
        panic!(
            "No matching meshers to benchmark! Available: {}",
            available.join(", ")
        );
    }

    let scenarios: Vec<ScenarioSpec> = all_scenarios()
        .into_iter()
        .filter(|s| {
            if let Some(ref only) = cfg.only_scenarios {
                only.iter().any(|id| id == s.id)
            } else if cfg.quick {
                s.quick_included
            } else {
                true
            }
        })
        .collect();

    if scenarios.is_empty() {
        panic!("No matching benchmark scenarios selected!");
    }

    let vk = HeadlessVulkan::new();

    println!();
    println!("===============================================================================");
    println!("  GREEDYMESH ARENA — HEADLESS BENCHMARK SUITE");
    println!(
        "  GPU: {} ({}) | Subgroup size: {}",
        vk.gpu_name, vk.gpu_type, vk.subgroup_size
    );
    println!(
        "  Meshers: {} | Scenarios: {} | Warmup: {} | Iters: {} | Verify: {}",
        selected_meshers
            .iter()
            .map(|m| m.info.id)
            .collect::<Vec<_>>()
            .join(", "),
        scenarios.len(),
        cfg.warmup_iters,
        cfg.timed_iters,
        if cfg.verify { "ON" } else { "OFF" }
    );
    println!("===============================================================================");

    let mut scenario_metas = Vec::with_capacity(scenarios.len());
    let mut all_results = Vec::new();

    for spec in &scenarios {
        let chunk_count = spec.dims.total_chunks();
        let max_total_quads = chunk_count * spec.max_quads_per_chunk;

        println!();
        println!(
            ">>> Scenario [{}]: {} ({} chunks, quad cap {})",
            spec.id, spec.title, chunk_count, max_total_quads
        );

        let pipeline = WorldPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            chunk_count,
            max_total_quads,
        );

        // Populate world data for static scenarios, or run city up to final frame for ground truth
        let raw_chunks_for_verify: Vec<u32> = match &spec.source {
            WorldSource::GpuTerrain(params) => {
                pipeline.generate_world_gpu(&spec.dims, params);
                pipeline.readback_raw_chunks(&spec.dims)
            }
            WorldSource::FlatSlabs => {
                let raw = build_flat_slabs(&spec.dims);
                pipeline.upload_raw_chunks(&raw, &spec.dims);
                raw
            }
            WorldSource::Checkerboard3D => {
                let raw = build_checkerboard(&spec.dims);
                pipeline.upload_raw_chunks(&raw, &spec.dims);
                raw
            }
            WorldSource::DynamicCity { frames } => {
                // Ground truth computed on final frame state below after city simulation
                let mut city = CityGrowthAnimation::new(
                    vk.device.clone(),
                    vk.queue.clone(),
                    vk.memory_allocator.clone(),
                    spec.dims.size_x,
                );
                let chunks_buf = pipeline.chunks_buffer().clone();
                for f in 1..=*frames {
                    city.update_gpu(&chunks_buf, &spec.dims, f as f32 * 1.5);
                }
                pipeline.update_chunk_positions(&spec.dims);
                pipeline.readback_raw_chunks(&spec.dims)
            }
            WorldSource::DynamicModel { preset, frames } => {
                // Ground truth computed on final animated & deformed frame of polygonal 3D model
                let mesh = build_preset_mesh(*preset);
                let mut vox = MeshVoxelizerAnimation::new(
                    vk.device.clone(),
                    vk.queue.clone(),
                    vk.memory_allocator.clone(),
                    &mesh,
                );
                let chunks_buf = pipeline.chunks_buffer().clone();
                vox.update_gpu(&chunks_buf, &spec.dims, *frames as f32 * 0.45, true, true, true);
                pipeline.update_chunk_positions(&spec.dims);
                pipeline.readback_raw_chunks(&spec.dims)
            }
        };

        let expected_unit_faces =
            verifier::count_expected_unit_faces(&raw_chunks_for_verify, &spec.dims);

        scenario_metas.push(ScenarioMeta {
            id: spec.id.to_string(),
            title: spec.title.to_string(),
            size_x: spec.dims.size_x,
            size_y: spec.dims.size_y,
            size_z: spec.dims.size_z,
            chunk_count,
            expected_unit_faces,
            max_total_quads,
        });

        let ctx = pipeline.mesher_context();

        for reg in &selected_meshers {
            let init_start = Instant::now();
            let mut mesher = (reg.create)(&ctx, chunk_count, max_total_quads);
            let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
            let extra_vram_mb = mesher.extra_vram_bytes() as f64 / (1024.0 * 1024.0);

            let mut times_ms = Vec::new();
            let mut last_raw_quads = 0u32;
            let mut last_overflow = false;
            let mut verification_report: Option<VerificationReport> = None;

            match &spec.source {
                WorldSource::DynamicCity { frames } => {
                    // Run deterministic multi-frame city growth: time each frame's remesh
                    let mut city = CityGrowthAnimation::new(
                        vk.device.clone(),
                        vk.queue.clone(),
                        vk.memory_allocator.clone(),
                        spec.dims.size_x,
                    );
                    let chunks_buf = pipeline.chunks_buffer().clone();

                    // Warmup frames
                    for w in 0..cfg.warmup_iters {
                        city.update_gpu(&chunks_buf, &spec.dims, (w + 1) as f32 * 0.5);
                        let _ = pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                    }

                    // Fresh deterministic city for timed frames
                    let mut city = CityGrowthAnimation::new(
                        vk.device.clone(),
                        vk.queue.clone(),
                        vk.memory_allocator.clone(),
                        spec.dims.size_x,
                    );
                    for f in 1..=*frames {
                        city.update_gpu(&chunks_buf, &spec.dims, f as f32 * 1.5);
                        if f == *frames && cfg.verify {
                            pipeline.poison_output_quads();
                        }
                        let (_bufs, dt, raw_q, ovf) =
                            pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                        times_ms.push(dt.as_secs_f64() * 1000.0);
                        last_raw_quads = raw_q;
                        last_overflow = ovf;
                    }

                    if cfg.verify {
                        let quads = pipeline.readback_quads(last_raw_quads);
                        verification_report = Some(verifier::verify_quads(
                            &raw_chunks_for_verify,
                            &spec.dims,
                            &quads,
                            last_raw_quads,
                            max_total_quads,
                        ));
                    }
                }
                WorldSource::DynamicModel { preset, frames } => {
                    // Run deterministic multi-frame polygonal 3D model motion + rotation + morphing
                    let mesh = build_preset_mesh(*preset);
                    let mut vox = MeshVoxelizerAnimation::new(
                        vk.device.clone(),
                        vk.queue.clone(),
                        vk.memory_allocator.clone(),
                        &mesh,
                    );
                    let chunks_buf = pipeline.chunks_buffer().clone();

                    for w in 0..cfg.warmup_iters {
                        vox.update_gpu(
                            &chunks_buf,
                            &spec.dims,
                            (w + 1) as f32 * 0.25,
                            true,
                            true,
                            true,
                        );
                        let _ = pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                    }

                    for f in 1..=*frames {
                        vox.update_gpu(
                            &chunks_buf,
                            &spec.dims,
                            f as f32 * 0.45,
                            true,
                            true,
                            true,
                        );
                        if f == *frames && cfg.verify {
                            pipeline.poison_output_quads();
                        }
                        let (_bufs, dt, raw_q, ovf) =
                            pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                        times_ms.push(dt.as_secs_f64() * 1000.0);
                        last_raw_quads = raw_q;
                        last_overflow = ovf;
                    }

                    if cfg.verify {
                        let quads = pipeline.readback_quads(last_raw_quads);
                        verification_report = Some(verifier::verify_quads(
                            &raw_chunks_for_verify,
                            &spec.dims,
                            &quads,
                            last_raw_quads,
                            max_total_quads,
                        ));
                    }
                }
                _ => {
                    // Verification pass first (on poisoned output buffer)
                    if cfg.verify {
                        pipeline.poison_output_quads();
                        let (_bufs, _dt, raw_q, ovf) =
                            pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                        last_raw_quads = raw_q;
                        last_overflow = ovf;
                        let quads = pipeline.readback_quads(raw_q);
                        verification_report = Some(verifier::verify_quads(
                            &raw_chunks_for_verify,
                            &spec.dims,
                            &quads,
                            raw_q,
                            max_total_quads,
                        ));
                    }

                    // Warmup
                    for _ in 0..cfg.warmup_iters {
                        let _ = pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                    }

                    // Timed iterations
                    let iters = cfg.timed_iters.max(1);
                    times_ms.reserve(iters);
                    for _ in 0..iters {
                        let (_bufs, dt, raw_q, ovf) =
                            pipeline.mesh_gpu_buffer(&spec.dims, mesher.as_mut());
                        times_ms.push(dt.as_secs_f64() * 1000.0);
                        last_raw_quads = raw_q;
                        last_overflow = ovf;
                    }
                }
            }

            // Drop mesher immediately to release its scratch VRAM before next mesher
            drop(mesher);

            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let min_ms = times_ms[0];
            let median_ms = percentile(&times_ms, 0.5);
            let p95_ms = percentile(&times_ms, 0.95);
            let mean_ms = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
            let mchunks_per_sec =
                chunk_count as f64 / ((median_ms / 1000.0).max(1e-9) * 1_000_000.0);
            let quads_per_chunk = last_raw_quads as f64 / chunk_count.max(1) as f64;
            let compression_ratio = if last_raw_quads > 0 {
                expected_unit_faces as f64 / last_raw_quads as f64
            } else {
                0.0
            };
            let quad_reduction_pct = if expected_unit_faces > 0 {
                (1.0 - last_raw_quads as f64 / expected_unit_faces as f64) * 100.0
            } else {
                0.0
            };

            let status_str = verification_report
                .as_ref()
                .map(|r| r.short_status())
                .unwrap_or_else(|| "SKIP".to_string());

            println!(
                "   [{:<16}] {:<10} | med {:>8.3} ms | min {:>8.3} ms | {:>6.2} MCh/s | {:>10} quads ({:>5.2}x)",
                reg.info.id,
                status_str,
                median_ms,
                min_ms,
                mchunks_per_sec,
                last_raw_quads,
                compression_ratio,
            );
            if let Some(ref rep) = verification_report {
                if !rep.passed {
                    if let Some(ref err) = rep.first_error {
                        println!("      -> first error: {}", err);
                    }
                }
            }

            all_results.push(MesherScenarioResult {
                mesher_id: reg.info.id.to_string(),
                mesher_name: reg.info.name.to_string(),
                scenario_id: spec.id.to_string(),
                init_ms,
                min_ms,
                median_ms,
                mean_ms,
                p95_ms,
                mchunks_per_sec,
                total_quads: last_raw_quads,
                overflow: last_overflow,
                quads_per_chunk,
                compression_ratio,
                quad_reduction_pct,
                extra_vram_mb,
                verified: cfg.verify,
                verification: verification_report,
            });
        }
    }

    let report = BenchmarkRunReport {
        gpu_name: vk.gpu_name,
        gpu_type: vk.gpu_type,
        subgroup_size: vk.subgroup_size,
        warmup_iters: cfg.warmup_iters,
        timed_iters: cfg.timed_iters,
        scenarios: scenario_metas,
        results: all_results,
    };

    print_summary_tables(&report);

    if let Some(ref path) = cfg.json_out {
        save_json(&report, path);
        println!("Saved JSON report -> {}", path);
    }
    if let Some(ref path) = cfg.markdown_out {
        let md = render_markdown_report(&report);
        write_file_creating_dirs(path, &md);
        println!("Saved Markdown summary table -> {}", path);
    }
    if let Some(ref path) = cfg.csv_out {
        let csv = render_csv_report(&report);
        write_file_creating_dirs(path, &csv);
        println!("Saved CSV data -> {}", path);
    }

    report
}

// ═════════════════════════════════════════════════════════════════════════════
// Compare Saved JSON Reports
// ═════════════════════════════════════════════════════════════════════════════

pub fn compare_json_reports(files: &[String], markdown_out: Option<&str>, csv_out: Option<&str>) {
    assert!(
        !files.is_empty(),
        "Provide at least one JSON file to compare."
    );

    let mut loaded: Vec<(String, BenchmarkRunReport)> = Vec::new();
    for f in files {
        let text =
            fs::read_to_string(f).unwrap_or_else(|e| panic!("Failed to read '{}': {}", f, e));
        let rep: BenchmarkRunReport = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("Failed to parse JSON '{}': {}", f, e));
        loaded.push((f.clone(), rep));
    }

    let first_gpu = loaded[0].1.gpu_name.clone();
    let mut mixed_gpus = false;
    for (path, rep) in &loaded[1..] {
        if rep.gpu_name != first_gpu {
            mixed_gpus = true;
            println!(
                "WARNING: '{}' was benchmarked on '{}' (differs from '{}')",
                path, rep.gpu_name, first_gpu
            );
        }
    }

    // Merge scenarios preserving order
    let mut scenarios: Vec<ScenarioMeta> = Vec::new();
    let mut merged_results: Vec<MesherScenarioResult> = Vec::new();
    let mut seen_pairs = std::collections::HashSet::<(String, String)>::new();

    for (file_path, rep) in &loaded {
        for sc in &rep.scenarios {
            if !scenarios.iter().any(|s| s.id == sc.id) {
                scenarios.push(sc.clone());
            }
        }
        let stem = Path::new(file_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("run");

        for r in &rep.results {
            let mut item = r.clone();
            if !seen_pairs.insert((item.mesher_id.clone(), item.scenario_id.clone())) {
                item.mesher_id = format!("{}@{}", item.mesher_id, stem);
                item.mesher_name = format!("{} ({})", item.mesher_name, stem);
            }
            merged_results.push(item);
        }
    }

    let merged = BenchmarkRunReport {
        gpu_name: if mixed_gpus {
            format!("{} (MIXED GPUs)", first_gpu)
        } else {
            first_gpu
        },
        gpu_type: loaded[0].1.gpu_type.clone(),
        subgroup_size: loaded[0].1.subgroup_size,
        warmup_iters: loaded[0].1.warmup_iters,
        timed_iters: loaded[0].1.timed_iters,
        scenarios,
        results: merged_results,
    };

    print_summary_tables(&merged);

    if let Some(path) = markdown_out {
        let md = render_markdown_report(&merged);
        write_file_creating_dirs(path, &md);
        println!("Saved Markdown comparison table -> {}", path);
    }
    if let Some(path) = csv_out {
        let csv = render_csv_report(&merged);
        write_file_creating_dirs(path, &csv);
        println!("Saved CSV comparison -> {}", path);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Summary Table Aggregation & Formatting (Terminal + Markdown + CSV)
// ═════════════════════════════════════════════════════════════════════════════

struct LeaderboardRow {
    mesher_id: String,
    mesher_name: String,
    passed_count: usize,
    total_count: usize,
    geomean_ms: f64,
    peak_mchunks_s: f64,
    avg_quads_per_chunk: f64,
    avg_compression: f64,
    max_extra_vram_mb: f64,
    avg_init_ms: f64,
}

fn compute_leaderboard(report: &BenchmarkRunReport) -> Vec<LeaderboardRow> {
    let mut by_mesher: BTreeMap<String, Vec<&MesherScenarioResult>> = BTreeMap::new();
    for r in &report.results {
        by_mesher.entry(r.mesher_id.clone()).or_default().push(r);
    }

    let mut rows = Vec::new();
    for (id, items) in by_mesher {
        let total_count = items.len();
        let passed_count = items
            .iter()
            .filter(|r| {
                r.verification
                    .as_ref()
                    .map(|v| v.passed)
                    .unwrap_or(!r.overflow)
            })
            .count();

        let log_sum: f64 = items.iter().map(|r| r.median_ms.max(1e-6).ln()).sum();
        let geomean_ms = (log_sum / total_count.max(1) as f64).exp();

        let peak_mchunks_s = items
            .iter()
            .map(|r| r.mchunks_per_sec)
            .fold(0.0f64, f64::max);

        let avg_quads_per_chunk =
            items.iter().map(|r| r.quads_per_chunk).sum::<f64>() / total_count.max(1) as f64;

        let valid_comp: Vec<f64> = items
            .iter()
            .filter(|r| r.compression_ratio > 0.0 && !r.overflow)
            .map(|r| r.compression_ratio)
            .collect();
        let avg_compression = if valid_comp.is_empty() {
            0.0
        } else {
            valid_comp.iter().sum::<f64>() / valid_comp.len() as f64
        };

        let max_extra_vram_mb = items.iter().map(|r| r.extra_vram_mb).fold(0.0f64, f64::max);

        let avg_init_ms = items.iter().map(|r| r.init_ms).sum::<f64>() / total_count.max(1) as f64;

        rows.push(LeaderboardRow {
            mesher_id: id,
            mesher_name: items[0].mesher_name.clone(),
            passed_count,
            total_count,
            geomean_ms,
            peak_mchunks_s,
            avg_quads_per_chunk,
            avg_compression,
            max_extra_vram_mb,
            avg_init_ms,
        });
    }

    // Sort: all-passed implementations first, then by lowest geometric mean ms
    rows.sort_by(|a, b| {
        let a_all = a.passed_count == a.total_count;
        let b_all = b.passed_count == b.total_count;
        b_all
            .cmp(&a_all)
            .then_with(|| b.passed_count.cmp(&a.passed_count))
            .then_with(|| a.geomean_ms.partial_cmp(&b.geomean_ms).unwrap())
    });

    rows
}

fn result_status_tag(r: &MesherScenarioResult) -> String {
    if let Some(ref v) = r.verification {
        v.short_status()
    } else if r.overflow {
        "OVERFLOW".to_string()
    } else {
        "OK(unv)".to_string()
    }
}

fn print_ascii_table(headers: &[String], rows: &[Vec<String>], right_align: &[bool]) {
    let ncols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let make_border = |left: &str, mid: &str, right: &str, fill: char| {
        let mut s = String::new();
        s.push_str(left);
        for (i, &w) in widths.iter().enumerate() {
            for _ in 0..(w + 2) {
                s.push(fill);
            }
            if i + 1 < ncols {
                s.push_str(mid);
            }
        }
        s.push_str(right);
        s
    };

    let format_row = |cells: &[String], align_right: &[bool]| {
        let mut s = String::from("│");
        for (i, cell) in cells.iter().enumerate() {
            let w = widths[i];
            let len = cell.chars().count();
            let pad = w.saturating_sub(len);
            if align_right.get(i).copied().unwrap_or(false) {
                s.push(' ');
                for _ in 0..pad {
                    s.push(' ');
                }
                s.push_str(cell);
                s.push(' ');
            } else {
                s.push(' ');
                s.push_str(cell);
                for _ in 0..pad {
                    s.push(' ');
                }
                s.push(' ');
            }
            s.push('│');
        }
        s
    };

    println!("{}", make_border("┌", "┬", "┐", '─'));
    println!("{}", format_row(headers, &vec![false; ncols]));
    println!("{}", make_border("├", "┼", "┤", '─'));
    for row in rows {
        println!("{}", format_row(row, right_align));
    }
    println!("{}", make_border("└", "┴", "┘", '─'));
}

pub fn print_summary_tables(report: &BenchmarkRunReport) {
    println!();
    println!("═══════════════════════════════════════════════════════════════════════════════");
    println!("  PER-SCENARIO DETAILS  (GPU: {})", report.gpu_name);
    println!("═══════════════════════════════════════════════════════════════════════════════");

    for sc in &report.scenarios {
        let mut sc_results: Vec<&MesherScenarioResult> = report
            .results
            .iter()
            .filter(|r| r.scenario_id == sc.id)
            .collect();
        if sc_results.is_empty() {
            continue;
        }
        sc_results.sort_by(|a, b| a.median_ms.partial_cmp(&b.median_ms).unwrap());

        let best_valid_ms = sc_results
            .iter()
            .filter(|r| {
                r.verification
                    .as_ref()
                    .map(|v| v.passed)
                    .unwrap_or(!r.overflow)
            })
            .map(|r| r.median_ms)
            .fold(f64::INFINITY, f64::min);

        println!();
        println!(
            "  {} [{}] — {}x{}x{} = {} chunks | ground-truth exposed unit faces: {}",
            sc.title,
            sc.id,
            sc.size_x,
            sc.size_y,
            sc.size_z,
            sc.chunk_count,
            sc.expected_unit_faces
        );

        let headers: Vec<String> = [
            "Mesher",
            "Status",
            "Med (ms)",
            "Min (ms)",
            "P95 (ms)",
            "MCh/s",
            "Quads",
            "Quads/Ch",
            "Compress",
            "ExtraVRAM",
            "vs Best",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let align = [
            false, false, true, true, true, true, true, true, true, true, true,
        ];

        let rows: Vec<Vec<String>> = sc_results
            .iter()
            .map(|r| {
                let rel = if best_valid_ms.is_finite() && best_valid_ms > 0.0 {
                    format!("{:.2}x", r.median_ms / best_valid_ms)
                } else {
                    "-".to_string()
                };
                vec![
                    r.mesher_id.clone(),
                    result_status_tag(r),
                    format!("{:.3}", r.median_ms),
                    format!("{:.3}", r.min_ms),
                    format!("{:.3}", r.p95_ms),
                    format!("{:.2}", r.mchunks_per_sec),
                    format!("{}", r.total_quads),
                    format!("{:.1}", r.quads_per_chunk),
                    format!("{:.2}x", r.compression_ratio),
                    format!("{:.1} MB", r.extra_vram_mb),
                    rel,
                ]
            })
            .collect();

        print_ascii_table(&headers, &rows, &align);
    }

    // ── Latency Matrix (Mesher x Scenario) ───────────────────────────────────
    let leaderboard = compute_leaderboard(report);

    println!();
    println!("═══════════════════════════════════════════════════════════════════════════════");
    println!("  LATENCY MATRIX (median ms | lower is better)");
    println!("═══════════════════════════════════════════════════════════════════════════════");

    let mut mat_headers = vec!["Mesher".to_string()];
    let mut mat_align = vec![false];
    for sc in &report.scenarios {
        mat_headers.push(sc.id.clone());
        mat_align.push(true);
    }

    let mut mat_rows = Vec::new();
    for lb in &leaderboard {
        let mut row = vec![lb.mesher_id.clone()];
        for sc in &report.scenarios {
            if let Some(r) = report
                .results
                .iter()
                .find(|x| x.mesher_id == lb.mesher_id && x.scenario_id == sc.id)
            {
                let passed = r
                    .verification
                    .as_ref()
                    .map(|v| v.passed)
                    .unwrap_or(!r.overflow);
                if passed {
                    row.push(format!("{:.2}", r.median_ms));
                } else {
                    row.push(format!("{:.2}*", r.median_ms));
                }
            } else {
                row.push("-".to_string());
            }
        }
        mat_rows.push(row);
    }
    print_ascii_table(&mat_headers, &mat_rows, &mat_align);
    println!("  (* = failed verification or buffer overflow)");

    // ── Final Summary Leaderboard ────────────────────────────────────────────
    println!();
    println!("═══════════════════════════════════════════════════════════════════════════════");
    println!("  SUMMARY LEADERBOARD (СВОДНАЯ ТАБЛИЦА)");
    println!("═══════════════════════════════════════════════════════════════════════════════");

    let best_geomean = leaderboard
        .iter()
        .filter(|r| r.passed_count == r.total_count)
        .map(|r| r.geomean_ms)
        .fold(f64::INFINITY, f64::min);

    let baseline_geomean = leaderboard
        .iter()
        .find(|r| r.mesher_id == "naive_1x1")
        .map(|r| r.geomean_ms);

    let lb_headers: Vec<String> = [
        "Rank",
        "Mesher",
        "Passed",
        "GeoMean ms",
        "vs Best",
        "vs Naive",
        "Peak MCh/s",
        "Avg Q/Ch",
        "Avg Comp",
        "ExtraVRAM",
        "Init ms",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let lb_align = [
        true, false, true, true, true, true, true, true, true, true, true,
    ];

    let lb_rows: Vec<Vec<String>> = leaderboard
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let vs_best = if best_geomean.is_finite() && best_geomean > 0.0 {
                format!("{:.2}x", r.geomean_ms / best_geomean)
            } else {
                "-".to_string()
            };
            let vs_naive = match baseline_geomean {
                Some(base) if r.geomean_ms > 0.0 => format!("{:.1}x faster", base / r.geomean_ms),
                _ => "-".to_string(),
            };
            vec![
                format!("#{}", i + 1),
                r.mesher_id.clone(),
                format!("{}/{}", r.passed_count, r.total_count),
                format!("{:.3}", r.geomean_ms),
                vs_best,
                vs_naive,
                format!("{:.2}", r.peak_mchunks_s),
                format!("{:.1}", r.avg_quads_per_chunk),
                format!("{:.2}x", r.avg_compression),
                format!("{:.1} MB", r.max_extra_vram_mb),
                format!("{:.1}", r.avg_init_ms),
            ]
        })
        .collect();

    print_ascii_table(&lb_headers, &lb_rows, &lb_align);
}

pub fn render_markdown_report(report: &BenchmarkRunReport) -> String {
    let mut out = String::new();
    let leaderboard = compute_leaderboard(report);

    out.push_str("# GreedyMesh Arena — Benchmark Summary\n\n");
    out.push_str(&format!(
        "- **GPU**: {} ({}), subgroup size {}\n",
        report.gpu_name, report.gpu_type, report.subgroup_size
    ));
    out.push_str(&format!(
        "- **Protocol**: {} warmup iterations, {} timed iterations (median reported)\n\n",
        report.warmup_iters, report.timed_iters
    ));

    // Leaderboard
    out.push_str("## Summary Leaderboard\n\n");
    out.push_str("| Rank | Mesher | Passed | GeoMean (ms) | vs Best | Peak MCh/s | Avg Quads/Ch | Avg Compression | Max Extra VRAM | Init (ms) |\n");
    out.push_str("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    let best_geomean = leaderboard
        .iter()
        .filter(|r| r.passed_count == r.total_count)
        .map(|r| r.geomean_ms)
        .fold(f64::INFINITY, f64::min);

    for (i, r) in leaderboard.iter().enumerate() {
        let vs_best = if best_geomean.is_finite() && best_geomean > 0.0 {
            format!("{:.2}x", r.geomean_ms / best_geomean)
        } else {
            "-".to_string()
        };
        out.push_str(&format!(
            "| #{} | `{}` ({}) | {}/{} | {:.3} | {} | {:.2} | {:.1} | {:.2}x | {:.1} MB | {:.1} |\n",
            i + 1,
            r.mesher_id,
            r.mesher_name,
            r.passed_count,
            r.total_count,
            r.geomean_ms,
            vs_best,
            r.peak_mchunks_s,
            r.avg_quads_per_chunk,
            r.avg_compression,
            r.max_extra_vram_mb,
            r.avg_init_ms
        ));
    }

    // Latency Matrix
    out.push_str("\n## Latency Matrix (median ms)\n\n");
    out.push_str("| Mesher |");
    for sc in &report.scenarios {
        out.push_str(&format!(" {} |", sc.id));
    }
    out.push_str("\n|:---|");
    for _ in &report.scenarios {
        out.push_str("---:|");
    }
    out.push('\n');

    for lb in &leaderboard {
        out.push_str(&format!("| `{}` |", lb.mesher_id));
        for sc in &report.scenarios {
            if let Some(r) = report
                .results
                .iter()
                .find(|x| x.mesher_id == lb.mesher_id && x.scenario_id == sc.id)
            {
                let passed = r
                    .verification
                    .as_ref()
                    .map(|v| v.passed)
                    .unwrap_or(!r.overflow);
                if passed {
                    out.push_str(&format!(" {:.3} |", r.median_ms));
                } else {
                    out.push_str(&format!(" {:.3}* |", r.median_ms));
                }
            } else {
                out.push_str(" - |");
            }
        }
        out.push('\n');
    }
    out.push_str("\n_* = failed verification or buffer overflow._\n");

    // Per-scenario tables
    out.push_str("\n## Per-Scenario Results\n");
    for sc in &report.scenarios {
        let mut sc_results: Vec<&MesherScenarioResult> = report
            .results
            .iter()
            .filter(|r| r.scenario_id == sc.id)
            .collect();
        if sc_results.is_empty() {
            continue;
        }
        sc_results.sort_by(|a, b| a.median_ms.partial_cmp(&b.median_ms).unwrap());

        out.push_str(&format!(
            "\n### {} (`{}`) — {}x{}x{} = {} chunks, {} exposed unit faces\n\n",
            sc.title,
            sc.id,
            sc.size_x,
            sc.size_y,
            sc.size_z,
            sc.chunk_count,
            sc.expected_unit_faces
        ));
        out.push_str("| Mesher | Status | Median (ms) | Min (ms) | P95 (ms) | MCh/s | Quads | Quads/Ch | Compression | Extra VRAM (MB) |\n");
        out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|\n");

        for r in sc_results {
            out.push_str(&format!(
                "| `{}` | {} | {:.3} | {:.3} | {:.3} | {:.2} | {} | {:.1} | {:.2}x | {:.1} |\n",
                r.mesher_id,
                result_status_tag(r),
                r.median_ms,
                r.min_ms,
                r.p95_ms,
                r.mchunks_per_sec,
                r.total_quads,
                r.quads_per_chunk,
                r.compression_ratio,
                r.extra_vram_mb
            ));
        }
    }

    out
}

pub fn render_csv_report(report: &BenchmarkRunReport) -> String {
    let mut out = String::from(
        "gpu,mesher_id,mesher_name,scenario_id,status,init_ms,min_ms,median_ms,mean_ms,p95_ms,mchunks_per_sec,total_quads,overflow,quads_per_chunk,compression_ratio,quad_reduction_pct,extra_vram_mb,missing_faces,extra_faces,overlapping_faces,invalid_quads\n",
    );

    for r in &report.results {
        let (miss, extra, ovlp, inv) = match &r.verification {
            Some(v) => (
                v.missing_faces,
                v.extra_faces,
                v.overlapping_faces,
                v.invalid_quads,
            ),
            None => (0, 0, 0, 0),
        };
        out.push_str(&format!(
            "\"{}\",\"{}\",\"{}\",\"{}\",\"{}\",{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.2},{:.4},{:.2},{:.3},{},{},{},{}\n",
            report.gpu_name.replace('"', "'"),
            r.mesher_id,
            r.mesher_name.replace('"', "'"),
            r.scenario_id,
            result_status_tag(r),
            r.init_ms,
            r.min_ms,
            r.median_ms,
            r.mean_ms,
            r.p95_ms,
            r.mchunks_per_sec,
            r.total_quads,
            r.overflow,
            r.quads_per_chunk,
            r.compression_ratio,
            r.quad_reduction_pct,
            r.extra_vram_mb,
            miss,
            extra,
            ovlp,
            inv
        ));
    }

    out
}

fn save_json(report: &BenchmarkRunReport, path: &str) {
    let json = serde_json::to_string_pretty(report).expect("Failed to serialize JSON");
    write_file_creating_dirs(path, &json);
}

fn write_file_creating_dirs(path: &str, content: &str) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(path, content).unwrap_or_else(|e| panic!("Failed to write '{}': {}", path, e));
}
