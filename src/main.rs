mod chunk;
mod gpu_mesher;
mod visualizer;
mod world_generator;

use std::env;
use std::time::Instant;

use gpu_mesher::GpuMesher;
use visualizer::{print_benchmark_results, print_legend, visualize_side_by_side};
use world_generator::{
    WorldGenerator, count_cubes_parallel, count_pixels_parallel, extract_y_slices_parallel,
    generate_chunks_parallel,
};

#[derive(Debug, Clone, Copy)]
enum RunMode {
    Visual,
    Benchmark { chunk_count: usize },
}

fn print_usage() {
    println!("GPU Greedy Meshing");
    println!();
    println!("Использование:");
    println!("  cargo run --release -- visual      - визуальный режим");
    println!("  cargo run --release -- bench <N>   - бенчмарк с N чанками");
}

fn parse_args() -> RunMode {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        return RunMode::Visual;
    }

    match args[1].as_str() {
        "visual" | "v" | "-v" => RunMode::Visual,
        "bench" | "benchmark" | "b" | "-b" => {
            let count = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10000);
            RunMode::Benchmark { chunk_count: count }
        }
        "help" | "-h" | "--help" => {
            print_usage();
            std::process::exit(0);
        }
        _ => {
            println!("Неизвестная команда: {}", args[1]);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn run_visual_mode() {
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("              🎨 ВИЗУАЛЬНЫЙ РЕЖИМ - GPU Greedy Mesh");
    println!("═══════════════════════════════════════════════════════════════");

    let mut generator = WorldGenerator::new(None);
    let mode = generator.random_plane_mode();

    println!();
    println!("🎲 Режим генерации: {:?}", mode);

    let plane = generator.generate_plane(mode);

    let mesher = GpuMesher::new();
    let result = mesher.process_plane(&plane);

    println!();
    println!("🎮 GPU Greedy Meshing завершён!");
    println!("   GPU время:   {:.3} мс", result.gpu_time_ms);
    println!("   Общее время: {:.3} мс", result.total_time_ms);

    visualize_side_by_side(&plane, &result.rects, result.rect_count);
    print_legend(&plane, &result.rects, result.rect_count);
}

fn run_benchmark_mode(chunk_count: usize) {
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("              ⚡ БЕНЧМАРК - GPU Greedy Mesh");
    println!("═══════════════════════════════════════════════════════════════");

    let num_threads = rayon::current_num_threads();
    println!();
    println!("🧵 Потоков CPU: {}", num_threads);

    // Генерация
    println!();
    println!("📦 Генерация {} чанков...", chunk_count);

    let gen_start = Instant::now();
    let chunks = generate_chunks_parallel(chunk_count, 42);
    let gen_time = gen_start.elapsed();

    println!(
        "   ✓ Время: {:.2} мс ({:.0} чанков/сек)",
        gen_time.as_secs_f64() * 1000.0,
        chunk_count as f64 / gen_time.as_secs_f64()
    );

    let count_start = Instant::now();
    let total_cubes = count_cubes_parallel(&chunks);
    let count_time = count_start.elapsed();

    println!(
        "   ✓ Кубов: {} ({:.2} мс)",
        total_cubes,
        count_time.as_secs_f64() * 1000.0
    );

    // Извлечение
    println!();
    println!("🔪 Извлечение Y-слайсов...");
    let extract_start = Instant::now();
    let planes = extract_y_slices_parallel(&chunks, 16);
    let extract_time = extract_start.elapsed();

    println!("   ✓ Время: {:.2} мс", extract_time.as_secs_f64() * 1000.0);

    let total_pixels = count_pixels_parallel(&planes);
    println!("   ✓ Пикселей: {}", total_pixels);

    drop(chunks);

    // GPU
    println!();
    println!("🔧 Инициализация GPU...");
    let mesher = GpuMesher::new();
    let batch_size = mesher.batch_size();

    println!();
    println!("🔥 Прогрев GPU...");
    for _ in 0..3 {
        let _ = mesher.process_all_benchmark(&planes[..batch_size.min(planes.len())]);
    }

    println!();
    println!("🚀 Запуск бенчмарка...");

    let result = mesher.process_all_benchmark(&planes);

    let total_rects = result.total_rects;
    let total_rect_area = result.total_rect_area;
    let actual_total_time = result.total_time_ms;
    let batch_count = (planes.len() + batch_size - 1) / batch_size;

    // Результаты
    println!();
    println!("╔═══════════════════════════════════════════════════════════════════╗");
    println!("║                      РЕЗУЛЬТАТЫ БЕНЧМАРКА                         ║");
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!(
        "║  Обработано чанков:        {:>10}                            ║",
        chunk_count
    );
    println!(
        "║  Batch-ей выполнено:       {:>10}                            ║",
        batch_count
    );
    println!(
        "║  Всего кубов:              {:>10}                            ║",
        total_cubes
    );
    println!(
        "║  Сгенерировано прям-ков:   {:>10}                            ║",
        total_rects
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  📊 ВЕРИФИКАЦИЯ:                                                  ║");
    println!(
        "║     Пикселей на входе:     {:>10}                            ║",
        total_pixels
    );
    println!(
        "║     Площадь прям-ков:      {:>10}                            ║",
        total_rect_area
    );
    if total_pixels == total_rect_area {
        println!("║     ✅ РЕЗУЛЬТАТ КОРРЕКТЕН!                                      ║");
    } else {
        let diff = (total_pixels as i64 - total_rect_area as i64).abs();
        println!(
            "║     ❌ ОШИБКА! Разница: {}                                ║",
            diff
        );
    }
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  ⏱️  ТАЙМИНГИ:                                                     ║");
    println!(
        "║     Общее время:           {:>8.2} мс                          ║",
        actual_total_time
    );
    println!(
        "║     Upload время:          {:>8.2} мс ({:>5.1}%)               ║",
        result.upload_time_ms,
        result.upload_time_ms / actual_total_time * 100.0
    );
    println!(
        "║     Download время:        {:>8.2} мс ({:>5.1}%)               ║",
        result.download_time_ms,
        result.download_time_ms / actual_total_time * 100.0
    );
    println!(
        "║     GPU время:             {:>8.2} мс ({:>5.1}%)               ║",
        result.gpu_time_ms - result.upload_time_ms - result.download_time_ms,
        (result.gpu_time_ms - result.upload_time_ms - result.download_time_ms) / actual_total_time
            * 100.0
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");

    let throughput_chunks = chunk_count as f64 / (actual_total_time / 1000.0);
    let transfer_bandwidth =
        result.data_stats.total_transfer_bytes as f64 / (actual_total_time / 1000.0);

    println!("║  📈 ПРОПУСКНАЯ СПОСОБНОСТЬ:                                       ║");
    println!(
        "║     {:>12.0} чанков/сек                                     ║",
        throughput_chunks
    );
    println!(
        "║     {:>12.0} кубов/сек                                      ║",
        total_cubes as f64 / (actual_total_time / 1000.0)
    );
    println!(
        "║     {:>12.0} прям-ков/сек                                   ║",
        total_rects as f64 / (actual_total_time / 1000.0)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  💾 TRANSFER:                                                     ║");
    println!(
        "║     Upload:                {:>10}                            ║",
        format_bytes(result.data_stats.input_planes_bytes)
    );
    println!(
        "║     Download:              {:>10}                            ║",
        format_bytes(result.data_stats.download_bytes)
    );
    println!(
        "║     Bandwidth:             {:>12}                          ║",
        format_bandwidth(transfer_bandwidth)
    );
    println!("╚═══════════════════════════════════════════════════════════════════╝");

    // Pipeline summary
    let total_pipeline_time = gen_time.as_secs_f64() * 1000.0
        + count_time.as_secs_f64() * 1000.0
        + extract_time.as_secs_f64() * 1000.0
        + actual_total_time;

    println!();
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│                    ПОЛНЫЙ PIPELINE                              │");
    println!("├─────────────────────────────────────────────────────────────────┤");
    println!(
        "│  Генерация:            {:>10.2} мс  ({:>5.1}%)               │",
        gen_time.as_secs_f64() * 1000.0,
        gen_time.as_secs_f64() * 1000.0 / total_pipeline_time * 100.0
    );
    println!(
        "│  Извлечение слайсов:   {:>10.2} мс  ({:>5.1}%)               │",
        extract_time.as_secs_f64() * 1000.0,
        extract_time.as_secs_f64() * 1000.0 / total_pipeline_time * 100.0
    );
    println!(
        "│  GPU meshing:          {:>10.2} мс  ({:>5.1}%)               │",
        actual_total_time,
        actual_total_time / total_pipeline_time * 100.0
    );
    println!("├─────────────────────────────────────────────────────────────────┤");
    println!(
        "│  ИТОГО:                {:>10.2} мс                          │",
        total_pipeline_time
    );
    println!(
        "│  Pipeline скорость:    {:>10.0} чанков/сек                  │",
        chunk_count as f64 / (total_pipeline_time / 1000.0)
    );
    println!("└─────────────────────────────────────────────────────────────────┘");

    // Цели
    println!();
    let cpu_target = 45_000.0;
    let gpu_target = 10_000_000.0; // Новая цель - 10M!

    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!(
        "│  GPU-only:        {:>12.0} чанков/сек ({:.1}x vs CPU)       │",
        throughput_chunks,
        throughput_chunks / cpu_target
    );
    println!(
        "│  Цель:            {:>12.0} чанков/сек                       │",
        gpu_target
    );
    println!(
        "│  Прогресс:        {:>12.1}%                                 │",
        throughput_chunks / gpu_target * 100.0
    );
    println!("└─────────────────────────────────────────────────────────────────┘");
}

fn format_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / 1024.0 / 1024.0 / 1024.0)
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / 1024.0 / 1024.0)
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn format_bandwidth(bytes_per_sec: f64) -> String {
    if bytes_per_sec >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB/s", bytes_per_sec / 1024.0 / 1024.0 / 1024.0)
    } else if bytes_per_sec >= 1024.0 * 1024.0 {
        format!("{:.2} MB/s", bytes_per_sec / 1024.0 / 1024.0)
    } else {
        format!("{:.2} KB/s", bytes_per_sec / 1024.0)
    }
}

fn main() {
    let mode = parse_args();

    match mode {
        RunMode::Visual => run_visual_mode(),
        RunMode::Benchmark { chunk_count } => run_benchmark_mode(chunk_count),
    }
}
