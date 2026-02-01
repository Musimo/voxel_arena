// main.rs - с форматированием чисел и chunks вместо planes

mod chunk;
mod gpu_mesher;
mod visualizer;
mod world_generator;

use std::env;
use std::time::{Duration, Instant};

use gpu_mesher::GpuMesher;
use visualizer::{print_legend, visualize_side_by_side};
use world_generator::{
    WorldGenerator, count_cubes_parallel, count_pixels_parallel, extract_y_slices_parallel,
    generate_chunks_parallel,
};

#[derive(Debug, Clone, Copy)]
enum RunMode {
    Visual,
    Benchmark { chunk_count: usize },
    Experiment { chunk_count: usize },
    Stress { duration_secs: u64 },
}

fn print_usage() {
    println!("GPU Greedy Meshing");
    println!();
    println!("Использование:");
    println!("  cargo run --release -- visual         - визуальный режим");
    println!("  cargo run --release -- bench <N>      - бенчмарк с N чанками");
    println!("  cargo run --release -- experiment <N> - эксперименты с batch size");
    println!("  cargo run --release -- stress <secs>  - stress-test на N секунд");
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
        "experiment" | "exp" | "e" => {
            let count = args
                .get(2)
                .and_then(|s| s.parse().ok())
                .unwrap_or(1_000_000);
            RunMode::Experiment { chunk_count: count }
        }
        "stress" | "s" => {
            let secs = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
            RunMode::Stress {
                duration_secs: secs,
            }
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

/// Форматирование больших чисел с K/M/B суффиксами
fn format_num(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

/// Форматирование throughput (штук в секунду)
fn format_throughput(n: f64) -> String {
    if n >= 1_000_000_000.0 {
        format!("{:.2}B", n / 1_000_000_000.0)
    } else if n >= 1_000_000.0 {
        format!("{:.2}M", n / 1_000_000.0)
    } else if n >= 1_000.0 {
        format!("{:.1}K", n / 1_000.0)
    } else {
        format!("{:.0}", n)
    }
}

fn format_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / 1024.0 / 1024.0 / 1024.0)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / 1024.0 / 1024.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn format_bandwidth(bytes_per_sec: f64) -> String {
    if bytes_per_sec >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB/s", bytes_per_sec / 1024.0 / 1024.0 / 1024.0)
    } else if bytes_per_sec >= 1024.0 * 1024.0 {
        format!("{:.1} MB/s", bytes_per_sec / 1024.0 / 1024.0)
    } else {
        format!("{:.1} KB/s", bytes_per_sec / 1024.0)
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

    println!();
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│                    ПОДГОТОВКА ДАННЫХ                            │");
    println!("├─────────────────────────────────────────────────────────────────┤");

    let gen_start = Instant::now();
    let chunks = generate_chunks_parallel(chunk_count, 42);
    let gen_time = gen_start.elapsed();
    println!(
        "│  Генерация чанков:      {:>8} за {:>7.1} мс              │",
        format_num(chunk_count as u64),
        gen_time.as_secs_f64() * 1000.0,
    );

    let count_start = Instant::now();
    let total_cubes = count_cubes_parallel(&chunks);
    let count_time = count_start.elapsed();
    println!(
        "│  Подсчёт кубов:         {:>8} за {:>7.1} мс              │",
        format_num(total_cubes),
        count_time.as_secs_f64() * 1000.0
    );

    let extract_start = Instant::now();
    let planes = extract_y_slices_parallel(&chunks, 16);
    let extract_time = extract_start.elapsed();
    let total_pixels = count_pixels_parallel(&planes);

    println!(
        "│  Извлечение Y-слайсов:  {:>8} за {:>7.1} мс              │",
        format_num(planes.len() as u64),
        extract_time.as_secs_f64() * 1000.0
    );
    println!(
        "│  Пикселей в слайсах:    {:>8}                              │",
        format_num(total_pixels)
    );
    println!("└─────────────────────────────────────────────────────────────────┘");

    drop(chunks);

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
    let total_time = result.total_time_ms;
    let batch_count = (planes.len() + batch_size - 1) / batch_size;

    println!();
    println!("╔═══════════════════════════════════════════════════════════════════╗");
    println!("║                      РЕЗУЛЬТАТЫ БЕНЧМАРКА                         ║");
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!(
        "║  Чанков обработано:         {:>10}                          ║",
        format_num(chunk_count as u64)
    );
    println!(
        "║  Batch-ей выполнено:             {:>5}                          ║",
        batch_count
    );
    println!(
        "║  Сгенерировано прям-ков:    {:>10}                          ║",
        format_num(total_rects)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  📊 ВЕРИФИКАЦИЯ:                                                  ║");
    println!(
        "║     Пикселей на входе:      {:>10}                          ║",
        format_num(total_pixels)
    );
    println!(
        "║     Площадь прям-ков:       {:>10}                          ║",
        format_num(total_rect_area)
    );
    if total_pixels == total_rect_area {
        println!("║     ✅ КОРРЕКТНО                                                  ║");
    } else {
        let diff = (total_pixels as i64 - total_rect_area as i64).abs();
        println!(
            "║     ❌ ОШИБКА! Разница:      {:>10}                          ║",
            format_num(diff as u64)
        );
    }
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  ⏱️  ТАЙМИНГИ:                                                     ║");
    println!(
        "║     Общее время:              {:>8.2} мс                        ║",
        total_time
    );
    println!(
        "║     Upload (CPU→staging):     {:>8.2} мс ({:>5.1}%)             ║",
        result.upload_time_ms,
        result.upload_time_ms / total_time * 100.0
    );
    println!(
        "║     Download (staging→CPU):   {:>8.2} мс ({:>5.1}%)             ║",
        result.download_time_ms,
        result.download_time_ms / total_time * 100.0
    );

    let gpu_and_transfer = total_time - result.upload_time_ms - result.download_time_ms;
    println!(
        "║     GPU (DMA+compute):        {:>8.2} мс ({:>5.1}%)             ║",
        gpu_and_transfer,
        gpu_and_transfer / total_time * 100.0
    );

    println!("╠═══════════════════════════════════════════════════════════════════╣");

    let throughput_chunks = chunk_count as f64 / (total_time / 1000.0);
    let throughput_rects = total_rects as f64 / (total_time / 1000.0);

    println!("║  📈 ПРОПУСКНАЯ СПОСОБНОСТЬ:                                       ║");
    println!(
        "║     Чанков/сек:             {:>10}/s                         ║",
        format_throughput(throughput_chunks)
    );
    println!(
        "║     Прямоугольников/сек:    {:>10}/s                         ║",
        format_throughput(throughput_rects)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  💾 TRANSFER:                                                     ║");
    println!(
        "║     Upload:                  {:>10}                          ║",
        format_bytes(result.data_stats.input_planes_bytes)
    );
    println!(
        "║     Download:                {:>10}                          ║",
        format_bytes(result.data_stats.download_bytes)
    );

    let transfer_bandwidth = result.data_stats.total_transfer_bytes as f64 / (total_time / 1000.0);
    println!(
        "║     Effective bandwidth:     {:>10}                          ║",
        format_bandwidth(transfer_bandwidth)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  🚀 ЭФФЕКТИВНОСТЬ:                                                ║");

    let per_chunk_us = (total_time * 1000.0) / chunk_count as f64;
    let per_batch_ms = total_time / batch_count as f64;
    println!(
        "║     На чанк:                  {:>8.3} мкс                       ║",
        per_chunk_us
    );
    println!(
        "║     На batch:                 {:>8.2} мс                        ║",
        per_batch_ms
    );
    println!("╚═══════════════════════════════════════════════════════════════════╝");

    println!();
    let cpu_baseline = 45_000.0;
    let gpu_target = 100_000_000.0;

    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!(
        "│  Throughput:        {:>10}/s  ({:.0}x vs CPU)               │",
        format_throughput(throughput_chunks),
        throughput_chunks / cpu_baseline
    );
    println!(
        "│  Цель:              {:>10}/s                                │",
        format_throughput(gpu_target)
    );
    println!(
        "│  Прогресс:              {:>6.1}%                                │",
        throughput_chunks / gpu_target * 100.0
    );
    println!("└─────────────────────────────────────────────────────────────────┘");
}

fn run_experiment_mode(chunk_count: usize) {
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("              🔬 ЭКСПЕРИМЕНТ - Оптимальный batch size");
    println!("═══════════════════════════════════════════════════════════════");

    println!();
    println!("📦 Генерация {} чанков...", format_num(chunk_count as u64));
    let chunks = generate_chunks_parallel(chunk_count, 42);
    let planes = extract_y_slices_parallel(&chunks, 16);
    let total_pixels = count_pixels_parallel(&planes);
    drop(chunks);
    println!("   ✓ Готово ({} пикселей)", format_num(total_pixels));

    let batch_sizes = [4096, 8192, 16384, 32768, 65536];

    println!();
    println!("┌────────────┬──────────┬──────────┬──────────┬──────────────────┐");
    println!("│ Batch Size │ Batches  │ Time(ms) │ Upload%  │ Throughput       │");
    println!("├────────────┼──────────┼──────────┼──────────┼──────────────────┤");

    let mut best_throughput = 0.0f64;
    let mut best_batch_size = 0usize;

    for &batch_size in &batch_sizes {
        let mesher = GpuMesher::with_batch_size(batch_size);

        for _ in 0..2 {
            let _ = mesher.process_all_benchmark(&planes[..batch_size.min(planes.len())]);
        }

        let result = mesher.process_all_benchmark(&planes);

        if result.total_rect_area != total_pixels {
            println!(
                "│ {:>10} │  ❌ ОШИБКА ВЕРИФИКАЦИИ                            │",
                batch_size
            );
            continue;
        }

        let batch_count = (planes.len() + batch_size - 1) / batch_size;
        let throughput = chunk_count as f64 / (result.total_time_ms / 1000.0);
        let upload_pct = result.upload_time_ms / result.total_time_ms * 100.0;

        if throughput > best_throughput {
            best_throughput = throughput;
            best_batch_size = batch_size;
        }

        println!(
            "│     {:>6} │ {:>8} │ {:>8.2} │ {:>7.1}% │    {:>8}/s   │",
            format_num(batch_size as u64),
            batch_count,
            result.total_time_ms,
            upload_pct,
            format_throughput(throughput)
        );
    }

    println!("└────────────┴──────────┴──────────┴──────────┴──────────────────┘");
    println!();
    println!(
        "🏆 Лучший batch size: {} ({}/s)",
        format_num(best_batch_size as u64),
        format_throughput(best_throughput)
    );
}

fn run_stress_mode(duration_secs: u64) {
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("              🔥 STRESS TEST - GPU Greedy Mesh");
    println!("═══════════════════════════════════════════════════════════════");
    println!();
    println!("⏱️  Длительность: {} секунд", duration_secs);
    println!("   (Ctrl+C для остановки)");

    let chunk_count = 5_000_000;
    println!();
    println!("📦 Генерация {} чанков...", format_num(chunk_count as u64));
    let chunks = generate_chunks_parallel(chunk_count, 42);
    let planes = extract_y_slices_parallel(&chunks, 16);
    let total_pixels = count_pixels_parallel(&planes);
    drop(chunks);
    println!("   ✓ Готово ({} пикселей)", format_num(total_pixels));

    let data_size_mb = (planes.len() * 32 * 4) as f64 / 1024.0 / 1024.0;
    println!("   ✓ Размер данных: {:.1} MB", data_size_mb);

    println!();
    println!("🔧 Инициализация GPU...");
    let mesher = GpuMesher::new();

    println!("🔥 Прогрев...");
    for _ in 0..5 {
        let _ = mesher.process_all_benchmark(&planes);
    }

    println!();
    println!("🚀 Запуск stress test...");
    println!();
    println!("┌───────────┬────────────┬────────────────┬─────────────┬────────────┐");
    println!("│   Time    │ Iterations │  Total Chunks  │  Throughput │  Bandwidth │");
    println!("├───────────┼────────────┼────────────────┼─────────────┼────────────┤");

    let start = Instant::now();
    let duration = Duration::from_secs(duration_secs);
    let mut iterations = 0u64;
    let mut total_chunks_processed = 0u64;
    let mut last_print = Instant::now();
    let mut last_iterations = 0u64;
    let mut last_chunks = 0u64;

    while start.elapsed() < duration {
        let result = mesher.process_all_benchmark(&planes);

        if iterations < 3 && result.total_rect_area != total_pixels {
            println!(
                "│  ❌ ОШИБКА ВЕРИФИКАЦИИ на итерации {}!                          │",
                iterations
            );
            break;
        }

        iterations += 1;
        total_chunks_processed += chunk_count as u64;

        if last_print.elapsed() >= Duration::from_secs(1) {
            let elapsed = start.elapsed().as_secs_f64();
            let recent_chunks = total_chunks_processed - last_chunks;
            let recent_throughput = recent_chunks as f64 / last_print.elapsed().as_secs_f64();
            let recent_bandwidth =
                (recent_chunks as f64 * 32.0 * 4.0) / last_print.elapsed().as_secs_f64();

            println!(
                "│ {:>7.1} s │       {:>4} │   {:>12} │   {:>7}/s │ {:>10} │",
                elapsed,
                iterations,
                format_num(total_chunks_processed),
                format_throughput(recent_throughput),
                format_bandwidth(recent_bandwidth)
            );

            last_print = Instant::now();
            last_iterations = iterations;
            last_chunks = total_chunks_processed;
        }
    }

    let total_elapsed = start.elapsed().as_secs_f64();

    println!("└───────────┴────────────┴────────────────┴─────────────┴────────────┘");
    println!();
    println!("╔═══════════════════════════════════════════════════════════════════════╗");
    println!("║                        ИТОГИ STRESS TEST                              ║");
    println!("╠═══════════════════════════════════════════════════════════════════════╣");
    println!(
        "║  Время работы:              {:>8.2} сек                            ║",
        total_elapsed
    );
    println!(
        "║  Итераций выполнено:           {:>5}                                ║",
        iterations
    );
    println!(
        "║  Всего чанков обработано:  {:>9}                                ║",
        format_num(total_chunks_processed)
    );

    let avg_throughput = total_chunks_processed as f64 / total_elapsed;
    let avg_bandwidth = (total_chunks_processed as f64 * 32.0 * 4.0) / total_elapsed;

    println!("╠═══════════════════════════════════════════════════════════════════════╣");
    println!(
        "║  Средний throughput:        {:>8}/s                              ║",
        format_throughput(avg_throughput)
    );
    println!(
        "║  Средний bandwidth:         {:>10}                              ║",
        format_bandwidth(avg_bandwidth)
    );
    println!("╚═══════════════════════════════════════════════════════════════════════╝");

    // Анализ bottleneck
    println!();
    println!("┌─────────────────────────────────────────────────────────────────┐");
    println!("│  📊 АНАЛИЗ:                                                     │");
    let pcie_theoretical = 25.0; // GB/s для PCIe 4.0 x16
    let pcie_usage = (avg_bandwidth / 1024.0 / 1024.0 / 1024.0) / pcie_theoretical * 100.0;
    println!(
        "│     PCIe bandwidth:       {:>5.1}% от {:>.0} GB/s                   │",
        pcie_usage, pcie_theoretical
    );
    println!("│                                                                 │");
    if pcie_usage > 80.0 {
        println!("│  ⚠️  Bottleneck: PCIe bandwidth                                 │");
    } else if pcie_usage > 50.0 {
        println!("│  ⚠️  Bottleneck: вероятно CPU→staging копирование              │");
    } else {
        println!("│  ⚠️  Bottleneck: GPU compute или scheduling overhead           │");
    }
    println!("└─────────────────────────────────────────────────────────────────┘");
}

fn main() {
    let mode = parse_args();

    match mode {
        RunMode::Visual => run_visual_mode(),
        RunMode::Benchmark { chunk_count } => run_benchmark_mode(chunk_count),
        RunMode::Experiment { chunk_count } => run_experiment_mode(chunk_count),
        RunMode::Stress { duration_secs } => run_stress_mode(duration_secs),
    }
}
