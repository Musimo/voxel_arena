//! Визуализация plane и результатов greedy meshing в консоли

use crate::gpu_mesher::DataStats;

pub type Rect = [u32; 4];

const RECT_CHARS: &[char] = &[
    '█', '▓', '▒', '░', '#', '@', '%', '&', '*', '+', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
];

const COLORS: &[&str] = &[
    "\x1b[91m", "\x1b[92m", "\x1b[93m", "\x1b[94m", "\x1b[95m", "\x1b[96m", "\x1b[97m", "\x1b[31m",
    "\x1b[32m", "\x1b[33m", "\x1b[34m", "\x1b[35m", "\x1b[36m",
];

const RESET: &str = "\x1b[0m";
const DIM: &str = "\x1b[90m";

fn build_result_grid(rects: &[Rect], rect_count: usize) -> Vec<Vec<Option<usize>>> {
    let mut grid = vec![vec![None; 32]; 32];

    for (i, r) in rects.iter().take(rect_count).enumerate() {
        let x = r[0] as usize;
        let y = r[1] as usize;
        let w = r[2] as usize;
        let h = r[3] as usize;

        for dy in 0..h {
            for dx in 0..w {
                if y + dy < 32 && x + dx < 32 {
                    grid[y + dy][x + dx] = Some(i);
                }
            }
        }
    }

    grid
}

pub fn visualize_side_by_side(plane: &[u32; 32], rects: &[Rect], rect_count: usize) {
    let result_grid = build_result_grid(rects, rect_count);

    println!();
    println!("╔══════════════════════════════════════════════════════════════════════════════╗");
    println!("║          ВХОДНЫЕ ДАННЫЕ                    РЕЗУЛЬТАТ (прямоугольники)        ║");
    println!("╠══════════════════════════════════════════════════════════════════════════════╣");

    for y in 0..32 {
        print!("║ ");

        for x in 0..32 {
            if (plane[x] >> y) & 1 == 1 {
                print!("{}█{}", DIM, RESET);
            } else {
                print!("·");
            }
        }

        print!("   ");

        for x in 0..32 {
            match result_grid[y][x] {
                Some(rect_idx) => {
                    let color = COLORS[rect_idx % COLORS.len()];
                    let ch = RECT_CHARS[rect_idx % RECT_CHARS.len()];
                    print!("{}{}{}", color, ch, RESET);
                }
                None => print!("·"),
            }
        }

        println!(" ║");
    }

    println!("╚══════════════════════════════════════════════════════════════════════════════╝");
}

pub fn print_legend(plane: &[u32; 32], rects: &[Rect], rect_count: usize) {
    println!();
    println!("┌─────────────────────────────────────────────────────────────┐");
    println!("│                     ЛЕГЕНДА ПРЯМОУГОЛЬНИКОВ                 │");
    println!("├─────────────────────────────────────────────────────────────┤");

    let display_count = rect_count.min(15);
    for (i, r) in rects.iter().take(display_count).enumerate() {
        let color = COLORS[i % COLORS.len()];
        let ch = RECT_CHARS[i % RECT_CHARS.len()];
        println!(
            "│ {}{}{} Rect {:2}: x={:2}, y={:2}, w={:2}, h={:2}  (площадь: {:3})     │",
            color,
            ch,
            RESET,
            i,
            r[0],
            r[1],
            r[2],
            r[3],
            r[2] * r[3]
        );
    }

    if rect_count > display_count {
        println!(
            "│ ... и ещё {} прямоугольников                                │",
            rect_count - display_count
        );
    }

    print_statistics(plane, rects, rect_count);
}

pub fn print_statistics(plane: &[u32; 32], rects: &[Rect], rect_count: usize) {
    let total_area: u32 = rects.iter().take(rect_count).map(|r| r[2] * r[3]).sum();
    let original_pixels: u32 = plane.iter().map(|x| x.count_ones()).sum();
    let compression = if rect_count > 0 {
        original_pixels as f32 / rect_count as f32
    } else {
        0.0
    };

    println!("├─────────────────────────────────────────────────────────────┤");
    println!("│ СТАТИСТИКА:                                                 │");
    println!(
        "│   Исходных пикселей:      {:4}                              │",
        original_pixels
    );
    println!(
        "│   Всего прямоугольников:  {:4}                              │",
        rect_count
    );
    println!(
        "│   Покрыто пикселей:       {:4}                              │",
        total_area
    );
    println!(
        "│   Сжатие (пикс/прям):     {:5.1}x                            │",
        compression
    );

    // Верификация
    if original_pixels == total_area {
        println!("│   ✅ Верификация: OK                                        │");
    } else {
        println!(
            "│   ❌ Верификация: ОШИБКА (разница: {})               │",
            (original_pixels as i32 - total_area as i32).abs()
        );
    }
    println!("└─────────────────────────────────────────────────────────────┘");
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

pub fn print_benchmark_results(
    chunk_count: usize,
    total_cubes: u64,
    total_rects: u64,
    total_rect_area: u64,
    total_pixels: u64,
    gpu_time_ms: f64,
    total_time_ms: f64,
    cpu_overhead_ms: f64,
    batch_count: usize,
    actual_transfer_bytes: usize,
) {
    let throughput_chunks = chunk_count as f64 / (total_time_ms / 1000.0);
    let throughput_cubes = total_cubes as f64 / (total_time_ms / 1000.0);
    let transfer_bandwidth = actual_transfer_bytes as f64 / (total_time_ms / 1000.0);

    // GPU utilization = (total_time - cpu_overhead) / total_time
    let gpu_active_time = total_time_ms - cpu_overhead_ms;
    let gpu_utilization = (gpu_active_time / total_time_ms) * 100.0;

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
        let pct = diff as f64 / total_pixels as f64 * 100.0;
        println!(
            "║     ❌ ОШИБКА! Разница: {} ({:.2}%)                     ║",
            diff, pct
        );
    }
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  ⏱️  ТАЙМИНГИ:                                                     ║");
    println!(
        "║     Общее время:           {:>8.2} мс                          ║",
        total_time_ms
    );
    println!(
        "║     CPU overhead:          {:>8.2} мс ({:>5.1}%)               ║",
        cpu_overhead_ms,
        cpu_overhead_ms / total_time_ms * 100.0
    );
    println!(
        "║     GPU активное время:    {:>8.2} мс ({:>5.1}%)               ║",
        gpu_active_time, gpu_utilization
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  📈 ПРОПУСКНАЯ СПОСОБНОСТЬ:                                       ║");
    println!(
        "║     {:>12.0} чанков/сек                                     ║",
        throughput_chunks
    );
    println!(
        "║     {:>12.0} кубов/сек                                      ║",
        throughput_cubes
    );
    println!(
        "║     {:>12.0} прям-ков/сек                                   ║",
        total_rects as f64 / (total_time_ms / 1000.0)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  💾 TRANSFER:                                                     ║");
    println!(
        "║     Всего передано:        {:>10}                            ║",
        format_bytes(actual_transfer_bytes)
    );
    println!(
        "║     Bandwidth:             {:>12}                          ║",
        format_bandwidth(transfer_bandwidth)
    );
    println!("╠═══════════════════════════════════════════════════════════════════╣");
    println!("║  🚀 ЭФФЕКТИВНОСТЬ:                                                ║");
    println!(
        "║     Avg per chunk:         {:>8.4} мс                          ║",
        total_time_ms / chunk_count as f64
    );
    println!(
        "║     Avg per batch:         {:>8.2} мс                          ║",
        total_time_ms / batch_count as f64
    );
    println!(
        "║     GPU utilization:       {:>8.1}%                            ║",
        gpu_utilization
    );
    println!("╚═══════════════════════════════════════════════════════════════════╝");
}

pub fn print_progress(current: usize, total: usize) {
    let percentage = (current as f32 / total as f32 * 100.0) as usize;
    let bar_width = 40;
    let filled = (current * bar_width) / total;

    print!("\r  [");
    for i in 0..bar_width {
        if i < filled {
            print!("█");
        } else {
            print!("░");
        }
    }
    print!("] {:>3}% ({}/{})", percentage, current, total);

    use std::io::Write;
    std::io::stdout().flush().ok();
}

pub fn finish_progress() {
    println!();
}
