// cli.rs — Reusable CLI entrypoint for both the clean contestant arena and external judge runners

use winit::event_loop::{ControlFlow, EventLoop};

use crate::animations::gpu_morph_animation::MorphPattern;
use crate::animations::mesh_voxelizer::{PolyMesh, PolyModelPreset, load_obj_mesh};
use crate::app::App;
use crate::benchmark_suite::{self, BenchConfig};
use crate::mesher::MesherRegistration;
use crate::race::RaceScenario;

pub fn print_usage() {
    println!(
        r#"
greedymesh-arena — Pluggable GPU Greedy Mesh Benchmark, Live Mega-World & Viewer

USAGE:
    <bin>                              Launch 3D viewer (default mesher, RD=16)
    <bin> <RD>                         Launch 3D viewer with XZ render distance <RD>
    <bin> live [OPTIONS]               Launch UNTHROTTLED 2.4-Billion-Voxel Live GPU World!
    <bin> model [OPTIONS]              Launch Live 3D Polygonal Model Voxelizer (moves, rotates, morphs)!
    <bin> view [OPTIONS]               Launch interactive 3D viewer
    <bin> race [OPTIONS]               Launch 3D side-by-side Mesher Race
    <bin> bench [OPTIONS]              Run headless benchmark suite & summary tables
    <bin> compare <FILE.json>... [OPT] Merge & compare saved JSON benchmark reports
    <bin> list                         List all registered mesher modules

LIVE MEGA-WORLD OPTIONS (unthrottled real-time full-world remesh every frame!):
    --mesher <id>         Starting mesher id (Tab/M switches live at any time!)
    --rd <N>              XZ size in chunks (default: 192 => 192x2x192 = 73,728 ch = 2.42B voxels)
    --height <N>          Y height in chunks (default: 2)
    --pattern <name>      ocean | city | gyroid (default: ocean)

3D MODEL VOXELIZER OPTIONS (animated polygonal 3D mesh voxelized & greedy-meshed every frame!):
    --mesher <id>         Starting mesher id (Tab/M switches live at any time!)
    --model <name>        knot | ship | mech | morph | moon | collision (default: knot)
    --obj <PATH>          Load any Wavefront .obj polygonal 3D model
    --rd <N>              XZ resolution in chunks (default: 8 => 256x192x256 voxels)
    --height <N>          Y resolution in chunks (default: 6)
    --shell               Use hollow surface-shell voxelization instead of solid XOR fill
    --no-deform           Disable shape deformation / articulation (rigid motion & rotation only)
    --floor               Show a docking platform floor beneath the model (off by default in space)

VIEW OPTIONS:
    --mesher <id>         Mesher id to start with (default: first registered)
    --rd <N>              XZ render distance in chunks (default: 16)
    --height <N>          Y height in chunks (default: 2)

RACE OPTIONS:
    --only <id1,id2,...>  Race only specified mesher IDs (default: all registered)
    --scenario <name>     Race workload: medium | large | caves | flat (default: large)

BENCH OPTIONS:
    --only <id1,id2,...>  Benchmark only specified mesher IDs
    --scenarios <s1,...>  Benchmark only specified scenario IDs
    --quick               Run fast scenario subset (small, medium, caves, flat, checkerboard)
    --iters <N>           Timed iterations per scenario (default: 7)
    --warmup <N>          Warmup iterations per scenario (default: 2)
    --no-verify           Skip exact voxel-face verification
    --json <PATH>         Save detailed results as JSON (for later `compare`)
    --markdown <PATH>     Save summary tables as Markdown (.md)
    --csv <PATH>          Save raw measurements as CSV (.csv)

COMPARE OPTIONS:
    --markdown <PATH>     Save comparison summary table as Markdown (.md)
    --csv <PATH>          Save comparison measurements as CSV (.csv)

SCENARIO IDS:
    terrain_small, terrain_medium, terrain_large, terrain_huge,
    caves_dense, flat_best, checkerboard, dynamic_city, dynamic_model
"#
    );
}

pub fn run_cli(registry: Vec<MesherRegistration>) {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.is_empty() {
        run_viewer(16, 2, None, registry);
        return;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
        }
        "list" => {
            println!("\nRegistered meshers ({}):", registry.len());
            for (i, m) in registry.iter().enumerate() {
                println!(
                    "  {}. [{}] {} — {}",
                    i + 1,
                    m.info.id,
                    m.info.name,
                    m.info.description
                );
            }
            println!();
        }
        "live" => {
            let mut rd_xz = 192usize;
            let mut rd_y = 2usize;
            let mut mesher_id: Option<String> = None;
            let mut pattern = MorphPattern::Ocean;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--rd" => {
                        i += 1;
                        rd_xz = args[i].parse().expect("--rd expects an integer");
                    }
                    "--height" => {
                        i += 1;
                        rd_y = args[i].parse().expect("--height expects an integer");
                    }
                    "--mesher" => {
                        i += 1;
                        mesher_id = Some(args[i].clone());
                    }
                    "--pattern" => {
                        i += 1;
                        pattern = MorphPattern::from_str_opt(&args[i]).unwrap_or_else(|| {
                            eprintln!("Unknown pattern '{}'. Use: ocean, city, gyroid", args[i]);
                            std::process::exit(1);
                        });
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            rd_xz = n;
                        } else {
                            eprintln!("Unknown option for `live`: {}", other);
                            print_usage();
                            std::process::exit(1);
                        }
                    }
                }
                i += 1;
            }

            run_live(rd_xz, rd_y, mesher_id.as_deref(), pattern, registry);
        }
        "model" | "voxelize" => {
            let mut rd_xz = 8usize;
            let mut rd_y = 6usize;
            let mut mesher_id: Option<String> = None;
            let mut preset = PolyModelPreset::TrefoilKnot;
            let mut obj_path: Option<String> = None;
            let mut solid = true;
            let mut deform = true;
            let mut floor = false;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--rd" => {
                        i += 1;
                        rd_xz = args[i].parse().expect("--rd expects an integer");
                    }
                    "--height" => {
                        i += 1;
                        rd_y = args[i].parse().expect("--height expects an integer");
                    }
                    "--mesher" => {
                        i += 1;
                        mesher_id = Some(args[i].clone());
                    }
                    "--model" => {
                        i += 1;
                        preset = PolyModelPreset::from_str_opt(&args[i]).unwrap_or_else(|| {
                            eprintln!(
                                "Unknown model '{}'. Use: knot, ship, mech, morph, moon, collision",
                                args[i]
                            );
                            std::process::exit(1);
                        });
                    }
                    "--obj" => {
                        i += 1;
                        obj_path = Some(args[i].clone());
                    }
                    "--shell" => solid = false,
                    "--no-deform" => deform = false,
                    "--floor" => floor = true,
                    "--no-floor" => floor = false,
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            rd_xz = n;
                        } else {
                            eprintln!("Unknown option for `model`: {}", other);
                            print_usage();
                            std::process::exit(1);
                        }
                    }
                }
                i += 1;
            }

            let custom_mesh = obj_path.map(|p| {
                load_obj_mesh(&p).unwrap_or_else(|e| {
                    eprintln!("Error loading OBJ: {}", e);
                    std::process::exit(1);
                })
            });

            run_model(
                rd_xz,
                rd_y,
                mesher_id.as_deref(),
                preset,
                custom_mesh,
                solid,
                deform,
                floor,
                registry,
            );
        }
        "view" => {
            let mut rd_xz = 16usize;
            let mut rd_y = 2usize;
            let mut mesher_id: Option<String> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--rd" => {
                        i += 1;
                        rd_xz = args[i].parse().expect("--rd expects an integer");
                    }
                    "--height" => {
                        i += 1;
                        rd_y = args[i].parse().expect("--height expects an integer");
                    }
                    "--mesher" => {
                        i += 1;
                        mesher_id = Some(args[i].clone());
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            rd_xz = n;
                        } else {
                            eprintln!("Unknown option for `view`: {}", other);
                            print_usage();
                            std::process::exit(1);
                        }
                    }
                }
                i += 1;
            }

            run_viewer(rd_xz, rd_y, mesher_id.as_deref(), registry);
        }
        "race" => {
            let mut only_meshers: Option<Vec<String>> = None;
            let mut scenario = RaceScenario::TerrainLarge;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--only" => {
                        i += 1;
                        only_meshers = Some(
                            args[i]
                                .split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect(),
                        );
                    }
                    "--scenario" => {
                        i += 1;
                        scenario = RaceScenario::from_str_opt(&args[i]).unwrap_or_else(|| {
                            eprintln!(
                                "Unknown race scenario '{}'. Use: medium, large, caves, flat",
                                args[i]
                            );
                            std::process::exit(1);
                        });
                    }
                    other => {
                        eprintln!("Unknown option for `race`: {}", other);
                        print_usage();
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            run_race(only_meshers, scenario, registry);
        }
        "bench" => {
            let mut cfg = BenchConfig::default();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--only" => {
                        i += 1;
                        cfg.only_meshers = Some(
                            args[i]
                                .split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect(),
                        );
                    }
                    "--scenarios" => {
                        i += 1;
                        cfg.only_scenarios = Some(
                            args[i]
                                .split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect(),
                        );
                    }
                    "--quick" => cfg.quick = true,
                    "--no-verify" => cfg.verify = false,
                    "--iters" => {
                        i += 1;
                        cfg.timed_iters = args[i].parse().expect("--iters expects an integer");
                    }
                    "--warmup" => {
                        i += 1;
                        cfg.warmup_iters = args[i].parse().expect("--warmup expects an integer");
                    }
                    "--json" => {
                        i += 1;
                        cfg.json_out = Some(args[i].clone());
                    }
                    "--markdown" | "--md" => {
                        i += 1;
                        cfg.markdown_out = Some(args[i].clone());
                    }
                    "--csv" => {
                        i += 1;
                        cfg.csv_out = Some(args[i].clone());
                    }
                    other => {
                        eprintln!("Unknown option for `bench`: {}", other);
                        print_usage();
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            benchmark_suite::run_benchmark_suite(&registry, &cfg);
        }
        "compare" => {
            let mut files = Vec::new();
            let mut markdown_out: Option<String> = None;
            let mut csv_out: Option<String> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--markdown" | "--md" => {
                        i += 1;
                        markdown_out = Some(args[i].clone());
                    }
                    "--csv" => {
                        i += 1;
                        csv_out = Some(args[i].clone());
                    }
                    path => files.push(path.to_string()),
                }
                i += 1;
            }

            if files.is_empty() {
                eprintln!("`compare` requires at least one JSON file.");
                print_usage();
                std::process::exit(1);
            }

            benchmark_suite::compare_json_reports(
                &files,
                markdown_out.as_deref(),
                csv_out.as_deref(),
            );
        }
        other => {
            if let Ok(rd) = other.parse::<usize>() {
                run_viewer(rd, 2, None, registry);
            } else {
                eprintln!("Unknown subcommand: {}", other);
                print_usage();
                std::process::exit(1);
            }
        }
    }
}

fn run_viewer(
    rd_xz: usize,
    rd_y: usize,
    mesher_id: Option<&str>,
    registry: Vec<MesherRegistration>,
) {
    println!();
    println!("===============================================================");
    println!("  GREEDYMESH ARENA — INTERACTIVE VIEWER");
    println!(
        "  World: {}x{}x{} | Mesher: {}",
        rd_xz,
        rd_y,
        rd_xz,
        mesher_id.unwrap_or("default")
    );
    println!("===============================================================");

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(rd_xz, rd_y, mesher_id, registry);
    event_loop.run_app(&mut app).unwrap();
}

fn run_live(
    rd_xz: usize,
    rd_y: usize,
    mesher_id: Option<&str>,
    pattern: MorphPattern,
    registry: Vec<MesherRegistration>,
) {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new_live(rd_xz, rd_y, mesher_id, pattern, registry);
    event_loop.run_app(&mut app).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn run_model(
    rd_xz: usize,
    rd_y: usize,
    mesher_id: Option<&str>,
    preset: PolyModelPreset,
    custom_mesh: Option<PolyMesh>,
    solid: bool,
    deform: bool,
    floor: bool,
    registry: Vec<MesherRegistration>,
) {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new_model(
        rd_xz,
        rd_y,
        mesher_id,
        preset,
        custom_mesh,
        solid,
        deform,
        floor,
        registry,
    );
    event_loop.run_app(&mut app).unwrap();
}

fn run_race(
    only_meshers: Option<Vec<String>>,
    scenario: RaceScenario,
    registry: Vec<MesherRegistration>,
) {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new_race(only_meshers, scenario, registry);
    event_loop.run_app(&mut app).unwrap();
}
