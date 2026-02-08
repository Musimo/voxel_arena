// main.rs

mod animations;
mod app;
mod camera;
mod chunk;
mod chunk_renderer;
mod gpu_batch_mesher;
mod gpu_pipeline;
mod gpu_world_gen;
mod render_buffers;
mod shaders;
mod simplex_noise;
mod types;

use crate::app::App;
use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let render_distance = if args.len() > 1 {
        args[1].parse().unwrap_or(8)
    } else {
        100
    };

    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("              🎮 GPU Chunk Renderer");
    println!(
        "              📦 Initial render distance: {}",
        render_distance
    );
    println!("═══════════════════════════════════════════════════════════════");

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(render_distance);

    event_loop.run_app(&mut app).unwrap();
}
