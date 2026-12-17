# GreedyMesh Arena

Standalone Vulkan (`vulkano 0.35`) benchmark harness and interactive 3D voxel viewer for evaluating and comparing **pluggable greedy meshing algorithms** under identical conditions.

## What Is Included

- Full Vulkan rendering engine (instanced quads, Cascaded Variance Shadow Maps, per-fragment voxel AO, FPS camera)
- Procedural GPU terrain + 3D cave world generator (`compute_worldgen.glsl`)
- Interactive real-time animations (Wave, Matrix Rain, Pulsar, GPU City Growth)
- Pluggable [`Mesher`](src/mesher.rs) trait & single-line module registry ([`src/meshers/mod.rs`](src/meshers/mod.rs))
- Exact parallel CPU voxel-face **correctness verifier** ([`src/verifier.rs`](src/verifier.rs)) checking missing faces, hidden/extra faces, overlapping quads, bounds, and overflows
- **Headless Vulkan compute benchmark suite** ([`src/benchmark_suite.rs`](src/benchmark_suite.rs)) with 8 standardized scenarios and automatic **summary comparison tables** (Terminal, Markdown, CSV, JSON)
- Trivial non-greedy `naive_1x1` CPU baseline so the project compiles, renders, and benchmarks out of the box

## Quick Start

### List Registered Meshers

```bash
cargo run --release -- list
```

### Run Headless Benchmark & Summary Table

```bash
# Full benchmark across all 8 scenarios (with exact correctness verification)
cargo run --release -- bench

# Fast subset (terrain_small, terrain_medium, caves_dense, flat_best, checkerboard)
cargo run --release -- bench --quick

# Filter specific meshers and export reports
cargo run --release -- bench \
  --only my_mesher_a,my_mesher_b \
  --json results/run.json \
  --markdown results/summary.md \
  --csv results/results.csv
```

### Compare Results From Separate Runs (JSON Merge)

If different implementations were benchmarked separately (e.g., in separate copies/branches):

```bash
cargo run --release -- compare results/model_a.json results/model_b.json results/model_c.json \
  --markdown results/comparison.md \
  --csv results/comparison.csv
```

### Interactive 3D Viewer

```bash
cargo run --release -- view --mesher naive_1x1 --rd 16
```

Useful viewer hotkeys:
- `WASD` / `Space` / `Shift` + Mouse (click to capture, `Esc` to release) — fly camera
- `M` / `Tab` — hot-switch active mesher live on the exact same world
- `V` — run exact correctness verification on the currently displayed mesh
- `G` — regenerate world, `R` — remesh current world, `B` — print benchmark report
- `1`/`2`/`3`/`4`/`0` — animations (Wave / Matrix / Pulsar / GPU City / Off)
- `+/-` and `]/[ ` — adjust XZ / Y world size (then press `G`)

## Adding a New Greedy Mesher Module

See **[MESHER_SPEC.md](MESHER_SPEC.md)** for the full technical contract (buffer layouts, `QuadData` bit packing, face axes, boundary rules, Vulkan features, and evaluation criteria).

In short:
1. Create your implementation in `src/meshers/<your_name>.rs` (or `src/meshers/<your_name>/mod.rs`).
2. Implement `Mesher` and `ConstructibleMesher`.
3. Register it with one line in `src/meshers/mod.rs`:
   ```rust
   mod your_name;
   // inside register_meshers():
   MesherRegistration::new::<your_name::YourMesher>(),
   ```
4. Verify and benchmark:
   ```bash
   cargo run --release -- bench --only your_name --quick
   ```
