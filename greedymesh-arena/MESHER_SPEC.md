# Greedy Mesher Implementation Specification

Your task is to implement a high-performance **voxel greedy meshing** module for `greedymesh-arena`.

All engine infrastructure (Vulkan device/queue, procedural GPU worldgen, renderer, shadows, AO, animations, exact correctness verifier, and headless benchmark suite) is already provided. You only need to add your mesher module under `src/meshers/` and register it in `src/meshers/mod.rs`.

> **Rule**: Do not modify the harness, renderer shaders, verifier, or benchmark suite. Keep your entire implementation self-contained inside `src/meshers/<your_id>.rs` (or `src/meshers/<your_id>/`).

---

## 1. Input Data Format (`chunks_buffer`)

Voxel worlds are 3D grids of `32 × 32 × 32` binary chunks (`1 bit` per voxel: `1 = solid`, `0 = air`), already resident on the GPU in `input.chunks_buffer: Subbuffer<[u32]>`.

- World grid dimensions: `dims = (size_x, size_y, size_z)` chunks.
- Total chunks: `chunk_count = size_x * size_y * size_z`.
- Linear chunk index for chunk coordinates `(cx, cy, cz)`:
  ```text
  chunk_idx = cx * (size_y * size_z) + cy * size_z + cz
  ```
- Each chunk occupies `1024` consecutive `u32` words (`32 × 32` vertical columns):
  ```text
  column = chunks_buffer[chunk_idx * 1024 + x + z * 32]
  ```
  where `x ∈ [0, 31]`, `z ∈ [0, 31]`, and bit `y ∈ [0, 31]` (`(column >> y) & 1`) indicates whether voxel `(x, y, z)` is solid.

### World & Chunk Boundary Rules

1. **Interior chunk boundaries**: Faces between two adjacent chunks MUST be culled when the neighboring voxel in the adjacent chunk is solid.
2. **Outer world boundaries**: Voxels outside `[0..size_x*32, 0..size_y*32, 0..size_z*32)` are treated as **AIR (0)**. Therefore, solid voxels on the outer border of the world MUST emit their outward-facing faces.
3. Quads are emitted per chunk (`chunk_idx`) and must not extend outside the `32 × 32 × 32` bounds of their chunk.

---

## 2. Output Data Format (`output_quads_buffer`)

Your mesher writes packed `QuadData` structs (8 bytes each) into `input.output_quads_buffer[0..total_quads]` and returns `MeshOutput { total_quads }`.

```rust
#[repr(C)]
pub struct QuadData {
    pub packed_data: u32,
    pub chunk_idx_ao: u32,
}
```

### Bit Packing

- **`packed_data`** (28 bits used):
  ```text
  bits  0..5  : x       (0..31)
  bits  5..10 : y       (0..31)
  bits 10..15 : z       (0..31)
  bits 15..20 : w - 1   (0..31 -> width  w in 1..=32)
  bits 20..25 : h - 1   (0..31 -> height h in 1..=32)
  bits 25..28 : face    (0..5)
  ```
  In GLSL:
  ```glsl
  uint packed_data = (x & 31u)
      | ((y & 31u) << 5u)
      | ((z & 31u) << 10u)
      | (((w - 1u) & 31u) << 15u)
      | (((h - 1u) & 31u) << 20u)
      | ((face & 7u) << 25u);
  ```
- **`chunk_idx_ao`**:
  ```text
  bits  0..20 : chunk_idx (0..chunk_count - 1)
  ```
  (Ambient occlusion is computed per-fragment by the engine's fragment shader directly from `chunks_buffer`, so you only need to store `chunk_idx`.)

### Exact Face & Axis Mapping (from `src/shaders/vertex.glsl`)

| `face` | Direction | Normal | Plane Offset | `w` Axis (extent) | `h` Axis (extent) | Valid Bounds |
|---:|:---|:---|:---|:---|:---|:---|
| `0` | `+X` | `(+1, 0, 0)` | `x + 1` | `Z`: `[z, z + w)` | `Y`: `[y, y + h)` | `z + w <= 32`, `y + h <= 32` |
| `1` | `-X` | `(-1, 0, 0)` | `x`     | `Z`: `[z, z + w)` | `Y`: `[y, y + h)` | `z + w <= 32`, `y + h <= 32` |
| `2` | `+Y` | `(0, +1, 0)` | `y + 1` | `X`: `[x, x + w)` | `Z`: `[z, z + h)` | `x + w <= 32`, `z + h <= 32` |
| `3` | `-Y` | `(0, -1, 0)` | `y`     | `X`: `[x, x + w)` | `Z`: `[z, z + h)` | `x + w <= 32`, `z + h <= 32` |
| `4` | `+Z` | `(0, 0, +1)` | `z + 1` | `X`: `[x, x + w)` | `Y`: `[y, y + h)` | `x + w <= 32`, `y + h <= 32` |
| `5` | `-Z` | `(0, 0, -1)` | `z`     | `X`: `[x, x + w)` | `Y`: `[y, y + h)` | `x + w <= 32`, `y + h <= 32` |

> **Pay close attention to `w` vs `h` on faces 0 & 1 (`+X`/`-X`)**: `w` spans `Z` and `h` spans `Y`!

---

## 3. Rust Interface (`src/mesher.rs`)

Implement both `ConstructibleMesher` and `Mesher`:

```rust
pub trait ConstructibleMesher: Mesher + 'static {
    fn static_info() -> MesherInfo;
    fn new(ctx: &MesherContext, max_chunks: usize, max_total_quads: usize) -> Self;
}

pub trait Mesher: Send {
    fn info(&self) -> MesherInfo;
    fn mesh(&mut self, input: &MeshInput) -> MeshOutput;
    fn extra_vram_bytes(&self) -> u64 { 0 }
}
```

### Important Contract Rules

1. **Synchronization**: `mesh()` MUST ensure all GPU writes to `input.output_quads_buffer` are complete (fence waited) before returning.
2. **Immutability**: Do NOT modify `input.chunks_buffer`.
3. **Bounds safety**: Never write past `input.max_total_quads` in `input.output_quads_buffer`. Still return the true total quad count so overflow is detected cleanly.
4. **General dimensions**: Your mesher may be called repeatedly with different `dims` (including non-cubic grids like `32×4×32` or `100×2×100`) as long as `dims.total_chunks() <= max_chunks`.
5. **Honest memory reporting**: Report all internally allocated GPU/host buffers in `extra_vram_bytes()`.
6. **Shaders**: You may use inline `vulkano_shaders::shader!` or external `.glsl` files inside `src/meshers/`. You are free to use any number of compute passes, subgroup operations, bit manipulation, shared memory, indirect dispatch, prefix sums, etc. Optional Vulkan features (`shader_int64`, `shader_int16`, `shader_int8`, 8/16-bit storage, memory model) are automatically enabled when supported by the GPU.

---

## 4. Verification & Evaluation Criteria

Run the harness at any time to verify correctness and benchmark performance:

```bash
# Quick check & benchmark (5 scenarios)
cargo run --release -- bench --only <your_id> --quick

# Full benchmark (all 8 scenarios including 100x2x100 = 20,000 chunks & dynamic city)
cargo run --release -- bench --only <your_id>

# Interactive visual inspection
cargo run --release -- view --mesher <your_id> --rd 32
```

Implementations are judged on:
1. **Correctness (mandatory)**: `PASS` on all 8 scenarios — 0 missing faces, 0 extra/hidden faces, 0 overlapping quads, 0 invalid quads, no buffer overflow.
2. **Meshing Speed (primary)**: Median execution time (ms), geometric mean across scenarios, and throughput (`MCh/s`), including large-scale (`100×2×100`) and dynamic per-frame remeshing (`dynamic_city`).
3. **Compression Quality**: Total output quad count and compression ratio (`expected_unit_faces / output_quads`) — fewer quads directly improves rendering and shadow-map FPS.
4. **Memory Efficiency**: Extra VRAM allocated internally by the mesher (`extra_vram_bytes()`).
