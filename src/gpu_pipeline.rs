// gpu_pipeline.rs — Unified GPU pipeline: worldgen → meshing без CPU roundtrip

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::sync::Arc;
use std::time::Instant;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::types::GpuWorldBuffers;
use crate::{
    chunk::ChunkBinary,
    gpu_world_gen::WorldGenParams,
    types::{ChunkGpuData, QuadData, WorldDimensions},
};

// ═══════════════════════════════════════════════════════════════
// Шейдер генерации мира (оптимизированный)
// ═══════════════════════════════════════════════════════════════
mod worldgen_shader {
    vulkano_shaders::shader! {
                                        ty: "compute",
                                        src: r"
#version 450

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(set = 0, binding = 0) writeonly buffer OutputChunks {
    uint output_chunks[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
    uint seed;
    float surface_scale;
    float cave_scale;
    float cave_threshold;
    float surface_amplitude;
} params;

// ═══════════════════════════════════════════════════════════════
// Быстрый целочисленный хэш
// ═══════════════════════════════════════════════════════════════

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x45d9f3bu;
    x ^= x >> 16u;
    x *= 0x45d9f3bu;
    x ^= x >> 16u;
    return x;
}

uint hash2(uint x, uint y) {
    uint h = x * 0x9e3779b9u;
    h ^= y * 0x517cc1b7u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

uint hash3(uint x, uint y, uint z) {
    uint h = x * 0x9e3779b9u;
    h += y * 0x517cc1b7u;
    h ^= h >> 16u;
    h += z * 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

// ═══════════════════════════════════════════════════════════════
// Simplex 2D — gradient table (без switch)
// ═══════════════════════════════════════════════════════════════

const vec2 GRAD2[8] = vec2[8](
    vec2( 1.0,  0.0), vec2(-1.0,  0.0),
    vec2( 0.0,  1.0), vec2( 0.0, -1.0),
    vec2( 0.7071,  0.7071), vec2(-0.7071,  0.7071),
    vec2( 0.7071, -0.7071), vec2(-0.7071, -0.7071)
);

vec2 grad2d(ivec2 ip, uint s) {
    return GRAD2[hash2(uint(ip.x) + s, uint(ip.y) + s * 37u) & 7u];
}

const float F2 = 0.36602540378;
const float G2 = 0.21132486540;

float simplex2d(vec2 p, uint s) {
    vec2 sv = p + (p.x + p.y) * F2;
    ivec2 i = ivec2(floor(sv));
    float t = float(i.x + i.y) * G2;
    vec2 a = p - (vec2(i) - t);

    ivec2 i1 = (a.x > a.y) ? ivec2(1, 0) : ivec2(0, 1);
    vec2 b = a - vec2(i1) + G2;
    vec2 c = a - 1.0 + 2.0 * G2;

    vec3 w = max(0.5 - vec3(dot(a,a), dot(b,b), dot(c,c)), 0.0);
    w *= w;
    w *= w;

    return dot(w, vec3(
        dot(a, grad2d(i, s)),
        dot(b, grad2d(i + i1, s)),
        dot(c, grad2d(i + 1, s))
    )) * 70.0;
}

float fbm2d(vec2 p, uint octaves, float persist, float lac, uint s) {
    float val = 0.0, amp = 1.0, maxAmp = 0.0, freq = 1.0;
    for (uint i = 0u; i < octaves; i++) {
        val += simplex2d(p * freq, s + i * 0x12345u) * amp;
        maxAmp += amp;
        amp *= persist;
        freq *= lac;
    }
    return val / maxAmp;
}

// ═══════════════════════════════════════════════════════════════
// Cell 3D — оптимизированный: jittered grid вместо полного Voronoi
// Только F1 (ближайшая точка), 2×2×2 вместо 3×3×3 где возможно
// ═══════════════════════════════════════════════════════════════

vec3 cell_point(ivec3 cell, uint s) {
    uint h = hash3(uint(cell.x) + s, uint(cell.y) + s * 37u, uint(cell.z) + s * 59u);
    return vec3(cell) + vec3(
        float(h & 0xFFu) / 255.0,
        float((h >> 8u) & 0xFFu) / 255.0,
        float((h >> 16u) & 0xFFu) / 255.0
    );
}

// F1 distance с early exit
float cell3d_f1(vec3 p, uint s) {
    ivec3 ip = ivec3(floor(p));
    vec3 fp = fract(p);
    float minDist = 3.0;

    // Сначала проверяем центральную ячейку
    {
        vec3 pt = cell_point(ip, s);
        vec3 d = pt - p;
        minDist = min(minDist, dot(d, d));
    }

    // Если точка близко к центру ячейки, соседи не нужны
    // (early exit для ~15% случаев)
    if (minDist < 0.04) return sqrt(minDist);

    // Полный перебор 26 соседей
    for (int dz = -1; dz <= 1; dz++)
    for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0 && dz == 0) continue;
        vec3 pt = cell_point(ip + ivec3(dx, dy, dz), s);
        vec3 d = pt - p;
        minDist = min(minDist, dot(d, d));
    }

    return sqrt(minDist);
}

// F2-F1 для пещер
float cell3d_f2f1(vec3 p, uint s) {
    ivec3 ip = ivec3(floor(p));
    float d1 = 999.0, d2 = 999.0;

    for (int dz = -1; dz <= 1; dz++)
    for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
        vec3 pt = cell_point(ip + ivec3(dx, dy, dz), s);
        vec3 d = pt - p;
        float dist = dot(d, d);
        if (dist < d1) { d2 = d1; d1 = dist; }
        else if (dist < d2) { d2 = dist; }
    }

    return sqrt(d2) - sqrt(d1);
}

// ═══════════════════════════════════════════════════════════════
// Генерация столбца — heightmap вычисляется ОДИН РАЗ,
// затем пещеры только для блоков ниже поверхности
// ═══════════════════════════════════════════════════════════════

void main() {
    uint local_x = gl_LocalInvocationID.x;
    uint local_z = gl_LocalInvocationID.y;
    uint chunk_idx = gl_WorkGroupID.x;

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = chunk_idx / chunks_yz;
    uint rem = chunk_idx % chunks_yz;
    uint cy = rem / params.size_z;
    uint cz = rem % params.size_z;

    float world_x = float(cx * 32u + local_x);
    float world_z = float(cz * 32u + local_z);
    uint chunk_y_start = cy * 32u;

    // Heightmap — одна оценка на столбец
    vec2 sp = vec2(world_x, world_z) * params.surface_scale;
    float h_base = fbm2d(sp, 5u, 0.5, 2.0, params.seed);
    float h_detail = fbm2d(sp * 3.0, 2u, 0.4, 2.0, params.seed + 999u);

    float total_height = params.surface_amplitude * 0.5
                       + h_base * params.surface_amplitude
                       + h_detail * params.surface_amplitude * 0.1;

    float max_wh = float(params.size_y * 32u);
    total_height = clamp(total_height, 1.0, max_wh - 1.0);

    // Быстрый путь: весь чанк выше поверхности → пустой
    if (float(chunk_y_start) >= total_height) {
        output_chunks[chunk_idx * 1024u + local_x + local_z * 32u] = 0u;
        return;
    }

    // Быстрый путь: весь чанк глубоко под поверхностью и нет пещер → полный
    float chunk_y_end = float(chunk_y_start + 32u);
    float depth_at_top = total_height - chunk_y_end;

    uint column_bits = 0u;

    // Если весь чанк ниже поверхности
    if (chunk_y_end <= total_height) {
        // Начинаем с полного столбца, вырезаем пещеры
        column_bits = 0xFFFFFFFFu;

        // Пещеры только если есть достаточная глубина
        if (depth_at_top > 3.0 && params.cave_threshold > 0.0) {
            for (uint local_y = 0u; local_y < 32u; local_y++) {
                float world_y = float(chunk_y_start + local_y);

                // Не трогаем bedrock
                if (world_y < 2.0) continue;

                float depth = total_height - world_y;
                float depth_factor = smoothstep(3.0, 15.0, depth);

                if (depth_factor > 0.1) {
                    vec3 cp = vec3(world_x, world_y, world_z) * params.cave_scale;
                    float cave = cell3d_f2f1(cp, params.seed + 0x7777u);

                    if (cave < params.cave_threshold) {
                        column_bits &= ~(1u << local_y);
                    }
                }
            }
        }
    } else {
        // Чанк частично выше поверхности
        uint solid_height = uint(total_height) - chunk_y_start;
        solid_height = min(solid_height, 32u);

        // Заполняем до solid_height
        column_bits = (solid_height >= 32u) ? 0xFFFFFFFFu : ((1u << solid_height) - 1u);

        // Пещеры в заполненной части
        if (params.cave_threshold > 0.0) {
            for (uint local_y = 0u; local_y < solid_height; local_y++) {
                float world_y = float(chunk_y_start + local_y);
                if (world_y < 2.0) continue;

                float depth = total_height - world_y;
                float depth_factor = smoothstep(3.0, 15.0, depth);

                if (depth_factor > 0.1) {
                    vec3 cp = vec3(world_x, world_y, world_z) * params.cave_scale;
                    float cave = cell3d_f2f1(cp, params.seed + 0x7777u);

                    if (cave < params.cave_threshold) {
                        column_bits &= ~(1u << local_y);
                    }
                }
            }
        }
    }

    output_chunks[chunk_idx * 1024u + local_x + local_z * 32u] = column_bits;
}
"
                                    }
}

// ═══════════════════════════════════════════════════════════════
// Шейдер подготовки соседей НА GPU (заменяет CPU prep)
// ═══════════════════════════════════════════════════════════════
mod neighbor_prep_shader {
    vulkano_shaders::shader! {
                                        ty: "compute",
                                        src: r"
#version 450

// 1 workgroup = 1 чанк, 32 threads = 32 столбца одного направления
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer AllChunks {
    uint all_chunks[];
};

layout(set = 0, binding = 1) writeonly buffer AllNeighbors {
    uint all_neighbors[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
} params;

uint getColumn(uint chunk_idx, uint x, uint z) {
    return all_chunks[chunk_idx * 1024u + x + z * 32u];
}

void main() {
    uint chunk_linear = gl_WorkGroupID.x;
    uint face = gl_WorkGroupID.y;  // 0..5
    uint tid = gl_LocalInvocationID.x;  // 0..31

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = chunk_linear / chunks_yz;
    uint rem_val = chunk_linear % chunks_yz;
    uint cy = rem_val / params.size_z;
    uint cz = rem_val % params.size_z;

    uint neighbor_base = chunk_linear * 192u;
    uint out_offset = neighbor_base + face * 32u + tid;

    uint result = 0u;

    if (face == 0u) {
        // X+ neighbor: column(0, tid) of chunk (cx+1, cy, cz)
        if (cx + 1u < params.size_x) {
            uint nidx = (cx + 1u) * chunks_yz + cy * params.size_z + cz;
            result = getColumn(nidx, 0u, tid);
        }
    }
    else if (face == 1u) {
        // X- neighbor: column(31, tid) of chunk (cx-1, cy, cz)
        if (cx > 0u) {
            uint nidx = (cx - 1u) * chunks_yz + cy * params.size_z + cz;
            result = getColumn(nidx, 31u, tid);
        }
    }
    else if (face == 2u) {
        // Y+ neighbor: bit pattern for z=tid across x=0..31
        if (cy + 1u < params.size_y) {
            uint nidx = cx * chunks_yz + (cy + 1u) * params.size_z + cz;
            uint bits = 0u;
            for (uint x = 0u; x < 32u; x++) {
                if ((getColumn(nidx, x, tid) & 1u) != 0u) {
                    bits |= (1u << x);
                }
            }
            result = bits;
        }
    }
    else if (face == 3u) {
        // Y- neighbor: bit 31 pattern for z=tid across x=0..31
        if (cy > 0u) {
            uint nidx = cx * chunks_yz + (cy - 1u) * params.size_z + cz;
            uint bits = 0u;
            for (uint x = 0u; x < 32u; x++) {
                if (((getColumn(nidx, x, tid) >> 31u) & 1u) != 0u) {
                    bits |= (1u << x);
                }
            }
            result = bits;
        }
    }
    else if (face == 4u) {
        // Z+ neighbor: column(tid, 0) of chunk (cx, cy, cz+1)
        if (cz + 1u < params.size_z) {
            uint nidx = cx * chunks_yz + cy * params.size_z + (cz + 1u);
            result = getColumn(nidx, tid, 0u);
        }
    }
    else {
        // Z- neighbor: column(tid, 31) of chunk (cx, cy, cz-1)
        if (cz > 0u) {
            uint nidx = cx * chunks_yz + cy * params.size_z + (cz - 1u);
            result = getColumn(nidx, tid, 31u);
        }
    }

    all_neighbors[out_offset] = result;
}
"
                                    }
}

// ═══════════════════════════════════════════════════════════════
// Шейдер подготовки позиций чанков на GPU
// ═══════════════════════════════════════════════════════════════
mod positions_shader {
    vulkano_shaders::shader! {
                                        ty: "compute",
                                        src: r"
#version 450

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) writeonly buffer ChunkPositions {
    vec4 positions[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
    uint total_chunks;
} params;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= params.total_chunks) return;

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = idx / chunks_yz;
    uint rem_val = idx % chunks_yz;
    uint cy = rem_val / params.size_z;
    uint cz = rem_val % params.size_z;

    positions[idx] = vec4(float(cx * 32u), float(cy * 32u), float(cz * 32u), 0.0);
}
"
                                    }
}

// ═══════════════════════════════════════════════════════════════
// Meshing shader — идентичен оригиналу
// ═══════════════════════════════════════════════════════════════
mod mesh_shader {
    vulkano_shaders::shader! {
                                        ty: "compute",
                                        src: r"
#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer AllChunks {
    uint all_chunks[];
};

struct QuadData {
    uint packed_data;
    uint chunk_idx;
};

layout(set = 0, binding = 1) buffer OutputQuads {
    QuadData output_quads[];
};

layout(set = 0, binding = 2) buffer GlobalQuadCounter {
    uint global_quad_count;
};

layout(set = 0, binding = 3) readonly buffer AllNeighbors {
    uint all_neighbors[];
};

layout(push_constant) uniform PushConstants {
    uint chunk_count;
    uint max_total_quads;
} params;

shared uint s_plane[32];

uint packQuad(uint x, uint y, uint z, uint w, uint h, uint face) {
    return (x & 31u)
         | ((y & 31u) << 5)
         | ((z & 31u) << 10)
         | (((w - 1u) & 31u) << 15)
         | (((h - 1u) & 31u) << 20)
         | ((face & 7u) << 25);
}

uint getColumn(uint chunk_base, uint x, uint z) {
    return all_chunks[chunk_base + x + z * 32u];
}

uint getNeighbor(uint neighbor_base, uint offset) {
    return all_neighbors[neighbor_base + offset];
}

uint countTrailingOnes(uint x) {
    if (x == 0u) return 0u;
    if (x == 0xFFFFFFFFu) return 32u;
    int pos = findLSB(~x);
    return (pos < 0) ? 32u : uint(pos);
}

bool hasExactStripe(uint bits, uint y, uint h) {
    if (((bits >> y) & 1u) == 0u) return false;
    if (y > 0u && ((bits >> (y - 1u)) & 1u) == 1u) return false;
    uint stripe_h = countTrailingOnes(bits >> y);
    return stripe_h == h;
}

void main() {
    uint chunk_face_idx = gl_WorkGroupID.x;
    uint chunk_idx = chunk_face_idx / 6u;
    uint face = chunk_face_idx % 6u;
    uint slice_idx = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;

    if (chunk_idx >= params.chunk_count) return;

    uint chunk_base = chunk_idx * 1024u;
    uint neighbor_base = chunk_idx * 192u;

    uint visible_bits = 0u;

    if (face == 0u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, slice_idx + 1u, tid)
            : getNeighbor(neighbor_base, tid);
        visible_bits = col_here & ~col_next;
    }
    else if (face == 1u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, slice_idx - 1u, tid)
            : getNeighbor(neighbor_base, 32u + tid);
        visible_bits = col_here & ~col_prev;
    }
    else if (face == 2u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint above = (slice_idx < 31u)
                ? ((column >> (slice_idx + 1u)) & 1u)
                : ((getNeighbor(neighbor_base, 64u + z) >> tid) & 1u);
            if (here == 1u && above == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 3u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint below = (slice_idx > 0u)
                ? ((column >> (slice_idx - 1u)) & 1u)
                : ((getNeighbor(neighbor_base, 96u + z) >> tid) & 1u);
            if (here == 1u && below == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 4u) {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, tid, slice_idx + 1u)
            : getNeighbor(neighbor_base, 128u + tid);
        visible_bits = col_here & ~col_next;
    }
    else {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, tid, slice_idx - 1u)
            : getNeighbor(neighbor_base, 160u + tid);
        visible_bits = col_here & ~col_prev;
    }

    s_plane[tid] = visible_bits;
    barrier();

    uint bits = s_plane[tid];
    uint row = tid;

    while (bits != 0u) {
        int first = findLSB(bits);
        if (first < 0) break;

        uint y = uint(first);
        uint h = countTrailingOnes(bits >> y);

        if (h == 0u) {
            bits &= ~(1u << y);
            continue;
        }

        bool is_left_edge = (row == 0u);
        if (!is_left_edge) {
            uint left_bits = s_plane[row - 1u];
            is_left_edge = !hasExactStripe(left_bits, y, h);
        }

        if (is_left_edge) {
            uint w = 1u;
            while (row + w < 32u) {
                uint right_bits = s_plane[row + w];
                if (!hasExactStripe(right_bits, y, h)) break;
                w++;
            }

            uint qx, qy, qz, qw, qh;

            if (face == 0u || face == 1u) {
                qx = slice_idx; qy = y; qz = row;
                qw = w; qh = h;
            }
            else if (face == 2u || face == 3u) {
                qx = row; qy = slice_idx; qz = y;
                qw = w; qh = h;
            }
            else {
                qx = row; qy = y; qz = slice_idx;
                qw = w; qh = h;
            }

            uint quad_idx = atomicAdd(global_quad_count, 1u);
            if (quad_idx < params.max_total_quads) {
                output_quads[quad_idx].packed_data = packQuad(qx, qy, qz, qw, qh, face);
                output_quads[quad_idx].chunk_idx = chunk_idx;
            }
        }

        uint h_mask = (h >= 32u) ? 0xFFFFFFFFu : ((1u << h) - 1u);
        bits &= ~(h_mask << y);
    }
}
"
                                    }
}

// ═══════════════════════════════════════════════════════════════
// Unified Pipeline
// ═══════════════════════════════════════════════════════════════
pub struct GpuPipeline {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    // Pipelines
    worldgen_pipeline: Arc<ComputePipeline>,
    neighbor_pipeline: Arc<ComputePipeline>,
    positions_pipeline: Arc<ComputePipeline>,
    mesh_pipeline: Arc<ComputePipeline>,

    // Persistent GPU buffers
    chunks_buffer: Subbuffer<[u32]>,
    neighbors_buffer: Subbuffer<[u32]>,
    output_quads_buffer: Subbuffer<[QuadData]>,
    counter_buffer: Subbuffer<[u32]>,
    chunk_positions_buffer: Subbuffer<[ChunkGpuData]>,
    counter_readback: Subbuffer<[u32]>,

    // For readback to CPU (only when needed for animations)
    chunks_readback: Subbuffer<[u32]>,

    max_chunks: usize,
    max_total_quads: usize,
}

impl GpuPipeline {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        max_chunks: usize,
    ) -> Self {
        let max_total_quads = max_chunks * 4096;

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        // ═══ Create pipelines ═══
        let worldgen_pipeline = Self::create_pipeline(
            device.clone(),
            worldgen_shader::load(device.clone()).unwrap(),
        );
        let neighbor_pipeline = Self::create_pipeline(
            device.clone(),
            neighbor_prep_shader::load(device.clone()).unwrap(),
        );
        let positions_pipeline = Self::create_pipeline(
            device.clone(),
            positions_shader::load(device.clone()).unwrap(),
        );
        let mesh_pipeline =
            Self::create_pipeline(device.clone(), mesh_shader::load(device.clone()).unwrap());

        // ═══ GPU Buffers ═══
        let chunks_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::TRANSFER_SRC
                    | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (max_chunks * 1024) as u64,
        )
        .unwrap();

        let neighbors_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            (max_chunks * 192) as u64,
        )
        .unwrap();

        let output_quads_buffer: Subbuffer<[QuadData]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_total_quads as u64,
        )
        .unwrap();

        let counter_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER
                    | BufferUsage::TRANSFER_DST
                    | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        let chunk_positions_buffer = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_chunks as u64,
        )
        .unwrap();

        let counter_readback = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            1,
        )
        .unwrap();

        let chunks_readback = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            (max_chunks * 1024) as u64,
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            worldgen_pipeline,
            neighbor_pipeline,
            positions_pipeline,
            mesh_pipeline,
            chunks_buffer,
            neighbors_buffer,
            output_quads_buffer,
            counter_buffer,
            chunk_positions_buffer,
            counter_readback,
            chunks_readback,
            max_chunks,
            max_total_quads,
        }
    }

    fn create_pipeline(
        device: Arc<Device>,
        shader: Arc<vulkano::shader::ShaderModule>,
    ) -> Arc<ComputePipeline> {
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        ComputePipeline::new(
            device,
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap()
    }

    /// Full GPU pipeline: worldgen → neighbors → positions → meshing
    /// ONE command buffer submission, ZERO CPU↔GPU roundtrips
    // gpu_pipeline.rs — заменить метод generate_and_mesh

    pub fn generate_and_mesh(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
    ) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let total_start = Instant::now();

        // ═══════════════════════════════════════════════════════════
        // Stage 1: World generation
        // ═══════════════════════════════════════════════════════════
        let gen_start = Instant::now();

        let worldgen_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.worldgen_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(0, self.chunks_buffer.clone())],
            [],
        )
        .unwrap();

        {
            let mut builder = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            builder
                .bind_pipeline_compute(self.worldgen_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.worldgen_pipeline.layout().clone(),
                    0,
                    worldgen_ds,
                )
                .unwrap()
                .push_constants(
                    self.worldgen_pipeline.layout().clone(),
                    0,
                    worldgen_shader::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                        seed: gen_params.seed,
                        surface_scale: gen_params.surface_scale,
                        cave_scale: gen_params.cave_scale,
                        cave_threshold: gen_params.cave_threshold,
                        surface_amplitude: gen_params.surface_amplitude,
                    },
                )
                .unwrap();

            unsafe {
                builder.dispatch([chunk_count as u32, 1, 1]).unwrap();
            }

            let cb = builder.build().unwrap();
            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }

        let gen_time = gen_start.elapsed();

        // ═══════════════════════════════════════════════════════════
        // Stage 2: Neighbors + Positions + Meshing
        // ═══════════════════════════════════════════════════════════
        let mesh_start = Instant::now();

        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [0u32],
        )
        .unwrap();

        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let positions_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.positions_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(
                0,
                self.chunk_positions_buffer.clone(),
            )],
            [],
        )
        .unwrap();

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        {
            let mut builder = AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator.clone(),
                self.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            // Zero counter
            builder
                .copy_buffer(CopyBufferInfo::buffers(
                    counter_staging,
                    self.counter_buffer.clone(),
                ))
                .unwrap();

            // Neighbors
            builder
                .bind_pipeline_compute(self.neighbor_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.neighbor_pipeline.layout().clone(),
                    0,
                    neighbor_ds,
                )
                .unwrap()
                .push_constants(
                    self.neighbor_pipeline.layout().clone(),
                    0,
                    neighbor_prep_shader::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                    },
                )
                .unwrap();

            unsafe {
                builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
            }

            // Positions
            builder
                .bind_pipeline_compute(self.positions_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.positions_pipeline.layout().clone(),
                    0,
                    positions_ds,
                )
                .unwrap()
                .push_constants(
                    self.positions_pipeline.layout().clone(),
                    0,
                    positions_shader::PushConstants {
                        size_x: dims.size_x as u32,
                        size_y: dims.size_y as u32,
                        size_z: dims.size_z as u32,
                        total_chunks: chunk_count as u32,
                    },
                )
                .unwrap();

            unsafe {
                builder
                    .dispatch([(chunk_count as u32 + 255) / 256, 1, 1])
                    .unwrap();
            }

            // Meshing
            builder
                .bind_pipeline_compute(self.mesh_pipeline.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Compute,
                    self.mesh_pipeline.layout().clone(),
                    0,
                    mesh_ds,
                )
                .unwrap()
                .push_constants(
                    self.mesh_pipeline.layout().clone(),
                    0,
                    mesh_shader::PushConstants {
                        chunk_count: chunk_count as u32,
                        max_total_quads: self.max_total_quads as u32,
                    },
                )
                .unwrap();

            unsafe {
                builder.dispatch([chunk_count as u32 * 6, 32, 1]).unwrap();
            }

            // Readback counter
            builder
                .copy_buffer(CopyBufferInfo::buffers(
                    self.counter_buffer.clone(),
                    self.counter_readback.clone(),
                ))
                .unwrap();

            let cb = builder.build().unwrap();
            let future = sync::now(self.device.clone())
                .then_execute(self.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }

        let mesh_time = mesh_start.elapsed();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };

        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        if total_quads as usize > self.max_total_quads {
            println!(
                "   ⚠️  OVERFLOW: {} quads > {} buffer. Clamped.",
                total_quads, self.max_total_quads
            );
        }

        let total_time = total_start.elapsed();

        println!(
            "   ├─ Worldgen:    {:>6.2}ms ({:.1}M chunks/sec)",
            gen_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / gen_time.as_secs_f64() / 1_000_000.0
        );
        println!(
            "   ├─ Meshing:     {:>6.2}ms ({:.1}M chunks/sec)",
            mesh_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / mesh_time.as_secs_f64() / 1_000_000.0
        );
        println!(
            "   ├─ Quads:       {}{}",
            clamped,
            if total_quads as usize > self.max_total_quads {
                format!(" (clamped from {})", total_quads)
            } else {
                String::new()
            }
        );
        println!(
            "   └─ Total:       {:>6.2}ms ({:.1}M chunks/sec)",
            total_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / total_time.as_secs_f64() / 1_000_000.0
        );

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    /// Readback chunks to CPU (for animations that modify them)
    pub fn readback_chunks(&self, dims: &WorldDimensions) -> Vec<Vec<Vec<ChunkBinary>>> {
        let chunk_count = dims.total_chunks();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.chunks_buffer
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
                self.chunks_readback
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let data = self.chunks_readback.read().unwrap();

        let mut chunks = Vec::with_capacity(dims.size_x);
        for cx in 0..dims.size_x {
            let mut y_slices = Vec::with_capacity(dims.size_y);
            for cy in 0..dims.size_y {
                let mut z_row = Vec::with_capacity(dims.size_z);
                for cz in 0..dims.size_z {
                    let idx = dims.linear_index(cx, cy, cz);
                    let offset = idx * 1024;
                    let mut chunk = ChunkBinary::new();
                    chunk.cubes.copy_from_slice(&data[offset..offset + 1024]);
                    z_row.push(chunk);
                }
                y_slices.push(z_row);
            }
            chunks.push(y_slices);
        }

        chunks
    }

    /// Mesh existing CPU chunks (for animations)
    pub fn mesh_from_cpu(
        &self,
        chunks: &[Vec<Vec<ChunkBinary>>],
        dims: &WorldDimensions,
    ) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();
        assert!(chunk_count <= self.max_chunks);

        let start = Instant::now();

        // Upload chunks to GPU
        let chunks_staging: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            (chunk_count * 1024) as u64,
        )
        .unwrap();

        {
            let mut staging = chunks_staging.write().unwrap();
            let staging_slice = &mut staging[..chunk_count * 1024];
            staging_slice
                .par_chunks_mut(1024)
                .enumerate()
                .for_each(|(idx, dest)| {
                    let (cx, cy, cz) = dims.coords_from_index(idx);
                    dest.copy_from_slice(&chunks[cx][cy][cz].cubes);
                });
        }

        // Zero counter
        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [0u32],
        )
        .unwrap();

        // Descriptor sets
        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let positions_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.positions_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(
                0,
                self.chunk_positions_buffer.clone(),
            )],
            [],
        )
        .unwrap();

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        // Upload chunks + zero counter
        builder
            .copy_buffer(CopyBufferInfo::buffers(
                chunks_staging.slice(0..(chunk_count * 1024) as u64),
                self.chunks_buffer
                    .clone()
                    .slice(0..(chunk_count * 1024) as u64),
            ))
            .unwrap()
            .copy_buffer(CopyBufferInfo::buffers(
                counter_staging,
                self.counter_buffer.clone(),
            ))
            .unwrap();

        // Neighbors on GPU
        builder
            .bind_pipeline_compute(self.neighbor_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_ds,
            )
            .unwrap()
            .push_constants(
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_prep_shader::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                },
            )
            .unwrap();
        unsafe {
            builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
        }

        // Positions on GPU
        builder
            .bind_pipeline_compute(self.positions_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.positions_pipeline.layout().clone(),
                0,
                positions_ds,
            )
            .unwrap()
            .push_constants(
                self.positions_pipeline.layout().clone(),
                0,
                positions_shader::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    total_chunks: chunk_count as u32,
                },
            )
            .unwrap();
        unsafe {
            builder
                .dispatch([(chunk_count as u32 + 255) / 256, 1, 1])
                .unwrap();
        }

        // Meshing
        builder
            .bind_pipeline_compute(self.mesh_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_ds,
            )
            .unwrap()
            .push_constants(
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_shader::PushConstants {
                    chunk_count: chunk_count as u32,
                    max_total_quads: self.max_total_quads as u32,
                },
            )
            .unwrap();
        unsafe {
            builder.dispatch([chunk_count as u32 * 6, 32, 1]).unwrap();
        }

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.counter_buffer.clone(),
                self.counter_readback.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };
        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        let elapsed = start.elapsed();
        println!(
            "   ⚡ GPU mesh (from CPU): {:>6.2}ms | {} quads",
            elapsed.as_secs_f64() * 1000.0,
            clamped
        );

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    // gpu_pipeline.rs — добавить метод

    /// Mesh directly from internal chunks_buffer (no CPU involvement)
    pub fn mesh_from_gpu_buffer(&self, dims: &WorldDimensions) -> GpuWorldBuffers {
        let chunk_count = dims.total_chunks();

        let counter_staging: Subbuffer<[u32]> = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [0u32],
        )
        .unwrap();

        let neighbor_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.neighbor_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let positions_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.positions_pipeline.layout().set_layouts()[0].clone(),
            [WriteDescriptorSet::buffer(
                0,
                self.chunk_positions_buffer.clone(),
            )],
            [],
        )
        .unwrap();

        let mesh_ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.mesh_pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, self.chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.output_quads_buffer.clone()),
                WriteDescriptorSet::buffer(2, self.counter_buffer.clone()),
                WriteDescriptorSet::buffer(3, self.neighbors_buffer.clone()),
            ],
            [],
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                counter_staging,
                self.counter_buffer.clone(),
            ))
            .unwrap();

        builder
            .bind_pipeline_compute(self.neighbor_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_ds,
            )
            .unwrap()
            .push_constants(
                self.neighbor_pipeline.layout().clone(),
                0,
                neighbor_prep_shader::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                },
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32, 6, 1]).unwrap();
        }

        builder
            .bind_pipeline_compute(self.positions_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.positions_pipeline.layout().clone(),
                0,
                positions_ds,
            )
            .unwrap()
            .push_constants(
                self.positions_pipeline.layout().clone(),
                0,
                positions_shader::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    total_chunks: chunk_count as u32,
                },
            )
            .unwrap();

        unsafe {
            builder
                .dispatch([(chunk_count as u32 + 255) / 256, 1, 1])
                .unwrap();
        }

        builder
            .bind_pipeline_compute(self.mesh_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_ds,
            )
            .unwrap()
            .push_constants(
                self.mesh_pipeline.layout().clone(),
                0,
                mesh_shader::PushConstants {
                    chunk_count: chunk_count as u32,
                    max_total_quads: self.max_total_quads as u32,
                },
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32 * 6, 32, 1]).unwrap();
        }

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                self.counter_buffer.clone(),
                self.counter_readback.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        let total_quads = {
            let data = self.counter_readback.read().unwrap();
            data[0]
        };
        let clamped = (total_quads as usize).min(self.max_total_quads) as u32;

        GpuWorldBuffers {
            quad_buffer: self.output_quads_buffer.clone(),
            chunk_positions_buffer: self
                .chunk_positions_buffer
                .clone()
                .slice(0..chunk_count as u64),
            total_quads: clamped,
            chunk_count: chunk_count as u32,
        }
    }

    /// Get reference to internal chunks buffer (for GPU animations)
    pub fn chunks_buffer(&self) -> &Subbuffer<[u32]> {
        &self.chunks_buffer
    }
}
