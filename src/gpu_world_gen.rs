// gpu_world_gen.rs — Генерация мира на GPU: Simplex 2D heightmap + Cell 3D caves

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

use crate::{chunk::ChunkBinary, types::WorldDimensions};

mod worldgen_shader {
    vulkano_shaders::shader! {
            ty: "compute",
            src: r"
#version 450

// Один workgroup = один чанк (32×32 = 1024 threads)
// Каждый thread обрабатывает один столбец (x, z) внутри чанка
layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

// Выходной буфер: все чанки последовательно, по 1024 u32 каждый
layout(set = 0, binding = 0) writeonly buffer OutputChunks {
    uint output_chunks[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;      // количество чанков по X
    uint size_y;      // количество чанков по Y
    uint size_z;      // количество чанков по Z
    uint seed;        // seed мира
    float surface_scale;    // масштаб поверхности (частота noise)
    float cave_scale;       // масштаб пещер
    float cave_threshold;   // порог для пещер (0.0-1.0, больше = больше пещер)
    float surface_amplitude; // амплитуда высоты поверхности
} params;

// ═══════════════════════════════════════════════════════════════
// Целочисленный хэш — быстрый, детерминированный, без sin()
// Используем xxhash-style mixing, оптимально для GPU ALU
// ═══════════════════════════════════════════════════════════════

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x45d9f3bu;
    x ^= x >> 16u;
    x *= 0x45d9f3bu;
    x ^= x >> 16u;
    return x;
}

uint hash2_to_u32(uint x, uint y) {
    // Combine два значения через серию xor-shift-multiply
    uint h = x * 0x9e3779b9u;
    h ^= y * 0x517cc1b7u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

uint hash3_to_u32(uint x, uint y, uint z) {
    uint h = x * 0x9e3779b9u;
    h += y * 0x517cc1b7u;
    h ^= h >> 16u;
    h += z * 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

// Хэш 2D → gradient vector (для Simplex 2D)
// Возвращает один из 8 единичных градиентов
vec2 grad2d(ivec2 ip, uint seed_val) {
    uint h = hash2_to_u32(uint(ip.x) + seed_val, uint(ip.y) + seed_val * 0x45d9f3bu);
    h &= 7u;
    // 8 равномерно распределённых градиентов
    // Используем таблицу вместо тригонометрии
    float gx, gy;
    switch(h) {
        case 0u: gx =  1.0; gy =  0.0; break;
        case 1u: gx = -1.0; gy =  0.0; break;
        case 2u: gx =  0.0; gy =  1.0; break;
        case 3u: gx =  0.0; gy = -1.0; break;
        case 4u: gx =  0.7071; gy =  0.7071; break;
        case 5u: gx = -0.7071; gy =  0.7071; break;
        case 6u: gx =  0.7071; gy = -0.7071; break;
        default: gx = -0.7071; gy = -0.7071; break;
    }
    return vec2(gx, gy);
}

// ═══════════════════════════════════════════════════════════════
// Simplex 2D Noise — целочисленные хэши, без sin()
// ═══════════════════════════════════════════════════════════════

const float F2 = 0.36602540378;  // (sqrt(3) - 1) / 2
const float G2 = 0.21132486540;  // (3 - sqrt(3)) / 6

float simplex2d(vec2 p, uint seed_val) {
    // Skew input space
    vec2 s = p + (p.x + p.y) * F2;
    ivec2 i = ivec2(floor(s));

    // Unskew back
    float t = float(i.x + i.y) * G2;
    vec2 o = vec2(i) - t;
    vec2 a = p - o;

    // Simplex corner offsets
    // Определяем в каком симплексе мы находимся
    ivec2 i1 = (a.x > a.y) ? ivec2(1, 0) : ivec2(0, 1);

    vec2 b = a - vec2(i1) + G2;
    vec2 c = a - 1.0 + 2.0 * G2;

    // Gradients для трёх вершин
    vec2 g0 = grad2d(i, seed_val);
    vec2 g1 = grad2d(i + i1, seed_val);
    vec2 g2 = grad2d(i + 1, seed_val);

    // Radial attenuation (max(0, 0.5 - r²))⁴ — гладкий falloff
    vec3 w = max(0.5 - vec3(dot(a,a), dot(b,b), dot(c,c)), 0.0);
    w *= w;  // w²
    w *= w;  // w⁴

    // Weighted gradient contributions
    float n = dot(w, vec3(dot(a, g0), dot(b, g1), dot(c, g2)));

    // Scale to [-1, 1]
    return n * 70.0;
}

// Fractal Brownian Motion — octaved simplex
float fbm_simplex2d(vec2 p, uint octaves, float persistence, float lacunarity, uint seed_val) {
    float value = 0.0;
    float amplitude = 1.0;
    float max_amplitude = 0.0;
    float frequency = 1.0;

    for (uint i = 0u; i < octaves; i++) {
        value += simplex2d(p * frequency, seed_val + i * 0x12345u) * amplitude;
        max_amplitude += amplitude;
        amplitude *= persistence;
        frequency *= lacunarity;
    }

    return value / max_amplitude;
}

// ═══════════════════════════════════════════════════════════════
// Cell 3D Noise (Worley/Voronoi) — для пещер
// Ищет ближайшую feature point в 3D пространстве
// ═══════════════════════════════════════════════════════════════

// Генерация позиции feature point в ячейке
vec3 cell_point(ivec3 cell, uint seed_val) {
    uint h = hash3_to_u32(
        uint(cell.x) + seed_val,
        uint(cell.y) + seed_val * 0x45d9f3bu,
        uint(cell.z) + seed_val * 0x85ebca6bu
    );

    // Три компонента из одного хэша (дешевле чем три отдельных хэша)
    float fx = float(h & 0xFFFFu) / 65535.0;
    float fy = float((h >> 8u) & 0xFFFFu) / 65535.0;
    float fz = float(hash_u32(h) & 0xFFFFu) / 65535.0;

    return vec3(cell) + vec3(fx, fy, fz);
}

// F1 distance (расстояние до ближайшей feature point)
float cell3d_f1(vec3 p, uint seed_val) {
    ivec3 ip = ivec3(floor(p));
    float min_dist = 999.0;

    // Проверяем 27 соседних ячеек (3×3×3)
    // Развёрнутый цикл для избежания branch divergence
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                ivec3 neighbor = ip + ivec3(dx, dy, dz);
                vec3 point = cell_point(neighbor, seed_val);
                vec3 diff = point - p;
                float dist = dot(diff, diff); // squared distance — дешевле чем sqrt
                min_dist = min(min_dist, dist);
            }
        }
    }

    return sqrt(min_dist); // sqrt только один раз в конце
}

// F2 - F1 для более интересных пещер (разница между двумя ближайшими)
float cell3d_f2_f1(vec3 p, uint seed_val) {
    ivec3 ip = ivec3(floor(p));
    float d1 = 999.0; // ближайшая
    float d2 = 999.0; // вторая ближайшая

    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                ivec3 neighbor = ip + ivec3(dx, dy, dz);
                vec3 point = cell_point(neighbor, seed_val);
                vec3 diff = point - p;
                float dist = dot(diff, diff);

                if (dist < d1) {
                    d2 = d1;
                    d1 = dist;
                } else if (dist < d2) {
                    d2 = dist;
                }
            }
        }
    }

    return sqrt(d2) - sqrt(d1);
}

// ═══════════════════════════════════════════════════════════════
// Основная функция генерации
// ═══════════════════════════════════════════════════════════════

void main() {
    // Координаты внутри чанка
    uint local_x = gl_LocalInvocationID.x;  // 0..31
    uint local_z = gl_LocalInvocationID.y;  // 0..31

    // Индекс чанка (линейный)
    uint chunk_idx = gl_WorkGroupID.x;

    // Декодируем 3D координаты чанка из линейного индекса
    // Layout: cx * size_y * size_z + cy * size_z + cz
    uint chunks_yz = params.size_y * params.size_z;
    uint cx = chunk_idx / chunks_yz;
    uint rem = chunk_idx % chunks_yz;
    uint cy = rem / params.size_z;
    uint cz = rem % params.size_z;

    // Мировые координаты блока (X, Z)
    float world_x = float(cx * 32u + local_x);
    float world_z = float(cz * 32u + local_z);

    // Y-диапазон этого чанка
    uint chunk_y_start = cy * 32u;

    // ═══════════════════════════════════════════════════
    // 1. Heightmap через Simplex 2D FBM
    // ═══════════════════════════════════════════════════

    vec2 surface_pos = vec2(world_x, world_z) * params.surface_scale;

    // Основной terrain height
    float h_base = fbm_simplex2d(surface_pos, 6u, 0.5, 2.0, params.seed);

    // Дополнительный слой для вариации (другая частота)
    float h_detail = fbm_simplex2d(surface_pos * 3.0, 3u, 0.4, 2.0, params.seed + 999u);

    // Итоговая высота поверхности (в мировых координатах)
    float total_height = params.surface_amplitude * 0.5;  // base offset
    total_height += h_base * params.surface_amplitude;
    total_height += h_detail * params.surface_amplitude * 0.1;  // мелкие детали

    // Clamp к допустимым значениям мира
    float max_world_height = float(params.size_y * 32u);
    total_height = clamp(total_height, 1.0, max_world_height - 1.0);

    // ═══════════════════════════════════════════════════
    // 2. Столбец блоков: surface + caves
    // ═══════════════════════════════════════════════════

    uint column_bits = 0u;

    for (uint local_y = 0u; local_y < 32u; local_y++) {
        float world_y = float(chunk_y_start + local_y);

        // Блок ниже поверхности?
        if (world_y < total_height) {
            // Проверяем пещеры через Cell 3D noise
            vec3 cave_pos = vec3(world_x, world_y, world_z) * params.cave_scale;

            float cave_value = cell3d_f2_f1(cave_pos, params.seed + 0x7777u);

            // cave_value маленький → пещера (пустота между feature points)
            // Глубже под поверхностью — больше шансов на пещеры
            float depth = total_height - world_y;
            float depth_factor = smoothstep(3.0, 15.0, depth); // пещеры начинаются глубже 3 блоков

            bool is_cave = (cave_value < params.cave_threshold) && (depth_factor > 0.1);

            // Не делаем пещеры у самого дна мира (bedrock)
            if (world_y < 2.0) {
                is_cave = false;
            }

            if (!is_cave) {
                column_bits |= (1u << local_y);
            }
        }
    }

    // ═══════════════════════════════════════════════════
    // 3. Запись в выходной буфер
    // ═══════════════════════════════════════════════════

    uint column_idx = local_x + local_z * 32u;
    uint output_idx = chunk_idx * 1024u + column_idx;

    output_chunks[output_idx] = column_bits;
}
"
        }
}

pub struct GpuWorldGenerator {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    pipeline: Arc<ComputePipeline>,
}

#[derive(Clone, Debug)]
pub struct WorldGenParams {
    pub seed: u32,
    pub surface_scale: f32,
    pub cave_scale: f32,
    pub cave_threshold: f32,
    pub surface_amplitude: f32,
}

impl Default for WorldGenParams {
    fn default() -> Self {
        Self {
            seed: 42,
            surface_scale: 0.005,
            cave_scale: 0.06,
            cave_threshold: 0.15,
            surface_amplitude: 40.0,
        }
    }
}

impl GpuWorldGenerator {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
    ) -> Self {
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let shader = worldgen_shader::load(device.clone()).unwrap();
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        let pipeline = ComputePipeline::new(
            device.clone(),
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            pipeline,
        }
    }

    /// Генерирует мир на GPU и возвращает Vec<Vec<Vec<ChunkBinary>>>
    pub fn generate(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
    ) -> Vec<Vec<Vec<ChunkBinary>>> {
        let chunk_count = dims.total_chunks();
        let total_u32s = chunk_count * 1024;

        println!(
            "🌍 GPU World Gen: {}x{}x{} = {} chunks, seed={}",
            dims.size_x, dims.size_y, dims.size_z, chunk_count, gen_params.seed
        );
        let start = Instant::now();

        // ═══════════════════════════════════════════════════════════
        // GPU буфер для выходных данных чанков
        // ═══════════════════════════════════════════════════════════
        let output_buffer: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            total_u32s as u64,
        )
        .unwrap();

        // Readback буфер
        let readback_buffer: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            total_u32s as u64,
        )
        .unwrap();

        // Descriptor set
        let descriptor_set_allocator =
            StandardDescriptorSetAllocator::new(self.device.clone(), Default::default());
        let set_layout = &self.pipeline.layout().set_layouts()[0];
        let descriptor_set = DescriptorSet::new(
            Arc::new(descriptor_set_allocator),
            set_layout.clone(),
            [WriteDescriptorSet::buffer(0, output_buffer.clone())],
            [],
        )
        .unwrap();

        // ═══════════════════════════════════════════════════════════
        // Command buffer: dispatch + readback
        // ═══════════════════════════════════════════════════════════
        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        builder
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                descriptor_set,
            )
            .unwrap()
            .push_constants(
                self.pipeline.layout().clone(),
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

        // Один workgroup на чанк, 32×32 threads на workgroup
        unsafe {
            builder.dispatch([chunk_count as u32, 1, 1]).unwrap();
        }

        builder
            .copy_buffer(CopyBufferInfo::buffers(
                output_buffer.clone(),
                readback_buffer.clone(),
            ))
            .unwrap();

        let command_buffer = builder.build().unwrap();

        let gpu_start = Instant::now();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();
        let gpu_time = gpu_start.elapsed();

        // ═══════════════════════════════════════════════════════════
        // Readback: копируем данные в ChunkBinary
        // ═══════════════════════════════════════════════════════════
        let readback_start = Instant::now();
        let data = readback_buffer.read().unwrap();

        let mut chunks = Vec::with_capacity(dims.size_x);
        for cx in 0..dims.size_x {
            let mut y_slices = Vec::with_capacity(dims.size_y);
            for cy in 0..dims.size_y {
                let mut z_row = Vec::with_capacity(dims.size_z);
                for cz in 0..dims.size_z {
                    let linear_idx = dims.linear_index(cx, cy, cz);
                    let offset = linear_idx * 1024;

                    let mut chunk = ChunkBinary::new();
                    chunk.cubes.copy_from_slice(&data[offset..offset + 1024]);
                    z_row.push(chunk);
                }
                y_slices.push(z_row);
            }
            chunks.push(y_slices);
        }
        let readback_time = readback_start.elapsed();

        let total_time = start.elapsed();
        println!(
            "   ├─ GPU compute: {:>6.2}ms",
            gpu_time.as_secs_f64() * 1000.0
        );
        println!(
            "   ├─ Readback:    {:>6.2}ms",
            readback_time.as_secs_f64() * 1000.0
        );
        println!(
            "   └─ Total:       {:>6.2}ms ({:.1}M chunks/sec)",
            total_time.as_secs_f64() * 1000.0,
            chunk_count as f64 / total_time.as_secs_f64() / 1_000_000.0
        );

        chunks
    }

    /// Генерирует прямо в GPU буфер (без readback) — для случая когда
    /// данные сразу идут в mesher
    pub fn generate_to_gpu_buffer(
        &self,
        dims: &WorldDimensions,
        gen_params: &WorldGenParams,
    ) -> (Subbuffer<[u32]>, Box<dyn GpuFuture>) {
        let chunk_count = dims.total_chunks();
        let total_u32s = chunk_count * 1024;

        let output_buffer: Subbuffer<[u32]> = Buffer::new_slice(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            total_u32s as u64,
        )
        .unwrap();

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            self.device.clone(),
            Default::default(),
        ));
        let set_layout = &self.pipeline.layout().set_layouts()[0];
        let descriptor_set = DescriptorSet::new(
            descriptor_set_allocator,
            set_layout.clone(),
            [WriteDescriptorSet::buffer(0, output_buffer.clone())],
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
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                descriptor_set,
            )
            .unwrap()
            .push_constants(
                self.pipeline.layout().clone(),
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

        let command_buffer = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed();

        (output_buffer, future)
    }
}
