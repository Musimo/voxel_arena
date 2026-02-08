// animations/city_growth_animation.rs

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

use crate::types::WorldDimensions;

mod city_shader {
    vulkano_shaders::shader! {
            ty: "compute",
            src: r"
#version 450

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer OutputChunks {
    uint output_chunks[];
};

// Seed data: up to 512 building seeds
struct Seed {
    float x;          // world X
    float z;          // world Z
    float max_height; // target height
    float width;      // building footprint half-size
    float style;      // 0=house, 1=tower, 2=skyscraper, 3=pyramid
    float growth_start; // time when this seed starts growing
    float road_target;  // index of nearest seed (for road connections)
    float _pad;
};

layout(set = 0, binding = 1) readonly buffer Seeds {
    Seed seeds[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
    uint seed_count;
    float time;
    float growth_speed;
    uint world_seed;
    float road_width;
} params;

// ═══════════════════════════════════════════════════════════════
// Hash
// ═══════════════════════════════════════════════════════════════

uint hash(uint x) {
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

float hashf(uint x) {
    return float(hash(x) & 0xFFFFu) / 65535.0;
}

// ═══════════════════════════════════════════════════════════════
// Simplex 2D (for ground variation)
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
    w *= w; w *= w;
    return dot(w, vec3(dot(a, grad2d(i, s)), dot(b, grad2d(i + i1, s)), dot(c, grad2d(i + 1, s)))) * 70.0;
}

// ═══════════════════════════════════════════════════════════════
// Distance to line segment (for roads)
// ═══════════════════════════════════════════════════════════════

float distToSegment(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float len2 = dot(ab, ab);
    if (len2 < 0.001) return distance(p, a);
    float t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    vec2 proj = a + t * ab;
    return distance(p, proj);
}

// ═══════════════════════════════════════════════════════════════
// Building shape generators
// ═══════════════════════════════════════════════════════════════

// Returns height at (dx, dz) relative to building center
// dx, dz are in [-width, width]
float buildingShape(float dx, float dz, float width, float max_h, float current_h, float style) {
    float norm_x = abs(dx) / width;
    float norm_z = abs(dz) / width;

    if (style < 0.5) {
        // ═══ HOUSE: rectangular box with pitched roof ═══
        if (norm_x > 1.0 || norm_z > 1.0) return 0.0;

        float wall_h = current_h * 0.7;
        float roof_peak = current_h;

        // Pitched roof along X axis
        float roof_h = wall_h + (roof_peak - wall_h) * (1.0 - norm_x);

        return min(roof_h, current_h);
    }
    else if (style < 1.5) {
        // ═══ TOWER: cylindrical with slight taper ═══
        float r = sqrt(norm_x * norm_x + norm_z * norm_z);
        if (r > 1.0) return 0.0;

        // Slight inward taper as we go up
        float taper = 1.0 - 0.1 * (current_h / max(max_h, 1.0));
        if (r > taper) return 0.0;

        return current_h;
    }
    else if (style < 2.5) {
        // ═══ SKYSCRAPER: tiered/stepped ═══
        if (norm_x > 1.0 || norm_z > 1.0) return 0.0;

        float h = current_h;

        // Three tiers: base (full width), middle (80%), top (60%)
        float tier1 = current_h * 0.4;
        float tier2 = current_h * 0.75;

        if (h > tier2) {
            // Top tier: narrow
            if (norm_x > 0.6 || norm_z > 0.6) return tier2;
        }
        if (h > tier1) {
            // Middle tier
            if (norm_x > 0.8 || norm_z > 0.8) return tier1;
        }

        return h;
    }
    else {
        // ═══ PYRAMID ═══
        float maxNorm = max(norm_x, norm_z);
        if (maxNorm > 1.0) return 0.0;

        return current_h * (1.0 - maxNorm);
    }
}

// ═══════════════════════════════════════════════════════════════
// Main: each thread = one column in one chunk
// ═══════════════════════════════════════════════════════════════

void main() {
    uint local_x = gl_LocalInvocationID.x;
    uint local_z = gl_LocalInvocationID.y;
    uint chunk_idx = gl_WorkGroupID.x;

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = chunk_idx / chunks_yz;
    uint rem_val = chunk_idx % chunks_yz;
    uint cy = rem_val / params.size_z;
    uint cz = rem_val % params.size_z;

    float world_x = float(cx * 32u + local_x);
    float world_z = float(cz * 32u + local_z);
    uint chunk_y_start = cy * 32u;

    vec2 pos = vec2(world_x, world_z);

    // ═══ Ground level with slight noise ═══
    float ground_noise = simplex2d(pos * 0.02, params.world_seed) * 2.0;
    float ground_level = 2.0 + max(ground_noise, 0.0);

    // ═══ Compute max building height at this column ═══
    float building_h = 0.0;
    float is_on_road = 0.0;

    // Check all seeds for buildings
    for (uint i = 0u; i < params.seed_count; i++) {
        Seed s = seeds[i];

        // Growth animation
        float age = params.time - s.growth_start;
        if (age <= 0.0) continue;

        float growth_progress = clamp(age * params.growth_speed / s.max_height, 0.0, 1.0);
        // Ease-out for natural look
        growth_progress = 1.0 - (1.0 - growth_progress) * (1.0 - growth_progress);
        float current_h = s.max_height * growth_progress;

        if (current_h < 0.5) continue;

        float dx = world_x - s.x;
        float dz = world_z - s.z;

        float h = buildingShape(dx, dz, s.width, s.max_height, current_h, s.style);

        if (h > building_h) {
            building_h = h;
        }

        // ═══ Road to nearest neighbor ═══
        uint target_idx = uint(s.road_target);
        if (target_idx < params.seed_count && target_idx != i) {
            Seed t = seeds[target_idx];
            float road_dist = distToSegment(pos, vec2(s.x, s.z), vec2(t.x, t.z));

            if (road_dist < params.road_width) {
                is_on_road = 1.0;
            }

            // Sidewalk
            if (road_dist < params.road_width + 1.0 && road_dist >= params.road_width) {
                is_on_road = max(is_on_road, 0.5);
            }
        }
    }

    // ═══ Determine total height ═══
    float total_height;

    if (building_h > 0.5) {
        total_height = ground_level + building_h;
    } else if (is_on_road > 0.5) {
        // Road is flat at ground level
        total_height = ground_level;
    } else if (is_on_road > 0.1) {
        // Sidewalk slightly raised
        total_height = ground_level + 0.5;
    } else {
        // Empty ground
        total_height = ground_level;
    }

    // ═══ Build column bits ═══
    uint column_bits = 0u;

    for (uint local_y = 0u; local_y < 32u; local_y++) {
        float world_y = float(chunk_y_start + local_y);

        if (world_y < total_height) {
            column_bits |= (1u << local_y);
        }
    }

    // ═══ Add windows (holes) to tall buildings ═══
    if (building_h > 10.0) {
        uint wx = uint(world_x);
        uint wz = uint(world_z);

        // Windows every 3 blocks, 1 block wide
        bool is_window_col = ((wx % 3u) == 1u) || ((wz % 3u) == 1u);

        // Only on edges of building
        float nearest_edge = 999.0;
        for (uint i = 0u; i < params.seed_count; i++) {
            Seed s = seeds[i];
            float dx = abs(world_x - s.x);
            float dz = abs(world_z - s.z);

            // Check if we're on the edge of this building
            if (dx <= s.width + 0.5 && dz <= s.width + 0.5) {
                float edge_dist = min(
                    min(abs(dx - s.width), abs(dz - s.width)),
                    min(dx, dz)
                );
                float from_edge = max(s.width - dx, s.width - dz);
                // We're on the facade if we're within 1 block of the edge
                if (min(s.width - dx, s.width - dz) < 1.5 && max(dx, dz) <= s.width) {
                    nearest_edge = 0.0;
                }
            }
        }

        if (is_window_col && nearest_edge < 1.0) {
            for (uint local_y = 0u; local_y < 32u; local_y++) {
                float world_y = float(chunk_y_start + local_y);

                // Windows start above ground floor, every 4 blocks, 2 blocks tall
                float rel_y = world_y - ground_level;
                if (rel_y > 4.0 && rel_y < building_h - 2.0) {
                    uint iy = uint(rel_y);
                    if ((iy % 4u) >= 1u && (iy % 4u) <= 2u) {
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

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSeed {
    x: f32,
    z: f32,
    max_height: f32,
    width: f32,
    style: f32,
    growth_start: f32,
    road_target: f32,
    _pad: f32,
}

pub struct CityGrowthAnimation {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pipeline: Arc<ComputePipeline>,

    seeds: Vec<GpuSeed>,
    seed_buffer: Subbuffer<[GpuSeed]>,

    next_seed_time: f32,
    seed_interval: f32,
    max_seeds: usize,
    world_size_xz: f32,
    growth_speed: f32,
    road_width: f32,
    rng_state: u32,
}

impl CityGrowthAnimation {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        world_size_xz: usize,
    ) -> Self {
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let shader = city_shader::load(device.clone()).unwrap();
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

        let max_seeds = 512;

        let seed_buffer: Subbuffer<[GpuSeed]> = Buffer::new_slice(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
            max_seeds as u64,
        )
        .unwrap();

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            pipeline,
            seeds: Vec::new(),
            seed_buffer,
            next_seed_time: 0.0,
            seed_interval: 0.3,
            max_seeds,
            world_size_xz: (world_size_xz * 32) as f32,
            growth_speed: 15.0,
            road_width: 2.0,
            rng_state: 12345,
        }
    }

    fn rng_next(&mut self) -> u32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 17;
        self.rng_state ^= self.rng_state << 5;
        self.rng_state = self.rng_state.wrapping_mul(0x45d9f3b);
        self.rng_state
    }

    fn rng_float(&mut self) -> f32 {
        (self.rng_next() & 0xFFFF) as f32 / 65535.0
    }

    fn find_nearest_seed(&self, x: f32, z: f32, exclude: usize) -> usize {
        let mut best_idx = 0;
        let mut best_dist = f32::MAX;

        for (i, s) in self.seeds.iter().enumerate() {
            if i == exclude {
                continue;
            }
            let dx = s.x - x;
            let dz = s.z - z;
            let dist = dx * dx + dz * dz;
            if dist < best_dist {
                best_dist = dist;
                best_idx = i;
            }
        }
        best_idx
    }

    fn spawn_seed(&mut self, time: f32) {
        if self.seeds.len() >= self.max_seeds {
            return;
        }

        let margin = 20.0;
        let x = margin + self.rng_float() * (self.world_size_xz - margin * 2.0);
        let z = margin + self.rng_float() * (self.world_size_xz - margin * 2.0);

        // Check minimum distance to existing seeds
        let min_dist = 15.0;
        for s in &self.seeds {
            let dx = s.x - x;
            let dz = s.z - z;
            if dx * dx + dz * dz < min_dist * min_dist {
                return; // Too close, skip
            }
        }

        let style_roll = self.rng_float();
        let (style, max_height, width) = if style_roll < 0.4 {
            // House
            (
                0.0,
                4.0 + self.rng_float() * 6.0,
                3.0 + self.rng_float() * 3.0,
            )
        } else if style_roll < 0.7 {
            // Tower
            (
                1.0,
                15.0 + self.rng_float() * 25.0,
                3.0 + self.rng_float() * 2.0,
            )
        } else if style_roll < 0.9 {
            // Skyscraper
            (
                2.0,
                30.0 + self.rng_float() * 50.0,
                5.0 + self.rng_float() * 4.0,
            )
        } else {
            // Pyramid
            (
                3.0,
                10.0 + self.rng_float() * 20.0,
                6.0 + self.rng_float() * 6.0,
            )
        };

        let current_idx = self.seeds.len();
        let road_target = if current_idx > 0 {
            self.find_nearest_seed(x, z, current_idx) as f32
        } else {
            0.0
        };

        self.seeds.push(GpuSeed {
            x,
            z,
            max_height,
            width,
            style,
            growth_start: time,
            road_target,
            _pad: 0.0,
        });
    }

    fn upload_seeds(&self) {
        if self.seeds.is_empty() {
            return;
        }

        let staging: Subbuffer<[GpuSeed]> = Buffer::from_iter(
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
            self.seeds.iter().copied(),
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
                staging.slice(0..self.seeds.len() as u64),
                self.seed_buffer.clone().slice(0..self.seeds.len() as u64),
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

    /// Run city generation into chunks_buffer, returns true if anything changed
    pub fn update_gpu(
        &mut self,
        chunks_buffer: &Subbuffer<[u32]>,
        dims: &WorldDimensions,
        time: f32,
    ) -> bool {
        // Spawn new seeds over time
        let mut spawned = false;
        while time >= self.next_seed_time && self.seeds.len() < self.max_seeds {
            self.spawn_seed(self.next_seed_time);
            self.next_seed_time += self.seed_interval;
            spawned = true;

            // Accelerate spawning as city grows
            self.seed_interval = (self.seed_interval * 0.995).max(0.05);
        }

        if self.seeds.is_empty() {
            return false;
        }

        if spawned {
            self.upload_seeds();
        }

        let chunk_count = dims.total_chunks();

        let ds = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            self.pipeline.layout().set_layouts()[0].clone(),
            [
                WriteDescriptorSet::buffer(0, chunks_buffer.clone()),
                WriteDescriptorSet::buffer(1, self.seed_buffer.clone()),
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
            .bind_pipeline_compute(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.pipeline.layout().clone(),
                0,
                ds,
            )
            .unwrap()
            .push_constants(
                self.pipeline.layout().clone(),
                0,
                city_shader::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    seed_count: self.seeds.len() as u32,
                    time,
                    growth_speed: self.growth_speed,
                    world_seed: 42,
                    road_width: self.road_width,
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

        true
    }

    pub fn seed_count(&self) -> usize {
        self.seeds.len()
    }
}
