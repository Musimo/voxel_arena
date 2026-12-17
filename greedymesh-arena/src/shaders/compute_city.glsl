#version 450

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer OutputChunks {
    uint output_chunks[];
};

struct Seed {
    float x;
    float z;
    float max_height;
    float width;
    float style;
    float growth_start;
    float road_target;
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

const vec2 GRAD2[8] = vec2[8](
        vec2(1.0, 0.0), vec2(-1.0, 0.0),
        vec2(0.0, 1.0), vec2(0.0, -1.0),
        vec2(0.7071, 0.7071), vec2(-0.7071, 0.7071),
        vec2(0.7071, -0.7071), vec2(-0.7071, -0.7071)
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
    vec3 w = max(0.5 - vec3(dot(a, a), dot(b, b), dot(c, c)), 0.0);
    w *= w;
    w *= w;
    return dot(w, vec3(dot(a, grad2d(i, s)), dot(b, grad2d(i + i1, s)), dot(c, grad2d(i + 1, s)))) * 70.0;
}

float distToSegment(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float len2 = dot(ab, ab);
    if (len2 < 0.001) return distance(p, a);
    float t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    vec2 proj = a + t * ab;
    return distance(p, proj);
}

float buildingShape(float dx, float dz, float width, float max_h, float current_h, float style) {
    float norm_x = abs(dx) / width;
    float norm_z = abs(dz) / width;

    if (style < 0.5) {
        if (norm_x > 1.0 || norm_z > 1.0) return 0.0;
        float wall_h = current_h * 0.7;
        float roof_peak = current_h;
        float roof_h = wall_h + (roof_peak - wall_h) * (1.0 - norm_x);
        return min(roof_h, current_h);
    }
    else if (style < 1.5) {
        float r = sqrt(norm_x * norm_x + norm_z * norm_z);
        if (r > 1.0) return 0.0;
        float taper = 1.0 - 0.1 * (current_h / max(max_h, 1.0));
        if (r > taper) return 0.0;
        return current_h;
    }
    else if (style < 2.5) {
        if (norm_x > 1.0 || norm_z > 1.0) return 0.0;
        float h = current_h;
        float tier1 = current_h * 0.4;
        float tier2 = current_h * 0.75;
        if (h > tier2) {
            if (norm_x > 0.6 || norm_z > 0.6) return tier2;
        }
        if (h > tier1) {
            if (norm_x > 0.8 || norm_z > 0.8) return tier1;
        }
        return h;
    }
    else {
        float maxNorm = max(norm_x, norm_z);
        if (maxNorm > 1.0) return 0.0;
        return current_h * (1.0 - maxNorm);
    }
}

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

    float ground_noise = simplex2d(pos * 0.02, params.world_seed) * 2.0;
    float ground_level = 2.0 + max(ground_noise, 0.0);

    float building_h = 0.0;
    float is_on_road = 0.0;

    for (uint i = 0u; i < params.seed_count; i++) {
        Seed s = seeds[i];

        float age = params.time - s.growth_start;
        if (age <= 0.0) continue;

        float growth_progress = clamp(age * params.growth_speed / s.max_height, 0.0, 1.0);
        growth_progress = 1.0 - (1.0 - growth_progress) * (1.0 - growth_progress);
        float current_h = s.max_height * growth_progress;

        if (current_h < 0.5) continue;

        float dx = world_x - s.x;
        float dz = world_z - s.z;

        float h = buildingShape(dx, dz, s.width, s.max_height, current_h, s.style);
        if (h > building_h) building_h = h;

        uint target_idx = uint(s.road_target);
        if (target_idx < params.seed_count && target_idx != i) {
            Seed t = seeds[target_idx];
            float road_dist = distToSegment(pos, vec2(s.x, s.z), vec2(t.x, t.z));
            if (road_dist < params.road_width) is_on_road = 1.0;
            if (road_dist < params.road_width + 1.0 && road_dist >= params.road_width)
                is_on_road = max(is_on_road, 0.5);
        }
    }

    float total_height;
    if (building_h > 0.5) total_height = ground_level + building_h;
    else if (is_on_road > 0.5) total_height = ground_level;
    else if (is_on_road > 0.1) total_height = ground_level + 0.5;
    else total_height = ground_level;

    uint column_bits = 0u;

    for (uint local_y = 0u; local_y < 32u; local_y++) {
        float world_y = float(chunk_y_start + local_y);
        if (world_y < total_height) column_bits |= (1u << local_y);
    }

    if (building_h > 10.0) {
        uint wx = uint(world_x);
        uint wz = uint(world_z);
        bool is_window_col = ((wx % 3u) == 1u) || ((wz % 3u) == 1u);

        float nearest_edge = 999.0;
        for (uint i = 0u; i < params.seed_count; i++) {
            Seed s = seeds[i];
            float dx = abs(world_x - s.x);
            float dz = abs(world_z - s.z);
            if (dx <= s.width + 0.5 && dz <= s.width + 0.5) {
                if (min(s.width - dx, s.width - dz) < 1.5 && max(dx, dz) <= s.width) {
                    nearest_edge = 0.0;
                }
            }
        }

        if (is_window_col && nearest_edge < 1.0) {
            for (uint local_y = 0u; local_y < 32u; local_y++) {
                float world_y = float(chunk_y_start + local_y);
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
