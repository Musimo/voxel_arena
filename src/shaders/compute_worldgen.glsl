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

vec3 cell_point(ivec3 cell, uint s) {
    uint h = hash3(uint(cell.x) + s, uint(cell.y) + s * 37u, uint(cell.z) + s * 59u);
    return vec3(cell) + vec3(
            float(h & 0xFFu) / 255.0,
            float((h >> 8u) & 0xFFu) / 255.0,
            float((h >> 16u) & 0xFFu) / 255.0
        );
}

float cell3d_f2f1(vec3 p, uint s) {
    ivec3 ip = ivec3(floor(p));
    float d1 = 999.0, d2 = 999.0;

    for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                vec3 pt = cell_point(ip + ivec3(dx, dy, dz), s);
                vec3 d = pt - p;
                float dist = dot(d, d);
                if (dist < d1) {
                    d2 = d1;
                    d1 = dist;
                }
                else if (dist < d2) {
                    d2 = dist;
                }
            }

    return sqrt(d2) - sqrt(d1);
}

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

    vec2 sp = vec2(world_x, world_z) * params.surface_scale;
    float h_base = fbm2d(sp, 5u, 0.5, 2.0, params.seed);
    float h_detail = fbm2d(sp * 3.0, 2u, 0.4, 2.0, params.seed + 999u);

    float total_height = params.surface_amplitude * 0.5
            + h_base * params.surface_amplitude
            + h_detail * params.surface_amplitude * 0.1;

    float max_wh = float(params.size_y * 32u);
    total_height = clamp(total_height, 1.0, max_wh - 1.0);

    if (float(chunk_y_start) >= total_height) {
        output_chunks[chunk_idx * 1024u + local_x + local_z * 32u] = 0u;
        return;
    }

    float chunk_y_end = float(chunk_y_start + 32u);
    float depth_at_top = total_height - chunk_y_end;

    uint column_bits = 0u;

    if (chunk_y_end <= total_height) {
        column_bits = 0xFFFFFFFFu;

        if (depth_at_top > 3.0 && params.cave_threshold > 0.0) {
            for (uint local_y = 0u; local_y < 32u; local_y++) {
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
    } else {
        uint solid_height = uint(total_height) - chunk_y_start;
        solid_height = min(solid_height, 32u);
        column_bits = (solid_height >= 32u) ? 0xFFFFFFFFu : ((1u << solid_height) - 1u);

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
