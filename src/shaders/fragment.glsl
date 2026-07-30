#version 450

layout(location = 0) in vec3 in_color;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 frag_pos;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in vec2 in_quad_size;
layout(location = 5) flat in uint in_face;

layout(location = 0) out vec4 f_color;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
} mvp;

layout(std430, set = 0, binding = 2) readonly buffer AllChunks {
    uint all_chunks[];
};

layout(set = 0, binding = 3) uniform WorldInfo {
    uint world_size_x;
    uint world_size_y;
    uint world_size_z;
    uint ao_enabled;
} world;

layout(set = 0, binding = 4) uniform SunData {
    mat4 light_space_matrix;
    vec4 sun_direction;
    vec4 sun_color;
    float shadow_map_size;
    float shadow_bias;
    float shadow_strength;
    float sun_intensity;
} sun;

layout(set = 0, binding = 5) uniform sampler2D shadow_map;

// ═══════════════════════════════════════════════════════════════
// Voxel lookup
// ═══════════════════════════════════════════════════════════════

bool isSolidWorld(int wx, int wy, int wz) {
    if (wx < 0 || wy < 0 || wz < 0) return false;
    uint max_x = world.world_size_x * 32u;
    uint max_y = world.world_size_y * 32u;
    uint max_z = world.world_size_z * 32u;
    if (uint(wx) >= max_x || uint(wy) >= max_y || uint(wz) >= max_z) return false;
    uint cx = uint(wx) >> 5u;
    uint cy = uint(wy) >> 5u;
    uint cz = uint(wz) >> 5u;
    uint lx = uint(wx) & 31u;
    uint ly = uint(wy) & 31u;
    uint lz = uint(wz) & 31u;
    uint chunk_idx = cx * (world.world_size_y * world.world_size_z)
            + cy * world.world_size_z + cz;
    uint column = all_chunks[chunk_idx * 1024u + lx + lz * 32u];
    return ((column >> ly) & 1u) != 0u;
}

// ═══════════════════════════════════════════════════════════════
// Per-pixel AO
// ═══════════════════════════════════════════════════════════════

float computeFragmentAO() {
    int nx = int(round(in_normal.x));
    int ny = int(round(in_normal.y));
    int nz = int(round(in_normal.z));

    vec3 interior = frag_pos - vec3(float(nx), float(ny), float(nz)) * 0.5;
    int bx = int(floor(interior.x));
    int by = int(floor(interior.y));
    int bz = int(floor(interior.z));

    int t1x, t1y, t1z, t2x, t2y, t2z;
    if (ny != 0) {
        t1x = 1;
        t1y = 0;
        t1z = 0;
        t2x = 0;
        t2y = 0;
        t2z = 1;
    }
    else if (nx != 0) {
        t1x = 0;
        t1y = 0;
        t1z = 1;
        t2x = 0;
        t2y = 1;
        t2z = 0;
    }
    else {
        t1x = 1;
        t1y = 0;
        t1z = 0;
        t2x = 0;
        t2y = 1;
        t2z = 0;
    }

    int px = bx + nx, py = by + ny, pz = bz + nz;

    bool e_p1 = isSolidWorld(px + t1x, py + t1y, pz + t1z);
    bool e_n1 = isSolidWorld(px - t1x, py - t1y, pz - t1z);
    bool e_p2 = isSolidWorld(px + t2x, py + t2y, pz + t2z);
    bool e_n2 = isSolidWorld(px - t2x, py - t2y, pz - t2z);
    bool c_pp = isSolidWorld(px + t1x + t2x, py + t1y + t2y, pz + t1z + t2z);
    bool c_pn = isSolidWorld(px + t1x - t2x, py + t1y - t2y, pz + t1z - t2z);
    bool c_np = isSolidWorld(px - t1x + t2x, py - t1y + t2y, pz - t1z + t2z);
    bool c_nn = isSolidWorld(px - t1x - t2x, py - t1y - t2y, pz - t1z - t2z);

    float ao00, ao10, ao01, ao11;
    if (e_n1 && e_n2) ao00 = 0.0; else ao00 = (3.0 - float(int(e_n1) + int(e_n2) + int(c_nn))) / 3.0;
    if (e_p1 && e_n2) ao10 = 0.0; else ao10 = (3.0 - float(int(e_p1) + int(e_n2) + int(c_pn))) / 3.0;
    if (e_n1 && e_p2) ao01 = 0.0; else ao01 = (3.0 - float(int(e_n1) + int(e_p2) + int(c_np))) / 3.0;
    if (e_p1 && e_p2) ao11 = 0.0; else ao11 = (3.0 - float(int(e_p1) + int(e_p2) + int(c_pp))) / 3.0;

    float u = fract(dot(frag_pos, vec3(float(t1x), float(t1y), float(t1z))));
    float v = fract(dot(frag_pos, vec3(float(t2x), float(t2y), float(t2z))));
    return mix(mix(ao00, ao10, u), mix(ao01, ao11, u), v);
}

// ═══════════════════════════════════════════════════════════════
// Shadow
// ═══════════════════════════════════════════════════════════════

float computeShadow() {
    vec3 sample_pos = frag_pos + in_normal * 0.5;

    vec4 lsp = sun.light_space_matrix * vec4(sample_pos, 1.0);
    vec3 proj = lsp.xyz / lsp.w;
    vec2 uv = proj.xy * 0.5 + 0.5;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
            proj.z < 0.0 || proj.z > 1.0)
        return 1.0;

    float current = proj.z;
    float bias = sun.shadow_bias;
    float ts = 1.0 / sun.shadow_map_size;

    // PCF 2×2
    float shadow = 0.0;
    for (int x = 0; x <= 1; x++) {
        for (int y = 0; y <= 1; y++) {
            vec2 off = (vec2(float(x), float(y)) - 0.5) * ts;
            float d = texture(shadow_map, uv + off).r;
            shadow += (current - bias > d) ? 0.0 : 1.0;
        }
    }
    return shadow * 0.25;
}

// ═══════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════

void main() {
    vec3 light_dir = sun.sun_direction.xyz;
    float NdotL = max(dot(in_normal, light_dir), 0.0);

    float shadow = computeShadow();
    if (NdotL <= 0.0) shadow = 0.0;

    float shadow_factor = mix(1.0, shadow, sun.shadow_strength);

    float ambient;
    if (in_face == 2u) ambient = 0.3;
    else if (in_face == 3u) ambient = 0.1;
    else ambient = 0.15;

    float ao = 1.0;
    if (world.ao_enabled != 0u) {
        float dist = length(mvp.camera_pos.xyz - frag_pos);
        if (dist < 300.0) {
            float raw_ao = computeFragmentAO();
            ao = mix(0.15, 1.0, raw_ao);
            float fade = smoothstep(200.0, 300.0, dist);
            ao = mix(ao, 1.0, fade);
        }
    }

    vec3 base_color = vec3(0.85, 0.85, 0.85);
    float diffuse = NdotL * sun.sun_intensity * shadow_factor;
    float total_light = ambient + diffuse * 0.7;
    vec3 color = base_color * total_light * ao * sun.sun_color.rgb;

    float dist = length(mvp.camera_pos.xyz - frag_pos);
    vec3 fog_color = mix(vec3(0.15, 0.15, 0.3), vec3(0.6, 0.7, 1.0), sun.sun_intensity);
    float fog = 1.0 - smoothstep(500.0, 2000.0, dist);
    color = mix(fog_color, color, fog);

    f_color = vec4(color, 1.0);
}
