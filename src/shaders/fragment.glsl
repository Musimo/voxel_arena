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
    uint ao_enabled; // 0 = off, 1 = on
} world;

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
            + cy * world.world_size_z
            + cz;

    uint column = all_chunks[chunk_idx * 1024u + lx + lz * 32u];
    return ((column >> ly) & 1u) != 0u;
}

// ═══════════════════════════════════════════════════════════════
// Per-pixel Minecraft AO
// ═══════════════════════════════════════════════════════════════

float computeFragmentAO() {
    int nx = int(round(in_normal.x));
    int ny = int(round(in_normal.y));
    int nz = int(round(in_normal.z));

    vec3 interior = frag_pos - vec3(float(nx), float(ny), float(nz)) * 0.5;
    int bx = int(floor(interior.x));
    int by = int(floor(interior.y));
    int bz = int(floor(interior.z));

    int t1x, t1y, t1z;
    int t2x, t2y, t2z;

    if (ny != 0) {
        t1x = 1;
        t1y = 0;
        t1z = 0;
        t2x = 0;
        t2y = 0;
        t2z = 1;
    } else if (nx != 0) {
        t1x = 0;
        t1y = 0;
        t1z = 1;
        t2x = 0;
        t2y = 1;
        t2z = 0;
    } else {
        t1x = 1;
        t1y = 0;
        t1z = 0;
        t2x = 0;
        t2y = 1;
        t2z = 0;
    }

    int px = bx + nx;
    int py = by + ny;
    int pz = bz + nz;

    bool e_p1 = isSolidWorld(px + t1x, py + t1y, pz + t1z);
    bool e_n1 = isSolidWorld(px - t1x, py - t1y, pz - t1z);
    bool e_p2 = isSolidWorld(px + t2x, py + t2y, pz + t2z);
    bool e_n2 = isSolidWorld(px - t2x, py - t2y, pz - t2z);

    bool c_pp = isSolidWorld(px + t1x + t2x, py + t1y + t2y, pz + t1z + t2z);
    bool c_pn = isSolidWorld(px + t1x - t2x, py + t1y - t2y, pz + t1z - t2z);
    bool c_np = isSolidWorld(px - t1x + t2x, py - t1y + t2y, pz - t1z + t2z);
    bool c_nn = isSolidWorld(px - t1x - t2x, py - t1y - t2y, pz - t1z - t2z);

    float ao00, ao10, ao01, ao11;

    if (e_n1 && e_n2) ao00 = 0.0;
    else ao00 = (3.0 - float(int(e_n1) + int(e_n2) + int(c_nn))) / 3.0;

    if (e_p1 && e_n2) ao10 = 0.0;
    else ao10 = (3.0 - float(int(e_p1) + int(e_n2) + int(c_pn))) / 3.0;

    if (e_n1 && e_p2) ao01 = 0.0;
    else ao01 = (3.0 - float(int(e_n1) + int(e_p2) + int(c_np))) / 3.0;

    if (e_p1 && e_p2) ao11 = 0.0;
    else ao11 = (3.0 - float(int(e_p1) + int(e_p2) + int(c_pp))) / 3.0;

    float u = fract(dot(frag_pos, vec3(float(t1x), float(t1y), float(t1z))));
    float v = fract(dot(frag_pos, vec3(float(t2x), float(t2y), float(t2z))));

    float ao_bot = mix(ao00, ao10, u);
    float ao_top = mix(ao01, ao11, u);
    return mix(ao_bot, ao_top, v);
}

void main() {
    vec3 light_dir = normalize(vec3(0.5, 1.0, 0.3));
    float diff = max(dot(in_normal, light_dir), 0.0);

    float ambient;
    if (in_face == 2u) ambient = 0.5;
    else if (in_face == 3u) ambient = 0.25;
    else ambient = 0.35;

    float ao = 1.0;

    // Early exit: no SSBO reads when AO disabled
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
    vec3 color = base_color * (ambient + diff * 0.5) * ao;

    float dist = length(mvp.camera_pos.xyz - frag_pos);
    float fog = 1.0 - smoothstep(500.0, 2000.0, dist);
    vec3 fog_color = vec3(0.6, 0.7, 1.0);
    color = mix(fog_color, color, fog);

    f_color = vec4(color, 1.0);
}
