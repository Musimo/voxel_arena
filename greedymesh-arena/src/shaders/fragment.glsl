#version 450
layout(early_fragment_tests) in;

layout(location = 0) in vec3 in_color;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 frag_pos;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in vec2 in_quad_size;
layout(location = 5) flat in uint in_face;
layout(location = 6) in vec3 view_pos;
layout(location = 7) in vec3 in_local_pos;
layout(location = 8) flat in float in_vox_scale;
layout(location = 9) flat in vec3 in_chunk_pos;
layout(location = 10) in vec3 in_in_chunk;

layout(location = 0) out vec4 f_color;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
    vec4 tint_color;
    vec4 clip_params; // x = clip_z_max (<0 off), y = glow_width, z = glow_strength, w = live_palette (0=off,1=ocean,2=city,3=gyroid)
    vec4 camera_pos_lo;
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
    mat4 light_space_matrices[3];
    vec4 sun_direction;
    vec4 sun_color;
    vec4 cascade_splits;
    float shadow_map_size;
    float shadow_bias;
    float shadow_strength;
    float sun_intensity;
    vec4 extra_body; // In MoonCollision: xyz = moon_b_world_pos, w = moon_b_radius_vox
    vec4 shadow_origin; // Subtracted before light_space_matrix for zero f32 shadow cancellation at 10M+ coords
    vec4 craters_pos_r[16];
    vec4 craters_heat[4];
} sun;

layout(set = 0, binding = 5) uniform sampler2DArray shadow_map;

layout(std430, set = 0, binding = 6) readonly buffer SparsePageTable {
    uint page_table[];
};

#define NUM_CASCADES 3

bool sampleClipmapRel(vec3 pos_rel, uint slot_lod, int clip_dim, uint base_lod) {
    uint hb = 4u + slot_lod * 4u;
    vec3 lod_orig_rel = vec3(
        uintBitsToFloat(page_table[hb]),
        uintBitsToFloat(page_table[hb + 1u]),
        uintBitsToFloat(page_table[hb + 2u])
    );
    float vs_lod = exp2(float(base_lod + slot_lod));
    ivec3 vx = ivec3(floor((pos_rel - lod_orig_rel) / vs_lod));
    ivec3 cc = vx >> 5;
    if (any(lessThan(cc, ivec3(0))) || any(greaterThanEqual(cc, ivec3(clip_dim)))) {
        return false;
    }
    uint pt_base = page_table[hb + 3u];
    uint pm = page_table[68u + slot_lod * 4u + 3u];
    ivec3 min_mod = ivec3(int(pm & 127u), int((pm >> 7u) & 127u), int((pm >> 14u) & 127u));
    uvec3 tc = uvec3((cc + min_mod) & 127);
    uint slot = page_table[pt_base + (tc.x << 14u) + (tc.y << 7u) + tc.z];
    if (slot == 0xFFFFFFFEu) return true;
    if (slot >= 0xFFFFFFFCu) return false;
    uint lx = uint(vx.x & 31);
    uint ly = uint(vx.y & 31);
    uint lz = uint(vx.z & 31);
    uint column = all_chunks[slot * 1024u + lx + lz * 32u];
    return ((column >> ly) & 1u) != 0u;
}

bool sampleClipmapCached(
    ivec3 vx,
    ivec3 cc0, uint slot0,
    int clip_dim, uint pt_base, ivec3 min_mod,
    vec3 lod_orig_rel, float vs, uint slot_lod, uint num_lods, uint base_lod
) {
    ivec3 cc = vx >> 5;
    if (cc == cc0) {
        if (slot0 == 0xFFFFFFFEu) return true;
        if (slot0 >= 0xFFFFFFFCu) return false;
        uint col = all_chunks[slot0 * 1024u + uint(vx.x & 31) + (uint(vx.z & 31) << 5u)];
        return ((col >> uint(vx.y & 31)) & 1u) != 0u;
    }
    if (any(lessThan(cc, ivec3(0))) || any(greaterThanEqual(cc, ivec3(clip_dim)))) {
        if (slot_lod + 1u < num_lods) {
            vec3 pos_rel = lod_orig_rel + (vec3(vx) + vec3(0.5)) * vs;
            return sampleClipmapRel(pos_rel, slot_lod + 1u, clip_dim, base_lod);
        }
        return false;
    }
    uvec3 tc = uvec3((cc + min_mod) & 127);
    uint slot = page_table[pt_base + (tc.x << 14u) + (tc.y << 7u) + tc.z];
    if (slot == 0xFFFFFFFEu) return true;
    if (slot >= 0xFFFFFFFCu) return false;
    uint col = all_chunks[slot * 1024u + uint(vx.x & 31) + (uint(vx.z & 31) << 5u)];
    return ((col >> uint(vx.y & 31)) & 1u) != 0u;
}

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
    // Bit 1 of `ao_enabled` selects O(1) sparse virtual chunk page-table lookup
    if ((world.ao_enabled & 2u) != 0u) {
        uint slot = page_table[chunk_idx];
        if (slot == 0xFFFFFFFEu) return true;
        if (slot >= 0xFFFFFFFCu) return false;
        chunk_idx = slot;
    }
    uint column = all_chunks[chunk_idx * 1024u + lx + lz * 32u];
    return ((column >> ly) & 1u) != 0u;
}

float computeFragmentAO() {
    int nx = int(round(in_normal.x));
    int ny = int(round(in_normal.y));
    int nz = int(round(in_normal.z));

    float vs = max(in_vox_scale, 1.0);
    vec3 interior = in_in_chunk - vec3(float(nx), float(ny), float(nz)) * (0.5 * vs);

    int t1x, t1y, t1z, t2x, t2y, t2z;
    if (ny != 0) {
        t1x = 1; t1y = 0; t1z = 0;
        t2x = 0; t2y = 0; t2z = 1;
    } else if (nx != 0) {
        t1x = 0; t1y = 0; t1z = 1;
        t2x = 0; t2y = 1; t2z = 0;
    } else {
        t1x = 1; t1y = 0; t1z = 0;
        t2x = 0; t2y = 1; t2z = 0;
    }

    bool e_p1, e_n1, e_p2, e_n2, c_pp, c_pn, c_np, c_nn;
    if ((world.ao_enabled & 4u) != 0u) {
        // Floating-Origin Clipmap LOD AO (single page_table header read + chunk-slot fast-path + 3-column vertical read!)
        uint num_lods = page_table[0];
        int clip_dim = int(page_table[1]);
        uint base_lod = page_table[3];
        int eff_lod = int(round(log2(vs)));
        uint slot_lod = uint(clamp(eff_lod - int(base_lod), 0, int(num_lods) - 1));
        uint hb = 4u + slot_lod * 4u;
        vec3 lod_orig_rel = vec3(
            uintBitsToFloat(page_table[hb]),
            uintBitsToFloat(page_table[hb + 1u]),
            uintBitsToFloat(page_table[hb + 2u])
        );
        uint pt_base = page_table[hb + 3u];
        uint pm = page_table[68u + slot_lod * 4u + 3u];
        ivec3 min_mod = ivec3(int(pm & 127u), int((pm >> 7u) & 127u), int((pm >> 14u) & 127u));

        vec3 base_c = in_chunk_pos + (floor(interior / vs) + vec3(0.5)) * vs;
        vec3 p_c = base_c + vec3(float(nx), float(ny), float(nz)) * vs;
        ivec3 p_vx = ivec3(floor((p_c - lod_orig_rel) / vs));
        ivec3 cc0 = p_vx >> 5;
        uint slot0 = 0xFFFFFFFFu;
        bool in_bounds0 = !(any(lessThan(cc0, ivec3(0))) || any(greaterThanEqual(cc0, ivec3(clip_dim))));
        if (in_bounds0) {
            uvec3 tc0 = uvec3((cc0 + min_mod) & 127);
            slot0 = page_table[pt_base + (tc0.x << 14u) + (tc0.y << 7u) + tc0.z];
        }

        ivec3 t1 = ivec3(t1x, t1y, t1z);
        ivec3 t2 = ivec3(t2x, t2y, t2z);
        ivec3 l = p_vx & 31;

        // Interior fast-path (~88% of all voxels!): all 8 neighbors guaranteed inside chunk `cc0`!
        bool all_inside = in_bounds0 && (
            (ny != 0) ? (l.x > 0 && l.x < 31 && l.z > 0 && l.z < 31) :
            (nx != 0) ? (l.z > 0 && l.z < 31 && l.y > 0 && l.y < 31) :
                        (l.x > 0 && l.x < 31 && l.y > 0 && l.y < 31)
        );
        if (all_inside) {
            if (slot0 >= 0xFFFFFFFCu) {
                return (slot0 == 0xFFFFFFFEu) ? 0.0 : 1.0;
            }
            uint base_off = slot0 * 1024u;
            uint lx = uint(l.x), ly = uint(l.y), lz = uint(l.z);
            if (ny != 0) {
                uint c_p1 = all_chunks[base_off + (lx + 1u) + (lz << 5u)];
                uint c_n1 = all_chunks[base_off + (lx - 1u) + (lz << 5u)];
                uint c_p2 = all_chunks[base_off + lx + ((lz + 1u) << 5u)];
                uint c_n2 = all_chunks[base_off + lx + ((lz - 1u) << 5u)];
                uint c_00 = all_chunks[base_off + (lx - 1u) + ((lz - 1u) << 5u)];
                uint c_10 = all_chunks[base_off + (lx + 1u) + ((lz - 1u) << 5u)];
                uint c_01 = all_chunks[base_off + (lx - 1u) + ((lz + 1u) << 5u)];
                uint c_11 = all_chunks[base_off + (lx + 1u) + ((lz + 1u) << 5u)];
                e_p1 = ((c_p1 >> ly) & 1u) != 0u;
                e_n1 = ((c_n1 >> ly) & 1u) != 0u;
                e_p2 = ((c_p2 >> ly) & 1u) != 0u;
                e_n2 = ((c_n2 >> ly) & 1u) != 0u;
                c_nn = ((c_00 >> ly) & 1u) != 0u;
                c_pn = ((c_10 >> ly) & 1u) != 0u;
                c_np = ((c_01 >> ly) & 1u) != 0u;
                c_pp = ((c_11 >> ly) & 1u) != 0u;
            } else {
                // Vertical face (X or Z): t2 = +Y, so all 8 neighbors live in JUST 3 columns!
                uint col_0 = all_chunks[base_off + lx + (lz << 5u)];
                uint col_p = (nx != 0)
                    ? all_chunks[base_off + lx + ((lz + 1u) << 5u)]
                    : all_chunks[base_off + (lx + 1u) + (lz << 5u)];
                uint col_n = (nx != 0)
                    ? all_chunks[base_off + lx + ((lz - 1u) << 5u)]
                    : all_chunks[base_off + (lx - 1u) + (lz << 5u)];
                e_p1 = ((col_p >> ly) & 1u) != 0u;
                e_n1 = ((col_n >> ly) & 1u) != 0u;
                e_p2 = ((col_0 >> (ly + 1u)) & 1u) != 0u;
                e_n2 = ((col_0 >> (ly - 1u)) & 1u) != 0u;
                c_pp = ((col_p >> (ly + 1u)) & 1u) != 0u;
                c_pn = ((col_p >> (ly - 1u)) & 1u) != 0u;
                c_np = ((col_n >> (ly + 1u)) & 1u) != 0u;
                c_nn = ((col_n >> (ly - 1u)) & 1u) != 0u;
            }
        } else {
            e_p1 = sampleClipmapCached(p_vx + t1,      cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            e_n1 = sampleClipmapCached(p_vx - t1,      cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            e_p2 = sampleClipmapCached(p_vx + t2,      cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            e_n2 = sampleClipmapCached(p_vx - t2,      cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            c_pp = sampleClipmapCached(p_vx + t1 + t2, cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            c_pn = sampleClipmapCached(p_vx + t1 - t2, cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            c_np = sampleClipmapCached(p_vx - t1 + t2, cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
            c_nn = sampleClipmapCached(p_vx - t1 - t2, cc0, slot0, clip_dim, pt_base, min_mod, lod_orig_rel, vs, slot_lod, num_lods, base_lod);
        }
    } else {
        int step_i = int(round(vs));
        ivec3 chunk_i = ivec3(round(in_chunk_pos));
        int bx = chunk_i.x + int(floor(interior.x / vs)) * step_i;
        int by = chunk_i.y + int(floor(interior.y / vs)) * step_i;
        int bz = chunk_i.z + int(floor(interior.z / vs)) * step_i;

        int s1x = t1x * step_i, s1y = t1y * step_i, s1z = t1z * step_i;
        int s2x = t2x * step_i, s2y = t2y * step_i, s2z = t2z * step_i;
        int px = bx + nx * step_i, py = by + ny * step_i, pz = bz + nz * step_i;

        e_p1 = isSolidWorld(px + s1x, py + s1y, pz + s1z);
        e_n1 = isSolidWorld(px - s1x, py - s1y, pz - s1z);
        e_p2 = isSolidWorld(px + s2x, py + s2y, pz + s2z);
        e_n2 = isSolidWorld(px - s2x, py - s2y, pz - s2z);
        c_pp = isSolidWorld(px + s1x + s2x, py + s1y + s2y, pz + s1z + s2z);
        c_pn = isSolidWorld(px + s1x - s2x, py + s1y - s2y, pz + s1z - s2z);
        c_np = isSolidWorld(px - s1x + s2x, py - s1y + s2y, pz - s1z + s2z);
        c_nn = isSolidWorld(px - s1x - s2x, py - s1y - s2y, pz - s1z - s2z);
    }

    float ao00, ao10, ao01, ao11;
    if (e_n1 && e_n2) ao00 = 0.0; else ao00 = (3.0 - float(int(e_n1) + int(e_n2) + int(c_nn))) / 3.0;
    if (e_p1 && e_n2) ao10 = 0.0; else ao10 = (3.0 - float(int(e_p1) + int(e_n2) + int(c_pn))) / 3.0;
    if (e_n1 && e_p2) ao01 = 0.0; else ao01 = (3.0 - float(int(e_n1) + int(e_p2) + int(c_np))) / 3.0;
    if (e_p1 && e_p2) ao11 = 0.0; else ao11 = (3.0 - float(int(e_p1) + int(e_p2) + int(c_pp))) / 3.0;

    vec3 scaled_local = in_in_chunk / vs;
    float u = fract(dot(scaled_local, vec3(float(t1x), float(t1y), float(t1z))));
    float v = fract(dot(scaled_local, vec3(float(t2x), float(t2y), float(t2z))));
    return mix(mix(ao00, ao10, u), mix(ao01, ao11, u), v);
}

float sampleShadowMapVSM(vec3 sample_pos, int ci) {
    vec4 lsp = sun.light_space_matrices[ci] * vec4(sample_pos, 1.0);
    vec3 proj = lsp.xyz / lsp.w;
    vec2 uv = proj.xy * 0.5 + 0.5;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
            proj.z < 0.0 || proj.z > 1.0)
        return 1.0;

    float receiver = proj.z;
    vec2 vsm = texture(shadow_map, vec3(uv, float(ci))).rg;
    float occluder = vsm.x;
    float occluder2 = vsm.y;
    float variance = max(occluder2 - occluder * occluder, 0.000002);

    float diff = receiver - occluder;
    if (diff <= 0.0)
        return 1.0;

    float p = variance / (variance + diff * diff);
    p = clamp(p, 0.0, 1.0);
    p = pow(p, 2.0);
    if (ci == NUM_CASCADES - 1) {
        float border = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        p = mix(1.0, p, smoothstep(0.0, 0.04, border));
    }
    return p;
}

float computeShadow() {
    float depth = -view_pos.z;

    int ci = NUM_CASCADES - 1;
    for (int i = 0; i < NUM_CASCADES - 1; i++) {
        if (depth <= sun.cascade_splits[i]) {
            ci = i;
            break;
        }
    }

    vec3 sample_pos = (in_chunk_pos - sun.shadow_origin.xyz) + in_in_chunk + in_normal * max(0.5, in_vox_scale * 0.5);
    float shadow = sampleShadowMapVSM(sample_pos, ci);

    if (ci < NUM_CASCADES - 1) {
        float upper = sun.cascade_splits[ci];
        float lower = upper * 0.8;
        float t = (depth - lower) / (upper - lower);
        if (t > 0.0) {
            float shadow_next = sampleShadowMapVSM(sample_pos, ci + 1);
            shadow = mix(shadow, shadow_next, t);
        }
    }

    return shadow;
}

float lunarHash3(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float lunarNoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = lunarHash3(i + vec3(0.0, 0.0, 0.0));
    float n100 = lunarHash3(i + vec3(1.0, 0.0, 0.0));
    float n010 = lunarHash3(i + vec3(0.0, 1.0, 0.0));
    float n110 = lunarHash3(i + vec3(1.0, 1.0, 0.0));
    float n001 = lunarHash3(i + vec3(0.0, 0.0, 1.0));
    float n101 = lunarHash3(i + vec3(1.0, 0.0, 1.0));
    float n011 = lunarHash3(i + vec3(0.0, 1.0, 1.0));
    float n111 = lunarHash3(i + vec3(1.0, 1.0, 1.0));
    float x00 = mix(n000, n100, u.x);
    float x10 = mix(n010, n110, u.x);
    float x01 = mix(n001, n101, u.x);
    float x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Scale-invariant planetary lunar regolith albedo (works identically at 1x..53x scale):
// Geometry-locked dark basaltic maria in basins -> silver-grey anorthosite highlands ->
// exposed rocky crater wall slopes & bright fresh ejecta on crater rims and central peaks!
vec3 lunarRegolithAlbedo(vec3 u, float r_norm) {
    vec3 radial = u / max(r_norm, 1e-4);
    float n_macro = lunarNoise3(u * 2.6 + vec3(1.7, 3.1, 0.8));
    float n_fine  = lunarNoise3(u * 28.0 + vec3(-4.2, 6.8, -3.5));

    // Geometry-locked elevation (rotates 100% rigidly with the sculpted craters & mountains!)
    float elev = clamp((r_norm - 0.948) / 0.082, 0.0, 1.0);
    // Exposed steep crater walls, terraces & mountain scarps (angle between voxel face and radial up)
    float slope = clamp(1.0 - abs(dot(in_normal, radial)), 0.0, 1.0);

    vec3 mare_basalt = vec3(0.24, 0.255, 0.295);
    vec3 mid_regolith = vec3(0.56, 0.57, 0.60);
    vec3 highland = vec3(0.76, 0.77, 0.795);
    vec3 bright_ejecta = vec3(0.90, 0.91, 0.93);

    float mare_blend = smoothstep(0.14, 0.56, elev * 0.82 + n_macro * 0.18);
    vec3 c = mix(mare_basalt, mid_regolith, mare_blend);
    c = mix(c, highland, smoothstep(0.42, 0.84, elev * 0.84 + n_macro * 0.16));
    // Steep terraced crater walls & cliff outcrops reveal brighter fractured anorthosite bedrock
    c = mix(c, highland * 1.08, slope * 0.30);
    // Raised crater rims & central mountain peaks catch bright freshly excavated ejecta dust
    float rim_ejecta = smoothstep(1.004, 1.034, r_norm);
    c = mix(c, bright_ejecta, rim_ejecta * 0.72);
    // Multi-scale regolith grain (both planetary mottling & LOD-matched close-up rocky dust!)
    float n_med = lunarNoise3(u * 240.0 + vec3(2.3, -5.1, 4.7));
    float cell_sz = max(in_vox_scale * 5.5, 3.0);
    float tile_period = cell_sz * 64.0;
    vec3 local_p = mod(mod(in_chunk_pos, tile_period) + in_in_chunk, tile_period) / cell_sz;
    float n_micro = lunarNoise3(local_p + vec3(11.3, 7.1, 3.9));
    c *= 0.89 + 0.10 * n_fine + 0.08 * n_med + 0.09 * n_micro;
    return c;
}

vec3 livePaletteColor(float palette, float y_norm, uint face) {
    float h = clamp(y_norm, 0.0, 1.0);
    if (palette < 1.5) {
        // 1: Colossal Tsunami Ocean (deep navy -> turquoise -> bright seafoam crest)
        vec3 deep = vec3(0.05, 0.16, 0.36);
        vec3 mid = vec3(0.08, 0.58, 0.78);
        vec3 crest = vec3(0.86, 0.98, 1.00);
        return (h < 0.58)
            ? mix(deep, mid, h / 0.58)
            : mix(mid, crest, (h - 0.58) / 0.42);
    } else if (palette < 4.5) {
        // 4: Space Model Studio (Custom OBJ hull in deep space)
        if (h < 0.025) return vec3(0.16, 0.18, 0.24);
        float sh = clamp((h - 0.06) / 0.86, 0.0, 1.0);
        vec3 base = vec3(0.20, 0.48, 0.92);
        vec3 mid = vec3(0.95, 0.36, 0.44);
        vec3 top = vec3(1.00, 0.86, 0.38);
        vec3 c = (sh < 0.52)
            ? mix(base, mid, sh / 0.52)
            : mix(mid, top, (sh - 0.52) / 0.48);
        if (face == 2u) c = mix(c, vec3(1.0, 0.97, 0.90), 0.14);
        return c;
    } else if (palette < 5.5) {
        // 5: Outer-Space Lunar Regolith (scale-invariant maria basins, highlands & bright crater rims)
        vec3 center = (sun.sun_color.w > 1.0)
            ? sun.sun_color.xyz
            : vec3(float(world.world_size_x), float(world.world_size_y), float(world.world_size_z)) * 16.0;
        float moon_r = (sun.sun_color.w > 1.0)
            ? sun.sun_color.w
            : max(min(center.x, min(center.y, center.z)) * 0.72, 1.0);
        vec3 u = ((in_chunk_pos - center) + in_in_chunk) / moon_r;
        return lunarRegolithAlbedo(u, length(u));
    } else if (palette < 6.5) {
        // 6: Two-Moon Giant Impact (scale-invariant planetary regolith on BOTH Moon A & Moon B!)
        vec3 center_a = sun.sun_color.xyz;
        float r_a_vox = max(sun.sun_color.w, 1.0);
        vec3 center_b = sun.extra_body.xyz;
        float r_b_vox = max(sun.extra_body.w, 1.0);

        vec3 u_a = ((in_chunk_pos - center_a) + in_in_chunk) / r_a_vox;
        vec3 u_b = ((in_chunk_pos - center_b) + in_in_chunk) / r_b_vox;
        float d_a = length(u_a);
        float d_b = length(u_b);

        vec3 moon_rock;
        if (d_b < d_a) {
            // Impactor Moon B: slightly warmer feldspathic mineral tint to distinguish the two worlds
            vec3 alb_b = lunarRegolithAlbedo(u_b + vec3(4.3, -2.7, 1.9), d_b);
            moon_rock = alb_b * vec3(1.03, 0.99, 0.94);
        } else {
            moon_rock = lunarRegolithAlbedo(u_a, d_a);
        }
        // Outer tumbling debris & meteorites get darker charred basalt tone
        float min_d = min(d_a, d_b);
        moon_rock = mix(moon_rock, vec3(0.32, 0.29, 0.28), smoothstep(1.16, 1.95, min_d) * 0.55);
        return moon_rock;
    } else {
        // 7: Lunar Bombardment (Single real-scale Moon + dark metallic/chondrite 1 km meteorites + bright ejecta rays!)
        vec3 center = sun.sun_color.xyz;
        float moon_r = max(sun.sun_color.w, 1.0);
        vec3 u = ((in_chunk_pos - center) + in_in_chunk) / moon_r;
        float d = length(u);

        // Flying 1 km meteorites & ballistic ejecta boulders sit outside the Moon's crust (d > 1.078)
        if (d > 1.078) {
            float g1 = lunarNoise3(frag_pos * 0.008 + vec3(1.3, 4.7, 2.1));
            float g2 = lunarNoise3(frag_pos * 0.045 - vec3(2.9, 1.1, 5.4));
            vec3 chondrite = vec3(0.24, 0.22, 0.21);
            vec3 iron_glint = vec3(0.56, 0.52, 0.48);
            vec3 rock = mix(chondrite, iron_glint, smoothstep(0.35, 0.85, g1 * 0.7 + g2 * 0.3));
            return rock * (0.85 + 0.30 * g2);
        }

        vec3 alb = lunarRegolithAlbedo(u, d);
        // Permanent bright freshly excavated Tycho-style ejecta blanket & radial rays around every player crater!
        float ejecta_bright = 0.0;
        for (int ci = 0; ci < 16; ++ci) {
            vec4 cpr = sun.craters_pos_r[ci];
            if (cpr.w <= 0.5) break;
            vec3 rel = (in_chunk_pos - cpr.xyz) + in_in_chunk;
            float dist_r = length(rel) / cpr.w;
            if (dist_r > 0.78 && dist_r < 3.6) {
                vec3 c_n = normalize(cpr.xyz - center);
                vec3 t1 = normalize(cross(c_n, abs(c_n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
                vec3 t2 = cross(c_n, t1);
                float th = atan(dot(rel, t2), dot(rel, t1));
                float rays = 0.45 + 0.55 * pow(abs(sin(th * 6.5 + float(ci) * 1.9) * cos(th * 3.5 - float(ci))), 0.65);
                float ring = smoothstep(0.78, 1.05, dist_r) * (1.0 - smoothstep(1.15, 3.6, dist_r));
                ejecta_bright = max(ejecta_bright, ring * rays * 0.58);
            }
        }
        return mix(alb, vec3(0.92, 0.93, 0.95), ejecta_bright);
    }
}

void main() {
    bool is_space = (mvp.clip_params.w > 3.5);
    vec3 light_dir = normalize(sun.sun_direction.xyz);
    float NdotL = max(dot(in_normal, light_dir), 0.0);

    float shadow = (NdotL <= 0.0) ? 0.0 : ((sun.shadow_strength > 0.001) ? computeShadow() : 1.0);

    float shadow_factor = mix(1.0, shadow, sun.shadow_strength);

    float ao = 1.0;
    if ((world.ao_enabled & 1u) != 0u) {
        float dist = length(view_pos);
        float ao_far, ao_fade_start;
        if ((world.ao_enabled & 4u) != 0u) {
            ao_far = max(1200.0, in_vox_scale * 320.0);
            ao_fade_start = ao_far * 0.72;
        } else {
            float world_diag = length(vec3(
                float(world.world_size_x),
                float(world.world_size_y),
                float(world.world_size_z)
            )) * 32.0;
            ao_far = is_space ? max(1200.0, world_diag * 2.4) : 450.0;
            ao_fade_start = is_space ? max(800.0, world_diag * 1.7) : 300.0;
        }
        if (dist < ao_far) {
            float raw_ao = computeFragmentAO();
            ao = mix(is_space ? 0.14 : 0.20, 1.0, raw_ao);
            float fade = smoothstep(ao_fade_start, ao_far, dist);
            ao = mix(ao, 1.0, fade);
        }
    }

    vec3 base_color = in_color;
    if (mvp.clip_params.w > 0.5) {
        float max_y = max(float(world.world_size_y) * 32.0, 1.0);
        base_color = livePaletteColor(mvp.clip_params.w, in_local_pos.y / max_y, in_face);
    }

    vec3 color;
    if (is_space) {
        // Outer-space vacuum lighting: harsh pure-white sunlight, crisp terminator,
        // deep black shadow cavities, and a faint cool blue Earthshine fill on the night side.
        vec3 sun_white = vec3(1.0, 0.99, 0.96);
        vec3 earth_dir = normalize(vec3(-light_dir.x * 0.7, 0.35, -light_dir.z * 0.7));
        float earthshine = max(dot(in_normal, earth_dir), 0.0) * 0.055;
        vec3 space_ambient = vec3(0.018, 0.022, 0.032) + vec3(0.45, 0.65, 1.00) * earthshine;
        vec3 direct = sun_white * (NdotL * shadow_factor * 1.12);
        color = base_color * (space_ambient + direct) * ao;

        // Incandescent molten crater + REAL 3D carved tectonic canyon magma + exposed mantle underglow!
        // In MoonCollision (palette == 6.0):
        //   mvp.tint_color   = vec4(impact_world_pos, model_scale_vox)
        //   sun.sun_color    = vec4(moon_a_world_pos, moon_a_radius_vox)  (sun_color unused in space!)
        //   mvp.clip_params  = vec4(-1.0, impact_heat, dt_since_impact, 6.0)
        if (mvp.clip_params.w > 5.5 && mvp.clip_params.w < 6.5 && mvp.clip_params.y > 0.001) {
            float heat = mvp.clip_params.y;
            float dt_imp = mvp.clip_params.z;
            vec3 imp_pos = mvp.tint_color.xyz;
            float scale_vox = max(mvp.tint_color.w, 1.0);
            vec3 moon_a_center = sun.sun_color.xyz;
            float moon_a_r = max(sun.sun_color.w, 1.0);

            vec3 to_imp = (imp_pos - in_chunk_pos) - in_in_chunk;
            float dist_norm = length(to_imp) / scale_vox;
            vec3 imp_dir = normalize(to_imp + vec3(1e-5));

            // 1) Dynamic explosion point-light illuminating both moons, peeling plates & all 340 meteorites!
            float flash_boost = 1.0 + 2.6 * exp(-dt_imp * 0.95);
            float ndotl_imp = max(dot(in_normal, imp_dir), 0.0);
            float atten = 1.0 / (0.14 + dist_norm * dist_norm * 2.2);
            vec3 fire_light = mix(vec3(1.0, 0.34, 0.05), vec3(1.0, 0.88, 0.58), clamp(exp(-dt_imp * 0.75), 0.0, 1.0));
            color += base_color * fire_light * (ndotl_imp * atten * heat * flash_boost * 1.15);

            // 2) Geometry-driven radial depth inside Moon A's crust (r_a = 1.0 on intact outer crust,
            //    r_a = 0.73..0.95 inside REAL carved 3D tectonic canyons & exposed sunken mantle basins!)
            vec3 rel_a = (in_chunk_pos - moon_a_center) + in_in_chunk;
            float r_a = length(rel_a) / moon_a_r;
            vec3 radial_a = normalize(rel_a + vec3(1e-5));
            vec3 imp_axis = normalize(imp_pos - moon_a_center + vec3(1e-5));
            float frag_ang = acos(clamp(dot(radial_a, imp_axis), -1.0, 1.0));
            // `sun.sun_direction.w` carries cumulative wave age in multi-impact Sandbox (>0 on repeat hits)
            // so previously carved craters & 3D canyons NEVER flash dark when a new collision occurs!
            float wave_age = max(dt_imp, sun.sun_direction.w);
            float wave_front = wave_age * 0.52 + 0.34;
            float behind_wave = smoothstep(0.22, -0.14, frag_ang - wave_front) * smoothstep(0.05, 0.38, wave_age);

            // Sharp angular cooling-basalt lava veins inside the exposed molten interior (no round sine blobs!)
            vec3 lp = (rel_a / moon_a_r) * 14.0;
            vec3 tw1 = abs(fract(lp) - 0.5) * 4.0 - 1.0;
            vec3 tw2 = abs(fract(lp.yzx * 2.3 + vec3(0.37, 0.19, 0.61)) - 0.5) * 4.0 - 1.0;
            float sharp_vein = clamp(1.0 - abs(tw1.x + tw1.y * 0.6 - tw2.z * 0.45), 0.0, 1.0);
            sharp_vein = pow(sharp_vein, 1.6);

            // Deep canyon floor & exposed sunken mantle basin emission (tied 100% to REAL carved 3D depth!)
            float crust_depth = clamp((0.962 - r_a) / 0.21, 0.0, 1.0) * behind_wave;
            // Steep 3D canyon cliff walls catch intense upward-pouring magma glow!
            float wall_ness = 1.0 - abs(dot(in_normal, radial_a));
            float wall_pour = wall_ness * smoothstep(0.985, 0.85, r_a) * behind_wave;

            // 3) Upward-pouring magma light illuminating the fractured underside & cliff edges
            //    of the 2 detached floating tectonic crust plates hovering above the exposed mantle!
            float inward_face = max(dot(in_normal, -radial_a), 0.0);
            float underside_catch = inward_face + wall_ness * 0.42;
            float above_mantle = smoothstep(0.96, 1.03, r_a) * (1.0 - smoothstep(1.35, 2.25, r_a));
            float cavity_bounce = underside_catch * above_mantle * behind_wave * smoothstep(0.4, 2.2, dt_imp);
            color += base_color * vec3(1.00, 0.38, 0.06) * (cavity_bounce * heat * 2.35);

            // 4) Shattered Impactor Moon B: ripped-open blazing molten core & deep shatter canyons!
            //    Cools MUCH slower than the initial flash because Moon B absorbed huge impact energy
            //    into 1/4th the mass, glowing incandescent orange/white as it tumbles away across space!
            vec3 moon_b_center = sun.extra_body.xyz;
            float moon_b_r = max(sun.extra_body.w, 1.0);
            vec3 rel_b = (in_chunk_pos - moon_b_center) + in_in_chunk;
            float r_b = length(rel_b) / moon_b_r;
            vec3 radial_b = normalize(rel_b + vec3(1e-5));
            float end_fade_b = 1.0 - smoothstep(15.8, 16.75, dt_imp);
            float heat_b = smoothstep(0.0, 0.20, dt_imp) * exp(-dt_imp * 0.055) * end_fade_b;

            float moon_b_magma = 0.0;
            if (r_b < 1.08 && heat_b > 0.005) {
                vec3 lb = (rel_b / moon_b_r) * 10.5;
                vec3 tb1 = abs(fract(lb) - 0.5) * 4.0 - 1.0;
                vec3 tb2 = abs(fract(lb.yzx * 2.1 + vec3(0.29, 0.61, 0.17)) - 0.5) * 4.0 - 1.0;
                float vein_b = pow(clamp(1.0 - abs(tb1.x + tb1.y * 0.55 - tb2.z * 0.45), 0.0, 1.0), 1.5);

                // Sheared-open front core (r_b = 0.25..0.85) + deep shatter canyons (r_b = 0.60..0.95)
                float depth_b = clamp((0.955 - r_b) / 0.34, 0.0, 1.0);
                float wall_b = (1.0 - abs(dot(in_normal, radial_b))) * smoothstep(0.99, 0.80, r_b);
                moon_b_magma = heat_b * (pow(depth_b, 0.68) * (1.75 + 0.95 * vein_b) + wall_b * (0.95 + 0.40 * vein_b));
            } else if (r_b < 2.8 && heat_b > 0.005) {
                // Moon B's blazing exposed core illuminates nearby flying Moon B debris chunks!
                float ndotl_b = max(dot(in_normal, -radial_b), 0.0);
                float atten_b = 1.0 / (0.20 + (r_b - 0.85) * (r_b - 0.85) * 3.2);
                color += base_color * vec3(1.0, 0.36, 0.04) * (ndotl_b * atten_b * heat_b * 1.45);
            }

            // 5) Blazing crater core + deep 3D canyon magma on Moon A + shattered molten Moon B!
            float hot_core = exp(-dist_norm * dist_norm * 7.5);
            float canyon_magma = pow(crust_depth, 0.72) * (1.35 + 0.85 * sharp_vein)
                               + wall_pour * (0.78 + 0.35 * sharp_vein);
            float lava_intensity = heat * (hot_core * 1.15 * flash_boost + canyon_magma * 1.65)
                                 + moon_b_magma * 1.45;

            // Incandescent physical blackbody ramp: dark crimson ember -> molten lava -> blinding yellow-white
            vec3 ember = vec3(0.82, 0.10, 0.01);
            vec3 magma = vec3(1.00, 0.40, 0.03);
            vec3 white_hot = vec3(1.00, 0.96, 0.76);
            vec3 lava_col = (lava_intensity < 0.75)
                ? mix(ember, magma, clamp(lava_intensity / 0.75, 0.0, 1.0))
                : mix(magma, white_hot, clamp((lava_intensity - 0.75) / 1.15, 0.0, 1.0));
            color += lava_col * (lava_intensity * 1.45);
        }

        // Mode 7 (`LunarBombardment`): up to 16 simultaneous glowing molten impact craters + incandescent ejecta!
        if (mvp.clip_params.w > 6.5) {
            vec3 moon_c = sun.sun_color.xyz;
            float moon_r = max(sun.sun_color.w, 1.0);
            float frag_r_norm = length((in_chunk_pos - moon_c) + in_in_chunk) / moon_r;
            bool is_flying_rock = (frag_r_norm > 1.078);
            float total_lava = 0.0;

            for (int ci = 0; ci < 16; ++ci) {
                vec4 cpr = sun.craters_pos_r[ci];
                if (cpr.w <= 0.5) break;
                float c_heat = sun.craters_heat[ci >> 2][ci & 3];
                if (c_heat <= 0.002) continue;

                vec3 to_c = (cpr.xyz - in_chunk_pos) - in_in_chunk;
                float dist_r = length(to_c) / cpr.w;
                if (dist_r > 8.0) continue;

                // Dynamic explosion & molten-pool point light illuminating walls, plains & ejecta boulders!
                vec3 c_dir = normalize(to_c + vec3(1e-5));
                float ndotl_c = max(dot(in_normal, c_dir), 0.0);
                float atten_c = 1.0 / (0.25 + dist_r * dist_r * 0.85);
                vec3 fire_c = mix(vec3(1.0, 0.32, 0.04), vec3(1.0, 0.90, 0.62), c_heat);
                color += base_color * fire_c * (ndotl_c * atten_c * c_heat * 1.45);

                if (is_flying_rock) {
                    // Freshly blasted ejecta boulders glow hot orange on their fractured sides!
                    float ej_glow = exp(-dist_r * 0.45) * c_heat * 0.75;
                    total_lava += ej_glow;
                } else if (dist_r < 1.18) {
                    // Molten lava pool + cracked glowing basalt veins inside the carved crater bowl!
                    vec3 lp = ((in_chunk_pos - cpr.xyz) + in_in_chunk) / cpr.w * 7.5;
                    vec3 tw1 = abs(fract(lp) - 0.5) * 4.0 - 1.0;
                    vec3 tw2 = abs(fract(lp.yzx * 2.2 + vec3(0.37, 0.19, 0.61)) - 0.5) * 4.0 - 1.0;
                    float vein = pow(clamp(1.0 - abs(tw1.x + tw1.y * 0.6 - tw2.z * 0.45), 0.0, 1.0), 1.5);
                    float pool = smoothstep(1.06, 0.15, dist_r);
                    float rim_crack = smoothstep(1.18, 0.88, dist_r) * smoothstep(0.62, 0.95, dist_r) * vein;
                    total_lava += c_heat * (pool * (1.15 + 0.85 * vein) + rim_crack * 0.75);
                }
            }

            if (total_lava > 0.002) {
                vec3 ember = vec3(0.82, 0.10, 0.01);
                vec3 magma = vec3(1.00, 0.42, 0.03);
                vec3 white_hot = vec3(1.00, 0.96, 0.78);
                vec3 lava_col = (total_lava < 0.75)
                    ? mix(ember, magma, clamp(total_lava / 0.75, 0.0, 1.0))
                    : mix(magma, white_hot, clamp((total_lava - 0.75) / 1.10, 0.0, 1.0));
                color += lava_col * (total_lava * 1.45);
            }
        }
    } else {
        float ambient;
        if (in_face == 2u) ambient = 0.36;
        else if (in_face == 3u) ambient = 0.12;
        else ambient = 0.20;

        float diffuse = NdotL * sun.sun_intensity * shadow_factor;
        float total_light = ambient + diffuse * 0.72;
        color = base_color * total_light * ao * sun.sun_color.rgb;

        // Emissive boost for stadium signs, finish arch, frontier laser bar
        float emissive = mvp.tint_color.a;
        if (emissive > 0.001) {
            color = mix(color, base_color * (0.85 + 0.35 * ambient), emissive);
        }
    }

    // Glowing active construction frontier along the leading Z edge (Race Mode)
    if (mvp.clip_params.x >= 0.0 && mvp.clip_params.y > 0.0) {
        float dist_to_front = mvp.clip_params.x - in_local_pos.z;
        if (dist_to_front >= 0.0 && dist_to_front < mvp.clip_params.y) {
            float g = 1.0 - (dist_to_front / mvp.clip_params.y);
            g = g * g * mvp.clip_params.z;
            color += mix(base_color, vec3(1.0, 1.0, 1.0), 0.6) * g;
        }
    }

    if (!is_space) {
        float dist = length(mvp.camera_pos.xyz - frag_pos);
        vec3 fog_color = mix(vec3(0.15, 0.15, 0.3), vec3(0.55, 0.70, 0.96), sun.sun_intensity);
        float fog = 1.0 - smoothstep(1800.0, 6000.0, dist);
        color = mix(fog_color, color, fog);
    }

    f_color = vec4(color, 1.0);
}