#version 450

layout(location = 0) in vec3 in_color;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 frag_pos;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in vec2 in_quad_size;
layout(location = 5) flat in uint in_face;
layout(location = 6) in vec3 view_pos;
layout(location = 7) in vec3 in_local_pos;

layout(location = 0) out vec4 f_color;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
    vec4 tint_color;
    vec4 clip_params; // x = clip_z_max (<0 off), y = glow_width, z = glow_strength, w = live_palette (0=off,1=ocean,2=city,3=gyroid)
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
} sun;

layout(set = 0, binding = 5) uniform sampler2DArray shadow_map;

#define NUM_CASCADES 3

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

float computeFragmentAO() {
    int nx = int(round(in_normal.x));
    int ny = int(round(in_normal.y));
    int nz = int(round(in_normal.z));

    vec3 interior = in_local_pos - vec3(float(nx), float(ny), float(nz)) * 0.5;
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

    float u = fract(dot(in_local_pos, vec3(float(t1x), float(t1y), float(t1z))));
    float v = fract(dot(in_local_pos, vec3(float(t2x), float(t2y), float(t2z))));
    return mix(mix(ao00, ao10, u), mix(ao01, ao11, u), v);
}

float sampleShadowMapVSM(vec3 sample_pos, int ci) {
    vec4 lsp = sun.light_space_matrices[ci] * vec4(sample_pos, 1.0);
    vec3 proj = lsp.xyz / lsp.w;
    vec2 uv = proj.xy * 0.5 + 0.5;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
            proj.z < 0.0 || proj.z > 1.0)
        return 1.0;

    float receiver = proj.z + 0.00002;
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

    vec3 sample_pos = frag_pos + in_normal * 0.5;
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
    } else if (palette < 2.5) {
        // 2: Pulsing Megacity (dark asphalt -> cool steel facades -> warm amber/cyan rooftops)
        if (h < 0.08) return vec3(0.16, 0.18, 0.22);
        vec3 base = vec3(0.24, 0.30, 0.42);
        vec3 high = vec3(0.28, 0.78, 0.96);
        vec3 peak = vec3(1.00, 0.72, 0.26);
        vec3 c = (h < 0.65)
            ? mix(base, high, (h - 0.08) / 0.57)
            : mix(high, peak, (h - 0.65) / 0.35);
        if (face == 2u) c = mix(c, vec3(1.0, 0.96, 0.85), 0.25);
        return c;
    } else if (palette < 3.5) {
        // 3: 3D Gyroid Cavern Morph (deep violet -> emerald -> gold arches)
        vec3 low = vec3(0.22, 0.12, 0.48);
        vec3 mid = vec3(0.14, 0.82, 0.56);
        vec3 top = vec3(1.00, 0.82, 0.24);
        return (h < 0.55)
            ? mix(low, mid, h / 0.55)
            : mix(mid, top, (h - 0.55) / 0.45);
    } else if (palette < 4.5) {
        // 4: Space Model Studio (dark docking platform -> sleek metallic/cobalt/coral/gold hull)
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
        // 5: Outer-Space Lunar Regolith (darker basaltic mare basins -> bright silver highlands)
        if (h < 0.025) return vec3(0.12, 0.14, 0.19);
        vec3 center = vec3(float(world.world_size_x), float(world.world_size_y), float(world.world_size_z)) * 16.0;
        vec3 rel = in_local_pos - center;
        float min_r = min(center.x, min(center.y, center.z));
        float r_norm = clamp(length(rel) / max(min_r * 0.72, 1.0), 0.0, 1.0);
        // Subtle mare/highland regolith variation
        float reg = 0.5 + 0.5 * sin(rel.x * 0.045 + rel.z * 0.032) * cos(rel.y * 0.041 - rel.x * 0.028);
        vec3 mare = vec3(0.32, 0.34, 0.38);
        vec3 highland = vec3(0.74, 0.75, 0.78);
        vec3 ejecta = vec3(0.90, 0.91, 0.93);
        vec3 c = mix(mare, highland, clamp(r_norm * 0.72 + reg * 0.28, 0.0, 1.0));
        c = mix(c, ejecta, smoothstep(0.84, 1.0, r_norm) * 0.55);
        return c;
    } else {
        // 6: Two-Moon Giant Impact (silver lunar crust + superheated molten lava/magma ejecta!)
        if (h < 0.025) return vec3(0.12, 0.14, 0.19);
        vec3 center = vec3(float(world.world_size_x), float(world.world_size_y), float(world.world_size_z)) * 16.0;
        vec3 rel = in_local_pos - center;
        float min_r = min(center.x, min(center.y, center.z));
        float dist_c = length(rel) / max(min_r * 0.65, 1.0);
        float reg = 0.5 + 0.5 * sin(rel.x * 0.06 + rel.z * 0.045) * cos(rel.y * 0.055 - rel.x * 0.04);
        vec3 moon_rock = mix(vec3(0.36, 0.38, 0.43), vec3(0.78, 0.79, 0.82), reg);
        // Outer tumbling meteorites get darker charred basalt tone
        moon_rock = mix(moon_rock, vec3(0.38, 0.34, 0.33), smoothstep(0.65, 1.25, dist_c) * 0.55);
        return moon_rock;
    }
}

void main() {
    // Progressive Z reveal clipping for Race Mode (disabled when clip_params.x < 0)
    if (mvp.clip_params.x >= 0.0 && in_local_pos.z > mvp.clip_params.x) {
        discard;
    }

    bool is_space = (mvp.clip_params.w > 3.5);
    vec3 light_dir = normalize(sun.sun_direction.xyz);
    float NdotL = max(dot(in_normal, light_dir), 0.0);

    float shadow = (sun.shadow_strength > 0.001) ? computeShadow() : 1.0;
    if (NdotL <= 0.0) shadow = 0.0;

    float shadow_factor = mix(1.0, shadow, sun.shadow_strength);

    float ao = 1.0;
    if (world.ao_enabled != 0u) {
        float dist = length(mvp.camera_pos.xyz - frag_pos);
        float ao_far = is_space ? 1200.0 : 450.0;
        float ao_fade_start = is_space ? 800.0 : 300.0;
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
        if (mvp.clip_params.w > 5.5 && mvp.clip_params.y > 0.001) {
            float heat = mvp.clip_params.y;
            float dt_imp = mvp.clip_params.z;
            vec3 imp_pos = mvp.tint_color.xyz;
            float scale_vox = max(mvp.tint_color.w, 1.0);
            vec3 moon_a_center = sun.sun_color.xyz;
            float moon_a_r = max(sun.sun_color.w, 1.0);

            vec3 to_imp = imp_pos - frag_pos;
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
            vec3 rel_a = frag_pos - moon_a_center;
            float r_a = length(rel_a) / moon_a_r;
            vec3 radial_a = normalize(rel_a + vec3(1e-5));
            vec3 imp_axis = normalize(imp_pos - moon_a_center + vec3(1e-5));
            float frag_ang = acos(clamp(dot(radial_a, imp_axis), -1.0, 1.0));
            float wave_front = dt_imp * 0.52 + 0.34;
            float behind_wave = smoothstep(0.22, -0.14, frag_ang - wave_front) * smoothstep(0.05, 0.38, dt_imp);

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
            vec3 rel_b = frag_pos - moon_b_center;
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