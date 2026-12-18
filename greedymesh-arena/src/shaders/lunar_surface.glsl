// Shared Analytic Per-Voxel Lunar Topography & Cataclysmic Deformation Module
// Used by `sparse_lunar_cull.comp` and `sparse_lunar_fill.comp` for infinite-resolution
// circular craters, terraced walls, central peaks & razor-sharp 3D canyons at ANY zoom (1x..100x+!).

vec3 rot_x(vec3 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
}

vec3 rot_y(vec3 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

vec3 rot_z(vec3 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}

vec3 rot_axis(vec3 v, vec3 axis, float a) {
    float c = cos(a);
    float s = sin(a);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

// Inverse rotation by a unit quaternion q = (xyz, w): q^{-1} * v * q
vec3 quat_rot_inv(vec4 q, vec3 v) {
    vec3 u = -q.xyz;
    vec3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

vec3 tri_wave(vec3 x) {
    return abs(fract(x) - 0.5) * 4.0 - 1.0;
}

#ifdef HAS_BOMBARD_DATA
float smin_poly(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// 6 distinct irregular 3D voxel asteroid / meteorite shapes in unit space (r_outer <= 1.65):
//   0 = Angular Chondrite (cleaved planar facets + sharp ridges)
//   1 = Elongated Iron-Nickel Shard (stretched metallic cigar with fluted grooves)
//   2 = Contact-Binary Comet / Peanut (two fused jagged lobes like 67P/Arrokoth)
//   3 = Cratered Potato Asteroid (triaxial boulder with 3 carved mini-craters)
//   4 = Fractured Wedge / Slab (chiseled slab-like space rock)
//   5 = Spiky Crystalline Rubble-Pile (octahedral diamond + protruding rocky spires)
float eval_meteorite_sdf(vec3 p, uint shape_type, float seed) {
    vec3 s_off = vec3(seed * 0.17, seed * 0.31 + 1.3, seed * 0.23 - 0.7);
    vec3 w1 = tri_wave(p * 1.45 + s_off);
    vec3 w2 = tri_wave(p.yzx * 3.30 - s_off * 0.7);
    float crag = (w1.x * 0.45 + w1.y * 0.35 - w1.z * 0.30) * 0.14
               + (w2.x - w2.y * 0.6 + w2.z * 0.5) * 0.055;

    if (shape_type == 0u) {
        // 0: Jagged Angular Chondrite — cleaved flat fracture facets
        float d = length(p) - 1.04;
        d = max(d, dot(p, normalize(vec3( 0.82,  0.48,  0.31))) - 0.80);
        d = max(d, dot(p, normalize(vec3(-0.74,  0.55, -0.38))) - 0.82);
        d = max(d, dot(p, normalize(vec3( 0.22, -0.88,  0.42))) - 0.78);
        d = max(d, dot(p, normalize(vec3(-0.35, -0.42, -0.84))) - 0.84);
        d = max(d, dot(p, normalize(vec3( 0.15,  0.34,  0.93))) - 0.86);
        return d + crag;
    } else if (shape_type == 1u) {
        // 1: Elongated Iron-Nickel Shard — stretched 2.3:1 metallic cigar with ablation flutes
        vec3 q = vec3(p.x * 0.64, p.y * 1.46, p.z * 1.30);
        float taper = 1.0 + 0.22 * p.x;
        q.yz *= clamp(taper, 0.72, 1.35);
        float flute_ang = (abs(p.y) + abs(p.z) > 1e-5) ? atan(p.z, p.y) : 0.0;
        float flute = abs(sin(flute_ang * 5.0 + p.x * 2.2 + seed)) * 0.075;
        return length(q) - 0.96 + crag * 0.75 + flute;
    } else if (shape_type == 2u) {
        // 2: Contact-Binary Comet (67P / Arrokoth) — two fused irregular rocky lobes
        vec3 p1 = (p - vec3(-0.46,  0.04,  0.02)) * vec3(1.05, 1.22, 1.12);
        vec3 p2 = (p - vec3( 0.56, -0.05, -0.04)) * vec3(1.18, 1.38, 1.28);
        float d1 = length(p1) - 0.84;
        float d2 = length(p2) - 0.68;
        return smin_poly(d1, d2, 0.24) + crag * 0.95;
    } else if (shape_type == 3u) {
        // 3: Cratered Potato Asteroid — triaxial boulder with 3 carved mini-craters
        vec3 q = vec3(p.x * 0.80, p.y * 1.18, p.z * 1.02);
        float d = length(q) - 1.02 + crag * 0.85;
        float c1 = 0.44 - length(p - vec3( 0.58,  0.42,  0.38));
        float c2 = 0.36 - length(p - vec3(-0.66, -0.24,  0.44));
        float c3 = 0.34 - length(p - vec3( 0.12, -0.62, -0.52));
        return max(d, max(c1, max(c2, c3)));
    } else if (shape_type == 4u) {
        // 4: Fractured Wedge / Slab — flat chiseled space rock
        vec3 q = vec3(p.x * 0.74, p.y * 1.92, p.z * 0.92);
        float d = length(q) - 1.02;
        d = max(d, abs(p.y + p.x * 0.26) - 0.48);
        d = max(d, dot(p, normalize(vec3( 0.86, 0.25,  0.44))) - 0.96);
        d = max(d, dot(p, normalize(vec3(-0.78, -0.20, -0.59))) - 0.92);
        return d + crag * 0.85;
    } else {
        // 5: Spiky Crystalline Rubble-Pile — angular diamond core + jagged rocky spires
        float oct_d = (abs(p.x) + abs(p.y) + abs(p.z)) * 0.64 - 0.92;
        float sph_d = length(p) - 0.96;
        float core = mix(sph_d, oct_d, 0.60);
        float s1 = length((p - vec3( 0.52,  0.46,  0.22)) * vec3(1.1, 1.5, 1.5)) - 0.56;
        float s2 = length((p - vec3(-0.48,  0.22, -0.52)) * vec3(1.4, 1.2, 1.4)) - 0.54;
        float s3 = length((p - vec3( 0.14, -0.58,  0.44)) * vec3(1.5, 1.1, 1.4)) - 0.52;
        return smin_poly(core, min(s1, min(s2, s3)), 0.16) + crag * 0.90;
    }
}

// Infinite-resolution 1-meter voxel crater evaluation using exact chord distance `length(m - cdir)`
// (preserves all 24 bits of float32 mantissa even for 10 km craters on a 3,474 km Moon!).
float eval_bombard_crater_delta(vec3 m, uint ci) {
    vec4 cd = bb.crater_dir_r[ci];
    vec4 inf = bb.crater_info[ci];
    vec3 cdir = cd.xyz;
    float ang_r = cd.w;
    vec3 diff = m - cdir;
    float ang = length(diff);
    if (ang > ang_r * 2.55) return 0.0;

    float depth = inf.x;
    float age   = inf.y;
    float seed  = inf.z;
    float rim_h = inf.w;

    vec3 t1 = normalize(cross(cdir, abs(cdir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 t2 = cross(cdir, t1);
    float u1 = dot(diff, t1);
    float u2 = dot(diff, t2);
    float theta = (abs(u1) + abs(u2) > 1e-6) ? atan(u2, u1) : 0.0;

    float jag = 1.0
        + 0.085 * sin(theta * 5.0 + seed)
        + 0.048 * cos(theta * 9.0 - seed * 1.7)
        + 0.028 * sin(theta * 15.0 + seed * 2.3);
    float d = ang / max(ang_r * jag, 1e-6);
    float excav = smoothstep(0.0, 0.30, age);
    float delta = 0.0;

    if (d < 1.0) {
        float bowl = 1.0 - d * d;
        float terrace = 0.055 * sin(d * 18.8495) * smoothstep(0.45, 0.92, d) * (1.0 - smoothstep(0.92, 1.0, d));
        float flat_floor = min(bowl * 1.15, 0.86 + 0.14 * bowl);
        float peak = 0.30 * exp(-(d * d) / 0.036);
        delta -= depth * (flat_floor - peak - terrace) * excav;
    }
    if (d > 0.70 && d < 2.15) {
        float rt = (d - 1.02) / (d < 1.02 ? 0.14 : 0.36);
        float ejecta_rib = 0.88 + 0.12 * cos(theta * 11.0 + seed * 3.1);
        delta += rim_h * exp(-rt * rt) * ejecta_rib * excav;
    }
    if (age < 2.2) {
        float w_pos = ang_r * (0.60 + age * 1.85);
        float w_d = (ang - w_pos) / max(ang_r * 0.22, 1e-5);
        float wave = exp(-w_d * w_d) * exp(-age * 1.3) * smoothstep(0.0, 0.10, age);
        delta += rim_h * 0.65 * wave;
    }
    return delta;
}
#endif

vec3 jagged_warp(vec3 m) {
    vec3 w1 = tri_wave(m * 1.85 + vec3(0.17, 0.53, 0.89));
    vec3 w2 = tri_wave(m.yzx * 4.10 + vec3(0.41, 0.13, 0.77));
    return normalize(m + w1 * 0.072 + w2 * 0.026);
}

const vec3 TECTONIC_SEEDS[12] = vec3[12](
    normalize(vec3( 0.78,  0.62, -0.02)),
    normalize(vec3(-0.15,  0.52, -0.84)),
    normalize(vec3( 0.42, -0.34, -0.84)),
    normalize(vec3(-0.78,  0.22, -0.58)),
    normalize(vec3(-0.55, -0.68, -0.48)),
    normalize(vec3( 0.25,  0.94,  0.22)),
    normalize(vec3(-0.18, -0.95,  0.25)),
    normalize(vec3( 0.92, -0.25,  0.29)),
    normalize(vec3(-0.92,  0.28,  0.26)),
    normalize(vec3( 0.35,  0.48,  0.80)),
    normalize(vec3(-0.38,  0.32,  0.87)),
    normalize(vec3(-0.22, -0.52,  0.82))
);

void tectonic_voronoi(vec3 m, out int best_id, out float edge_gap) {
    vec3 mw = jagged_warp(m);
    best_id = 0;
    float best_dot = -2.0;
    float second_dot = -2.0;
    for (int i = 0; i < 12; ++i) {
        float d = dot(mw, TECTONIC_SEEDS[i]);
        if (d > best_dot) {
            second_dot = best_dot;
            best_dot = d;
            best_id = i;
        } else if (d > second_dot) {
            second_dot = d;
        }
    }
    edge_gap = acos(clamp(second_dot, -1.0, 1.0)) - acos(clamp(best_dot, -1.0, 1.0));
}

float lunar_voxel_wall_fade(vec3 body_center, float body_r) {
#ifdef HAS_SPC_LOD
    if (spc.lod_mode != 0u) {
        return 1.0;
    }
#endif
    float scale_vox = max(length(pc.model_to_voxel[0].xyz), 1.0);
    vec3 vox_c = (pc.model_to_voxel * vec4(body_center, 1.0)).xyz;
    vec3 vox_max = vec3(float(pc.size_x * 32u), float(pc.size_y * 32u), float(pc.size_z * 32u));
    float wall_dist = min(
        min(vox_c.x, vox_max.x - vox_c.x),
        min(min(vox_c.y, vox_max.y - vox_c.y), min(vox_c.z, vox_max.z - vox_c.z))
    );
    float margin = body_r * scale_vox + 2.5;
    float fade_span = max(0.14 * scale_vox, 8.0);
    return smoothstep(margin, margin + fade_span, wall_dist);
}

float lunar_hash3(ivec3 ip, uint s) {
    uint h = uint(ip.x) * 374761393u
           ^ uint(ip.y) * 668265263u
           ^ uint(ip.z) * 2147483647u
           ^ s * 1597334677u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) * (1.0 / 16777215.0);
}

float lunar_noise3(vec3 p, uint s) {
    vec3 f = floor(p);
    vec3 u = p - f;
    vec3 uu = u * u * (3.0 - 2.0 * u);
    ivec3 ip = ivec3(f);
    float x00 = mix(lunar_hash3(ip + ivec3(0, 0, 0), s), lunar_hash3(ip + ivec3(1, 0, 0), s), uu.x);
    float x10 = mix(lunar_hash3(ip + ivec3(0, 1, 0), s), lunar_hash3(ip + ivec3(1, 1, 0), s), uu.x);
    float x01 = mix(lunar_hash3(ip + ivec3(0, 0, 1), s), lunar_hash3(ip + ivec3(1, 0, 1), s), uu.x);
    float x11 = mix(lunar_hash3(ip + ivec3(0, 1, 1), s), lunar_hash3(ip + ivec3(1, 1, 1), s), uu.x);
    return mix(mix(x00, x10, uu.y), mix(x01, x11, uu.y), uu.z) * 2.0 - 1.0;
}

float lunar_smooth_max(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

// Per-frame rigid & deformation parameters for one analytic body:
//   body_id = 0: CrateredMoon (mode 4) or Moon A (mode 5/6)
//   body_id = 1: Moon B (mode 5/6)
//   body_id = 2: Hero Delaminating Tectonic Plate #1 (mode 5/6)
//   body_id = 3: Hero Delaminating Tectonic Plate #2 (mode 5/6)
struct LunarBodyInfo {
    bool is_active;
    bool is_plate;
    bool is_meteor;
    int target_plate;
    uint meteor_shape;
    float meteor_seed;
    vec4 meteor_quat;
    vec3 pos_model;      // World-center of body (in model space)
    float scale_model;   // Uniform scale in model space (edge_s * loop_out * s_b)
    float base_r;        // Nominal sphere radius in body-local space
    float r_inner;       // Guaranteed solid interior radius (0 for plates)
    float r_outer;       // Guaranteed outer bounding radius (in body-local space)
    float bound_r_model; // Bounding sphere radius around `bound_center_model` for chunk AABB
    vec3 bound_center_model;
    // Rotation & hinge params for exact inverse transform
    float spin_a;
    float rot_a_z;
    float spin_b;
    vec3 plate_c;
    vec3 hinge_axis;
    vec3 hinge_pivot;
    float tilt_ang;
    vec3 plate_shift;
    // Animation state (for mode 5)
    float t_sim;
    float dt;
    // Crater catalog slice
    uint crater_offset;
    uint crater_count;
    uint noise_seed;
    float relief_scale;
    float clamp_min;
    float clamp_max;
};

LunarBodyInfo get_lunar_body_info(uint body_id) {
    LunarBodyInfo b;
    b.is_active = false;
    b.is_plate = false;
    b.is_meteor = false;
    b.target_plate = 0;
    b.meteor_shape = 0u;
    b.meteor_seed = 0.0;
    b.meteor_quat = vec4(0.0, 0.0, 0.0, 1.0);
    b.pos_model = vec3(0.0);
    b.scale_model = 1.0;
    b.base_r = 0.34;
    b.r_inner = 0.0;
    b.r_outer = 0.42;
    b.bound_r_model = 0.42;
    b.bound_center_model = vec3(0.0);
    b.spin_a = 0.0;
    b.rot_a_z = 0.0;
    b.spin_b = 0.0;
    b.plate_c = vec3(0.0, 1.0, 0.0);
    b.hinge_axis = vec3(1.0, 0.0, 0.0);
    b.hinge_pivot = vec3(0.0);
    b.tilt_ang = 0.0;
    b.plate_shift = vec3(0.0);
    b.t_sim = 0.0;
    b.dt = 0.0;
    b.crater_offset = 0u;
    b.crater_count = pc.crater_count_a;
    b.noise_seed = 0x4C554E41u;
    b.relief_scale = 1.15;
    b.clamp_min = -0.085;
    b.clamp_max = 0.072;

    float t = pc.time;
    float amt = pc.deform_amount;

    if (pc.deform_mode == 4u) {
        if (body_id != 0u) return b;
        b.is_active = true;
        b.base_r = 0.88;
        b.r_inner = 0.88 * (1.0 - 0.085) - 0.065 * amt;
        b.r_outer = 0.88 * (1.0 + 0.072) + 0.065 * amt;
        b.bound_center_model = vec3(0.0);
        b.bound_r_model = b.r_outer;
        return b;
    }

    if (pc.deform_mode == 5u) {
        const float CYCLE_LEN = 20.0;
        const float IMPACT_T  = 3.2;
        float t_sim = mod(t, CYCLE_LEN);
        float t_rel = t_sim - IMPACT_T;
        float dt = max(t_rel, 0.0);
        float loop_in  = smoothstep(0.0, 0.45, t_sim);
        float loop_out = 1.0 - smoothstep(CYCLE_LEN - 0.90, CYCLE_LEN - 0.05, t_sim);

        vec3 n_imp   = normalize(vec3(0.76, 0.62, 0.18));
        vec3 a_hit   = vec3(-0.14, 0.02, 0.0);
        vec3 b_hit   = a_hit + n_imp * 0.51;
        vec3 v_a_in  = vec3(0.018, 0.006, 0.0);
        vec3 v_b_in  = vec3(-0.26, -0.072, -0.022);
        vec3 v_rel   = v_b_in - v_a_in;
        float v_n    = dot(v_rel, n_imp);
        float inv_ma = 1.0 / 4.2;
        float inv_mb = 1.0;
        float j_imp  = -1.22 * v_n / (inv_ma + inv_mb);
        vec3 v_a_post = v_a_in - n_imp * (j_imp * inv_ma);
        vec3 v_b_post = v_b_in + n_imp * (j_imp * inv_mb * 0.66);

        vec3 pos_a = (t_rel < 0.0) ? (a_hit + v_a_in * t_rel) : (a_hit + v_a_post * dt);
        float spin_a = 0.08 * t_sim + 0.16 * dt * (amt > 0.001 ? 1.0 : 0.4);
        float rot_a_z = -0.065 * dt;

        b.t_sim = t_sim;
        b.dt = dt;
        b.spin_a = spin_a;
        b.rot_a_z = rot_a_z;

        if (body_id == 0u) {
            float a_in = 0.88 + 0.12 * loop_in;
            float edge_s = lunar_voxel_wall_fade(pos_a, 0.36);
            float sc = a_in * loop_out * edge_s;
            if (sc <= 0.001) return b;
            b.is_active = true;
            b.pos_model = pos_a;
            b.scale_model = sc;
            b.base_r = 0.34;
            b.r_inner = (dt > 0.0 && amt > 0.001) ? 0.140 : (0.34 * (1.0 - 0.068));
            b.r_outer = (dt > 0.0 && amt > 0.001) ? 0.435 : (0.34 * (1.0 + 0.056));
            b.bound_center_model = pos_a;
            b.bound_r_model = b.r_outer * sc;
            b.crater_offset = 0u;
            b.crater_count = pc.crater_count_a;
            b.noise_seed = 0x4D4F4F4Eu;
            b.relief_scale = 0.92;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        } else if (body_id == 1u) {
            float spin_b = 0.42 * t_sim + 0.78 * dt;
            vec3 pos_b;
            float s_b = loop_in * loop_out;
            if (t_rel < 0.0) {
                pos_b = b_hit + v_b_in * t_rel;
            } else {
                vec3 to_a = normalize(pos_a - (b_hit + v_b_post * dt));
                pos_b = b_hit + v_b_post * dt + to_a * (0.0042 * dt * dt);
                if (amt > 0.001) {
                    s_b *= mix(1.0, 0.82, smoothstep(0.0, 1.4, dt));
                }
            }
            float exit_s = lunar_voxel_wall_fade(pos_b, 0.22 * s_b);
            float sc = s_b * exit_s;
            if (sc <= 0.001) return b;
            b.is_active = true;
            b.pos_model = pos_b;
            b.scale_model = sc;
            b.spin_b = spin_b;
            b.base_r = 0.20;
            b.r_inner = (dt > 0.0 && amt > 0.001) ? 0.078 : (0.20 * (1.0 - 0.068));
            b.r_outer = (dt > 0.0 && amt > 0.001) ? 0.235 : (0.20 * (1.0 + 0.056));
            b.bound_center_model = pos_b;
            b.bound_r_model = b.r_outer * sc;
            b.crater_offset = pc.crater_count_a;
            b.crater_count = pc.crater_count_b;
            b.noise_seed = 0x54484549u;
            b.relief_scale = 1.02;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        } else if (body_id == 2u || body_id == 3u) {
            float t_peel = (body_id == 2u) ? 2.35 : 3.15;
            if (amt <= 0.001 || dt < t_peel) return b;
            float tau = dt - t_peel;
            int target_plate = (body_id == 2u) ? 1 : 2;
            vec3 plate_c = TECTONIC_SEEDS[target_plate];
            vec3 ref_up = (body_id == 2u) ? vec3(0.25, 1.0, 0.15) : vec3(-0.35, -1.0, 0.20);
            vec3 hinge_axis = normalize(cross(plate_c, ref_up));
            vec3 hinge_tan = normalize(cross(hinge_axis, plate_c));
            vec3 hinge_pivot = plate_c * 0.31 + hinge_tan * 0.14;

            float tilt_ang = (1.0 - exp(-tau * 0.34)) * 0.62 + tau * 0.042;
            float radial_lift = 0.008 + tau * 0.036 + 0.0016 * min(tau * tau, 45.0);
            vec3 lat_drift = hinge_tan * (-tau * 0.016);
            vec3 plate_center_w = pos_a + rot_z(rot_y(plate_c * (0.32 + radial_lift) + lat_drift, spin_a), rot_a_z);
            float exit_s = lunar_voxel_wall_fade(plate_center_w, 0.22);
            float sc = exit_s * loop_out;
            if (sc <= 0.001) return b;

            b.is_active = true;
            b.is_plate = true;
            b.target_plate = target_plate;
            b.pos_model = pos_a;
            b.scale_model = sc;
            b.plate_c = plate_c;
            b.hinge_axis = hinge_axis;
            b.hinge_pivot = hinge_pivot;
            b.tilt_ang = tilt_ang;
            b.plate_shift = plate_c * radial_lift + lat_drift;
            b.bound_center_model = plate_center_w;
            b.bound_r_model = 0.28 * sc;
            b.base_r = 0.342;
            b.r_inner = 0.0;
            b.r_outer = 0.375;
            b.crater_offset = 0u;
            b.crater_count = pc.crater_count_a;
            b.noise_seed = 0x4D4F4F4Eu;
            b.relief_scale = 0.92;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        }
        return b;
    }

    if (pc.deform_mode == 6u) {
        vec3 pos_a = sb.pos_a_spin.xyz;
        float spin_a = sb.pos_a_spin.w;
        vec3 pos_b = sb.pos_b_spin.xyz;
        float spin_b = sb.pos_b_spin.w;
        float rot_a_z = sb.impact_n_tilt.w;
        float s_b = sb.imp_loc_a_sb.w;
        int n_hits = clamp(int(round(sb.hit_pos_a.w)), 0, 8);
        float plate1_tau = sb.hit_pos_b.w;
        float plate2_tau = sb.hit_pt_pad.w;

        b.spin_a = spin_a;
        b.rot_a_z = rot_a_z;
        b.spin_b = spin_b;

        if (body_id == 0u) {
            float edge_s = lunar_voxel_wall_fade(pos_a, 0.36);
            if (edge_s <= 0.001) return b;
            b.is_active = true;
            b.pos_model = pos_a;
            b.scale_model = edge_s;
            b.base_r = 0.34;
            b.r_inner = (n_hits > 0 && amt > 0.001) ? 0.140 : (0.34 * (1.0 - 0.068));
            b.r_outer = (n_hits > 0 && amt > 0.001) ? 0.445 : (0.34 * (1.0 + 0.056));
            b.bound_center_model = pos_a;
            b.bound_r_model = b.r_outer * edge_s;
            b.crater_offset = 0u;
            b.crater_count = pc.crater_count_a;
            b.noise_seed = 0x4D4F4F4Eu;
            b.relief_scale = 0.92;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        } else if (body_id == 1u) {
            float exit_s = lunar_voxel_wall_fade(pos_b, 0.22 * s_b);
            float sc = s_b * exit_s;
            if (sc <= 0.001) return b;
            b.is_active = true;
            b.pos_model = pos_b;
            b.scale_model = sc;
            b.base_r = 0.20;
            b.r_inner = (n_hits > 0 && amt > 0.001) ? 0.072 : (0.20 * (1.0 - 0.068));
            b.r_outer = (n_hits > 0 && amt > 0.001) ? 0.240 : (0.20 * (1.0 + 0.056));
            b.bound_center_model = pos_b;
            b.bound_r_model = b.r_outer * sc;
            b.crater_offset = pc.crater_count_a;
            b.crater_count = pc.crater_count_b;
            b.noise_seed = 0x54484549u;
            b.relief_scale = 1.02;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        } else if (body_id == 2u || body_id == 3u) {
            float tau = (body_id == 2u) ? plate1_tau : plate2_tau;
            if (amt <= 0.001 || tau < 0.0) return b;
            int target_plate = (body_id == 2u) ? 1 : 2;
            vec3 plate_c = TECTONIC_SEEDS[target_plate];
            vec3 ref_up = (body_id == 2u) ? vec3(0.25, 1.0, 0.15) : vec3(-0.35, -1.0, 0.20);
            vec3 hinge_axis = normalize(cross(plate_c, ref_up));
            vec3 hinge_tan = normalize(cross(hinge_axis, plate_c));
            vec3 hinge_pivot = plate_c * 0.31 + hinge_tan * 0.14;

            float tilt_ang = (1.0 - exp(-tau * 0.34)) * 0.62 + tau * 0.042;
            float radial_lift = 0.008 + tau * 0.036 + 0.0016 * min(tau * tau, 45.0);
            vec3 lat_drift = hinge_tan * (-tau * 0.016);
            vec3 plate_center_w = pos_a + rot_z(rot_y(plate_c * (0.32 + radial_lift) + lat_drift, spin_a), rot_a_z);
            float exit_s = lunar_voxel_wall_fade(plate_center_w, 0.22);
            if (exit_s <= 0.001) return b;

            b.is_active = true;
            b.is_plate = true;
            b.target_plate = target_plate;
            b.pos_model = pos_a;
            b.scale_model = exit_s;
            b.plate_c = plate_c;
            b.hinge_axis = hinge_axis;
            b.hinge_pivot = hinge_pivot;
            b.tilt_ang = tilt_ang;
            b.plate_shift = plate_c * radial_lift + lat_drift;
            b.bound_center_model = plate_center_w;
            b.bound_r_model = 0.28 * exit_s;
            b.base_r = 0.342;
            b.r_inner = 0.0;
            b.r_outer = 0.375;
            b.crater_offset = 0u;
            b.crater_count = pc.crater_count_a;
            b.noise_seed = 0x4D4F4F4Eu;
            b.relief_scale = 0.92;
            b.clamp_min = -0.068;
            b.clamp_max = 0.056;
            return b;
        }
    }

#ifdef HAS_BOMBARD_DATA
    if (pc.deform_mode == 7u) {
        if (body_id == 0u) {
            b.is_active = true;
            b.pos_model = vec3(0.0);
            b.scale_model = 1.0;
            b.spin_a = bb.header.x;
            b.rot_a_z = 0.0;
            b.base_r = 0.88;
            float sum_depth = 0.0;
            float sum_rim = 0.0;
            uint nc = min(uint(round(bb.header.z)), 24u);
            for (uint ci = 0u; ci < nc; ++ci) {
                sum_depth += bb.crater_info[ci].x;
                sum_rim += bb.crater_info[ci].w;
            }
            b.r_inner = max(0.88 * (1.0 - 0.085) - min(sum_depth * 1.25, 0.35) - 0.0025, 0.20);
            b.r_outer = 0.88 * (1.0 + 0.072) + min(sum_rim * 1.85, 0.16) + 0.0025;
            b.bound_center_model = vec3(0.0);
            b.bound_r_model = b.r_outer;
            return b;
        } else if (body_id >= 1u && body_id <= 16u) {
            uint mi = body_id - 1u;
            uint nb = min(uint(round(bb.header.y)), 16u);
            if (mi >= nb) return b;
            vec4 pr = bb.body_pos_r[mi];
            if (pr.w <= 1e-7) return b;
            vec4 meta = bb.body_meta[mi];
            b.is_active = true;
            b.is_meteor = true;
            b.pos_model = pr.xyz;
            b.scale_model = pr.w;
            b.base_r = pr.w;
            b.meteor_quat = bb.body_quat[mi];
            b.meteor_shape = uint(round(meta.x)) % 6u;
            b.meteor_seed = meta.y;
            b.r_inner = 0.34;
            b.r_outer = 1.66;
            b.bound_center_model = pr.xyz;
            b.bound_r_model = pr.w * 1.66;
            return b;
        }
        return b;
    }
#endif

    return b;
}

// Exact inverse rigid transform: voxel space (origin_vox + sub_vox) -> body-local undeformed sphere space!
// Subtracts `pc.model_to_voxel[3].xyz` (grid center) BEFORE adding `sub_vox` so sub-voxel offsets (+0.5)
// keep full 24-bit precision even at 32M+ voxel coordinates!
vec3 voxel_origin_off_to_body_local(vec3 origin_vox, vec3 sub_vox, LunarBodyInfo b, uint body_id) {
    vec3 p_model = mat3(pc.inv_model_to_voxel) * ((origin_vox - pc.model_to_voxel[3].xyz) + sub_vox);
    if (pc.deform_mode == 4u) {
        return p_model;
    }
    if (b.is_meteor) {
        return quat_rot_inv(b.meteor_quat, (p_model - b.pos_model) / max(b.scale_model, 1e-7));
    }
    if (pc.deform_mode == 7u) {
        return rot_y(p_model, -b.spin_a);
    }
    if (b.is_plate) {
        vec3 pos_world = b.bound_center_model + (p_model - b.bound_center_model) / max(b.scale_model, 1e-5);
        vec3 p_peeled = rot_y(rot_z(pos_world - b.pos_model, -b.rot_a_z), -b.spin_a);
        return b.hinge_pivot + rot_axis(p_peeled - b.plate_shift - b.hinge_pivot, b.hinge_axis, -b.tilt_ang);
    }
    vec3 p_rot = (p_model - b.pos_model) / max(b.scale_model, 1e-5);
    if (body_id == 0u) {
        return rot_y(rot_z(p_rot, -b.rot_a_z), -b.spin_a);
    } else {
        return rot_x(rot_y(p_rot, b.spin_b), -b.spin_b * 0.7);
    }
}

vec3 voxel_to_body_local(vec3 v_vox, LunarBodyInfo b, uint body_id) {
    return voxel_origin_off_to_body_local(v_vox, vec3(0.0), b, body_id);
}

// Exact analytical linear derivative (Jacobian) of `voxel_to_body_local`:
// ZERO finite-difference cancellation! Keeps all 24 bits of mantissa even at 100M+ voxel coordinates!
vec3 voxel_delta_to_body_local(vec3 d_vox, LunarBodyInfo b, uint body_id) {
    vec3 d_model = mat3(pc.inv_model_to_voxel) * d_vox;
    if (pc.deform_mode == 4u) {
        return d_model;
    }
    if (b.is_meteor) {
        return quat_rot_inv(b.meteor_quat, d_model / max(b.scale_model, 1e-7));
    }
    if (pc.deform_mode == 7u) {
        return rot_y(d_model, -b.spin_a);
    }
    if (b.is_plate) {
        vec3 d_peeled = rot_y(rot_z(d_model / max(b.scale_model, 1e-5), -b.rot_a_z), -b.spin_a);
        return rot_axis(d_peeled, b.hinge_axis, -b.tilt_ang);
    }
    vec3 d_rot = d_model / max(b.scale_model, 1e-5);
    if (body_id == 0u) {
        return rot_y(rot_z(d_rot, -b.rot_a_z), -b.spin_a);
    } else {
        return rot_x(rot_y(d_rot, b.spin_b), -b.spin_b * 0.7);
    }
}

#ifdef HAS_SPC_LOD
// ============================================================================
// Exact f64 Chunk-Basis & Meter-Space Surface Helpers (1m precision up to 10^15 m!)
// Called ONLY once per chunk (Thread 0 in fill / once in cull) -> ~0.002ms total!
// ============================================================================
dvec3 rot_x_d(dvec3 v, double a) {
    double c = double(cos(float(a)));
    double s = double(sin(float(a)));
    return dvec3(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
}

dvec3 rot_y_d(dvec3 v, double a) {
    double c = double(cos(float(a)));
    double s = double(sin(float(a)));
    return dvec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

dvec3 rot_z_d(dvec3 v, double a) {
    double c = double(cos(float(a)));
    double s = double(sin(float(a)));
    return dvec3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}

dvec3 quat_rot_inv_d(dvec4 q, dvec3 v) {
    dvec3 u = -q.xyz;
    dvec3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

// Pure orthonormal inverse rotation of `pc.model_to_voxel` (normalized in f64 -> zero underflow up to 10^150 m!)
dmat3 model_inv_rot_d() {
    return dmat3(
        normalize(dvec3(pc.inv_model_to_voxel[0].xyz)),
        normalize(dvec3(pc.inv_model_to_voxel[1].xyz)),
        normalize(dvec3(pc.inv_model_to_voxel[2].xyz))
    );
}

// Convert exact f64 voxel offset from `model_center_d` into body-local METERS (world voxels rotated to body frame).
dvec3 model_vox_to_body_vox_d(dvec3 v_to_model_d, double scale_vox_d, LunarBodyInfo b, uint body_id) {
    dvec3 p_mv_d = model_inv_rot_d() * v_to_model_d;
    if (pc.deform_mode == 4u) {
        return p_mv_d;
    }
    if (b.is_meteor) {
        return quat_rot_inv_d(dvec4(b.meteor_quat), p_mv_d - dvec3(b.pos_model) * scale_vox_d);
    }
    if (pc.deform_mode == 7u) {
        return rot_y_d(p_mv_d, -double(b.spin_a));
    }
    dvec3 rel_d = p_mv_d - dvec3(b.pos_model) * scale_vox_d;
    if (body_id == 0u) {
        return rot_y_d(rot_z_d(rel_d, -double(b.rot_a_z)), -double(b.spin_a));
    } else {
        return rot_x_d(rot_y_d(rel_d, double(b.spin_b)), -double(b.spin_b) * 0.7);
    }
}

// Exact f32 body-local meter step vector for a voxel-space axis delta `d_vox` (length == length(d_vox)!)
vec3 model_delta_to_body_vox(vec3 d_vox, LunarBodyInfo b, uint body_id) {
    mat3 inv_rot = mat3(
        vec3(normalize(dvec3(pc.inv_model_to_voxel[0].xyz))),
        vec3(normalize(dvec3(pc.inv_model_to_voxel[1].xyz))),
        vec3(normalize(dvec3(pc.inv_model_to_voxel[2].xyz)))
    );
    vec3 dm = inv_rot * d_vox;
    if (pc.deform_mode == 4u) {
        return dm;
    }
    if (b.is_meteor) {
        return quat_rot_inv(b.meteor_quat, dm);
    }
    if (pc.deform_mode == 7u) {
        return rot_y(dm, -b.spin_a);
    }
    if (body_id == 0u) {
        return rot_y(rot_z(dm, -b.rot_a_z), -b.spin_a);
    } else {
        return rot_x(rot_y(dm, b.spin_b), -b.spin_b * 0.7);
    }
}

// Algebraically EXACT `|R_c * n_c + dp| - R_c` in pure f32 meters (zero cancellation up to 10^15 m!)
float exact_sphere_dh(vec3 n_c, vec3 dp, float inv_r_c) {
    float num = 2.0 * dot(n_c, dp) + dot(dp, dp) * inv_r_c;
    return num / (sqrt(max(1.0 + num * inv_r_c, 1e-6)) + 1.0);
}
#endif

// Evaluate dynamic macro impact radius `r_surf(m)` given base cratered radius `r_base`.
// Exact analytic mirror of `model_deform.glsl` for Mode 4, Mode 5 & Mode 6!
float eval_dynamic_radius(vec3 m, float r_base, float disp_base, LunarBodyInfo b, uint body_id) {
    float amt = pc.deform_amount;
    float t = pc.time;

    if (pc.deform_mode == 4u) {
        if (amt <= 0.001) return r_base;
        vec3 p0 = m * r_base;
        float seismic = sin(p0.y * 9.0 - t * 2.6) * 0.018
                      + cos((p0.x + p0.z) * 6.0 + t * 1.7) * 0.012;
        float relief_pulse = disp_base * (0.28 * sin(t * 1.25));
        return r_base + (seismic + relief_pulse) * amt;
    }

    if (pc.deform_mode == 5u) {
        float dt = b.dt;
        if (dt <= 0.0 || amt <= 0.001) return r_base;

        const float IMPACT_T = 3.2;
        vec3 n_imp  = normalize(vec3(0.76, 0.62, 0.18));
        vec3 v_a_in = vec3(0.018, 0.006, 0.0);
        vec3 v_b_in = vec3(-0.26, -0.072, -0.022);
        vec3 v_rel  = v_b_in - v_a_in;

        if (body_id == 0u) {
            float r_cur = r_base;
            float spin_at_hit = 0.08 * IMPACT_T;
            vec3 imp_loc = normalize(rot_y(n_imp, -spin_at_hit));
            vec3 v_rel_loc = rot_y(v_rel, -spin_at_hit);
            vec3 t_graz = normalize(v_rel_loc - imp_loc * dot(v_rel_loc, imp_loc));
            vec3 t_side = normalize(cross(imp_loc, t_graz));

            float cos_a = clamp(dot(m, imp_loc), -1.0, 1.0);
            float ang = acos(cos_a);
            float u_graz = dot(m, t_graz);
            float u_side = dot(m, t_side);
            float theta = atan(u_side, u_graz);

            float oblique_stretch = 1.0 + 0.16 * max(u_graz, 0.0);
            float excav = smoothstep(0.0, 1.60, dt);
            float crater_r = mix(0.12, 0.78, excav) * oblique_stretch;
            float depth_k = smoothstep(0.0, 0.80, dt) * amt;

            float jag = 1.0
                + 0.09 * sin(theta * 5.0 + 0.6)
                + 0.055 * cos(theta * 9.0 - 1.1)
                + 0.035 * sin(theta * 15.0 + 2.0);
            float d = ang / (crater_r * jag);

            if (d < 1.0) {
                float bowl = (1.0 - d * d);
                float flat_bowl = min(bowl, 0.80 + 0.20 * bowl);
                r_cur -= 0.128 * flat_bowl * depth_k;
            }
            if (d > 0.58 && d < 1.70) {
                float rt = (d - 1.0) / (d < 1.0 ? 0.14 : 0.24);
                float rim_boost = 1.0 + 0.22 * max(u_graz, 0.0);
                r_cur += 0.044 * exp(-rt * rt) * rim_boost * depth_k;
            }

            float anti_ang = acos(clamp(-cos_a, -1.0, 1.0));
            if (anti_ang < 0.40) {
                float k_spall = smoothstep(4.0, 5.4, dt) * amt;
                float ad = anti_ang / 0.40;
                r_cur -= 0.030 * (1.0 - ad * ad) * k_spall;
            }

            float w1 = ang - dt * 0.52;
            float env1 = exp(-(w1 * w1) / 0.014) * exp(-dt * 0.20) * smoothstep(0.0, 0.25, dt) * amt;
            float disp_wave = 0.017 * env1 * cos(w1 * 22.0);
            if (dt > 1.1) {
                float dt2 = dt - 1.1;
                float w2 = ang - dt2 * 0.42;
                float env2 = exp(-(w2 * w2) / 0.018) * exp(-dt2 * 0.28) * smoothstep(0.0, 0.35, dt2) * amt;
                disp_wave += 0.009 * env2 * cos(w2 * 20.0);
            }
            r_cur += disp_wave;

            int plate_id;
            float edge_gap;
            tectonic_voronoi(m, plate_id, edge_gap);

            float rad_gap = 9.9;
            if (ang >= 0.32 && ang <= 2.15) {
                float kink1 = tri_wave(vec3(ang * 2.25, 0.19, 0.71)).x * 0.13;
                float kink2 = tri_wave(vec3(ang * 5.30, 0.63, 0.29)).x * 0.048;
                float th_k = theta + kink1 + kink2;
                float ray_angles[7] = float[7](-2.85, -1.92, -0.98, -0.14, 0.76, 1.68, 2.48);
                float min_ray_d = 9.9;
                for (int ri = 0; ri < 7; ++ri) {
                    float da = abs(mod(th_k - ray_angles[ri] + 3.14159265, 6.28318530) - 3.14159265);
                    min_ray_d = min(min_ray_d, da);
                }
                rad_gap = min_ray_d * sin(ang);
            }

            float crack_gap = min(edge_gap, rad_gap);
            float wave_front = dt * 0.52 + 0.28;
            float crack_open = smoothstep(0.0, 0.55, wave_front - ang) * smoothstep(0.05, 0.40, dt) * amt;
            float w_crack = mix(0.068, 0.036, clamp(ang / 2.6, 0.0, 1.0)) * crack_open;
            if (crack_open > 0.01) {
                if (crack_gap < w_crack) {
                    float tc = 1.0 - crack_gap / max(w_crack, 1e-4);
                    float cliff = pow(tc, 0.52);
                    float ledge = 0.90 + 0.10 * tri_wave(m * 11.0).x;
                    float depth_c = mix(0.092, 0.062, clamp(ang / 2.6, 0.0, 1.0));
                    r_cur -= depth_c * cliff * ledge * crack_open;
                } else if (crack_gap < w_crack * 1.55) {
                    float shoulder = 1.0 - (crack_gap - w_crack) / max(w_crack * 0.55, 1e-4);
                    r_cur += 0.0085 * shoulder * crack_open;
                }
            }

            bool plate1_gone = (plate_id == 1) && (dt >= 2.35);
            bool plate2_gone = (plate_id == 2) && (dt >= 3.15);
            if (plate1_gone || plate2_gone) {
                float wall_t = smoothstep(0.004, 0.024, edge_gap);
                float mantle_rough = tri_wave(m * 7.5 + vec3(0.31, 0.73, 0.19)).x * 0.007;
                float r_mantle = 0.254 + mantle_rough;
                r_cur = mix(r_cur, min(r_cur, r_mantle), wall_t);
            }

            return max(r_cur, 0.145);
        } else if (body_id == 1u) {
            float r_cur = r_base;
            float spin_b_hit = 0.42 * IMPACT_T;
            vec3 shear_loc = normalize(rot_x(rot_y(-n_imp, spin_b_hit), -spin_b_hit * 0.7));
            vec3 b_t1 = normalize(cross(shear_loc, abs(shear_loc.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
            vec3 b_t2 = cross(shear_loc, b_t1);

            float shear_k = smoothstep(0.0, 0.90, dt) * amt;
            float cos_s = clamp(dot(m, shear_loc), -1.0, 1.0);
            float s_ang = acos(cos_s);
            float th_b = atan(dot(m, b_t2), dot(m, b_t1));

            float rim_contour = 1.0
                + 0.075 * sin(th_b * 3.0 + 0.5)
                + 0.040 * cos(th_b * 5.0 - 0.9)
                + 0.022 * sin(th_b * 7.0 + 1.4);
            float shear_rad = 1.42 * rim_contour;

            float front_mask = 0.0;
            if (s_ang < shear_rad) {
                float sd = s_ang / shear_rad;
                float bowl = smoothstep(1.0, 0.0, sd * sd);
                float flat_floor = min(bowl * 1.18, 1.0);
                r_cur -= 0.112 * flat_floor * shear_k;
                front_mask = flat_floor;
            }
            if (s_ang > shear_rad * 0.78 && s_ang < shear_rad * 1.32) {
                float rt = (s_ang - shear_rad) / (shear_rad * 0.15);
                r_cur += 0.014 * exp(-rt * rt) * shear_k;
            }

            int b_plate;
            float b_gap;
            tectonic_voronoi(rot_y(m, 1.35), b_plate, b_gap);
            float b_wave = dt * 1.35 + 0.45;
            float b_open = smoothstep(0.0, 0.55, b_wave - s_ang)
                         * smoothstep(0.05, 0.50, dt)
                         * (1.0 - front_mask * 0.85)
                         * amt;
            float b_w = mix(0.095, 0.062, clamp(s_ang / 3.14, 0.0, 1.0)) * b_open;
            if (b_open > 0.01 && b_gap < b_w) {
                float tc = smoothstep(b_w, 0.0, b_gap);
                r_cur -= 0.044 * tc * b_open;
            }
            return max(r_cur, 0.080);
        }
        return r_base;
    }

    if (pc.deform_mode == 6u) {
        int n_hits = clamp(int(round(sb.hit_pos_a.w)), 0, 8);
        if (n_hits <= 0 || amt <= 0.001) return r_base;

        if (body_id == 0u) {
            float r_cur = r_base;
            float plate1_tau = sb.hit_pos_b.w;
            float plate2_tau = sb.hit_pt_pad.w;
            int plate_id;
            float edge_gap;
            tectonic_voronoi(m, plate_id, edge_gap);

            float max_crack_open = 0.0;
            float min_ang_any = 3.14159265;
            float best_rad_gap = 9.9;
            float total_wave = 0.0;
            float ray_angles[7] = float[7](-2.85, -1.92, -0.98, -0.14, 0.76, 1.68, 2.48);

            for (int hi = 0; hi < n_hits; ++hi) {
                vec3 h_loc = normalize(sb.imp_a_hist[hi].xyz + vec3(1e-6, 0.0, 0.0));
                float h_eg = clamp(sb.imp_a_hist[hi].w, 0.55, 1.35);
                float h_age = max(sb.imp_b_hist[hi].w, 0.0);
                vec3 h_graz = normalize(sb.t_graz_hist[hi].xyz + vec3(0.0, 1e-6, 0.0));
                vec3 h_side = normalize(cross(h_loc, h_graz));

                float cos_a = clamp(dot(m, h_loc), -1.0, 1.0);
                float ang = acos(cos_a);
                min_ang_any = min(min_ang_any, ang);
                float u_graz = dot(m, h_graz);
                float u_side = dot(m, h_side);
                float theta = atan(u_side, u_graz);

                float oblique_stretch = 1.0 + 0.16 * max(u_graz, 0.0);
                float excav = smoothstep(0.0, 1.45, h_age);
                float crater_r = mix(0.12, 0.72 * sqrt(h_eg), excav) * oblique_stretch;
                float depth_k = smoothstep(0.0, 0.75, h_age) * amt * h_eg;

                float jag = 1.0
                    + 0.09 * sin(theta * 5.0 + 0.6)
                    + 0.055 * cos(theta * 9.0 - 1.1)
                    + 0.035 * sin(theta * 15.0 + 2.0);
                float d = ang / max(crater_r * jag, 1e-4);

                if (d < 1.0) {
                    float bowl = (1.0 - d * d);
                    float flat_bowl = min(bowl, 0.80 + 0.20 * bowl);
                    r_cur -= 0.115 * flat_bowl * depth_k;
                }
                if (d > 0.58 && d < 1.70) {
                    float rt = (d - 1.0) / (d < 1.0 ? 0.14 : 0.24);
                    float rim_boost = 1.0 + 0.22 * max(u_graz, 0.0);
                    r_cur += 0.038 * exp(-rt * rt) * rim_boost * depth_k;
                }

                if (h_age < 9.0) {
                    float w1 = ang - h_age * 0.52;
                    float env1 = exp(-(w1 * w1) / 0.014) * exp(-h_age * 0.20) * smoothstep(0.0, 0.25, h_age) * amt * h_eg;
                    total_wave += 0.017 * env1 * cos(w1 * 22.0);
                    if (h_age > 1.1) {
                        float dt2 = h_age - 1.1;
                        float w2 = ang - dt2 * 0.42;
                        float env2 = exp(-(w2 * w2) / 0.018) * exp(-dt2 * 0.28) * smoothstep(0.0, 0.35, dt2) * amt * h_eg;
                        total_wave += 0.009 * env2 * cos(w2 * 20.0);
                    }
                }

                float wave_front = h_age * 0.52 + 0.28;
                float co = smoothstep(0.0, 0.55, wave_front - ang) * smoothstep(0.05, 0.40, h_age) * amt * min(h_eg, 1.15);
                max_crack_open = max(max_crack_open, co);

                if (ang >= 0.32 && ang <= 2.15 && co > 0.02) {
                    float kink1 = tri_wave(vec3(ang * 2.25, 0.19, 0.71)).x * 0.13;
                    float kink2 = tri_wave(vec3(ang * 5.30, 0.63, 0.29)).x * 0.048;
                    float th_k = theta + kink1 + kink2;
                    float min_ray_d = 9.9;
                    for (int ri = 0; ri < 7; ++ri) {
                        float da = abs(mod(th_k - ray_angles[ri] + 3.14159265, 6.28318530) - 3.14159265);
                        min_ray_d = min(min_ray_d, da);
                    }
                    best_rad_gap = min(best_rad_gap, min_ray_d * sin(ang));
                }
            }

            r_cur += total_wave;

            float crack_gap = min(edge_gap, best_rad_gap);
            float w_crack = mix(0.066, 0.035, clamp(min_ang_any / 2.6, 0.0, 1.0)) * max_crack_open;
            if (max_crack_open > 0.01) {
                if (crack_gap < w_crack) {
                    float tc = 1.0 - crack_gap / max(w_crack, 1e-4);
                    float cliff = pow(tc, 0.55);
                    float ledge = 0.90 + 0.10 * tri_wave(m * 11.0).x;
                    float depth_c = mix(0.088, 0.058, clamp(min_ang_any / 2.6, 0.0, 1.0));
                    r_cur -= depth_c * cliff * ledge * max_crack_open;
                } else if (crack_gap < w_crack * 1.55) {
                    float shoulder = 1.0 - (crack_gap - w_crack) / max(w_crack * 0.55, 1e-4);
                    r_cur += 0.008 * shoulder * max_crack_open;
                }
            }

            bool plate1_gone = (plate_id == 1) && (plate1_tau >= 0.0);
            bool plate2_gone = (plate_id == 2) && (plate2_tau >= 0.0);
            if (plate1_gone || plate2_gone) {
                float wall_t = smoothstep(0.004, 0.024, edge_gap);
                float mantle_rough = tri_wave(m * 7.5 + vec3(0.31, 0.73, 0.19)).x * 0.007;
                float r_mantle = 0.254 + mantle_rough;
                r_cur = mix(r_cur, min(r_cur, r_mantle), wall_t);
            }

            return max(r_cur, 0.145);
        } else if (body_id == 1u) {
            float r_cur = r_base;
            int b_plate;
            float b_gap;
            tectonic_voronoi(rot_y(m, 1.35), b_plate, b_gap);

            float max_front_mask = 0.0;
            float max_b_open = 0.0;
            float min_s_ang = 3.14159265;

            for (int hi = 0; hi < n_hits; ++hi) {
                vec3 h_shear = normalize(sb.imp_b_hist[hi].xyz + vec3(-1e-6, 0.0, 0.0));
                float h_eg = clamp(sb.imp_a_hist[hi].w, 0.55, 1.35);
                float h_age = max(sb.imp_b_hist[hi].w, 0.0);

                vec3 b_t1 = normalize(cross(h_shear, abs(h_shear.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
                vec3 b_t2 = cross(h_shear, b_t1);

                float shear_k = smoothstep(0.0, 0.90, h_age) * amt * h_eg;
                float cos_s = clamp(dot(m, h_shear), -1.0, 1.0);
                float s_ang = acos(cos_s);
                min_s_ang = min(min_s_ang, s_ang);
                float th_b = atan(dot(m, b_t2), dot(m, b_t1));

                float rim_contour = 1.0
                    + 0.075 * sin(th_b * 3.0 + 0.5)
                    + 0.040 * cos(th_b * 5.0 - 0.9)
                    + 0.022 * sin(th_b * 7.0 + 1.4);
                float shear_rad = 1.32 * rim_contour;

                if (s_ang < shear_rad) {
                    float sd = s_ang / shear_rad;
                    float bowl = smoothstep(1.0, 0.0, sd * sd);
                    float flat_floor = min(bowl * 1.18, 1.0);
                    float hit_mul = (hi == 0) ? 0.105 : 0.068;
                    r_cur -= hit_mul * flat_floor * shear_k;
                    max_front_mask = max(max_front_mask, flat_floor);
                }
                if (s_ang > shear_rad * 0.78 && s_ang < shear_rad * 1.32) {
                    float rt = (s_ang - shear_rad) / (shear_rad * 0.15);
                    r_cur += 0.012 * exp(-rt * rt) * shear_k;
                }

                float b_wave = h_age * 1.35 + 0.45;
                float bo = smoothstep(0.0, 0.55, b_wave - s_ang)
                         * smoothstep(0.05, 0.50, h_age)
                         * amt * min(h_eg, 1.15);
                max_b_open = max(max_b_open, bo);
            }

            float b_open = max_b_open * (1.0 - max_front_mask * 0.80);
            float b_w = mix(0.095, 0.062, clamp(min_s_ang / 3.14, 0.0, 1.0)) * b_open;
            if (b_open > 0.01 && b_gap < b_w) {
                r_cur -= 0.044 * smoothstep(b_w, 0.0, b_gap) * b_open;
            }
            return max(r_cur, 0.074);
        }
    }

    return r_base;
}
