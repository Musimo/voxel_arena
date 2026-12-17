#version 450

// Real-time GPU Polygonal Triangle-Mesh Voxelizer
//
// Transforms & deforms a genuine triangle mesh (vertex buffer + triangle index buffer)
// directly into the binary Y-column chunk bitmask buffer (`chunks_buffer`) consumed by
// every greedy meshing algorithm in GreedyMesh Arena.
//
// Two modes:
//   - solid_mode = 1: Exact watertight 2D-XZ canonical top-left parity scanline using
//                     `atomicXor` along Y columns (fills 100% solid interior in 1 pass).
//   - solid_mode = 0: Dominant-axis conservative triangle rasterization using `atomicOr`
//                     (works on any arbitrary/open polygonal mesh as a crisp voxel shell).

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct GpuPolyVertex {
    vec4 pos;   // xyz = base local position in [-1, 1], w = part_id / parametric phase
    vec4 morph; // xyz = morph offset / radial dir / joint pivot, w = weight
};

layout(std430, set = 0, binding = 0) buffer ChunksBuffer {
    uint all_chunks[];
};

layout(std430, set = 0, binding = 1) readonly buffer VertexBuffer {
    GpuPolyVertex vertices[];
};

layout(std430, set = 0, binding = 2) readonly buffer TriBuffer {
    uvec4 triangles[];
};

layout(push_constant) uniform PushConstants {
    mat4 model_to_voxel; // 64 bytes: transforms deformed model-space vertex -> voxel coords
    uint size_x;
    uint size_y;
    uint size_z;
    uint tri_count;
    uint solid_mode;     // 1 = watertight solid XOR, 0 = conservative surface shell OR
    uint deform_mode;    // 0 = knot/obj twist+ripple, 1 = starfighter wings, 2 = mech walk, 3 = polyhedron morph
    float time;
    float deform_amount; // 0.0 = rigid motion only, 1.0 = full deformation
} pc;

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

// Rodrigues rotation around arbitrary unit axis
vec3 rot_axis(vec3 v, vec3 axis, float a) {
    float c = cos(a);
    float s = sin(a);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

// Sharp piecewise-linear triangle wave in [-1, 1] for brittle angular rock fractures (no soft sine blobs!)
vec3 tri_wave(vec3 x) {
    return abs(fract(x) - 0.5) * 4.0 - 1.0;
}

vec3 jagged_warp(vec3 m) {
    vec3 w1 = tri_wave(m * 1.85 + vec3(0.17, 0.53, 0.89));
    vec3 w2 = tri_wave(m.yzx * 4.10 + vec3(0.41, 0.13, 0.77));
    return normalize(m + w1 * 0.072 + w2 * 0.026);
}

// 12-plate planetary Voronoi tectonic mosaic (EXACT match with Rust `build_moon_collision`!)
void tectonic_voronoi(vec3 m, out int best_id, out float edge_gap) {
    vec3 seeds[12] = vec3[12](
        normalize(vec3( 0.78,  0.62, -0.02)), // 0: Impact zone
        normalize(vec3(-0.15,  0.52, -0.84)), // 1: HERO peeling plate #1 (upper-front)
        normalize(vec3( 0.42, -0.34, -0.84)), // 2: HERO peeling plate #2 (lower-front-right)
        normalize(vec3(-0.78,  0.22, -0.58)), // 3: Left-front flank
        normalize(vec3(-0.55, -0.68, -0.48)), // 4: Lower-left
        normalize(vec3( 0.25,  0.94,  0.22)), // 5: North polar
        normalize(vec3(-0.18, -0.95,  0.25)), // 6: South polar
        normalize(vec3( 0.92, -0.25,  0.29)), // 7: Right-lower flank
        normalize(vec3(-0.92,  0.28,  0.26)), // 8: Far-left
        normalize(vec3( 0.35,  0.48,  0.80)), // 9: Upper-back
        normalize(vec3(-0.38,  0.32,  0.87)), // 10: Mid-back
        normalize(vec3(-0.22, -0.52,  0.82))  // 11: Antipodal back
    );
    vec3 mw = jagged_warp(m);
    best_id = 0;
    float best_dot = -2.0;
    float second_dot = -2.0;
    for (int i = 0; i < 12; ++i) {
        float d = dot(mw, seeds[i]);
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

// Exact rotation-aware voxel-grid wall distance fade computed strictly from a body's uniform center.
// Smoothly shrinks any rock/plate/moon to zero around its own center BEFORE a single voxel can
// touch any of the 6 chunk-volume walls — eliminating ALL flat boundary clipping at any scale!
float voxel_wall_fade(vec3 body_center, float body_r) {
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

vec3 deform_vertex(GpuPolyVertex vert) {
    vec3 p = vert.pos.xyz;
    float part = vert.pos.w;
    vec3 m = vert.morph.xyz;
    float w = vert.morph.w;
    float amt = pc.deform_amount;
    float t = pc.time;

    if (pc.deform_mode == 5u) {
        // Mode 5: Planetary-Scale Slow-Motion Two-Moon Giant Impact + 340 Power-Law Debris Fragments
        //   - Heavy, ponderous 20-second astronomical timescale (slow seismic wave + massive inertia)
        //   - Primary & secondary crustal seismic waves creep across the globe over ~6 seconds
        //   - 10 giant slabs tumble lazily; 288 tiny meteorites form a sweeping NASA tidal ejecta ribbon!
        const float CYCLE_LEN = 20.0;
        const float IMPACT_T  = 3.2; // Heavy, relentless approach from deep space
        float t_sim = mod(t, CYCLE_LEN);
        float t_rel = t_sim - IMPACT_T;

        vec3 n_imp   = normalize(vec3(0.76, 0.62, 0.18));
        vec3 a_hit   = vec3(-0.14, 0.02, 0.0);
        vec3 b_hit   = a_hit + n_imp * 0.51; // Contact: r_A(0.34) + r_B(0.20) - 0.03 grazing overlap
        vec3 v_a_in  = vec3(0.018, 0.006, 0.0);
        vec3 v_b_in  = vec3(-0.26, -0.072, -0.022);

        vec3 v_rel   = v_b_in - v_a_in;
        float v_n    = dot(v_rel, n_imp);
        float inv_ma = 1.0 / 4.2;
        float inv_mb = 1.0;
        float j_imp  = -1.22 * v_n / (inv_ma + inv_mb);
        vec3 v_a_post = v_a_in - n_imp * (j_imp * inv_ma);
        vec3 v_b_post = v_b_in + n_imp * (j_imp * inv_mb * 0.66);

        vec3 impact_pt = a_hit + n_imp * 0.33;
        float dt = max(t_rel, 0.0);
        float loop_in  = smoothstep(0.0, 0.45, t_sim);
        float loop_out = 1.0 - smoothstep(CYCLE_LEN - 0.90, CYCLE_LEN - 0.05, t_sim);

        int pid = int(round(part));

        vec3 pos_a = (t_rel < 0.0)
            ? (a_hit + v_a_in * t_rel)
            : (a_hit + v_a_post * dt);

        if (pid == 0) {
            // Primary Planetary Moon A (r = 0.34): heavy slow spin + creeping twin seismic waves!
            float spin_at_hit = 0.08 * IMPACT_T;
            float spin_a = 0.08 * t_sim + 0.16 * dt * (amt > 0.001 ? 1.0 : 0.4);

            vec3 p_loc = p;
            if (dt > 0.0 && amt > 0.001) {
                vec3 imp_loc = normalize(rot_y(n_imp, -spin_at_hit));
                vec3 v_rel_loc = rot_y(v_rel, -spin_at_hit);
                vec3 t_graz = normalize(v_rel_loc - imp_loc * dot(v_rel_loc, imp_loc));
                vec3 t_side = normalize(cross(imp_loc, t_graz));

                float cos_a = clamp(dot(m, imp_loc), -1.0, 1.0);
                float ang = acos(cos_a);
                float u_graz = dot(m, t_graz);
                float u_side = dot(m, t_side);
                float theta = atan(u_side, u_graz);

                // Heavy slow planetary crater excavation (expands smoothly over ~1.6 seconds!)
                float oblique_stretch = 1.0 + 0.16 * max(u_graz, 0.0);
                float excav = smoothstep(0.0, 1.60, dt);
                float crater_r = mix(0.12, 0.78, excav) * oblique_stretch;
                float depth_k = smoothstep(0.0, 0.80, dt) * amt;

                float jag = 1.0
                    + 0.09 * sin(theta * 5.0 + 0.6)
                    + 0.055 * cos(theta * 9.0 - 1.1)
                    + 0.035 * sin(theta * 15.0 + 2.0);
                float d = ang / (crater_r * jag);

                // 1) Crisp planetary impact basin with wide flattened molten floor
                if (d < 1.0) {
                    float bowl = (1.0 - d * d);
                    float flat_bowl = min(bowl, 0.80 + 0.20 * bowl);
                    p_loc -= m * (0.128 * flat_bowl * depth_k);
                }

                // 2) Sharp mountain-range ejecta rim around the expanding basin
                if (d > 0.58 && d < 1.70) {
                    float rt = (d - 1.0) / (d < 1.0 ? 0.14 : 0.24);
                    float rim_boost = 1.0 + 0.22 * max(u_graz, 0.0);
                    p_loc += m * (0.044 * exp(-rt * rt) * rim_boost * depth_k);
                }

                // 3) Antipodal spallation scar right when the slow wave reaches the far hemisphere (~4.5s)
                float anti_ang = acos(clamp(-cos_a, -1.0, 1.0));
                if (anti_ang < 0.40) {
                    float k_spall = smoothstep(4.0, 5.4, dt) * amt;
                    float ad = anti_ang / 0.40;
                    p_loc -= m * (0.030 * (1.0 - ad * ad) * k_spall);
                }

                // 4) Slow, inexorable primary crustal shockwave (~6s to cross the entire moon!)
                //    + crisp secondary trailing reverberation ring for solid-mantle realism!
                float wave1_ang = dt * 0.52;
                float w1 = ang - wave1_ang;
                float env1 = exp(-(w1 * w1) / 0.014) * exp(-dt * 0.20) * smoothstep(0.0, 0.25, dt) * amt;
                float disp_wave = 0.017 * env1 * cos(w1 * 22.0);

                if (dt > 1.1) {
                    float dt2 = dt - 1.1;
                    float wave2_ang = dt2 * 0.42;
                    float w2 = ang - wave2_ang;
                    float env2 = exp(-(w2 * w2) / 0.018) * exp(-dt2 * 0.28) * smoothstep(0.0, 0.35, dt2) * amt;
                    disp_wave += 0.009 * env2 * cos(w2 * 20.0);
                }
                p_loc += m * disp_wave;

                // 5) REAL 3D DEEP ANGULAR TECTONIC CHASMS + EXPOSED MOLTEN MANTLE BASINS!
                //    Combines the sharp jagged 12-plate Voronoi fault mosaic with 7 angular zigzag
                //    radial shatter faults branching straight out of the impact crater rim.
                int plate_id;
                float edge_gap;
                tectonic_voronoi(m, plate_id, edge_gap);

                // 7 sharp jagged radial fractures radiating outward from the impact crater
                float kink1 = tri_wave(vec3(ang * 2.25, 0.19, 0.71)).x * 0.13;
                float kink2 = tri_wave(vec3(ang * 5.30, 0.63, 0.29)).x * 0.048;
                float th_k = theta + kink1 + kink2;
                float ray_angles[7] = float[7](-2.85, -1.92, -0.98, -0.14, 0.76, 1.68, 2.48);
                float min_ray_d = 9.9;
                for (int ri = 0; ri < 7; ++ri) {
                    float da = abs(mod(th_k - ray_angles[ri] + 3.14159265, 6.28318530) - 3.14159265);
                    min_ray_d = min(min_ray_d, da);
                }
                float rad_gap = min_ray_d * sin(ang);
                // Radial faults extend from crater rim out to ~2.1 rad before handing off to Voronoi plates
                if (ang < 0.32 || ang > 2.15) {
                    rad_gap = 9.9;
                }

                float crack_gap = min(edge_gap, rad_gap);
                float wave_front = dt * 0.52 + 0.28;
                float crack_open = smoothstep(0.0, 0.55, wave_front - ang) * smoothstep(0.05, 0.40, dt) * amt;
                float w_crack = mix(0.068, 0.036, clamp(ang / 2.6, 0.0, 1.0)) * crack_open;

                if (crack_open > 0.01) {
                    if (crack_gap < w_crack) {
                        // Steep brittle-rock V-canyon cliff dropping 20-26% of moon radius deep!
                        float tc = 1.0 - crack_gap / max(w_crack, 1e-4);
                        float cliff = pow(tc, 0.52);
                        float ledge = 0.90 + 0.10 * tri_wave(m * 11.0).x;
                        float depth_c = mix(0.092, 0.062, clamp(ang / 2.6, 0.0, 1.0));
                        p_loc -= m * (depth_c * cliff * ledge * crack_open);
                    } else if (crack_gap < w_crack * 1.55) {
                        // Sharp buckled basalt fault-scarp lip right along the canyon shoulder
                        float shoulder = 1.0 - (crack_gap - w_crack) / max(w_crack * 0.55, 1e-4);
                        p_loc += m * (0.0085 * shoulder * crack_open);
                    }
                }

                // 6) EXPOSED MOLTEN MANTLE CAVITIES beneath Hero Delaminating Tectonic Plates #1 & #2!
                //    Instant zero-overlap handoff at t_peel: Moon A drops cleanly to r = 0.254 while
                //    the matching watertight continental crust plate (r_bot = 0.294) hinges & lifts off!
                const float T_PEEL_1 = 2.35;
                const float T_PEEL_2 = 3.15;
                bool plate1_gone = (plate_id == 1) && (dt >= T_PEEL_1);
                bool plate2_gone = (plate_id == 2) && (dt >= T_PEEL_2);
                if (plate1_gone || plate2_gone) {
                    // Steep vertical fracture cliff along the exact Voronoi plate seam (`edge_gap`)
                    float wall_t = smoothstep(0.004, 0.024, edge_gap);
                    float mantle_rough = tri_wave(m * 7.5 + vec3(0.31, 0.73, 0.19)).x * 0.007;
                    float r_mantle = 0.254 + mantle_rough;
                    float cur_r = length(p_loc);
                    float target_r = mix(cur_r, min(cur_r, r_mantle), wall_t);
                    p_loc = m * target_r;
                }
            }

            vec3 p_rot = rot_z(rot_y(p_loc, spin_a), -0.065 * dt);
            float a_in = 0.88 + 0.12 * loop_in;
            float edge_s = voxel_wall_fade(pos_a, 0.36);
            return pos_a + p_rot * (a_in * loop_out * edge_s);
        } else if (pid == 1) {
            // Impactor Planetary Moon B (r = 0.20): slow heavy tumble, sheared core deflects past Moon A!
            float spin_b_hit = 0.42 * IMPACT_T;
            float spin_b = 0.42 * t_sim + 0.78 * dt;

            vec3 p_loc = p;
            vec3 pos_b;
            float s_b = loop_in * loop_out;
            if (t_rel < 0.0) {
                pos_b = b_hit + v_b_in * t_rel;
            } else {
                vec3 to_a = normalize(pos_a - (b_hit + v_b_post * dt));
                pos_b = b_hit + v_b_post * dt + to_a * (0.0042 * dt * dt);

                if (amt > 0.001) {
                    // Clean, solid, cataclysmic devastation of smaller impactor Moon B (zero spiky/folded mesh!):
                    // Track strictly positive scalar radius `r_cur` so Moon B stays 100% star-shaped & watertight.
                    float r_cur = length(p_loc);
                    vec3 shear_loc = normalize(rot_x(rot_y(-n_imp, spin_b_hit), -spin_b_hit * 0.7));
                    vec3 b_t1 = normalize(cross(shear_loc, abs(shear_loc.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
                    vec3 b_t2 = cross(shear_loc, b_t1);

                    float shear_k = smoothstep(0.0, 0.90, dt) * amt;
                    float cos_s = clamp(dot(m, shear_loc), -1.0, 1.0);
                    float s_ang = acos(cos_s);
                    float th_b = atan(dot(m, b_t2), dot(m, b_t1));

                    // Clean natural continental outline (no high-frequency spiky jitter!)
                    float rim_contour = 1.0
                        + 0.075 * sin(th_b * 3.0 + 0.5)
                        + 0.040 * cos(th_b * 5.0 - 0.9)
                        + 0.022 * sin(th_b * 7.0 + 1.4);
                    float shear_rad = 1.42 * rim_contour;

                    // 1) Massive sheared-off front hemisphere exposing a wide flattened molten core!
                    float front_mask = 0.0;
                    if (s_ang < shear_rad) {
                        float sd = s_ang / shear_rad;
                        // Smooth C1 profile with wide flat molten floor (no infinite-slope needle edge!)
                        float bowl = smoothstep(1.0, 0.0, sd * sd);
                        float flat_floor = min(bowl * 1.18, 1.0);
                        r_cur -= 0.112 * flat_floor * shear_k;
                        front_mask = flat_floor;
                    }
                    // Crisp solid uplifted ejecta rim around the sheared-off hemisphere
                    if (s_ang > shear_rad * 0.78 && s_ang < shear_rad * 1.32) {
                        float rt = (s_ang - shear_rad) / (shear_rad * 0.15);
                        r_cur += 0.014 * exp(-rt * rt) * shear_k;
                    }

                    // 2) Clean, deep glowing Voronoi fracture canyons across the surviving back shell
                    //    (tapered cleanly out of the front sheared cavity so they never double-carve!)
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

                    // Strictly positive floor (40% of radius) guarantees zero inverted/folded triangles!
                    p_loc = m * max(r_cur, 0.080);
                    s_b *= mix(1.0, 0.82, smoothstep(0.0, 1.4, dt));
                }
            }

            vec3 p_rot = rot_y(rot_x(p_loc, spin_b * 0.7), -spin_b);
            float exit_s = voxel_wall_fade(pos_b, 0.22 * s_b);
            if (exit_s <= 0.001 || s_b <= 0.001) {
                return vec3(0.0);
            }
            return pos_b + p_rot * (s_b * exit_s);
        } else if (pid == 342 || pid == 343) {
            // HERO DELAMINATING TECTONIC CRUST PLATES (#1 = pid 342, #2 = pid 343):
            // Crack loose along Moon A's exact jagged Voronoi fault seams, hinge upward like
            // monumental fractured continental slabs, and peel slowly off into space — exposing
            // Moon A's blazing recessed magma mantle cavity right underneath!
            float t_peel = (pid == 342) ? 2.35 : 3.15;
            if (amt <= 0.001 || dt < t_peel) {
                return vec3(0.0);
            }
            float tau = dt - t_peel;
            float spin_a = 0.08 * t_sim + 0.16 * dt;

            vec3 plate_c = normalize(m);
            vec3 ref_up = (pid == 342) ? vec3(0.25, 1.0, 0.15) : vec3(-0.35, -1.0, 0.20);
            vec3 hinge_axis = normalize(cross(plate_c, ref_up));
            vec3 hinge_tan = normalize(cross(hinge_axis, plate_c));
            vec3 hinge_pivot = plate_c * 0.31 + hinge_tan * 0.14;

            // Ponderous monumental continental peel: hinges strictly OUTWARD up to ~40 deg while lifting & drifting off!
            // (Opposite `ref_up` flips Plate #2's hinge edge to the opposite rim while keeping outward swing!)
            float tilt_ang = (1.0 - exp(-tau * 0.34)) * 0.62 + tau * 0.042;
            float radial_lift = 0.008 + tau * 0.036 + 0.0016 * min(tau * tau, 45.0);
            vec3 lat_drift = hinge_tan * (-tau * 0.016);

            vec3 p_peeled = hinge_pivot + rot_axis(p - hinge_pivot, hinge_axis, tilt_ang);
            p_peeled += plate_c * radial_lift + lat_drift;

            vec3 p_rot = rot_z(rot_y(p_peeled, spin_a), -0.065 * dt);
            vec3 pos_world = pos_a + p_rot;
            // CRITICAL: compute boundary fade strictly from uniform `plate_center_w` (NOT per-vertex
            // `pos_world`!), otherwise individual vertices crossing the border snap to vec3(0.0)
            // and stretch triangles across the whole scene!
            vec3 plate_center_w = pos_a + rot_z(rot_y(plate_c * (0.32 + radial_lift) + lat_drift, spin_a), -0.065 * dt);
            float exit_s = voxel_wall_fade(plate_center_w, 0.22);
            if (exit_s <= 0.001 || loop_out <= 0.001) {
                return vec3(0.0);
            }
            return plate_center_w + (pos_world - plate_center_w) * (exit_s * loop_out);
        } else if (pid == 344) {
            // TINY ORBITAL SPACE STATION (10x human-scale!) skimming low lunar orbit around Moon A!
            // Glides peacefully across Moon A's camera-facing limb before impact; gets knocked into
            // a slow zero-G escape tumble by the shockwave!
            vec3 orb_u = normalize(vec3(-0.74, 0.36, -0.57));
            vec3 orb_v = normalize(cross(vec3(0.18, 0.88, 0.44), orb_u));
            float orb_r = 0.395;
            float orb_omega = 0.34;
            float orb_a0 = -0.35;

            // Shockwave reaches orbital altitude ~0.35s after Moon B impact
            const float T_SHOCK = 0.35;
            float tau_s = max(dt - T_SHOCK, 0.0) * (amt > 0.001 ? 1.0 : 0.0);

            vec3 st_center;
            vec3 st_rot;
            if (tau_s <= 0.0) {
                // Peaceful stable low lunar orbit, solar panels oriented cleanly toward Moon A
                float ang_o = orb_a0 + t_sim * orb_omega;
                vec3 radial = orb_u * cos(ang_o) + orb_v * sin(ang_o);
                st_center = pos_a + radial * orb_r;
                // Gentle prograde attitude aligned to orbital track
                st_rot = rot_y(rot_x(p, 0.32), -ang_o + 0.45);
            } else {
                // Perturbed at T_SHOCK: inherits orbital velocity + outward blast impulse, tumbles in zero-G!
                float ang_hit = orb_a0 + (IMPACT_T + T_SHOCK) * orb_omega;
                vec3 rad_hit = orb_u * cos(ang_hit) + orb_v * sin(ang_hit);
                vec3 tan_hit = (-orb_u * sin(ang_hit) + orb_v * cos(ang_hit));
                vec3 p_hit = (a_hit + v_a_post * T_SHOCK) + rad_hit * orb_r;
                vec3 v_orb = v_a_post + tan_hit * (orb_r * orb_omega);
                vec3 blast_dir = normalize(rad_hit * 0.65 - n_imp * 0.45 + vec3(0.0, 0.25, -0.25));
                vec3 v_escape = v_orb + blast_dir * 0.068;

                // Smooth Newtonian drift + slight lunar gravity curvature
                vec3 lin_s = p_hit + v_escape * tau_s;
                vec3 to_a = pos_a - lin_s;
                float r2 = dot(to_a, to_a) + 0.24;
                vec3 grav = to_a * (0.0075 / (r2 * sqrt(r2)));
                st_center = lin_s + 0.5 * grav * min(tau_s * tau_s, 20.0);

                // Dramatic slow zero-G tumble after shockwave hit
                vec3 base_att = rot_y(rot_x(p, 0.32), -ang_hit + 0.45);
                st_rot = rot_z(rot_y(rot_x(base_att, tau_s * 0.85), tau_s * 0.55), tau_s * 0.65);
            }

            // Exact voxel-grid boundary fade strictly from uniform `st_center` (never clips!)
            float exit_s = voxel_wall_fade(st_center, 0.012) * loop_in * loop_out;
            if (exit_s <= 0.001) {
                return vec3(0.0);
            }
            return st_center + st_rot * exit_s;
        } else {
            // 340 Power-Law Fragments obeying heavy Newtonian inertia + curved Moon-A tidal gravity!
            //   pid  2..7   : 6 giant Moon A crust slabs (slow, ponderous tumble!)
            //   pid  8..25  : 18 medium Moon A boulders
            //   pid 26..33  : 8 antipodal Moon A back-side spallation boulders
            //   pid 34..37  : 4 giant Moon B core slabs (slow, ponderous tumble!)
            //   pid 38..53  : 16 medium Moon B boulders
            //   pid 54..153 : 100 fine Moon A crater-curtain meteorites
            //   pid 154..341: 188 fine NASA tidal-ribbon meteorites
            if (amt <= 0.001 || t_rel <= 0.0) {
                return vec3(0.0);
            }
            float dt_c = t_rel - w;
            if (dt_c <= 0.0) {
                return vec3(0.0);
            }

            float fid = float(pid);
            float s_pop = smoothstep(0.0, 0.30, dt_c) * loop_out;
            if (s_pop <= 0.001) {
                return vec3(0.0);
            }

            // Mass-dependent angular momentum: huge continental slabs tumble very slowly (~0.6 rad/s),
            // tiny meteorite splinters spin faster (~2.5 rad/s) — huge visual mass/scale cue!
            bool is_giant = (pid < 8) || (pid >= 34 && pid <= 37);
            bool is_fine  = (pid >= 54);
            float spin_mul = is_giant ? 0.24 : (is_fine ? 0.95 : 0.48);

            float rx = (sin(fid * 12.9898) * 2.4 + 0.9) * spin_mul;
            float ry = (cos(fid * 78.233) * 2.8 - 0.8) * spin_mul;
            float rz = (sin(fid * 39.425 + 1.7) * 2.0) * spin_mul;
            vec3 rock = p * s_pop;
            rock = rot_x(rock, dt_c * rx + fid);
            rock = rot_y(rock, dt_c * ry + fid * 0.7);
            rock = rot_z(rock, dt_c * rz);

            vec3 vdir = (dot(m, m) > 1e-5) ? normalize(m) : n_imp;
            vec3 spawn_pos;
            if (pid >= 26 && pid <= 33) {
                // Antipodal spallation off the far back side of Moon A
                vec3 a_at_spall = a_hit + v_a_post * w;
                spawn_pos = a_at_spall - n_imp * 0.34 + vdir * 0.04;
            } else if (pid < 26 || (pid >= 54 && pid <= 153)) {
                // Moon A giant slabs, boulders & conical crater-curtain meteorites
                vec3 a_at_launch = a_hit + v_a_post * min(w, 1.4);
                spawn_pos = a_at_launch + n_imp * 0.31 + vdir * 0.085;
            } else {
                // Moon B core slabs, wake boulders & NASA spiral tidal plume!
                vec3 b_at_launch = b_hit + v_b_post * (w * 0.75);
                spawn_pos = mix(impact_pt, b_at_launch, 0.55) + vdir * 0.065;
            }

            // Pure Newtonian constant-velocity inertia + gentle planetary tidal gravity toward Moon A!
            vec3 lin_pos = spawn_pos + m * dt_c;
            vec3 to_a = pos_a - lin_pos;
            float r2 = dot(to_a, to_a) + 0.22;
            vec3 grav_accel = to_a * (0.0085 / (r2 * sqrt(r2)));
            vec3 pos_d = lin_pos + 0.5 * grav_accel * min(dt_c * dt_c, 22.0);

            // Exact rotation-aware voxel-grid wall fade: EVERY rock shrinks smoothly to zero BEFORE
            // a single voxel can ever touch any of the 6 chunk-volume walls (ZERO flat clipping!)
            float rock_r = is_giant ? 0.095 : (is_fine ? 0.025 : 0.052);
            float exit_s = voxel_wall_fade(pos_d, rock_r);
            if (exit_s <= 0.001) {
                return vec3(0.0);
            }
            return pos_d + rock * exit_s;
        }
    }

    if (amt <= 0.001) {
        return p;
    }

    if (pc.deform_mode == 0u) {
        // Mode 0: Trefoil Knot & Custom OBJ — helical twist + breathing radial ripple
        float twist = sin(t * 1.35) * 0.90 * amt * p.y;
        p = rot_y(p, twist);
        vec3 dir = (dot(m, m) > 1e-5)
            ? m
            : ((dot(p, p) > 1e-5) ? normalize(p) : vec3(0.0, 1.0, 0.0));
        float wave = sin(part * 12.5663706 - t * 3.2) * 0.14
                   + sin(t * 2.1 + p.y * 3.2) * 0.07;
        p += dir * (wave * amt);
    } else if (pc.deform_mode == 1u) {
        // Mode 1: Starfighter — variable-sweep delta wings (root fixed, outer wing sweeps smoothly)
        int pid = int(round(part));
        if (pid == 1 || pid == 2) {
            float side = (pid == 1) ? 1.0 : -1.0;
            float sweep = (0.5 - 0.5 * cos(t * 1.65)) * 0.42 * amt * side * w;
            float flex = sin(t * 2.6) * 0.18 * amt * side * w;
            vec3 rel = p - m;
            rel = rot_y(rel, sweep);
            rel = rot_z(rel, flex);
            p = m + rel;
        } else if (pid == 3) {
            // Engine nacelles & dorsal fin subtle thruster pulse
            float pulse = sin(t * 5.0) * 0.05 * amt;
            p.z -= pulse * w;
        }
    } else if (pc.deform_mode == 2u) {
        // Mode 2: Articulated Walking Mech — skeletal limb swing around joint pivots
        int pid = int(round(part));
        float phase = t * 3.6;
        float stride = sin(phase) * 0.52 * amt;
        float bounce = abs(cos(phase)) * 0.055 * amt;

        if (pid == 0) {
            // Torso / pelvis: subtle counter-twist + vertical stride bob
            p = rot_y(p, sin(phase) * 0.12 * amt);
            p.y += bounce;
        } else if (pid == 1) {
            // Head: smooth scanning turn + bob
            vec3 rel = p - m;
            rel = rot_y(rel, sin(t * 1.45) * 0.45 * amt);
            p = m + rel;
            p.y += bounce;
        } else if (pid == 2) {
            // Left leg swinging around left hip pivot
            vec3 rel = p - m;
            rel = rot_x(rel, stride);
            p = m + rel;
            p.y += bounce * 0.4;
        } else if (pid == 3) {
            // Right leg swinging around right hip pivot
            vec3 rel = p - m;
            rel = rot_x(rel, -stride);
            p = m + rel;
            p.y += bounce * 0.4;
        } else if (pid == 4) {
            // Left arm swinging opposite to left leg (rot_z < 0 flares arm outward -X)
            vec3 rel = p - m;
            rel = rot_x(rel, -stride * 0.85);
            rel = rot_z(rel, -0.09 * amt * (0.5 + 0.5 * sin(phase)));
            p = m + rel;
            p.y += bounce;
        } else if (pid == 5) {
            // Right arm swinging opposite to right leg (rot_z > 0 flares arm outward +X)
            vec3 rel = p - m;
            rel = rot_x(rel, stride * 0.85);
            rel = rot_z(rel, 0.09 * amt * (0.5 - 0.5 * sin(phase)));
            p = m + rel;
            p.y += bounce;
        }
    } else if (pc.deform_mode == 3u) {
        // Mode 3: Morphing Polyhedron — cycles smoothly between sphere, faceted cube,
        // stellated star-crystal, and organic twisted sculpture
        float cycle = fract(t * 0.14) * 3.0;
        vec3 ap = abs(p);
        float linf = max(ap.x, max(ap.y, ap.z));
        vec3 p_cube = (linf > 1e-5) ? (p / linf) * 0.78 : p;

        // Stellated star target stored in m
        vec3 p_star = m;

        // Organic fluted harmonic form
        float h = 1.0 + 0.32 * sin(p.x * 4.5 + t * 2.2) * cos(p.y * 4.5 - t * 1.7) * sin(p.z * 4.5 + t * 1.3);
        vec3 p_organic = p * h * 0.88;

        vec3 target;
        if (cycle < 1.0) {
            float k = smoothstep(0.0, 1.0, cycle);
            target = mix(p_cube, p_star, k);
        } else if (cycle < 2.0) {
            float k = smoothstep(0.0, 1.0, cycle - 1.0);
            target = mix(p_star, p_organic, k);
        } else {
            float k = smoothstep(0.0, 1.0, cycle - 2.0);
            target = mix(p_organic, p_cube, k);
        }

        p = mix(p, target, amt);
        p = rot_y(p, sin(t * 1.1) * 0.75 * amt * p.y);
    } else {
        // Mode 4: High-Poly Cratered Moon — subtle seismic wave + crater relief breathing
        // (`part` stores signed crater relief, `m` stores unit sphere outward normal)
        float seismic = sin(p.y * 9.0 - t * 2.6) * 0.018
                      + cos((p.x + p.z) * 6.0 + t * 1.7) * 0.012;
        float relief_pulse = part * (0.28 * sin(t * 1.25));
        p += m * ((seismic + relief_pulse) * amt);
    }

    return p;
}

// Bitwise-consistent canonical edge test for CCW triangle edge a -> b.
// Guarantees zero double-hits and zero misses on every shared edge & vertex.
bool edge_inside_ccw(vec2 a, vec2 b, vec2 p, out float e_val) {
    bool canonical = (a.y < b.y) || (a.y == b.y && a.x < b.x);
    vec2 lo = canonical ? a : b;
    vec2 hi = canonical ? b : a;
    float c = (hi.x - lo.x) * (p.y - lo.y) - (hi.y - lo.y) * (p.x - lo.x);
    e_val = canonical ? c : -c;
    return (e_val > 0.0) || (e_val == 0.0 && canonical);
}

void set_voxel_bit(int wx, int wy, int wz, uint yz) {
    if (wx < 0 || wy < 0 || wz < 0) return;
    if (wx >= int(pc.size_x * 32u) || wy >= int(pc.size_y * 32u) || wz >= int(pc.size_z * 32u)) return;

    uint cx = uint(wx) >> 5u;
    uint cy = uint(wy) >> 5u;
    uint cz = uint(wz) >> 5u;
    uint lx = uint(wx) & 31u;
    uint ly = uint(wy) & 31u;
    uint lz = uint(wz) & 31u;
    uint chunk_idx = cx * yz + cy * pc.size_z + cz;
    atomicOr(all_chunks[chunk_idx * 1024u + lx + lz * 32u], 1u << ly);
}

void voxelize_solid_xor(vec3 v0, vec3 v1, vec3 v2, uint lid) {
    vec2 p0 = v0.xz;
    vec2 p1 = v1.xz;
    vec2 p2 = v2.xz;
    float y0 = v0.y;
    float y1 = v1.y;
    float y2 = v2.y;

    float area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if (abs(area) < 1e-7) {
        return;
    }

    // Ensure CCW winding in XZ so area > 0
    if (area < 0.0) {
        vec2 tp = p1; p1 = p2; p2 = tp;
        float ty = y1; y1 = y2; y2 = ty;
        area = -area;
    }

    int max_wx = int(pc.size_x * 32u) - 1;
    int max_wz = int(pc.size_z * 32u) - 1;

    int min_x = max(0, int(floor(min(p0.x, min(p1.x, p2.x)))));
    int max_x = min(max_wx, int(ceil(max(p0.x, max(p1.x, p2.x)))));
    int min_z = max(0, int(floor(min(p0.y, min(p1.y, p2.y)))));
    int max_z = min(max_wz, int(ceil(max(p0.y, max(p1.y, p2.y)))));

    if (min_x > max_x || min_z > max_z) {
        return;
    }

    uint bw = uint(max_x - min_x + 1);
    uint bh = uint(max_z - min_z + 1);
    uint total_px = bw * bh;
    float inv_area = 1.0 / area;
    uint yz = pc.size_y * pc.size_z;
    int world_h = int(pc.size_y * 32u);

    for (uint idx = lid; idx < total_px; idx += 64u) {
        int wx = min_x + int(idx % bw);
        int wz = min_z + int(idx / bw);
        vec2 p = vec2(float(wx) + 0.5, float(wz) + 0.5);

        float e0, e1, e2;
        if (edge_inside_ccw(p0, p1, p, e0) &&
            edge_inside_ccw(p1, p2, p, e1) &&
            edge_inside_ccw(p2, p0, p, e2)) {
            float y_hit = (e1 * y0 + e2 * y1 + e0 * y2) * inv_area;
            int y_start = clamp(int(floor(y_hit + 0.5)), 0, world_h);

            uint cx = uint(wx) >> 5u;
            uint cz = uint(wz) >> 5u;
            uint lx = uint(wx) & 31u;
            uint lz = uint(wz) & 31u;
            uint col_off = lx + lz * 32u;
            uint cx_base = cx * yz + cz;

            for (uint cy = uint(y_start) >> 5u; cy < pc.size_y; cy++) {
                int y_lo = int(cy * 32u);
                uint mask = (y_start <= y_lo)
                    ? 0xFFFFFFFFu
                    : (0xFFFFFFFFu << uint(y_start - y_lo));
                uint chunk_idx = cx_base + cy * pc.size_z;
                atomicXor(all_chunks[chunk_idx * 1024u + col_off], mask);
            }
        }
    }
}

void voxelize_surface_shell(vec3 v0, vec3 v1, vec3 v2, uint lid) {
    vec3 n = cross(v1 - v0, v2 - v0);
    vec3 an = abs(n);
    float max_n = max(an.x, max(an.y, an.z));
    if (max_n < 1e-6) {
        return;
    }

    // Choose dominant projection axis so the projected 2D triangle has maximal area
    uint dom;
    if (an.y >= an.x && an.y >= an.z) {
        dom = 1u; // project to XZ, depth = Y
    } else if (an.x >= an.z) {
        dom = 0u; // project to YZ, depth = X
    } else {
        dom = 2u; // project to XY, depth = Z
    }

    vec2 p0, p1, p2;
    float d0, d1, d2;
    int lim_u, lim_v, lim_w;
    if (dom == 1u) {
        p0 = v0.xz; p1 = v1.xz; p2 = v2.xz;
        d0 = v0.y;  d1 = v1.y;  d2 = v2.y;
        lim_u = int(pc.size_x * 32u) - 1;
        lim_v = int(pc.size_z * 32u) - 1;
        lim_w = int(pc.size_y * 32u) - 1;
    } else if (dom == 0u) {
        p0 = v0.yz; p1 = v1.yz; p2 = v2.yz;
        d0 = v0.x;  d1 = v1.x;  d2 = v2.x;
        lim_u = int(pc.size_y * 32u) - 1;
        lim_v = int(pc.size_z * 32u) - 1;
        lim_w = int(pc.size_x * 32u) - 1;
    } else {
        p0 = v0.xy; p1 = v1.xy; p2 = v2.xy;
        d0 = v0.z;  d1 = v1.z;  d2 = v2.z;
        lim_u = int(pc.size_x * 32u) - 1;
        lim_v = int(pc.size_y * 32u) - 1;
        lim_w = int(pc.size_z * 32u) - 1;
    }

    float area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if (abs(area) < 1e-7) {
        return;
    }
    if (area < 0.0) {
        vec2 tp = p1; p1 = p2; p2 = tp;
        float td = d1; d1 = d2; d2 = td;
        area = -area;
    }

    int min_u = max(0, int(floor(min(p0.x, min(p1.x, p2.x)))));
    int max_u = min(lim_u, int(floor(max(p0.x, max(p1.x, p2.x)))));
    int min_v = max(0, int(floor(min(p0.y, min(p1.y, p2.y)))));
    int max_v = min(lim_v, int(floor(max(p0.y, max(p1.y, p2.y)))));
    if (min_u > max_u || min_v > max_v) {
        return;
    }

    // Inward 2D edge normals for conservative pixel-square intersection test
    vec2 n0 = vec2(-(p1.y - p0.y), p1.x - p0.x);
    vec2 n1 = vec2(-(p2.y - p1.y), p2.x - p1.x);
    vec2 n2 = vec2(-(p0.y - p2.y), p0.x - p2.x);
    vec2 c0 = vec2(n0.x > 0.0 ? 1.0 : 0.0, n0.y > 0.0 ? 1.0 : 0.0);
    vec2 c1 = vec2(n1.x > 0.0 ? 1.0 : 0.0, n1.y > 0.0 ? 1.0 : 0.0);
    vec2 c2 = vec2(n2.x > 0.0 ? 1.0 : 0.0, n2.y > 0.0 ? 1.0 : 0.0);

    float inv_area = 1.0 / area;
    float d_min_tri = min(d0, min(d1, d2));
    float d_max_tri = max(d0, max(d1, d2));
    uint bw = uint(max_u - min_u + 1);
    uint bh = uint(max_v - min_v + 1);
    uint total_px = bw * bh;
    uint yz = pc.size_y * pc.size_z;

    for (uint idx = lid; idx < total_px; idx += 64u) {
        int u = min_u + int(idx % bw);
        int v = min_v + int(idx / bw);
        vec2 uv = vec2(float(u), float(v));

        // Conservative 2D box-triangle overlap
        if (dot(n0, uv + c0 - p0) >= 0.0 &&
            dot(n1, uv + c1 - p1) >= 0.0 &&
            dot(n2, uv + c2 - p2) >= 0.0) {
            vec2 center = uv + vec2(0.5);
            float e0 = (p1.x - p0.x) * (center.y - p0.y) - (p1.y - p0.y) * (center.x - p0.x);
            float e1 = (p2.x - p1.x) * (center.y - p1.y) - (p2.y - p1.y) * (center.x - p1.x);
            float e2 = (p0.x - p2.x) * (center.y - p2.y) - (p0.y - p2.y) * (center.x - p2.x);
            float d = clamp((e1 * d0 + e2 * d1 + e0 * d2) * inv_area, d_min_tri, d_max_tri);
            int w = clamp(int(floor(d)), 0, lim_w);

            if (dom == 1u) {
                set_voxel_bit(u, w, v, yz);
            } else if (dom == 0u) {
                set_voxel_bit(w, u, v, yz);
            } else {
                set_voxel_bit(u, v, w, yz);
            }
        }
    }
}

void main() {
    uint tri_idx = gl_WorkGroupID.x + gl_WorkGroupID.y * 65535u;
    if (tri_idx >= pc.tri_count) {
        return;
    }
    uint lid = gl_LocalInvocationID.x;
    uvec3 tri = triangles[tri_idx].xyz;

    vec3 m0 = deform_vertex(vertices[tri.x]);
    vec3 m1 = deform_vertex(vertices[tri.y]);
    vec3 m2 = deform_vertex(vertices[tri.z]);

    vec3 v0 = (pc.model_to_voxel * vec4(m0, 1.0)).xyz;
    vec3 v1 = (pc.model_to_voxel * vec4(m1, 1.0)).xyz;
    vec3 v2 = (pc.model_to_voxel * vec4(m2, 1.0)).xyz;

    if (pc.solid_mode != 0u) {
        voxelize_solid_xor(v0, v1, v2, lid);
    } else {
        voxelize_surface_shell(v0, v1, v2, lid);
    }
}
