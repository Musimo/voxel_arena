
vec3 g_deform_body_center = vec3(0.0);
float g_deform_body_radius = 0.055;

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

// Minimal-arc rotation carrying unit vector `n_from` -> `n_to`
vec3 align_vec(vec3 v, vec3 n_from, vec3 n_to) {
    float c = dot(n_from, n_to);
    if (c > 0.9995) return v;
    if (c < -0.9995) {
        vec3 perp = abs(n_from.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        return rot_axis(v, normalize(cross(n_from, perp)), 3.14159265);
    }
    return rot_axis(v, normalize(cross(n_from, n_to)), acos(clamp(c, -1.0, 1.0)));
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
// touch any of the 6 chunk-volume walls РІР‚вЂќ eliminating ALL flat boundary clipping at any scale!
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

    if (pc.deform_mode == 6u) {
        // Mode 6: INTERACTIVE TWO-MOON SANDBOX РІР‚вЂќ CUMULATIVE MULTI-IMPACT DESTRUCTION!
        // Up to 8 real player-triggered collisions stack permanently on both moons (craters,
        // 3D fissures, detached tectonic plates, Moon B scars NEVER roll back until Reset `R`!).
        int pid = int(round(part));
        vec3 pos_a = sb.pos_a_spin.xyz;
        float spin_a = sb.pos_a_spin.w;
        vec3 pos_b = sb.pos_b_spin.xyz;
        float spin_b = sb.pos_b_spin.w;
        float dt = sb.vel_a_dt.w; // latest impact dt (< 0.0 before 1st hit)
        float energy = clamp(sb.vel_b_energy.w, 0.45, 1.75);
        float e_geom = clamp(energy, 0.55, 1.35);
        vec3 n_imp = normalize(sb.impact_n_tilt.xyz + vec3(1e-6, 0.0, 0.0));
        float rot_a_z = sb.impact_n_tilt.w;
        float s_b = sb.imp_loc_a_sb.w;
        float t_tot = sb.imp_loc_b_time.w;
        int n_hits = clamp(int(round(sb.hit_pos_a.w)), 0, 8);
        float plate1_tau = sb.hit_pos_b.w;
        float plate2_tau = sb.hit_pt_pad.w;

        if (pid == 0) {
            vec3 p_loc = p;
            if (n_hits > 0 && amt > 0.001) {
                float r_cur = length(p_loc);
                int plate_id;
                float edge_gap;
                tectonic_voronoi(m, plate_id, edge_gap);

                // Accumulate permanent craters, rims, radial fractures, seismic waves & crack opening across ALL hits!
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

                    // Permanent cumulative crater excavation & mountain rim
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

                    // Seismic wave from each recent impact (naturally damps out with `h_age`)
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

                    // Accumulate radial-shatter faults & Voronoi crack opening monotonically!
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

                // Carve permanent deep angular 3D Voronoi + radial fractures!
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

                // Permanent exposed magma basins once Hero Plates #1 / #2 have detached (latched on CPU!)
                bool plate1_gone = (plate_id == 1) && (plate1_tau >= 0.0);
                bool plate2_gone = (plate_id == 2) && (plate2_tau >= 0.0);
                if (plate1_gone || plate2_gone) {
                    float wall_t = smoothstep(0.004, 0.024, edge_gap);
                    float mantle_rough = tri_wave(m * 7.5 + vec3(0.31, 0.73, 0.19)).x * 0.007;
                    float r_mantle = 0.254 + mantle_rough;
                    r_cur = mix(r_cur, min(r_cur, r_mantle), wall_t);
                }

                // Safe positive core floor keeps Moon A 100% solid & star-shaped even after 8 massive hits!
                p_loc = m * max(r_cur, 0.145);
            }

            vec3 p_rot = rot_z(rot_y(p_loc, spin_a), rot_a_z);
            float edge_s = voxel_wall_fade(pos_a, 0.36);
            if (edge_s <= 0.001) return vec3(0.0);
            return pos_a + p_rot * edge_s;
        } else if (pid == 1) {
            vec3 p_loc = p;
            if (n_hits > 0 && amt > 0.001) {
                float r_cur = length(p_loc);
                int b_plate;
                float b_gap;
                tectonic_voronoi(rot_y(m, 1.35), b_plate, b_gap);

                float max_front_mask = 0.0;
                float max_b_open = 0.0;
                float min_s_ang = 3.14159265;

                // Accumulate permanent sheared impact craters across ALL hits on Moon B!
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
                        // Scale down repeat hits gently so Moon B accumulates distinct deep craters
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
                p_loc = m * max(r_cur, 0.074);
            }

            vec3 p_rot = rot_y(rot_x(p_loc, spin_b * 0.7), -spin_b);
            float exit_s = voxel_wall_fade(pos_b, 0.22 * s_b);
            if (exit_s <= 0.001 || s_b <= 0.001) return vec3(0.0);
            return pos_b + p_rot * (s_b * exit_s);
        } else if (pid == 342 || pid == 343) {
            // Latched permanent continental delamination (never snaps back on Hit #2!)
            float tau = (pid == 342) ? plate1_tau : plate2_tau;
            if (amt <= 0.001 || tau < 0.0) {
                return vec3(0.0);
            }
            vec3 plate_c = normalize(m);
            vec3 ref_up = (pid == 342) ? vec3(0.25, 1.0, 0.15) : vec3(-0.35, -1.0, 0.20);
            vec3 hinge_axis = normalize(cross(plate_c, ref_up));
            vec3 hinge_tan = normalize(cross(hinge_axis, plate_c));
            vec3 hinge_pivot = plate_c * 0.31 + hinge_tan * 0.14;

            float tilt_ang = (1.0 - exp(-tau * 0.34)) * 0.62 + tau * 0.042;
            float radial_lift = 0.008 + tau * 0.036 + 0.0016 * min(tau * tau, 45.0);
            vec3 lat_drift = hinge_tan * (-tau * 0.016);

            vec3 p_peeled = hinge_pivot + rot_axis(p - hinge_pivot, hinge_axis, tilt_ang);
            p_peeled += plate_c * radial_lift + lat_drift;

            vec3 p_rot = rot_z(rot_y(p_peeled, spin_a), rot_a_z);
            vec3 pos_world = pos_a + p_rot;
            vec3 plate_center_w = pos_a + rot_z(rot_y(plate_c * (0.32 + radial_lift) + lat_drift, spin_a), rot_a_z);
            float exit_s = voxel_wall_fade(plate_center_w, 0.22);
            if (exit_s <= 0.001) return vec3(0.0);
            return plate_center_w + (pos_world - plate_center_w) * exit_s;
        } else if (pid == 344) {
            // Tiny orbital station follows Moon A until first shockwave knocks it loose permanently!
            vec3 orb_u = normalize(vec3(-0.74, 0.36, -0.57));
            vec3 orb_v = normalize(cross(vec3(0.18, 0.88, 0.44), orb_u));
            float orb_r = 0.395;
            float orb_omega = 0.34;
            float orb_a0 = -0.35;
            float tau_s = (amt > 0.001) ? sb.station_hit.w : -1.0;

            vec3 st_center;
            vec3 st_rot;
            if (tau_s < 0.0) {
                float ang_o = orb_a0 + t_tot * orb_omega;
                vec3 radial = orb_u * cos(ang_o) + orb_v * sin(ang_o);
                st_center = pos_a + radial * orb_r;
                st_rot = rot_y(rot_x(p, 0.32), -ang_o + 0.45);
            } else {
                float t_hit = sb.station_vel.w;
                float ang_hit = orb_a0 + t_hit * orb_omega;
                vec3 rad_hit = orb_u * cos(ang_hit) + orb_v * sin(ang_hit);
                vec3 tan_hit = -orb_u * sin(ang_hit) + orb_v * cos(ang_hit);
                vec3 p_hit = sb.station_hit.xyz + rad_hit * orb_r;
                vec3 v_orb = sb.station_vel.xyz + tan_hit * (orb_r * orb_omega);
                vec3 st_n = normalize(sb.station_nimp.xyz + vec3(1e-6, 0.0, 0.0));
                vec3 blast_dir = normalize(rad_hit * 0.65 - st_n * 0.45 + vec3(0.0, 0.25, -0.25));
                vec3 v_escape = v_orb + blast_dir * (0.068 * clamp(sb.station_nimp.w, 0.55, 1.35));
                st_center = p_hit + v_escape * tau_s;
                vec3 base_att = rot_y(rot_x(p, 0.32), -ang_hit + 0.45);
                st_rot = rot_z(rot_y(rot_x(base_att, tau_s * 0.85), tau_s * 0.55), tau_s * 0.65);
            }

            g_deform_body_center = st_center;
            g_deform_body_radius = 0.014;
            float exit_s = voxel_wall_fade(st_center, 0.012);
            if (exit_s <= 0.001) return vec3(0.0);
            return st_center + st_rot * exit_s;
        } else {
            // 4 INDEPENDENT SIMULTANEOUS DEBRIS BURST CLOUDS (85 power-law rocks per burst!):
            //   - Old debris clouds KEEP FLYING undisturbed across space when new impacts occur!
            //   - New rocks spawn DIRECTLY OFF the newly fractured crust surface of Moon A (`r_crust_a`)
            //     and Moon B's contact face, scaled by `fresh_crust` (zero spawning out of empty air!).
            if (amt <= 0.001) return vec3(0.0);
            int slot = (pid - 2) & 3;
            float b_age = sb.burst_pos_a[slot].w;
            if (b_age <= 0.0) return vec3(0.0);

            float b_energy = clamp(sb.burst_vel_a[slot].w, 0.45, 1.75);
            float fresh_crust = sb.burst_nimp[slot].w;
            float fid = float(pid);
            // Proportionally cull extra rocks if hitting an already-hollowed crater pit
            if (fract(fid * 0.6180339) > fresh_crust) {
                return vec3(0.0);
            }

            float dt_c = b_age - w * 0.75;
            if (dt_c <= 0.0) return vec3(0.0);

            float s_pop = smoothstep(0.0, 0.24, dt_c);
            if (s_pop <= 0.001) return vec3(0.0);

            bool is_giant = (pid < 8) || (pid >= 34 && pid <= 37);
            bool is_fine  = (pid >= 54);
            bool from_moon_a = (pid < 34) || (pid >= 54 && pid <= 153);
            float b_scale_b = sb.burst_vel_b[slot].w;
            float size_mul = from_moon_a ? mix(0.65, 1.0, fresh_crust) : clamp(b_scale_b, 0.55, 1.0);
            float spin_mul = is_giant ? 0.24 : (is_fine ? 0.95 : 0.48);

            float rx = (sin(fid * 12.9898) * 2.4 + 0.9) * spin_mul;
            float ry = (cos(fid * 78.233) * 2.8 - 0.8) * spin_mul;
            float rz = (sin(fid * 39.425 + 1.7) * 2.0) * spin_mul;
            vec3 rock = p * (s_pop * size_mul);
            rock = rot_x(rock, dt_c * rx + fid);
            rock = rot_y(rock, dt_c * ry + fid * 0.7);
            rock = rot_z(rock, dt_c * rz);

            // Re-orient pre-built ejecta cone from ref normal -> THIS burst's exact impact normal!
            vec3 b_nimp = normalize(sb.burst_nimp[slot].xyz + vec3(1e-6, 0.0, 0.0));
            vec3 n_ref = normalize(vec3(0.76, 0.62, 0.18));
            vec3 live_vel = align_vec(m, n_ref, b_nimp) * b_energy;
            vec3 vdir = (dot(live_vel, live_vel) > 1e-5) ? normalize(live_vel) : b_nimp;

            // Tangent ring offset along the freshly breaking crater wall of Moon A / Moon B
            vec3 tang_raw = vdir - b_nimp * dot(vdir, b_nimp);
            vec3 tang_v = (dot(tang_raw, tang_raw) > 1e-5)
                ? normalize(tang_raw)
                : normalize(cross(b_nimp, abs(b_nimp.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
            float rim_spread = mix(0.03, 0.17, fract(fid * 0.371)) * clamp(b_energy, 0.6, 1.25);

            vec3 b_pos_a = sb.burst_pos_a[slot].xyz;
            vec3 b_vel_a = sb.burst_vel_a[slot].xyz;
            vec3 b_pos_b = sb.burst_pos_b[slot].xyz;
            vec3 b_vel_b = sb.burst_vel_b[slot].xyz;
            float r_crust_a = sb.burst_pos_b[slot].w;

            vec3 spawn_pos;
            if (pid >= 26 && pid <= 33) {
                // Antipodal spallation detaching directly off Moon A's far crust
                spawn_pos = b_pos_a + b_vel_a * min(w * 0.75, 1.2) - b_nimp * 0.32 + tang_v * 0.05;
            } else if (from_moon_a) {
                // Spawn DIRECTLY ON the newly fractured crater crust wall of Moon A (never out of thin air!)
                float r_shell = max(r_crust_a - 0.025, 0.14);
                vec3 surf_dir = normalize(b_nimp * r_shell + tang_v * rim_spread);
                spawn_pos = b_pos_a + b_vel_a * min(w * 0.75, 0.85) + surf_dir * r_shell;
            } else {
                // Spawn DIRECTLY ON Moon B's fractured contact surface (never floating in empty space!)
                float r_b_shell = 0.175 * b_scale_b;
                vec3 surf_b = normalize(-b_nimp * r_b_shell + tang_v * (rim_spread * 0.55));
                spawn_pos = b_pos_b + b_vel_b * min(w * 0.55, 0.65) + surf_b * r_b_shell;
            }

            vec3 lin_pos = spawn_pos + live_vel * dt_c;
            vec3 to_a = pos_a - lin_pos;
            float r2 = dot(to_a, to_a) + 0.22;
            vec3 grav_accel = to_a * (0.0085 / (r2 * sqrt(r2)));
            vec3 pos_d = lin_pos + 0.5 * grav_accel * min(dt_c * dt_c, 22.0);
            float rock_r = is_giant ? 0.095 : (is_fine ? 0.025 : 0.052);
            g_deform_body_center = pos_d;
            g_deform_body_radius = rock_r;
            float exit_s = voxel_wall_fade(pos_d, rock_r);
            if (exit_s <= 0.001) return vec3(0.0);
            return pos_d + rock * exit_s;
        }
    }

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
            // monumental fractured continental slabs, and peel slowly off into space РІР‚вЂќ exposing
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
            g_deform_body_center = st_center;
            g_deform_body_radius = 0.014;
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
            // tiny meteorite splinters spin faster (~2.5 rad/s) РІР‚вЂќ huge visual mass/scale cue!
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
            g_deform_body_center = pos_d;
            g_deform_body_radius = rock_r;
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
        // Mode 0: Custom OBJ — gentle helical twist + breathing radial ripple
        float twist = sin(t * 1.35) * 0.90 * amt * p.y;
        p = rot_y(p, twist);
        vec3 dir = (dot(m, m) > 1e-5)
            ? m
            : ((dot(p, p) > 1e-5) ? normalize(p) : vec3(0.0, 1.0, 0.0));
        float wave = sin(part * 12.5663706 - t * 3.2) * 0.14
                   + sin(t * 2.1 + p.y * 3.2) * 0.07;
        p += dir * (wave * amt);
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
