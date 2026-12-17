#version 450
#extension GL_GOOGLE_include_directive : enable
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable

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

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

shared vec3 sh_tri_v[3];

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

layout(std140, set = 0, binding = 3) uniform SandboxData {
    vec4 pos_a_spin;       // xyz = pos_a, w = spin_a
    vec4 pos_b_spin;       // xyz = pos_b, w = spin_b
    vec4 vel_a_dt;         // xyz = latest vel_a_at_hit, w = latest dt_impact (<0 before 1st hit)
    vec4 vel_b_energy;     // xyz = latest vel_b_at_hit, w = latest impact_energy
    vec4 impact_n_tilt;    // xyz = latest n_imp, w = rot_a_z
    vec4 imp_loc_a_sb;     // xyz = latest imp_loc on Moon A, w = scale_b
    vec4 imp_loc_b_time;   // xyz = latest shear_loc on Moon B, w = total_time
    vec4 t_graz_a;         // xyz = latest grazing tangent on Moon A, w = first_impact_age
    vec4 hit_pos_a;        // xyz = latest pos_a at hit, w = impact_count (0..8)
    vec4 hit_pos_b;        // xyz = latest pos_b at hit, w = plate1_tau (<0 if attached)
    vec4 hit_pt_pad;       // xyz = latest impact_pt at hit, w = plate2_tau (<0 if attached)
    vec4 station_hit;      // xyz = station_hit_pos_a, w = station_tau (<0 if still orbiting)
    vec4 station_vel;      // xyz = station_hit_vel_a, w = station_hit_time
    vec4 station_nimp;     // xyz = station_hit_n_imp, w = station_hit_energy
    vec4 imp_a_hist[8];    // xyz = imp_loc_a[i], w = energy[i]
    vec4 imp_b_hist[8];    // xyz = imp_loc_b[i], w = age[i]
    vec4 t_graz_hist[8];   // xyz = t_graz_a[i]
    vec4 burst_pos_a[4];   // xyz = pos_a at burst[s], w = age (<0 inactive)
    vec4 burst_vel_a[4];   // xyz = vel_a_post[s],     w = energy[s]
    vec4 burst_nimp[4];    // xyz = n_imp[s],          w = fresh_crust_frac[s]
    vec4 burst_pos_b[4];   // xyz = pos_b at burst[s], w = r_crust_a[s]
    vec4 burst_vel_b[4];   // xyz = vel_b_post[s],     w = scale_b_at_hit[s]
} sb;

// Sparse virtual-chunk page table & pool metadata (used ONLY when pc.sparse_mode != 0u!)
layout(std430, set = 0, binding = 4) coherent buffer SparsePageTable {
    uint page_table[];
};
layout(std430, set = 0, binding = 5) writeonly buffer SparsePoolCoords {
    uvec4 pool_coords[];
};
layout(std430, set = 0, binding = 6) writeonly buffer SparseChunkPositions {
    vec4 chunk_positions[];
};
layout(std430, set = 0, binding = 7) buffer SparseXzSeen {
    uint xz_seen[];
};
layout(std430, set = 0, binding = 8) writeonly buffer SparseActiveXzList {
    uint active_xz_list[];
};
layout(std430, set = 0, binding = 9) buffer SparseCounters {
    // [0]=alloc_count, [1]=active_xz_count, [9]=pool_overflow
    uint counters[];
};

layout(push_constant) uniform PushConstants {
    mat4 model_to_voxel; // 64 bytes: transforms deformed model-space vertex -> voxel coords
    uint size_x;
    uint size_y;
    uint size_z;
    uint tri_count;
    uint solid_mode;     // 1 = watertight solid XOR, 0 = conservative surface shell OR
    uint deform_mode;    // 0..6
    float time;
    float deform_amount; // 0.0 = rigid motion only, 1.0 = full deformation
    uint sparse_mode;    // 0 = dense WorldPipeline, 1 = SparseVoxelPipeline (O(1) page table + 1-XOR!)
    uint max_pool_slots; // pool capacity when sparse_mode != 0u
} pc;
#include "model_deform.glsl"

// Exact 64-bit signed integer 2D cross product: (ax * by - ay * bx) using GLSL 450 `imulExtended`.
// Zero float32 rounding, zero NVIDIA FFMA residual вЂ” mathematically watertight by Simulation of Simplicity!
void cross64(int ax, int ay, int bx, int by, out int dh, out uint dl) {
    int h1, l1_s, h2, l2_s;
    imulExtended(ax, by, h1, l1_s);
    imulExtended(ay, bx, h2, l2_s);
    uint l1 = uint(l1_s);
    uint l2 = uint(l2_s);
    uint borrow = (l1 < l2) ? 1u : 0u;
    dl = l1 - l2;
    dh = h1 - h2 - int(borrow);
}

// Bitwise-exact 64-bit integer canonical edge test for CCW triangle edge a -> b (24.8 subpixel grid).
// Exact Simulation of Simplicity: equivalent to testing perturbed ray (p.x - eps1, p.y + eps2),
// guaranteeing ZERO double-hits and ZERO misses on EVERY shared edge, shared vertex & silhouette!
bool edge_inside_ccw_i64(ivec2 a, ivec2 b, ivec2 p, out float e_val) {
    bool canonical = (a.y < b.y) || (a.y == b.y && a.x < b.x);
    ivec2 lo = canonical ? a : b;
    ivec2 hi = canonical ? b : a;
    int ch;
    uint cl;
    cross64(hi.x - lo.x, hi.y - lo.y, p.x - lo.x, p.y - lo.y, ch, cl);
    if (canonical) {
        if (ch < 0) {
            e_val = 0.0;
            return false;
        }
        e_val = float(ch) * 4294967296.0 + float(cl);
        return true; // ch > 0 or (ch == 0 && cl >= 0)
    } else {
        // Need -c > 0, i.e. c < 0 (strictly negative ch < 0)
        if (ch >= 0) {
            e_val = 0.0;
            return false;
        }
        uint nl = (~cl) + 1u;
        int nh = (~ch) + ((nl == 0u) ? 1 : 0);
        e_val = float(nh) * 4294967296.0 + float(nl);
        return true;
    }
}

uint sparse_get_or_alloc_slot(uint chunk_idx, uint cx, uint cy, uint cz) {
    uint slot = page_table[chunk_idx];
    if (slot < pc.max_pool_slots) {
        return slot;
    }
    if (slot == 0xFFFFFFFCu) {
        return 0xFFFFFFFFu;
    }
    bool done = false;
    while (!done) {
        uint target = subgroupBroadcastFirst(chunk_idx);
        if (chunk_idx == target) {
            uint elected_slot = 0xFFFFFFFFu;
            if (subgroupElect()) {
                // Exclusive lock-claim (0xFFFFFFFDu) with INSTANT release (1 atomicAdd + 1 atomicExchange)!
                uint cur = atomicCompSwap(page_table[target], 0xFFFFFFFFu, 0xFFFFFFFDu);
                if (cur == 0xFFFFFFFFu) {
                    if (atomicOr(counters[0], 0u) >= pc.max_pool_slots) {
                        counters[9] = 1u;
                        atomicExchange(page_table[target], 0xFFFFFFFCu);
                    } else {
                        uint cand = atomicAdd(counters[0], 1u);
                        if (cand < pc.max_pool_slots) {
                            // Release lock IMMEDIATELY so waiting warps unblock in ~2 cycles!
                            atomicExchange(page_table[target], cand);
                            pool_coords[cand] = uvec4(cx, cy, cz, 1u);
                            chunk_positions[cand] = vec4(float(cx * 32u), float(cy * 32u), float(cz * 32u), 0.0);
                            // Record active XZ column & exact [min_cy, max_cy] bounds ONCE per chunk!
                            uint xz_idx = cx * pc.size_z + cz;
                            uint prev_min = atomicMin(xz_seen[xz_idx * 2u], cy);
                            atomicMax(xz_seen[xz_idx * 2u + 1u], cy);
                            if (prev_min == 0xFFFFFFFFu) {
                                uint pos = atomicAdd(counters[1], 1u);
                                if (pos < pc.size_x * pc.size_z) {
                                    active_xz_list[pos] = xz_idx;
                                }
                            }
                            elected_slot = cand;
                        } else {
                            counters[9] = 1u;
                            atomicExchange(page_table[target], 0xFFFFFFFCu);
                        }
                    }
                } else {
                    // Coherent read-only wait (zero RMW L2 cache-line invalidation traffic!)
                    while (cur == 0xFFFFFFFDu) {
                        cur = page_table[target];
                    }
                    elected_slot = (cur < pc.max_pool_slots) ? cur : 0xFFFFFFFFu;
                }
            }
            // Reconverges all active lanes for `target` and broadcasts exact winning slot in registers!
            slot = subgroupBroadcastFirst(elected_slot);
            done = true;
        }
    }
    return slot;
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
    if (pc.sparse_mode != 0u) {
        uint slot = sparse_get_or_alloc_slot(chunk_idx, cx, cy, cz);
        if (slot < pc.max_pool_slots) {
            atomicOr(all_chunks[slot * 1024u + lx + lz * 32u], 1u << ly);
        }
    } else {
        atomicOr(all_chunks[chunk_idx * 1024u + lx + lz * 32u], 1u << ly);
    }
}

void voxelize_solid_xor(vec3 v0, vec3 v1, vec3 v2, uint lid) {
    // Snap vertex XZ to 24.8 fixed-point subpixel integers (1/256 voxel precision) so EVERY shared
    // vertex & edge has bitwise-identical integer coordinates and exact 64-bit integer winding/edge tests!
    ivec2 p0 = ivec2(round(v0.xz * 256.0));
    ivec2 p1 = ivec2(round(v1.xz * 256.0));
    ivec2 p2 = ivec2(round(v2.xz * 256.0));
    float y0 = v0.y;
    float y1 = v1.y;
    float y2 = v2.y;

    int ah;
    uint al;
    cross64(p1.x - p0.x, p1.y - p0.y, p2.x - p0.x, p2.y - p0.y, ah, al);
    if (ah == 0 && al == 0u) {
        return;
    }

    // Ensure CCW winding in XZ so exact 64-bit signed area > 0
    if (ah < 0) {
        ivec2 tp = p1; p1 = p2; p2 = tp;
        float ty = y1; y1 = y2; y2 = ty;
    }

    int max_wx = int(pc.size_x * 32u) - 1;
    int max_wz = int(pc.size_z * 32u) - 1;

    int min_xi = min(p0.x, min(p1.x, p2.x));
    int max_xi = max(p0.x, max(p1.x, p2.x));
    int min_zi = min(p0.y, min(p1.y, p2.y));
    int max_zi = max(p0.y, max(p1.y, p2.y));

    int min_x = max(0, (min_xi + 127) >> 8);
    int max_x = min(max_wx, (max_xi - 128) >> 8);
    int min_z = max(0, (min_zi + 127) >> 8);
    int max_z = min(max_wz, (max_zi - 128) >> 8);

    if (min_x > max_x || min_z > max_z) {
        return;
    }

    uint bw = uint(max_x - min_x + 1);
    uint bh = uint(max_z - min_z + 1);
    uint total_px = bw * bh;
    uint yz = pc.size_y * pc.size_z;
    int world_h = int(pc.size_y * 32u);
    float y_min_tri = min(y0, min(y1, y2));
    float y_max_tri = max(y0, max(y1, y2));

    // Precompute canonical edge orientations & deltas ONCE per triangle!
    bool c0 = (p0.y < p1.y) || (p0.y == p1.y && p0.x < p1.x);
    ivec2 lo0 = c0 ? p0 : p1;
    ivec2 d0  = (c0 ? p1 : p0) - lo0;

    bool c1 = (p1.y < p2.y) || (p1.y == p2.y && p1.x < p2.x);
    ivec2 lo1 = c1 ? p1 : p2;
    ivec2 d1  = (c1 ? p2 : p1) - lo1;

    bool c2 = (p2.y < p0.y) || (p2.y == p0.y && p2.x < p0.x);
    ivec2 lo2 = c2 ? p2 : p0;
    ivec2 d2  = (c2 ? p0 : p2) - lo2;

    // 99.99% of triangles have span <= 32000 subpixels (125 voxels): exact 32-bit int cross products
    // are mathematically guaranteed overflow-free even with incremental Z stepping (2*32000^2 + 8.2M < INT_MAX)!
    bool fast32 = (max(max_xi - min_xi, max_zi - min_zi) <= 32000);
    uint cached_ci = 0xFFFFFFFFu;
    uint cached_slot = 0xFFFFFFFFu;

    if (fast32 && total_px > 32u) {
        // ZERO-DIVIDE, ZERO-MULTIPLY incremental column-walker:
        // All 32 lanes step Z in lockstep -> maximal chunk coalescing + only 3 int adds per pixel!
        int step0_z = d0.x << 8;
        int step1_z = d1.x << 8;
        int step2_z = d2.x << 8;
        int pz0 = (min_z << 8) + 128;

        for (int wx = min_x + int(lid); wx <= max_x; wx += 32) {
            int px = (wx << 8) + 128;
            int r0 = d0.x * (pz0 - lo0.y) - d0.y * (px - lo0.x);
            int r1 = d1.x * (pz0 - lo1.y) - d1.y * (px - lo1.x);
            int r2 = d2.x * (pz0 - lo2.y) - d2.y * (px - lo2.x);

            uint cx = uint(wx) >> 5u;
            uint lx = uint(wx) & 31u;
            uint cx_base0 = cx * yz;

            for (int wz = min_z; wz <= max_z; ++wz) {
                int e0i = c0 ? r0 : -r0;
                int e1i = c1 ? r1 : -r1;
                int e2i = c2 ? r2 : -r2;
                if ((e0i > 0 || (e0i == 0 && c0)) &&
                    (e1i > 0 || (e1i == 0 && c1)) &&
                    (e2i > 0 || (e2i == 0 && c2))) {
                    float e0 = float(e0i);
                    float e1 = float(e1i);
                    float e2 = float(e2i);
                    float w_sum = e0 + e1 + e2;
                    float y_hit = (w_sum > 0.0)
                        ? clamp((e1 * y0 + e2 * y1 + e0 * y2) / w_sum, y_min_tri, y_max_tri)
                        : 0.5 * (y_min_tri + y_max_tri);
                    int y_start = clamp(int(floor(y_hit + 0.5)), 0, world_h);

                    uint cz = uint(wz) >> 5u;
                    uint lz = uint(wz) & 31u;
                    uint col_off = lx + lz * 32u;
                    uint cx_base = cx_base0 + cz;

                    if (pc.sparse_mode != 0u) {
                        if (y_start < world_h) {
                            uint cy = uint(y_start) >> 5u;
                            uint ly = uint(y_start) & 31u;
                            uint chunk_idx = cx_base + cy * pc.size_z;
                            uint slot;
                            if (chunk_idx == cached_ci) {
                                slot = cached_slot;
                            } else {
                                slot = sparse_get_or_alloc_slot(chunk_idx, cx, cy, cz);
                                cached_ci = chunk_idx;
                                cached_slot = slot;
                            }
                            if (slot < pc.max_pool_slots) {
                                atomicXor(all_chunks[slot * 1024u + col_off], 1u << ly);
                            }
                        }
                    } else {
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
                r0 += step0_z;
                r1 += step1_z;
                r2 += step2_z;
            }
        }
        return;
    }

    for (uint idx = lid; idx < total_px; idx += 32u) {
        int wx = min_x + int(idx % bw);
        int wz = min_z + int(idx / bw);
        ivec2 p = ivec2((wx << 8) + 128, (wz << 8) + 128);

        float e0, e1, e2;
        bool inside = false;
        if (fast32) {
            int r0 = d0.x * (p.y - lo0.y) - d0.y * (p.x - lo0.x);
            int e0i = c0 ? r0 : -r0;
            if (e0i > 0 || (e0i == 0 && c0)) {
                int r1 = d1.x * (p.y - lo1.y) - d1.y * (p.x - lo1.x);
                int e1i = c1 ? r1 : -r1;
                if (e1i > 0 || (e1i == 0 && c1)) {
                    int r2 = d2.x * (p.y - lo2.y) - d2.y * (p.x - lo2.x);
                    int e2i = c2 ? r2 : -r2;
                    if (e2i > 0 || (e2i == 0 && c2)) {
                        e0 = float(e0i);
                        e1 = float(e1i);
                        e2 = float(e2i);
                        inside = true;
                    }
                }
            }
        } else {
            inside = edge_inside_ccw_i64(p0, p1, p, e0)
                  && edge_inside_ccw_i64(p1, p2, p, e1)
                  && edge_inside_ccw_i64(p2, p0, p, e2);
        }

        if (inside) {
            float w_sum = e0 + e1 + e2;
            float y_hit = (w_sum > 0.0)
                ? clamp((e1 * y0 + e2 * y1 + e0 * y2) / w_sum, y_min_tri, y_max_tri)
                : 0.5 * (y_min_tri + y_max_tri);
            int y_start = clamp(int(floor(y_hit + 0.5)), 0, world_h);

            uint cx = uint(wx) >> 5u;
            uint cz = uint(wz) >> 5u;
            uint lx = uint(wx) & 31u;
            uint lz = uint(wz) & 31u;
            uint col_off = lx + lz * 32u;
            uint cx_base = cx * yz + cz;

            if (pc.sparse_mode != 0u) {
                if (y_start < world_h) {
                    uint cy = uint(y_start) >> 5u;
                    uint ly = uint(y_start) & 31u;
                    uint chunk_idx = cx_base + cy * pc.size_z;
                    uint slot;
                    if (chunk_idx == cached_ci) {
                        slot = cached_slot;
                    } else {
                        slot = sparse_get_or_alloc_slot(chunk_idx, cx, cy, cz);
                        cached_ci = chunk_idx;
                        cached_slot = slot;
                    }
                    if (slot < pc.max_pool_slots) {
                        atomicXor(all_chunks[slot * 1024u + col_off], 1u << ly);
                    }
                }
            } else {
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

    for (uint idx = lid; idx < total_px; idx += 32u) {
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
    if (lid < 3u) {
        uvec3 tri = triangles[tri_idx].xyz;
        uint vi = (lid == 0u) ? tri.x : ((lid == 1u) ? tri.y : tri.z);
        vec3 m = deform_vertex(vertices[vi]);
        sh_tri_v[lid] = (pc.model_to_voxel * vec4(m, 1.0)).xyz;
    }
    barrier();

    vec3 v0 = sh_tri_v[0];
    vec3 v1 = sh_tri_v[1];
    vec3 v2 = sh_tri_v[2];

    if (pc.solid_mode != 0u) {
        voxelize_solid_xor(v0, v1, v2, lid);
    } else {
        voxelize_surface_shell(v0, v1, v2, lid);
    }
}
