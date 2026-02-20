#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer AllChunks {
    uint all_chunks[];
};

struct QuadData {
    uint packed_data;
    uint chunk_idx;
};

layout(set = 0, binding = 1) buffer OutputQuads {
    QuadData output_quads[];
};

layout(set = 0, binding = 2) buffer GlobalQuadCounter {
    uint global_quad_count;
};

layout(set = 0, binding = 3) readonly buffer AllNeighbors {
    uint all_neighbors[];
};

layout(push_constant) uniform PushConstants {
    uint chunk_count;
    uint max_total_quads;
} params;

shared uint s_plane[32];

uint packQuad(uint x, uint y, uint z, uint w, uint h, uint face) {
    return (x & 31u)
        | ((y & 31u) << 5)
        | ((z & 31u) << 10)
        | (((w - 1u) & 31u) << 15)
        | (((h - 1u) & 31u) << 20)
        | ((face & 7u) << 25);
}

uint getColumn(uint chunk_base, uint x, uint z) {
    return all_chunks[chunk_base + x + z * 32u];
}

uint getNeighbor(uint neighbor_base, uint offset) {
    return all_neighbors[neighbor_base + offset];
}

uint countTrailingOnes(uint x) {
    if (x == 0u) return 0u;
    if (x == 0xFFFFFFFFu) return 32u;
    int pos = findLSB(~x);
    return (pos < 0) ? 32u : uint(pos);
}

bool hasExactStripe(uint bits, uint y, uint h) {
    if (((bits >> y) & 1u) == 0u) return false;
    if (y > 0u && ((bits >> (y - 1u)) & 1u) == 1u) return false;
    uint stripe_h = countTrailingOnes(bits >> y);
    return stripe_h == h;
}

void main() {
    uint chunk_face_idx = gl_WorkGroupID.x;
    uint chunk_idx = chunk_face_idx / 6u;
    uint face = chunk_face_idx % 6u;
    uint slice_idx = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;

    if (chunk_idx >= params.chunk_count) return;

    uint chunk_base = chunk_idx * 1024u;
    uint neighbor_base = chunk_idx * 192u;

    uint visible_bits = 0u;

    // Phase 1: Compute visible faces
    if (face == 0u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, slice_idx + 1u, tid) : getNeighbor(neighbor_base, tid);
        visible_bits = col_here & ~col_next;
    }
    else if (face == 1u) {
        uint col_here = getColumn(chunk_base, slice_idx, tid);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, slice_idx - 1u, tid) : getNeighbor(neighbor_base, 32u + tid);
        visible_bits = col_here & ~col_prev;
    }
    else if (face == 2u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint above = (slice_idx < 31u)
                ? ((column >> (slice_idx + 1u)) & 1u) : ((getNeighbor(neighbor_base, 64u + z) >> tid) & 1u);
            if (here == 1u && above == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 3u) {
        uint col_bits = 0u;
        for (uint z = 0u; z < 32u; z++) {
            uint column = getColumn(chunk_base, tid, z);
            uint here = (column >> slice_idx) & 1u;
            uint below = (slice_idx > 0u)
                ? ((column >> (slice_idx - 1u)) & 1u) : ((getNeighbor(neighbor_base, 96u + z) >> tid) & 1u);
            if (here == 1u && below == 0u) col_bits |= (1u << z);
        }
        visible_bits = col_bits;
    }
    else if (face == 4u) {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_next = (slice_idx < 31u)
            ? getColumn(chunk_base, tid, slice_idx + 1u) : getNeighbor(neighbor_base, 128u + tid);
        visible_bits = col_here & ~col_next;
    }
    else {
        uint col_here = getColumn(chunk_base, tid, slice_idx);
        uint col_prev = (slice_idx > 0u)
            ? getColumn(chunk_base, tid, slice_idx - 1u) : getNeighbor(neighbor_base, 160u + tid);
        visible_bits = col_here & ~col_prev;
    }

    s_plane[tid] = visible_bits;
    barrier();

    uint bits = s_plane[tid];
    uint row = tid;

    while (bits != 0u) {
        int first = findLSB(bits);
        if (first < 0) break;

        uint y = uint(first);
        uint h = countTrailingOnes(bits >> y);

        if (h == 0u) {
            bits &= ~(1u << y);
            continue;
        }

        bool is_left_edge = (row == 0u);
        if (!is_left_edge) {
            uint left_bits = s_plane[row - 1u];
            is_left_edge = !hasExactStripe(left_bits, y, h);
        }

        if (is_left_edge) {
            uint w = 1u;
            while (row + w < 32u) {
                uint right_bits = s_plane[row + w];
                if (!hasExactStripe(right_bits, y, h)) break;
                w++;
            }

            uint qx, qy, qz, qw, qh;

            if (face == 0u || face == 1u) {
                qx = slice_idx;
                qy = y;
                qz = row;
                qw = w;
                qh = h;
            }
            else if (face == 2u || face == 3u) {
                qx = row;
                qy = slice_idx;
                qz = y;
                qw = w;
                qh = h;
            }
            else {
                qx = row;
                qy = y;
                qz = slice_idx;
                qw = w;
                qh = h;
            }

            uint quad_idx = atomicAdd(global_quad_count, 1u);
            if (quad_idx < params.max_total_quads) {
                output_quads[quad_idx].packed_data = packQuad(qx, qy, qz, qw, qh, face);
                output_quads[quad_idx].chunk_idx = chunk_idx;
            }
        }

        uint h_mask = (h >= 32u) ? 0xFFFFFFFFu : ((1u << h) - 1u);
        bits &= ~(h_mask << y);
    }
}
