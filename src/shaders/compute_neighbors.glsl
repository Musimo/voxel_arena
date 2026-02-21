#version 450

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer AllChunks {
    uint all_chunks[];
};

layout(set = 0, binding = 1) writeonly buffer AllNeighbors {
    uint all_neighbors[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
} params;

uint getColumn(uint chunk_idx, uint x, uint z) {
    return all_chunks[chunk_idx * 1024u + x + z * 32u];
}

void main() {
    uint chunk_linear = gl_WorkGroupID.x;
    uint face = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = chunk_linear / chunks_yz;
    uint rem_val = chunk_linear % chunks_yz;
    uint cy = rem_val / params.size_z;
    uint cz = rem_val % params.size_z;

    uint neighbor_base = chunk_linear * 192u;
    uint out_offset = neighbor_base + face * 32u + tid;

    uint result = 0u;

    if (face == 0u) {
        if (cx + 1u < params.size_x) {
            uint nidx = (cx + 1u) * chunks_yz + cy * params.size_z + cz;
            result = getColumn(nidx, 0u, tid);
        }
    }
    else if (face == 1u) {
        if (cx > 0u) {
            uint nidx = (cx - 1u) * chunks_yz + cy * params.size_z + cz;
            result = getColumn(nidx, 31u, tid);
        }
    }
    else if (face == 2u) {
        if (cy + 1u < params.size_y) {
            uint nidx = cx * chunks_yz + (cy + 1u) * params.size_z + cz;
            uint bits = 0u;
            for (uint x = 0u; x < 32u; x++) {
                if ((getColumn(nidx, x, tid) & 1u) != 0u) {
                    bits |= (1u << x);
                }
            }
            result = bits;
        }
    }
    else if (face == 3u) {
        if (cy > 0u) {
            uint nidx = cx * chunks_yz + (cy - 1u) * params.size_z + cz;
            uint bits = 0u;
            for (uint x = 0u; x < 32u; x++) {
                if (((getColumn(nidx, x, tid) >> 31u) & 1u) != 0u) {
                    bits |= (1u << x);
                }
            }
            result = bits;
        }
    }
    else if (face == 4u) {
        if (cz + 1u < params.size_z) {
            uint nidx = cx * chunks_yz + cy * params.size_z + (cz + 1u);
            result = getColumn(nidx, tid, 0u);
        }
    }
    else {
        if (cz > 0u) {
            uint nidx = cx * chunks_yz + cy * params.size_z + (cz - 1u);
            result = getColumn(nidx, tid, 31u);
        }
    }

    all_neighbors[out_offset] = result;
}
