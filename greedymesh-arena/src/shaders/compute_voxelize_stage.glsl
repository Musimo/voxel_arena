#version 450

// Clears chunks_buffer and optionally builds a crisp studio pedestal floor at y = 0..2
// so moving/rotating voxelized 3D models cast clean real-time shadows.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) writeonly buffer ChunksBuffer {
    uint all_chunks[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
    uint floor_enabled;
} pc;

void main() {
    uint chunk_idx = gl_WorkGroupID.x;
    uint yz = pc.size_y * pc.size_z;
    uint cx = chunk_idx / yz;
    uint rem = chunk_idx - cx * yz;
    uint cy = rem / pc.size_z;
    uint cz = rem - cy * pc.size_z;

    uint base_off = chunk_idx * 1024u;
    uint tid = gl_LocalInvocationID.x;

    uint world_w = pc.size_x * 32u;
    uint world_d = pc.size_z * 32u;

    for (uint i = 0u; i < 4u; i++) {
        uint col = tid + i * 256u;
        uint mask = 0u;

        if (pc.floor_enabled != 0u && cy == 0u) {
            uint lx = col & 31u;
            uint lz = col >> 5u;
            uint wx = cx * 32u + lx;
            uint wz = cz * 32u + lz;

            // Recessed studio platform with raised border rim and subtle grid lines
            bool on_border = (wx < 4u || wx >= world_w - 4u || wz < 4u || wz >= world_d - 4u);
            bool on_grid = ((wx & 15u) == 0u || (wz & 15u) == 0u);
            if (on_border) {
                mask = 0x7u; // height 3 rim
            } else if (on_grid) {
                mask = 0x3u; // height 2 grid
            } else {
                mask = 0x1u; // height 1 base
            }
        }

        all_chunks[base_off + col] = mask;
    }
}
