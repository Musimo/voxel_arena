#version 450

// Exact 64-bit GPU solid voxel popcount across all chunks in `chunks_buffer`.
// 1 workgroup (256 threads) per chunk -> 4 u32 columns per thread, shared reduction,
// at most 1 atomicAdd per non-empty chunk into a 2x32-bit (lo, hi) 64-bit accumulator.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer ChunksBuffer {
    uint all_chunks[];
};

layout(std430, set = 0, binding = 1) buffer VoxelCounter {
    uint count_lo;
    uint count_hi;
    uint active_chunks;
};

shared uint s_sum[256];

void main() {
    uint chunk_idx = gl_WorkGroupID.x;
    uint base = chunk_idx * 1024u;
    uint tid = gl_LocalInvocationID.x;

    uint local_cnt =
        uint(bitCount(all_chunks[base + tid])) +
        uint(bitCount(all_chunks[base + tid + 256u])) +
        uint(bitCount(all_chunks[base + tid + 512u])) +
        uint(bitCount(all_chunks[base + tid + 768u]));

    s_sum[tid] = local_cnt;
    barrier();

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        barrier();
    }

    if (tid == 0u && s_sum[0] != 0u) {
        uint add_val = s_sum[0];
        uint prev = atomicAdd(count_lo, add_val);
        if (prev + add_val < prev) {
            atomicAdd(count_hi, 1u);
        }
        atomicAdd(active_chunks, 1u);
    }
}
