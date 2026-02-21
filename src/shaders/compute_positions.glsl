#version 450

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) writeonly buffer ChunkPositions {
    vec4 positions[];
};

layout(push_constant) uniform PushConstants {
    uint size_x;
    uint size_y;
    uint size_z;
    uint total_chunks;
} params;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= params.total_chunks) return;

    uint chunks_yz = params.size_y * params.size_z;
    uint cx = idx / chunks_yz;
    uint rem_val = idx % chunks_yz;
    uint cy = rem_val / params.size_z;
    uint cz = rem_val % params.size_z;

    positions[idx] = vec4(float(cx * 32u), float(cy * 32u), float(cz * 32u), 0.0);
}
