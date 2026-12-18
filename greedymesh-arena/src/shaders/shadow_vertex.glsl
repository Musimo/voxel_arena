#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in uint packed_data;
layout(location = 2) in uint chunk_idx_ao;

layout(push_constant) uniform LightMVP {
    mat4 light_space_matrix;
    vec4 sun_dir;
    vec4 shadow_origin;
} light;

layout(std430, set = 0, binding = 0) readonly buffer ChunkPositions {
    vec4 chunk_positions[];
};

vec3 unpackPosition(uint data) {
    return vec3(
        float(data & 31u),
        float((data >> 5) & 31u),
        float((data >> 10) & 31u)
    );
}

uint unpackWidth(uint data) {
    return ((data >> 15) & 31u) + 1u;
}
uint unpackHeight(uint data) {
    return ((data >> 20) & 31u) + 1u;
}
uint unpackFace(uint data) {
    return (data >> 25) & 7u;
}

const vec3 normals[6] = vec3[](
    vec3(1.0, 0.0, 0.0),
    vec3(-1.0, 0.0, 0.0),
    vec3(0.0, 1.0, 0.0),
    vec3(0.0, -1.0, 0.0),
    vec3(0.0, 0.0, 1.0),
    vec3(0.0, 0.0, -1.0)
);

void main() {
    uint face = unpackFace(packed_data);
    // Exact directional backface cull BEFORE reading chunk_positions or multiplying mat4!
    // Cuts 50% of shadow rasterization (zero backfaces ever reach the rasterizer).
    if (dot(normals[face], light.sun_dir.xyz) <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    uint chunk_idx = chunk_idx_ao;
    vec4 cp = chunk_positions[chunk_idx];
    vec3 chunk_pos = cp.xyz;
    float vox_scale = (cp.w > 0.5) ? cp.w : 1.0;

    vec3 quad_pos = unpackPosition(packed_data);
    float w = float(unpackWidth(packed_data));
    float h = float(unpackHeight(packed_data));

    float a = position.x;
    float b = position.z;

    vec3 v;
    if (face == 0u) v = vec3(1.0, b * h, a * w);
    else if (face == 1u) v = vec3(0.0, b * h, a * w);
    else if (face == 2u) v = vec3(a * w, 1.0, b * h);
    else if (face == 3u) v = vec3(a * w, 0.0, b * h);
    else if (face == 4u) v = vec3(a * w, b * h, 1.0);
    else v = vec3(a * w, b * h, 0.0);

    vec3 rel_pos = (chunk_pos - light.shadow_origin.xyz) + (quad_pos + v) * vox_scale;
    gl_Position = light.light_space_matrix * vec4(rel_pos, 1.0);
}
