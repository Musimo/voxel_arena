#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in uint packed_data;
layout(location = 2) in uint chunk_idx_ao;

layout(location = 0) out vec3 out_color;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec3 frag_pos;
layout(location = 3) out vec2 out_uv;
layout(location = 4) flat out vec2 out_quad_size;
layout(location = 5) flat out vec4 out_ao_corners;
layout(location = 6) flat out uint out_face;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
} mvp;

layout(std430, set = 0, binding = 1) readonly buffer ChunkPositions {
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
        vec3(1.0, 0.0, 0.0), // X+
        vec3(-1.0, 0.0, 0.0), // X-
        vec3(0.0, 1.0, 0.0), // Y+
        vec3(0.0, -1.0, 0.0), // Y-
        vec3(0.0, 0.0, 1.0), // Z+
        vec3(0.0, 0.0, -1.0) // Z-
    );

const float AO_LUT[4] = float[4](0.2, 0.5, 0.75, 1.0);

void main() {
    uint chunk_idx = chunk_idx_ao & 0xFFFFFu;

    vec4 chunk_data = chunk_positions[chunk_idx];
    vec3 chunk_pos = chunk_data.xyz;

    vec3 quad_pos = unpackPosition(packed_data);
    float w = float(unpackWidth(packed_data));
    float h = float(unpackHeight(packed_data));
    uint face = unpackFace(packed_data);

    // position.x = 0 or 1 (call it 'a')
    // position.z = 0 or 1 (call it 'b')
    float a = position.x;
    float b = position.z;

    vec3 v;
    vec2 uv;

    // Build vertex position and UV based on face
    // UV is always in [0, w] x [0, h] space
    if (face == 0u) {
        // X+ face: spans Z (w) and Y (h)
        v = vec3(1.0, b * h, a * w);
        uv = vec2(a * w, b * h);
    }
    else if (face == 1u) {
        // X- face
        v = vec3(0.0, b * h, a * w);
        uv = vec2(a * w, b * h);
    }
    else if (face == 2u) {
        // Y+ face: spans X (w) and Z (h)
        v = vec3(a * w, 1.0, b * h);
        uv = vec2(a * w, b * h);
    }
    else if (face == 3u) {
        // Y- face
        v = vec3(a * w, 0.0, b * h);
        uv = vec2(a * w, b * h);
    }
    else if (face == 4u) {
        // Z+ face: spans X (w) and Y (h)
        v = vec3(a * w, b * h, 1.0);
        uv = vec2(a * w, b * h);
    }
    else {
        // Z- face
        v = vec3(a * w, b * h, 0.0);
        uv = vec2(a * w, b * h);
    }

    vec3 world_pos = chunk_pos + quad_pos + v;
    gl_Position = mvp.projection * mvp.view * mvp.model * vec4(world_pos, 1.0);

    out_uv = uv;
    out_quad_size = vec2(w, h);
    out_face = face;

    // Unpack all 4 AO values
    // ao0 = corner at uv(0,0)
    // ao1 = corner at uv(w,0)
    // ao2 = corner at uv(0,h)
    // ao3 = corner at uv(w,h)
    out_ao_corners = vec4(
            AO_LUT[(chunk_idx_ao >> 20u) & 3u],
            AO_LUT[(chunk_idx_ao >> 22u) & 3u],
            AO_LUT[(chunk_idx_ao >> 24u) & 3u],
            AO_LUT[(chunk_idx_ao >> 26u) & 3u]
        );

    out_color = vec3(1.0);
    out_normal = normals[face];
    frag_pos = world_pos;
}
