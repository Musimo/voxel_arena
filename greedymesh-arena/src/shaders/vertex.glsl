#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in uint packed_data;
layout(location = 2) in uint chunk_idx_ao;

layout(location = 0) out vec3 out_color;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec3 frag_pos;
layout(location = 3) out vec2 out_uv;
layout(location = 4) flat out vec2 out_quad_size;
layout(location = 5) flat out uint out_face;
layout(location = 6) out vec3 view_pos;
layout(location = 7) out vec3 out_local_pos;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
    vec4 tint_color;
    vec4 clip_params;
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
        vec3(1.0, 0.0, 0.0),
        vec3(-1.0, 0.0, 0.0),
        vec3(0.0, 1.0, 0.0),
        vec3(0.0, -1.0, 0.0),
        vec3(0.0, 0.0, 1.0),
        vec3(0.0, 0.0, -1.0)
    );

void main() {
    uint chunk_idx = chunk_idx_ao;
    vec3 chunk_pos = chunk_positions[chunk_idx].xyz;

    vec3 quad_pos = unpackPosition(packed_data);
    uint face = unpackFace(packed_data);

    // Exact analytical backface cull BEFORE projection & rasterization!
    // Eliminates 50% of all triangle rasterization, depth writes & fragment overdraw.
    vec3 plane_off = vec3(
        face == 0u ? 1.0 : 0.0,
        face == 2u ? 1.0 : 0.0,
        face == 4u ? 1.0 : 0.0
    );
    vec3 face_origin_w = (mvp.model * vec4(chunk_pos + quad_pos + plane_off, 1.0)).xyz;
    if (dot(normals[face], mvp.camera_pos.xyz - face_origin_w) <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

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

    vec3 local_pos = chunk_pos + quad_pos + v;
    vec3 world_pos = (mvp.model * vec4(local_pos, 1.0)).xyz;
    vec4 vp = mvp.view * vec4(world_pos, 1.0);
    gl_Position = mvp.projection * vp;

    out_uv = vec2(a * w, b * h);
    out_quad_size = vec2(w, h);
    out_face = face;
    out_color = mvp.tint_color.rgb;
    out_normal = normals[face];
    frag_pos = world_pos;
    view_pos = vp.xyz;
    out_local_pos = local_pos;
}
