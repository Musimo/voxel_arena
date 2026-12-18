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
layout(location = 8) flat out float out_vox_scale;
layout(location = 9) flat out vec3 out_chunk_pos;
layout(location = 10) out vec3 out_in_chunk;
out float gl_ClipDistance[1];

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
    vec4 tint_color;
    vec4 clip_params;
    vec4 camera_pos_lo;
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
    vec4 cp = chunk_positions[chunk_idx];
    vec3 chunk_pos = cp.xyz;
    float vox_scale = (cp.w > 0.5) ? cp.w : 1.0;

    vec3 quad_pos = unpackPosition(packed_data);
    uint face = unpackFace(packed_data);

    // Exact analytical backface cull BEFORE projection & rasterization!
    // Uses camera-relative (RTE) coordinates to eliminate float32 cancellation at 1:1 planetary scales (~15M vox).
    vec3 plane_off = vec3(
        face == 0u ? 1.0 : 0.0,
        face == 2u ? 1.0 : 0.0,
        face == 4u ? 1.0 : 0.0
    );
    vec3 chunk_world = (mvp.model * vec4(chunk_pos, 1.0)).xyz;
    // Emulated-double RTE subtraction with `precise` (SPIR-V NoContraction):
    // FORBIDS the GPU compiler from reassociating `(chunk_world - cam_hi) - cam_lo` into
    // `chunk_world - (cam_hi + cam_lo)` (which would snap translation to 4-voxel ULP jerks at 46M+ coords!).
    precise vec3 chunk_rel_hi = chunk_world - mvp.camera_pos.xyz;
    precise vec3 chunk_rel = chunk_rel_hi - mvp.camera_pos_lo.xyz;
    vec3 rel_face_origin = chunk_rel + mat3(mvp.model) * ((quad_pos + plane_off) * vox_scale);
    if (dot(normals[face], -rel_face_origin) <= 0.0) {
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

    vec3 in_chunk = (quad_pos + v) * vox_scale;
    vec3 local_pos = chunk_pos + in_chunk;
    vec3 world_pos = (mvp.model * vec4(local_pos, 1.0)).xyz;
    // Camera-relative view transform: mathematically identical to mvp.view * world_pos, zero jitter at 15M+ coords!
    vec3 rel_world = chunk_rel + mat3(mvp.model) * in_chunk;
    vec4 vp = vec4(mat3(mvp.view) * rel_world, 1.0);
    gl_Position = mvp.projection * vp;
    // Hardware clip plane for Race Mode progressive Z reveal (eliminates `discard` in fragment.glsl -> full Early-Z!)
    gl_ClipDistance[0] = (mvp.clip_params.x >= 0.0) ? (mvp.clip_params.x - local_pos.z) : 1.0;

    out_uv = vec2(a * w, b * h);
    out_quad_size = vec2(w, h);
    out_face = face;
    out_color = mvp.tint_color.rgb;
    out_normal = normals[face];
    frag_pos = world_pos;
    view_pos = vp.xyz;
    out_local_pos = local_pos;
    out_vox_scale = vox_scale;
    out_chunk_pos = chunk_pos;
    out_in_chunk = in_chunk;
}
