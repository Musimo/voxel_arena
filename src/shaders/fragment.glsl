#version 450

layout(location = 0) in vec3 in_color;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 frag_pos;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in vec2 in_quad_size;
layout(location = 5) flat in vec4 in_ao_corners;
layout(location = 6) flat in uint in_face;

layout(location = 0) out vec4 f_color;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
} mvp;

// Simplified AO - only darkens 3-block junctions with smooth corner blending
float computeAO() {
    // AO values: 0.2 = 3-block junction (dark), 1.0 = no 3-block junction (bright)
    float a00 = in_ao_corners.x;
    float a10 = in_ao_corners.y;
    float a01 = in_ao_corners.z;
    float a11 = in_ao_corners.w;

    // Early out if all corners are fully lit (no 3-block junctions)
    if (a00 > 0.99 && a10 > 0.99 && a01 > 0.99 && a11 > 0.99) {
        return 1.0;
    }

    float w = in_quad_size.x;
    float h = in_quad_size.y;
    float u = in_uv.x;
    float v = in_uv.y;

    // Calculate interpolation weights
    // At corner: weight = 1, at center: weight = 0 (linear blend)
    float weightLeft = 1.0 - clamp(u / 1.0, 0.0, 1.0);
    float weightRight = 1.0 - clamp((w - u) / 1.0, 0.0, 1.0);
    float weightBottom = 1.0 - clamp(v / 1.0, 0.0, 1.0);
    float weightTop = 1.0 - clamp((h - v) / 1.0, 0.0, 1.0);

    // Blend corner influences
    float i00 = weightLeft * weightBottom;
    float i10 = weightRight * weightBottom;
    float i01 = weightLeft * weightTop;
    float i11 = weightRight * weightTop;

    // Calculate darkness at each corner (1.0 = fully lit, 0.0 = fully dark)
    float darkness00 = a00;
    float darkness10 = a10;
    float darkness01 = a01;
    float darkness11 = a11;

    // Blend darkness values based on corner influence
    float ao = 1.0;
    ao -= (1.0 - darkness00) * i00;
    ao -= (1.0 - darkness10) * i10;
    ao -= (1.0 - darkness01) * i01;
    ao -= (1.0 - darkness11) * i11;

    return clamp(ao, 0.0, 1.0);
}

void main() {
    // Directional light
    vec3 light_dir = normalize(vec3(0.5, 1.0, 0.3));
    float diff = max(dot(in_normal, light_dir), 0.0);

    // Face-based ambient (Y faces get more light)
    float ambient;
    if (in_face == 2u) {
        ambient = 0.5; // Y+ (top) - brightest
    } else if (in_face == 3u) {
        ambient = 0.25; // Y- (bottom) - darker
    } else {
        ambient = 0.35; // Side faces
    }

    // Compute AO with smooth corner blending
    float ao = computeAO();

    // Base color (can be replaced with texture/block color)
    vec3 base_color = vec3(0.85, 0.85, 0.85);

    // Final lighting
    vec3 color = base_color * (ambient + diff * 0.5) * ao;

    // Distance fog
    float dist = length(mvp.camera_pos.xyz - frag_pos);
    float fog = 1.0 - smoothstep(500.0, 2000.0, dist);
    vec3 fog_color = vec3(0.6, 0.7, 1.0);
    color = mix(fog_color, color, fog);

    f_color = vec4(color, 1.0);
}
