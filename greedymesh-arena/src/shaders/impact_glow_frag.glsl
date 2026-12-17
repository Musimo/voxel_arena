#version 450

// Volumetric additive 3D impact bloom, expanding plasma shockwave halo,
// and subtle anamorphic flash flare for the Two-Moon Giant Impact scene.

layout(location = 0) in vec2 in_ndc;
layout(location = 0) out vec4 f_color;

layout(push_constant) uniform PushConstants {
    mat4 inv_rot_proj;     // 64 bytes
    vec4 camera_pos_scale; // xyz = camera_pos, w = model_scale_vox
    vec4 impact_pos_heat;  // xyz = impact_world_pos, w = heat (0..1)
    vec4 params;           // x = dt_since_impact (sec), y = flash_peak (0..1), zw = impact_ndc_xy
} pc;

void main() {
    float heat = pc.impact_pos_heat.w;
    if (heat <= 0.001) {
        discard;
    }

    vec4 world_h = pc.inv_rot_proj * vec4(in_ndc, 1.0, 1.0);
    vec3 ray_dir = normalize(world_h.xyz / world_h.w);
    vec3 to_imp = pc.impact_pos_heat.xyz - pc.camera_pos_scale.xyz;
    float proj = dot(to_imp, ray_dir);
    if (proj <= 0.0) {
        discard;
    }

    float scale_vox = max(pc.camera_pos_scale.w, 1.0);
    vec3 perp_vec = (ray_dir * proj) - to_imp;
    float perp_dist = length(perp_vec) / scale_vox;

    float dt = pc.params.x;
    float flash_peak = pc.params.y;

    // 1. Blinding incandescent impact flash core + layered fiery planetary bloom
    float core = exp(-perp_dist * perp_dist * 10.0) * flash_peak * 0.95;
    float inner_halo = exp(-perp_dist * 3.1) * (0.28 * heat + 0.48 * flash_peak);
    float outer_bloom = exp(-perp_dist * 1.05) * (0.14 * heat + 0.20 * flash_peak);

    vec3 col = vec3(1.00, 0.95, 0.82) * core
             + vec3(1.00, 0.46, 0.10) * inner_halo
             + vec3(0.88, 0.20, 0.04) * outer_bloom;

    // 2. Slow, majestic expanding 3D vapor/plasma shockwave ring radiating out into space!
    if (dt > 0.0 && dt < 7.5) {
        float wave_r = 0.14 + dt * 0.24;
        float wave_w = 0.038 + dt * 0.028;
        float ring_d = (perp_dist - wave_r) / wave_w;
        float ang = atan(perp_vec.y, perp_vec.x + perp_vec.z);
        float wisps = 0.78 + 0.22 * sin(ang * 7.0 + dt * 1.1) * cos(ang * 11.0 - dt * 0.8);
        float ring_env = exp(-ring_d * ring_d) * exp(-dt * 0.52) * smoothstep(0.0, 0.16, dt);
        vec3 ring_col = mix(vec3(1.0, 0.32, 0.04), vec3(1.0, 0.84, 0.48), exp(-dt * 1.0));
        col += ring_col * (ring_env * wisps * 0.50);
    }

    // 3. Subtle cinematic horizontal anamorphic flare streak at peak impact flash
    if (flash_peak > 0.01) {
        vec2 d_ndc = in_ndc - pc.params.zw;
        float streak_h = exp(-abs(d_ndc.y) * 44.0) * exp(-abs(d_ndc.x) * 2.4);
        float streak_thin = exp(-abs(d_ndc.y) * 140.0) * exp(-abs(d_ndc.x) * 1.4);
        col += vec3(1.0, 0.72, 0.36) * (streak_h * 0.38 * flash_peak)
             + vec3(1.0, 0.94, 0.80) * (streak_thin * 0.45 * flash_peak);
    }

    f_color = vec4(col, 1.0);
}
