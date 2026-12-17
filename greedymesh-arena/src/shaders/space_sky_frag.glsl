#version 450

// Procedural 3D outer-space skybox: deep vacuum, subtle Milky Way dust band,
// crisp multi-layer starfield with stellar color temperatures, and distant solar disc.

layout(location = 0) in vec2 in_ndc;
layout(location = 0) out vec4 f_color;

layout(push_constant) uniform PushConstants {
    mat4 inv_rot_proj;
    vec4 sun_dir;
} pc;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p.zxy, p.yxz + 19.19);
    return fract(p.x * p.y * p.z);
}

vec3 hash33(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.xxy + p.yxx) * p.zyx);
}

vec3 star_layer(vec3 dir, float scale, float density, float size_scale, float brightness) {
    vec3 p = dir * scale;
    vec3 cell = floor(p);
    vec3 f = fract(p);

    vec3 rnd = hash33(cell);
    if (rnd.x > density) {
        return vec3(0.0);
    }

    // Place star strictly inside cell interior so neighbors never clip its core
    vec3 star_pos = 0.22 + 0.56 * rnd;
    float d = length(f - star_pos);

    float core_r = (0.045 + 0.095 * fract(rnd.y * 17.3)) * size_scale;
    float intensity = smoothstep(core_r, 0.0, d);
    intensity = intensity * intensity * brightness * (0.45 + 0.85 * fract(rnd.z * 31.7));

    // Realistic stellar blackbody tint (blue-white -> pure white -> warm amber)
    float temp = fract(rnd.x * 73.1 + rnd.y * 19.7);
    vec3 col;
    if (temp < 0.30) {
        col = mix(vec3(0.68, 0.82, 1.00), vec3(0.92, 0.96, 1.00), temp / 0.30);
    } else if (temp < 0.72) {
        col = vec3(0.98, 0.98, 1.00);
    } else {
        col = mix(vec3(1.00, 0.95, 0.86), vec3(1.00, 0.78, 0.52), (temp - 0.72) / 0.28);
    }
    return col * intensity;
}

void main() {
    vec4 world_h = pc.inv_rot_proj * vec4(in_ndc, 1.0, 1.0);
    vec3 dir = normalize(world_h.xyz / world_h.w);

    // 1. Deep space vacuum + very subtle Milky Way galactic band
    vec3 gal_n = normalize(vec3(0.32, 0.84, -0.44));
    float gal_lat = abs(dot(dir, gal_n));
    float band = exp(-gal_lat * 5.0);

    float dust1 = sin(dir.x * 5.2 + dir.z * 4.1) * cos(dir.y * 6.3 - dir.x * 3.7);
    float dust2 = sin(dir.y * 11.4 - dir.z * 9.8) * cos(dir.x * 12.1 + dir.y * 7.5);
    float neb = clamp(0.5 + 0.35 * dust1 + 0.20 * dust2, 0.0, 1.0);

    vec3 col = vec3(0.004, 0.006, 0.012);
    col += band * neb * vec3(0.022, 0.028, 0.052);
    col += band * band * (1.0 - neb * 0.5) * vec3(0.016, 0.014, 0.032);

    // 2. Three layers of razor-sharp 3D stars (bright hero stars, medium stars, dense faint dust)
    col += star_layer(dir, 130.0, 0.055, 1.05, 1.55);
    col += star_layer(dir, 260.0, 0.095, 0.90, 0.95);
    col += star_layer(dir, 460.0, 0.140, 0.80, 0.52) * (0.65 + 0.85 * band);

    // 3. Distant Sun disc + subtle solar corona in deep vacuum
    vec3 sdir = normalize(pc.sun_dir.xyz);
    float sdot = max(dot(dir, sdir), 0.0);
    float sun_disc = smoothstep(0.99935, 0.99982, sdot);
    float sun_halo = pow(sdot, 220.0);
    float sun_corona = pow(sdot, 18.0);
    col += vec3(3.2, 3.1, 2.85) * sun_disc;
    col += vec3(0.65, 0.62, 0.58) * sun_halo;
    col += vec3(0.045, 0.055, 0.090) * sun_corona;

    // Gentle filmic shoulder so bright stars/sun look clean without harsh clipping
    col = col / (1.0 + col * 0.25);

    f_color = vec4(col, 1.0);
}
