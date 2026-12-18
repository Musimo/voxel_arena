#version 450

// Photographic multi-element camera lens flare:
// 5-blade aperture pentagon bokeh ghosts (with spherical-aberration bright rims),
// soft optical circles, chromatic-dispersed halo rings, and a 10-ray diffraction starburst.

layout(location = 0) in vec2 in_ndc;
layout(location = 0) out vec4 f_color;

layout(set = 0, binding = 0) uniform sampler2D depth_tex;

layout(push_constant) uniform PushConstants {
    // xy = light source NDC, z = viewport aspect (w/h), w = overall flare intensity (0..1+)
    vec4 source_params;
    // rgb = light source tint, a = starburst strength (1.0 for Sun, 0.35 for impact flash)
    vec4 tint_starburst;
    // x = source depth in [0..1] (1.0 for distant Sun), y = disc sample radius (screen Y),
    // z = depth comparison bias, w = 1.0 if Sun (suppress halo over foreground geometry)
    vec4 occl_params;
} pc;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// Exact signed distance to a regular N-sided polygon (N=5 => camera diaphragm pentagon)
float sd_pentagon(vec2 p, float r, float rot) {
    float c = cos(rot);
    float s = sin(rot);
    p = mat2(c, -s, s, c) * p;
    float a = atan(p.y, p.x);
    float seg = TAU / 5.0;
    float d = cos(floor(0.5 + a / seg) * seg - a) * length(p);
    return d - r;
}

// Single-channel pentagon bokeh aperture shape with realistic bright spherical-aberration rim
float pentagon_shape(vec2 uv, vec2 center, float radius, float softness, float rot, float rim_boost) {
    float d = sd_pentagon(uv - center, radius, rot);
    float fill = smoothstep(softness, -softness, d);
    float rim = exp(-pow(d / max(radius * 0.14, 0.004), 2.0)) * rim_boost;
    // Slight hollowing near center like real out-of-focus lens bokeh
    float radial = clamp(length(uv - center) / max(radius, 0.001), 0.0, 1.2);
    float interior = mix(0.62, 1.0, smoothstep(0.15, 0.92, radial));
    return fill * interior + rim * smoothstep(radius * 0.35, -radius * 0.1, d);
}

// Chromatic-dispersed pentagon ghost shifted slightly in R/G/B along the optical axis
vec3 pentagon_ghost(
    vec2 uv,
    vec2 src,
    float axis_scale,
    float radius,
    float softness,
    float rot,
    float chroma_shift,
    float rim_boost,
    vec3 tint
) {
    vec2 c_r = src * (axis_scale * (1.0 + chroma_shift));
    vec2 c_g = src * axis_scale;
    vec2 c_b = src * (axis_scale * (1.0 - chroma_shift));

    float r = pentagon_shape(uv, c_r, radius * (1.0 + chroma_shift * 0.35), softness, rot, rim_boost);
    float g = pentagon_shape(uv, c_g, radius, softness, rot, rim_boost);
    float b = pentagon_shape(uv, c_b, radius * (1.0 - chroma_shift * 0.35), softness, rot, rim_boost);
    return vec3(r, g, b) * tint;
}

// Soft circular bokeh disc with subtle chromatic dispersion
vec3 circle_ghost(
    vec2 uv,
    vec2 src,
    float axis_scale,
    float radius,
    float softness,
    float chroma_shift,
    vec3 tint
) {
    vec2 c_r = src * (axis_scale * (1.0 + chroma_shift));
    vec2 c_g = src * axis_scale;
    vec2 c_b = src * (axis_scale * (1.0 - chroma_shift));

    float dr = length(uv - c_r);
    float dg = length(uv - c_g);
    float db = length(uv - c_b);

    float r = smoothstep(radius + softness, max(radius - softness, 0.0), dr);
    float g = smoothstep(radius + softness, max(radius - softness, 0.0), dg);
    float b = smoothstep(radius + softness, max(radius - softness, 0.0), db);
    return vec3(r, g, b) * tint;
}

// Hollow chromatic optical ring (prism-split red/green/blue radii along the lens axis)
vec3 ring_ghost(
    vec2 uv,
    vec2 src,
    float axis_scale,
    float radius,
    float width,
    float chroma_spread,
    vec3 tint
) {
    vec2 c = src * axis_scale;
    float d = length(uv - c);
    float r = exp(-pow((d - (radius + chroma_spread)) / width, 2.0));
    float g = exp(-pow((d - radius) / width, 2.0));
    float b = exp(-pow((d - (radius - chroma_spread)) / width, 2.0));
    return vec3(r, g, b) * tint;
}

void main() {
    float intensity = pc.source_params.w;
    if (intensity <= 0.001) {
        discard;
    }

    float aspect = max(pc.source_params.z, 0.25);

    // 17-sample circular solar-disc occlusion test against the scene depth buffer!
    // Smoothly extinguishes the Sun halo, diffraction starburst & all lens ghosts when geometry
    // (Moon, crater rim, asteroid, station, terrain) eclipses the light source!
    // Reversed-Z occlusion test: sky / infinite Sun = 0.0, foreground geometry > 0.0 (near = 1.0).
    // Sample is unoccluded (open) iff scene depth <= src_depth + depth_bias.
    vec2 src_uv = pc.source_params.xy * 0.5 + 0.5;
    float src_depth = pc.occl_params.x;
    float disc_ry = pc.occl_params.y;
    float depth_bias = pc.occl_params.z;
    float thresh = src_depth + depth_bias;
    vec2 disc_r = vec2(disc_ry / aspect, disc_ry);

    float open_w = 0.0;
    float total_w = 2.0;
    if (texture(depth_tex, clamp(src_uv, vec2(0.0005), vec2(0.9995))).r <= thresh) {
        open_w += 2.0;
    }
    // Inner ring (6 samples at 0.48 * R)
    for (int i = 0; i < 6; ++i) {
        float a = float(i) * (TAU / 6.0) + 0.26;
        vec2 suv = clamp(src_uv + vec2(cos(a), sin(a)) * (disc_r * 0.48), vec2(0.0005), vec2(0.9995));
        if (texture(depth_tex, suv).r <= thresh) {
            open_w += 1.2;
        }
        total_w += 1.2;
    }
    // Outer ring (10 samples at 0.95 * R)
    for (int i = 0; i < 10; ++i) {
        float a = float(i) * (TAU / 10.0);
        vec2 suv = clamp(src_uv + vec2(cos(a), sin(a)) * (disc_r * 0.95), vec2(0.0005), vec2(0.9995));
        if (texture(depth_tex, suv).r <= thresh) {
            open_w += 1.0;
        }
        total_w += 1.0;
    }

    float vis = open_w / total_w;
    if (vis <= 0.001) {
        discard;
    }
    // Smooth perceptual flare response when emerging from behind a lunar limb ("diamond ring"!)
    float vis_smooth = smoothstep(0.0, 1.0, vis);
    intensity *= vis_smooth;

    // Aspect-corrected optical lens coordinates centered at (0, 0)
    vec2 uv = vec2(in_ndc.x * aspect, in_ndc.y);
    vec2 src = vec2(pc.source_params.x * aspect, pc.source_params.y);
    vec3 base_tint = pc.tint_starburst.rgb;
    float star_amt = pc.tint_starburst.a;

    // Check whether THIS pixel is foreground geometry (in Reversed-Z, empty sky is 0.0 and any geometry > 0.0!)
    vec2 frag_uv = in_ndc * 0.5 + 0.5;
    float frag_depth = texture(depth_tex, frag_uv).r;
    bool is_fg_geom = (pc.occl_params.w > 0.5) && (frag_depth > 0.0);
    float halo_fg_mask = is_fg_geom ? 0.14 : 1.0;

    // Gentle attenuation when light source sits right at (0,0) so overlapping ghosts don't clip
    float src_dist = length(src);
    float ghost_env = intensity * mix(0.45, 1.0, smoothstep(0.02, 0.30, src_dist));

    // Pentagons on same side as source are upright; ghosts across optical center invert by 180 deg!
    float rot_pos = 0.22;
    float rot_neg = rot_pos + PI;

    vec3 col = vec3(0.0);

    // -------------------------------------------------------------------------
    // 1. 10-ray optical diffraction starburst (real physics of a 5-blade aperture!)
    //    + subtle warm optical veil around the light source
    // -------------------------------------------------------------------------
    if (star_amt > 0.01) {
        vec2 dv = uv - src;
        float dist = length(dv);
        float ang = atan(dv.y, dv.x) - rot_pos;

        // 10 crisp diffraction needles (5 primary blades * 2 directions)
        float spike10 = pow(max(abs(cos(ang * 5.0)), 0.0), 38.0);
        float spike5_soft = pow(max(abs(cos(ang * 5.0)), 0.0), 10.0);
        float ray_falloff = exp(-dist * 3.4) * smoothstep(0.0, 0.015, dist);
        float rays = (spike10 * 0.55 + spike5_soft * 0.14) * ray_falloff;

        // Soft optical veiling glare + thin rainbow diffraction ring tight around the Sun
        // Masked strongly on foreground geometry so the halo never glows through solid bodies!
        float veil = (exp(-dist * 5.5) * 0.24 + exp(-dist * 1.8) * 0.055) * halo_fg_mask;
        vec3 tight_ring = ring_ghost(uv, src, 1.0, 0.14, 0.028, 0.012, vec3(0.95, 0.82, 0.70)) * (0.12 * halo_fg_mask);

        col += (base_tint * (rays + veil) + tight_ring) * (intensity * star_amt);
    }

    // -------------------------------------------------------------------------
    // 2. Multi-element camera lens ghosts along the optical axis (pentagons + circles + rings)
    // -------------------------------------------------------------------------
    vec3 ghosts = vec3(0.0);

    // [Same side as light source: +0.72 -> +0.12]
    // Soft warm amber circle near source
    ghosts += circle_ghost(uv, src, 0.72, 0.075, 0.032, 0.020, vec3(1.00, 0.76, 0.42)) * 0.13;
    // Crisp cyan-tinted aperture pentagon between source and center
    ghosts += pentagon_ghost(uv, src, 0.44, 0.058, 0.008, rot_pos, 0.022, 0.50, vec3(0.48, 0.88, 1.00)) * 0.15;
    // Tiny bright solid gold bokeh dot close to optical center
    ghosts += circle_ghost(uv, src, 0.16, 0.024, 0.008, 0.015, vec3(1.00, 0.94, 0.76)) * 0.22;

    // [Opposite side of optical center: -0.18 -> -1.62]
    // Warm golden-peach medium pentagon with crisp rim
    ghosts += pentagon_ghost(uv, src, -0.22, 0.078, 0.010, rot_neg, 0.026, 0.58, vec3(1.00, 0.68, 0.36)) * 0.16;
    // Crisp chromatic hollow circular ring (blue-cyan-violet anti-reflective coating)
    ghosts += ring_ghost(uv, src, -0.46, 0.115, 0.013, 0.007, vec3(0.55, 0.84, 1.00)) * 0.22;
    // Small sharp emerald-aqua coating circle
    ghosts += circle_ghost(uv, src, -0.58, 0.026, 0.006, 0.018, vec3(0.45, 1.00, 0.74)) * 0.21;
    // HERO large feathered pentagon ghost (soft green-gold body + magenta-tinted chromatic rim)
    ghosts += pentagon_ghost(uv, src, -0.82, 0.145, 0.016, rot_neg, 0.032, 0.70, vec3(0.76, 0.94, 0.68)) * 0.14;
    // Secondary crisp small warm rose-amber pentagon
    ghosts += pentagon_ghost(uv, src, -1.08, 0.050, 0.007, rot_neg, 0.024, 0.55, vec3(1.00, 0.52, 0.38)) * 0.17;
    // Medium soft overlapping translucent violet-blue circle
    ghosts += circle_ghost(uv, src, -1.24, 0.068, 0.024, 0.025, vec3(0.60, 0.68, 1.00)) * 0.11;
    // Iconic large outer rainbow-dispersed halo ring on far opposite side of frame
    ghosts += ring_ghost(uv, src, -1.36, 0.245, 0.022, 0.015, vec3(0.95, 0.86, 0.78)) * 0.17;
    // Far faint pentagon reflection near opposite lens edge
    ghosts += pentagon_ghost(uv, src, -1.58, 0.095, 0.018, rot_neg, 0.030, 0.45, vec3(0.54, 0.78, 1.00)) * 0.11;

    col += ghosts * base_tint * ghost_env;

    f_color = vec4(col, 1.0);
}
