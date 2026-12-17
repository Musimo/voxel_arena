#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec2 out_vsm;

layout(set = 0, binding = 0) uniform sampler2D input_tex;

layout(push_constant) uniform BlurPC {
    float texel_size;
    uint direction; // 0 = horizontal, 1 = vertical
    uint kernel_radius; // taps = 2*radius + 1
} pc;

float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0 * sigma * sigma));
}

void main() {
    int r = int(pc.kernel_radius);
    float sigma = float(r) * 0.5;
    vec2 result = vec2(0.0);
    float total_w = 0.0;
    for (int i = -r; i <= r; i++) {
        vec2 off;
        if (pc.direction == 0u)
            off = vec2(float(i) * pc.texel_size, 0.0);
        else
            off = vec2(0.0, float(i) * pc.texel_size);
        float w = gaussian(float(i), sigma);
        result += w * texture(input_tex, uv + off).rg;
        total_w += w;
    }
    out_vsm = result / total_w;
}
