#version 450

layout(location = 0) out vec2 out_vsm;

void main() {
    float depth = gl_FragCoord.z;
    out_vsm = vec2(depth, depth * depth);
}
