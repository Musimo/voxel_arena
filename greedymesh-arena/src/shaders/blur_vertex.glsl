#version 450

layout(location = 0) out vec2 uv;

void main() {
    uint i = gl_VertexIndex;
    uint ix = i & 1u;
    uint iy = (i >> 1u) & 1u;
    uv = vec2(float(ix), float(iy));
    gl_Position = vec4(float(ix) * 2.0 - 1.0, float(iy) * 2.0 - 1.0, 0.0, 1.0);
}
