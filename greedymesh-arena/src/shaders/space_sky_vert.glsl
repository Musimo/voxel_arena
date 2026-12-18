#version 450

// Fullscreen triangle at z = 0.0 (Reversed-Z infinite far plane) for procedural 3D deep-space skybox.

layout(location = 0) out vec2 out_ndc;

void main() {
    vec2 pos = vec2(
        (gl_VertexIndex == 1) ? 3.0 : -1.0,
        (gl_VertexIndex == 2) ? 3.0 : -1.0
    );
    out_ndc = pos;
    gl_Position = vec4(pos, 0.0, 1.0);
}
