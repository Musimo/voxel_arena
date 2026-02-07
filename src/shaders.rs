pub mod vs {
    vulkano_shaders::shader! {
                                            ty: "vertex",
                                            src: r"
#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in uint packed_data;
layout(location = 2) in uint chunk_idx;

layout(location = 0) out vec3 out_color;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec3 frag_pos;

layout(set = 0, binding = 0) uniform MVP_Data {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 camera_pos;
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

uint unpackWidth(uint data) { return ((data >> 15) & 31u) + 1u; }
uint unpackHeight(uint data) { return ((data >> 20) & 31u) + 1u; }
uint unpackFace(uint data) { return (data >> 25) & 7u; }

const vec3 normals[6] = vec3[](
    vec3( 1.0,  0.0,  0.0),
    vec3(-1.0,  0.0,  0.0),
    vec3( 0.0,  1.0,  0.0),
    vec3( 0.0, -1.0,  0.0),
    vec3( 0.0,  0.0,  1.0),
    vec3( 0.0,  0.0, -1.0)
);

// Хэш-функция для генерации псевдослучайных чисел
uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

// Генерация случайного цвета на основе уникального seed
vec3 randomColor(uint seed) {
    uint h1 = hash(seed);
    uint h2 = hash(seed + 1u);
    uint h3 = hash(seed + 2u);

    return vec3(
        float(h1 & 0xFFu) / 255.0,
        float(h2 & 0xFFu) / 255.0,
        float(h3 & 0xFFu) / 255.0
    );
}

void main() {
    vec4 chunk_data = chunk_positions[chunk_idx];
    vec3 chunk_pos = chunk_data.xyz;

    vec3 quad_pos = unpackPosition(packed_data);
    float w = float(unpackWidth(packed_data));
    float h = float(unpackHeight(packed_data));
    uint face = unpackFace(packed_data);

    vec3 v;

    if (face == 0u) {
        v = vec3(1.0, position.x * h, position.z * w);
    }
    else if (face == 1u) {
        v = vec3(0.0, position.x * h, position.z * w);
    }
    else if (face == 2u) {
        v = vec3(position.x * w, 1.0, position.z * h);
    }
    else if (face == 3u) {
        v = vec3(position.x * w, 0.0, position.z * h);
    }
    else if (face == 4u) {
        v = vec3(position.x * w, position.z * h, 1.0);
    }
    else {
        v = vec3(position.x * w, position.z * h, 0.0);
    }

    vec3 world_pos = chunk_pos + quad_pos + v;

    mat4 view_model = mvp.view * mvp.model;
    gl_Position = mvp.projection * view_model * vec4(world_pos, 1.0);

    // Создаём уникальный seed для каждого полигона
    // Комбинируем: packed_data (позиция + размеры + грань) + chunk_idx
    uint seed = packed_data ^ (chunk_idx * 0x1f1f1f1fu);

    vec3 base_color = randomColor(seed);

    // Опционально: делаем цвета более яркими (избегаем слишком тёмных)
    base_color = mix(vec3(0.3), vec3(1.0), base_color);

    out_color = base_color;
    out_normal = normals[face];
    frag_pos = world_pos;
}
"
                                        }
}

pub mod fs {
    vulkano_shaders::shader! {
                                            ty: "fragment",
                                            src: r"
#version 450

layout(location = 0) in vec3 in_color;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 frag_pos;

layout(location = 0) out vec4 f_color;

void main() {
    vec3 light_dir = normalize(vec3(0.5, 1.0, 0.3));
    float diff = max(dot(in_normal, light_dir), 0.0);
    float ambient = 0.4;

    // vec3 color = in_color * (ambient + diff * 0.6);
    vec3 color = vec3(1.0) * (ambient + diff * 0.6);
    f_color = vec4(color, 1.0);
}
"
                                        }
}
