pub mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/shaders/vertex.glsl",
    }
}

pub mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/fragment.glsl",
    }
}

pub mod compute {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_greedy_mesh.glsl",
    }
}
