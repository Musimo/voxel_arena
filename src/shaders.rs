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

pub mod shadow_vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/shaders/shadow_vertex.glsl",
    }
}

pub mod compute_mesh {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_greedy_mesh.glsl",
    }
}

pub mod compute_worldgen {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_worldgen.glsl",
    }
}

pub mod compute_neighbors {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_neighbors.glsl",
    }
}

pub mod compute_positions {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_positions.glsl",
    }
}

pub mod compute_city {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_city.glsl",
    }
}
