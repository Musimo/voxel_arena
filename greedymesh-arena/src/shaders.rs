// shaders.rs — Engine graphics, worldgen, positions, and animation shaders.
// Mesher compute shaders live inside their respective `src/meshers/` modules.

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

pub mod shadow_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/shadow_fragment.glsl",
    }
}

pub mod blur_vert {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/shaders/blur_vertex.glsl",
    }
}

pub mod blur_frag {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/blur_fragment.glsl",
    }
}

pub mod space_sky_vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/shaders/space_sky_vert.glsl",
    }
}

pub mod space_sky_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/space_sky_frag.glsl",
    }
}

pub mod impact_glow_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/impact_glow_frag.glsl",
    }
}

pub mod lens_flare_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/shaders/lens_flare_frag.glsl",
    }
}

pub mod compute_worldgen {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_worldgen.glsl",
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

pub mod compute_gpu_morph {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_gpu_morph.glsl",
    }
}

pub mod compute_voxelize_stage {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_voxelize_stage.glsl",
    }
}

pub mod compute_voxelize {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_voxelize.glsl",
    }
}

pub mod compute_count_voxels {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_count_voxels.glsl",
    }
}
