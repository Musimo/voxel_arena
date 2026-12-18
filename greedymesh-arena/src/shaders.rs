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
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_deform {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_deform.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_voxelize {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_voxelize.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_clear {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_clear.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_resolve {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_resolve.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_greedy {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_greedy.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod lunar_bake_base {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/lunar_bake_base.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod lunar_bake_live {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/lunar_bake_live.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod lunar_bake_detail {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/lunar_bake_detail.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_lunar_cull {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_lunar_cull.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_lunar_fill {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_lunar_fill.comp",
        include: ["src/shaders"],
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod sparse_clipmap_maintain {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/sparse_clipmap_maintain.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod hiz_reduce {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/hiz_reduce.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod cull_mdi_hiz {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/cull_mdi_hiz.comp",
        vulkan_version: "1.2",
        spirv_version: "1.5",
    }
}

pub mod compute_count_voxels {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/shaders/compute_count_voxels.glsl",
    }
}
