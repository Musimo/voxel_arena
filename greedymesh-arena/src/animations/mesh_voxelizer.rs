// animations/mesh_voxelizer.rs — Real-time GPU polygonal 3D model voxelizer
//
// Builds watertight polygonal triangle meshes (Trefoil Knot, Starfighter, Walking Mech,
// Morphing Polyhedron) or loads any Wavefront `.obj` file, animates them in 3D
// (translation, rotation, and skeletal/vertex shape deformation), and voxelizes them
// directly into `chunks_buffer` on GPU so every greedy mesher can mesh & render them live.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Mat4, Quat, Vec3};
use rayon::prelude::*;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
    },
    device::{Device, Queue},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    sync::{self, GpuFuture},
};

use crate::shaders::{compute_voxelize, compute_voxelize_stage};
use crate::types::WorldDimensions;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPolyVertex {
    pub pos: [f32; 4],   // xyz = model-space position in [-1, 1], w = part_id or phase
    pub morph: [f32; 4], // xyz = morph target / radial normal / joint pivot, w = weight
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPolyTri {
    pub i0: u32,
    pub i1: u32,
    pub i2: u32,
    pub _pad: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolyModelPreset {
    TrefoilKnot,
    Starfighter,
    WalkingMech,
    MorphPolyhedron,
    CrateredMoon,
    MoonCollision,
    CustomObj,
}

impl PolyModelPreset {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "knot" | "trefoil" | "torus" | "1" => Some(Self::TrefoilKnot),
            "ship" | "starfighter" | "fighter" | "spaceship" | "2" => Some(Self::Starfighter),
            "mech" | "robot" | "walker" | "3" => Some(Self::WalkingMech),
            "morph" | "crystal" | "poly" | "polyhedron" | "4" => Some(Self::MorphPolyhedron),
            "moon" | "lunar" | "crater" | "luna" | "5" => Some(Self::CrateredMoon),
            "collision" | "impact" | "moons" | "crash" | "6" => Some(Self::MoonCollision),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::TrefoilKnot => "Trefoil Knot",
            Self::Starfighter => "Starfighter",
            Self::WalkingMech => "Walking Mech",
            Self::MorphPolyhedron => "Morph Crystal",
            Self::CrateredMoon => "Cratered Moon",
            Self::MoonCollision => "Moon Collision",
            Self::CustomObj => "Custom OBJ",
        }
    }

    pub fn deform_mode(self) -> u32 {
        match self {
            Self::TrefoilKnot | Self::CustomObj => 0,
            Self::Starfighter => 1,
            Self::WalkingMech => 2,
            Self::MorphPolyhedron => 3,
            Self::CrateredMoon => 4,
            Self::MoonCollision => 5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PolyMesh {
    pub name: String,
    pub preset: PolyModelPreset,
    pub vertices: Vec<GpuPolyVertex>,
    pub triangles: Vec<GpuPolyTri>,
}

impl PolyMesh {
    fn new(name: impl Into<String>, preset: PolyModelPreset) -> Self {
        Self {
            name: name.into(),
            preset,
            vertices: Vec::new(),
            triangles: Vec::new(),
        }
    }

    /// Append a closed, watertight lofted polygonal tube/prism defined by rings of equal vertex count.
    /// Automatically caps both ends with exact fan caps sharing boundary vertices (zero cracks).
    fn push_closed_loft(
        &mut self,
        rings: &[Vec<Vec3>],
        part_id: f32,
        pivot: Vec3,
        weight: f32,
    ) {
        assert!(rings.len() >= 2);
        let n_sides = rings[0].len();
        assert!(n_sides >= 3);

        let base = self.vertices.len() as u32;
        for ring in rings {
            assert_eq!(ring.len(), n_sides);
            for &p in ring {
                self.vertices.push(GpuPolyVertex {
                    pos: [p.x, p.y, p.z, part_id],
                    morph: [pivot.x, pivot.y, pivot.z, weight],
                });
            }
        }

        // Side quads between adjacent rings
        for r in 0..(rings.len() - 1) {
            let r0 = base + (r * n_sides) as u32;
            let r1 = base + ((r + 1) * n_sides) as u32;
            for i in 0..n_sides {
                let j = (i + 1) % n_sides;
                let a = r0 + i as u32;
                let b = r0 + j as u32;
                let c = r1 + j as u32;
                let d = r1 + i as u32;
                self.triangles.push(GpuPolyTri { i0: a, i1: b, i2: c, _pad: 0 });
                self.triangles.push(GpuPolyTri { i0: a, i1: c, i2: d, _pad: 0 });
            }
        }

        // Bottom cap (ring 0)
        let bot_center: Vec3 = rings[0].iter().copied().sum::<Vec3>() / n_sides as f32;
        let bot_c_idx = self.vertices.len() as u32;
        self.vertices.push(GpuPolyVertex {
            pos: [bot_center.x, bot_center.y, bot_center.z, part_id],
            morph: [pivot.x, pivot.y, pivot.z, weight],
        });
        for i in 0..n_sides {
            let j = (i + 1) % n_sides;
            self.triangles.push(GpuPolyTri {
                i0: bot_c_idx,
                i1: base + j as u32,
                i2: base + i as u32,
                _pad: 0,
            });
        }

        // Top cap (last ring)
        let last_ring = rings.last().unwrap();
        let top_base = base + ((rings.len() - 1) * n_sides) as u32;
        let top_center: Vec3 = last_ring.iter().copied().sum::<Vec3>() / n_sides as f32;
        let top_c_idx = self.vertices.len() as u32;
        self.vertices.push(GpuPolyVertex {
            pos: [top_center.x, top_center.y, top_center.z, part_id],
            morph: [pivot.x, pivot.y, pivot.z, weight],
        });
        for i in 0..n_sides {
            let j = (i + 1) % n_sides;
            self.triangles.push(GpuPolyTri {
                i0: top_c_idx,
                i1: top_base + i as u32,
                i2: top_base + j as u32,
                _pad: 0,
            });
        }
    }

    /// Append a closed watertight axis-aligned box with optional bevel on top/bottom rings.
    fn push_beveled_box(
        &mut self,
        center: Vec3,
        half: Vec3,
        bevel: f32,
        part_id: f32,
        pivot: Vec3,
        weight: f32,
    ) {
        let bx = (half.x - bevel).max(half.x * 0.4);
        let bz = (half.z - bevel).max(half.z * 0.4);
        let y0 = center.y - half.y;
        let y1 = (center.y - half.y + bevel).min(center.y);
        let y2 = (center.y + half.y - bevel).max(center.y);
        let y3 = center.y + half.y;

        let rect = |rx: f32, rz: f32, y: f32| -> Vec<Vec3> {
            vec![
                Vec3::new(center.x - rx, y, center.z - rz),
                Vec3::new(center.x + rx, y, center.z - rz),
                Vec3::new(center.x + rx, y, center.z + rz),
                Vec3::new(center.x - rx, y, center.z + rz),
            ]
        };

        let rings = vec![
            rect(bx, bz, y0),
            rect(half.x, half.z, y1),
            rect(half.x, half.z, y2),
            rect(bx, bz, y3),
        ];
        self.push_closed_loft(&rings, part_id, pivot, weight);
    }

    /// Append a closed watertight cylinder along the Z axis (e.g. engine nacelles).
    fn push_cylinder_z(
        &mut self,
        center_xy: (f32, f32),
        z_start: f32,
        z_end: f32,
        r_start: f32,
        r_end: f32,
        sides: usize,
        part_id: f32,
        pivot: Vec3,
        weight: f32,
    ) {
        let make_ring = |z: f32, r: f32| -> Vec<Vec3> {
            (0..sides)
                .map(|i| {
                    let a = TAU * (i as f32) / (sides as f32);
                    Vec3::new(center_xy.0 + a.cos() * r, center_xy.1 + a.sin() * r, z)
                })
                .collect()
        };
        let rings = vec![
            make_ring(z_start, r_start),
            make_ring(z_start + (z_end - z_start) * 0.2, r_start * 1.08),
            make_ring(z_start + (z_end - z_start) * 0.85, r_end * 1.05),
            make_ring(z_end, r_end),
        ];
        self.push_closed_loft(&rings, part_id, pivot, weight);
    }
}

/// 1. Watertight (2,3) Trefoil Torus Knot (~4,096 triangles)
pub fn build_trefoil_knot() -> PolyMesh {
    const SEGMENTS: usize = 128;
    const RING_SIDES: usize = 16;
    const TUBE_RADIUS: f32 = 0.24;

    let mut mesh = PolyMesh::new("Trefoil Knot", PolyModelPreset::TrefoilKnot);

    let knot_pos = |u: f32| -> Vec3 {
        let x = u.sin() + 2.0 * (2.0 * u).sin();
        let y = u.cos() - 2.0 * (2.0 * u).cos();
        let z = -(3.0 * u).sin();
        // Normalize raw trefoil (max radius ~3.0) into ~[-0.78, 0.78]
        Vec3::new(x, z * 1.25, y) * 0.255
    };

    // Build parallel-transported Frenet-like frames to avoid twist seams
    let mut centers = Vec::with_capacity(SEGMENTS);
    let mut tangents = Vec::with_capacity(SEGMENTS);
    for i in 0..SEGMENTS {
        let u = TAU * (i as f32) / (SEGMENTS as f32);
        let eps = 0.002;
        let p = knot_pos(u);
        let t = (knot_pos(u + eps) - knot_pos(u - eps)).normalize();
        centers.push(p);
        tangents.push(t);
    }

    let mut normals = vec![Vec3::ZERO; SEGMENTS];
    let mut n = {
        let up = if tangents[0].y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        tangents[0].cross(up).normalize()
    };
    normals[0] = n;
    for i in 1..SEGMENTS {
        let prev_t = tangents[i - 1];
        let curr_t = tangents[i];
        let rot = Quat::from_rotation_arc(prev_t, curr_t);
        n = (rot * n).normalize();
        // Re-orthogonalize
        n = (n - curr_t * n.dot(curr_t)).normalize();
        normals[i] = n;
    }

    // Close total holonomy twist smoothly across the loop so ring SEGMENTS-1 meets ring 0 seamlessly
    let rot_close = Quat::from_rotation_arc(tangents[SEGMENTS - 1], tangents[0]);
    let n_wrapped = (rot_close * normals[SEGMENTS - 1]).normalize();
    let b0 = tangents[0].cross(normals[0]).normalize();
    let twist_err = n_wrapped.dot(b0).atan2(n_wrapped.dot(normals[0]));

    for i in 0..SEGMENTS {
        let frac = (i as f32) / (SEGMENTS as f32);
        let corr = -twist_err * frac;
        let t = tangents[i];
        let base_n = normals[i];
        let base_b = t.cross(base_n).normalize();
        let n_i = (base_n * corr.cos() + base_b * corr.sin()).normalize();
        let b_i = t.cross(n_i).normalize();
        let c = centers[i];

        for j in 0..RING_SIDES {
            let v = TAU * (j as f32) / (RING_SIDES as f32);
            let radial = (n_i * v.cos() + b_i * v.sin()).normalize();
            let p = c + radial * TUBE_RADIUS;
            mesh.vertices.push(GpuPolyVertex {
                pos: [p.x, p.y, p.z, frac],
                morph: [radial.x, radial.y, radial.z, 1.0],
            });
        }
    }

    for i in 0..SEGMENTS {
        let i_next = (i + 1) % SEGMENTS;
        let r0 = (i * RING_SIDES) as u32;
        let r1 = (i_next * RING_SIDES) as u32;
        for j in 0..RING_SIDES {
            let j_next = (j + 1) % RING_SIDES;
            let a = r0 + j as u32;
            let b = r0 + j_next as u32;
            let c = r1 + j_next as u32;
            let d = r1 + j as u32;
            mesh.triangles.push(GpuPolyTri { i0: a, i1: c, i2: b, _pad: 0 });
            mesh.triangles.push(GpuPolyTri { i0: a, i1: d, i2: c, _pad: 0 });
        }
    }

    mesh
}

/// 2. Watertight Polygonal Sci-Fi Starfighter (non-overlapping fuselage, swept wings, nacelles, tail)
pub fn build_starfighter() -> PolyMesh {
    let mut mesh = PolyMesh::new("Starfighter", PolyModelPreset::Starfighter);

    // A) Sculpted octagonal fuselage along Z (+Z = nose, -Z = tail), max |x| = 0.21
    let fuselage_stations: &[(f32, f32, f32, f32)] = &[
        // (z, half_w, top_y, bot_y)
        (-0.82, 0.14, 0.10, -0.09),
        (-0.55, 0.21, 0.14, -0.11),
        (-0.12, 0.21, 0.16, -0.12),
        (0.18, 0.18, 0.24, -0.11), // raised cockpit canopy
        (0.45, 0.14, 0.14, -0.09),
        (0.75, 0.08, 0.06, -0.05),
        (0.96, 0.025, 0.02, -0.02), // sharp nose tip
    ];
    let fuselage_rings: Vec<Vec<Vec3>> = fuselage_stations
        .iter()
        .map(|&(z, hw, ty, by)| {
            let cy = 0.5 * (ty + by);
            let hy = 0.5 * (ty - by);
            vec![
                Vec3::new(-hw, cy - hy * 0.35, z),
                Vec3::new(-hw * 0.55, by, z),
                Vec3::new(hw * 0.55, by, z),
                Vec3::new(hw, cy - hy * 0.35, z),
                Vec3::new(hw, cy + hy * 0.35, z),
                Vec3::new(hw * 0.55, ty, z),
                Vec3::new(-hw * 0.55, ty, z),
                Vec3::new(-hw, cy + hy * 0.35, z),
            ]
        })
        .collect();
    mesh.push_closed_loft(&fuselage_rings, 0.0, Vec3::ZERO, 0.0);

    // B) Left & Right swept delta wings (strictly outside fuselage |x| >= 0.23, zero overlap!)
    for &side in &[-1.0f32, 1.0f32] {
        let part_id = if side < 0.0 { 1.0 } else { 2.0 };
        let pivot = Vec3::new(side * 0.23, 0.0, -0.10);

        let wing_sections: &[(f32, f32, f32, f32)] = &[
            // (dist_x, z_back, z_front, half_thick_y)
            (0.23, -0.58, 0.22, 0.055),
            (0.48, -0.62, 0.04, 0.048),
            (0.76, -0.66, -0.16, 0.040),
            (0.96, -0.68, -0.34, 0.032),
        ];

        let mut rings = Vec::new();
        let mut weights = Vec::new();
        for &(dx, zb, zf, ht) in wing_sections {
            let x = side * dx;
            let z_mid = 0.5 * (zb + zf);
            let mut ring = vec![
                Vec3::new(x, -ht * 0.7, zb),
                Vec3::new(x, -ht, z_mid),
                Vec3::new(x, -ht * 0.6, zf),
                Vec3::new(x, ht * 0.6, zf),
                Vec3::new(x, ht, z_mid),
                Vec3::new(x, ht * 0.7, zb),
            ];
            if side < 0.0 {
                ring.reverse();
            }
            rings.push(ring);
            weights.push(((dx - 0.23) / (0.96 - 0.23)).clamp(0.0, 1.0));
        }
        // Assign per-ring weight so wing root stays fixed outside fuselage while wingtips sweep
        let n_sides = rings[0].len();
        let base = mesh.vertices.len() as u32;
        for (r_idx, ring) in rings.iter().enumerate() {
            let w = weights[r_idx];
            for &p in ring {
                mesh.vertices.push(GpuPolyVertex {
                    pos: [p.x, p.y, p.z, part_id],
                    morph: [pivot.x, pivot.y, pivot.z, w],
                });
            }
        }
        for r in 0..(rings.len() - 1) {
            let r0 = base + (r * n_sides) as u32;
            let r1 = base + ((r + 1) * n_sides) as u32;
            for i in 0..n_sides {
                let j = (i + 1) % n_sides;
                let a = r0 + i as u32;
                let b = r0 + j as u32;
                let c = r1 + j as u32;
                let d = r1 + i as u32;
                mesh.triangles.push(GpuPolyTri { i0: a, i1: b, i2: c, _pad: 0 });
                mesh.triangles.push(GpuPolyTri { i0: a, i1: c, i2: d, _pad: 0 });
            }
        }
        let bot_center: Vec3 = rings[0].iter().copied().sum::<Vec3>() / n_sides as f32;
        let bot_c_idx = mesh.vertices.len() as u32;
        mesh.vertices.push(GpuPolyVertex {
            pos: [bot_center.x, bot_center.y, bot_center.z, part_id],
            morph: [pivot.x, pivot.y, pivot.z, weights[0]],
        });
        for i in 0..n_sides {
            let j = (i + 1) % n_sides;
            mesh.triangles.push(GpuPolyTri {
                i0: bot_c_idx,
                i1: base + j as u32,
                i2: base + i as u32,
                _pad: 0,
            });
        }
        let last_ring = rings.last().unwrap();
        let top_base = base + ((rings.len() - 1) * n_sides) as u32;
        let top_center: Vec3 = last_ring.iter().copied().sum::<Vec3>() / n_sides as f32;
        let top_c_idx = mesh.vertices.len() as u32;
        mesh.vertices.push(GpuPolyVertex {
            pos: [top_center.x, top_center.y, top_center.z, part_id],
            morph: [pivot.x, pivot.y, pivot.z, *weights.last().unwrap()],
        });
        for i in 0..n_sides {
            let j = (i + 1) % n_sides;
            mesh.triangles.push(GpuPolyTri {
                i0: top_c_idx,
                i1: top_base + i as u32,
                i2: top_base + j as u32,
                _pad: 0,
            });
        }
    }

    // C) Twin engine nacelles cleanly mounted underneath/behind fuselage (y <= -0.145, zero overlap!)
    for &side in &[-1.0f32, 1.0f32] {
        mesh.push_cylinder_z(
            (side * 0.14, -0.205),
            -0.88,
            -0.24,
            0.078,
            0.068,
            12,
            3.0,
            Vec3::ZERO,
            1.0,
        );
    }

    // D) Dorsal vertical tail fin cleanly above aft fuselage (y >= 0.175, zero overlap!)
    let fin_rings = vec![
        vec![
            Vec3::new(-0.04, 0.175, -0.78),
            Vec3::new(0.04, 0.175, -0.78),
            Vec3::new(0.04, 0.175, -0.26),
            Vec3::new(-0.04, 0.175, -0.26),
        ],
        vec![
            Vec3::new(-0.032, 0.34, -0.82),
            Vec3::new(0.032, 0.34, -0.82),
            Vec3::new(0.032, 0.34, -0.44),
            Vec3::new(-0.032, 0.34, -0.44),
        ],
        vec![
            Vec3::new(-0.025, 0.50, -0.86),
            Vec3::new(0.025, 0.50, -0.86),
            Vec3::new(0.025, 0.50, -0.62),
            Vec3::new(-0.025, 0.50, -0.62),
        ],
    ];
    mesh.push_closed_loft(&fin_rings, 3.0, Vec3::ZERO, 0.5);

    mesh
}

/// 3. Watertight Articulated Walking Mech / Robot (zero self-intersection across full stride!)
pub fn build_walking_mech() -> PolyMesh {
    let mut mesh = PolyMesh::new("Walking Mech", PolyModelPreset::WalkingMech);

    // A) Part 0: Continuous armored Pelvis -> Waist -> Chest -> Backpack torso (y in [-0.12, 0.44])
    let torso_stations: &[(f32, f32, f32)] = &[
        // (y, half_x, half_z)
        (-0.12, 0.21, 0.14), // pelvis bottom
        (-0.02, 0.24, 0.16), // pelvis upper
        (0.06, 0.17, 0.13),  // armored waist
        (0.16, 0.28, 0.19),  // lower chest
        (0.36, 0.30, 0.21),  // broad upper chest
        (0.44, 0.22, 0.16),  // shoulder deck
    ];
    let torso_rings: Vec<Vec<Vec3>> = torso_stations
        .iter()
        .map(|&(y, hx, hz)| {
            vec![
                Vec3::new(-hx, y, -hz * 0.7),
                Vec3::new(-hx * 0.7, y, -hz),
                Vec3::new(hx * 0.7, y, -hz),
                Vec3::new(hx, y, -hz * 0.7),
                Vec3::new(hx, y, hz * 0.7),
                Vec3::new(hx * 0.7, y, hz),
                Vec3::new(-hx * 0.7, y, hz),
                Vec3::new(-hx, y, hz * 0.7),
            ]
        })
        .collect();
    mesh.push_closed_loft(&torso_rings, 0.0, Vec3::ZERO, 0.0);

    // Reactor backpack cleanly behind chest (z <= -0.23, zero overlap!)
    mesh.push_beveled_box(
        Vec3::new(0.0, 0.24, -0.30),
        Vec3::new(0.18, 0.16, 0.075),
        0.025,
        0.0,
        Vec3::ZERO,
        0.0,
    );

    // B) Part 1: Armored Head + Visor cleanly above torso (y >= 0.48, pivot at neck (0, 0.46, 0))
    let head_pivot = Vec3::new(0.0, 0.46, 0.0);
    mesh.push_beveled_box(
        Vec3::new(0.0, 0.62, 0.01),
        Vec3::new(0.15, 0.14, 0.15),
        0.035,
        1.0,
        head_pivot,
        1.0,
    );
    // Head crest antenna fin (cleanly above head, y >= 0.775)
    mesh.push_beveled_box(
        Vec3::new(0.0, 0.83, -0.02),
        Vec3::new(0.035, 0.055, 0.10),
        0.01,
        1.0,
        head_pivot,
        1.0,
    );

    // C) Part 2 (Left Leg) & Part 3 (Right Leg):
    // Hip pivot at (±0.155, -0.14, 0.0); leg top starts at y = -0.20 so even at ±30 deg swing it stays below pelvis!
    for &(side, part_id) in &[(-1.0f32, 2.0f32), (1.0f32, 3.0f32)] {
        let x = side * 0.155;
        let hip_pivot = Vec3::new(x, -0.14, 0.0);
        let leg_stations: &[(f32, f32, f32, f32)] = &[
            // (y, z_off, half_x, half_z)
            (-0.92, 0.04, 0.115, 0.165), // heavy armored boot sole
            (-0.80, 0.02, 0.110, 0.145), // boot upper
            (-0.74, -0.01, 0.088, 0.095), // ankle
            (-0.52, -0.01, 0.102, 0.110), // shin armor
            (-0.44, 0.01, 0.092, 0.100),  // knee joint
            (-0.28, 0.0, 0.105, 0.105),   // thigh armor
            (-0.20, 0.0, 0.065, 0.065),   // rounded hip cap (strictly below pelvis!)
        ];
        let leg_rings: Vec<Vec<Vec3>> = leg_stations
            .iter()
            .map(|&(y, zo, hx, hz)| {
                vec![
                    Vec3::new(x - hx, y, zo - hz * 0.7),
                    Vec3::new(x - hx * 0.7, y, zo - hz),
                    Vec3::new(x + hx * 0.7, y, zo - hz),
                    Vec3::new(x + hx, y, zo - hz * 0.7),
                    Vec3::new(x + hx, y, zo + hz * 0.7),
                    Vec3::new(x + hx * 0.7, y, zo + hz),
                    Vec3::new(x - hx * 0.7, y, zo + hz),
                    Vec3::new(x - hx, y, zo + hz * 0.7),
                ]
            })
            .collect();
        mesh.push_closed_loft(&leg_rings, part_id, hip_pivot, 1.0);
    }

    // D) Part 4 (Left Arm) & Part 5 (Right Arm):
    // Mounted strictly outside chest (|x| >= 0.34, chest max |x| = 0.30 -> zero overlap!)
    for &(side, part_id) in &[(-1.0f32, 4.0f32), (1.0f32, 5.0f32)] {
        let ax = side * 0.42;
        let shoulder_pivot = Vec3::new(ax, 0.32, 0.0);
        let arm_stations: &[(f32, f32, f32, f32)] = &[
            // (y, z_off, half_x, half_z)
            (-0.24, 0.07, 0.082, 0.115), // forearm cannon / fist
            (-0.08, 0.04, 0.088, 0.098), // forearm armor
            (0.06, 0.01, 0.074, 0.082),  // elbow
            (0.24, 0.0, 0.082, 0.088),   // upper arm
            (0.40, 0.0, 0.105, 0.120),   // heavy shoulder pauldron
            (0.46, 0.0, 0.075, 0.085),   // pauldron bevel top
        ];
        let arm_rings: Vec<Vec<Vec3>> = arm_stations
            .iter()
            .map(|&(y, zo, hx, hz)| {
                vec![
                    Vec3::new(ax - hx, y, zo - hz * 0.7),
                    Vec3::new(ax - hx * 0.7, y, zo - hz),
                    Vec3::new(ax + hx * 0.7, y, zo - hz),
                    Vec3::new(ax + hx, y, zo - hz * 0.7),
                    Vec3::new(ax + hx, y, zo + hz * 0.7),
                    Vec3::new(ax + hx * 0.7, y, zo + hz),
                    Vec3::new(ax - hx * 0.7, y, zo + hz),
                    Vec3::new(ax - hx, y, zo + hz * 0.7),
                ]
            })
            .collect();
        mesh.push_closed_loft(&arm_rings, part_id, shoulder_pivot, 1.0);
    }

    mesh
}

/// 4. Watertight Morphing Polyhedron (3-level subdivided icosphere = 1,280 tris or 4-level = 5,120 tris)
///    Smoothly morphs between faceted cube, 12-point stellated crystal star, and fluted organic sculpture.
pub fn build_morph_polyhedron() -> PolyMesh {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let ico_verts: Vec<Vec3> = vec![
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalize())
    .collect();

    let mut verts = ico_verts.clone();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    // 3 subdivisions -> 20 * 64 = 1,280 triangles; 4 subdivisions -> 5,120 triangles
    for _ in 0..4 {
        let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);

        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            midpoint_cache.insert(key, idx);
            idx
        };

        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut mesh = PolyMesh::new("Morph Crystal", PolyModelPreset::MorphPolyhedron);
    mesh.vertices.reserve(verts.len());
    for &p in &verts {
        // Compute 12-spike stellated star target based on maximum dot product with the 12 icosahedron poles
        let mut max_dot = 0.0f32;
        for &pole in &ico_verts {
            max_dot = max_dot.max(p.dot(pole));
        }
        let spike = max_dot.max(0.0).powf(6.0);
        let star_r = 0.48 + 0.62 * spike;
        let star = p * star_r;
        let base_p = p * 0.85;

        mesh.vertices.push(GpuPolyVertex {
            pos: [base_p.x, base_p.y, base_p.z, 0.0],
            morph: [star.x, star.y, star.z, 1.0],
        });
    }

    mesh.triangles = tris
        .into_iter()
        .map(|[i0, i1, i2]| GpuPolyTri { i0, i1, i2, _pad: 0 })
        .collect();

    mesh
}

/// 5. High-Poly Watertight Cratered Moon (6-level subdivided icosphere = 81,920 tris, 40,962 verts)
///    Multi-scale lunar impact basins, parabolic crater bowls, raised ejecta rims, central peaks,
///    and rocky highland regolith micro-relief.
pub fn build_cratered_moon() -> PolyMesh {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut verts: Vec<Vec3> = vec![
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalize())
    .collect();

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    // 6 subdivisions -> 20 * 4^6 = 81,920 triangles, 40,962 vertices!
    for _ in 0..6 {
        let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
        let mut next_tris = Vec::with_capacity(tris.len() * 4);

        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            midpoint_cache.insert(key, idx);
            idx
        };

        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    #[derive(Clone, Copy)]
    struct Crater {
        dir: Vec3,
        radius: f32,      // angular radius in radians
        depth: f32,       // bowl depth
        rim_height: f32,  // raised ejecta rim height
        floor_flat: f32,  // flat floor clamp in [0, 1] (smaller = flatter maria floor)
        central_peak: f32,
    }

    // Deterministic xorshift RNG for reproducible, natural lunar crater catalog
    let mut seed: u64 = 0x4C55_4E41_525F_3131; // "LUNAR_11"
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let mut rand_unit_vec = |rng: &mut dyn FnMut() -> f32| -> Vec3 {
        let z = rng() * 2.0 - 1.0;
        let a = rng() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    };

    let mut craters = Vec::with_capacity(260);

    // 1) 6 Giant Impact Basins / Maria (Tycho/Clavius/Aitken scale, with dramatic rims & flat floors)
    let basin_dirs = [
        Vec3::new(0.75, 0.35, 0.56).normalize(),
        Vec3::new(-0.68, 0.42, 0.60).normalize(),
        Vec3::new(0.20, -0.78, 0.59).normalize(),
        Vec3::new(-0.35, -0.30, -0.89).normalize(),
        Vec3::new(0.62, -0.25, -0.74).normalize(),
        Vec3::new(-0.82, -0.45, -0.35).normalize(),
    ];
    for (i, &dir) in basin_dirs.iter().enumerate() {
        let radius = 0.34 + next_f32() * 0.16;
        craters.push(Crater {
            dir,
            radius,
            depth: 0.085 + next_f32() * 0.030,
            rim_height: 0.042 + next_f32() * 0.016,
            floor_flat: 0.55 + next_f32() * 0.15,
            central_peak: if i % 2 == 0 { 0.048 } else { 0.0 },
        });
    }

    // 2) 26 Major Craters (crisp deep bowls, sharp rims, many with central impact peaks)
    for i in 0..26 {
        let dir = rand_unit_vec(&mut next_f32);
        let radius = 0.13 + next_f32() * 0.14;
        craters.push(Crater {
            dir,
            radius,
            depth: 0.055 + (radius * 0.18),
            rim_height: 0.026 + (radius * 0.10),
            floor_flat: 0.72 + next_f32() * 0.18,
            central_peak: if radius > 0.19 && i % 2 == 0 {
                0.032
            } else {
                0.0
            },
        });
    }

    // 3) 68 Medium Craters (overlapping craters & terraced rims)
    for _ in 0..68 {
        let dir = rand_unit_vec(&mut next_f32);
        let radius = 0.058 + next_f32() * 0.068;
        craters.push(Crater {
            dir,
            radius,
            depth: 0.028 + radius * 0.24,
            rim_height: 0.013 + radius * 0.12,
            floor_flat: 0.85,
            central_peak: 0.0,
        });
    }

    // 4) 160 Small Micro-Craters (fine pockmarks visible up close and when scaled up with +)
    for _ in 0..160 {
        let dir = rand_unit_vec(&mut next_f32);
        let radius = 0.024 + next_f32() * 0.032;
        craters.push(Crater {
            dir,
            radius,
            depth: 0.012 + radius * 0.28,
            rim_height: 0.006 + radius * 0.13,
            floor_flat: 0.92,
            central_peak: 0.0,
        });
    }

    // Smooth maximum helper so flat basin floors blend smoothly into crater walls
    let smooth_max = |a: f32, b: f32, k: f32| -> f32 {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.max(b) + h * h * k * 0.25
    };

    // Evaluate full multi-scale lunar topography in parallel across all 40,962 vertices
    let gpu_verts: Vec<GpuPolyVertex> = verts
        .par_iter()
        .map(|&n| {
            // Subtle multi-octave highland ridge & regolith roughness
            let ridge1 = (n.x * 3.1 + n.y * 2.4).sin() * (n.z * 3.5 - n.x * 1.9).cos() * 0.024;
            let ridge2 =
                (n.y * 7.3 - n.z * 6.1).sin() * (n.x * 8.2 + n.y * 5.7).cos() * 0.011;
            let ridge3 =
                (n.x * 16.5 + n.z * 14.3).sin() * (n.y * 17.1 - n.x * 13.7).cos() * 0.0045;
            let mut disp = ridge1 + ridge2 + ridge3;

            for c in &craters {
                let cos_a = n.dot(c.dir).clamp(-1.0, 1.0);
                // Fast angular cutoff: skip craters further than 1.65 * radius away
                let max_ang = c.radius * 1.65;
                if cos_a < max_ang.cos() {
                    continue;
                }
                let ang = cos_a.acos();
                let d = ang / c.radius;

                // Parabolic crater bowl with smooth flat floor
                if d < 1.0 {
                    let raw_bowl = (d * d - 1.0) * c.depth;
                    let flat_floor = -c.floor_flat * c.depth;
                    disp += smooth_max(raw_bowl, flat_floor, c.depth * 0.22);

                    // Central impact rebound peak
                    if c.central_peak > 0.0 && d < 0.35 {
                        let pk = (-((d / 0.14) * (d / 0.14))).exp();
                        disp += c.central_peak * pk;
                    }
                }

                // Crisp raised ejecta rim peaking at d = 1.0
                if d > 0.65 && d < 1.65 {
                    let t = (d - 1.0) / if d < 1.0 { 0.16 } else { 0.26 };
                    disp += c.rim_height * (-t * t).exp();
                }
            }

            let disp_clamped = disp.clamp(-0.22, 0.16);
            let r = 0.88 + disp_clamped;
            let p = n * r;
            GpuPolyVertex {
                pos: [p.x, p.y, p.z, disp_clamped],
                morph: [n.x, n.y, n.z, 1.0],
            }
        })
        .collect();

    let mut mesh = PolyMesh::new("Cratered Moon", PolyModelPreset::CrateredMoon);
    mesh.vertices = gpu_verts;
    mesh.triangles = tris
        .into_iter()
        .map(|[i0, i1, i2]| GpuPolyTri { i0, i1, i2, _pad: 0 })
        .collect();

    mesh
}

/// Helper: build a subdivided icosphere with given subdivision level (`20 * 4^level` triangles).
fn build_icosphere_geometry(subdivisions: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut verts: Vec<Vec3> = vec![
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalize())
    .collect();

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions {
        let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 2);
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoint_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            midpoint_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    (verts, tris)
}

/// 6. Epic Planetary-Scale Two-Moon Giant Impact + 340 Power-Law Procedural Fragments (~74,880 tris)
///    - part_id 0: Primary Planetary Moon A (level 5 = 20,480 tris, r = 0.34, realistic shallow planetary craters)
///    - part_id 1: Impactor Planetary Moon B (level 4 = 5,120 tris, r = 0.20, realistic shallow planetary craters)
///    - part_id 2..341: 340 power-law rocky fragments (10 giant crust slabs + 42 medium boulders + 288 fine
///                      tidal-plume & spray meteorites) ripped from BOTH moons!
pub fn build_moon_collision() -> PolyMesh {
    let mut mesh = PolyMesh::new("Moon Collision", PolyModelPreset::MoonCollision);

    let mut seed: u64 = 0x5448_4549_415F_3033; // "THEIA_03"
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let mut rand_unit_vec = |rng: &mut dyn FnMut() -> f32| -> Vec3 {
        let z = rng() * 2.0 - 1.0;
        let a = rng() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    };

    // Procedural 3D hash / value noise for high-detail craggy asteroid & fractured crust geometry
    let hash3 = |ix: i32, iy: i32, iz: i32, s: u32| -> f32 {
        let mut h = (ix as u32).wrapping_mul(374_761_393)
            ^ (iy as u32).wrapping_mul(668_265_263)
            ^ (iz as u32).wrapping_mul(2_147_483_647)
            ^ s.wrapping_mul(1_597_334_677);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16_777_215.0
    };
    let noise3 = |p: Vec3, s: u32| -> f32 {
        let f = p.floor();
        let u = p - f;
        let uu = u * u * (Vec3::splat(3.0) - u * 2.0);
        let ix = f.x as i32;
        let iy = f.y as i32;
        let iz = f.z as i32;
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c000 = hash3(ix, iy, iz, s);
        let c100 = hash3(ix + 1, iy, iz, s);
        let c010 = hash3(ix, iy + 1, iz, s);
        let c110 = hash3(ix + 1, iy + 1, iz, s);
        let c001 = hash3(ix, iy, iz + 1, s);
        let c101 = hash3(ix + 1, iy, iz + 1, s);
        let c011 = hash3(ix, iy + 1, iz + 1, s);
        let c111 = hash3(ix + 1, iy + 1, iz + 1, s);
        let x00 = lerp(c000, c100, uu.x);
        let x10 = lerp(c010, c110, uu.x);
        let x01 = lerp(c001, c101, uu.x);
        let x11 = lerp(c011, c111, uu.x);
        lerp(lerp(x00, x10, uu.y), lerp(x01, x11, uu.y), uu.z) * 2.0 - 1.0
    };

    // Shared 12-plate planetary tectonic Voronoi field (MUST match `compute_voxelize.glsl`!)
    // Seed 1 (upper-front) & Seed 2 (lower-front-right) face the camera as hero delaminating continents!
    let tectonic_seeds: [Vec3; 12] = [
        Vec3::new( 0.78,  0.62, -0.02).normalize(), // 0: Impact zone
        Vec3::new(-0.15,  0.52, -0.84).normalize(), // 1: HERO peeling plate #1 (upper-front)
        Vec3::new( 0.42, -0.34, -0.84).normalize(), // 2: HERO peeling plate #2 (lower-front-right)
        Vec3::new(-0.78,  0.22, -0.58).normalize(), // 3: Left-front flank
        Vec3::new(-0.55, -0.68, -0.48).normalize(), // 4: Lower-left
        Vec3::new( 0.25,  0.94,  0.22).normalize(), // 5: North polar
        Vec3::new(-0.18, -0.95,  0.25).normalize(), // 6: South polar
        Vec3::new( 0.92, -0.25,  0.29).normalize(), // 7: Right-lower flank
        Vec3::new(-0.92,  0.28,  0.26).normalize(), // 8: Far-left
        Vec3::new( 0.35,  0.48,  0.80).normalize(), // 9: Upper-back
        Vec3::new(-0.38,  0.32,  0.87).normalize(), // 10: Mid-back
        Vec3::new(-0.22, -0.52,  0.82).normalize(), // 11: Antipodal back
    ];
    let tri_wave = |v: Vec3| -> Vec3 {
        Vec3::new(
            (v.x.rem_euclid(1.0) - 0.5).abs() * 4.0 - 1.0,
            (v.y.rem_euclid(1.0) - 0.5).abs() * 4.0 - 1.0,
            (v.z.rem_euclid(1.0) - 0.5).abs() * 4.0 - 1.0,
        )
    };
    let jagged_warp = |m: Vec3| -> Vec3 {
        let w1 = tri_wave(m * 1.85 + Vec3::new(0.17, 0.53, 0.89));
        let w2 = tri_wave(Vec3::new(m.y, m.z, m.x) * 4.10 + Vec3::new(0.41, 0.13, 0.77));
        (m + w1 * 0.072 + w2 * 0.026).normalize()
    };
    let tectonic_plate_id = |m: Vec3| -> (usize, f32) {
        let mw = jagged_warp(m);
        let mut best_id = 0usize;
        let mut best_dot = -2.0f32;
        let mut second_dot = -2.0f32;
        for (i, &s) in tectonic_seeds.iter().enumerate() {
            let d = mw.dot(s);
            if d > best_dot {
                second_dot = best_dot;
                best_dot = d;
                best_id = i;
            } else if d > second_dot {
                second_dot = d;
            }
        }
        let d1 = best_dot.clamp(-1.0, 1.0).acos();
        let d2 = second_dot.clamp(-1.0, 1.0).acos();
        (best_id, d2 - d1)
    };

    // Helper: realistic planetary-scale moon (smooth spherical silhouette, shallow crisp craters & broad maria!)
    // Returns its generated crater list so detaching tectonic plates share the exact same outer lunar relief!
    let append_planetary_moon = |mesh: &mut PolyMesh,
                                 subdivs: usize,
                                 base_r: f32,
                                 part_id: f32,
                                 crater_count: usize,
                                 rng: &mut dyn FnMut() -> f32|
     -> Vec<(Vec3, f32, f32, f32)> {
        let (unit_verts, tris) = build_icosphere_geometry(subdivs);

        let mut craters: Vec<(Vec3, f32, f32, f32)> = Vec::with_capacity(crater_count);
        for i in 0..crater_count {
            let z = rng() * 2.0 - 1.0;
            let a = rng() * TAU;
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let dir = Vec3::new(r_xy * a.cos(), z, r_xy * a.sin());
            // Planetary proportions: broad shallow maria basins + fine crisp craters (not potato-lumpy!)
            let (rad, depth, rim) = if i < 6 {
                (0.32 + rng() * 0.22, 0.036, 0.018)
            } else if i < 28 {
                (0.10 + rng() * 0.11, 0.028, 0.013)
            } else {
                (0.032 + rng() * 0.052, 0.015, 0.007)
            };
            craters.push((dir, rad, depth, rim));
        }

        let base_v = mesh.vertices.len() as u32;
        let gpu_verts: Vec<GpuPolyVertex> = unit_verts
            .par_iter()
            .map(|&n| {
                let mut disp = (n.x * 3.8 + n.y * 2.9).sin() * (n.z * 3.4 - n.x * 2.5).cos() * 0.010
                    + (n.y * 9.2 - n.z * 7.4).sin() * (n.x * 8.6 + n.y * 6.8).cos() * 0.0045;
                for &(cdir, crad, cdepth, crim) in &craters {
                    let cos_a = n.dot(cdir).clamp(-1.0, 1.0);
                    if cos_a < (crad * 1.55).cos() {
                        continue;
                    }
                    let d = cos_a.acos() / crad;
                    if d < 1.0 {
                        disp += ((d * d - 1.0) * cdepth).max(-0.72 * cdepth);
                    }
                    if d > 0.70 && d < 1.55 {
                        let t = (d - 1.0) / if d < 1.0 { 0.14 } else { 0.24 };
                        disp += crim * (-t * t).exp();
                    }
                }
                let r = base_r * (1.0 + disp.clamp(-0.08, 0.06));
                let p = n * r;
                GpuPolyVertex {
                    pos: [p.x, p.y, p.z, part_id],
                    morph: [n.x, n.y, n.z, 1.0],
                }
            })
            .collect();

        mesh.vertices.extend(gpu_verts);
        for [i0, i1, i2] in tris {
            mesh.triangles.push(GpuPolyTri {
                i0: base_v + i0,
                i1: base_v + i1,
                i2: base_v + i2,
                _pad: 0,
            });
        }
        craters
    };

    // 1. Primary Planetary Moon A (part_id = 0, subdiv 6 = 81,920 tris, r = 0.34)
    //    High-res tessellation enables razor-sharp 3D carved tectonic chasms & vertical fracture cliffs!
    let moon_a_craters = append_planetary_moon(&mut mesh, 6, 0.34, 0.0, 96, &mut next_f32);

    // 2. Impactor Planetary Moon B (part_id = 1, subdiv 6 = 81,920 tris, r = 0.20)
    //    Full high-res tessellation eliminates hexagonal crater faceting at any zoom magnification
    //    and enables razor-sharp shattered cross-section & deep tectonic fissure cliffs!
    let _ = append_planetary_moon(&mut mesh, 6, 0.20, 1.0, 72, &mut next_f32);

    // 2b. TWO HERO DETACHING TECTONIC CRUST PLATES (pid = 342 & pid = 343):
    //     Watertight extruded spherical continental slabs cut directly from Moon A's exact jagged
    //     Voronoi plate cells (Seed 1 & Seed 2) with cratered outer crust, jagged vertical cliff
    //     edges, and rough fractured basalt underside (r_bot = 0.292 -> zero overlap with Moon A's
    //     0.256 recessed magma basin!).
    {
        let (plate_uv, plate_tris) = build_icosphere_geometry(5);
        for &(target_plate, plate_pid) in &[(1usize, 342.0f32), (2usize, 343.0f32)] {
            let plate_center = tectonic_seeds[target_plate];

            // Select every triangle whose centroid lies cleanly inside `target_plate` with a tiny
            // hairline fracture margin (`edge_gap > 0.030`) so blazing magma shines around the rim!
            let mut sel_tris: Vec<[u32; 3]> = Vec::new();
            for &[a, b, c] in &plate_tris {
                let centroid = (plate_uv[a as usize] + plate_uv[b as usize] + plate_uv[c as usize])
                    .normalize();
                let (pid_c, gap_c) = tectonic_plate_id(centroid);
                if pid_c == target_plate && gap_c > 0.030 {
                    sel_tris.push([a, b, c]);
                }
            }

            // Build directed half-edge set to identify every perimeter boundary edge for manifold sidewalls
            let mut half_edges: std::collections::HashSet<(u32, u32)> =
                std::collections::HashSet::with_capacity(sel_tris.len() * 3);
            for &[a, b, c] in &sel_tris {
                half_edges.insert((a, b));
                half_edges.insert((b, c));
                half_edges.insert((c, a));
            }

            let mut top_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            let mut bot_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            let mut get_vert_pair = |orig_idx: u32, mesh: &mut PolyMesh| -> (u32, u32) {
                if let (Some(&t_i), Some(&b_i)) = (top_map.get(&orig_idx), bot_map.get(&orig_idx)) {
                    return (t_i, b_i);
                }
                let n = plate_uv[orig_idx as usize];
                // Match Moon A's exact cratered outer surface relief
                let mut disp = (n.x * 3.8 + n.y * 2.9).sin() * (n.z * 3.4 - n.x * 2.5).cos() * 0.010
                    + (n.y * 9.2 - n.z * 7.4).sin() * (n.x * 8.6 + n.y * 6.8).cos() * 0.0045;
                for &(cdir, crad, cdepth, crim) in &moon_a_craters {
                    let cos_a = n.dot(cdir).clamp(-1.0, 1.0);
                    if cos_a < (crad * 1.55).cos() {
                        continue;
                    }
                    let d = cos_a.acos() / crad;
                    if d < 1.0 {
                        disp += ((d * d - 1.0) * cdepth).max(-0.72 * cdepth);
                    }
                    if d > 0.70 && d < 1.55 {
                        let t = (d - 1.0) / if d < 1.0 { 0.14 } else { 0.24 };
                        disp += crim * (-t * t).exp();
                    }
                }
                let r_top = 0.342 * (1.0 + disp.clamp(-0.08, 0.06));
                // Rough fractured jagged mantle underside at r_bot ~ 0.292..0.308 (thick solid continental crust!)
                let rough = tri_wave(n * 6.5 + Vec3::splat(target_plate as f32 * 0.37)).x * 0.008;
                let r_bot = 0.294 + rough;

                let p_top = n * r_top;
                let p_bot = n * r_bot;
                let t_idx = mesh.vertices.len() as u32;
                mesh.vertices.push(GpuPolyVertex {
                    pos: [p_top.x, p_top.y, p_top.z, plate_pid],
                    morph: [plate_center.x, plate_center.y, plate_center.z, 1.0],
                });
                let b_idx = mesh.vertices.len() as u32;
                mesh.vertices.push(GpuPolyVertex {
                    pos: [p_bot.x, p_bot.y, p_bot.z, plate_pid],
                    morph: [plate_center.x, plate_center.y, plate_center.z, 0.0],
                });
                top_map.insert(orig_idx, t_idx);
                bot_map.insert(orig_idx, b_idx);
                (t_idx, b_idx)
            };

            for &[a, b, c] in &sel_tris {
                let (at, ab) = get_vert_pair(a, &mut mesh);
                let (bt, bb) = get_vert_pair(b, &mut mesh);
                let (ct, cb) = get_vert_pair(c, &mut mesh);

                // Top crust surface (outward CCW)
                mesh.triangles.push(GpuPolyTri { i0: at, i1: bt, i2: ct, _pad: 0 });
                // Bottom fractured underside (inward CCW, reversed winding)
                mesh.triangles.push(GpuPolyTri { i0: ab, i1: cb, i2: bb, _pad: 0 });

                // Vertical fracture cliff sidewalls along every boundary edge (a->b with no twin b->a)
                for &(u, v, ut, ub, vt, vb) in &[
                    (a, b, at, ab, bt, bb),
                    (b, c, bt, bb, ct, cb),
                    (c, a, ct, cb, at, ab),
                ] {
                    if !half_edges.contains(&(v, u)) {
                        mesh.triangles.push(GpuPolyTri { i0: ut, i1: ub, i2: vb, _pad: 0 });
                        mesh.triangles.push(GpuPolyTri { i0: ut, i1: vb, i2: vt, _pad: 0 });
                    }
                }
            }
        }
    }

    // 2c. TINY ORBITAL SPACE STATION (pid = 344) orbiting Moon A for monumental planetary scale!
    //     10x smaller human-scale ISS / Lunar Gateway silhouette (wingspan ~0.0095 vs Moon A diam 0.68!):
    //     central habitat, twin docking trusses, 4 solar array wings, dorsal cupola + mast, ventral pod.
    //     All 10 watertight beveled sub-modules are strictly non-overlapping for exact XOR fill!
    {
        const STATION_PID: f32 = 344.0;
        const S: f32 = 0.10;
        let zero = Vec3::ZERO;
        // Central pressurized habitat spine
        mesh.push_beveled_box(Vec3::ZERO, Vec3::new(0.014, 0.0075, 0.0075) * S, 0.0022 * S, STATION_PID, zero, 1.0);
        // Port & starboard truss booms
        mesh.push_beveled_box(Vec3::new(-0.026, 0.0, 0.0) * S, Vec3::new(0.011, 0.0040, 0.0040) * S, 0.0010 * S, STATION_PID, zero, 1.0);
        mesh.push_beveled_box(Vec3::new( 0.026, 0.0, 0.0) * S, Vec3::new(0.011, 0.0040, 0.0040) * S, 0.0010 * S, STATION_PID, zero, 1.0);
        // 4 iconic long flat solar array wings
        mesh.push_beveled_box(Vec3::new(-0.027, 0.0,  0.028) * S, Vec3::new(0.0075, 0.0024, 0.0195) * S, 0.0005 * S, STATION_PID, zero, 1.0);
        mesh.push_beveled_box(Vec3::new(-0.027, 0.0, -0.028) * S, Vec3::new(0.0075, 0.0024, 0.0195) * S, 0.0005 * S, STATION_PID, zero, 1.0);
        mesh.push_beveled_box(Vec3::new( 0.027, 0.0,  0.028) * S, Vec3::new(0.0075, 0.0024, 0.0195) * S, 0.0005 * S, STATION_PID, zero, 1.0);
        mesh.push_beveled_box(Vec3::new( 0.027, 0.0, -0.028) * S, Vec3::new(0.0075, 0.0024, 0.0195) * S, 0.0005 * S, STATION_PID, zero, 1.0);
        // Dorsal observation cupola + comms mast
        mesh.push_beveled_box(Vec3::new(0.0,  0.0125, 0.0) * S, Vec3::new(0.0055, 0.0040, 0.0055) * S, 0.0014 * S, STATION_PID, zero, 1.0);
        mesh.push_beveled_box(Vec3::new(0.0,  0.0215, 0.0) * S, Vec3::new(0.0022, 0.0045, 0.0022) * S, 0.0005 * S, STATION_PID, zero, 1.0);
        // Ventral docked crew/supply capsule
        mesh.push_beveled_box(Vec3::new(0.0, -0.0125, 0.0) * S, Vec3::new(0.0050, 0.0040, 0.0050) * S, 0.0014 * S, STATION_PID, zero, 1.0);
    }

    // 3. 340 Power-Law Procedural Rocky Fragments (10 giant slabs + 42 medium boulders + 288 fine meteorites/dust!)
    //    Total debris: 10*1280 + 42*320 + 288*80 = 49,280 triangles (74,880 tris total in scene!)
    let (rock_hi_v, rock_hi_t) = build_icosphere_geometry(3);   // 642 verts, 1,280 tris (10 giant slabs)
    let (rock_med_v, rock_med_t) = build_icosphere_geometry(2); // 162 verts, 320 tris   (42 medium boulders)
    let (rock_fine_v, rock_fine_t) = build_icosphere_geometry(1); // 42 verts, 80 tris   (288 fine shards)

    // Oblique contact normal from Moon A to Moon B (upper-right shoulder grazing hit)
    let n_imp = Vec3::new(0.76, 0.62, 0.18).normalize();
    let tang1 = n_imp.cross(Vec3::Y).normalize();
    let tang2 = n_imp.cross(tang1).normalize();

    // Heavy planetary-scale Newtonian velocities (20s slow-motion epic timescale, matching `compute_voxelize.glsl`!)
    let v_a_in = Vec3::new(0.018, 0.006, 0.0);
    let v_b_in = Vec3::new(-0.26, -0.072, -0.022);
    let v_rel = v_b_in - v_a_in;
    let v_n = v_rel.dot(n_imp);
    let inv_m_a = 1.0 / 4.2f32;
    let inv_m_b = 1.0 / 1.0f32;
    let j_imp = -1.22 * v_n / (inv_m_a + inv_m_b);
    let v_a_post = v_a_in - n_imp * (j_imp * inv_m_a);
    let v_b_post = v_b_in + n_imp * (j_imp * inv_m_b * 0.66);
    let shear_dir = v_b_post.normalize();

    #[derive(Clone)]
    struct RockSpec {
        part_id: f32,
        lod: u8, // 2 = hi (1280 tris), 1 = med (320 tris), 0 = fine (80 tris)
        base_size: f32,
        stretch: Vec3,
        vel: Vec3,
        launch_delay: f32,
        rock_seed: u32,
        shear_planes: [(Vec3, f32); 4],
        micro_craters: [(Vec3, f32); 3],
    }

    // Index ranges (part_id = 2 + k):
    //   k =   0..6   (pid  2..7)   : 6 GIANT continental crust slabs from Moon A crater rim (lod=2)
    //   k =   6..24  (pid  8..25)  : 18 MEDIUM craggy boulders from Moon A crater walls (lod=1)
    //   k =  24..32  (pid 26..33)  : 8 ANTIPODAL spallation boulders from far side of Moon A (lod=1)
    //   k =  32..36  (pid 34..37)  : 4 GIANT shattered core slabs from Moon B (lod=2)
    //   k =  36..52  (pid 38..53)  : 16 MEDIUM Moon B wake boulders (lod=1)
    //   k =  52..152 (pid 54..153) : 100 FINE crater-curtain meteorites from Moon A (lod=0)
    //   k = 152..340 (pid 154..341): 188 FINE NASA-style spiral tidal plume & dust-trail shards from Moon B (lod=0)
    const NUM_DEBRIS: usize = 340;
    let mut specs = Vec::with_capacity(NUM_DEBRIS);

    for k in 0..NUM_DEBRIS {
        let part_id = 2.0 + k as f32;
        let is_giant_a = k < 6;
        let is_med_a = (6..24).contains(&k);
        let is_antipodal = (24..32).contains(&k);
        let is_giant_b = (32..36).contains(&k);
        let is_med_b = (36..52).contains(&k);
        let is_fine_a = (52..152).contains(&k);

        let lod = if is_giant_a || is_giant_b {
            2u8
        } else if is_med_a || is_antipodal || is_med_b {
            1u8
        } else {
            0u8
        };

        // True power-law size distribution: rare massive slabs vs hundreds of tiny meteorites!
        let base_size = if is_giant_a {
            0.036 + next_f32() * 0.022
        } else if is_giant_b {
            0.032 + next_f32() * 0.020
        } else if is_med_a || is_med_b {
            0.017 + next_f32() * 0.014
        } else if is_antipodal {
            0.016 + next_f32() * 0.012
        } else {
            // 288 tiny sharp meteorites & dust-ribbon fragments (makes the moons look COLOSSAL!)
            let u = next_f32();
            0.0075 + u * u * 0.0105
        };

        let stretch = if lod == 2 {
            Vec3::new(
                0.78 + next_f32() * 0.62,
                0.38 + next_f32() * 0.36, // flatter torn continental crust plates
                0.78 + next_f32() * 0.62,
            )
        } else {
            Vec3::new(
                0.55 + next_f32() * 0.85,
                0.48 + next_f32() * 0.80,
                0.55 + next_f32() * 0.85,
            )
        };

        let az = TAU * ((k as f32 * 0.61803399).fract()) + (next_f32() - 0.5) * 0.35;
        let cone_dir = (tang1 * az.cos() + tang2 * az.sin()).normalize();

        // Planetary slow-motion Newtonian velocities (in model units / sec, ZERO air drag!)
        let (vel, launch_delay) = if is_antipodal {
            // Spalls off the far back side of Moon A right when the slow seismic wave arrives (~4.5s)!
            let dir = (-n_imp * 0.90 + cone_dir * (0.25 + next_f32() * 0.42)).normalize();
            let spd = 0.055 + next_f32() * 0.065;
            (v_a_post + dir * spd, 4.2 + next_f32() * 1.1)
        } else if is_giant_a {
            // Huge Moon A crust slabs lifting slowly & ponderously from the expanding crater rim
            let dir = (cone_dir * 0.82 + n_imp * (0.35 + next_f32() * 0.45) + shear_dir * 0.18).normalize();
            let spd = 0.055 + next_f32() * 0.055;
            (v_a_post + dir * spd, 0.10 + next_f32() * 0.65)
        } else if is_med_a {
            // Medium Moon A crater-wall boulders
            let dir = (cone_dir * 0.85 + n_imp * (0.28 + next_f32() * 0.55) + shear_dir * 0.22).normalize();
            let spd = 0.075 + next_f32() * 0.085;
            (v_a_post + dir * spd, 0.05 + next_f32() * 0.85)
        } else if is_fine_a {
            // 100 fine meteorites forming an expanding conical ejecta curtain around Moon A's giant crater!
            let dir = (cone_dir * 0.88 + n_imp * (0.32 + next_f32() * 0.60) + shear_dir * 0.25).normalize();
            let spd = 0.085 + next_f32() * 0.165;
            (v_a_post + dir * spd, next_f32() * 1.15)
        } else if is_giant_b {
            // Giant sheared Moon B slabs carrying Moon B's heavy deflected momentum
            let scatter = (cone_dir * 0.65 + n_imp * (0.12 + next_f32() * 0.30)).normalize();
            let inherit = v_b_in.lerp(v_b_post, 0.45 + next_f32() * 0.45);
            let spd = 0.032 + next_f32() * 0.048;
            (inherit + scatter * spd, next_f32() * 0.55)
        } else if is_med_b {
            // Medium Moon B wake boulders
            let scatter = (cone_dir * 0.72 + n_imp * (0.15 + next_f32() * 0.45)).normalize();
            let inherit = v_b_in.lerp(v_b_post, 0.30 + next_f32() * 0.65) * (0.65 + next_f32() * 0.45);
            let spd = 0.055 + next_f32() * 0.095;
            (inherit + scatter * spd, next_f32() * 0.90)
        } else {
            // 188 fine NASA-style spiral tidal plume & streaming debris ribbon stretched across space!
            // Smooth velocity gradient along the plume creates a dramatic curving planetary debris tail!
            let frac = ((k - 152) as f32) / 188.0;
            let inherit = v_b_in.lerp(v_b_post, 0.20 + frac * 0.75) * (0.35 + frac * 0.85);
            let ribbon_spread = (cone_dir * (0.45 + next_f32() * 0.50)
                + n_imp * (-0.15 + next_f32() * 0.65)
                + rand_unit_vec(&mut next_f32) * 0.22)
                .normalize();
            let spd = 0.045 + next_f32() * 0.145;
            (inherit + ribbon_spread * spd, frac * 1.65 + next_f32() * 0.25)
        };

        let shear_planes = [
            (rand_unit_vec(&mut next_f32), 0.58 + next_f32() * 0.30),
            (rand_unit_vec(&mut next_f32), 0.58 + next_f32() * 0.30),
            (rand_unit_vec(&mut next_f32), 0.62 + next_f32() * 0.28),
            (rand_unit_vec(&mut next_f32), 0.64 + next_f32() * 0.28),
        ];
        let micro_craters = [
            (rand_unit_vec(&mut next_f32), 0.28 + next_f32() * 0.22),
            (rand_unit_vec(&mut next_f32), 0.22 + next_f32() * 0.18),
            (rand_unit_vec(&mut next_f32), 0.18 + next_f32() * 0.16),
        ];

        specs.push(RockSpec {
            part_id,
            lod,
            base_size,
            stretch,
            vel,
            launch_delay,
            rock_seed: (k as u32).wrapping_mul(7919).wrapping_add(1337),
            shear_planes,
            micro_craters,
        });
    }

    // Generate all 340 procedural rock meshes in parallel with rayon
    let generated_rocks: Vec<(Vec<GpuPolyVertex>, u8)> = specs
        .par_iter()
        .map(|spec| {
            let src_v = match spec.lod {
                2 => &rock_hi_v,
                1 => &rock_med_v,
                _ => &rock_fine_v,
            };
            let mut out_v = Vec::with_capacity(src_v.len());

            for &n in src_v {
                let f1 = noise3(n * 2.2, spec.rock_seed);
                let f2 = 1.0 - noise3(n * 4.7 + Vec3::splat(3.1), spec.rock_seed ^ 0xA5A5).abs();
                let mut r = 0.92 + 0.22 * f1 + 0.14 * (f2 - 0.5);
                if spec.lod >= 1 {
                    let f3 = noise3(n * 9.3 + Vec3::splat(7.4), spec.rock_seed ^ 0x5A5A);
                    r += 0.075 * f3;
                }
                if spec.lod == 2 {
                    let f4 = 1.0 - noise3(n * 16.5 + Vec3::splat(1.9), spec.rock_seed ^ 0xF00D).abs();
                    r += 0.038 * (f4 - 0.5);
                }

                for &(p_dir, cut) in &spec.shear_planes {
                    let proj = n.dot(p_dir);
                    if proj > cut {
                        let excess = proj - cut;
                        r *= (1.0 - excess * 0.92).max(0.42);
                    }
                }

                if spec.lod >= 1 {
                    for &(c_dir, c_rad) in &spec.micro_craters {
                        let cos_a = n.dot(c_dir).clamp(-1.0, 1.0);
                        if cos_a > (c_rad * 1.45).cos() {
                            let d = cos_a.acos() / c_rad;
                            if d < 1.0 {
                                r += (d * d - 1.0) * 0.14;
                            } else if d < 1.45 {
                                let rt = (d - 1.0) / 0.22;
                                r += 0.048 * (-rt * rt).exp();
                            }
                        }
                    }
                }

                let p = (n * spec.stretch) * (spec.base_size * r.clamp(0.38, 1.38));
                out_v.push(GpuPolyVertex {
                    pos: [p.x, p.y, p.z, spec.part_id],
                    morph: [spec.vel.x, spec.vel.y, spec.vel.z, spec.launch_delay],
                });
            }
            (out_v, spec.lod)
        })
        .collect();

    for (verts, lod) in generated_rocks {
        let base_v = mesh.vertices.len() as u32;
        mesh.vertices.extend(verts);
        let src_t = match lod {
            2 => &rock_hi_t,
            1 => &rock_med_t,
            _ => &rock_fine_t,
        };
        for &[i0, i1, i2] in src_t {
            mesh.triangles.push(GpuPolyTri {
                i0: base_v + i0,
                i1: base_v + i1,
                i2: base_v + i2,
                _pad: 0,
            });
        }
    }

    mesh
}

/// Load any Wavefront `.obj` polygonal 3D model, auto-centered and normalized into `[-0.90, 0.90]`.
pub fn load_obj_mesh(path: &str) -> Result<PolyMesh, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Failed to read OBJ '{}': {}", path, e))?;

    let mut raw_verts: Vec<Vec3> = Vec::new();
    let mut raw_tris: Vec<[u32; 3]> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                raw_verts.push(Vec3::new(x, y, z));
            }
            Some("f") => {
                let mut face_indices: Vec<u32> = Vec::new();
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
                    if let Ok(idx) = v_str.parse::<i64>() {
                        let resolved = if idx > 0 {
                            (idx - 1) as usize
                        } else if idx < 0 {
                            (raw_verts.len() as i64 + idx).max(0) as usize
                        } else {
                            continue;
                        };
                        if resolved < raw_verts.len() {
                            face_indices.push(resolved as u32);
                        }
                    }
                }
                // Fan-triangulate polygons (tris, quads, n-gons)
                if face_indices.len() >= 3 {
                    let v0 = face_indices[0];
                    for k in 1..(face_indices.len() - 1) {
                        raw_tris.push([v0, face_indices[k], face_indices[k + 1]]);
                    }
                }
            }
            _ => {}
        }
    }

    if raw_verts.is_empty() || raw_tris.is_empty() {
        return Err(format!("OBJ '{}' contains no valid vertices/faces", path));
    }

    let mut min_p = Vec3::splat(f32::MAX);
    let mut max_p = Vec3::splat(f32::MIN);
    for &v in &raw_verts {
        min_p = min_p.min(v);
        max_p = max_p.max(v);
    }
    let center = 0.5 * (min_p + max_p);
    let extent = (max_p - min_p).max_element().max(1e-5);
    let scale = 1.80 / extent; // fits inside [-0.90, 0.90]

    let file_name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("custom.obj")
        .to_string();

    let mut mesh = PolyMesh::new(format!("OBJ: {}", file_name), PolyModelPreset::CustomObj);
    mesh.vertices.reserve(raw_verts.len());
    for &v in &raw_verts {
        let p = (v - center) * scale;
        let dir = if p.length_squared() > 1e-6 {
            p.normalize()
        } else {
            Vec3::Y
        };
        let phase = (p.z.atan2(p.x) / TAU) + 0.5;
        mesh.vertices.push(GpuPolyVertex {
            pos: [p.x, p.y, p.z, phase],
            morph: [dir.x, dir.y, dir.z, 1.0],
        });
    }
    mesh.triangles = raw_tris
        .into_iter()
        .map(|[i0, i1, i2]| GpuPolyTri { i0, i1, i2, _pad: 0 })
        .collect();

    Ok(mesh)
}

pub fn build_preset_mesh(preset: PolyModelPreset) -> PolyMesh {
    match preset {
        PolyModelPreset::TrefoilKnot => build_trefoil_knot(),
        PolyModelPreset::Starfighter => build_starfighter(),
        PolyModelPreset::WalkingMech => build_walking_mech(),
        PolyModelPreset::MorphPolyhedron => build_morph_polyhedron(),
        PolyModelPreset::CrateredMoon => build_cratered_moon(),
        PolyModelPreset::MoonCollision => build_moon_collision(),
        PolyModelPreset::CustomObj => build_trefoil_knot(),
    }
}

/// Real-time GPU polygonal mesh voxelizer (`compute_voxelize_stage` + `compute_voxelize`).
pub struct MeshVoxelizerAnimation {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,

    stage_pipeline: Arc<ComputePipeline>,
    voxelize_pipeline: Arc<ComputePipeline>,

    vertex_buffer: Subbuffer<[GpuPolyVertex]>,
    tri_buffer: Subbuffer<[GpuPolyTri]>,
    tri_count: u32,
    vert_count: u32,
    mesh_name: String,
    preset: PolyModelPreset,
    scale_mul: f32,
    explicit_radius_voxels: Option<f32>,

    // Cached descriptor sets keyed by chunks_buffer pointer + mesh generation
    cached_stage_ds: Option<(usize, Arc<DescriptorSet>)>,
    cached_vox_ds: Option<(usize, u64, Arc<DescriptorSet>)>,
    mesh_generation: u64,
}

impl MeshVoxelizerAnimation {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        memory_allocator: Arc<StandardMemoryAllocator>,
        initial_mesh: &PolyMesh,
    ) -> Self {
        let stage_pipeline = Self::create_pipeline(
            device.clone(),
            compute_voxelize_stage::load(device.clone())
                .expect("Failed to load compute_voxelize_stage"),
        );
        let voxelize_pipeline = Self::create_pipeline(
            device.clone(),
            compute_voxelize::load(device.clone()).expect("Failed to load compute_voxelize"),
        );

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let (vertex_buffer, tri_buffer) = Self::upload_mesh_buffers(&memory_allocator, initial_mesh);

        Self {
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            stage_pipeline,
            voxelize_pipeline,
            vertex_buffer,
            tri_buffer,
            tri_count: initial_mesh.triangles.len() as u32,
            vert_count: initial_mesh.vertices.len() as u32,
            mesh_name: initial_mesh.name.clone(),
            preset: initial_mesh.preset,
            scale_mul: 1.0,
            explicit_radius_voxels: None,
            cached_stage_ds: None,
            cached_vox_ds: None,
            mesh_generation: 1,
        }
    }

    fn create_pipeline(
        device: Arc<Device>,
        shader: Arc<vulkano::shader::ShaderModule>,
    ) -> Arc<ComputePipeline> {
        let entry = shader.entry_point("main").unwrap();
        let stage = PipelineShaderStageCreateInfo::new(entry);
        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();
        ComputePipeline::new(
            device,
            None,
            ComputePipelineCreateInfo::stage_layout(stage, layout),
        )
        .unwrap()
    }

    fn upload_mesh_buffers(
        allocator: &Arc<StandardMemoryAllocator>,
        mesh: &PolyMesh,
    ) -> (Subbuffer<[GpuPolyVertex]>, Subbuffer<[GpuPolyTri]>) {
        let vertex_buffer = Buffer::from_iter(
            allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            mesh.vertices.iter().copied(),
        )
        .expect("Failed to create polygonal vertex buffer");

        let tri_buffer = Buffer::from_iter(
            allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            mesh.triangles.iter().copied(),
        )
        .expect("Failed to create polygonal triangle buffer");

        (vertex_buffer, tri_buffer)
    }

    pub fn set_mesh(&mut self, mesh: &PolyMesh) {
        let (vb, tb) = Self::upload_mesh_buffers(&self.memory_allocator, mesh);
        self.vertex_buffer = vb;
        self.tri_buffer = tb;
        self.tri_count = mesh.triangles.len() as u32;
        self.vert_count = mesh.vertices.len() as u32;
        self.mesh_name = mesh.name.clone();
        self.preset = mesh.preset;
        self.mesh_generation += 1;
        self.cached_vox_ds = None;
    }

    pub fn mesh_name(&self) -> &str {
        &self.mesh_name
    }

    pub fn tri_count(&self) -> u32 {
        self.tri_count
    }

    pub fn vert_count(&self) -> u32 {
        self.vert_count
    }

    pub fn preset(&self) -> PolyModelPreset {
        self.preset
    }

    pub fn scale(&self) -> f32 {
        self.scale_mul
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.scale_mul = scale.max(0.10);
    }

    /// Override the model radius directly in voxels (decoupled from chunk grid size
    /// so auto-expanding the chunk grid prevents any clipping while growing the model).
    pub fn set_radius_voxels(&mut self, radius: Option<f32>) {
        self.explicit_radius_voxels = radius.map(|r| r.max(8.0));
    }

    /// Compute exact 3D voxel-space positions of the Moon Collision impact crater, Moon A center,
    /// Moon B center (and Moon B's live scaled radius), plus current voxel scale radius.
    pub fn collision_impact_world_pos(
        &self,
        dims: &WorldDimensions,
        time: f32,
    ) -> (Vec3, Vec3, Vec3, f32, f32) {
        let model_mat = self.compute_model_matrix(dims, time);
        let wx = (dims.size_x * 32) as f32;
        let wy = (dims.size_y * 32) as f32;
        let wz = (dims.size_z * 32) as f32;
        let min_dim = wx.min(wy).min(wz);
        let scale_vox = match self.explicit_radius_voxels {
            Some(r) => r.max(8.0),
            None => (min_dim * 0.34 * self.scale_mul).max(8.0),
        };

        const CYCLE_LEN: f32 = 20.0;
        const IMPACT_T: f32 = 3.2;
        let t_sim = time.rem_euclid(CYCLE_LEN);
        let t_rel = t_sim - IMPACT_T;
        let dt = t_rel.max(0.0);

        let n_imp = Vec3::new(0.76, 0.62, 0.18).normalize();
        let a_hit = Vec3::new(-0.14, 0.02, 0.0);
        let b_hit = a_hit + n_imp * 0.51;
        let v_a_in = Vec3::new(0.018, 0.006, 0.0);
        let v_b_in = Vec3::new(-0.26, -0.072, -0.022);
        let v_n = (v_b_in - v_a_in).dot(n_imp);
        let inv_ma = 1.0 / 4.2f32;
        let j_imp = -1.22 * v_n / (inv_ma + 1.0);
        let v_a_post = v_a_in - n_imp * (j_imp * inv_ma);
        let v_b_post = v_b_in + n_imp * (j_imp * 0.66);

        let pos_a = if t_rel < 0.0 {
            a_hit + v_a_in * t_rel
        } else {
            a_hit + v_a_post * dt
        };
        let pos_b = if t_rel < 0.0 {
            b_hit + v_b_in * t_rel
        } else {
            let lin_b = b_hit + v_b_post * dt;
            let to_a = (pos_a - lin_b).normalize_or_zero();
            lin_b + to_a * (0.0042 * dt * dt)
        };
        let smooth_shrink = {
            let u = (dt / 1.4).clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            1.0 + (0.82 - 1.0) * s
        };
        let moon_b_radius_vox = scale_vox * 0.20 * smooth_shrink;

        // Track the rotated impact crater surface point on Moon A (slow heavy planetary rotation)
        let crater_dir = Quat::from_rotation_z(-0.065 * dt)
            * Quat::from_rotation_y((0.08 + 0.16) * dt)
            * n_imp;
        let local_imp = pos_a + crater_dir * 0.32;
        let world_imp = model_mat.transform_point3(local_imp);
        let world_moon_a = model_mat.transform_point3(pos_a);
        let world_moon_b = model_mat.transform_point3(pos_b);
        (world_imp, world_moon_a, world_moon_b, moon_b_radius_vox, scale_vox)
    }

    /// Compute minimum chunk grid dimensions `(rd_xz, rd_y)` guaranteed to contain the full
    /// deformed & orbiting model of `radius_voxels` without any boundary clipping.
    pub fn required_chunks_for_radius(radius_voxels: f32, min_xz: usize, min_y: usize) -> (usize, usize) {
        let needed_xz_voxels = radius_voxels * 2.85 + 24.0;
        let needed_y_voxels = radius_voxels * 2.75 + 24.0;
        let mut req_xz = ((needed_xz_voxels / 32.0).ceil() as usize).max(min_xz);
        let mut req_y = ((needed_y_voxels / 32.0).ceil() as usize).max(min_y);
        // Round up to even counts for clean symmetry & fewer reallocations while scaling
        if req_xz % 2 != 0 {
            req_xz += 1;
        }
        if req_y % 2 != 0 {
            req_y += 1;
        }
        (req_xz, req_y)
    }

    /// Compute animated rigid transform (motion path + 3D rotation + scale) into voxel grid coordinates.
    fn compute_model_matrix(&self, dims: &WorldDimensions, time: f32) -> Mat4 {
        let wx = (dims.size_x * 32) as f32;
        let wy = (dims.size_y * 32) as f32;
        let wz = (dims.size_z * 32) as f32;

        let min_dim = wx.min(wy).min(wz);
        let scale = match self.explicit_radius_voxels {
            Some(r) => r.max(8.0),
            None => (min_dim * 0.34 * self.scale_mul).max(8.0),
        };
        let orbit_x = (wx * 0.5 - scale * 1.25).max(0.0) * 0.60;
        let orbit_z = (wz * 0.5 - scale * 1.25).max(0.0) * 0.60;
        let lo_y = (scale * 1.15 + 6.0).min(wy * 0.50);
        let hi_y = (wy - scale * 1.15 - 4.0).max(wy * 0.50);
        let center_y = (wy * 0.51).clamp(lo_y, hi_y);
        let bob_amp = ((wy * 0.5 - scale * 1.22 - 6.0).max(0.0)) * 0.35;

        let (pos, rot) = match self.preset {
            PolyModelPreset::Starfighter => {
                // Smooth figure-8 flight path with realistic banking & pitch along velocity tangent
                let s = time * 0.85;
                let px = wx * 0.5 + (s).sin() * orbit_x;
                let pz = wz * 0.5 + (s * 2.0).sin() * 0.5 * orbit_z;
                let py = center_y + (s * 1.5).cos() * bob_amp;

                let vx = (s).cos() * orbit_x;
                let vz = (s * 2.0).cos() * orbit_z;
                let vy = -(s * 1.5).sin() * bob_amp * 1.5;

                let yaw = vx.atan2(vz);
                let horiz = (vx * vx + vz * vz).sqrt().max(1.0);
                let pitch = (-vy / horiz).clamp(-0.45, 0.45);
                let bank = -(s * 2.0).sin() * 0.55;
                let q = Quat::from_rotation_y(yaw)
                    * Quat::from_rotation_x(pitch)
                    * Quat::from_rotation_z(bank);
                (Vec3::new(px, py, pz), q)
            }
            PolyModelPreset::WalkingMech => {
                // Strides upright around a circular patrol path, facing direction of travel
                let angle = time * 0.55;
                let r_x = orbit_x * 0.72;
                let r_z = orbit_z * 0.72;
                let px = wx * 0.5 + angle.cos() * r_x;
                let pz = wz * 0.5 + angle.sin() * r_z;
                // Keep feet cleanly above the studio floor
                let py = (scale * 1.02 + 6.0).min(center_y);

                let vx = -angle.sin() * r_x;
                let vz = angle.cos() * r_z;
                let yaw = vx.atan2(vz);
                let lean = 0.08 * (time * 3.6).sin();
                let q = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(lean);
                (Vec3::new(px, py, pz), q)
            }
            PolyModelPreset::CrateredMoon => {
                // Slow planetary spin on a 23-degree tilted axis + gentle orbital float
                // so every crater rim, bowl, and central peak catches raking studio shadows
                let px = wx * 0.5 + (time * 0.35).cos() * orbit_x * 0.30;
                let pz = wz * 0.5 + (time * 0.28).sin() * orbit_z * 0.30;
                let py = center_y + (time * 0.55).sin() * bob_amp * 0.45;

                let tilt = Quat::from_rotation_z(0.40) * Quat::from_rotation_x(0.18);
                let spin = Quat::from_rotation_y(time * 0.42);
                (Vec3::new(px, py, pz), tilt * spin)
            }
            PolyModelPreset::MoonCollision => {
                // Slow majestic orbital sweep (20s planetary timescale!)
                let px = wx * 0.5;
                let pz = wz * 0.5;
                let py = wy * 0.5;
                let q = Quat::from_rotation_y(time * 0.065) * Quat::from_rotation_x(0.11);
                (Vec3::new(px, py, pz), q)
            }
            _ => {
                // Trefoil Knot, Morph Crystal, Custom OBJ: graceful orbit + 3-axis tumbling rotation
                let px = wx * 0.5 + (time * 0.65).cos() * orbit_x * 0.65;
                let pz = wz * 0.5 + (time * 0.52).sin() * orbit_z * 0.65;
                let py = center_y + (time * 0.95).sin() * bob_amp;

                let q = Quat::from_rotation_y(time * 0.85)
                    * Quat::from_rotation_x(time * 0.53 + 0.35)
                    * Quat::from_rotation_z((time * 0.41).sin() * (PI * 0.25));
                (Vec3::new(px, py, pz), q)
            }
        };

        Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, pos)
    }

    /// Clear `chunks_buffer` (with optional studio floor) and voxelize the animated polygonal
    /// 3D model on GPU in a single command buffer submission. Returns pure GPU voxelization time.
    pub fn update_gpu(
        &mut self,
        chunks_buffer: &Subbuffer<[u32]>,
        dims: &WorldDimensions,
        time: f32,
        solid_mode: bool,
        deform_enabled: bool,
        floor_enabled: bool,
    ) -> Duration {
        let chunk_count = dims.total_chunks();
        let buf_ptr = Arc::as_ptr(chunks_buffer.buffer()) as usize;

        let stage_ds = match &self.cached_stage_ds {
            Some((ptr, ds)) if *ptr == buf_ptr => ds.clone(),
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.stage_pipeline.layout().set_layouts()[0].clone(),
                    [WriteDescriptorSet::buffer(0, chunks_buffer.clone())],
                    [],
                )
                .unwrap();
                self.cached_stage_ds = Some((buf_ptr, ds.clone()));
                ds
            }
        };

        let vox_ds = match &self.cached_vox_ds {
            Some((ptr, mesh_gen, ds)) if *ptr == buf_ptr && *mesh_gen == self.mesh_generation => {
                ds.clone()
            }
            _ => {
                let ds = DescriptorSet::new(
                    self.descriptor_set_allocator.clone(),
                    self.voxelize_pipeline.layout().set_layouts()[0].clone(),
                    [
                        WriteDescriptorSet::buffer(0, chunks_buffer.clone()),
                        WriteDescriptorSet::buffer(1, self.vertex_buffer.clone()),
                        WriteDescriptorSet::buffer(2, self.tri_buffer.clone()),
                    ],
                    [],
                )
                .unwrap();
                self.cached_vox_ds = Some((buf_ptr, self.mesh_generation, ds.clone()));
                ds
            }
        };

        let model_to_voxel = self.compute_model_matrix(dims, time).to_cols_array_2d();

        let start = Instant::now();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        // Pass 1: Clear chunks_buffer & optionally draw studio floor
        builder
            .bind_pipeline_compute(self.stage_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.stage_pipeline.layout().clone(),
                0,
                stage_ds,
            )
            .unwrap()
            .push_constants(
                self.stage_pipeline.layout().clone(),
                0,
                compute_voxelize_stage::PushConstants {
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    floor_enabled: if floor_enabled { 1 } else { 0 },
                },
            )
            .unwrap();

        unsafe {
            builder.dispatch([chunk_count as u32, 1, 1]).unwrap();
        }

        // Pass 2: Voxelize deformed & transformed polygonal triangle mesh directly into chunks_buffer
        builder
            .bind_pipeline_compute(self.voxelize_pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Compute,
                self.voxelize_pipeline.layout().clone(),
                0,
                vox_ds,
            )
            .unwrap()
            .push_constants(
                self.voxelize_pipeline.layout().clone(),
                0,
                compute_voxelize::PushConstants {
                    model_to_voxel,
                    size_x: dims.size_x as u32,
                    size_y: dims.size_y as u32,
                    size_z: dims.size_z as u32,
                    tri_count: self.tri_count,
                    solid_mode: if solid_mode { 1 } else { 0 },
                    deform_mode: self.preset.deform_mode(),
                    time,
                    deform_amount: if deform_enabled { 1.0 } else { 0.0 },
                },
            )
            .unwrap();

        let tris = self.tri_count.max(1);
        let gx = tris.min(65535);
        let gy = (tris + 65534) / 65535;
        unsafe {
            builder.dispatch([gx, gy, 1]).unwrap();
        }

        let cb = builder.build().unwrap();
        let future = sync::now(self.device.clone())
            .then_execute(self.queue.clone(), cb)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();
        future.wait(None).unwrap();

        start.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_init::HeadlessVulkan;
    use crate::world_pipeline::WorldPipeline;

    #[test]
    fn presets_are_valid_and_watertight_on_gpu() {
        let vk = HeadlessVulkan::new();
        let dims = WorldDimensions::new(6, 6, 6);
        let chunk_count = dims.total_chunks();
        let pipeline = WorldPipeline::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            chunk_count,
            chunk_count * 4000,
        );

        let presets = [
            PolyModelPreset::TrefoilKnot,
            PolyModelPreset::Starfighter,
            PolyModelPreset::WalkingMech,
            PolyModelPreset::MorphPolyhedron,
            PolyModelPreset::CrateredMoon,
            PolyModelPreset::MoonCollision,
        ];

        for preset in presets {
            let mesh = build_preset_mesh(preset);
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.triangles.is_empty());
            let mut vox = MeshVoxelizerAnimation::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                &mesh,
            );
            let chunks_buf = pipeline.chunks_buffer().clone();

            // Check multiple animated timestamps (including delamination at t=6.8 and late boundary exit at t=12.5, 16.5!)
            for &t in &[0.0f32, 0.9, 2.3, 4.7, 6.8, 12.5, 16.5] {
                vox.update_gpu(&chunks_buf, &dims, t, true, true, false);
                let raw = pipeline.readback_raw_chunks(&dims);

                let total_voxels: u64 = raw.iter().map(|&c| c.count_ones() as u64).sum();
                let gpu_voxels = pipeline.count_solid_voxels(&dims);
                assert_eq!(
                    gpu_voxels, total_voxels,
                    "GPU count_solid_voxels mismatch: gpu={} vs cpu={}",
                    gpu_voxels, total_voxels
                );
                assert!(
                    total_voxels > 10_000,
                    "{:?} at t={} produced too few solid voxels: {}",
                    preset,
                    t,
                    total_voxels
                );

                // Watertightness invariant: the topmost voxel layer (wy = dims.size_y*32 - 1)
                // must have ZERO set bits if there are zero parity XOR leaks!
                let top_cy = dims.size_y - 1;
                let mut top_leaks = 0u64;
                for cx in 0..dims.size_x {
                    for cz in 0..dims.size_z {
                        let idx = dims.linear_index(cx, top_cy, cz);
                        for col in 0..1024 {
                            if (raw[idx * 1024 + col] & 0x8000_0000u32) != 0 {
                                top_leaks += 1;
                            }
                        }
                    }
                }
                assert_eq!(
                    top_leaks, 0,
                    "{:?} at t={} had {} vertical XOR parity leaks at top boundary!",
                    preset, t, top_leaks
                );
            }

            // Also test large scaled-up model (3.0x) using required_chunks_for_radius:
            // verify ZERO clipping against any of the 6 outer voxel volume walls!
            let big_radius = 160.0f32;
            let (big_xz, big_y) =
                MeshVoxelizerAnimation::required_chunks_for_radius(big_radius, 8, 6);
            let big_dims = WorldDimensions::new(big_xz, big_y, big_xz);
            let big_chunks = big_dims.total_chunks();
            let big_pipe = WorldPipeline::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                big_chunks,
                (big_chunks * 2000).min(16_000_000),
            );
            vox.set_radius_voxels(Some(big_radius));
            vox.update_gpu(big_pipe.chunks_buffer(), &big_dims, 1.7, true, true, false);
            let raw_big = big_pipe.readback_raw_chunks(&big_dims);
            let top_cy = big_dims.size_y - 1;
            let mut clipped = 0u64;
            for cx in 0..big_dims.size_x {
                for cy in 0..big_dims.size_y {
                    for cz in 0..big_dims.size_z {
                        let c_off = big_dims.linear_index(cx, cy, cz) * 1024;
                        if cy == top_cy {
                            for col in 0..1024 {
                                if (raw_big[c_off + col] & 0x8000_0000u32) != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                        if cy == 0 {
                            for col in 0..1024 {
                                if (raw_big[c_off + col] & 1u32) != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                        if cx == 0 {
                            for lz in 0..32 {
                                if raw_big[c_off + lz * 32] != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                        if cx == big_dims.size_x - 1 {
                            for lz in 0..32 {
                                if raw_big[c_off + 31 + lz * 32] != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                        if cz == 0 {
                            for lx in 0..32 {
                                if raw_big[c_off + lx] != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                        if cz == big_dims.size_z - 1 {
                            for lx in 0..32 {
                                if raw_big[c_off + lx + 31 * 32] != 0 {
                                    clipped += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                clipped, 0,
                "{:?} at radius={} clipped {} boundary voxels in {}x{}x{}!",
                preset, big_radius, clipped, big_xz, big_y, big_xz
            );
            vox.set_radius_voxels(None);

            // Also test Surface Shell mode
            vox.update_gpu(&chunks_buf, &dims, 1.2, false, true, false);
            let raw_shell = pipeline.readback_raw_chunks(&dims);
            let shell_voxels: u64 = raw_shell.iter().map(|&c| c.count_ones() as u64).sum();
            assert!(
                shell_voxels > 2_000,
                "{:?} shell mode produced too few voxels: {}",
                preset,
                shell_voxels
            );
        }
    }
}
