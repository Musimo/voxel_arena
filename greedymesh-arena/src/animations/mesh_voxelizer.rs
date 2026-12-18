// animations/mesh_voxelizer.rs вЂ” Real-time GPU polygonal 3D model voxelizer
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

use glam::{DVec3, Mat4, Quat, Vec3};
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
    CrateredMoon,
    MoonCollision,
    MoonSandbox,
    LunarBombardment,
    CustomObj,
}

impl PolyModelPreset {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "moon" | "lunar" | "crater" | "luna" | "1" | "5" => Some(Self::CrateredMoon),
            "collision" | "impact" | "moons" | "crash" | "2" | "6" => Some(Self::MoonCollision),
            "sandbox" | "drag" | "interactive" | "play" | "3" | "7" => Some(Self::MoonSandbox),
            "bombard" | "bombardment" | "meteor" | "meteors" | "shoot" | "4" => {
                Some(Self::LunarBombardment)
            }
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::CrateredMoon => "Cratered Moon",
            Self::MoonCollision => "Moon Collision",
            Self::MoonSandbox => "Moon Sandbox (Drag & Smash!)",
            Self::LunarBombardment => "Lunar Bombardment (1km Meteors!)",
            Self::CustomObj => "Custom OBJ",
        }
    }

    pub fn deform_mode(self) -> u32 {
        match self {
            Self::CustomObj => 0,
            Self::CrateredMoon => 4,
            Self::MoonCollision => 5,
            Self::MoonSandbox => 6,
            Self::LunarBombardment => 7,
        }
    }
}

pub const MAX_SANDBOX_IMPACTS: usize = 8;
pub const MAX_DEBRIS_BURSTS: usize = 4;
pub const MAX_METEOR_BODIES: usize = 16;
pub const MAX_BOMBARD_CRATERS: usize = 24;

/// GPU uniform buffer for Mode 7 (`LunarBombardment`): 1 real-scale Moon + up to 16 active
/// flying multi-shape 1 km voxel meteorites / ballistic ejecta boulders + up to 24 permanent
/// infinite-resolution 1-meter voxel craters!
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BombardGpuData {
    pub header: [f32; 4],                                // x = spin_y, y = num_bodies, z = num_craters, w = time
    pub body_pos_r: [[f32; 4]; MAX_METEOR_BODIES],       // xyz = pos_model, w = radius_model (<=0 inactive)
    pub body_quat: [[f32; 4]; MAX_METEOR_BODIES],        // xyzw = unit quaternion orientation
    pub body_meta: [[f32; 4]; MAX_METEOR_BODIES],        // x = shape_type (0..5), y = seed, z = age, w = is_ejecta (0/1)
    pub crater_dir_r: [[f32; 4]; MAX_BOMBARD_CRATERS],   // xyz = Moon-local unit dir, w = ang_radius
    pub crater_info: [[f32; 4]; MAX_BOMBARD_CRATERS],    // x = depth_model, y = age, z = seed, w = rim_height_model
}

impl Default for BombardGpuData {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeteorBody {
    pub active: bool,
    pub pos_model: Vec3,
    pub vel_model: Vec3,
    pub quat: Quat,
    pub ang_vel: Vec3,
    pub radius_model: f32,
    pub radius_vox: f32,
    pub shape_type: u32,
    pub seed: f32,
    pub is_ejecta: bool,
    pub age: f32,
    pub gravity_acc: f32,
}

impl Default for MeteorBody {
    fn default() -> Self {
        Self {
            active: false,
            pos_model: Vec3::ZERO,
            vel_model: Vec3::ZERO,
            quat: Quat::IDENTITY,
            ang_vel: Vec3::ZERO,
            radius_model: 0.0,
            radius_vox: 500.0,
            shape_type: 0,
            seed: 0.0,
            is_ejecta: false,
            age: 0.0,
            gravity_acc: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BombardCrater {
    pub dir_local: Vec3,
    pub ang_radius: f32,
    pub depth_model: f32,
    pub rim_model: f32,
    pub surface_r_model: f32,
    pub age: f32,
    pub seed: f32,
}

/// Interactive single-Moon meteorite bombardment simulation (Mode 4 / `deform_mode == 7`).
/// Player fires 1 km diameter meteorites of 6 distinct procedural 3D shapes into a 1:1 real Moon,
/// permanently carving meter-resolution craters with glowing molten floors & ballistic ejecta!
#[derive(Clone, Debug)]
pub struct MeteorBombardState {
    pub spin_y: f32,
    pub spin_enabled: bool,
    pub time_total: f32,
    pub bodies: [MeteorBody; MAX_METEOR_BODIES],
    pub craters: Vec<BombardCrater>,
    pub total_impacts: u32,
    pub next_shape: u32,
    pub rng_state: u32,
    pub latest_impact_dir: Vec3,
    pub latest_impact_r_model: f32,
    pub latest_impact_crater_r: f32,
    pub latest_impact_age: f32,
}

impl Default for MeteorBombardState {
    fn default() -> Self {
        Self::new()
    }
}

impl MeteorBombardState {
    pub const MOON_BASE_R: f32 = 0.88;
    /// Exact `scale_vox` so `2 * MOON_BASE_R * scale_vox == 3,474,800` voxels (1:1 real Moon, 1 vox = 1 m!).
    pub const REAL_MOON_SCALE_VOX: f32 = 3_474_800.0 / (2.0 * Self::MOON_BASE_R);

    pub fn new() -> Self {
        Self {
            spin_y: 0.0,
            spin_enabled: false,
            time_total: 0.0,
            bodies: [MeteorBody::default(); MAX_METEOR_BODIES],
            craters: Vec::new(),
            total_impacts: 0,
            next_shape: 0,
            rng_state: 0x5EED_C0DE,
            latest_impact_dir: Vec3::Z,
            latest_impact_r_model: Self::MOON_BASE_R,
            latest_impact_crater_r: 0.003,
            latest_impact_age: -1.0,
        }
    }

    fn eval_crater_delta_local(m: Vec3, c: &BombardCrater) -> f32 {
        let diff = m - c.dir_local;
        let ang = diff.length();
        if ang > c.ang_radius * 2.55 {
            return 0.0;
        }
        let ref_v = if c.dir_local.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t1 = c.dir_local.cross(ref_v).normalize_or_zero();
        let t2 = c.dir_local.cross(t1);
        let u1 = diff.dot(t1);
        let u2 = diff.dot(t2);
        let theta = if u1.abs() + u2.abs() > 1e-6 { u2.atan2(u1) } else { 0.0 };
        let jag = 1.0
            + 0.085 * (theta * 5.0 + c.seed).sin()
            + 0.048 * (theta * 9.0 - c.seed * 1.7).cos()
            + 0.028 * (theta * 15.0 + c.seed * 2.3).sin();
        let d = ang / (c.ang_radius * jag).max(1e-6);
        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let excav = smoothstep(0.0, 0.30, c.age);
        let mut delta = 0.0f32;
        if d < 1.0 {
            let bowl = 1.0 - d * d;
            let terrace = 0.055
                * (d * 18.8495).sin()
                * smoothstep(0.45, 0.92, d)
                * (1.0 - smoothstep(0.92, 1.0, d));
            let flat_floor = (bowl * 1.15).min(0.86 + 0.14 * bowl);
            let peak = 0.30 * (-(d * d) / 0.036).exp();
            delta -= c.depth_model * (flat_floor - peak - terrace) * excav;
        }
        if d > 0.70 && d < 2.15 {
            let rt = (d - 1.02) / if d < 1.02 { 0.14 } else { 0.36 };
            let ejecta_rib = 0.88 + 0.12 * (theta * 11.0 + c.seed * 3.1).cos();
            delta += c.rim_model * (-(rt * rt)).exp() * ejecta_rib * excav;
        }
        delta
    }

    /// Undeformed base lunar relief radius in model space (matches GPU `lunar_bake_base.comp`, no player craters).
    pub fn base_surface_r_model(dir_local: Vec3) -> f32 {
        let m = dir_local.normalize_or_zero();
        let disp = shared_cratered_moon_catalog().eval_relief(m);
        (Self::MOON_BASE_R * (1.0 + disp)).max(0.20)
    }

    /// Exact visible lunar surface radius in model space (matches GPU `lunar_bake_base.comp` + carved craters!).
    pub fn surface_r_model_local(&self, dir_local: Vec3) -> f32 {
        let m = dir_local.normalize_or_zero();
        let disp = shared_cratered_moon_catalog().eval_relief(m);
        let mut r = Self::MOON_BASE_R * (1.0 + disp);
        for c in &self.craters {
            r += Self::eval_crater_delta_local(m, c);
        }
        r.max(0.20)
    }

    /// Exact visible lunar surface radius in model space for a world-space unit direction (accounting for `spin_y`).
    pub fn surface_r_model_world(&self, dir_world: Vec3) -> f32 {
        let dir_local = (Quat::from_rotation_y(-self.spin_y) * dir_world).normalize_or_zero();
        self.surface_r_model_local(dir_local)
    }

    /// Exact ray-vs-lunar-relief intersection in voxel distance (`f64` origin/center/scale -> exact up to 10^15 m!).
    pub fn raycast_surface_vox_d(
        &self,
        ray_orig_d: DVec3,
        ray_dir: Vec3,
        grid_center_d: DVec3,
        scale_vox_d: f64,
    ) -> Option<f64> {
        let s_d = scale_vox_d.max(1.0);
        let orig_m = ((ray_orig_d - grid_center_d) / s_d).as_vec3();
        let dir = ray_dir.normalize_or_zero();
        let r_max = Self::MOON_BASE_R * 1.095 + 0.025;
        let r_min = Self::MOON_BASE_R * 0.82;

        let oc = orig_m;
        let b = oc.dot(dir);
        let c_out = oc.length_squared() - r_max * r_max;
        let disc_out = b * b - c_out;
        if disc_out < 0.0 {
            return None;
        }
        let s_out = disc_out.sqrt();
        let t_enter = (-b - s_out).max(0.0);
        let t_exit_out = -b + s_out;
        if t_exit_out <= 0.0 {
            return None;
        }

        // Stop marching once the ray would enter the deep inner solid core
        let c_in = oc.length_squared() - r_min * r_min;
        let disc_in = b * b - c_in;
        let t_end = if disc_in >= 0.0 {
            let t_in = -b - disc_in.sqrt();
            if t_in > t_enter { t_in.min(t_exit_out) } else { t_exit_out }
        } else {
            t_exit_out
        };

        const STEPS: usize = 72;
        let span = (t_end - t_enter).max(1e-5);
        let dt = span / STEPS as f32;
        let mut t_prev = t_enter;
        let mut f_prev = {
            let p = orig_m + dir * t_prev;
            let pl = p.length();
            pl - self.surface_r_model_world(p / pl.max(1e-6))
        };
        if f_prev <= 0.0 {
            return Some(t_prev as f64 * s_d);
        }

        for i in 1..=STEPS {
            let t = t_enter + dt * i as f32;
            let p = orig_m + dir * t;
            let pl = p.length();
            let f = pl - self.surface_r_model_world(p / pl.max(1e-6));
            if f <= 0.0 {
                // 12-step bisection -> sub-meter precision on 3,474 km Moon!
                let mut lo = t_prev;
                let mut hi = t;
                for _ in 0..12 {
                    let mid = 0.5 * (lo + hi);
                    let pm = orig_m + dir * mid;
                    let pml = pm.length();
                    let fm = pml - self.surface_r_model_world(pm / pml.max(1e-6));
                    if fm <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(hi as f64 * s_d);
            }
            t_prev = t;
            f_prev = f;
        }
        let _ = f_prev;
        None
    }

    /// Exact ray-vs-lunar-relief intersection in voxel distance (sphere-march + 12-step bisection).
    pub fn raycast_surface_vox(
        &self,
        ray_orig: Vec3,
        ray_dir: Vec3,
        grid_center: Vec3,
        scale_vox: f32,
    ) -> Option<f32> {
        self.raycast_surface_vox_d(
            ray_orig.as_dvec3(),
            ray_dir,
            grid_center.as_dvec3(),
            scale_vox as f64,
        )
        .map(|d| d as f32)
    }

    pub fn reset(&mut self) {
        let keep_spin = self.spin_enabled;
        *self = Self::new();
        self.spin_enabled = keep_spin;
    }

    pub fn shape_name(shape: u32) -> &'static str {
        match shape % 6 {
            0 => "Angular Chondrite",
            1 => "Elongated Iron Shard",
            2 => "Contact-Binary Comet",
            3 => "Cratered Asteroid",
            4 => "Fractured Wedge Slab",
            _ => "Crystalline Rubble-Pile",
        }
    }

    fn next_rand01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x & 0x00FF_FFFF) as f32 / 16_777_215.0
    }

    fn ray_sphere_near(orig: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
        let oc = orig - center;
        let b = oc.dot(dir);
        let c = oc.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let t1 = -b - s;
        if t1 > 0.0 {
            Some(t1)
        } else {
            let t2 = -b + s;
            if t2 > 0.0 { Some(t2) } else { None }
        }
    }

    fn alloc_body_slot(&self, prefer_player: bool) -> usize {
        if let Some(i) = self.bodies.iter().position(|b| !b.active) {
            return i;
        }
        // Evict oldest ejecta first if spawning a player meteorite
        if prefer_player {
            if let Some((i, _)) = self
                .bodies
                .iter()
                .enumerate()
                .filter(|(_, b)| b.is_ejecta)
                .max_by(|a, b| a.1.age.total_cmp(&b.1.age))
            {
                return i;
            }
        }
        self.bodies
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.age.total_cmp(&b.1.age))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// `f64`-exact meteorite launch from any planetary or stellar scale (up to 10^15 m).
    pub fn fire_meteorites_d(
        &mut self,
        ray_orig_d: DVec3,
        ray_dir: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        grid_center_d: DVec3,
        scale_vox_d: f64,
        count: usize,
    ) -> (&'static str, f32) {
        let s_d = scale_vox_d.max(1.0);
        let dir = ray_dir.normalize_or_zero();
        let dir_d = dir.as_dvec3();
        let moon_r_d = Self::MOON_BASE_R as f64 * s_d;
        let rel_orig_d = ray_orig_d - grid_center_d;
        let hit_dist = self
            .raycast_surface_vox_d(ray_orig_d, dir, grid_center_d, s_d)
            .or_else(|| {
                let oc = rel_orig_d;
                let b = oc.dot(dir_d);
                let c = oc.length_squared() - moon_r_d * moon_r_d;
                let disc = b * b - c;
                if disc < 0.0 {
                    None
                } else {
                    let s = disc.sqrt();
                    let t1 = -b - s;
                    if t1 > 0.0 { Some(t1) } else { None }
                }
            });
        let cam_dir = (rel_orig_d / rel_orig_d.length().max(1e-6)).as_vec3();
        let cam_surf_r = self.surface_r_model_world(cam_dir) as f64 * s_d;
        let cam_dist = (rel_orig_d.length() - cam_surf_r).max(2_000.0);
        let travel_dist = hit_dist.unwrap_or(cam_dist * 1.4).max(1_500.0);
        let target_world_d = ray_orig_d + dir_d * travel_dist;

        let mut first_shape = 0u32;
        let mut first_diam = 1000.0f32;

        for k in 0..count.max(1) {
            let shape = self.next_shape % 6;
            self.next_shape = self.next_shape.wrapping_add(1);
            let r_jitter = 0.84 + 0.36 * self.next_rand01(); // 840m .. 1,200m diameter (~1 km!)
            let r_vox_d = (500.0 * r_jitter as f64).min(moon_r_d * 0.14).max(4.0);
            let r_vox = r_vox_d as f32;
            let r_model = (r_vox_d / s_d) as f32;

            if k == 0 {
                first_shape = shape;
                first_diam = r_vox * 2.0;
            }

            let spread_r = if count > 1 { r_vox_d * 4.5 } else { 0.0 };
            let ang = (k as f64) * std::f64::consts::TAU / (count.max(1) as f64)
                + self.next_rand01() as f64 * 0.5;
            let fwd_off = (r_vox_d * 5.0).min(travel_dist * 0.16).max(r_vox_d * 1.8);
            let side_off = if count == 1 {
                cam_right.as_dvec3() * (r_vox_d * 1.1) - cam_up.as_dvec3() * (r_vox_d * 0.85)
            } else {
                cam_right.as_dvec3() * (ang.cos() * spread_r)
                    + cam_up.as_dvec3() * (ang.sin() * spread_r)
            };
            let spawn_world_d = ray_orig_d + dir_d * fwd_off + side_off;

            let tgt_spread = if count > 1 {
                let s = (travel_dist * 0.045).min(moon_r_d * 0.18);
                cam_right.as_dvec3() * (ang.cos() * s) + cam_up.as_dvec3() * (ang.sin() * s)
            } else {
                DVec3::ZERO
            };
            let aim_vec = (target_world_d + tgt_spread) - spawn_world_d;
            let aim_dist = aim_vec.length().max(1.0);
            let aim_dir = aim_vec / aim_dist;

            let flight_t = if count > 1 {
                1.15 + 0.55 * self.next_rand01() as f64
            } else {
                1.35
            };
            let speed_vox = (aim_dist / flight_t).clamp(1_200.0, (s_d * 1.5).max(2_800_000.0));
            let vel_model = ((aim_dir * speed_vox) / s_d).as_vec3();
            let pos_model = ((spawn_world_d - grid_center_d) / s_d).as_vec3();

            let rx = self.next_rand01() * std::f32::consts::TAU;
            let ry = self.next_rand01() * std::f32::consts::TAU;
            let rz = self.next_rand01() * std::f32::consts::TAU;
            let quat = Quat::from_euler(glam::EulerRot::YXZ, ry, rx, rz);
            let ang_vel = Vec3::new(
                (self.next_rand01() - 0.5) * 4.2,
                (self.next_rand01() - 0.5) * 4.2,
                (self.next_rand01() - 0.5) * 4.2,
            );
            let seed = self.next_rand01() * 100.0;

            let slot = self.alloc_body_slot(true);
            self.bodies[slot] = MeteorBody {
                active: true,
                pos_model,
                vel_model,
                quat,
                ang_vel,
                radius_model: r_model,
                radius_vox: r_vox,
                shape_type: shape,
                seed,
                is_ejecta: false,
                age: 0.0,
                gravity_acc: (vel_model.length() * 0.06).min(0.08),
            };
        }

        (Self::shape_name(first_shape), first_diam)
    }

    /// Fire 1 (or a salvo of N) ~1 km diameter irregular voxel meteorites along the aim ray!
    /// Returns `(shape_name, diameter_vox)` of the first launched meteorite.
    pub fn fire_meteorites(
        &mut self,
        ray_orig: Vec3,
        ray_dir: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        grid_center: Vec3,
        scale_vox: f32,
        count: usize,
    ) -> (&'static str, f32) {
        self.fire_meteorites_d(
            ray_orig.as_dvec3(),
            ray_dir,
            cam_right,
            cam_up,
            grid_center.as_dvec3(),
            scale_vox as f64,
            count,
        )
    }

    pub fn step(&mut self, dt_frame: f32, scale_vox: f32) {
        let dt = dt_frame.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        self.time_total += dt;
        if self.spin_enabled {
            self.spin_y += 0.035 * dt;
        }
        if self.latest_impact_age >= 0.0 {
            self.latest_impact_age += dt;
        }
        for c in &mut self.craters {
            c.age += dt;
        }

        let mut pending_impacts: Vec<(Vec3, f32, f32, f32)> = Vec::new();
        const SUBSTEPS: usize = 6;
        let sub_dt = dt / SUBSTEPS as f32;
        let spin_y = self.spin_y;
        let rot_inv = Quat::from_rotation_y(-spin_y);
        let catalog = shared_cratered_moon_catalog();
        // Snapshot existing craters so impact check also detects crater floors & rims!
        let craters_snap = self.craters.clone();

        for i in 0..MAX_METEOR_BODIES {
            if !self.bodies[i].active {
                continue;
            }
            self.bodies[i].age += dt;
            if self.bodies[i].age > 24.0 || self.bodies[i].pos_model.length() > 3.2 {
                self.bodies[i].active = false;
                continue;
            }

            for _ in 0..SUBSTEPS {
                let b = &mut self.bodies[i];
                let r_len = b.pos_model.length().max(1e-5);
                let to_center = -b.pos_model / r_len;
                let g = b.gravity_acc * (Self::MOON_BASE_R / r_len).powi(2).min(4.0);
                b.vel_model += to_center * (g * sub_dt);
                b.pos_model += b.vel_model * sub_dt;

                let w_len = b.ang_vel.length();
                if w_len > 1e-4 {
                    let dq = Quat::from_axis_angle(b.ang_vel / w_len, w_len * sub_dt);
                    b.quat = (dq * b.quat).normalize();
                }

                let cur_r = b.pos_model.length();
                // Fast bounding-sphere gate before exact relief evaluation
                if cur_r <= Self::MOON_BASE_R * 1.095 + b.radius_model * 1.5
                    && b.pos_model.dot(b.vel_model) < 0.0
                {
                    let hit_dir_world = b.pos_model / cur_r.max(1e-6);
                    let dir_loc = (rot_inv * hit_dir_world).normalize_or_zero();
                    let mut surf_r = Self::MOON_BASE_R * (1.0 + catalog.eval_relief(dir_loc));
                    for c in &craters_snap {
                        surf_r += Self::eval_crater_delta_local(dir_loc, c);
                    }
                    surf_r = surf_r.max(0.20);
                    let hit_r = surf_r + b.radius_model * 0.30;
                    if cur_r <= hit_r {
                        let r_m = b.radius_model;
                        let r_v = b.radius_vox;
                        let is_ej = b.is_ejecta;
                        b.active = false;
                        if !is_ej {
                            pending_impacts.push((hit_dir_world, surf_r, r_m, r_v));
                        }
                        break;
                    }
                }
            }
        }

        for (hit_dir_world, surf_r, r_m, r_v) in pending_impacts {
            // Transform world impact direction into Moon-local frame (undo spin_y)
            let dir_local = (Quat::from_rotation_y(-self.spin_y) * hit_dir_world).normalize_or_zero();
            // Hypervelocity 1 km impactor excavates a ~11-14 km diameter crater (~5.5-7 km radius)!
            let mult = 10.5 + 3.5 * self.next_rand01();
            let r_crater_model = (r_m * mult).clamp(0.0007, 0.30);
            let ang_radius = (r_crater_model / surf_r.max(0.20)).clamp(0.0008, 0.36);
            let depth_model = r_crater_model * 0.25;
            let rim_model = r_crater_model * 0.092;
            let seed = self.next_rand01() * 100.0;

            if self.craters.len() >= MAX_BOMBARD_CRATERS {
                self.craters.remove(0);
            }
            self.craters.push(BombardCrater {
                dir_local,
                ang_radius,
                depth_model,
                rim_model,
                surface_r_model: surf_r,
                age: 0.0,
                seed,
            });
            self.total_impacts += 1;
            self.latest_impact_dir = dir_local;
            self.latest_impact_r_model = surf_r;
            self.latest_impact_crater_r = r_crater_model;
            self.latest_impact_age = 0.0;

            // Spawn 5 glowing tumbling ballistic ejecta boulders bursting RIGHT out of the visible crater!
            let up_n = hit_dir_world;
            let t1 = up_n
                .cross(if up_n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X })
                .normalize();
            let t2 = up_n.cross(t1);
            let h_apex = r_crater_model * 2.4;
            let flight_t = 4.2;
            let g_ej = 8.0 * h_apex / (flight_t * flight_t);
            let v_up_base = 4.0 * h_apex / flight_t;

            for ek in 0..5 {
                let phi = (ek as f32) * std::f32::consts::TAU / 5.0 + self.next_rand01() * 0.85;
                let tang = t1 * phi.cos() + t2 * phi.sin();
                let ej_r_m = r_m * (0.34 + 0.34 * self.next_rand01());
                let ej_r_v = (ej_r_m * scale_vox).max(2.0);
                let spd_var = 0.72 + 0.56 * self.next_rand01();
                let vel = up_n * (v_up_base * spd_var) + tang * (v_up_base * (0.68 + 0.45 * self.next_rand01()));
                let pos = up_n * (surf_r + ej_r_m * 1.25) + tang * (r_crater_model * 0.28);

                let slot = self.alloc_body_slot(false);
                // Don't overwrite an active player meteorite with an ejecta rock
                if self.bodies[slot].active && !self.bodies[slot].is_ejecta {
                    continue;
                }
                let sh = match ek % 4 {
                    0 => 0,
                    1 => 1,
                    2 => 4,
                    _ => 5,
                };
                self.bodies[slot] = MeteorBody {
                    active: true,
                    pos_model: pos,
                    vel_model: vel,
                    quat: Quat::from_euler(
                        glam::EulerRot::YXZ,
                        self.next_rand01() * std::f32::consts::TAU,
                        self.next_rand01() * std::f32::consts::TAU,
                        self.next_rand01() * std::f32::consts::TAU,
                    ),
                    ang_vel: Vec3::new(
                        (self.next_rand01() - 0.5) * 6.5,
                        (self.next_rand01() - 0.5) * 6.5,
                        (self.next_rand01() - 0.5) * 6.5,
                    ),
                    radius_model: ej_r_m,
                    radius_vox: ej_r_v,
                    shape_type: sh,
                    seed: self.next_rand01() * 100.0,
                    is_ejecta: true,
                    age: 0.0,
                    gravity_acc: g_ej,
                };
            }

            let _ = r_v;
        }
    }

    /// Pack state into GPU uniform buffer; returns `(BombardGpuData, active_body_count)`.
    pub fn to_gpu(&self) -> (BombardGpuData, u32) {
        let mut out = BombardGpuData::default();
        let mut packed_bodies = 0usize;
        for b in &self.bodies {
            if b.active && packed_bodies < MAX_METEOR_BODIES {
                out.body_pos_r[packed_bodies] = [
                    b.pos_model.x,
                    b.pos_model.y,
                    b.pos_model.z,
                    b.radius_model,
                ];
                out.body_quat[packed_bodies] = [b.quat.x, b.quat.y, b.quat.z, b.quat.w];
                out.body_meta[packed_bodies] = [
                    b.shape_type as f32,
                    b.seed,
                    b.age,
                    if b.is_ejecta { 1.0 } else { 0.0 },
                ];
                packed_bodies += 1;
            }
        }
        let nc = self.craters.len().min(MAX_BOMBARD_CRATERS);
        for (i, c) in self.craters.iter().take(nc).enumerate() {
            out.crater_dir_r[i] = [c.dir_local.x, c.dir_local.y, c.dir_local.z, c.ang_radius];
            out.crater_info[i] = [c.depth_model, c.age, c.seed, c.rim_model];
        }
        out.header = [
            self.spin_y,
            packed_bodies as f32,
            nc as f32,
            self.time_total,
        ];
        (out, packed_bodies as u32)
    }

    /// Floating-Origin relative lighting & molten-crater glow parameters for `fragment.glsl` (palette 7.0).
    /// Subtracts `origin_d` in full `f64` so crater glow stays sub-millimeter exact even on a 100B m star!
    pub fn render_glow_params_rel(
        &self,
        grid_center_d: DVec3,
        origin_d: DVec3,
        scale_vox_d: f64,
    ) -> ([[f32; 4]; 16], [[f32; 4]; 4], Vec3, f32, f32, f32) {
        let mut pos_r = [[0.0f32; 4]; 16];
        let mut heats = [[0.0f32; 4]; 4];
        let rot = Quat::from_rotation_y(self.spin_y);

        let start = self.craters.len().saturating_sub(16);
        for (idx, c) in self.craters[start..].iter().enumerate() {
            let world_dir = (rot * c.dir_local).as_dvec3();
            let crater_r_m = (c.surface_r_model - c.depth_model * 0.40).max(0.20) as f64;
            let rel_pos = (grid_center_d + world_dir * (crater_r_m * scale_vox_d) - origin_d).as_vec3();
            let crater_r_vox = (c.ang_radius as f64 * c.surface_r_model as f64 * scale_vox_d).max(4.0) as f32;
            pos_r[idx] = [rel_pos.x, rel_pos.y, rel_pos.z, crater_r_vox];
            let flash = (c.age / 0.14).clamp(0.0, 1.0);
            let cool = (-c.age * 0.065).exp();
            heats[idx / 4][idx % 4] = (flash * cool).max(0.0);
        }

        let latest_pos = (grid_center_d
            + (rot * self.latest_impact_dir).as_dvec3() * (self.latest_impact_r_model as f64 * scale_vox_d)
            - origin_d)
            .as_vec3();
        let latest_crater_r_vox = (self.latest_impact_crater_r as f64 * scale_vox_d).max(8.0) as f32;
        let (latest_heat, latest_dt) = if self.latest_impact_age >= 0.0 {
            let dt = self.latest_impact_age;
            let h = (dt / 0.12).clamp(0.0, 1.0) * (-dt * 0.35).exp();
            (h, dt)
        } else {
            (0.0, 0.0)
        };
        (pos_r, heats, latest_pos, latest_crater_r_vox, latest_heat, latest_dt)
    }

    /// World-space lighting & molten-crater glow parameters for `fragment.glsl` (palette 7.0).
    pub fn render_glow_params(
        &self,
        grid_center: Vec3,
        scale_vox: f32,
    ) -> ([[f32; 4]; 16], [[f32; 4]; 4], Vec3, f32, f32, f32) {
        self.render_glow_params_rel(grid_center.as_dvec3(), DVec3::ZERO, scale_vox as f64)
    }
}

/// GPU uniform buffer driving interactive Mode 6 (`MoonSandbox`) live positions,
/// velocities, up to 8 cumulative permanent impacts, and 4 simultaneous independent
/// debris-burst clouds (old fragments keep flying when new impacts break off fresh crust!).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SandboxGpuData {
    pub pos_a_spin: [f32; 4],      // xyz = pos_a, w = spin_a
    pub pos_b_spin: [f32; 4],      // xyz = pos_b, w = spin_b
    pub vel_a_dt: [f32; 4],        // xyz = latest vel_a_at_hit, w = latest dt_impact (<0 before 1st hit)
    pub vel_b_energy: [f32; 4],    // xyz = latest vel_b_at_hit, w = latest impact_energy
    pub impact_n_tilt: [f32; 4],   // xyz = latest n_imp, w = rot_a_z
    pub imp_loc_a_sb: [f32; 4],    // xyz = latest imp_loc on Moon A, w = scale_b
    pub imp_loc_b_time: [f32; 4],  // xyz = latest shear_loc on Moon B, w = total_time
    pub t_graz_a: [f32; 4],        // xyz = latest grazing tangent on Moon A, w = first_impact_age
    pub hit_pos_a: [f32; 4],       // xyz = latest pos_a at hit, w = impact_count (0..8)
    pub hit_pos_b: [f32; 4],       // xyz = latest pos_b at hit, w = plate1_tau (<0 if attached)
    pub hit_pt_pad: [f32; 4],      // xyz = latest impact_pt at hit, w = plate2_tau (<0 if attached)
    pub station_hit: [f32; 4],     // xyz = station_hit_pos_a, w = station_tau (<0 if still orbiting)
    pub station_vel: [f32; 4],     // xyz = station_hit_vel_a, w = station_hit_time
    pub station_nimp: [f32; 4],    // xyz = station_hit_n_imp, w = station_hit_energy
    pub imp_a_hist: [[f32; 4]; MAX_SANDBOX_IMPACTS],   // xyz = imp_loc_a[i], w = energy[i]
    pub imp_b_hist: [[f32; 4]; MAX_SANDBOX_IMPACTS],   // xyz = imp_loc_b[i], w = age[i]
    pub t_graz_hist: [[f32; 4]; MAX_SANDBOX_IMPACTS],  // xyz = t_graz_a[i],  w = 0
    // 4 independent simultaneous debris burst clouds (85 power-law rocks per burst!)
    pub burst_pos_a: [[f32; 4]; MAX_DEBRIS_BURSTS],    // xyz = pos_a at burst[s], w = age (<0 inactive)
    pub burst_vel_a: [[f32; 4]; MAX_DEBRIS_BURSTS],    // xyz = vel_a_post[s],     w = energy[s]
    pub burst_nimp: [[f32; 4]; MAX_DEBRIS_BURSTS],     // xyz = n_imp[s],          w = fresh_crust_frac[s]
    pub burst_pos_b: [[f32; 4]; MAX_DEBRIS_BURSTS],    // xyz = pos_b at burst[s], w = r_crust_a[s]
    pub burst_vel_b: [[f32; 4]; MAX_DEBRIS_BURSTS],    // xyz = vel_b_post[s],     w = scale_b_at_hit[s]
}

#[derive(Clone, Copy, Debug)]
pub struct SandboxDebrisBurst {
    pub active: bool,
    pub age: f32,
    pub pos_a: Vec3,
    pub vel_a: Vec3,
    pub pos_b: Vec3,
    pub vel_b: Vec3,
    pub n_imp: Vec3,
    pub energy: f32,
    pub fresh_crust: f32,
    pub r_crust_a: f32,
    pub scale_b: f32,
}

impl Default for SandboxDebrisBurst {
    fn default() -> Self {
        Self {
            active: false,
            age: -1.0,
            pos_a: Vec3::ZERO,
            vel_a: Vec3::ZERO,
            pos_b: Vec3::ZERO,
            vel_b: Vec3::ZERO,
            n_imp: Vec3::X,
            energy: 1.0,
            fresh_crust: 1.0,
            r_crust_a: 0.34,
            scale_b: 1.0,
        }
    }
}

impl Default for SandboxGpuData {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SandboxImpactRecord {
    pub imp_loc_a: Vec3,
    pub imp_loc_b: Vec3,
    pub t_graz_a: Vec3,
    pub energy: f32,
    pub age: f32,
}

/// Interactive two-moon physics sandbox: both moons start stationary (`v = 0`) and can be
/// grabbed, dragged, and flung into each other with the mouse at any angle and speed!
/// Damage accumulates permanently across multiple impacts until Reset (`R`).
#[derive(Clone, Debug)]
pub struct MoonSandboxState {
    pub pos_a: Vec3,
    pub vel_a: Vec3,
    pub spin_a: f32,
    pub rot_a_z: f32,

    pub pos_b: Vec3,
    pub vel_b: Vec3,
    pub spin_b: f32,
    pub scale_b: f32,
    pub spin_enabled: bool,

    pub time_total: f32,
    pub has_impacted: bool,
    pub impact_count: u32,
    pub dt_impact: f32,
    pub first_impact_age: f32,
    pub impact_energy: f32,
    pub impact_normal: Vec3,
    pub imp_loc_a: Vec3,
    pub imp_loc_b: Vec3,
    pub t_graz_a: Vec3,
    pub spin_a_at_hit: f32,
    pub hit_pos_a: Vec3,
    pub hit_pos_b: Vec3,
    pub hit_pt: Vec3,
    pub vel_a_at_hit: Vec3,
    pub vel_b_at_hit: Vec3,

    // Cumulative history of up to 8 impacts (scars, craters & fractures never roll back!)
    pub impacts: Vec<SandboxImpactRecord>,
    // 4 independent simultaneous debris burst clouds (old rocks keep flying on new hits!)
    pub bursts: [SandboxDebrisBurst; MAX_DEBRIS_BURSTS],
    pub next_burst_slot: usize,

    // Latched permanent delamination state for Hero Plates #1 & #2 and Orbital Station
    pub plate1_tau: f32, // < 0 while still attached
    pub plate2_tau: f32, // < 0 while still attached
    pub station_tau: f32, // < 0 while still in low lunar orbit
    pub station_hit_time: f32,
    pub station_hit_pos_a: Vec3,
    pub station_hit_vel_a: Vec3,
    pub station_hit_n_imp: Vec3,
    pub station_hit_energy: f32,

    // Mouse drag state (body: None, Some(0) = Moon A, Some(1) = Moon B)
    pub grabbed: Option<usize>,
    pub drag_plane_depth: f32,
    pub drag_grab_offset_world: Vec3,
    pub drag_target_model: Vec3,
    pub drag_throw_vel: Vec3,
}

impl Default for MoonSandboxState {
    fn default() -> Self {
        Self::new()
    }
}

impl MoonSandboxState {
    pub const R_A: f32 = 0.34;
    pub const R_B: f32 = 0.20;

    pub fn new() -> Self {
        Self {
            pos_a: Vec3::new(-0.42, 0.0, 0.0),
            vel_a: Vec3::ZERO,
            spin_a: 0.0,
            rot_a_z: 0.0,
            pos_b: Vec3::new(0.46, 0.06, 0.0),
            vel_b: Vec3::ZERO,
            spin_b: 0.0,
            scale_b: 1.0,
            spin_enabled: true,
            time_total: 0.0,
            has_impacted: false,
            impact_count: 0,
            dt_impact: -1.0,
            first_impact_age: -1.0,
            impact_energy: 1.0,
            impact_normal: Vec3::X,
            imp_loc_a: Vec3::X,
            imp_loc_b: -Vec3::X,
            t_graz_a: Vec3::Y,
            spin_a_at_hit: 0.0,
            hit_pos_a: Vec3::ZERO,
            hit_pos_b: Vec3::ZERO,
            hit_pt: Vec3::ZERO,
            vel_a_at_hit: Vec3::ZERO,
            vel_b_at_hit: Vec3::ZERO,
            impacts: Vec::new(),
            bursts: [SandboxDebrisBurst::default(); MAX_DEBRIS_BURSTS],
            next_burst_slot: 0,
            plate1_tau: -1.0,
            plate2_tau: -1.0,
            station_tau: -1.0,
            station_hit_time: 0.0,
            station_hit_pos_a: Vec3::ZERO,
            station_hit_vel_a: Vec3::ZERO,
            station_hit_n_imp: Vec3::X,
            station_hit_energy: 1.0,
            grabbed: None,
            drag_plane_depth: 0.0,
            drag_grab_offset_world: Vec3::ZERO,
            drag_target_model: Vec3::ZERO,
            drag_throw_vel: Vec3::ZERO,
        }
    }

    pub fn reset(&mut self) {
        let keep_spin = self.spin_enabled;
        *self = Self::new();
        self.spin_enabled = keep_spin;
    }

    /// Ray-sphere intersection returning nearest positive distance `t`.
    fn ray_sphere(orig: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
        let oc = orig - center;
        let b = oc.dot(dir);
        let c = oc.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let t1 = -b - s;
        if t1 > 0.0 {
            Some(t1)
        } else {
            let t2 = -b + s;
            if t2 > 0.0 { Some(t2) } else { None }
        }
    }

    /// Try to grab Moon A (0) or Moon B (1) under the current 3D mouse ray.
    pub fn try_grab(
        &mut self,
        ray_orig: Vec3,
        ray_dir: Vec3,
        cam_fwd: Vec3,
        grid_center: Vec3,
        scale_vox: f32,
    ) -> Option<usize> {
        let ca = grid_center + self.pos_a * scale_vox;
        let cb = grid_center + self.pos_b * scale_vox;
        let hit_a = Self::ray_sphere(ray_orig, ray_dir, ca, Self::R_A * scale_vox * 1.12);
        let hit_b = Self::ray_sphere(
            ray_orig,
            ray_dir,
            cb,
            Self::R_B * self.scale_b * scale_vox * 1.25,
        );

        let picked = match (hit_a, hit_b) {
            (Some(ta), Some(tb)) => {
                if ta <= tb {
                    Some((0, ca))
                } else {
                    Some((1, cb))
                }
            }
            (Some(_), None) => Some((0, ca)),
            (None, Some(_)) => Some((1, cb)),
            (None, None) => None,
        };

        if let Some((idx, body_world)) = picked {
            let depth = (body_world - ray_orig).dot(cam_fwd).max(1.0);
            let denom = ray_dir.dot(cam_fwd);
            let plane_hit = if denom.abs() > 1e-4 {
                ray_orig + ray_dir * (depth / denom)
            } else {
                body_world
            };
            self.grabbed = Some(idx);
            self.drag_plane_depth = depth;
            self.drag_grab_offset_world = body_world - plane_hit;
            self.drag_target_model = if idx == 0 { self.pos_a } else { self.pos_b };
            self.drag_throw_vel = Vec3::ZERO;
            if idx == 0 {
                self.vel_a = Vec3::ZERO;
            } else {
                self.vel_b = Vec3::ZERO;
            }
            Some(idx)
        } else {
            None
        }
    }

    /// Update the 3D drag target while holding LMB on a moon.
    pub fn update_drag_ray(
        &mut self,
        ray_orig: Vec3,
        ray_dir: Vec3,
        cam_fwd: Vec3,
        grid_center: Vec3,
        scale_vox: f32,
    ) {
        if self.grabbed.is_none() {
            return;
        }
        let denom = ray_dir.dot(cam_fwd);
        if denom.abs() <= 1e-4 {
            return;
        }
        let t_plane = self.drag_plane_depth / denom;
        if t_plane <= 0.0 {
            return;
        }
        let target_world = ray_orig + ray_dir * t_plane + self.drag_grab_offset_world;
        let mut target_model = (target_world - grid_center) / scale_vox.max(1.0);
        // Keep dragged moon cleanly inside the interactive space arena
        let len = target_model.length();
        if len > 0.92 {
            target_model *= 0.92 / len;
        }
        self.drag_target_model = target_model;
    }

    /// Release the currently dragged moon, launching it with the player's slingshot velocity!
    pub fn release_grab(&mut self) {
        if let Some(idx) = self.grabbed.take() {
            let throw_v = self.drag_throw_vel.clamp_length_max(1.45);
            if idx == 0 {
                self.vel_a = throw_v;
            } else {
                self.vel_b = throw_v;
            }
            self.drag_throw_vel = Vec3::ZERO;
        }
    }

    /// Advance real-time Newtonian rigid-body physics + sub-stepped exact sphere collision!
    pub fn step(&mut self, dt_frame: f32) {
        let dt_total = dt_frame.clamp(0.0, 0.05);
        if dt_total <= 0.0 {
            return;
        }
        self.time_total += dt_total;
        if self.has_impacted {
            self.dt_impact += dt_total;
            self.first_impact_age += dt_total;
            for imp in &mut self.impacts {
                imp.age += dt_total;
            }
            for b in &mut self.bursts {
                if b.active {
                    b.age += dt_total;
                }
            }
            // Progressive permanent Moon B mass loss across cumulative impacts (never regrows!)
            let cumulative_e: f32 = self.impacts.iter().map(|i| i.energy).sum();
            let target_s = (1.0 - 0.14 * cumulative_e.min(2.6)).clamp(0.62, 0.94);
            let shrink_step = 1.0 - (-1.4 * dt_total).exp();
            self.scale_b = self.scale_b.min(self.scale_b + (target_s - self.scale_b) * shrink_step);

            // Latch Hero Tectonic Plates #1 & #2 permanently once ANY strong seismic wave reaches them!
            let seed1 = Vec3::new(-0.15, 0.52, -0.84).normalize();
            let seed2 = Vec3::new(0.42, -0.34, -0.84).normalize();
            if self.plate1_tau >= 0.0 {
                self.plate1_tau += dt_total;
            } else if self.impacts.iter().any(|imp| {
                imp.energy >= 0.55
                    && imp.age >= imp.imp_loc_a.dot(seed1).clamp(-1.0, 1.0).acos() / 0.52 + 0.45
            }) {
                self.plate1_tau = 0.0;
            }
            if self.plate2_tau >= 0.0 {
                self.plate2_tau += dt_total;
            } else if self.impacts.iter().any(|imp| {
                imp.energy >= 0.55
                    && imp.age >= imp.imp_loc_a.dot(seed2).clamp(-1.0, 1.0).acos() / 0.52 + 0.45
            }) {
                self.plate2_tau = 0.0;
            }

            // Latch tiny orbital station knock-off permanently on first shockwave arrival!
            if self.station_tau >= 0.0 {
                self.station_tau += dt_total;
            } else if self.first_impact_age >= 0.35 {
                self.station_tau = 0.0;
                self.station_hit_time = self.time_total;
                self.station_hit_pos_a = self.pos_a;
                self.station_hit_vel_a = self.vel_a;
                self.station_hit_n_imp = self.impact_normal;
                self.station_hit_energy = self.impact_energy;
            }
        }

        // Gentle idle planetary rotation; speeds up realistically after impact (toggleable via `K`)
        if self.spin_enabled {
            let spin_a_rate = if self.has_impacted {
                0.06 + 0.14 * self.impact_energy.min(1.4)
            } else {
                0.05
            };
            let spin_b_rate = if self.has_impacted {
                0.14 + 0.65 * self.impact_energy.min(1.4)
            } else {
                0.10
            };
            self.spin_a += spin_a_rate * dt_total;
            self.spin_b += spin_b_rate * dt_total;
            if self.has_impacted {
                self.rot_a_z -= 0.055 * self.impact_energy.min(1.4) * dt_total;
            }
        }

        const SUBSTEPS: usize = 8;
        let sub_dt = dt_total / SUBSTEPS as f32;

        for _ in 0..SUBSTEPS {
            // 1. Move grabbed moon smoothly toward cursor target & track slingshot throw velocity
            if let Some(idx) = self.grabbed {
                let cur = if idx == 0 { self.pos_a } else { self.pos_b };
                let alpha = 1.0 - (-24.0 * sub_dt).exp();
                let next = cur.lerp(self.drag_target_model, alpha);
                let inst_v = (next - cur) / sub_dt.max(1e-5);
                let v_alpha = 1.0 - (-14.0 * sub_dt).exp();
                self.drag_throw_vel = self
                    .drag_throw_vel
                    .lerp(inst_v, v_alpha)
                    .clamp_length_max(1.50);
                if idx == 0 {
                    self.pos_a = next;
                } else {
                    self.pos_b = next;
                }
            }

            // 2. Free Newtonian motion for non-grabbed moons (+ gentle post-impact tidal gravity)
            if self.grabbed != Some(0) {
                self.pos_a += self.vel_a * sub_dt;
            }
            if self.grabbed != Some(1) {
                if self.has_impacted {
                    let to_a = self.pos_a - self.pos_b;
                    let r2 = to_a.length_squared() + 0.25;
                    self.vel_b += to_a * (0.0085 / (r2 * r2.sqrt())) * sub_dt;
                }
                self.pos_b += self.vel_b * sub_dt;
            }

            // 3. Soft cosmic arena cushion: keeps both moons inside the interactive volume
            //    both before AND after impact (so you can inspect shattered moons or smash them again!)
            {
                let bounce = if self.has_impacted { -0.42 } else { -0.65 };
                for &(idx, r_pad) in &[(0usize, 0.76f32), (1usize, 0.86f32)] {
                    if self.grabbed == Some(idx) {
                        continue;
                    }
                    let (pos, vel) = if idx == 0 {
                        (&mut self.pos_a, &mut self.vel_a)
                    } else {
                        (&mut self.pos_b, &mut self.vel_b)
                    };
                    if self.has_impacted {
                        // Gentle space damping after impact so recoiling moons settle dramatically inside frame
                        *vel *= (-0.14 * sub_dt).exp();
                    }
                    if pos.x.abs() > r_pad {
                        pos.x = pos.x.signum() * r_pad;
                        if vel.x * pos.x > 0.0 {
                            vel.x *= bounce;
                        }
                    }
                    if pos.y.abs() > r_pad * 0.85 {
                        pos.y = pos.y.signum() * r_pad * 0.85;
                        if vel.y * pos.y > 0.0 {
                            vel.y *= bounce;
                        }
                    }
                    if pos.z.abs() > r_pad {
                        pos.z = pos.z.signum() * r_pad;
                        if vel.z * pos.z > 0.0 {
                            vel.z *= bounce;
                        }
                    }
                }
            }

            // 4. Exact real-time sphere-sphere collision detection & Newtonian impulse resolution!
            let diff = self.pos_b - self.pos_a;
            let dist = diff.length();
            let min_dist = Self::R_A + Self::R_B * self.scale_b - 0.015;
            if dist < min_dist {
                let n_imp = if dist > 1e-4 { diff / dist } else { Vec3::X };
                let pen = min_dist - dist;
                let v_a_eff = if self.grabbed == Some(0) {
                    self.drag_throw_vel
                } else {
                    self.vel_a
                };
                let v_b_eff = if self.grabbed == Some(1) {
                    self.drag_throw_vel
                } else {
                    self.vel_b
                };
                let v_rel = v_b_eff - v_a_eff;
                let v_n = v_rel.dot(n_imp);

                // Separate overlap by inverse mass ratio (Moon A is 4.2x heavier than Moon B)
                let inv_ma = 1.0 / 4.2f32;
                let inv_mb = 1.0f32;
                let inv_sum = inv_ma + inv_mb;
                self.pos_a -= n_imp * (pen * (inv_ma / inv_sum));
                self.pos_b += n_imp * (pen * (inv_mb / inv_sum));

                let can_explode = (!self.has_impacted && v_n < -0.035)
                    || (self.has_impacted && self.dt_impact > 0.35 && v_n < -0.055);

                if can_explode {
                    // FULL PLANETARY EXPLOSION (works on 1st, 2nd, 3rd... every hard smash!)
                    let j_imp = -1.22 * v_n / inv_sum;
                    let v_a_post = v_a_eff - n_imp * (j_imp * inv_ma);
                    let v_b_post = v_b_eff + n_imp * (j_imp * inv_mb * 0.68);
                    let energy = ((-v_n) / 0.28).clamp(0.45, 1.75);

                    // Exact inverse of `rot_z(rot_y(p_loc, spin_a), rot_a_z)` on Moon A
                    // so repeated hits from ANY angle ignite at the EXACT new contact spot!
                    let inv_rot_a =
                        Quat::from_rotation_y(-self.spin_a) * Quat::from_rotation_z(-self.rot_a_z);
                    let imp_loc_a = (inv_rot_a * n_imp).normalize();
                    let v_rel_loc_a = inv_rot_a * v_rel;
                    let tang = v_rel_loc_a - imp_loc_a * v_rel_loc_a.dot(imp_loc_a);
                    let t_graz_a = if tang.length_squared() > 1e-5 {
                        tang.normalize()
                    } else {
                        let ref_v = if imp_loc_a.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                        imp_loc_a.cross(ref_v).normalize()
                    };
                    // Exact inverse of `rot_y(rot_x(p_loc, spin_b * 0.7), -spin_b)` on Moon B!
                    let imp_loc_b = (Quat::from_rotation_x(-self.spin_b * 0.7)
                        * Quat::from_rotation_y(self.spin_b)
                        * (-n_imp))
                        .normalize();

                    if !self.has_impacted {
                        self.first_impact_age = 0.0;
                    }
                    self.has_impacted = true;
                    self.impact_count += 1;
                    self.dt_impact = 0.0;
                    self.impact_energy = energy;
                    self.impact_normal = n_imp;
                    self.imp_loc_a = imp_loc_a;
                    self.imp_loc_b = imp_loc_b;
                    self.t_graz_a = t_graz_a;
                    self.spin_a_at_hit = self.spin_a;
                    self.hit_pos_a = self.pos_a;
                    self.hit_pos_b = self.pos_b;
                    self.hit_pt = self.pos_a + n_imp * (Self::R_A - 0.01);
                    self.vel_a_at_hit = v_a_post;
                    self.vel_b_at_hit = v_b_post;
                    self.vel_a = v_a_post;
                    self.vel_b = v_b_post;

                    // Estimate how much intact Moon A crust actually remains at `imp_loc_a`
                    // before this new impact (so new debris spawns ONLY from freshly broken lunar crust!)
                    let mut r_before = Self::R_A;
                    for prev in &self.impacts {
                        let ang = imp_loc_a.dot(prev.imp_loc_a).clamp(-1.0, 1.0).acos();
                        let prev_r = 0.72 * prev.energy.clamp(0.55, 1.35).sqrt();
                        if ang < prev_r {
                            let d = ang / prev_r.max(1e-4);
                            let bowl = 1.0 - d * d;
                            let flat_bowl = bowl.min(0.80 + 0.20 * bowl);
                            r_before -= 0.115 * flat_bowl * prev.energy.clamp(0.55, 1.35);
                        }
                    }
                    let seed1 = Vec3::new(-0.15, 0.52, -0.84).normalize();
                    let seed2 = Vec3::new(0.42, -0.34, -0.84).normalize();
                    if self.plate1_tau >= 0.0 && imp_loc_a.dot(seed1) > 0.80 {
                        r_before = r_before.min(0.256);
                    }
                    if self.plate2_tau >= 0.0 && imp_loc_a.dot(seed2) > 0.80 {
                        r_before = r_before.min(0.256);
                    }
                    let r_crust_a = r_before.clamp(0.155, Self::R_A);
                    // 1.0 when smashing fresh intact crust; tapers down if hitting an already-excavated pit!
                    let fresh_crust = ((r_crust_a - 0.145) / (Self::R_A - 0.145)).clamp(0.20, 1.0);

                    // Allocate the next independent debris burst slot (up to 4 clouds flying simultaneously!)
                    let slot = self.next_burst_slot % MAX_DEBRIS_BURSTS;
                    self.next_burst_slot = (self.next_burst_slot + 1) % MAX_DEBRIS_BURSTS;
                    self.bursts[slot] = SandboxDebrisBurst {
                        active: true,
                        age: 0.0,
                        pos_a: self.pos_a,
                        vel_a: v_a_post,
                        pos_b: self.pos_b,
                        vel_b: v_b_post,
                        n_imp,
                        energy,
                        fresh_crust,
                        r_crust_a,
                        scale_b: self.scale_b,
                    };

                    // Append to cumulative impact history (up to 8 permanent craters & fracture networks!)
                    let rec = SandboxImpactRecord {
                        imp_loc_a,
                        imp_loc_b,
                        t_graz_a,
                        energy,
                        age: 0.0,
                    };
                    if self.impacts.len() < MAX_SANDBOX_IMPACTS {
                        self.impacts.push(rec);
                    } else {
                        // Keep earliest huge scar + rotate older middle slots while appending newest!
                        self.impacts.remove(1);
                        self.impacts.push(rec);
                    }

                    // Release grab on impact so both moons recoil naturally!
                    self.grabbed = None;
                    self.drag_throw_vel = Vec3::ZERO;
                } else if v_n < 0.0 {
                    // Gentle low-speed bump or within 0.35s cooldown
                    let restitution = if self.has_impacted { 0.35 } else { 0.20 };
                    let j = -(1.0 + restitution) * v_n / inv_sum;
                    if self.grabbed != Some(0) {
                        self.vel_a = v_a_eff - n_imp * (j * inv_ma);
                    }
                    if self.grabbed != Some(1) {
                        self.vel_b = v_b_eff + n_imp * (j * inv_mb);
                    }
                }
            }
        }
    }

    pub fn to_gpu(&self) -> SandboxGpuData {
        let mut imp_a_hist = [[0.0f32; 4]; MAX_SANDBOX_IMPACTS];
        let mut imp_b_hist = [[0.0f32; 4]; MAX_SANDBOX_IMPACTS];
        let mut t_graz_hist = [[0.0f32; 4]; MAX_SANDBOX_IMPACTS];
        let n = self.impacts.len().min(MAX_SANDBOX_IMPACTS);
        for (i, rec) in self.impacts.iter().take(n).enumerate() {
            imp_a_hist[i] = [rec.imp_loc_a.x, rec.imp_loc_a.y, rec.imp_loc_a.z, rec.energy];
            imp_b_hist[i] = [rec.imp_loc_b.x, rec.imp_loc_b.y, rec.imp_loc_b.z, rec.age];
            t_graz_hist[i] = [rec.t_graz_a.x, rec.t_graz_a.y, rec.t_graz_a.z, 0.0];
        }

        let mut burst_pos_a = [[0.0f32; 4]; MAX_DEBRIS_BURSTS];
        let mut burst_vel_a = [[0.0f32; 4]; MAX_DEBRIS_BURSTS];
        let mut burst_nimp = [[0.0f32; 4]; MAX_DEBRIS_BURSTS];
        let mut burst_pos_b = [[0.0f32; 4]; MAX_DEBRIS_BURSTS];
        let mut burst_vel_b = [[0.0f32; 4]; MAX_DEBRIS_BURSTS];
        for (s, b) in self.bursts.iter().enumerate() {
            burst_pos_a[s] = [b.pos_a.x, b.pos_a.y, b.pos_a.z, if b.active { b.age } else { -1.0 }];
            burst_vel_a[s] = [b.vel_a.x, b.vel_a.y, b.vel_a.z, b.energy];
            burst_nimp[s] = [b.n_imp.x, b.n_imp.y, b.n_imp.z, b.fresh_crust];
            burst_pos_b[s] = [b.pos_b.x, b.pos_b.y, b.pos_b.z, b.r_crust_a];
            burst_vel_b[s] = [b.vel_b.x, b.vel_b.y, b.vel_b.z, b.scale_b];
        }

        SandboxGpuData {
            pos_a_spin: [self.pos_a.x, self.pos_a.y, self.pos_a.z, self.spin_a],
            pos_b_spin: [self.pos_b.x, self.pos_b.y, self.pos_b.z, self.spin_b],
            vel_a_dt: [
                self.vel_a_at_hit.x,
                self.vel_a_at_hit.y,
                self.vel_a_at_hit.z,
                if self.has_impacted { self.dt_impact } else { -1.0 },
            ],
            vel_b_energy: [
                self.vel_b_at_hit.x,
                self.vel_b_at_hit.y,
                self.vel_b_at_hit.z,
                self.impact_energy,
            ],
            impact_n_tilt: [
                self.impact_normal.x,
                self.impact_normal.y,
                self.impact_normal.z,
                self.rot_a_z,
            ],
            imp_loc_a_sb: [
                self.imp_loc_a.x,
                self.imp_loc_a.y,
                self.imp_loc_a.z,
                self.scale_b,
            ],
            imp_loc_b_time: [
                self.imp_loc_b.x,
                self.imp_loc_b.y,
                self.imp_loc_b.z,
                self.time_total,
            ],
            t_graz_a: [
                self.t_graz_a.x,
                self.t_graz_a.y,
                self.t_graz_a.z,
                self.first_impact_age.max(0.0),
            ],
            hit_pos_a: [self.hit_pos_a.x, self.hit_pos_a.y, self.hit_pos_a.z, n as f32],
            hit_pos_b: [
                self.hit_pos_b.x,
                self.hit_pos_b.y,
                self.hit_pos_b.z,
                self.plate1_tau,
            ],
            hit_pt_pad: [
                self.hit_pt.x,
                self.hit_pt.y,
                self.hit_pt.z,
                self.plate2_tau,
            ],
            station_hit: [
                self.station_hit_pos_a.x,
                self.station_hit_pos_a.y,
                self.station_hit_pos_a.z,
                self.station_tau,
            ],
            station_vel: [
                self.station_hit_vel_a.x,
                self.station_hit_vel_a.y,
                self.station_hit_vel_a.z,
                self.station_hit_time,
            ],
            station_nimp: [
                self.station_hit_n_imp.x,
                self.station_hit_n_imp.y,
                self.station_hit_n_imp.z,
                self.station_hit_energy,
            ],
            imp_a_hist,
            imp_b_hist,
            t_graz_hist,
            burst_pos_a,
            burst_vel_a,
            burst_nimp,
            burst_pos_b,
            burst_vel_b,
        }
    }

    /// Floating-Origin relative positions `(impact_pos, moon_a_pos, moon_b_pos, moon_b_radius_vox, heat, dt, cumulative_wave_age)`
    /// for fragment magma lighting, volumetric glow, and optical lens flare (exact in `f64` up to 10^15 m!).
    pub fn world_render_params_rel(
        &self,
        grid_center_d: DVec3,
        origin_d: DVec3,
        scale_vox_d: f64,
    ) -> (Vec3, Vec3, Vec3, f32, f32, f32, f32) {
        let world_a = (grid_center_d + self.pos_a.as_dvec3() * scale_vox_d - origin_d).as_vec3();
        let world_b = (grid_center_d + self.pos_b.as_dvec3() * scale_vox_d - origin_d).as_vec3();
        let moon_b_r = (scale_vox_d * Self::R_B as f64 * self.scale_b as f64) as f32;
        if !self.has_impacted {
            return (world_a, world_a, world_b, moon_b_r, 0.0, 0.0, 0.0);
        }
        let dt = self.dt_impact.max(0.0);
        let crater_dir = Quat::from_rotation_z(self.rot_a_z)
            * Quat::from_rotation_y(self.spin_a)
            * self.imp_loc_a;
        let world_imp = (grid_center_d + (self.pos_a + crater_dir * 0.32).as_dvec3() * scale_vox_d - origin_d).as_vec3();
        let flash = (dt / 0.22).clamp(0.0, 1.0);
        let residual = if self.impact_count > 1 { 0.48 } else { 0.0 };
        let cool = (-dt * 0.09).exp();
        let heat = ((flash * cool * self.impact_energy.clamp(0.55, 1.35)).max(residual)).clamp(0.0, 1.25);
        let cum_wave = if self.impact_count > 1 {
            8.0
        } else {
            self.first_impact_age.max(dt)
        };
        (world_imp, world_a, world_b, moon_b_r, heat, dt, cum_wave)
    }

    /// World-space positions `(impact_pos, moon_a_pos, moon_b_pos, moon_b_radius_vox, heat, dt, cumulative_wave_age)`
    /// for fragment magma lighting, volumetric glow, and optical lens flare.
    pub fn world_render_params(
        &self,
        grid_center: Vec3,
        scale_vox: f32,
    ) -> (Vec3, Vec3, Vec3, f32, f32, f32, f32) {
        self.world_render_params_rel(grid_center.as_dvec3(), DVec3::ZERO, scale_vox as f64)
    }
}

/// Compact 48-byte std430 GPU crater record for infinite-resolution per-voxel lunar sculpting.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLunarCrater {
    pub dir_rad: [f32; 4], // xyz = unit dir on moon sphere, w = angular radius (rad)
    pub shape: [f32; 4],   // x = depth, y = rim_height, z = floor_flat, w = central_peak
    pub detail: [f32; 4],  // x = terrace_amp, y = rim_warp, z = ejecta_amp, w = erase_strength
}

#[derive(Clone, Debug)]
pub struct PolyMesh {
    pub name: String,
    pub preset: PolyModelPreset,
    pub vertices: Vec<GpuPolyVertex>,
    pub triangles: Vec<GpuPolyTri>,
    /// Number of leading triangles replaced by analytic per-voxel GPU sculpting in `SparseVoxelPipeline`.
    pub analytic_skip_tris: u32,
    /// GPU crater catalog (first `lunar_crater_split` belong to Moon A / CrateredMoon, rest to Moon B).
    pub lunar_craters: Vec<GpuLunarCrater>,
    pub lunar_crater_split: u32,
}

impl PolyMesh {
    fn new(name: impl Into<String>, preset: PolyModelPreset) -> Self {
        Self {
            name: name.into(),
            preset,
            vertices: Vec::new(),
            triangles: Vec::new(),
            analytic_skip_tris: 0,
            lunar_craters: Vec::new(),
            lunar_crater_split: 0,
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

}

/// Fast deterministic 3D lattice value noise in `[-1, 1]` for planetary relief & craters.
#[inline]
fn lunar_hash3(ix: i32, iy: i32, iz: i32, s: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ (iz as u32).wrapping_mul(2_147_483_647)
        ^ s.wrapping_mul(1_597_334_677);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn lunar_noise3(p: Vec3, s: u32) -> f32 {
    let f = p.floor();
    let u = p - f;
    let uu = u * u * (Vec3::splat(3.0) - u * 2.0);
    let ix = f.x as i32;
    let iy = f.y as i32;
    let iz = f.z as i32;
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(lunar_hash3(ix, iy, iz, s), lunar_hash3(ix + 1, iy, iz, s), uu.x);
    let x10 = lerp(lunar_hash3(ix, iy + 1, iz, s), lunar_hash3(ix + 1, iy + 1, iz, s), uu.x);
    let x01 = lerp(lunar_hash3(ix, iy, iz + 1, s), lunar_hash3(ix + 1, iy, iz + 1, s), uu.x);
    let x11 = lerp(lunar_hash3(ix, iy + 1, iz + 1, s), lunar_hash3(ix + 1, iy + 1, iz + 1, s), uu.x);
    lerp(lerp(x00, x10, uu.y), lerp(x01, x11, uu.y), uu.z) * 2.0 - 1.0
}

#[derive(Clone, Copy)]
struct LunarCrater {
    dir: Vec3,
    radius: f32,         // angular radius in radians
    cos_cutoff: f32,     // cos(radius * 1.92) for fast rejection
    depth: f32,          // bowl depth (fraction of moon radius)
    rim_height: f32,     // raised ejecta rim peak
    floor_flat: f32,     // flat floor clamp in [0, 1]
    central_peak: f32,   // central rebound mountain height
    terrace_amp: f32,    // terraced inner wall slump steps
    rim_warp: f32,       // irregular polygonal rim modulation
    ejecta_amp: f32,     // radial ejecta ridge blanket outside rim
    erase_strength: f32, // how strongly this younger crater resurfaces older terrain inside bowl
    seed: u32,
}

const LUNAR_GRID_RES: usize = 8;

/// Cubemap-accelerated planetary lunar topography catalog (6 x 8 x 8 spatial cells).
/// Evaluates hundreds of multi-scale terraced craters + 4-octave ridged highland mountains in <15ms!
struct LunarCatalog {
    craters: Vec<LunarCrater>,
    cells: Vec<Vec<u16>>,
    noise_seed: u32,
    relief_scale: f32,
    clamp_min: f32,
    clamp_max: f32,
}

impl LunarCatalog {
    #[inline]
    fn cell_index(n: Vec3) -> usize {
        let ax = n.x.abs();
        let ay = n.y.abs();
        let az = n.z.abs();
        let (face, u, v) = if ax >= ay && ax >= az {
            if n.x >= 0.0 { (0usize, -n.z / ax, -n.y / ax) } else { (1, n.z / ax, -n.y / ax) }
        } else if ay >= ax && ay >= az {
            if n.y >= 0.0 { (2, n.x / ay, n.z / ay) } else { (3, n.x / ay, -n.z / ay) }
        } else if n.z >= 0.0 {
            (4, n.x / az, -n.y / az)
        } else {
            (5, -n.x / az, -n.y / az)
        };
        let ix = (((u * 0.5 + 0.5) * LUNAR_GRID_RES as f32) as isize)
            .clamp(0, (LUNAR_GRID_RES - 1) as isize) as usize;
        let iy = (((v * 0.5 + 0.5) * LUNAR_GRID_RES as f32) as isize)
            .clamp(0, (LUNAR_GRID_RES - 1) as isize) as usize;
        (face * LUNAR_GRID_RES + iy) * LUNAR_GRID_RES + ix
    }

    fn cell_center(face: usize, ix: usize, iy: usize) -> Vec3 {
        let u = ((ix as f32 + 0.5) / LUNAR_GRID_RES as f32) * 2.0 - 1.0;
        let v = ((iy as f32 + 0.5) / LUNAR_GRID_RES as f32) * 2.0 - 1.0;
        let p = match face {
            0 => Vec3::new(1.0, -v, -u),
            1 => Vec3::new(-1.0, -v, u),
            2 => Vec3::new(u, 1.0, v),
            3 => Vec3::new(u, -1.0, -v),
            4 => Vec3::new(u, -v, 1.0),
            _ => Vec3::new(-u, -v, -1.0),
        };
        p.normalize()
    }

    /// Generate a realistic planetary power-law crater catalog (smaller, crisper, deeper geological detail).
    /// `counts = [maria, complex_large, crisp_medium, small, micro]`
    fn generate(
        counts: [usize; 5],
        relief_scale: f32,
        clamp_min: f32,
        clamp_max: f32,
        noise_seed: u32,
        rng: &mut dyn FnMut() -> f32,
    ) -> Self {
        let mut rand_dir = |r: &mut dyn FnMut() -> f32| -> Vec3 {
            let z = r() * 2.0 - 1.0;
            let a = r() * TAU;
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r_xy * a.cos(), z, r_xy * a.sin())
        };

        let total: usize = counts.iter().sum();
        let mut craters = Vec::with_capacity(total);
        let mut cid: u32 = 1;

        // 0) Ancient Maria / Wide Flooded Basins (gentle, shallow planetary seas вЂ” no cartoon golf-ball dents!)
        for _ in 0..counts[0] {
            let dir = rand_dir(rng);
            let radius = 0.165 + rng() * 0.085;
            craters.push(LunarCrater {
                dir,
                radius,
                cos_cutoff: (radius * 1.92).min(std::f32::consts::PI).cos(),
                depth: (0.024 + rng() * 0.010) * relief_scale,
                rim_height: (0.012 + rng() * 0.005) * relief_scale,
                floor_flat: 0.44 + rng() * 0.12,
                central_peak: 0.0,
                terrace_amp: 0.0022 * relief_scale,
                rim_warp: 0.085,
                ejecta_amp: 0.0038 * relief_scale,
                erase_strength: 0.25,
                seed: noise_seed ^ cid.wrapping_mul(2654435761),
            });
            cid += 1;
        }

        // 1) Complex Large Craters (Tycho / Copernicus scale: compact radius, terraced walls, central peaks, rays!)
        for i in 0..counts[1] {
            let dir = rand_dir(rng);
            let radius = 0.056 + rng() * 0.048;
            let depth = (0.024 + radius * 0.20) * relief_scale;
            craters.push(LunarCrater {
                dir,
                radius,
                cos_cutoff: (radius * 1.92).min(std::f32::consts::PI).cos(),
                depth,
                rim_height: depth * (0.48 + rng() * 0.10),
                floor_flat: 0.62 + rng() * 0.14,
                central_peak: if i % 3 != 2 { depth * (0.42 + rng() * 0.18) } else { 0.0 },
                terrace_amp: depth * 0.095,
                rim_warp: 0.070,
                ejecta_amp: depth * 0.14,
                erase_strength: 0.52,
                seed: noise_seed ^ cid.wrapping_mul(2654435761),
            });
            cid += 1;
        }

        // 2) Crisp Medium Craters (deep clean bowls, sharp elevated lips, subtle inner terraces)
        for i in 0..counts[2] {
            let dir = rand_dir(rng);
            let radius = 0.026 + rng() * 0.028;
            let depth = (0.014 + radius * 0.30) * relief_scale;
            craters.push(LunarCrater {
                dir,
                radius,
                cos_cutoff: (radius * 1.92).min(std::f32::consts::PI).cos(),
                depth,
                rim_height: depth * (0.46 + rng() * 0.10),
                floor_flat: 0.78 + rng() * 0.10,
                central_peak: if radius > 0.044 && i % 4 == 0 { depth * 0.32 } else { 0.0 },
                terrace_amp: if radius > 0.038 { depth * 0.055 } else { 0.0 },
                rim_warp: 0.052,
                ejecta_amp: depth * 0.09,
                erase_strength: 0.58,
                seed: noise_seed ^ cid.wrapping_mul(2654435761),
            });
            cid += 1;
        }

        // 3) Small Sharp Craters (dense overlapping pockmarks across maria floors & highland ridges)
        for _ in 0..counts[3] {
            let dir = rand_dir(rng);
            let radius = 0.0145 + rng() * 0.0115;
            let depth = (0.0085 + radius * 0.34) * relief_scale;
            craters.push(LunarCrater {
                dir,
                radius,
                cos_cutoff: (radius * 1.92).min(std::f32::consts::PI).cos(),
                depth,
                rim_height: depth * 0.44,
                floor_flat: 0.88,
                central_peak: 0.0,
                terrace_amp: 0.0,
                rim_warp: 0.035,
                ejecta_amp: 0.0,
                erase_strength: 0.45,
                seed: noise_seed ^ cid.wrapping_mul(2654435761),
            });
            cid += 1;
        }

        // 4) Fine Micro-Craters (razor-sharp circular micro-impacts down to 0.0036 rad baked into 2048^2 cubemap!)
        for _ in 0..counts[4] {
            let dir = rand_dir(rng);
            let u = rng();
            let radius = 0.0036 + u * u * 0.0110;
            let depth = (0.0038 + radius * 0.35) * relief_scale;
            craters.push(LunarCrater {
                dir,
                radius,
                cos_cutoff: (radius * 1.92).min(std::f32::consts::PI).cos(),
                depth,
                rim_height: depth * 0.44,
                floor_flat: 0.90,
                central_peak: 0.0,
                terrace_amp: 0.0,
                rim_warp: 0.0,
                ejecta_amp: 0.0,
                erase_strength: 0.38,
                seed: noise_seed ^ cid.wrapping_mul(2654435761),
            });
            cid += 1;
        }

        // Build conservative 6x8x8 cubemap lookup table (cell half-angle <= 0.22 rad)
        let num_cells = 6 * LUNAR_GRID_RES * LUNAR_GRID_RES;
        let mut cells: Vec<Vec<u16>> = vec![Vec::new(); num_cells];
        let mut centers = Vec::with_capacity(num_cells);
        for f in 0..6 {
            for iy in 0..LUNAR_GRID_RES {
                for ix in 0..LUNAR_GRID_RES {
                    centers.push(Self::cell_center(f, ix, iy));
                }
            }
        }
        const CELL_MARGIN: f32 = 0.25;
        for (idx, c) in craters.iter().enumerate() {
            let cos_bound = (c.radius * 1.92 + CELL_MARGIN).min(std::f32::consts::PI).cos();
            for (cell_i, &cc) in centers.iter().enumerate() {
                if cc.dot(c.dir) >= cos_bound {
                    cells[cell_i].push(idx as u16);
                }
            }
        }

        Self {
            craters,
            cells,
            noise_seed,
            relief_scale,
            clamp_min,
            clamp_max,
        }
    }

    fn to_gpu(&self) -> Vec<GpuLunarCrater> {
        self.craters
            .iter()
            .map(|c| GpuLunarCrater {
                dir_rad: [c.dir.x, c.dir.y, c.dir.z, c.radius],
                shape: [c.depth, c.rim_height, c.floor_flat, c.central_peak],
                detail: [c.terrace_amp, c.rim_warp, c.ejecta_amp, c.erase_strength],
            })
            .collect()
    }

    #[inline]
    fn eval_relief(&self, n: Vec3) -> f32 {
        let smooth_max = |a: f32, b: f32, k: f32| -> f32 {
            let h = (k - (a - b).abs()).max(0.0) / k;
            a.max(b) + h * h * k * 0.25
        };

        // 5-octave planetary highland terrain: exact parity with `lunar_bake_base.comp`!
        let s = self.noise_seed;
        let n1 = lunar_noise3(n * 3.1 + Vec3::new(1.3, 2.7, 0.9), s);
        let r2 = 1.0 - lunar_noise3(n * 7.4 + Vec3::new(4.1, -1.8, 3.2), s ^ 0x1357_9BDF).abs();
        let r3 = 1.0 - lunar_noise3(n * 16.5 + Vec3::new(-2.9, 5.4, -4.1), s ^ 0x2468_ACE0).abs();
        let n4 = lunar_noise3(n * 36.0 + Vec3::new(7.2, -6.1, 2.5), s ^ 0x55AA_33CC);
        let n5 = lunar_noise3(n * 78.0 + Vec3::new(-5.1, 3.8, -6.4), s ^ 0x9933_CC55);

        // Concentrate ridged mountain belts in highlands (n1 > 0) while leaving maria smoother
        let highland_mask = ((n1 + 0.35) * 0.8695).clamp(0.18, 1.0);
        let mut disp = (n1 * 0.0115
            + (r2 * r2 - 0.38) * 0.0085 * highland_mask
            + (r3 * r3 - 0.38) * 0.0038 * highland_mask
            + n4 * 0.0016
            + n5 * 0.00075)
            * self.relief_scale;

        let cell_idx = Self::cell_index(n);
        for &ci in &self.cells[cell_idx] {
            let c = &self.craters[ci as usize];
            let cos_a = n.dot(c.dir).clamp(-1.0, 1.0);
            if cos_a < c.cos_cutoff {
                continue;
            }
            let ang = cos_a.acos();

            // Subtle polygonal / rocky rim irregularity on medium & large craters
            let eff_r = if c.rim_warp > 0.0 {
                let freq = (1.9 / c.radius).clamp(7.0, 32.0);
                let rw = lunar_noise3(n * freq + c.dir * 5.3, c.seed);
                c.radius * (1.0 + rw * c.rim_warp)
            } else {
                c.radius
            };
            let d = ang / eff_r;
            if d >= 1.85 {
                continue;
            }

            if d < 1.0 {
                let raw_bowl = (d * d - 1.0) * c.depth;
                let flat_floor = -c.floor_flat * c.depth;
                let mut bowl = smooth_max(raw_bowl, flat_floor, (c.depth * 0.20).max(1e-5));

                // Terraced inner slump walls (2-3 crisp geological steps descending to the floor)
                if c.terrace_amp > 0.0 && d > 0.56 && d < 0.98 {
                    let wt = (d - 0.56) / 0.42;
                    let env = (wt * std::f32::consts::PI).sin();
                    bowl += (wt * TAU * 2.5).sin() * c.terrace_amp * env;
                }

                // Central rebound mountain peak (slightly irregular rocky spire)
                if c.central_peak > 0.0 && d < 0.34 {
                    let pk = (-((d / 0.13) * (d / 0.13))).exp();
                    let p_mod = 0.85 + 0.30 * lunar_noise3(n * 42.0, c.seed ^ 0x7777);
                    bowl += c.central_peak * pk * p_mod;
                }

                // Younger crater resurfaces older underlying rims inside its bowl
                let d2 = d * d;
                let erase = c.erase_strength * (1.0 - d2 * d2).clamp(0.0, 1.0);
                disp = disp * (1.0 - erase) + bowl;
            }

            // Sharp asymmetric raised ejecta rim peaking at d = 1.0
            if d > 0.72 && d < 1.82 {
                let sigma = if d < 1.0 { 0.125 } else { 0.25 };
                let t = (d - 1.0) / sigma;
                let mut rim = c.rim_height * (-t * t).exp();

                // Radial hummocky ejecta ridges & ray streaks extending beyond the rim
                if c.ejecta_amp > 0.0 && d > 1.0 {
                    let tang = n - c.dir * cos_a;
                    let tlen = tang.length();
                    if tlen > 1e-5 {
                        let u_ray = tang / tlen;
                        let rays = lunar_noise3(u_ray * 6.5 + c.dir * 3.1, c.seed ^ 0xBEEF);
                        let falloff = ((1.82 - d) / 0.82).clamp(0.0, 1.0);
                        rim += c.ejecta_amp * (0.35 + 0.65 * rays.max(0.0)) * falloff * falloff;
                    }
                }
                disp += rim;
            }
        }

        disp.clamp(self.clamp_min, self.clamp_max)
    }
}

static SHARED_CRATERED_MOON_CATALOG: std::sync::OnceLock<LunarCatalog> = std::sync::OnceLock::new();

fn shared_cratered_moon_catalog() -> &'static LunarCatalog {
    SHARED_CRATERED_MOON_CATALOG.get_or_init(|| {
        let mut seed: u64 = 0x4C55_4E41_525F_3232; // "LUNAR_22"
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };
        LunarCatalog::generate(
            [4, 24, 110, 302, 660],
            1.15,
            -0.085,
            0.072,
            0x4C55_4E41,
            &mut next_f32,
        )
    })
}

/// 5. Infinite-Resolution Analytic Planetary Cratered Moon
///    In `SparseVoxelPipeline`, sculpted per-voxel on GPU with 850 power-law craters (zero hexagons
///    at any scale 1x..53x+!). Retains a fast subdiv-5 watertight poly fallback for dense tests.
pub fn build_cratered_moon() -> PolyMesh {
    let (verts, tris) = build_icosphere_geometry(5);

    // Deterministic xorshift RNG for reproducible, natural lunar crater catalog
    let mut seed: u64 = 0x4C55_4E41_525F_3232; // "LUNAR_22"
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32) / ((1u32 << 24) as f32)
    };

    // 4 maria + 24 complex terraced craters + 110 medium + 302 small + 660 micro = 1,100 craters!
    let catalog = LunarCatalog::generate(
        [4, 24, 110, 302, 660],
        1.15,
        -0.085,
        0.072,
        0x4C55_4E41,
        &mut next_f32,
    );

    let gpu_verts: Vec<GpuPolyVertex> = verts
        .par_iter()
        .map(|&n| {
            let disp = catalog.eval_relief(n);
            let r = 0.88 * (1.0 + disp);
            let p = n * r;
            GpuPolyVertex {
                pos: [p.x, p.y, p.z, disp],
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
    mesh.analytic_skip_tris = mesh.triangles.len() as u32;
    mesh.lunar_craters = catalog.to_gpu();
    mesh.lunar_crater_split = mesh.lunar_craters.len() as u32;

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

    // Helper: realistic planetary-scale moon powered by `LunarCatalog` (compact terraced craters,
    // central peaks, ejecta rays, overlapping micro-pockmarks & 4-octave ridged highland mountains).
    let append_planetary_moon = |mesh: &mut PolyMesh,
                                 subdivs: usize,
                                 base_r: f32,
                                 part_id: f32,
                                 counts: [usize; 5],
                                 relief_scale: f32,
                                 noise_seed: u32,
                                 rng: &mut dyn FnMut() -> f32|
     -> LunarCatalog {
        let (unit_verts, tris) = build_icosphere_geometry(subdivs);
        let catalog = LunarCatalog::generate(
            counts,
            relief_scale,
            -0.068,
            0.056,
            noise_seed,
            rng,
        );

        let base_v = mesh.vertices.len() as u32;
        let gpu_verts: Vec<GpuPolyVertex> = unit_verts
            .par_iter()
            .map(|&n| {
                let disp = catalog.eval_relief(n);
                let r = base_r * (1.0 + disp);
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
        catalog
    };

    // 1. Primary Planetary Moon A (part_id = 0, r = 0.34)
    //    In `SparseVoxelPipeline`, sculpted per-voxel analytically on GPU with 720 crisp circular craters
    //    (subdiv-5 mesh retained only as fast watertight fallback for dense tests).
    let moon_a_catalog = append_planetary_moon(
        &mut mesh,
        5,
        0.34,
        0.0,
        [3, 22, 98, 277, 560],
        0.92,
        0x4D4F_4F4E,
        &mut next_f32,
    );

    // 2. Impactor Planetary Moon B (part_id = 1, r = 0.20)
    //    Sculpted per-voxel analytically on GPU with 460 crisp circular craters (zero hexagons at any zoom!).
    let moon_b_catalog = append_planetary_moon(
        &mut mesh,
        5,
        0.20,
        1.0,
        [2, 14, 58, 156, 230],
        1.02,
        0x5448_4549,
        &mut next_f32,
    );

    // 2b. TWO HERO DETACHING TECTONIC CRUST PLATES (pid = 342 & pid = 343):
    //     Sculpted per-voxel analytically on GPU in `SparseVoxelPipeline` (subdiv-5 watertight fallback for dense).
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
                // Match Moon A's exact planetary crater & highland relief
                let disp = moon_a_catalog.eval_relief(n);
                let r_top = 0.342 * (1.0 + disp);
                // Rough fractured jagged mantle underside at r_bot ~ 0.288..0.304 (strictly below r_top!)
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

    // All triangles pushed so far (Moon A + Moon B + Hero Plates #1/#2) are sculpted per-voxel
    // analytically in `SparseVoxelPipeline`; everything after this (station + 340 rocks) stays polygonal!
    mesh.analytic_skip_tris = mesh.triangles.len() as u32;
    let mut gpu_craters = moon_a_catalog.to_gpu();
    mesh.lunar_crater_split = gpu_craters.len() as u32;
    gpu_craters.extend(moon_b_catalog.to_gpu());
    mesh.lunar_craters = gpu_craters;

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
        PolyModelPreset::CrateredMoon => build_cratered_moon(),
        PolyModelPreset::MoonCollision => build_moon_collision(),
        PolyModelPreset::MoonSandbox => {
            let mut m = build_moon_collision();
            m.name = "Two-Moon Interactive Sandbox".to_string();
            m.preset = PolyModelPreset::MoonSandbox;
            m
        }
        PolyModelPreset::LunarBombardment => {
            let mut m = build_cratered_moon();
            m.name = "Lunar Bombardment (1km Meteors)".to_string();
            m.preset = PolyModelPreset::LunarBombardment;
            m
        }
        PolyModelPreset::CustomObj => build_cratered_moon(),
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
    lunar_craters_buffer: Subbuffer<[GpuLunarCrater]>,
    lunar_crater_count_a: u32,
    lunar_crater_count_b: u32,
    analytic_skip_tris: u32,
    sandbox_buffer: Subbuffer<SandboxGpuData>,
    bombard_buffer: Subbuffer<BombardGpuData>,
    bombard_active_bodies: u32,
    bombard_crater_sig: u64,
    dummy_u32_buffer: Subbuffer<[u32]>,
    dummy_uvec4_buffer: Subbuffer<[[u32; 4]]>,
    tri_count: u32,
    vert_count: u32,
    mesh_name: String,
    preset: PolyModelPreset,
    scale_mul: f32,
    explicit_radius_voxels: Option<f32>,
    rotation_time_override: Option<f32>,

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
        let (lunar_craters_buffer, lunar_crater_count_a, lunar_crater_count_b) =
            Self::upload_lunar_craters(&memory_allocator, initial_mesh);
        let sandbox_buffer = Buffer::from_data(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            SandboxGpuData::default(),
        )
        .expect("Failed to create sandbox uniform buffer");

        let bombard_buffer = Buffer::from_data(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            BombardGpuData::default(),
        )
        .expect("Failed to create bombard uniform buffer");

        let dummy_u32_buffer = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [0u32; 16],
        )
        .expect("Failed to create dummy u32 buffer");

        let dummy_uvec4_buffer = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            [[0u32; 4]; 4],
        )
        .expect("Failed to create dummy uvec4 buffer");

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
            lunar_craters_buffer,
            lunar_crater_count_a,
            lunar_crater_count_b,
            analytic_skip_tris: initial_mesh.analytic_skip_tris,
            sandbox_buffer,
            bombard_buffer,
            bombard_active_bodies: 0,
            bombard_crater_sig: 0,
            dummy_u32_buffer,
            dummy_uvec4_buffer,
            tri_count: initial_mesh.triangles.len() as u32,
            vert_count: initial_mesh.vertices.len() as u32,
            mesh_name: initial_mesh.name.clone(),
            preset: initial_mesh.preset,
            scale_mul: 1.0,
            explicit_radius_voxels: None,
            rotation_time_override: None,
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

    fn upload_lunar_craters(
        allocator: &Arc<StandardMemoryAllocator>,
        mesh: &PolyMesh,
    ) -> (Subbuffer<[GpuLunarCrater]>, u32, u32) {
        let count_a = mesh.lunar_crater_split.min(mesh.lunar_craters.len() as u32);
        let count_b = (mesh.lunar_craters.len() as u32).saturating_sub(count_a);
        let data: Vec<GpuLunarCrater> = if mesh.lunar_craters.is_empty() {
            vec![GpuLunarCrater::default()]
        } else {
            mesh.lunar_craters.clone()
        };
        let buf = Buffer::from_iter(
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
            data,
        )
        .expect("Failed to create GPU lunar craters buffer");
        (buf, count_a, count_b)
    }

    pub fn set_mesh(&mut self, mesh: &PolyMesh) {
        let (vb, tb) = Self::upload_mesh_buffers(&self.memory_allocator, mesh);
        let (cb, ca, cb_n) = Self::upload_lunar_craters(&self.memory_allocator, mesh);
        self.vertex_buffer = vb;
        self.tri_buffer = tb;
        self.lunar_craters_buffer = cb;
        self.lunar_crater_count_a = ca;
        self.lunar_crater_count_b = cb_n;
        self.analytic_skip_tris = mesh.analytic_skip_tris;
        self.tri_count = mesh.triangles.len() as u32;
        self.vert_count = mesh.vertices.len() as u32;
        self.mesh_name = mesh.name.clone();
        self.preset = mesh.preset;
        self.mesh_generation += 1;
        self.cached_vox_ds = None;
    }

    pub fn analytic_skip_tris(&self) -> u32 {
        self.analytic_skip_tris
    }

    pub fn lunar_craters_buffer(&self) -> &Subbuffer<[GpuLunarCrater]> {
        &self.lunar_craters_buffer
    }

    pub fn lunar_crater_counts(&self) -> (u32, u32) {
        (self.lunar_crater_count_a, self.lunar_crater_count_b)
    }

    pub fn compute_model_matrix_glam(&self, dims: &WorldDimensions, time: f32) -> Mat4 {
        self.compute_model_matrix(dims, time)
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

    pub fn mesh_generation(&self) -> u64 {
        self.mesh_generation
    }

    pub fn voxelize_pipeline(&self) -> &Arc<ComputePipeline> {
        &self.voxelize_pipeline
    }

    pub fn vertex_buffer(&self) -> &Subbuffer<[GpuPolyVertex]> {
        &self.vertex_buffer
    }

    pub fn tri_buffer(&self) -> &Subbuffer<[GpuPolyTri]> {
        &self.tri_buffer
    }

    pub fn sandbox_buffer(&self) -> &Subbuffer<SandboxGpuData> {
        &self.sandbox_buffer
    }

    pub fn bombard_buffer(&self) -> &Subbuffer<BombardGpuData> {
        &self.bombard_buffer
    }

    pub fn bombard_active_bodies(&self) -> u32 {
        self.bombard_active_bodies
    }

    pub fn bombard_crater_sig(&self) -> u64 {
        self.bombard_crater_sig
    }

    pub fn set_bombard_data(&mut self, data: &BombardGpuData, active_bodies: u32) {
        self.bombard_active_bodies = active_bodies.min(MAX_METEOR_BODIES as u32);
        // Fast FNV-1a signature over spin_y + crater list (used by Persistent Toroidal Clipmap cache!)
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u32| {
            h ^= v as u64;
            h = h.wrapping_mul(0x100000001b3);
        };
        mix(data.header[0].to_bits());
        mix(data.header[2].to_bits());
        for c in &data.crater_dir_r {
            for &f in c {
                mix(f.to_bits());
            }
        }
        for c in &data.crater_info {
            // Skip age (c[1]) so cooling craters don't invalidate voxel geometry cache!
            mix(c[0].to_bits());
            mix(c[2].to_bits());
            mix(c[3].to_bits());
        }
        self.bombard_crater_sig = h;
        if let Ok(mut guard) = self.bombard_buffer.write() {
            *guard = *data;
        }
    }

    pub fn compute_model_matrix_array(&self, dims: &WorldDimensions, time: f32) -> [[f32; 4]; 4] {
        self.compute_model_matrix(dims, time).to_cols_array_2d()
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

    /// Override the time used for rigid planetary spin / orbital sweep (lets user stop rotation via `K`).
    pub fn set_rotation_time(&mut self, rot_time: Option<f32>) {
        self.rotation_time_override = rot_time;
    }

    /// Update the live interactive sandbox GPU uniform buffer (zero reallocation!).
    pub fn set_sandbox_data(&self, data: &SandboxGpuData) {
        if let Ok(mut guard) = self.sandbox_buffer.write() {
            *guard = *data;
        }
    }

    /// Return current `(grid_center_voxels, scale_voxels)` for 1:1 Sandbox mouse ray-picking.
    pub fn sandbox_grid_transform(&self, dims: &WorldDimensions) -> (Vec3, f32) {
        let wx = (dims.size_x * 32) as f32;
        let wy = (dims.size_y * 32) as f32;
        let wz = (dims.size_z * 32) as f32;
        let min_dim = wx.min(wy).min(wz);
        let scale_vox = match self.explicit_radius_voxels {
            Some(r) => r.max(8.0),
            None => (min_dim * 0.34 * self.scale_mul).max(8.0),
        };
        (Vec3::new(wx * 0.5, wy * 0.5, wz * 0.5), scale_vox)
    }

    /// Compute Floating-Origin relative 3D positions of the Moon Collision impact crater, Moon A center,
    /// Moon B center (and Moon B's live scaled radius), exact in `f64` up to 10^15 m!
    pub fn collision_impact_world_pos_rel(
        &self,
        time: f32,
        grid_center_d: DVec3,
        origin_d: DVec3,
        scale_vox_d: f64,
    ) -> (Vec3, Vec3, Vec3, f32, f32) {
        let rot_t = self.rotation_time_override.unwrap_or(time);
        let rot = Quat::from_rotation_y(rot_t * 0.065) * Quat::from_rotation_x(0.11);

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
        let moon_b_radius_vox = (scale_vox_d * 0.20 * smooth_shrink as f64) as f32;

        let crater_dir = Quat::from_rotation_z(-0.065 * dt)
            * Quat::from_rotation_y((0.08 + 0.16) * dt)
            * n_imp;
        let local_imp = pos_a + crater_dir * 0.32;
        let xform = |p: Vec3| -> Vec3 {
            (grid_center_d + (rot * p).as_dvec3() * scale_vox_d - origin_d).as_vec3()
        };
        (
            xform(local_imp),
            xform(pos_a),
            xform(pos_b),
            moon_b_radius_vox,
            scale_vox_d as f32,
        )
    }

    /// Compute exact 3D voxel-space positions of the Moon Collision impact crater, Moon A center,
    /// Moon B center (and Moon B's live scaled radius), plus current voxel scale radius.
    pub fn collision_impact_world_pos(
        &self,
        dims: &WorldDimensions,
        time: f32,
    ) -> (Vec3, Vec3, Vec3, f32, f32) {
        let (center, scale_vox) = self.sandbox_grid_transform(dims);
        self.collision_impact_world_pos_rel(time, center.as_dvec3(), DVec3::ZERO, scale_vox as f64)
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

        let rot_t = self.rotation_time_override.unwrap_or(time);
        let (pos, rot) = match self.preset {
            PolyModelPreset::CrateredMoon => {
                // Slow planetary spin on a 23-degree tilted axis + gentle orbital float
                // so every crater rim, bowl, and central peak catches raking studio shadows
                let px = wx * 0.5 + (rot_t * 0.35).cos() * orbit_x * 0.30;
                let pz = wz * 0.5 + (rot_t * 0.28).sin() * orbit_z * 0.30;
                let py = center_y + (rot_t * 0.55).sin() * bob_amp * 0.45;

                let tilt = Quat::from_rotation_z(0.40) * Quat::from_rotation_x(0.18);
                let spin = Quat::from_rotation_y(rot_t * 0.42);
                (Vec3::new(px, py, pz), tilt * spin)
            }
            PolyModelPreset::MoonCollision => {
                // Slow majestic orbital sweep (20s planetary timescale!)
                let px = wx * 0.5;
                let pz = wz * 0.5;
                let py = wy * 0.5;
                let q = Quat::from_rotation_y(rot_t * 0.065) * Quat::from_rotation_x(0.11);
                (Vec3::new(px, py, pz), q)
            }
            PolyModelPreset::MoonSandbox | PolyModelPreset::LunarBombardment => {
                // Fixed world-aligned frame so ray-picking & ballistic targeting stay 1:1 exact!
                (Vec3::new(wx * 0.5, wy * 0.5, wz * 0.5), Quat::IDENTITY)
            }
            PolyModelPreset::CustomObj => {
                // Custom OBJ: graceful orbit + 3-axis tumbling rotation
                let px = wx * 0.5 + (rot_t * 0.65).cos() * orbit_x * 0.65;
                let pz = wz * 0.5 + (rot_t * 0.52).sin() * orbit_z * 0.65;
                let py = center_y + (rot_t * 0.95).sin() * bob_amp;

                let q = Quat::from_rotation_y(rot_t * 0.85)
                    * Quat::from_rotation_x(rot_t * 0.53 + 0.35)
                    * Quat::from_rotation_z((rot_t * 0.41).sin() * (PI * 0.25));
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
                        WriteDescriptorSet::buffer(3, self.sandbox_buffer.clone()),
                        WriteDescriptorSet::buffer(4, self.dummy_u32_buffer.clone()),
                        WriteDescriptorSet::buffer(5, self.dummy_uvec4_buffer.clone()),
                        WriteDescriptorSet::buffer(6, self.dummy_uvec4_buffer.clone()),
                        WriteDescriptorSet::buffer(7, self.dummy_u32_buffer.clone()),
                        WriteDescriptorSet::buffer(8, self.dummy_u32_buffer.clone()),
                        WriteDescriptorSet::buffer(9, self.dummy_u32_buffer.clone()),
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
                    sparse_mode: 0,
                    max_pool_slots: 0,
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
            PolyModelPreset::CrateredMoon,
            PolyModelPreset::MoonCollision,
            PolyModelPreset::MoonSandbox,
        ];

        for preset in presets {
            let mesh = build_preset_mesh(preset);
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.triangles.is_empty());
            assert!(
                mesh.vertices
                    .iter()
                    .all(|v| v.pos.iter().all(|x| x.is_finite()) && v.morph.iter().all(|x| x.is_finite())),
                "{:?} produced non-finite vertex attributes!",
                preset
            );
            let mut vox = MeshVoxelizerAnimation::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                &mesh,
            );
            let chunks_buf = pipeline.chunks_buffer().clone();
            let mut sandbox_state = MoonSandboxState::new();

            // Check multiple animated timestamps (including delamination at t=6.8 and late boundary exit at t=12.5, 16.5!)
            for &t in &[0.0f32, 0.9, 2.3, 4.7, 6.8, 12.5, 16.5] {
                if preset == PolyModelPreset::MoonSandbox {
                    if t > 2.0 && !sandbox_state.has_impacted {
                        // Simulate a player flinging Moon B straight into Moon A!
                        sandbox_state.vel_b = Vec3::new(-0.55, -0.05, 0.0);
                        for _ in 0..80 {
                            sandbox_state.step(0.03);
                        }
                        assert!(
                            sandbox_state.has_impacted,
                            "MoonSandbox fling should trigger real collision!"
                        );
                    } else if sandbox_state.has_impacted && sandbox_state.impact_count == 1 && t > 10.0 {
                        // Simulate a SECOND fling to verify repeated impacts explode cleanly too!
                        let dir = (sandbox_state.pos_a - sandbox_state.pos_b).normalize();
                        sandbox_state.vel_b = dir * 0.75;
                        for _ in 0..80 {
                            sandbox_state.step(0.03);
                        }
                        assert!(
                            sandbox_state.impact_count >= 2,
                            "Second MoonSandbox fling should trigger a new explosion!"
                        );
                    } else if sandbox_state.has_impacted {
                        for _ in 0..25 {
                            sandbox_state.step(0.04);
                        }
                    }
                    vox.set_sandbox_data(&sandbox_state.to_gpu());
                }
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
            let mut clipped_faces = [0u64; 6];
            let mut first_clip: Option<(usize, usize, usize)> = None;
            for cx in 0..big_dims.size_x {
                for cy in 0..big_dims.size_y {
                    for cz in 0..big_dims.size_z {
                        let c_off = big_dims.linear_index(cx, cy, cz) * 1024;
                        if cy == top_cy {
                            for col in 0..1024 {
                                if (raw_big[c_off + col] & 0x8000_0000u32) != 0 {
                                    clipped_faces[0] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((cx * 32 + (col % 32), top_cy * 32 + 31, cz * 32 + (col / 32)));
                                    }
                                }
                            }
                        }
                        if cy == 0 {
                            for col in 0..1024 {
                                if (raw_big[c_off + col] & 1u32) != 0 {
                                    clipped_faces[1] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((cx * 32 + (col % 32), 0, cz * 32 + (col / 32)));
                                    }
                                }
                            }
                        }
                        if cx == 0 {
                            for lz in 0..32 {
                                if raw_big[c_off + lz * 32] != 0 {
                                    clipped_faces[2] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((0, cy * 32, cz * 32 + lz));
                                    }
                                }
                            }
                        }
                        if cx == big_dims.size_x - 1 {
                            for lz in 0..32 {
                                if raw_big[c_off + 31 + lz * 32] != 0 {
                                    clipped_faces[3] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((big_dims.size_x * 32 - 1, cy * 32, cz * 32 + lz));
                                    }
                                }
                            }
                        }
                        if cz == 0 {
                            for lx in 0..32 {
                                if raw_big[c_off + lx] != 0 {
                                    clipped_faces[4] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((cx * 32 + lx, cy * 32, 0));
                                    }
                                }
                            }
                        }
                        if cz == big_dims.size_z - 1 {
                            for lx in 0..32 {
                                if raw_big[c_off + lx + 31 * 32] != 0 {
                                    clipped_faces[5] += 1;
                                    if first_clip.is_none() {
                                        first_clip = Some((cx * 32 + lx, cy * 32, big_dims.size_z * 32 - 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let clipped: u64 = clipped_faces.iter().sum();
            assert_eq!(
                clipped, 0,
                "{:?} at radius={} clipped {} boundary voxels in {}x{}x{} (faces [top,bot,-x,+x,-z,+z]={:?}, first={:?})!",
                preset, big_radius, clipped, big_xz, big_y, big_xz, clipped_faces, first_clip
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

    #[test]
    #[ignore]
    fn bench_moon_collision_scaling() {
        use crate::mesher::{ConstructibleMesher, Mesher};
        use crate::meshers::warp_greedy::WarpGreedyMesher;

        let vk = HeadlessVulkan::new();
        let props = vk.device.physical_device().properties();
        let mem_props = vk.device.physical_device().memory_properties();
        let vram_mb: u64 = mem_props
            .memory_heaps
            .iter()
            .filter(|h| h.flags.intersects(vulkano::memory::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size / (1024 * 1024))
            .sum();
        println!(
            "\nGPU: {} | VRAM: {} MB | max_storage_buffer_range: {} MB | max_buffer_size: {:?} MB",
            vk.gpu_name,
            vram_mb,
            props.max_storage_buffer_range / (1024 * 1024),
            props.max_buffer_size.map(|s| s / (1024 * 1024)),
        );

        let mesh = build_preset_mesh(PolyModelPreset::MoonCollision);
        let mut vox = MeshVoxelizerAnimation::new(
            vk.device.clone(),
            vk.queue.clone(),
            vk.memory_allocator.clone(),
            &mesh,
        );

        let base_radius = 65.28f32;
        println!(
            "{:>6} | {:>13} | {:>8} | {:>8} | {:>9} | {:>8} | {:>8} | {:>9} | {:>8}",
            "Scale", "Grid (vox)", "Chunks", "Active", "Voxels", "Vox ms", "Mesh ms", "Quads", "VRAM MB"
        );
        println!("{}", "-".repeat(102));

        for &scale in &[1.0f32, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0] {
            let radius = base_radius * scale;
            let (xz, y) = MeshVoxelizerAnimation::required_chunks_for_radius(radius, 8, 6);
            let dims = WorldDimensions::new(xz, y, xz);
            let total_chunks = dims.total_chunks();
            if total_chunks > 524_288 {
                println!(
                    "{:>5.1}x | {:>4}x{:>4}x{:>4} | {:>8} | BLOCKED (> 524,288 current chunk cap)",
                    scale,
                    xz * 32,
                    y * 32,
                    xz * 32,
                    total_chunks
                );
                continue;
            }
            let max_quads = (total_chunks * 4000).clamp(4_000_000, 64_000_000);
            let pipeline = WorldPipeline::new(
                vk.device.clone(),
                vk.queue.clone(),
                vk.memory_allocator.clone(),
                total_chunks,
                max_quads,
            );
            pipeline.update_chunk_positions(&dims);
            let ctx = pipeline.mesher_context();
            let mut mesher = WarpGreedyMesher::new(&ctx, total_chunks, max_quads);

            vox.set_scale(scale);
            vox.set_radius_voxels(Some(radius));
            let chunks_buf = pipeline.chunks_buffer().clone();

            // 2 warmup + 5 timed iterations at t = 6.5 (post-impact, 340 debris + 2 peeling plates!)
            for _ in 0..2 {
                vox.update_gpu(&chunks_buf, &dims, 6.5, true, true, false);
                let _ = pipeline.mesh_gpu_buffer(&dims, &mut mesher);
            }
            let mut vox_times = Vec::new();
            let mut mesh_times = Vec::new();
            let mut quads = 0u32;
            for _ in 0..5 {
                let vt = vox.update_gpu(&chunks_buf, &dims, 6.5, true, true, false);
                let (bufs, mt, _, _) = pipeline.mesh_gpu_buffer(&dims, &mut mesher);
                vox_times.push(vt.as_secs_f64() * 1000.0);
                mesh_times.push(mt.as_secs_f64() * 1000.0);
                quads = bufs.total_quads;
            }
            vox_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            mesh_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (solid_vox, active_ch) = pipeline.count_scene_stats(&dims);
            let vram_used_mb = ((total_chunks * 4096)
                + (max_quads * 8)
                + (total_chunks * 16)
                + mesher.extra_vram_bytes() as usize) as f64
                / (1024.0 * 1024.0);
            println!(
                "{:>5.1}x | {:>4}x{:>4}x{:>4} | {:>8} | {:>8} | {:>9} | {:>8.2} | {:>8.2} | {:>9} | {:>8.1}",
                scale,
                xz * 32,
                y * 32,
                xz * 32,
                total_chunks,
                active_ch,
                solid_vox,
                vox_times[2],
                mesh_times[2],
                quads,
                vram_used_mb
            );
        }
    }
}
