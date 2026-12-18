// camera.rs — Исправленная FPS камера

use glam::{DVec3, Mat4, Vec3};
use std::f32::consts::FRAC_PI_2;

pub struct Camera {
    pub position: Vec3,
    pub position_d: DVec3,
    pub yaw: f32,
    pub pitch: f32,

    pub aspect_ratio: f32,
    pub fov: f32,
    pub near: f32,
    pub far: f32,

    pub move_forward: bool,
    pub move_backward: bool,
    pub move_left: bool,
    pub move_right: bool,
    pub move_up: bool,
    pub move_down: bool,

    pub speed: f32,
    pub sensitivity: f32,
}

impl Camera {
    pub fn new(position: Vec3, aspect_ratio: f32) -> Self {
        Camera {
            position,
            position_d: position.as_dvec3(),
            yaw: 0.0,
            pitch: 0.0,
            aspect_ratio,
            fov: FRAC_PI_2,
            near: 0.1,
            far: 10000.0, // Увеличил для большой дальности
            speed: 50.0,
            sensitivity: 0.003,
            move_forward: false,
            move_backward: false,
            move_left: false,
            move_right: false,
            move_up: false,
            move_down: false,
        }
    }

    pub fn set_position(&mut self, pos: Vec3) {
        self.position_d = pos.as_dvec3();
        self.position = pos;
    }

    pub fn set_position_d(&mut self, pos: DVec3) {
        self.position_d = pos;
        self.position = pos.as_vec3();
    }

    pub fn translate(&mut self, delta: Vec3) {
        self.position_d += delta.as_dvec3();
        self.position = self.position_d.as_vec3();
    }

    pub fn translate_d(&mut self, delta: DVec3) {
        self.position_d += delta;
        self.position = self.position_d.as_vec3();
    }

    /// Split `f64` camera position into `(hi, lo)` `f32` pairs where `hi` is snapped to an exact
    /// multiple of 32 (exact in `f32` up to 536M voxels!) and `lo ∈ [0, 32)` keeps micrometer precision!
    /// Matches 32-voxel `chunk_pos` alignment so `chunk_world - hi` has ZERO rounding error up to 536M coords.
    pub fn pos_hi_lo(&self) -> ([f32; 4], [f32; 4]) {
        self.pos_rel_hi_lo(DVec3::ZERO)
    }

    /// Floating-Origin relative `(hi, lo)` `f32` pairs: `position_d - origin_d` is computed in exact `f64`,
    /// keeping `hi` tiny (e.g. `0` near surface) and `lo` micrometer-accurate even at `10^{15}` m!
    pub fn pos_rel_hi_lo(&self, origin_d: DVec3) -> ([f32; 4], [f32; 4]) {
        let rel_d = self.position_d - origin_d;
        let hi_d = (rel_d / 32.0).floor() * 32.0;
        let lo = (rel_d - hi_d).as_vec3();
        (
            [hi_d.x as f32, hi_d.y as f32, hi_d.z as f32, 0.0],
            [lo.x, lo.y, lo.z, 0.0],
        )
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize()
    }

    pub fn update(&mut self, delta_time: f32) {
        let yaw = self.yaw as f64;
        let pitch = self.pitch as f64;
        let forward = DVec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        )
        .normalize();
        let right = forward.cross(DVec3::Y).normalize();
        let step = self.speed as f64 * delta_time as f64;

        if self.move_forward {
            self.position_d += forward * step;
        }
        if self.move_backward {
            self.position_d -= forward * step;
        }
        if self.move_right {
            self.position_d += right * step;
        }
        if self.move_left {
            self.position_d -= right * step;
        }
        if self.move_up {
            self.position_d.y += step;
        }
        if self.move_down {
            self.position_d.y -= step;
        }
        self.position = self.position_d.as_vec3();
    }

    pub fn process_mouse(&mut self, dx: f64, dy: f64) {
        self.yaw += dx as f32 * self.sensitivity;
        self.pitch -= dy as f32 * self.sensitivity; // Было -= теперь +=

        let max_pitch = FRAC_PI_2 - 0.01;
        self.pitch = self.pitch.clamp(-max_pitch, max_pitch);
    }

    pub fn view_matrix(&self) -> Mat4 {
        // Use `look_to_rh` directly instead of `look_at_rh(pos, pos + fwd)`:
        // at 1:1 planetary coordinates (~4M+ voxels), `(pos + fwd) - pos` quantizes `fwd` to 0.5-unit steps!
        Mat4::look_to_rh(self.position, self.forward(), Vec3::Y)
    }

    /// View matrix anchored to `origin_d` (Floating Origin) so translation is always near zero!
    pub fn view_matrix_rel(&self, origin_d: DVec3) -> Mat4 {
        let rel = (self.position_d - origin_d).as_vec3();
        Mat4::look_to_rh(rel, self.forward(), Vec3::Y)
    }

    /// Reversed-Z Infinite Far projection matrix for Vulkan (`near -> 1.0`, `∞ -> 0.0`, Y flipped).
    /// With `D32_SFLOAT`, floating-point exponent cancels `1/z` giving uniform precision from `0.15m` to `∞`!
    pub fn perspective_infinite_reverse_vulkan(fov_y: f32, aspect_ratio: f32, near: f32) -> Mat4 {
        let mut proj = Mat4::perspective_infinite_reverse_rh(fov_y, aspect_ratio, near.max(1e-4));
        // Vulkan Y-axis points downward
        proj.y_axis.y *= -1.0;
        proj
    }

    /// Projection матрица для Vulkan (Reversed-Z Infinite Far, Y инвертирован)
    pub fn projection_matrix(&self) -> Mat4 {
        Self::perspective_infinite_reverse_vulkan(self.fov, self.aspect_ratio, self.near)
    }

    pub fn model_matrix(&self) -> Mat4 {
        Mat4::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_camera_movement_at_planetary_coords_is_exact() {
        let start = Vec3::new(2_813_440.0, 2_714_720.0, 4_550_840.0);
        let mut cam = Camera::new(start, 16.0 / 9.0);
        cam.speed = 1.0; // 1 m/s at 200 FPS => 0.005 m/frame (100x smaller than f32 ULP=0.5!)
        cam.yaw = 0.63;
        cam.pitch = -0.37;
        cam.move_forward = true;

        let dt = 0.005_f32;
        for _ in 0..200 {
            cam.update(dt);
        }

        let moved = (cam.position_d - start.as_dvec3()).length();
        assert!(
            (moved - 1.0).abs() < 1e-5,
            "Expected 1.0 m travel after 200x5ms frames at 4.5M coords, got {moved}"
        );

        let (hi, lo) = cam.pos_hi_lo();
        let recon = DVec3::new(
            hi[0] as f64 + lo[0] as f64,
            hi[1] as f64 + lo[1] as f64,
            hi[2] as f64 + lo[2] as f64,
        );
        let err = (recon - cam.position_d).length();
        assert!(err < 1e-5, "hi+lo RTE reconstruction error too large: {err}");

        // Also test at Ø35.26Mv giant-planet scale (~46,000,000 coords, where f32 ULP = 4.0 voxels!)
        let giant_start = DVec3::new(46_000_002.137, 27_550_001.419, 28_550_000.005);
        cam.position_d = giant_start;
        cam.position = giant_start.as_vec3();
        let (ghi, glo) = cam.pos_hi_lo();
        let chunk_world = 46_000_032.0_f32;
        let rel_hi = chunk_world - ghi[0];
        let rel = rel_hi - glo[0];
        let expected = (46_000_032.0_f64 - giant_start.x) as f32;
        assert!(
            (rel - expected).abs() < 1e-4,
            "35Mv giant-scale RTE error too large: rel={rel}, expected={expected}"
        );
    }

    #[test]
    fn reversed_z_infinite_far_preserves_precision_from_near_to_hypergiant() {
        let near = 0.15_f32;
        let proj = Camera::perspective_infinite_reverse_vulkan(42f32.to_radians(), 16.0 / 9.0, near);
        let ndc_z = |dist: f32| -> f32 {
            let c = proj * glam::Vec4::new(0.0, 0.0, -dist, 1.0);
            c.z / c.w
        };
        // Exact endpoints: near -> 1.0, far -> 0.0 without ever clipping
        assert!((ndc_z(near) - 1.0).abs() < 1e-6);
        assert!((ndc_z(1.0e3) - near / 1.0e3).abs() < 1e-6);
        assert!(ndc_z(1.0e12) > 0.0, "1 trillion meters must stay strictly > 0.0 in f32 Reversed-Z!");

        // Two features 100 km apart at 100M km must remain strictly ordered with >1000 ULPs of separation!
        let z_a = ndc_z(1.0e11);
        let z_b = ndc_z(1.0e11 + 1.0e8);
        assert!(z_a > z_b, "Reversed-Z ordering violated at 100M km: {z_a} vs {z_b}");
        assert!(z_a.to_bits() - z_b.to_bits() > 1000, "Expected high ULP separation at 100M km!");

        // Unprojecting (0, 0, 1.0, 1.0) through inv(proj) must yield exact forward ray (0, 0, -1)!
        let inv_p = proj.inverse();
        let h = inv_p * glam::Vec4::new(0.0, 0.0, 1.0, 1.0);
        let ray = (h.truncate() / h.w).normalize();
        assert!((ray - Vec3::NEG_Z).length() < 1e-5, "Sky/glow unproject ray mismatch: {ray:?}");
    }
}
