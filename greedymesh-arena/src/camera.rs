// camera.rs — Исправленная FPS камера

use glam::{Mat4, Vec3};
use std::f32::consts::FRAC_PI_2;

pub struct Camera {
    pub position: Vec3,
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
        let forward = self.forward();
        let right = self.right();
        let speed = self.speed * delta_time;

        if self.move_forward {
            self.position += forward * speed;
        }
        if self.move_backward {
            self.position -= forward * speed;
        }
        if self.move_right {
            self.position += right * speed;
        }
        if self.move_left {
            self.position -= right * speed;
        }
        if self.move_up {
            self.position.y += speed;
        }
        if self.move_down {
            self.position.y -= speed;
        }
    }

    pub fn process_mouse(&mut self, dx: f64, dy: f64) {
        self.yaw += dx as f32 * self.sensitivity;
        self.pitch -= dy as f32 * self.sensitivity; // Было -= теперь +=

        let max_pitch = FRAC_PI_2 - 0.01;
        self.pitch = self.pitch.clamp(-max_pitch, max_pitch);
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y)
    }

    /// Projection матрица для Vulkan (Y инвертирован)
    pub fn projection_matrix(&self) -> Mat4 {
        let mut proj = Mat4::perspective_rh(self.fov, self.aspect_ratio, self.near, self.far);
        // Vulkan Y-axis направлен вниз, нужно инвертировать
        proj.y_axis.y *= -1.0;
        proj
    }

    pub fn model_matrix(&self) -> Mat4 {
        Mat4::IDENTITY
    }
}
