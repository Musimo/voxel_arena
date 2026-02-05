struct Gradient {
    x: f32,
    y: f32,
}

pub struct SimplexNoise {
    grad3: Vec<Gradient>,
    p: Vec<i16>,
    perm: Vec<i16>,
    perm_mod12: Vec<i16>,
    f2: f32,
    g2: f32,
}

impl SimplexNoise {
    pub(crate) fn new(seed: i32) -> Self {
        let grad3 = vec![
            Gradient { x: 1.0, y: 1.0 },
            Gradient { x: -1.0, y: 1.0 },
            Gradient { x: 1.0, y: -1.0 },
            Gradient { x: -1.0, y: -1.0 },
            Gradient { x: 1.0, y: 0.0 },
            Gradient { x: -1.0, y: 0.0 },
            Gradient { x: 1.0, y: 0.0 },
            Gradient { x: -1.0, y: 0.0 },
            Gradient { x: 0.0, y: 1.0 },
            Gradient { x: 0.0, y: -1.0 },
            Gradient { x: 0.0, y: 1.0 },
            Gradient { x: 0.0, y: -1.0 },
        ];

        let p: Vec<i16> = vec![
            151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103,
            30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197,
            62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20,
            125, 136, 171, 168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83,
            111, 229, 122, 60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
            65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135,
            130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250, 124,
            123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206, 59, 227, 47, 16, 58, 17,
            182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163, 70, 221, 153,
            101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178,
            185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162,
            241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184,
            84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29,
            24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
        ];

        let mut perm = vec![0; 512];
        let mut perm_mod12 = vec![0; 512];
        for i in 0..512 {
            perm[i] = p[(i + seed as usize) & 255];
            perm_mod12[i] = perm[i] % 12;
        }

        SimplexNoise {
            grad3,
            p,
            perm,
            perm_mod12,
            f2: 0.5 * (3.0_f32.sqrt() - 1.0),
            g2: (3.0 - 3.0_f32.sqrt()) / 6.0,
        }
    }

    pub fn generate_point_2d(
        &self,
        x: i32,
        z: i32,
        iteration_count: i32,
        persistence: f32,
        scale: f32,
        low: i32,
        high: i32,
    ) -> i32 {
        self.sum_octaves(iteration_count, x, z, persistence, scale, low, high) as i32
    }

    fn sum_octaves(
        &self,
        iteration_count: i32,
        x: i32,
        y: i32,
        persistence: f32,
        scale: f32,
        low: i32,
        high: i32,
    ) -> f32 {
        let mut max_amplitude = 0.0;
        let mut amplitude = 1.0;
        let mut frequency = scale;
        let mut noise_value = 0.0;

        for _ in 0..iteration_count {
            noise_value +=
                self.generate_simplex_noise(x as f32 * frequency, y as f32 * frequency) * amplitude;
            max_amplitude += amplitude;
            amplitude *= persistence;
            frequency *= 2.0;
        }

        noise_value /= max_amplitude;
        noise_value * (high - low) as f32 / 2.0 + (high + low) as f32 / 2.0
    }

    fn dot(&self, gradient: &Gradient, x: f32, y: f32) -> f32 {
        gradient.x * x + gradient.y * y
    }

    fn generate_simplex_noise(&self, x: f32, y: f32) -> f32 {
        let s = (x + y) * self.f2;
        let i = Self::fast_floor(x + s);
        let j = Self::fast_floor(y + s);
        let t = (i + j) as f32 * self.g2;
        let x0 = x - (i as f32 - t);
        let y0 = y - (j as f32 - t);

        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };

        let x1 = x0 - i1 as f32 + self.g2;
        let y1 = y0 - j1 as f32 + self.g2;
        let x2 = x0 - 1.0 + 2.0 * self.g2;
        let y2 = y0 - 1.0 + 2.0 * self.g2;

        let ii = i & 255;
        let jj = j & 255;

        let gi0 = self.perm_mod12[(ii + self.perm[jj as usize] as i32) as usize] as usize;
        let gi1 =
            self.perm_mod12[(ii + i1 + self.perm[(jj + j1) as usize] as i32) as usize] as usize;
        let gi2 = self.perm_mod12[(ii + 1 + self.perm[(jj + 1) as usize] as i32) as usize] as usize;

        let mut n0 = 0.0;
        let t0 = 0.5 - x0 * x0 - y0 * y0;
        if t0 > 0.0 {
            let t0_2 = t0 * t0;
            n0 = t0_2 * t0_2 * self.dot(&self.grad3[gi0], x0, y0);
        }

        let mut n1 = 0.0;
        let t1 = 0.5 - x1 * x1 - y1 * y1;
        if t1 > 0.0 {
            let t1_2 = t1 * t1;
            n1 = t1_2 * t1_2 * self.dot(&self.grad3[gi1], x1, y1);
        }

        let mut n2 = 0.0;
        let t2 = 0.5 - x2 * x2 - y2 * y2;
        if t2 > 0.0 {
            let t2_2 = t2 * t2;
            n2 = t2_2 * t2_2 * self.dot(&self.grad3[gi2], x2, y2);
        }

        40.0 * (n0 + n1 + n2)
    }

    fn fast_floor(x: f32) -> i32 {
        let xi = x as i32;
        if x < xi as f32 {
            xi - 1
        } else {
            xi
        }
    }
}
