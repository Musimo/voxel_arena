use glam::IVec3;

pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_SQUARE: usize = CHUNK_SIZE * CHUNK_SIZE;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;

#[derive(Clone)]
pub struct ChunkBinary {
    /// 32x32 столбцов, каждый u32 - 32 бита по Y
    /// Индексация: cubes[x + z * CHUNK_SIZE]
    pub cubes: Vec<u32>,
}

impl Default for ChunkBinary {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkBinary {
    pub fn new() -> Self {
        ChunkBinary {
            cubes: vec![0u32; CHUNK_SQUARE],
        }
    }

    /// Индекс в массиве cubes для столбца (x, z)
    #[inline]
    pub fn column_index(x: usize, z: usize) -> usize {
        x + z * CHUNK_SIZE
    }

    /// Полный 3D индекс (для совместимости)
    #[inline]
    pub fn index(x: usize, y: usize, z: usize) -> usize {
        x + y * CHUNK_SIZE + z * CHUNK_SQUARE
    }

    pub fn chunk_position_from_global(global_pos: IVec3) -> IVec3 {
        global_pos.div_euclid(IVec3::splat(CHUNK_SIZE as i32))
    }

    /// Получить столбец (x, z) как u32
    #[inline]
    pub fn get_column(&self, x: usize, z: usize) -> u32 {
        if x >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return 0;
        }
        self.cubes[Self::column_index(x, z)]
    }

    /// Установить весь столбец
    #[inline]
    pub fn set_column_raw(&mut self, x: usize, z: usize, value: u32) {
        if x >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return;
        }
        self.cubes[Self::column_index(x, z)] = value;
    }

    /// Установить столбец до определённой высоты
    pub fn set_column_height(&mut self, x: usize, z: usize, height: usize) {
        if x >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return;
        }
        let mask = if height >= 32 {
            u32::MAX
        } else if height == 0 {
            0
        } else {
            (1u32 << height) - 1
        };
        self.cubes[Self::column_index(x, z)] = mask;
    }

    pub fn set_cube(&mut self, x: usize, y: usize, z: usize, value: bool) {
        if x >= CHUNK_SIZE || y >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return;
        }
        let idx = Self::column_index(x, z);
        let mask = 1u32 << y;
        if value {
            self.cubes[idx] |= mask;
        } else {
            self.cubes[idx] &= !mask;
        }
    }

    pub fn get_cube(&self, x: usize, y: usize, z: usize) -> bool {
        if x >= CHUNK_SIZE || y >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return false;
        }
        let idx = Self::column_index(x, z);
        (self.cubes[idx] & (1u32 << y)) != 0
    }

    pub fn fill(&mut self, value: bool) {
        let fill_value = if value { u32::MAX } else { 0 };
        self.cubes.fill(fill_value);
    }

    pub fn count_cubes(&self) -> u32 {
        self.cubes.iter().map(|&v| v.count_ones()).sum()
    }

    /// Извлечь горизонтальный слой (plane) на высоте Y
    /// Возвращает [u32; 32] где каждый u32 - биты по X для данного Z
    pub fn extract_y_slice(&self, y: usize) -> [u32; 32] {
        let mut plane = [0u32; 32];
        if y >= CHUNK_SIZE {
            return plane;
        }
        for z in 0..CHUNK_SIZE {
            let mut row = 0u32;
            for x in 0..CHUNK_SIZE {
                if (self.cubes[Self::column_index(x, z)] >> y) & 1 == 1 {
                    row |= 1 << x;
                }
            }
            plane[z] = row;
        }
        plane
    }

    /// Извлечь вертикальный слой (plane) по оси X на позиции x_pos
    /// Возвращает [u32; 32] где каждый u32 - биты по Y для данного Z
    pub fn extract_x_slice(&self, x_pos: usize) -> [u32; 32] {
        let mut plane = [0u32; 32];
        if x_pos >= CHUNK_SIZE {
            return plane;
        }
        for z in 0..CHUNK_SIZE {
            plane[z] = self.cubes[Self::column_index(x_pos, z)];
        }
        plane
    }

    /// Извлечь вертикальный слой (plane) по оси Z на позиции z_pos
    /// Возвращает [u32; 32] где каждый u32 - биты по Y для данного X
    pub fn extract_z_slice(&self, z_pos: usize) -> [u32; 32] {
        let mut plane = [0u32; 32];
        if z_pos >= CHUNK_SIZE {
            return plane;
        }
        for x in 0..CHUNK_SIZE {
            plane[x] = self.cubes[Self::column_index(x, z_pos)];
        }
        plane
    }
}
