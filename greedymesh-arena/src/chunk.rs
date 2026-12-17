// chunk.rs — Бинарный чанк 32³

pub const CHUNK_SIZE: usize = 32;

#[derive(Clone)]
pub struct ChunkBinary {
    /// 32×32 столбцов, каждый u32 — 32 бита по Y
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
            cubes: vec![0u32; CHUNK_SIZE * CHUNK_SIZE],
        }
    }

    #[inline]
    pub fn column_index(x: usize, z: usize) -> usize {
        x + z * CHUNK_SIZE
    }

    #[inline]
    pub fn get_column(&self, x: usize, z: usize) -> u32 {
        if x >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return 0;
        }
        self.cubes[Self::column_index(x, z)]
    }

    #[inline]
    pub fn set_column_raw(&mut self, x: usize, z: usize, value: u32) {
        if x >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return;
        }
        self.cubes[Self::column_index(x, z)] = value;
    }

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

    /// Получить один блок
    #[inline]
    pub fn get_block(&self, x: usize, y: usize, z: usize) -> bool {
        if x >= CHUNK_SIZE || y >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return false;
        }
        (self.cubes[Self::column_index(x, z)] >> y) & 1 == 1
    }

    /// Установить один блок
    #[inline]
    pub fn set_block(&mut self, x: usize, y: usize, z: usize, value: bool) {
        if x >= CHUNK_SIZE || y >= CHUNK_SIZE || z >= CHUNK_SIZE {
            return;
        }
        let idx = Self::column_index(x, z);
        if value {
            self.cubes[idx] |= 1 << y;
        } else {
            self.cubes[idx] &= !(1 << y);
        }
    }

    /// Полностью заполненный чанк
    pub fn full() -> Self {
        ChunkBinary {
            cubes: vec![u32::MAX; CHUNK_SIZE * CHUNK_SIZE],
        }
    }

    /// Проверить пустой ли чанк
    pub fn is_empty(&self) -> bool {
        self.cubes.iter().all(|&c| c == 0)
    }

    /// Проверить полный ли чанк
    pub fn is_full(&self) -> bool {
        self.cubes.iter().all(|&c| c == u32::MAX)
    }
}
