// verifier.rs — Exact voxel-face correctness verifier & ground-truth exposed face counter

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::types::{QuadData, WorldDimensions};

/// Result of exact voxel-face verification against ground truth.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerificationReport {
    /// True iff zero errors (missing == 0, extra == 0, overlapping == 0, invalid == 0, !overflow).
    pub passed: bool,
    /// Exact total number of unit visible voxel faces in the world.
    pub expected_unit_faces: u64,
    /// Number of visible unit faces NOT covered by any emitted quad (holes).
    pub missing_faces: u64,
    /// Number of hidden/non-existent unit faces wrongly covered by emitted quads.
    pub extra_faces: u64,
    /// Number of unit faces covered more than once by overlapping quads.
    pub overlapping_faces: u64,
    /// Number of malformed quads (face >= 6, out-of-bounds width/height/pos, invalid chunk_idx).
    pub invalid_quads: u64,
    /// True if reported `total_quads > max_total_quads` buffer capacity.
    pub buffer_overflow: bool,
    /// Optional first diagnostic example for quick debugging.
    pub first_error: Option<String>,
}

impl VerificationReport {
    pub fn short_status(&self) -> String {
        if self.passed {
            "PASS".to_string()
        } else if self.buffer_overflow {
            "OVERFLOW".to_string()
        } else {
            let mut parts = Vec::new();
            if self.invalid_quads > 0 {
                parts.push(format!("inv:{}", self.invalid_quads));
            }
            if self.missing_faces > 0 {
                parts.push(format!("miss:{}", self.missing_faces));
            }
            if self.extra_faces > 0 {
                parts.push(format!("extra:{}", self.extra_faces));
            }
            if self.overlapping_faces > 0 {
                parts.push(format!("ovlp:{}", self.overlapping_faces));
            }
            format!("FAIL({})", parts.join(","))
        }
    }
}

/// Precomputed ground-truth exposed face count (fast to compute once per scenario).
pub fn count_expected_unit_faces(raw_chunks: &[u32], dims: &WorldDimensions) -> u64 {
    let chunk_count = dims.total_chunks();
    (0..chunk_count)
        .into_par_iter()
        .map(|chunk_idx| {
            let expected = compute_chunk_expected_masks(raw_chunks, dims, chunk_idx);
            let mut sum = 0u64;
            for face_masks in &expected {
                for &col in face_masks {
                    sum += col.count_ones() as u64;
                }
            }
            sum
        })
        .sum()
}

#[inline]
fn get_column(raw_chunks: &[u32], chunk_idx: usize, x: usize, z: usize) -> u32 {
    raw_chunks[chunk_idx * 1024 + x + z * 32]
}

/// Computes exact `[face][x + z * 32]` bitmasks (bit `y` = exposed face on voxel `(x, y, z)`).
///
/// Face conventions matching `vertex.glsl`:
/// - `0`: +X (neighbor at x+1)
/// - `1`: -X (neighbor at x-1)
/// - `2`: +Y (neighbor at y+1)
/// - `3`: -Y (neighbor at y-1)
/// - `4`: +Z (neighbor at z+1)
/// - `5`: -Z (neighbor at z-1)
///
/// World boundary rule: voxels outside `[0..size_x*32, 0..size_y*32, 0..size_z*32)` are AIR (0).
pub fn compute_chunk_expected_masks(
    raw_chunks: &[u32],
    dims: &WorldDimensions,
    chunk_idx: usize,
) -> [[u32; 1024]; 6] {
    let (cx, cy, cz) = dims.coords_from_index(chunk_idx);

    let nx_pos = (cx + 1 < dims.size_x).then(|| dims.linear_index(cx + 1, cy, cz));
    let nx_neg = (cx > 0).then(|| dims.linear_index(cx - 1, cy, cz));
    let ny_pos = (cy + 1 < dims.size_y).then(|| dims.linear_index(cx, cy + 1, cz));
    let ny_neg = (cy > 0).then(|| dims.linear_index(cx, cy - 1, cz));
    let nz_pos = (cz + 1 < dims.size_z).then(|| dims.linear_index(cx, cy, cz + 1));
    let nz_neg = (cz > 0).then(|| dims.linear_index(cx, cy, cz - 1));

    let mut masks = [[0u32; 1024]; 6];

    for z in 0..32 {
        for x in 0..32 {
            let col_idx = x + z * 32;
            let col = get_column(raw_chunks, chunk_idx, x, z);
            if col == 0 {
                continue;
            }

            // Face 0 (+X)
            let col_xp1 = if x < 31 {
                get_column(raw_chunks, chunk_idx, x + 1, z)
            } else if let Some(n) = nx_pos {
                get_column(raw_chunks, n, 0, z)
            } else {
                0
            };
            masks[0][col_idx] = col & !col_xp1;

            // Face 1 (-X)
            let col_xm1 = if x > 0 {
                get_column(raw_chunks, chunk_idx, x - 1, z)
            } else if let Some(n) = nx_neg {
                get_column(raw_chunks, n, 31, z)
            } else {
                0
            };
            masks[1][col_idx] = col & !col_xm1;

            // Face 2 (+Y)
            let above_bit31 = if let Some(n) = ny_pos {
                (get_column(raw_chunks, n, x, z) & 1) << 31
            } else {
                0
            };
            let above = (col >> 1) | above_bit31;
            masks[2][col_idx] = col & !above;

            // Face 3 (-Y)
            let below_bit0 = if let Some(n) = ny_neg {
                get_column(raw_chunks, n, x, z) >> 31
            } else {
                0
            };
            let below = (col << 1) | below_bit0;
            masks[3][col_idx] = col & !below;

            // Face 4 (+Z)
            let col_zp1 = if z < 31 {
                get_column(raw_chunks, chunk_idx, x, z + 1)
            } else if let Some(n) = nz_pos {
                get_column(raw_chunks, n, x, 0)
            } else {
                0
            };
            masks[4][col_idx] = col & !col_zp1;

            // Face 5 (-Z)
            let col_zm1 = if z > 0 {
                get_column(raw_chunks, chunk_idx, x, z - 1)
            } else if let Some(n) = nz_neg {
                get_column(raw_chunks, n, x, 31)
            } else {
                0
            };
            masks[5][col_idx] = col & !col_zm1;
        }
    }

    masks
}

#[inline]
fn range_bitmask(start: u32, len: u32) -> u32 {
    if len >= 32 {
        u32::MAX
    } else {
        ((1u32 << len) - 1) << start
    }
}

/// Verifies every emitted `QuadData` against the exact ground-truth voxel faces.
///
/// Checks:
/// 1. Buffer overflow (`raw_total_quads > max_total_quads`).
/// 2. Valid `chunk_idx < total_chunks`, `face < 6`, and quad bounds inside `0..32`.
/// 3. Zero overlapping quads (no unit face covered twice).
/// 4. Zero missing visible faces (no holes, including across chunk boundaries).
/// 5. Zero extra/hidden faces (no internal faces or wrong orientations).
pub fn verify_quads(
    raw_chunks: &[u32],
    dims: &WorldDimensions,
    quads: &[QuadData],
    raw_total_quads: u32,
    max_total_quads: usize,
) -> VerificationReport {
    let chunk_count = dims.total_chunks();
    let buffer_overflow = (raw_total_quads as usize) > max_total_quads;

    // Bucket quads by chunk_idx using counting sort (fast, cache-friendly, linear time)
    let mut counts = vec![0usize; chunk_count];
    let mut bad_chunk_quads = 0u64;
    let mut first_bad_chunk: Option<String> = None;

    for (qi, q) in quads.iter().enumerate() {
        let cidx = q.get_chunk_idx() as usize;
        if cidx < chunk_count {
            counts[cidx] += 1;
        } else {
            bad_chunk_quads += 1;
            if first_bad_chunk.is_none() {
                first_bad_chunk = Some(format!(
                    "quad[{}]: invalid chunk_idx={} (total_chunks={})",
                    qi, cidx, chunk_count
                ));
            }
        }
    }

    let mut offsets = vec![0usize; chunk_count + 1];
    for i in 0..chunk_count {
        offsets[i + 1] = offsets[i] + counts[i];
    }

    let mut sorted_quads = vec![QuadData::default(); offsets[chunk_count]];
    let mut write_pos = offsets[..chunk_count].to_vec();
    for &q in quads {
        let cidx = q.get_chunk_idx() as usize;
        if cidx < chunk_count {
            sorted_quads[write_pos[cidx]] = q;
            write_pos[cidx] += 1;
        }
    }

    // Parallel per-chunk exact bitmask verification
    struct ChunkCheck {
        expected: u64,
        missing: u64,
        extra: u64,
        overlap: u64,
        invalid: u64,
        first_err: Option<String>,
    }

    let per_chunk: Vec<ChunkCheck> = (0..chunk_count)
        .into_par_iter()
        .map(|chunk_idx| {
            let expected = compute_chunk_expected_masks(raw_chunks, dims, chunk_idx);
            let mut covered = [[0u32; 1024]; 6];

            let mut overlap = 0u64;
            let mut invalid = 0u64;
            let mut first_err: Option<String> = None;

            let slice = &sorted_quads[offsets[chunk_idx]..offsets[chunk_idx + 1]];
            for q in slice {
                let x = q.x();
                let y = q.y();
                let z = q.z();
                let w = q.width();
                let h = q.height();
                let face = q.face();

                if face >= 6 {
                    invalid += 1;
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "chunk {}: invalid face={} (raw={:#010x})",
                            chunk_idx, face, q.packed_data
                        ));
                    }
                    continue;
                }

                let f = face as usize;
                match face {
                    // +X / -X: width along Z, height along Y
                    0 | 1 => {
                        if z + w > 32 || y + h > 32 {
                            invalid += 1;
                            if first_err.is_none() {
                                first_err = Some(format!(
                                    "chunk {}: face {} out of bounds pos=({},{},{}) w={} h={}",
                                    chunk_idx, face, x, y, z, w, h
                                ));
                            }
                            continue;
                        }
                        let y_mask = range_bitmask(y, h);
                        for dz in 0..w {
                            let col_idx = (x as usize) + ((z + dz) as usize) * 32;
                            let already = covered[f][col_idx] & y_mask;
                            if already != 0 {
                                overlap += already.count_ones() as u64;
                            }
                            covered[f][col_idx] |= y_mask;
                        }
                    }
                    // +Y / -Y: width along X, height along Z
                    2 | 3 => {
                        if x + w > 32 || z + h > 32 {
                            invalid += 1;
                            if first_err.is_none() {
                                first_err = Some(format!(
                                    "chunk {}: face {} out of bounds pos=({},{},{}) w={} h={}",
                                    chunk_idx, face, x, y, z, w, h
                                ));
                            }
                            continue;
                        }
                        let y_bit = 1u32 << y;
                        for dz in 0..h {
                            let z_off = ((z + dz) as usize) * 32;
                            for dx in 0..w {
                                let col_idx = ((x + dx) as usize) + z_off;
                                if (covered[f][col_idx] & y_bit) != 0 {
                                    overlap += 1;
                                }
                                covered[f][col_idx] |= y_bit;
                            }
                        }
                    }
                    // +Z / -Z: width along X, height along Y
                    4 | 5 => {
                        if x + w > 32 || y + h > 32 {
                            invalid += 1;
                            if first_err.is_none() {
                                first_err = Some(format!(
                                    "chunk {}: face {} out of bounds pos=({},{},{}) w={} h={}",
                                    chunk_idx, face, x, y, z, w, h
                                ));
                            }
                            continue;
                        }
                        let y_mask = range_bitmask(y, h);
                        let z_off = (z as usize) * 32;
                        for dx in 0..w {
                            let col_idx = ((x + dx) as usize) + z_off;
                            let already = covered[f][col_idx] & y_mask;
                            if already != 0 {
                                overlap += already.count_ones() as u64;
                            }
                            covered[f][col_idx] |= y_mask;
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let mut expected_sum = 0u64;
            let mut missing = 0u64;
            let mut extra = 0u64;

            for f in 0..6 {
                for col_idx in 0..1024 {
                    let exp = expected[f][col_idx];
                    let cov = covered[f][col_idx];
                    expected_sum += exp.count_ones() as u64;
                    let miss_bits = exp & !cov;
                    let extra_bits = !exp & cov;
                    if miss_bits != 0 {
                        missing += miss_bits.count_ones() as u64;
                        if first_err.is_none() {
                            let x = col_idx & 31;
                            let z = col_idx >> 5;
                            let y = miss_bits.trailing_zeros();
                            first_err = Some(format!(
                                "chunk {} {:?}: missing face {} at ({},{},{})",
                                chunk_idx,
                                dims.coords_from_index(chunk_idx),
                                f,
                                x,
                                y,
                                z
                            ));
                        }
                    }
                    if extra_bits != 0 {
                        extra += extra_bits.count_ones() as u64;
                        if first_err.is_none() {
                            let x = col_idx & 31;
                            let z = col_idx >> 5;
                            let y = extra_bits.trailing_zeros();
                            first_err = Some(format!(
                                "chunk {} {:?}: unexpected/hidden face {} at ({},{},{})",
                                chunk_idx,
                                dims.coords_from_index(chunk_idx),
                                f,
                                x,
                                y,
                                z
                            ));
                        }
                    }
                }
            }

            ChunkCheck {
                expected: expected_sum,
                missing,
                extra,
                overlap,
                invalid,
                first_err,
            }
        })
        .collect();

    let mut report = VerificationReport {
        buffer_overflow,
        invalid_quads: bad_chunk_quads,
        first_error: first_bad_chunk,
        ..Default::default()
    };

    for c in per_chunk {
        report.expected_unit_faces += c.expected;
        report.missing_faces += c.missing;
        report.extra_faces += c.extra;
        report.overlapping_faces += c.overlap;
        report.invalid_quads += c.invalid;
        if report.first_error.is_none() && c.first_err.is_some() {
            report.first_error = c.first_err;
        }
    }

    report.passed = !report.buffer_overflow
        && report.missing_faces == 0
        && report.extra_faces == 0
        && report.overlapping_faces == 0
        && report.invalid_quads == 0;

    report
}
