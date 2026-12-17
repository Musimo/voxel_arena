// meshers/naive_1x1.rs — Trivial non-greedy 1x1 CPU baseline (for reference & smoke testing)
//
// This module intentionally performs NO greedy merging and NO GPU compute meshing.
// It emits one 1x1 QuadData per exposed voxel face on CPU (parallelized with rayon)
// and uploads the result to `output_quads_buffer`.
//
// Its purpose is solely to:
// 1. Provide an out-of-the-box working baseline so the viewer & benchmark harness run immediately.
// 2. Demonstrate the `Mesher` trait contract without revealing any greedy-meshing strategy.

use rayon::prelude::*;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter},
    sync::{self, GpuFuture},
};

use crate::mesher::{
    ConstructibleMesher, MeshInput, MeshOutput, Mesher, MesherContext, MesherInfo,
};
use crate::types::QuadData;
use crate::verifier::compute_chunk_expected_masks;

pub struct Naive1x1Mesher {
    ctx: MesherContext,
    chunks_readback: Subbuffer<[u32]>,
    quads_staging: Subbuffer<[QuadData]>,
    extra_bytes: u64,
}

impl ConstructibleMesher for Naive1x1Mesher {
    fn static_info() -> MesherInfo {
        MesherInfo {
            id: "naive_1x1",
            name: "Naive 1x1 (CPU baseline)",
            description: "Non-greedy 1x1 face culling on CPU (reference baseline, 1.00x compression)",
        }
    }

    fn new(ctx: &MesherContext, max_chunks: usize, max_total_quads: usize) -> Self {
        let chunks_u32 = max_chunks * 1024;
        let chunks_readback: Subbuffer<[u32]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            chunks_u32 as u64,
        )
        .unwrap();

        let quads_staging: Subbuffer<[QuadData]> = Buffer::new_slice(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            max_total_quads as u64,
        )
        .unwrap();

        let extra_bytes =
            (chunks_u32 * 4 + max_total_quads * std::mem::size_of::<QuadData>()) as u64;

        Self {
            ctx: ctx.clone(),
            chunks_readback,
            quads_staging,
            extra_bytes,
        }
    }
}

impl Mesher for Naive1x1Mesher {
    fn info(&self) -> MesherInfo {
        Self::static_info()
    }

    fn extra_vram_bytes(&self) -> u64 {
        self.extra_bytes
    }

    fn mesh(&mut self, input: &MeshInput) -> MeshOutput {
        let chunk_count = input.dims.total_chunks();
        let u32_count = chunk_count * 1024;

        // 1. Read chunks back from GPU
        {
            let mut builder = AutoCommandBufferBuilder::primary(
                self.ctx.command_buffer_allocator.clone(),
                self.ctx.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            builder
                .copy_buffer(CopyBufferInfo::buffers(
                    input.chunks_buffer.clone(),
                    self.chunks_readback.clone().slice(0..u32_count as u64),
                ))
                .unwrap();

            let cb = builder.build().unwrap();
            let future = sync::now(self.ctx.device.clone())
                .then_execute(self.ctx.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }

        // 2. Emit 1x1 quads on CPU (parallel per chunk)
        let per_chunk_quads: Vec<Vec<QuadData>> = {
            let raw = self.chunks_readback.read().unwrap();
            let raw_slice = &raw[..u32_count];

            (0..chunk_count)
                .into_par_iter()
                .map(|chunk_idx| {
                    let masks = compute_chunk_expected_masks(raw_slice, &input.dims, chunk_idx);
                    let mut out = Vec::new();
                    let cidx = chunk_idx as u32;
                    for (face, face_masks) in masks.iter().enumerate() {
                        let f = face as u32;
                        for (col_idx, &col_bits) in face_masks.iter().enumerate() {
                            let mut bits = col_bits;
                            if bits == 0 {
                                continue;
                            }
                            let x = (col_idx & 31) as u32;
                            let z = (col_idx >> 5) as u32;
                            while bits != 0 {
                                let y = bits.trailing_zeros();
                                bits &= bits - 1;
                                out.push(QuadData::new(x, y, z, 1, 1, f, cidx));
                            }
                        }
                    }
                    out
                })
                .collect()
        };

        let total_quads_usize: usize = per_chunk_quads.iter().map(|v| v.len()).sum();
        let copy_count = total_quads_usize.min(input.max_total_quads);

        if copy_count > 0 {
            // 3. Copy into staging buffer
            {
                let mut staging = self.quads_staging.write().unwrap();
                let mut cursor = 0usize;
                for chunk_quads in &per_chunk_quads {
                    if cursor >= copy_count {
                        break;
                    }
                    let take = chunk_quads.len().min(copy_count - cursor);
                    staging[cursor..cursor + take].copy_from_slice(&chunk_quads[..take]);
                    cursor += take;
                }
            }

            // 4. Upload to GPU output_quads_buffer
            let mut builder = AutoCommandBufferBuilder::primary(
                self.ctx.command_buffer_allocator.clone(),
                self.ctx.queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )
            .unwrap();

            builder
                .copy_buffer(CopyBufferInfo::buffers(
                    self.quads_staging.clone().slice(0..copy_count as u64),
                    input
                        .output_quads_buffer
                        .clone()
                        .slice(0..copy_count as u64),
                ))
                .unwrap();

            let cb = builder.build().unwrap();
            let future = sync::now(self.ctx.device.clone())
                .then_execute(self.ctx.queue.clone(), cb)
                .unwrap()
                .then_signal_fence_and_flush()
                .unwrap();
            future.wait(None).unwrap();
        }

        MeshOutput {
            total_quads: total_quads_usize.min(u32::MAX as usize) as u32,
        }
    }
}
