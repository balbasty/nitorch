"""Gradient and Hessian of the affine matrix from those of a dense
displacement, on the Apple GPU (mps), with one hand-written Metal kernel.

For X = [grid, 1] (one row per voxel) the gradient is  sum_n grad[n] X[n]'
and each block of the Hessian is  sum_n hess[n, c] X[n] X[n]'  for the six
unique components c of the symmetric 3x3 voxel Hessian. The torch version
(`tools.registration.utils.affine_grid_backward`) does this in chunks of
about a million voxels, with large temporary arrays. Here every threadgroup
adds up a share of the voxels in registers and writes one row of sums; torch
then adds the rows in a fixed order, so the result is the same in every run
(no atomics).
"""

from __future__ import annotations
import math
from typing import Any

import torch

GROUP_SIZE = 256        # threads per threadgroup (a multiple of the SIMD width 32)
VOXELS_PER_THREAD = 16  # a thread handles about this many voxels
MAX_GROUPS = 2048
# Accumulators per thread: 3x4 gradient entries, then for each of the 6
# Hessian components the 10 entries (a, b), b <= a, of the 4x4 block.
GRADIENT_ENTRIES = 12
BLOCK_ENTRIES = 10
HESSIAN_COMPONENTS = 6
ACCUMULATORS = GRADIENT_ENTRIES + HESSIAN_COMPONENTS * BLOCK_ENTRIES

# Set to False to switch the Metal path off (tests do this to compare
# against the torch code).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

METAL_SOURCE = '''
using namespace metal;

#define GROUP @GROUP_SIZE@
#define SIMDS (GROUP / 32)
#define ACC @ACCUMULATORS@

// grad    (batches, nvox, 3)
// hess    (batches, nvox, 6), read only when use_hess is 1
// grid    (nvox, 3), read only when use_grid is 1 (else the voxel index)
// partial (batches, n_groups, ACC): the sums of one threadgroup
kernel void affine_grid_backward_3d(
        device const float* grad [[buffer(0)]],
        device const float* hess [[buffer(1)]],
        device const float* grid [[buffer(2)]],
        device float* partial [[buffer(3)]],
        constant int& ny [[buffer(4)]],
        constant int& nz [[buffer(5)]],
        constant int& nvox [[buffer(6)]],
        constant int& batch [[buffer(7)]],
        constant int& use_hess [[buffer(8)]],
        constant int& use_grid [[buffer(9)]],
        constant int& n_groups [[buffer(10)]],
        uint t_grid [[thread_position_in_grid]],
        uint t [[thread_position_in_threadgroup]],
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shared[SIMDS * ACC];
    float acc[ACC];
    for (int k = 0; k < ACC; ++k) acc[k] = 0.0f;

    device const float* g = grad + (long)batch * nvox * 3;
    device const float* h = hess + (long)batch * nvox * 6;
    int stride = n_groups * GROUP;
    for (int i = (int)t_grid; i < nvox; i += stride) {
        float x[4];
        if (use_grid) {
            x[0] = grid[3 * i];
            x[1] = grid[3 * i + 1];
            x[2] = grid[3 * i + 2];
        } else {
            x[0] = (float)(i / (ny * nz));
            x[1] = (float)((i / nz) % ny);
            x[2] = (float)(i % nz);
        }
        x[3] = 1.0f;
        for (int o = 0; o < 3; ++o) {
            float gv = g[3 * i + o];
            for (int a = 0; a < 4; ++a) acc[o * 4 + a] += gv * x[a];
        }
        if (use_hess) {
            for (int c = 0; c < 6; ++c) {
                float hv = h[6 * i + c];
                int k = 12 + c * 10;
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b <= a; ++b) acc[k++] += hv * x[a] * x[b];
                }
            }
        }
    }

    for (int k = 0; k < ACC; ++k) {
        float s = simd_sum(acc[k]);
        if (lane == 0) shared[simd * ACC + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < ACC) {
        float s = 0.0f;
        for (int j = 0; j < SIMDS; ++j) s += shared[j * ACC + t];
        partial[((long)batch * n_groups + group) * ACC + t] = s;
    }
}
'''.replace('@GROUP_SIZE@', str(GROUP_SIZE)).replace('@ACCUMULATORS@',
                                                      str(ACCUMULATORS))

# Compiled on the first call, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(grad: torch.Tensor, hess: torch.Tensor | None,
            grid: torch.Tensor | None, dim: int) -> bool:
    """True when `apply` gives the answer of the torch `affine_grid_backward`:
    3D, float32 on mps, `grad` of shape (..., nx, ny, nz, 3), `hess` None or
    (..., nx, ny, nz, 6), `grid` None or (nx, ny, nz, 3), none of them
    needing a gradient while grad mode is on."""
    if not ENABLED or dim != 3:
        return False
    tensors = [t for t in (grad, hess, grid) if t is not None]
    if any(t.device.type != 'mps' or t.dtype != torch.float32 for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    if grad.dim() < 4 or grad.shape[-1] != 3:
        return False
    if hess is not None and hess.shape != grad.shape[:-1] + (6,):
        return False
    if grid is not None and tuple(grid.shape) != tuple(grad.shape[-4:-1]) + (3,):
        return False
    return True


def group_count(voxels: int) -> int:
    """Threadgroups for `voxels` voxels per batch item."""
    return max(1, min(MAX_GROUPS,
                      math.ceil(voxels / (GROUP_SIZE * VOXELS_PER_THREAD))))


def apply(grad: torch.Tensor, hess: torch.Tensor | None,
          grid: torch.Tensor | None,
          ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(g, hblocks) of the torch `affine_grid_backward`, for what `can_use`
    accepts.

    g       (B, 3, 4)
    hblocks (B, 6, 4, 4), the symmetric 4x4 block of each of the 6 unique
            Hessian components in storage order (diagonal first, then the
            upper triangle row by row); None without `hess`.
    B is the product of the batch axes of `grad`. The inputs are not modified.
    """
    nx, ny, nz = grad.shape[-4:-1]
    voxels = nx * ny * nz
    batches = grad.numel() // (3 * voxels)
    grad_flat = grad.reshape(batches, voxels, 3).contiguous()
    # a stand-in is passed when hess or grid is absent: the kernel never reads it
    hess_flat = (grad_flat if hess is None
                 else hess.reshape(batches, voxels, 6).contiguous())
    grid_flat = (grad_flat if grid is None
                 else grid.reshape(voxels, 3).contiguous())
    groups = group_count(voxels)
    partial = torch.empty((batches, groups, ACCUMULATORS),
                          dtype=torch.float32, device='mps')
    library = _get_library()
    for batch in range(batches):
        # sizes go in as Python ints: a tensor built from Python numbers on
        # mps would make the host wait for all queued GPU work
        library.affine_grid_backward_3d(
            grad_flat, hess_flat, grid_flat, partial, ny, nz, voxels, batch,
            int(hess is not None), int(grid is not None), groups,
            threads=groups * GROUP_SIZE, group_size=GROUP_SIZE)
    sums = partial.sum(1)                                  # (B, ACCUMULATORS)
    g = sums[:, :GRADIENT_ENTRIES].reshape(batches, 3, 4)
    if hess is None:
        return g, None
    lower = sums[:, GRADIENT_ENTRIES:].reshape(batches, HESSIAN_COMPONENTS,
                                               BLOCK_ENTRIES)
    rows, cols = torch.tril_indices(4, 4).to('mps')
    blocks = sums.new_zeros(batches, HESSIAN_COMPONENTS, 4, 4)
    blocks[:, :, rows, cols] = lower
    blocks[:, :, cols, rows] = lower
    return g, blocks
