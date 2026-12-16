"""Apply the periodic grid stencil (`_solvers._PeriodicStencil`) to a 3D
displacement field on the Apple GPU, with one hand-written Metal kernel.

The stencil is a 3x3x3 block of 3x3 channel-mixing weights plus one 3x3
weight per axis tap at distance 2, with periodic (dft) boundaries. The
torch path needs a circular pad, a conv3d, six rolls, six 1x1x1 convs and
layout copies (61x73x61: about 4.8 ms on mps); this kernel reads the
channels-last field directly, one GPU thread per run of 4 z voxels.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from nitorch.spatial._solvers import _PeriodicStencil

# Weights, float32, packed once per stencil:
#   [0, 243): inner block, index ((out * 3 + in) * 27 + (dx * 9 + dy * 3 + dz)),
#             offset (dx - 1, dy - 1, dz - 1)
#   [243, 297): taps, index 243 + (axis * 2 + side) * 9 + out * 3 + in,
#             side 0: offset -2 along axis, side 1: offset +2
INNER_SIZE = 243
WEIGHT_COUNT = 297

# Consecutive z voxels one GPU thread computes (4 was fastest of 1, 2, 3, 4,
# 6, 8 on a 176x264x264 grid; 3, 6 and 8 were slower than 2)
RUN_LENGTH = 4

METAL_SOURCE = '''
using namespace metal;

#define RUN_LENGTH @RUN_LENGTH@

inline int wrap(int t, int n) {
    int r = t % n;
    return r < 0 ? r + n : r;
}

// The thread index t of a launch covers RUN_LENGTH consecutive z voxels of
// one row, the row being (batch, ix, iy). The order of the threads is: batch,
// y block of `by` rows (by divides ny), x, row in the block, z block. A
// block of rows is one slab of an x plane, so the x planes within the
// stencil's reach are still cached when the next x needs them (whole x
// planes first: the fused kernel was 13% slower on 176x264x264).
// Voxels past the end of the row (iz >= nz) are skipped by the caller.
inline void locate_run(int t, int nx, int ny, int nz, int by, thread int& b,
                       thread int& ix, thread int& iy, thread int& iz0) {
    int blocks = (nz + RUN_LENGTH - 1) / RUN_LENGTH;
    int slab = by * blocks;            // threads of one (y block, x)
    int per_batch = nx * ny * blocks;
    b = t / per_batch;
    int r = t % per_batch;
    int yblock = r / (nx * slab);
    int rem = r % (nx * slab);
    ix = rem / slab;
    iy = yblock * by + (rem / blocks) % by;
    iz0 = (rem % blocks) * RUN_LENGTH;
}

// The stencil at the RUN_LENGTH voxels (ix, iy, iz0 + r) of the batch item
// whose field starts at xb; y holds 3 values per voxel. Each loaded x value
// of a row is used for all the voxels it reaches. Entries past the end of
// the row are computed on wrapped data and must be ignored.
inline void stencil_run(device const float* xb, constant float* w,
                        int nx, int ny, int nz, int ix, int iy, int iz0,
                        thread float* y) {
    for (int i = 0; i < 3 * RUN_LENGTH; ++i) y[i] = 0.0f;

    for (int dx = 0; dx < 3; ++dx) {
        int jx = wrap(ix + dx - 1, nx);
        for (int dy = 0; dy < 3; ++dy) {
            int jy = wrap(iy + dy - 1, ny);
            device const float* row = xb + 3 * ((jx * ny + jy) * nz);
            // positions iz0 - 1 .. iz0 + RUN_LENGTH: the union of the 3 taps
            for (int p = 0; p < RUN_LENGTH + 2; ++p) {
                device const float* xv = row + 3 * wrap(iz0 + p - 1, nz);
                float v0 = xv[0], v1 = xv[1], v2 = xv[2];
                for (int r = 0; r < RUN_LENGTH; ++r) {
                    int dz = p - r;
                    if (dz < 0 || dz > 2) continue;
                    int k = dx * 9 + dy * 3 + dz;
                    for (int o = 0; o < 3; ++o) {
                        y[3 * r + o] += w[(o * 3 + 0) * 27 + k] * v0
                                      + w[(o * 3 + 1) * 27 + k] * v1
                                      + w[(o * 3 + 2) * 27 + k] * v2;
                    }
                }
            }
        }
    }

    for (int r = 0; r < RUN_LENGTH; ++r) {
        int iz = iz0 + r;
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = 0; side < 2; ++side) {
                int shift = side == 0 ? -2 : 2;
                int jx = axis == 0 ? wrap(ix + shift, nx) : ix;
                int jy = axis == 1 ? wrap(iy + shift, ny) : iy;
                int jz = axis == 2 ? wrap(iz + shift, nz) : iz;
                device const float* xv = xb + 3 * ((jx * ny + jy) * nz + jz);
                constant float* wt = w + 243 + (axis * 2 + side) * 9;
                float v0 = xv[0], v1 = xv[1], v2 = xv[2];
                for (int o = 0; o < 3; ++o) {
                    y[3 * r + o] += wt[3 * o] * v0 + wt[3 * o + 1] * v1
                                  + wt[3 * o + 2] * v2;
                }
            }
        }
    }
}

kernel void stencil3(device const float* x [[buffer(0)]],    // (batch, nx, ny, nz, 3)
                     constant float* w [[buffer(1)]],        // 297 packed weights
                     device float* out [[buffer(2)]],        // (batch, nx, ny, nz, 3)
                     constant int& nx [[buffer(3)]],
                     constant int& ny [[buffer(4)]],
                     constant int& nz [[buffer(5)]],
                     constant int& threads_used [[buffer(6)]],  // see run_thread_count
                     constant int& by [[buffer(7)]],            // see block_rows
                     uint t [[thread_position_in_grid]]) {
    if ((int)t >= threads_used) return;
    int b, ix, iy, iz0;
    locate_run((int)t, nx, ny, nz, by, b, ix, iy, iz0);
    float y[3 * RUN_LENGTH];
    stencil_run(x + 3 * b * nx * ny * nz, w, nx, ny, nz, ix, iy, iz0, y);
    for (int r = 0; r < RUN_LENGTH; ++r) {
        int iz = iz0 + r;
        if (iz >= nz) break;
        int i = b * nx * ny * nz + (ix * ny + iy) * nz + iz;
        out[3 * i] = y[3 * r];
        out[3 * i + 1] = y[3 * r + 1];
        out[3 * i + 2] = y[3 * r + 2];
    }
}

// out = factor * stencil(x) + H x, with H stored per voxel as
// [a00, a11, a22, a01, a02, a12] (the solver's layout).
kernel void stencil_plus_symmatvec(
        device const float* x [[buffer(0)]],    // (batch, nx, ny, nz, 3)
        constant float* w [[buffer(1)]],        // 297 packed weights
        device const float* h [[buffer(2)]],    // (batch, nx, ny, nz, 6)
        device float* out [[buffer(3)]],        // (batch, nx, ny, nz, 3)
        constant float& factor [[buffer(4)]],
        constant int& nx [[buffer(5)]],
        constant int& ny [[buffer(6)]],
        constant int& nz [[buffer(7)]],
        constant int& threads_used [[buffer(8)]],  // see run_thread_count
        constant int& by [[buffer(9)]],            // see block_rows
        uint t [[thread_position_in_grid]]) {
    if ((int)t >= threads_used) return;
    int b, ix, iy, iz0;
    locate_run((int)t, nx, ny, nz, by, b, ix, iy, iz0);
    float y[3 * RUN_LENGTH];
    stencil_run(x + 3 * b * nx * ny * nz, w, nx, ny, nz, ix, iy, iz0, y);
    for (int r = 0; r < RUN_LENGTH; ++r) {
        int iz = iz0 + r;
        if (iz >= nz) break;
        int i = b * nx * ny * nz + (ix * ny + iy) * nz + iz;
        device const float* hv = h + 6 * i;
        float x0 = x[3 * i], x1 = x[3 * i + 1], x2 = x[3 * i + 2];
        out[3 * i]     = factor * y[3 * r] + (hv[0] * x0 + hv[3] * x1 + hv[4] * x2);
        out[3 * i + 1] = factor * y[3 * r + 1] + (hv[3] * x0 + hv[1] * x1 + hv[5] * x2);
        out[3 * i + 2] = factor * y[3 * r + 2] + (hv[4] * x0 + hv[5] * x1 + hv[2] * x2);
    }
}
'''.replace('@RUN_LENGTH@', str(RUN_LENGTH))

# Set to False to switch the Metal path off (tests do this to compare
# against the torch path).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Set to False to keep the stencil kernel but not the fused one that also
# adds the Hessian term (tests do this to compare the two).
FUSED_ENABLED = True

# Compiled on the first call of apply, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(stencil: '_PeriodicStencil', x: torch.Tensor) -> bool:
    """True for a 3D stencil on mps and a float32 (..., nx, ny, nz, 3)
    field that needs no gradient, with float32 weights."""
    if not ENABLED or stencil.dim != 3:
        return False
    if x.device.type != 'mps' or x.dtype != torch.float32:
        return False
    if stencil.inner.dtype != torch.float32 or x.shape[-1] != 3:
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    return True


def _packed_weights(stencil: '_PeriodicStencil') -> torch.Tensor:
    """The stencil's weights in the kernel's layout, packed on first use
    and kept on the stencil object (stencils are cached and reused)."""
    weights = getattr(stencil, '_metal_weights', None)
    if weights is not None:
        return weights
    inner = stencil.inner.reshape(-1)
    taps = torch.zeros((3, 2, 9), dtype=inner.dtype, device=inner.device)
    for axis, shift, weight in stencil.taps:
        side = 0 if shift < 0 else 1
        taps[axis, side] = weight.reshape(9)
    weights = torch.cat([inner, taps.reshape(-1)]).contiguous()
    setattr(stencil, '_metal_weights', weights)
    return weights


def block_rows(ny: int) -> int:
    """Rows per y block of the thread order (see `locate_run`): the largest
    divisor of ny up to 33 when that is at least 12 (264, 132 and 66 give 33),
    else ny (whole x planes, no blocking)."""
    best = max(rows for rows in range(1, min(ny, 33) + 1) if ny % rows == 0)
    return best if best >= 12 else ny


def run_thread_count(count: int, nz: int) -> int:
    """Threads needed for `count` voxels of grids with z size nz: one per
    run of RUN_LENGTH consecutive z voxels (the last run of a row may be
    shorter)."""
    return count // nz * math.ceil(nz / RUN_LENGTH)


def apply(stencil: '_PeriodicStencil', x: torch.Tensor) -> torch.Tensor:
    """The stencil applied to x: (..., nx, ny, nz, 3) float32 on mps, may be
    non-contiguous; x is not modified. Returns a new tensor of x's shape."""
    nx, ny, nz = x.shape[-4:-1]
    field = x.reshape((-1, nx, ny, nz, 3)).contiguous()
    count = math.prod(field.shape[:-1])
    out = torch.empty_like(field)
    threads_used = run_thread_count(count, nz)
    # sizes go in as Python ints: a tensor built from Python numbers on mps
    # would make the host wait for all queued GPU work
    _get_library().stencil3(field, _packed_weights(stencil), out,
                            nx, ny, nz, threads_used, block_rows(ny),
                            threads=threads_used)
    return out.reshape(x.shape)


def can_use_fused(stencil: '_PeriodicStencil', hessian: torch.Tensor,
                  x: torch.Tensor, factor: float | torch.Tensor) -> bool:
    """True where `can_use` holds and `hessian` is a float32 mps tensor of
    shape x.shape[:-1] + (6,) (the solver's per-voxel symmetric 3x3 layout,
    not broadcast) and `factor` is a Python number."""
    if not FUSED_ENABLED or not can_use(stencil, x):
        return False
    if not isinstance(factor, (int, float)):
        return False
    if hessian.device.type != 'mps' or hessian.dtype != torch.float32:
        return False
    if hessian.shape != x.shape[:-1] + (6,):
        return False
    if torch.is_grad_enabled() and hessian.requires_grad:
        return False
    return True


def apply_plus_symmatvec(stencil: '_PeriodicStencil', hessian: torch.Tensor,
                         x: torch.Tensor, factor: float) -> torch.Tensor:
    """factor * stencil(x) + H x in one pass, for what `can_use_fused`
    accepts. x and hessian are not modified. Returns a new tensor of x's
    shape."""
    nx, ny, nz = x.shape[-4:-1]
    field = x.reshape((-1, nx, ny, nz, 3)).contiguous()
    matrix = hessian.reshape((-1, nx, ny, nz, 6)).contiguous()
    count = math.prod(field.shape[:-1])
    out = torch.empty_like(field)
    threads_used = run_thread_count(count, nz)
    _get_library().stencil_plus_symmatvec(
        field, _packed_weights(stencil), matrix, out, float(factor),
        nx, ny, nz, threads_used, block_rows(ny), threads=threads_used)
    return out.reshape(x.shape)
