"""Separable multigrid restriction on the Apple GPU, with one Metal kernel.

`_solvers._restrict_separable` applies one 1D restriction matrix per axis
with three tensordot passes over the whole grid. This kernel reads each
fine voxel once: every coarse voxel sums the few fine voxels that its
band of each axis names, weighted by the 1D matrix entries. The bands are
built on the CPU by `_solvers._restrict_bands`.
"""

from __future__ import annotations
from collections.abc import Sequence
from typing import Any

import torch

METAL_SOURCE = '''
using namespace metal;

// One thread per (batch, coarse voxel). Along each axis, coarse index i
// reads the `width` fine indices and weights stored in its band row; short
// rows are padded with index 0 and weight 0.
//
// A y-block thread reorder (as in _metal_svf.py, _metal_stencil.py,
// _metal_cg.py, _metal_jac.py) was tried and measured here: no speed
// change at 128^3 fine voxels, 3 channels, batch 2 (bandwidth-bound
// already). Left out; see git history on this file for the tried version.
kernel void restrict3(device const float* x [[buffer(0)]],        // (batch, fx, fy, fz, channels)
                      device const int* index_x [[buffer(1)]],    // (cx, width_x)
                      device const float* weight_x [[buffer(2)]], // (cx, width_x)
                      device const int* index_y [[buffer(3)]],    // (cy, width_y)
                      device const float* weight_y [[buffer(4)]], // (cy, width_y)
                      device const int* index_z [[buffer(5)]],    // (cz, width_z)
                      device const float* weight_z [[buffer(6)]], // (cz, width_z)
                      device float* out [[buffer(7)]],            // (batch, cx, cy, cz, channels)
                      constant int& fine_voxels [[buffer(8)]],    // fx * fy * fz
                      constant int& fy [[buffer(9)]],
                      constant int& fz [[buffer(10)]],
                      constant int& coarse_voxels [[buffer(11)]], // cx * cy * cz
                      constant int& cy [[buffer(12)]],
                      constant int& cz [[buffer(13)]],
                      constant int& channels [[buffer(14)]],
                      constant int& width_x [[buffer(15)]],
                      constant int& width_y [[buffer(16)]],
                      constant int& width_z [[buffer(17)]],
                      constant int& count [[buffer(18)]],         // batch * coarse_voxels
                      uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    int b = (int)i / coarse_voxels;
    int rem = (int)i % coarse_voxels;
    int ix = rem / (cy * cz);
    int iy = (rem / cz) % cy;
    int iz = rem % cz;
    device const float* xb = x + b * fine_voxels * channels;
    float acc[8];   // the Python side keeps channels at or below 8
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    for (int tx = 0; tx < width_x; ++tx) {
        int px = index_x[ix * width_x + tx];
        float wx = weight_x[ix * width_x + tx];
        for (int ty = 0; ty < width_y; ++ty) {
            int qy = index_y[iy * width_y + ty];
            float wy = weight_y[iy * width_y + ty];
            for (int tz = 0; tz < width_z; ++tz) {
                int rz = index_z[iz * width_z + tz];
                float w = wx * wy * weight_z[iz * width_z + tz];
                device const float* v = xb + ((px * fy + qy) * fz + rz) * channels;
                for (int c = 0; c < channels; ++c) acc[c] += w * v[c];
            }
        }
    }
    for (int c = 0; c < channels; ++c) out[(int)i * channels + c] = acc[c];
}
'''

# Largest channel count the kernel accumulates; `can_use` keeps to it.
MAX_CHANNELS = 8

# Set to False to switch the Metal path off (tests do this to compare
# against the tensordot path).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of apply, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(x: torch.Tensor, dim: int) -> bool:
    """True for a 3D restriction of a float32 mps field (..., nx, ny, nz, K)
    with 1 <= K <= MAX_CHANNELS that needs no gradient."""
    if not ENABLED or dim != 3:
        return False
    if x.device.type != 'mps' or x.dtype != torch.float32:
        return False
    if not 1 <= x.shape[-1] <= MAX_CHANNELS:
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    return True


def apply(x: torch.Tensor, bands: Sequence[tuple[torch.Tensor, torch.Tensor]],
          coarse_shape: Sequence[int]) -> torch.Tensor:
    """The restriction of x to coarse_shape, one band per axis.

    x: (..., nx, ny, nz, K) float32 on mps, may be non-contiguous; it is not
    modified. bands: three (index, weight) pairs, one per axis, each of
    shape (coarse, width) as built by `_solvers._restrict_bands`.
    coarse_shape: three Python ints. Returns (..., cx, cy, cz, K).
    """
    fine_x, fine_y, fine_z = x.shape[-4:-1]
    channels = x.shape[-1]
    coarse_x, coarse_y, coarse_z = coarse_shape
    field = x.reshape((-1, fine_x, fine_y, fine_z, channels)).contiguous()
    batch = field.shape[0]
    coarse_voxels = coarse_x * coarse_y * coarse_z
    count = batch * coarse_voxels
    out = torch.empty((batch, coarse_x, coarse_y, coarse_z, channels),
                      dtype=x.dtype, device=x.device)
    (index_x, weight_x), (index_y, weight_y), (index_z, weight_z) = bands
    # sizes go in as Python ints: a tensor built from Python numbers on mps
    # would make the host wait for all queued GPU work
    _get_library().restrict3(field, index_x, weight_x, index_y, weight_y,
                             index_z, weight_z, out,
                             fine_x * fine_y * fine_z, fine_y, fine_z,
                             coarse_voxels, coarse_y, coarse_z, channels,
                             index_x.shape[1], index_y.shape[1],
                             index_z.shape[1], count, threads=count)
    return out.reshape(x.shape[:-4] + (coarse_x, coarse_y, coarse_z, channels))
