"""Cubic B-spline pull (interpolation of a 3D image at arbitrary voxel
coordinates) on the Apple GPU, with one hand-written Metal kernel.

The result matches nitorch's grid_pull(inp, grid, interpolation=3,
bound='dft', extrapolate=True) up to float32 rounding. The input is read as
spline coefficients (the caller prefilters), as in the TorchScript path
(nitorch/_C/_ts/nd.py). Each output point reads 64 input voxels (4 per axis)
and wraps indices periodically, so points outside the grid are kept, not
masked. This is the case of Displacement.upsample_ in the registration.
"""
import math
from typing import Any

import torch

from nitorch._C.grid import bound_to_nitorch, inter_to_nitorch
from nitorch.core.py import make_list

# Metal source: one thread per (batch, output point). The thread loops over
# the channels. Index conventions:
#   inp  (batch, channels, nx, ny, nz), contiguous, float32
#   grid (grid batch or 1, *oshape, 3), contiguous, float32, voxel coordinates
#   out  (batch, channels, npoints), contiguous, float32
METAL_SOURCE = '''
using namespace metal;

// Weight of a node at distance d >= 0 (voxels) from the coordinate: cubic
// B-spline, same formula as Spline.fastweight of order 3 in nitorch.
inline float cubic_weight(float d) {
    if (d < 1.0f) {
        return (d * d * (d - 2.0f) * 3.0f + 4.0f) / 6.0f;
    }
    float t = 2.0f - d;
    return t * t * t / 6.0f;
}

kernel void pull_cubic_dft(device const float* inp [[buffer(0)]],
                           device const float* grid [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant int& nx [[buffer(3)]],
                           constant int& ny [[buffer(4)]],
                           constant int& nz [[buffer(5)]],
                           constant int& batch_count [[buffer(6)]],
                           constant int& channels [[buffer(7)]],
                           constant int& npoints [[buffer(8)]],
                           constant int& grid_batched [[buffer(9)]],  // 1: one grid per batch
                           uint i [[thread_position_in_grid]]) {
    if ((int)i >= batch_count * npoints) return;
    int b = (int)i / npoints;
    int p = (int)i % npoints;

    // Coordinates of this output point (component 0 is X, 1 is Y, 2 is Z).
    int grid_index = (grid_batched ? b : 0) * npoints + p;
    device const float* g = grid + 3 * grid_index;
    int axis_size[3] = {nx, ny, nz};

    // For each axis: four nodes first .. first+3 with their weights, and the
    // input index of each node after periodic wrapping.
    float w[3][4];
    int idx[3][4];
    for (int a = 0; a < 3; ++a) {
        float x = g[a];
        int first = (int)floor(x - 1.0f);
        for (int k = 0; k < 4; ++k) {
            int node = first + k;
            w[a][k] = cubic_weight(fabs(x - (float)node));
            idx[a][k] = ((node % axis_size[a]) + axis_size[a]) % axis_size[a];
        }
    }

    int voxels = nx * ny * nz;
    for (int c = 0; c < channels; ++c) {
        device const float* v = inp + (b * channels + c) * voxels;
        float sum = 0.0f;
        for (int kx = 0; kx < 4; ++kx) {
            for (int ky = 0; ky < 4; ++ky) {
                float wxy = w[0][kx] * w[1][ky];
                int row = (idx[0][kx] * ny + idx[1][ky]) * nz;
                for (int kz = 0; kz < 4; ++kz) {
                    sum += wxy * w[2][kz] * v[row + idx[2][kz]];
                }
            }
        }
        out[(b * channels + c) * npoints + p] = sum;
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the TorchScript grid_pull).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of pull_cubic_dft, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def _is_cubic_dft(interpolation: Any, bound: Any) -> bool:
    """True when interpolation is 3 and bound is dft on all three axes
    (aliases such as 'wrap' or 'circular' are converted first)."""
    orders = list(inter_to_nitorch(make_list(interpolation), as_type='int'))
    names = list(bound_to_nitorch(make_list(bound)))
    if len(orders) == 1:
        orders = orders * 3
    if len(names) == 1:
        names = names * 3
    if len(orders) != 3 or len(names) != 3:
        return False
    for order in orders:
        if order != 3:
            return False
    for name in names:
        if name != 'dft':
            return False
    return True


def can_use(inp: torch.Tensor, grid: torch.Tensor, interpolation: Any,
            bound: Any, extrapolate: Any) -> bool:
    """True when pull_cubic_dft gives the same answer as grid_pull.

    inp and grid are the preprocessed tensors (B, C, X, Y, Z) and
    (Bg, oX, oY, oZ, 3): float32 on mps, no gradient needed, Bg equal to B
    or 1. Cubic interpolation, bound dft on all axes, extrapolate True.
    """
    if not ENABLED:
        return False
    if inp.device.type != 'mps' or grid.device.type != 'mps':
        return False
    if inp.dtype != torch.float32 or grid.dtype != torch.float32:
        return False
    if torch.is_grad_enabled() and (inp.requires_grad or grid.requires_grad):
        return False
    if inp.dim() != 5 or grid.dim() != 5 or grid.shape[-1] != 3:
        return False
    if grid.shape[0] != 1 and grid.shape[0] != inp.shape[0]:
        return False
    if extrapolate not in (True, 1):
        return False
    return _is_cubic_dft(interpolation, bound)


def pull_cubic_dft(inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Cubic interpolation of spline coefficients at voxel coordinates on mps.

    inp: float32 on mps, shape (B, C, X, Y, Z); may be non-contiguous. The
        caller's tensor is not modified.
    grid: float32 on mps, voxel coordinates, shape (Bg, oX, oY, oZ, 3) with
        Bg equal to B or 1.
    Returns float32 on mps with shape (B, C, oX, oY, oZ).
    """
    if inp.dim() != 5:
        raise ValueError(f'inp must have shape (B, C, X, Y, Z), got {tuple(inp.shape)}')
    if grid.dim() != 5 or grid.shape[-1] != 3:
        raise ValueError(f'grid must have shape (Bg, oX, oY, oZ, 3), got {tuple(grid.shape)}')
    if inp.dtype != torch.float32 or grid.dtype != torch.float32:
        raise ValueError('inp and grid must be float32')
    if inp.device.type != 'mps' or grid.device.type != 'mps':
        raise ValueError('inp and grid must be on the mps device')
    batch_count, channels = inp.shape[0], inp.shape[1]
    if grid.shape[0] != 1 and grid.shape[0] != batch_count:
        raise ValueError(f'grid batch {grid.shape[0]} must be 1 or the input batch {batch_count}')

    inp = inp.contiguous()
    grid = grid.contiguous()
    size_x, size_y, size_z = inp.shape[2], inp.shape[3], inp.shape[4]
    output_shape = tuple(grid.shape[1:-1])
    npoints = math.prod(output_shape)
    grid_batched = int(grid.shape[0] > 1)

    # The sizes go in as plain Python ints: building a tensor from Python
    # numbers on mps would make the host wait for all queued GPU work.
    out = torch.empty((batch_count, channels, npoints), dtype=torch.float32, device='mps')
    _get_library().pull_cubic_dft(inp, grid, out, size_x, size_y, size_z, batch_count, channels,
                                  npoints, grid_batched, threads=batch_count * npoints)
    return out.reshape(batch_count, channels, *output_shape)
