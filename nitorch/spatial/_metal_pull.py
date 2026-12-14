"""Quadratic B-spline pull (interpolation of a 3D image at arbitrary voxel
coordinates) on the Apple GPU, with one hand-written Metal kernel.

The result matches nitorch's grid_pull(inp, grid, interpolation=2,
bound='dft', extrapolate=True) up to float32 rounding. Each output point
reads 27 input voxels (3 per axis) and wraps indices periodically, so
points outside the grid are kept, not masked.
"""
import math
from typing import Any

import torch

# Metal source: one thread per (batch, output point). The thread loops over
# the channels. Index conventions:
#   inp  (batch, channels, nx, ny, nz), contiguous, float32
#   grid (grid batch or 1, *oshape, 3), contiguous, float32, voxel coordinates
#   out  (batch, channels, npoints), contiguous, float32
METAL_SOURCE = '''
using namespace metal;

// Weight of a node at distance d (voxels) from the coordinate: quadratic
// B-spline with the 'dft' branch points at d = 0.5.
inline float quadratic_weight(float d) {
    if (d < 0.5f) {
        return 0.75f - d * d;
    }
    float t = 1.5f - d;
    return 0.5f * t * t;
}

// The thread index i covers one output point, p = i within the batch item.
//
// A y-block thread reorder (as in _metal_svf.py, _metal_stencil.py,
// _metal_cg.py, _metal_jac.py) was tried and measured here: no speed
// change at 128^3 output points, 3 channels, batch 2 (bandwidth-bound
// already). Left out; see git history on this file for the tried version.
kernel void pull_quadratic_dft(device const float* inp [[buffer(0)]],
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

    // For each axis: three nodes first, first+1, first+2 with their weights,
    // and the input index of each node after periodic wrapping.
    float w[3][3];
    int idx[3][3];
    for (int a = 0; a < 3; ++a) {
        float x = g[a];
        int first = (int)floor(x - 0.5f);
        for (int k = 0; k < 3; ++k) {
            int node = first + k;
            w[a][k] = quadratic_weight(fabs(x - (float)node));
            idx[a][k] = ((node % axis_size[a]) + axis_size[a]) % axis_size[a];
        }
    }

    int voxels = nx * ny * nz;
    for (int c = 0; c < channels; ++c) {
        device const float* v = inp + (b * channels + c) * voxels;
        float sum = 0.0f;
        for (int kx = 0; kx < 3; ++kx) {
            for (int ky = 0; ky < 3; ++ky) {
                for (int kz = 0; kz < 3; ++kz) {
                    float weight = w[0][kx] * w[1][ky] * w[2][kz];
                    int offset = (idx[0][kx] * ny + idx[1][ky]) * nz + idx[2][kz];
                    sum += weight * v[offset];
                }
            }
        }
        out[(b * channels + c) * npoints + p] = sum;
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against grid_pull).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of pull_quadratic_dft, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(x: torch.Tensor, grid: torch.Tensor, bound: Any, order: Any,
            dim: int) -> bool:
    """Return True when pull_quadratic_dft gives the same answer as grid_pull.

    x and grid must be float32 on mps and need no gradient. The case must be
    3D with order 2 and bound 'dft' on all axes, and grid must have no batch
    axis (shape (*oshape, 3)).
    """
    if not ENABLED:
        return False
    if x.device.type != 'mps' or grid.device.type != 'mps':
        return False
    if x.dtype != torch.float32 or grid.dtype != torch.float32:
        return False
    if x.requires_grad or grid.requires_grad:
        return False
    if dim != 3 or grid.dim() != 4:
        return False
    if isinstance(order, (list, tuple)):
        if len(order) != 3 or any(o != 2 for o in order):
            return False
    elif order != 2:
        return False
    if isinstance(bound, (list, tuple)):
        if len(bound) != 3 or any(b != 'dft' for b in bound):
            return False
    elif bound != 'dft':
        return False
    return True


def pull_quadratic_dft(inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Interpolate a batch of 3D images at voxel coordinates on mps (float32).

    inp: float32 on mps, shape (B, C, X, Y, Z); may be non-contiguous. The
        caller's tensor is not modified.
    grid: float32 on mps, voxel coordinates with shape (*oshape, 3),
        (1, *oshape, 3) or (B, *oshape, 3). A grid with batch 1 or no batch
        is shared by all B inputs.
    Returns float32 on mps with shape (B, C, *oshape).
    """
    if inp.dim() != 5:
        raise ValueError(f'inp must have shape (B, C, X, Y, Z), got {tuple(inp.shape)}')
    if grid.shape[-1] != 3:
        raise ValueError(f'grid must end in a coordinate axis of size 3, got {tuple(grid.shape)}')
    if inp.dtype != torch.float32 or grid.dtype != torch.float32:
        raise ValueError('inp and grid must be float32')
    if inp.device.type != 'mps' or grid.device.type != 'mps':
        raise ValueError('inp and grid must be on the mps device')

    inp = inp.contiguous()
    grid = grid.contiguous()
    batch_count, channels = inp.shape[0], inp.shape[1]
    size_x, size_y, size_z = inp.shape[2], inp.shape[3], inp.shape[4]

    # A 5-dim grid has a batch axis in front; a 4-dim grid has none.
    grid_batch_count = grid.shape[0] if grid.dim() == 5 else 1
    if grid_batch_count not in (1, batch_count):
        raise ValueError(f'grid batch {grid_batch_count} must be 1 or the input batch {batch_count}')
    grid_batched = int(grid_batch_count > 1)

    output_shape = tuple(grid.shape[-4:-1])
    npoints = math.prod(output_shape)

    # The sizes go in as plain Python ints: building a tensor from Python
    # numbers on mps would make the host wait for all queued GPU work.
    out = torch.empty((batch_count, channels, npoints), dtype=torch.float32, device='mps')
    _get_library().pull_quadratic_dft(inp, grid, out, size_x, size_y, size_z, batch_count, channels, npoints,
                               grid_batched, threads=batch_count * npoints)
    return out.reshape(batch_count, channels, *output_shape)
