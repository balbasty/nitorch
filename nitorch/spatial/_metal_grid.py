"""Linear grid_pull and grid_grad on the Apple GPU, with two hand-written
Metal kernels (one for the pull, one for the gradient).

The results match nitorch's TorchScript path (nitorch/_C/_ts/iso1.py) up to
float32 rounding. The zero pattern of the output, which points are masked
outside the field of view, is identical. Only linear interpolation with the
dct2 or zero boundary is handled; every other case falls back to the old path.
"""

from __future__ import annotations
import math
from typing import Any

import torch

from nitorch._C.grid import bound_to_nitorch, inter_to_nitorch
from nitorch.core.py import make_list

# Points closer than this (in voxels) outside the field of view are masked,
# as in the TorchScript path. Same value as iso1.py's inbounds mask.
MASK_TOLERANCE_VOXELS = 5e-2

# Bound codes passed to the kernels.
BOUND_CODES = {'zero': 0, 'dct2': 1}

# Metal source: one thread per (batch, output point). The thread loops over
# the channels. Index conventions:
#   inp  (input batch or 1, channels, nx, ny, nz), contiguous, float32
#   grid (grid batch or 1, *oshape, 3), contiguous, float32, voxel coordinates
#   out  pull: (batch, channels, npoints); grad: (batch, channels, npoints, 3)
METAL_SOURCE = '''
using namespace metal;

constant int BOUND_ZERO = 0;
constant int BOUND_DCT2 = 1;

// Index and sign of one node on an axis of n voxels. The sign is 0 for a
// node outside a zero-bound field (its read is kept but cancelled). Dct2
// reflects the index about the edges with period 2n; the sign is always 1.
inline int node_index(int node, int n, int bound_code, thread float* sign) {
    if (bound_code == BOUND_ZERO) {
        *sign = (node < 0 || node >= n) ? 0.0f : 1.0f;
        return clamp(node, 0, n - 1);
    }
    int period = 2 * n;
    int r = node % period;
    if (r < 0) r += period;
    if (r >= n) r = period - 1 - r;
    *sign = 1.0f;
    return r;
}

// The two nodes around coordinate x on one axis: the lower node floor(x) and
// the upper node floor(x) + 1, with their indices, signs and linear weights.
// The weights are 1 - (x - floor(x)) and x - floor(x), each in [0, 1].
inline void axis_nodes(float x, int n, int bound_code,
                       thread int* index, thread float* sign, thread float* weight) {
    float lower = floor(x);
    float upper_weight = x - lower;
    weight[0] = 1.0f - upper_weight;
    weight[1] = upper_weight;
    int first = (int)lower;
    index[0] = node_index(first, n, bound_code, sign);
    index[1] = node_index(first + 1, n, bound_code, sign + 1);
}

// True for a point inside the mask: strictly between the limits on all axes.
// The limits are computed on the host in double and passed as float32.
inline bool inside_mask(float gx, float gy, float gz, float lower,
                        float upper_x, float upper_y, float upper_z) {
    return gx > lower && gx < upper_x && gy > lower && gy < upper_y && gz > lower && gz < upper_z;
}

kernel void pull3(device const float* inp [[buffer(0)]],
                  device const float* grid [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  constant int& nx [[buffer(3)]],
                  constant int& ny [[buffer(4)]],
                  constant int& nz [[buffer(5)]],
                  constant int& batch_count [[buffer(6)]],
                  constant int& input_batched [[buffer(7)]],   // 1: one input per batch
                  constant int& grid_batched [[buffer(8)]],    // 1: one grid per batch
                  constant int& channels [[buffer(9)]],
                  constant int& npoints [[buffer(10)]],
                  constant int& bound_code [[buffer(11)]],
                  constant int& masked [[buffer(12)]],         // 1: zero the outside points
                  constant float& lower [[buffer(13)]],
                  constant float& upper_x [[buffer(14)]],
                  constant float& upper_y [[buffer(15)]],
                  constant float& upper_z [[buffer(16)]],
                  uint i [[thread_position_in_grid]]) {
    if ((int)i >= batch_count * npoints) return;
    int b = (int)i / npoints;
    int p = (int)i % npoints;
    device const float* g = grid + 3 * ((grid_batched ? b : 0) * npoints + p);
    float gx = g[0];
    float gy = g[1];
    float gz = g[2];
    int voxels = nx * ny * nz;

    if (masked != 0 && !inside_mask(gx, gy, gz, lower, upper_x, upper_y, upper_z)) {
        for (int c = 0; c < channels; ++c) {
            out[(b * channels + c) * npoints + p] = 0.0f;
        }
        return;
    }

    int ix[2], iy[2], iz[2];
    float sx[2], sy[2], sz[2], wx[2], wy[2], wz[2];
    axis_nodes(gx, nx, bound_code, ix, sx, wx);
    axis_nodes(gy, ny, bound_code, iy, sy, wy);
    axis_nodes(gz, nz, bound_code, iz, sz, wz);

    for (int c = 0; c < channels; ++c) {
        device const float* v = inp + ((input_batched ? b : 0) * channels + c) * voxels;
        float sum = 0.0f;
        for (int a = 0; a < 2; ++a) {
            for (int k = 0; k < 2; ++k) {
                for (int l = 0; l < 2; ++l) {
                    float sign = sx[a] * sy[k] * sz[l];
                    float weight = wx[a] * wy[k] * wz[l];
                    int offset = (ix[a] * ny + iy[k]) * nz + iz[l];
                    sum += sign * weight * v[offset];
                }
            }
        }
        out[(b * channels + c) * npoints + p] = sum;
    }
}

kernel void grad3(device const float* inp [[buffer(0)]],
                  device const float* grid [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  constant int& nx [[buffer(3)]],
                  constant int& ny [[buffer(4)]],
                  constant int& nz [[buffer(5)]],
                  constant int& batch_count [[buffer(6)]],
                  constant int& input_batched [[buffer(7)]],
                  constant int& grid_batched [[buffer(8)]],
                  constant int& channels [[buffer(9)]],
                  constant int& npoints [[buffer(10)]],
                  constant int& bound_code [[buffer(11)]],
                  constant int& masked [[buffer(12)]],
                  constant float& lower [[buffer(13)]],
                  constant float& upper_x [[buffer(14)]],
                  constant float& upper_y [[buffer(15)]],
                  constant float& upper_z [[buffer(16)]],
                  uint i [[thread_position_in_grid]]) {
    if ((int)i >= batch_count * npoints) return;
    int b = (int)i / npoints;
    int p = (int)i % npoints;
    device const float* g = grid + 3 * ((grid_batched ? b : 0) * npoints + p);
    float gx = g[0];
    float gy = g[1];
    float gz = g[2];
    int voxels = nx * ny * nz;

    if (masked != 0 && !inside_mask(gx, gy, gz, lower, upper_x, upper_y, upper_z)) {
        for (int c = 0; c < channels; ++c) {
            device float* o = out + ((b * channels + c) * npoints + p) * 3;
            o[0] = 0.0f;
            o[1] = 0.0f;
            o[2] = 0.0f;
        }
        return;
    }

    int ix[2], iy[2], iz[2];
    float sx[2], sy[2], sz[2], wx[2], wy[2], wz[2];
    axis_nodes(gx, nx, bound_code, ix, sx, wx);
    axis_nodes(gy, ny, bound_code, iy, sy, wy);
    axis_nodes(gz, nz, bound_code, iz, sz, wz);

    for (int c = 0; c < channels; ++c) {
        device const float* v = inp + ((input_batched ? b : 0) * channels + c) * voxels;
        float dx = 0.0f;
        float dy = 0.0f;
        float dz = 0.0f;
        for (int a = 0; a < 2; ++a) {
            for (int k = 0; k < 2; ++k) {
                for (int l = 0; l < 2; ++l) {
                    // upper corner along an axis counts +1, lower corner -1
                    float sign = sx[a] * sy[k] * sz[l];
                    int offset = (ix[a] * ny + iy[k]) * nz + iz[l];
                    float value = sign * v[offset];
                    float side_x = a == 1 ? 1.0f : -1.0f;
                    float side_y = k == 1 ? 1.0f : -1.0f;
                    float side_z = l == 1 ? 1.0f : -1.0f;
                    dx += value * side_x * wy[k] * wz[l];
                    dy += value * side_y * wx[a] * wz[l];
                    dz += value * side_z * wx[a] * wy[k];
                }
            }
        }
        device float* o = out + ((b * channels + c) * npoints + p) * 3;
        o[0] = dx;
        o[1] = dy;
        o[2] = dz;
    }
}

// One thread per output point, for a channels-last field of 3-vectors
// (nx, ny, nz, 3), no batch: out = pull(inp at grid) + grid, then, when
// use_affine is 1, out = mat * out + translation (mat is (3, 4)). The same
// operations in the same order as pull3, the addition `psi += right` and
// affine_matvec_3d one after the other, so the bits are the same.
kernel void pull_field_composed(device const float* inp [[buffer(0)]],
                                device const float* grid [[buffer(1)]],
                                device const float* mat [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant int& nx [[buffer(4)]],
                                constant int& ny [[buffer(5)]],
                                constant int& nz [[buffer(6)]],
                                constant int& npoints [[buffer(7)]],
                                constant int& bound_code [[buffer(8)]],
                                constant int& masked [[buffer(9)]],
                                constant float& lower [[buffer(10)]],
                                constant float& upper_x [[buffer(11)]],
                                constant float& upper_y [[buffer(12)]],
                                constant float& upper_z [[buffer(13)]],
                                constant int& use_affine [[buffer(14)]],
                                uint p [[thread_position_in_grid]]) {
    if ((int)p >= npoints) return;
    device const float* g = grid + 3 * (int)p;
    float gx = g[0];
    float gy = g[1];
    float gz = g[2];
    float result[3] = {0.0f, 0.0f, 0.0f};

    if (!(masked != 0 && !inside_mask(gx, gy, gz, lower, upper_x, upper_y, upper_z))) {
        int ix[2], iy[2], iz[2];
        float sx[2], sy[2], sz[2], wx[2], wy[2], wz[2];
        axis_nodes(gx, nx, bound_code, ix, sx, wx);
        axis_nodes(gy, ny, bound_code, iy, sy, wy);
        axis_nodes(gz, nz, bound_code, iz, sz, wz);
        for (int c = 0; c < 3; ++c) {
            float sum = 0.0f;
            for (int a = 0; a < 2; ++a) {
                for (int k = 0; k < 2; ++k) {
                    for (int l = 0; l < 2; ++l) {
                        float sign = sx[a] * sy[k] * sz[l];
                        float weight = wx[a] * wy[k] * wz[l];
                        int offset = (ix[a] * ny + iy[k]) * nz + iz[l];
                        sum += sign * weight * inp[3 * offset + c];
                    }
                }
            }
            result[c] = sum;
        }
    }
    float v0 = result[0] + gx;
    float v1 = result[1] + gy;
    float v2 = result[2] + gz;
    device float* o = out + 3 * (int)p;
    if (use_affine != 0) {
        for (int r = 0; r < 3; ++r) {
            device const float* row = mat + 4 * r;
            o[r] = row[0] * v0 + row[1] * v1 + row[2] * v2 + row[3];
        }
    } else {
        o[0] = v0;
        o[1] = v1;
        o[2] = v2;
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against grid_pull and grid_grad).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of pull or grad, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def _supported_bound(bound: Any) -> str | None:
    """Return 'dct2' or 'zero' when bound is one of them on all three axes,
    else None. Aliases such as 'reflect' or 'constant' are converted first."""
    names = bound_to_nitorch(make_list(bound))
    if len(names) == 1:
        names = names * 3
    if len(names) != 3 or names[0] != names[1] or names[1] != names[2]:
        return None
    if names[0] not in BOUND_CODES:
        return None
    return names[0]


def _is_linear(interpolation: Any) -> bool:
    """True when the interpolation order is 1 (linear) on all three axes."""
    orders = inter_to_nitorch(make_list(interpolation), as_type='int')
    if len(orders) == 1:
        orders = orders * 3
    return len(orders) == 3 and all(order == 1 for order in orders)


def _extrapolate_flag(extrapolate: Any) -> int | None:
    """0 for no extrapolation, 1 for extrapolation, None for any other value
    (the 'hist' mode of value 2 is not handled here)."""
    if extrapolate in (False, 0):
        return 0
    if extrapolate in (True, 1):
        return 1
    return None


def can_use(inp: torch.Tensor, grid: torch.Tensor, interpolation: Any,
            bound: Any, extrapolate: Any) -> bool:
    """True when pull and grad can run here: float32 on mps, no gradient
    needed, 3D, linear interpolation, bound dct2 or zero on all axes, and
    extrapolate False or True. inp and grid are the preprocessed tensors,
    (B, C, X, Y, Z) and (Bg, oX, oY, oZ, 3)."""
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
    batch_ok = inp.shape[0] == grid.shape[0] or inp.shape[0] == 1 or grid.shape[0] == 1
    if not batch_ok:
        return False
    if _extrapolate_flag(extrapolate) is None:
        return False
    return _is_linear(interpolation) and _supported_bound(bound) is not None


def _kernel_arguments(inp: torch.Tensor, grid: torch.Tensor, bound: Any,
                      extrapolate: Any,
                      ) -> tuple[tuple[Any, ...], int, int, tuple[int, ...]]:
    """Check the shapes and options, and return the kernel arguments from
    buffer 3 on, with batch_count, npoints and the output shape.

    Python floats and ints are passed as they are: a tensor built from Python
    numbers on mps would make the host wait for all queued GPU work.
    """
    if inp.dim() != 5:
        raise ValueError(f'inp must have shape (B, C, X, Y, Z), got {tuple(inp.shape)}')
    if grid.dim() != 5 or grid.shape[-1] != 3:
        raise ValueError(f'grid must have shape (Bg, oX, oY, oZ, 3), got {tuple(grid.shape)}')
    if inp.dtype != torch.float32 or grid.dtype != torch.float32:
        raise ValueError('inp and grid must be float32')
    if inp.device.type != 'mps' or grid.device.type != 'mps':
        raise ValueError('inp and grid must be on the mps device')
    bound_name = _supported_bound(bound)
    if bound_name is None:
        raise ValueError(f'bound must be dct2 or zero on all axes, got {bound}')
    flag = _extrapolate_flag(extrapolate)
    if flag is None:
        raise ValueError(f'extrapolate must be False or True, got {extrapolate}')

    input_batch, grid_batch = inp.shape[0], grid.shape[0]
    batch_count = max(input_batch, grid_batch)
    for name, count in (('input', input_batch), ('grid', grid_batch)):
        if count not in (1, batch_count):
            raise ValueError(f'{name} batch {count} must be 1 or {batch_count}')

    channels = inp.shape[1]
    size_x, size_y, size_z = inp.shape[2], inp.shape[3], inp.shape[4]
    output_shape = tuple(grid.shape[1:-1])
    npoints = math.prod(output_shape)

    # the mask limits are the TorchScript ones: -tol and n - 1 + tol, as doubles
    masked = int(flag == 0)
    lower = -MASK_TOLERANCE_VOXELS
    upper_x = size_x - 1 + MASK_TOLERANCE_VOXELS
    upper_y = size_y - 1 + MASK_TOLERANCE_VOXELS
    upper_z = size_z - 1 + MASK_TOLERANCE_VOXELS

    arguments = (size_x, size_y, size_z, batch_count,
                 int(input_batch > 1), int(grid_batch > 1), channels, npoints,
                 BOUND_CODES[bound_name], masked,
                 lower, upper_x, upper_y, upper_z)
    return arguments, batch_count, npoints, output_shape


def pull(inp: torch.Tensor, grid: torch.Tensor, bound: Any,
         extrapolate: Any) -> torch.Tensor:
    """Linear interpolation of a batch of 3D images at voxel coordinates.

    inp: float32 on mps, shape (B, C, X, Y, Z); may be non-contiguous. The
        caller's tensor is not modified.
    grid: float32 on mps, voxel coordinates, shape (Bg, oX, oY, oZ, 3). Bg
        and B must be equal, or one of them 1.
    Returns float32 on mps with shape (B, C, oX, oY, oZ). Points outside the
    field of view are zero when extrapolate is False.
    """
    arguments, batch_count, npoints, output_shape = _kernel_arguments(inp, grid, bound, extrapolate)
    inp = inp.contiguous()
    grid = grid.contiguous()
    channels = inp.shape[1]
    out = torch.empty((batch_count, channels, npoints), dtype=torch.float32, device='mps')
    _get_library().pull3(inp, grid, out, *arguments, threads=batch_count * npoints)
    return out.reshape(batch_count, channels, *output_shape)


def grad(inp: torch.Tensor, grid: torch.Tensor, bound: Any,
         extrapolate: Any) -> torch.Tensor:
    """Linear gradient of a batch of 3D images at voxel coordinates.

    Same arguments as pull. Returns float32 on mps with shape
    (B, C, oX, oY, oZ, 3); the last axis is d/dx, d/dy, d/dz.
    """
    arguments, batch_count, npoints, output_shape = _kernel_arguments(inp, grid, bound, extrapolate)
    inp = inp.contiguous()
    grid = grid.contiguous()
    channels = inp.shape[1]
    out = torch.empty((batch_count, channels, npoints, 3), dtype=torch.float32, device='mps')
    _get_library().grad3(inp, grid, out, *arguments, threads=batch_count * npoints)
    return out.reshape(batch_count, channels, *output_shape, 3)


def can_use_field_composed(field: torch.Tensor, grid: torch.Tensor,
                           interpolation: Any, bound: Any,
                           extrapolate: Any) -> bool:
    """True for `pull_field_composed`: a contiguous channels-last field
    (X, Y, Z, 3) and a contiguous grid (oX, oY, oZ, 3), float32 on mps, no
    batch axes, linear interpolation, bound dct2 or zero."""
    if not ENABLED:
        return False
    for tensor in (field, grid):
        if tensor.device.type != 'mps' or tensor.dtype != torch.float32:
            return False
        if tensor.dim() != 4 or tensor.shape[-1] != 3:
            return False
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return False
        if tensor.numel() == 0:
            return False
        if torch.is_grad_enabled() and tensor.requires_grad:
            return False
    if _extrapolate_flag(extrapolate) is None:
        return False
    return _is_linear(interpolation) and _supported_bound(bound) is not None


def pull_field_composed(field: torch.Tensor, grid: torch.Tensor, bound: Any,
                        extrapolate: Any,
                        affine: torch.Tensor | None = None) -> torch.Tensor:
    """`pull(field, grid) + grid`, then `affine` applied if given, in one
    kernel, on a channels-last field (see `can_use_field_composed`).

    affine: None, or float32 on mps with shape (3, 4).
    Returns float32 on mps with the shape of `grid`.
    """
    bound_name = _supported_bound(bound)
    assert bound_name is not None, 'can_use_field_composed accepts only dct2 or zero'
    size_x, size_y, size_z = field.shape[:3]
    output_shape = tuple(grid.shape[:-1])
    npoints = math.prod(output_shape)
    masked = int(_extrapolate_flag(extrapolate) == 0)
    lower = -MASK_TOLERANCE_VOXELS
    out = torch.empty(grid.shape, dtype=torch.float32, device='mps')
    rows = affine.contiguous() if affine is not None else field
    _get_library().pull_field_composed(
        field, grid, rows, out, size_x, size_y, size_z, npoints,
        BOUND_CODES[bound_name], masked, lower,
        size_x - 1 + MASK_TOLERANCE_VOXELS, size_y - 1 + MASK_TOLERANCE_VOXELS,
        size_z - 1 + MASK_TOLERANCE_VOXELS, int(affine is not None),
        threads=npoints)
    return out
