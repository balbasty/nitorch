"""Apply the periodic grid stencil (`_solvers._PeriodicStencil`) to a 3D
displacement field on the Apple GPU, with one hand-written Metal kernel.

The stencil is a 3x3x3 block of 3x3 channel-mixing weights plus one 3x3
weight per axis tap at distance 2, with periodic (dft) boundaries. The
torch path needs a circular pad, a conv3d, six rolls, six 1x1x1 convs and
layout copies (61x73x61: about 4.8 ms on mps); this kernel reads the
channels-last field directly, one GPU thread per voxel.
"""
import math

import torch

# Weights, float32, packed once per stencil:
#   [0, 243): inner block, index ((out * 3 + in) * 27 + (dx * 9 + dy * 3 + dz)),
#             offset (dx - 1, dy - 1, dz - 1)
#   [243, 297): taps, index 243 + (axis * 2 + side) * 9 + out * 3 + in,
#             side 0: offset -2 along axis, side 1: offset +2
INNER_SIZE = 243
WEIGHT_COUNT = 297

METAL_SOURCE = '''
using namespace metal;

inline int wrap(int t, int n) {
    int r = t % n;
    return r < 0 ? r + n : r;
}

// The stencil at voxel (ix, iy, iz) of the batch item whose field starts at xb.
inline float3 stencil_at(device const float* xb, device const float* w,
                         int nx, int ny, int nz, int ix, int iy, int iz) {
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;

    for (int dx = 0; dx < 3; ++dx) {
        int jx = wrap(ix + dx - 1, nx);
        for (int dy = 0; dy < 3; ++dy) {
            int jy = wrap(iy + dy - 1, ny);
            for (int dz = 0; dz < 3; ++dz) {
                int jz = wrap(iz + dz - 1, nz);
                device const float* xv = xb + 3 * ((jx * ny + jy) * nz + jz);
                int k = dx * 9 + dy * 3 + dz;
                for (int j = 0; j < 3; ++j) {
                    float v = xv[j];
                    y0 += w[(0 + j) * 27 + k] * v;
                    y1 += w[(3 + j) * 27 + k] * v;
                    y2 += w[(6 + j) * 27 + k] * v;
                }
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        for (int side = 0; side < 2; ++side) {
            int shift = side == 0 ? -2 : 2;
            int jx = axis == 0 ? wrap(ix + shift, nx) : ix;
            int jy = axis == 1 ? wrap(iy + shift, ny) : iy;
            int jz = axis == 2 ? wrap(iz + shift, nz) : iz;
            device const float* xv = xb + 3 * ((jx * ny + jy) * nz + jz);
            device const float* wt = w + 243 + (axis * 2 + side) * 9;
            for (int j = 0; j < 3; ++j) {
                float v = xv[j];
                y0 += wt[0 + j] * v;
                y1 += wt[3 + j] * v;
                y2 += wt[6 + j] * v;
            }
        }
    }
    return float3(y0, y1, y2);
}

kernel void stencil3(device const float* x [[buffer(0)]],    // (batch, nx, ny, nz, 3)
                     device const float* w [[buffer(1)]],    // 297 packed weights
                     device float* out [[buffer(2)]],        // (batch, nx, ny, nz, 3)
                     constant int& nx [[buffer(3)]],
                     constant int& ny [[buffer(4)]],
                     constant int& nz [[buffer(5)]],
                     constant int& count [[buffer(6)]],      // batch * nx * ny * nz
                     uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    int voxels = nx * ny * nz;
    int b = (int)i / voxels;
    int r = (int)i % voxels;
    int ix = r / (ny * nz);
    int iy = (r / nz) % ny;
    int iz = r % nz;
    float3 y = stencil_at(x + 3 * b * voxels, w, nx, ny, nz, ix, iy, iz);
    out[3 * i] = y.x;
    out[3 * i + 1] = y.y;
    out[3 * i + 2] = y.z;
}

// out = factor * stencil(x) + H x, with H stored per voxel as
// [a00, a11, a22, a01, a02, a12] (the solver's layout).
kernel void stencil_plus_symmatvec(
        device const float* x [[buffer(0)]],    // (batch, nx, ny, nz, 3)
        device const float* w [[buffer(1)]],    // 297 packed weights
        device const float* h [[buffer(2)]],    // (batch, nx, ny, nz, 6)
        device float* out [[buffer(3)]],        // (batch, nx, ny, nz, 3)
        constant float& factor [[buffer(4)]],
        constant int& nx [[buffer(5)]],
        constant int& ny [[buffer(6)]],
        constant int& nz [[buffer(7)]],
        constant int& count [[buffer(8)]],      // batch * nx * ny * nz
        uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    int voxels = nx * ny * nz;
    int b = (int)i / voxels;
    int r = (int)i % voxels;
    int ix = r / (ny * nz);
    int iy = (r / nz) % ny;
    int iz = r % nz;
    float3 y = stencil_at(x + 3 * b * voxels, w, nx, ny, nz, ix, iy, iz);
    device const float* hv = h + 6 * i;
    float x0 = x[3 * i], x1 = x[3 * i + 1], x2 = x[3 * i + 2];
    out[3 * i]     = factor * y.x + (hv[0] * x0 + hv[3] * x1 + hv[4] * x2);
    out[3 * i + 1] = factor * y.y + (hv[3] * x0 + hv[1] * x1 + hv[5] * x2);
    out[3 * i + 2] = factor * y.z + (hv[4] * x0 + hv[5] * x1 + hv[2] * x2);
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the torch path).
ENABLED = True

# Set to False to keep the stencil kernel but not the fused one that also
# adds the Hessian term (tests do this to compare the two).
FUSED_ENABLED = True

# Compiled on the first call of apply, then kept here.
_library = None


def _get_library():
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(stencil, x: torch.Tensor) -> bool:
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


def _packed_weights(stencil) -> torch.Tensor:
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
    stencil._metal_weights = weights
    return weights


def apply(stencil, x: torch.Tensor) -> torch.Tensor:
    """The stencil applied to x: (..., nx, ny, nz, 3) float32 on mps, may be
    non-contiguous; x is not modified. Returns a new tensor of x's shape."""
    nx, ny, nz = x.shape[-4:-1]
    field = x.reshape((-1, nx, ny, nz, 3)).contiguous()
    count = math.prod(field.shape[:-1])
    out = torch.empty_like(field)
    # sizes go in as Python ints: a tensor built from Python numbers on mps
    # would make the host wait for all queued GPU work
    _get_library().stencil3(field, _packed_weights(stencil), out,
                            nx, ny, nz, count, threads=count)
    return out.reshape(x.shape)


def can_use_fused(stencil, hessian: torch.Tensor, x: torch.Tensor,
                  factor) -> bool:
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


def apply_plus_symmatvec(stencil, hessian: torch.Tensor, x: torch.Tensor,
                         factor: float) -> torch.Tensor:
    """factor * stencil(x) + H x in one pass, for what `can_use_fused`
    accepts. x and hessian are not modified. Returns a new tensor of x's
    shape."""
    nx, ny, nz = x.shape[-4:-1]
    field = x.reshape((-1, nx, ny, nz, 3)).contiguous()
    matrix = hessian.reshape((-1, nx, ny, nz, 6)).contiguous()
    count = math.prod(field.shape[:-1])
    out = torch.empty_like(field)
    _get_library().stencil_plus_symmatvec(
        field, _packed_weights(stencil), matrix, out, float(factor),
        nx, ny, nz, count, threads=count)
    return out.reshape(x.shape)
