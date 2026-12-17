"""J'g and J'HJ of the registration chain rule on the Apple GPU, with one
hand-written Metal kernel.

At each voxel of a 3D lattice, the gradient `g` (K channels) and the sparse
symmetric Hessian `H` (1, K or K*(K+1)//2 components) of the loss with
respect to K quantities are turned into a gradient (3 components) and a
Hessian (6 components) with respect to the 3 coordinates, through the K x 3
Jacobian: out_g = J'g and out_h = J'HJ. The torch path does this with many
small elementwise passes; the kernel reads each input once, one GPU thread
per voxel (a 264^3 lattice: about 480 ms of Jacobian plus 60 ms of products
on the torch path, against a bandwidth bound of about 10 ms).

The Jacobian is either given as a tensor, or it is the Jacobian of
`Id + disp` (central differences, periodic: `grid_jacobian(disp,
type='disp')`) and is then computed inside the kernel from `disp`, which
removes the dense (3, 3, *spatial) tensor altogether.
"""

from __future__ import annotations
import math
from typing import Any

import torch

from . import _metal_stencil
from ._grid import grid_jacobian

# Most channels K the kernel keeps in registers per voxel.
MAX_CHANNELS = 4
DIM = 3
# Hessian outputs of the 3 coordinates: [00, 11, 22, 01, 02, 12]
HESS_OUT_COMPONENTS = DIM * (DIM + 1) // 2

METAL_SOURCE = '''
using namespace metal;

#define MAX_K 4

inline int wrap(int t, int n) {
    int r = t % n;
    return r < 0 ? r + n : r;
}

// jac_mode 0: jac is (batch, K, voxels, 3), jac[b, k, v, d] = J[d][k].
// jac_mode 1: jac is a displacement (nx, ny, nz, 3) without batch and
//   K = 3: J[d][k] = d(psi_k) / d(x_d) with psi = x + disp, by central
//   differences with periodic boundaries.
// grad (batch, K, voxels) is read if has_grad, hess (batch, hess_count,
// voxels) is read if has_hess; hess_count is 1 (scaled identity), K
// (diagonal) or K*(K+1)/2 (diagonal, then rows of the upper triangle).
// out_g is (batch, voxels, 3), out_h is (batch, voxels, 6) with the
// components ordered [00, 11, 22, 01, 02, 12].
kernel void jac_products(
        device const float* jac [[buffer(0)]],
        device const float* grad [[buffer(1)]],
        device const float* hess [[buffer(2)]],
        device float* out_g [[buffer(3)]],
        device float* out_h [[buffer(4)]],
        constant int& K [[buffer(5)]],
        constant int& hess_count [[buffer(6)]],
        constant int& jac_mode [[buffer(7)]],
        constant int& has_grad [[buffer(8)]],
        constant int& has_hess [[buffer(9)]],
        constant int& nx [[buffer(10)]],
        constant int& ny [[buffer(11)]],
        constant int& nz [[buffer(12)]],
        constant int& count [[buffer(13)]],      // batch * nx * ny * nz
        constant int& by [[buffer(14)]],         // rows per y block, divides ny
        uint tid [[thread_position_in_grid]]) {
    if ((int)tid >= count) return;
    ulong voxels = (ulong)nx * ny * nz;
    ulong b = (ulong)tid / voxels;
    // Thread order: y block, x, row of the block, z. A block is one slab of
    // an x plane, so the planes x +- 1 that the central differences read
    // are still cached when the next x needs them.
    int r = (int)((ulong)tid % voxels);
    int slab = by * nz;
    int yblock = r / (nx * slab);
    int rem = r % (nx * slab);
    int ix = rem / slab;
    int iy = yblock * by + (rem / nz) % by;
    int iz = rem % nz;
    ulong v = ((ulong)ix * ny + iy) * nz + iz;
    ulong i = b * voxels + v;

    float J[3][MAX_K];
    if (jac_mode == 0) {
        for (int k = 0; k < K; ++k) {
            device const float* jv = jac + ((b * K + k) * voxels + v) * 3;
            for (int d = 0; d < 3; ++d) J[d][k] = jv[d];
        }
    } else {
        for (int d = 0; d < 3; ++d) {
            int px = d == 0 ? wrap(ix + 1, nx) : ix;
            int py = d == 1 ? wrap(iy + 1, ny) : iy;
            int pz = d == 2 ? wrap(iz + 1, nz) : iz;
            int mx = d == 0 ? wrap(ix - 1, nx) : ix;
            int my = d == 1 ? wrap(iy - 1, ny) : iy;
            int mz = d == 2 ? wrap(iz - 1, nz) : iz;
            device const float* plus = jac + 3 * (((ulong)px * ny + py) * nz + pz);
            device const float* minus = jac + 3 * (((ulong)mx * ny + my) * nz + mz);
            for (int k = 0; k < 3; ++k) {
                J[d][k] = 0.5f * (plus[k] - minus[k]) + (d == k ? 1.0f : 0.0f);
            }
        }
    }

    if (has_grad != 0) {
        float g[MAX_K];
        for (int k = 0; k < K; ++k) g[k] = grad[(b * K + k) * voxels + v];
        for (int d = 0; d < 3; ++d) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += J[d][k] * g[k];
            out_g[(ulong)i * 3 + d] = s;
        }
    }

    if (has_hess != 0) {
        // the symmetric K x K Hessian of this voxel
        float H[MAX_K][MAX_K];
        for (int k = 0; k < K; ++k)
            for (int l = 0; l < K; ++l) H[k][l] = 0.0f;
        device const float* hv = hess + b * hess_count * voxels + v;
        if (hess_count == 1) {
            for (int k = 0; k < K; ++k) H[k][k] = hv[0];
        } else {
            for (int k = 0; k < K; ++k) H[k][k] = hv[(ulong)k * voxels];
            if (hess_count != K) {
                int c = K;
                for (int k = 0; k < K; ++k) {
                    for (int l = k + 1; l < K; ++l) {
                        float h = hv[(ulong)c * voxels];
                        H[k][l] = h;
                        H[l][k] = h;
                        ++c;
                    }
                }
            }
        }
        // T = J H, then out = T J'
        float T[3][MAX_K];
        for (int d = 0; d < 3; ++d) {
            for (int l = 0; l < K; ++l) {
                float s = 0.0f;
                for (int k = 0; k < K; ++k) s += J[d][k] * H[k][l];
                T[d][l] = s;
            }
        }
        int out_index = 0;
        float res[6];
        for (int d = 0; d < 3; ++d) {
            float s = 0.0f;
            for (int l = 0; l < K; ++l) s += T[d][l] * J[d][l];
            res[d] = s;
        }
        for (int d = 0; d < 3; ++d) {
            for (int e = d + 1; e < 3; ++e) {
                float s = 0.0f;
                for (int l = 0; l < K; ++l) s += T[d][l] * J[e][l];
                res[3 + out_index] = s;
                ++out_index;
            }
        }
        for (int c = 0; c < 6; ++c) out_h[(ulong)i * 6 + c] = res[c];
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the torch path).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of apply, then kept here.
_library = None


class DispJacobian:
    """The Jacobian of `Id + disp` (central differences, periodic), not
    yet computed. `disp` is a (nx, ny, nz, 3) tensor; `dense()` gives the
    (3, nx, ny, nz, 3) tensor that `grid_jacobian(disp, type='disp')`
    moved to channels first would give."""

    def __init__(self, disp: torch.Tensor) -> None:
        self.disp = disp

    def dense(self) -> torch.Tensor:
        """The Jacobian as a (3, nx, ny, nz, 3) tensor."""
        jac = grid_jacobian(self.disp, type='disp')
        return jac.movedim(-2, 0)


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use_disp(disp: torch.Tensor) -> bool:
    """True for a float32 mps displacement (nx, ny, nz, 3) that needs no
    gradient: its Jacobian may be left to the kernel (`DispJacobian`)."""
    if not ENABLED:
        return False
    if disp.device.type != 'mps' or disp.dtype != torch.float32:
        return False
    if disp.dim() != DIM + 1 or disp.shape[-1] != DIM:
        return False
    if torch.is_grad_enabled() and disp.requires_grad:
        return False
    return True


def can_use(jac: torch.Tensor | DispJacobian, grad: torch.Tensor | None,
            hess: torch.Tensor | None, dim: int) -> bool:
    """True where the kernel gives what the torch path gives: a 3D lattice
    (`dim` == 3), float32 mps tensors without gradient, at most
    MAX_CHANNELS channels, `jac` (..., K, *spatial, 3) (or a
    `DispJacobian`, then K = 3 and no batch), `grad` (..., K, *spatial) or
    None, `hess` (..., 1|K|K*(K+1)//2, *spatial) or None, with the same
    leading batch dimensions."""
    if not ENABLED or dim != DIM:
        return False
    if grad is None and hess is None:
        return False
    if isinstance(jac, DispJacobian):
        if not can_use_disp(jac.disp):
            return False
        channels = DIM
        batch_shape = ()
        spatial = tuple(jac.disp.shape[:DIM])
    else:
        if jac.dim() < DIM + 2 or jac.shape[-1] != DIM:
            return False
        channels = jac.shape[-DIM - 2]
        batch_shape = tuple(jac.shape[:-DIM - 2])
        spatial = tuple(jac.shape[-DIM - 1:-1])
    if channels > MAX_CHANNELS:
        return False
    tensors = [jac.disp if isinstance(jac, DispJacobian) else jac]
    if grad is not None:
        if tuple(grad.shape) != (*batch_shape, channels, *spatial):
            return False
        tensors.append(grad)
    if hess is not None:
        hess_count = hess.shape[-DIM - 1] if hess.dim() > DIM else 0
        counts = (1, channels, channels * (channels + 1) // 2)
        if hess_count not in counts:
            return False
        if tuple(hess.shape) != (*batch_shape, hess_count, *spatial):
            return False
        tensors.append(hess)
    for tensor in tensors:
        if tensor.device.type != 'mps' or tensor.dtype != torch.float32:
            return False
        if torch.is_grad_enabled() and tensor.requires_grad:
            return False
    return True


def apply(jac: torch.Tensor | DispJacobian, grad: torch.Tensor | None,
          hess: torch.Tensor | None,
          dim: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """J'g and J'HJ for what `can_use` accepts; none of the inputs is
    modified. Returns (out_g, out_h): out_g (..., *spatial, 3) and out_h
    (..., *spatial, 6) new tensors, None where `grad` or `hess` is None."""
    if isinstance(jac, DispJacobian):
        jac_mode = 1
        jac_buffer = jac.disp.contiguous()
        channels = DIM
        batch_shape = ()
        spatial = tuple(jac.disp.shape[:DIM])
    else:
        jac_mode = 0
        jac_buffer = jac.contiguous()
        channels = jac.shape[-DIM - 2]
        batch_shape = tuple(jac.shape[:-DIM - 2])
        spatial = tuple(jac.shape[-DIM - 1:-1])
    nx, ny, nz = spatial
    count = math.prod(batch_shape) * nx * ny * nz
    device = jac_buffer.device

    has_grad = grad is not None
    has_hess = hess is not None
    # an unused buffer still has to be bound: any tensor will do
    grad_buffer = grad.contiguous() if grad is not None else jac_buffer
    hess_buffer = hess.contiguous() if hess is not None else jac_buffer
    hess_count = hess.shape[-DIM - 1] if hess is not None else 1
    out_g = torch.empty((*batch_shape, *spatial, DIM), dtype=torch.float32,
                        device=device) if has_grad else jac_buffer
    out_h = torch.empty((*batch_shape, *spatial, HESS_OUT_COMPONENTS),
                        dtype=torch.float32, device=device) if has_hess else jac_buffer

    # sizes and flags go in as Python ints: a tensor built from Python
    # numbers on mps would make the host wait for all queued GPU work
    _get_library().jac_products(
        jac_buffer, grad_buffer, hess_buffer, out_g, out_h,
        channels, hess_count, jac_mode, int(has_grad), int(has_hess),
        nx, ny, nz, count, _metal_stencil.block_rows(ny), threads=count)
    return (out_g if has_grad else None, out_h if has_hess else None)
