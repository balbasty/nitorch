"""Solve one symmetric 3x3 linear system per voxel on the Apple GPU, with one
hand-written Metal kernel.

The system matrix is stored as six numbers per voxel, in the order
[a00, a11, a22, a01, a02, a12], and the right-hand side as three numbers.
The result matches nitorch.core.linalg.sym_solve up to float32 rounding.
Each voxel is one GPU thread, so the work is independent across voxels.
"""

from __future__ import annotations
import math
from typing import Any

import torch

# Metal source: one thread per voxel. Storage per voxel:
#   mat (count, 6) float32, contiguous: [a00, a11, a22, a01, a02, a12]
#   vec (count, 3) float32, contiguous
#   out (count, 3) float32, contiguous
METAL_SOURCE = '''
using namespace metal;

kernel void sym_solve3(device const float* mat [[buffer(0)]],
                       device const float* vec [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant int& count [[buffer(3)]],  // number of voxels
                       constant int& positive_definite [[buffer(4)]],  // 1: det <= 0 uses the diagonal
                       uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    device const float* m = mat + 6 * i;
    device const float* v = vec + 3 * i;
    float a00 = m[0];
    float a11 = m[1];
    float a22 = m[2];
    float a01 = m[3];
    float a02 = m[4];
    float a12 = m[5];
    float v0 = v[0];
    float v1 = v[1];
    float v2 = v[2];

    // Determinant of the symmetric matrix.
    float det = a00 * a11 * a22 + 2.0f * a01 * a02 * a12
              - (a00 * a12 * a12 + a22 * a01 * a01 + a11 * a02 * a02);

    // Adjugate times vec, divided by the determinant.
    float r0 = (a11 * a22 - a12 * a12) * v0 + (a02 * a12 - a22 * a01) * v1 + (a01 * a12 - a11 * a02) * v2;
    float r1 = (a02 * a12 - a22 * a01) * v0 + (a00 * a22 - a02 * a02) * v1 + (a01 * a02 - a00 * a12) * v2;
    float r2 = (a01 * a12 - a11 * a02) * v0 + (a01 * a02 - a00 * a12) * v1 + (a00 * a11 - a01 * a01) * v2;

    // A determinant that cancels to exactly zero falls back to dividing by
    // the diagonal, as the CPU code does. CG preconditioners also need a
    // positive-definite block, so with positive_definite set det < 0 does too.
    if (det == 0.0f || (positive_definite != 0 && det < 0.0f)) {
        out[3 * i] = v0 / a00;
        out[3 * i + 1] = v1 / a11;
        out[3 * i + 2] = v2 / a22;
        return;
    }
    out[3 * i] = r0 / det;
    out[3 * i + 1] = r1 / det;
    out[3 * i + 2] = r2 / det;
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against sym_solve).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of sym_solve3, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(mat: torch.Tensor, vec: torch.Tensor, eps: float | None) -> bool:
    """Return True when sym_solve3 gives the same answer as sym_solve.

    mat and vec must be float32 on mps and need no gradient. mat has shape
    (..., 6) and vec has shape (..., 3) with the same leading shape. eps must
    be None, because the Metal path does not regularise the determinant.
    """
    if mat.device.type != 'mps' or vec.device.type != 'mps':
        return False
    if mat.dtype != torch.float32 or vec.dtype != torch.float32:
        return False
    if not ENABLED:
        return False
    if mat.shape[-1] != 6 or vec.shape[-1] != 3:
        return False
    if mat.shape[:-1] != vec.shape[:-1]:
        return False
    if eps is not None:
        return False
    if mat.requires_grad or vec.requires_grad:
        return False
    return True


def sym_solve3(mat: torch.Tensor, vec: torch.Tensor,
               positive_definite: bool = False) -> torch.Tensor:
    """Solve mat @ x = vec for x at every voxel, on mps (float32).

    mat: float32 on mps, shape (..., 6) as [a00, a11, a22, a01, a02, a12];
        may be non-contiguous. The caller's tensor is not modified.
    vec: float32 on mps, shape (..., 3), same leading shape as mat.
    positive_definite: if True, a voxel with det <= 0 divides by the
        diagonal (as sym_solve(fallback=True)); otherwise only det == 0
        does.
    Returns a new float32 tensor on mps with shape (..., 3).
    """
    mat = mat.contiguous()
    vec = vec.contiguous()
    leading_shape = tuple(mat.shape[:-1])
    voxel_count = math.prod(leading_shape)

    # The voxel count goes in as a plain Python int: building a tensor from
    # Python numbers on mps would make the host wait for all queued GPU work.
    out = torch.empty((voxel_count, 3), dtype=torch.float32, device='mps')
    _get_library().sym_solve3(mat, vec, out, voxel_count, int(positive_definite),
                              threads=voxel_count)
    return out.reshape(*leading_shape, 3)
