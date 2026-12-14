"""The Marquardt term of `GridGaussNewton._add_marquardt` on the Apple GPU,
in one Metal kernel.

For a Hessian stored per voxel as [h00, h11, h22, (off-diagonals)] the torch
code takes the largest absolute diagonal value of each voxel and adds
`tiny` times it to the three diagonal entries:

    maj = hess[..., :3].abs().max(-1, True).values
    hess[..., :3].add_(maj, alpha=tiny)

The reduction over the last axis of size 3 is slow in torch on mps (about
14 ms on a 176x264x264 grid, three passes over the data); the kernel reads and
writes each voxel once. The result is the same, bit for bit (a NaN in the
diagonal gives NaN, as `max` does).
"""
from typing import Any

import torch

METAL_SOURCE = '''
using namespace metal;

// hess: (voxels, row) float32, only the first 3 entries of each row are used.
kernel void add_marquardt(device float* hess [[buffer(0)]],
                          constant float& tiny [[buffer(1)]],
                          constant int& row [[buffer(2)]],
                          constant int& voxels [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if ((int)i >= voxels) return;
    device float* h = hess + (long)i * row;
    float a = h[0], b = h[1], c = h[2];
    float m = fabs(a);
    float fb = fabs(b);
    float fc = fabs(c);
    m = (isnan(m) || isnan(fb)) ? NAN : (fb > m ? fb : m);
    m = (isnan(m) || isnan(fc)) ? NAN : (fc > m ? fc : m);
    float add = tiny * m;
    h[0] = a + add;
    h[1] = b + add;
    h[2] = c + add;
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the torch path).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(hess: torch.Tensor, dim: int) -> bool:
    """True for a contiguous float32 mps Hessian (..., K) with K >= 3 and
    dim == 3 that needs no gradient."""
    if not ENABLED or dim != 3:
        return False
    if hess.device.type != 'mps' or hess.dtype != torch.float32:
        return False
    if hess.dim() < 1 or hess.shape[-1] < 3 or hess.numel() == 0:
        return False
    # a view with an offset would pass the whole buffer without the offset
    if not hess.is_contiguous() or hess.storage_offset() != 0:
        return False
    if torch.is_grad_enabled() and hess.requires_grad:
        return False
    return True


def add_marquardt_(hess: torch.Tensor, tiny: float) -> torch.Tensor:
    """In place: hess[..., :3] += tiny * max(|hess[..., :3]|, -1). Returns
    hess. For what `can_use` accepts."""
    row = hess.shape[-1]
    voxels = hess.numel() // row
    # sizes and the factor go in as Python numbers (see push_linear_zero)
    _get_library().add_marquardt(hess, float(tiny), row, voxels, threads=voxels)
    return hess
