"""The masked mean-squared-error loss of the registration on the Apple GPU,
in three Metal kernels (`MSE._evaluate_mps` in
nitorch/tools/registration/losses/mse.py).

With a mask (the soft sampling mask of the warped image) the general code
takes about 30 passes over the images per evaluation: the precision needs the
weighted sum of squares of the residual and the weighted variance of the fixed
image, then the loss, the gradient and the Hessian each repeat the residual.
Here:

* `moments`: one read of the fixed image and the mask gives
  sum(w f) and sum(w f^2) (per row = batch item and channel);
* `residual_sums`: one read of both images and the mask gives
  sum(w (f - mean)^2) and sum(w (m - f)^2);
* `grad_hess`: one pass writes the gradient and the Hessian with the same
  operations in the same order as the torch code (bit-identical).

The sums are accumulated in a fixed order (per thread, then per SIMD group,
then per threadgroup, then the partial sums by torch), so the same inputs give
the same bits on every call. They differ from torch's `sum` in the last bits.
"""

from __future__ import annotations
from typing import Any

import torch

#: Threads per group, and the numbers each thread adds up: a group covers
#: 4096 consecutive voxels of one row.
GROUP = 256
PER_THREAD = 16
CHUNK = GROUP * PER_THREAD

METAL_SOURCE = '''
using namespace metal;

#define GROUP 256
#define PER_THREAD 16
#define CHUNK (GROUP * PER_THREAD)

// Adds a value over the threads of a group and returns the sum to thread 0.
inline float group_sum(float value, threadgroup float* scratch,
                       uint lid, uint simd_lane, uint simd_id) {
    value = simd_sum(value);
    if (simd_lane == 0) scratch[simd_id] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (lid == 0) {
        for (uint s = 0; s < GROUP / 32; ++s) total += scratch[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// out[group, 0] = sum(w f), out[group, 1] = sum(w f f) over the group's voxels
kernel void mse_moments(device const float* fixed [[buffer(0)]],
                        device const float* mask [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant int& nvox [[buffer(3)]],
                        constant int& groups [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint lid [[thread_position_in_threadgroup]],
                        uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[GROUP / 32];
    long row = tg / groups;
    long begin = row * nvox + (long)(tg % groups) * CHUNK;
    long end = min(row * nvox + nvox, begin + CHUNK);
    float s1 = 0.0f, s2 = 0.0f;
    for (long i = begin + lid; i < end; i += GROUP) {
        float w = mask[i], f = fixed[i];
        float wf = f * w;
        s1 += wf;
        s2 += wf * f;
    }
    s1 = group_sum(s1, scratch, lid, simd_lane, simd_id);
    s2 = group_sum(s2, scratch, lid, simd_lane, simd_id);
    if (lid == 0) {
        out[tg * 2] = s1;
        out[tg * 2 + 1] = s2;
    }
}

// out[group, 0] = sum(w (f - mean)^2), out[group, 1] = sum(w (m - f)^2)
kernel void mse_residual_sums(device const float* moving [[buffer(0)]],
                              device const float* fixed [[buffer(1)]],
                              device const float* mask [[buffer(2)]],
                              device const float* mean [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant int& nvox [[buffer(5)]],
                              constant int& groups [[buffer(6)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lid [[thread_position_in_threadgroup]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[GROUP / 32];
    long row = tg / groups;
    long begin = row * nvox + (long)(tg % groups) * CHUNK;
    long end = min(row * nvox + nvox, begin + CHUNK);
    float mu = mean[row];
    float s1 = 0.0f, s2 = 0.0f;
    for (long i = begin + lid; i < end; i += GROUP) {
        float w = mask[i], f = fixed[i];
        float c = f - mu;
        float r = moving[i] - f;
        s1 += (c * c) * w;
        s2 += (r * r) * w;
    }
    s1 = group_sum(s1, scratch, lid, simd_lane, simd_id);
    s2 = group_sum(s2, scratch, lid, simd_lane, simd_id);
    if (lid == 0) {
        out[tg * 2] = s1;
        out[tg * 2 + 1] = s2;
    }
}

// g = (((m - f) * w) * lam) / nvox and h = (lam * w) / nvox, as in the torch
// code, with a correctly rounded division.
kernel void mse_grad_hess(device const float* moving [[buffer(0)]],
                          device const float* fixed [[buffer(1)]],
                          device const float* mask [[buffer(2)]],
                          device const float* lam [[buffer(3)]],
                          device const float* total [[buffer(4)]],
                          device float* grad [[buffer(5)]],
                          device float* hess [[buffer(6)]],
                          constant int& nvox [[buffer(7)]],
                          constant int& want_grad [[buffer(8)]],
                          constant int& want_hess [[buffer(9)]],
                          uint i [[thread_position_in_grid]]) {
    long row = (long)i / nvox;
    float w = mask[i];
    float l = lam[row];
    float n = total[row];
    if (want_grad) {
        grad[i] = precise::divide(((moving[i] - fixed[i]) * w) * l, n);
    }
    if (want_hess) {
        hess[i] = precise::divide(l * w, n);
    }
}
'''

# Off by default: the sums are added in another order than torch's, which
# changes the last bits of the loss and the precision. In a 1 mm run that
# changed the optimiser's path (46 instead of 42 large solves) and moved the
# result a little further from the CPU one, which hid the 1.3 s saved in the
# loss itself. Tests switch it on.
ENABLED = False

_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def _groups(nvox: int) -> int:
    return (nvox + CHUNK - 1) // CHUNK


def can_use(moving: torch.Tensor, fixed: torch.Tensor,
            mask: torch.Tensor | None) -> bool:
    """Contiguous float32 mps images and a mask of the same shape."""
    if not ENABLED or mask is None:
        return False
    tensors = (moving, fixed, mask)
    if not all(torch.is_tensor(t) and t.device.type == 'mps'
               and t.dtype == torch.float32 and t.is_contiguous()
               and t.storage_offset() == 0 for t in tensors):
        return False
    if moving.shape != fixed.shape or mask.shape != fixed.shape:
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    return fixed.numel() > 0


def moments(fixed: torch.Tensor, mask: torch.Tensor, rows: int,
            nvox: int) -> torch.Tensor:
    """(rows, 2): sum(w f) and sum(w f f) per row."""
    groups = _groups(nvox)
    out = torch.empty(rows * groups * 2, dtype=torch.float32, device=fixed.device)
    _get_library().mse_moments(fixed, mask, out, nvox, groups,
                               threads=rows * groups * GROUP, group_size=GROUP)
    return out.reshape(rows, groups, 2).sum(1)


def residual_sums(moving: torch.Tensor, fixed: torch.Tensor,
                  mask: torch.Tensor, mean: torch.Tensor, rows: int,
                  nvox: int) -> torch.Tensor:
    """(rows, 2): sum(w (f - mean)^2) and sum(w (m - f)^2) per row.
    `mean` is (rows,) float32."""
    groups = _groups(nvox)
    out = torch.empty(rows * groups * 2, dtype=torch.float32, device=fixed.device)
    _get_library().mse_residual_sums(moving, fixed, mask, mean.contiguous(), out,
                                     nvox, groups,
                                     threads=rows * groups * GROUP, group_size=GROUP)
    return out.reshape(rows, groups, 2).sum(1)


def grad_hess(moving: torch.Tensor, fixed: torch.Tensor, mask: torch.Tensor,
              lam: torch.Tensor, total: torch.Tensor, nvox: int,
              want_grad: bool,
              want_hess: bool,
              ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Gradient (m - f) w lam / total and Hessian lam w / total, each with the
    shape of the images (None when not wanted). `lam` and `total` are
    (rows,) float32."""
    dummy = torch.empty(1, dtype=torch.float32, device=fixed.device)
    grad = torch.empty_like(fixed) if want_grad else dummy
    hess = torch.empty_like(fixed) if want_hess else dummy
    _get_library().mse_grad_hess(moving, fixed, mask, lam.contiguous(),
                                 total.contiguous(), grad, hess, nvox,
                                 int(want_grad), int(want_hess),
                                 threads=fixed.numel())
    return (grad if want_grad else None), (hess if want_hess else None)
