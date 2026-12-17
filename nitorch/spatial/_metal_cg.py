"""Conjugate gradients for the grid solver on the Apple GPU, with three
hand-written Metal kernels instead of one pass per operation.

It is `nitorch.core.optim.cg` for one case: float32 on mps, the forward
operator is the fused stencil kernel (`_metal_stencil`), the preconditioner
is the per-voxel 3x3 positive-definite solve (`sym_solve(fallback=True)`),
tolerance 0.
Per solve the kernels do:

  start             r = b - (factor L x + H x), z = M^-1 r, p = z, r.z
  update_residual   r -= alpha Ap, z = M^-1 r, r.z
  update_direction  x += alpha p, p = z + beta p   (x takes the old p)

The inner products are summed per threadgroup in the kernel, and the
partial sums are added by torch.sum. alpha and beta stay 0-dim mps tensors
and go to the kernels as buffers: reading them would make the host wait for
the GPU. The sums are taken in another order than in `cg`, so the result
differs from `cg` by float32 rounding.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING, Any

import torch

from nitorch.core.optim import mps_dot
from nitorch.spatial import _metal_stencil

if TYPE_CHECKING:
    from nitorch.spatial._solvers import _PeriodicStencil

GROUP_SIZE = 256      # threads per threadgroup; the reduction needs a power of 2
MIN_DENOMINATOR = 1e-12   # as in optim.cg

# stencil_run, locate_run and wrap come from the stencil source
METAL_SOURCE = _metal_stencil.METAL_SOURCE + '''
// z = M^-1 r for the block m = [a00, a11, a22, a01, a02, a12]. A block with
// det <= 0 divides by the diagonal (sym_solve(fallback=True), see
// _metal_sym_solve.py).
inline float3 solve_pd(device const float* m, float3 v) {
    float a00 = m[0], a11 = m[1], a22 = m[2];
    float a01 = m[3], a02 = m[4], a12 = m[5];
    float det = a00 * a11 * a22 + 2.0f * a01 * a02 * a12
              - (a00 * a12 * a12 + a22 * a01 * a01 + a11 * a02 * a02);
    if (det <= 0.0f) {
        return float3(v.x / a00, v.y / a11, v.z / a22);
    }
    float r0 = (a11 * a22 - a12 * a12) * v.x + (a02 * a12 - a22 * a01) * v.y + (a01 * a12 - a11 * a02) * v.z;
    float r1 = (a02 * a12 - a22 * a01) * v.x + (a00 * a22 - a02 * a02) * v.y + (a01 * a02 - a00 * a12) * v.z;
    float r2 = (a01 * a12 - a11 * a02) * v.x + (a01 * a02 - a00 * a12) * v.y + (a00 * a11 - a01 * a01) * v.z;
    return float3(r0 / det, r1 / det, r2 / det);
}

// Add the 256 values of one threadgroup and store the sum in partial[group].
inline void store_group_sum(threadgroup float* scratch, float value, uint t,
                            uint group, device float* partial) {
    scratch[t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) scratch[t] += scratch[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) partial[group] = scratch[0];
}

kernel void cg_start(
        device const float* x [[buffer(0)]],
        constant float* w [[buffer(1)]],
        device const float* h [[buffer(2)]],      // (count, 6) forward Hessian
        device const float* hs [[buffer(3)]],     // (count, 6) preconditioner blocks
        device const float* b [[buffer(4)]],
        device float* r [[buffer(5)]],
        device float* p [[buffer(6)]],
        device float* partial [[buffer(7)]],      // one sum per threadgroup
        constant float& factor [[buffer(8)]],
        constant int& nx [[buffer(9)]],
        constant int& ny [[buffer(10)]],
        constant int& nz [[buffer(11)]],
        constant int& threads_used [[buffer(12)]],  // see run_thread_count
        constant int& by [[buffer(13)]],            // see block_rows
        uint t_grid [[thread_position_in_grid]],
        uint t [[thread_position_in_threadgroup]],
        uint group [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[256];
    float product = 0.0f;
    if ((int)t_grid < threads_used) {
        int bi, ix, iy, iz0;
        locate_run((int)t_grid, nx, ny, nz, by, bi, ix, iy, iz0);
        int voxels = nx * ny * nz;
        float y[3 * RUN_LENGTH];
        stencil_run(x + 3 * bi * voxels, w, nx, ny, nz, ix, iy, iz0, y);
        for (int k = 0; k < RUN_LENGTH; ++k) {
            int iz = iz0 + k;
            if (iz >= nz) break;
            int i = bi * voxels + (ix * ny + iy) * nz + iz;
            device const float* hv = h + 6 * i;
            float x0 = x[3 * i], x1 = x[3 * i + 1], x2 = x[3 * i + 2];
            float3 ax = float3(
                factor * y[3 * k] + (hv[0] * x0 + hv[3] * x1 + hv[4] * x2),
                factor * y[3 * k + 1] + (hv[3] * x0 + hv[1] * x1 + hv[5] * x2),
                factor * y[3 * k + 2] + (hv[4] * x0 + hv[5] * x1 + hv[2] * x2));
            float3 res = float3(b[3 * i], b[3 * i + 1], b[3 * i + 2]) - ax;
            float3 z = solve_pd(hs + 6 * i, res);
            r[3 * i] = res.x;  r[3 * i + 1] = res.y;  r[3 * i + 2] = res.z;
            p[3 * i] = z.x;    p[3 * i + 1] = z.y;    p[3 * i + 2] = z.z;
            product += res.x * z.x + res.y * z.y + res.z * z.z;
        }
    }
    store_group_sum(scratch, product, t, group, partial);
}

kernel void cg_update_residual(
        device float* r [[buffer(0)]],
        device const float* ap [[buffer(1)]],
        device const float* alpha [[buffer(2)]],  // 0-dim tensor
        device const float* hs [[buffer(3)]],
        device float* z [[buffer(4)]],
        device float* partial [[buffer(5)]],
        constant int& count [[buffer(6)]],
        uint i [[thread_position_in_grid]],
        uint t [[thread_position_in_threadgroup]],
        uint group [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[256];
    float product = 0.0f;
    if ((int)i < count) {
        float a = alpha[0];
        float3 res = float3(r[3 * i] - a * ap[3 * i],
                            r[3 * i + 1] - a * ap[3 * i + 1],
                            r[3 * i + 2] - a * ap[3 * i + 2]);
        float3 zv = solve_pd(hs + 6 * i, res);
        r[3 * i] = res.x;  r[3 * i + 1] = res.y;  r[3 * i + 2] = res.z;
        z[3 * i] = zv.x;   z[3 * i + 1] = zv.y;   z[3 * i + 2] = zv.z;
        product = res.x * zv.x + res.y * zv.y + res.z * zv.z;
    }
    store_group_sum(scratch, product, t, group, partial);
}

kernel void cg_update_direction(
        device float* x [[buffer(0)]],
        device float* p [[buffer(1)]],
        device const float* z [[buffer(2)]],
        device const float* alpha [[buffer(3)]],  // 0-dim tensors
        device const float* beta [[buffer(4)]],
        constant int& count [[buffer(5)]],
        uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    float a = alpha[0];
    float c = beta[0];
    for (int k = 0; k < 3; ++k) {
        float old_p = p[3 * i + k];
        x[3 * i + k] += a * old_p;
        p[3 * i + k] = z[3 * i + k] + c * old_p;
    }
}
'''

# Set to False to switch the fused cg off (tests do this to compare against
# the unfused mps path).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# Compiled on the first call of a kernel, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(stencil: '_PeriodicStencil', hessian: torch.Tensor,
            precond_blocks: torch.Tensor, factor: float | torch.Tensor,
            b: torch.Tensor, x: torch.Tensor | None, max_iter: int) -> bool:
    """True where `cg_fused` gives the answer of `cg` (tolerance 0, not
    verbose): the fused forward kernel accepts (stencil, hessian, b, factor),
    `precond_blocks` is a float32 mps tensor of shape b.shape[:-1] + (6,),
    the start `x` is None or a float32 mps tensor of b's shape, no gradients,
    and max_iter >= 1."""
    if not ENABLED or max_iter < 1:
        return False
    if not _metal_stencil.can_use_fused(stencil, hessian, b, factor):
        return False
    if precond_blocks.device.type != 'mps' or precond_blocks.dtype != torch.float32:
        return False
    if precond_blocks.shape != b.shape[:-1] + (6,):
        return False
    if torch.is_grad_enabled() and precond_blocks.requires_grad:
        return False
    if x is not None:
        if x.shape != b.shape or x.dtype != torch.float32 or x.device.type != 'mps':
            return False
        if torch.is_grad_enabled() and x.requires_grad:
            return False
    return True


def _launch_size(count: int) -> tuple[int, int]:
    """(threads, groups) for `count` voxels: whole threadgroups, so that
    every thread reaches the barriers of the reduction."""
    groups = math.ceil(count / GROUP_SIZE)
    return groups * GROUP_SIZE, groups


def _total(partial: torch.Tensor) -> torch.Tensor:
    """The sum of the per-threadgroup sums, a 0-dim tensor."""
    return partial.sum()


def start(stencil: '_PeriodicStencil', hessian: torch.Tensor,
          precond_blocks: torch.Tensor, factor: float, b: torch.Tensor,
          x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """r = b - (factor L x + H x), p = M^-1 r, and the sum of r*p, in one
    kernel. b and x are not modified. Returns (r, p, rz): two new tensors of
    b's shape and a 0-dim tensor."""
    nx, ny, nz = b.shape[-4:-1]
    field = x.reshape((-1, nx, ny, nz, 3)).contiguous()
    rhs = b.reshape((-1, nx, ny, nz, 3)).contiguous()
    forward_matrix = hessian.reshape((-1, nx, ny, nz, 6)).contiguous()
    blocks = precond_blocks.reshape((-1, nx, ny, nz, 6)).contiguous()
    count = math.prod(field.shape[:-1])
    threads_used = _metal_stencil.run_thread_count(count, nz)
    threads, groups = _launch_size(threads_used)
    r = torch.empty_like(rhs)
    p = torch.empty_like(rhs)
    partial = torch.empty(groups, dtype=torch.float32, device='mps')
    _get_library().cg_start(
        field, _metal_stencil._packed_weights(stencil), forward_matrix, blocks,
        rhs, r, p, partial, float(factor), nx, ny, nz, threads_used,
        _metal_stencil.block_rows(ny),
        threads=threads, group_size=GROUP_SIZE)
    return r.reshape(b.shape), p.reshape(b.shape), _total(partial)


def update_residual(r: torch.Tensor, ap: torch.Tensor, alpha: torch.Tensor,
                    precond_blocks: torch.Tensor,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """r -= alpha * ap IN PLACE (r contiguous), z = M^-1 r, and the sum of
    r*z, in one kernel. alpha is a 0-dim float32 mps tensor. Returns
    (z, rz): a new tensor of r's shape and a 0-dim tensor."""
    count = r.numel() // 3
    threads, groups = _launch_size(count)
    z = torch.empty_like(r)
    partial = torch.empty(groups, dtype=torch.float32, device='mps')
    _get_library().cg_update_residual(
        r, ap.contiguous(), alpha, precond_blocks.contiguous(), z, partial,
        count, threads=threads, group_size=GROUP_SIZE)
    return z, _total(partial)


def update_direction(x: torch.Tensor, p: torch.Tensor, z: torch.Tensor,
                     alpha: torch.Tensor, beta: torch.Tensor) -> None:
    """x += alpha * p, then p = z + beta * p, both IN PLACE (x and p
    contiguous), where x takes the old p. alpha and beta are 0-dim float32
    mps tensors."""
    count = x.numel() // 3
    _get_library().cg_update_direction(x, p, z, alpha, beta, count,
                                       threads=count)


def cg_fused(stencil: '_PeriodicStencil', hessian: torch.Tensor,
             precond_blocks: torch.Tensor, factor: float, b: torch.Tensor,
             x: torch.Tensor | None, max_iter: int) -> torch.Tensor:
    """Solve (factor L + H) x = b by preconditioned conjugate gradients, as
    `optim.cg` does with tolerance 0, for what `can_use` accepts. x (if
    given) is updated in place and returned, but a start x that is not
    contiguous (as the prolonged x of the multigrid solver is) is left
    alone and a new contiguous tensor is returned; b is not modified."""
    # zeros_like would copy b's strides; the kernels need a contiguous x
    solution = (torch.zeros(b.shape, dtype=b.dtype, device=b.device)
                if x is None else x.contiguous())
    r, p, rz = start(stencil, hessian, precond_blocks, factor, b, solution)
    for n_iter in range(1, max_iter + 1):
        ap = _metal_stencil.apply_plus_symmatvec(stencil, hessian, p, factor)
        p_ap = mps_dot(p, ap)
        alpha = p_ap.clamp_min(MIN_DENOMINATOR).reciprocal_().mul_(rz)
        if n_iter == max_iter:
            # r, z, beta and p are never used again
            solution.addcmul_(p, alpha)
            return solution
        z, rz_new = update_residual(r, ap, alpha, precond_blocks)
        beta = rz_new / rz.clamp_min(MIN_DENOMINATOR)
        update_direction(solution, p, z, alpha, beta)
        rz = rz_new
    raise AssertionError('max_iter is at least 1, so the loop returns')
