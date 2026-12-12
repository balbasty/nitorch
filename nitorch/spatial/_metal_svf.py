"""One scaling-and-squaring step of the SVF backward pass (`exp_backward`)
on the Apple GPU, fused into one hand-written Metal kernel.

Per voxel p, with v the (scaled) velocity, g the gradient, H the Hessian
(stored [h00, h11, h22, h01, h02, h12]) and J = Id + dv/dx by central
differences (periodic), the torch loop of `exp_backward` computes
    q        = p + v(p)                       (wrapped, dft boundary)
    g'(p)    = |det J| J^T g(q) + g(p)
    H'(p)    = |det J| J^T H(q) J + H(p)
    v'(p)    = v(p) + v(q)
with linear interpolation at q. The torch loop needs about 20 GPU jobs
and layout copies per step (61x73x61: about 7 ms); this kernel reads the
channels-last fields directly, one thread per voxel.
"""
import math

import torch

METAL_SOURCE = '''
using namespace metal;

inline int wrap(int t, int n) {
    int r = t % n;
    return r < 0 ? r + n : r;
}

kernel void svf_backward_step(device const float* vel [[buffer(0)]],    // (batch, nx, ny, nz, 3)
                              device const float* grad [[buffer(1)]],   // (batch, nx, ny, nz, 3)
                              device const float* hess [[buffer(2)]],   // (batch, nx, ny, nz, 6)
                              device float* vel_out [[buffer(3)]],
                              device float* grad_out [[buffer(4)]],
                              device float* hess_out [[buffer(5)]],
                              constant int& nx [[buffer(6)]],
                              constant int& ny [[buffer(7)]],
                              constant int& nz [[buffer(8)]],
                              constant int& count [[buffer(9)]],   // batch * nx * ny * nz
                              constant int& has_hess [[buffer(10)]],
                              uint i [[thread_position_in_grid]]) {
    if ((int)i >= count) return;
    int n[3] = {nx, ny, nz};
    int voxels = nx * ny * nz;
    int b = (int)i / voxels;
    int r = (int)i % voxels;
    int p[3] = {r / (ny * nz), (r / nz) % ny, r % nz};
    int base = b * voxels;

    // Jacobian of Id + v by central differences: jac[c][d] = d v_c / d x_d + delta
    float jac[3][3];
    for (int d = 0; d < 3; ++d) {
        int up[3] = {p[0], p[1], p[2]};
        int down[3] = {p[0], p[1], p[2]};
        up[d] = wrap(p[d] + 1, n[d]);
        down[d] = wrap(p[d] - 1, n[d]);
        int iu = base + (up[0] * ny + up[1]) * nz + up[2];
        int id = base + (down[0] * ny + down[1]) * nz + down[2];
        for (int c = 0; c < 3; ++c) {
            jac[c][d] = (vel[3 * iu + c] - vel[3 * id + c]) * 0.5f + (c == d ? 1.0f : 0.0f);
        }
    }
    float det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
              - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
              + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    det = fabs(det);

    // Linear interpolation at q = p + v(p), wrapped into [0, n)
    float v[3] = {vel[3 * i], vel[3 * i + 1], vel[3 * i + 2]};
    int lo[3];
    int hi[3];
    float frac[3];
    for (int d = 0; d < 3; ++d) {
        float x = (float)p[d] + v[d];
        float size = (float)n[d];
        x = x - size * floor(x / size);
        float f = floor(x);
        frac[d] = x - f;
        lo[d] = wrap((int)f, n[d]);
        hi[d] = wrap(lo[d] + 1, n[d]);
    }
    float gq[3] = {0.0f, 0.0f, 0.0f};
    float hq[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vq[3] = {0.0f, 0.0f, 0.0f};
    for (int corner = 0; corner < 8; ++corner) {
        int cx = (corner >> 2) & 1;
        int cy = (corner >> 1) & 1;
        int cz = corner & 1;
        float weight = (cx ? frac[0] : 1.0f - frac[0])
                     * (cy ? frac[1] : 1.0f - frac[1])
                     * (cz ? frac[2] : 1.0f - frac[2]);
        int j = base + ((cx ? hi[0] : lo[0]) * ny + (cy ? hi[1] : lo[1])) * nz + (cz ? hi[2] : lo[2]);
        for (int c = 0; c < 3; ++c) {
            gq[c] += weight * grad[3 * j + c];
            vq[c] += weight * vel[3 * j + c];
        }
        if (has_hess != 0) {
            for (int c = 0; c < 6; ++c) {
                hq[c] += weight * hess[6 * j + c];
            }
        }
    }

    // Push forward: J^T g(q) |det J| + g(p)
    for (int a = 0; a < 3; ++a) {
        float s = jac[0][a] * gq[0] + jac[1][a] * gq[1] + jac[2][a] * gq[2];
        grad_out[3 * i + a] = s * det + grad[3 * i + a];
        vel_out[3 * i + a] = v[a] + vq[a];
    }
    if (has_hess != 0) {
        float h[3][3] = {{hq[0], hq[3], hq[4]},
                         {hq[3], hq[1], hq[5]},
                         {hq[4], hq[5], hq[2]}};
        // out[a][b] = sum_kl J[k][a] H[k][l] J[l][b]
        float hj[3][3];
        for (int k = 0; k < 3; ++k) {
            for (int bb = 0; bb < 3; ++bb) {
                hj[k][bb] = h[k][0] * jac[0][bb] + h[k][1] * jac[1][bb] + h[k][2] * jac[2][bb];
            }
        }
        int ia[6] = {0, 1, 2, 0, 0, 1};
        int ib[6] = {0, 1, 2, 1, 2, 2};
        for (int e = 0; e < 6; ++e) {
            int a = ia[e];
            int bb = ib[e];
            float s = jac[0][a] * hj[0][bb] + jac[1][a] * hj[1][bb] + jac[2][a] * hj[2][bb];
            hess_out[6 * i + e] = s * det + hess[6 * i + e];
        }
    }
}
kernel void svf_square_step(device const float* vel [[buffer(0)]],   // (batch, nx, ny, nz, 3)
                            device float* vel_out [[buffer(1)]],
                            constant int& nx [[buffer(2)]],
                            constant int& ny [[buffer(3)]],
                            constant int& nz [[buffer(4)]],
                            constant int& count [[buffer(5)]],   // batch * nx * ny * nz
                            uint i [[thread_position_in_grid]]) {
    // v'(p) = v(p) + v(p + v(p)), linear interpolation, wrapped (dft)
    if ((int)i >= count) return;
    int n[3] = {nx, ny, nz};
    int voxels = nx * ny * nz;
    int b = (int)i / voxels;
    int r = (int)i % voxels;
    int p[3] = {r / (ny * nz), (r / nz) % ny, r % nz};
    int base = b * voxels;
    float v[3] = {vel[3 * i], vel[3 * i + 1], vel[3 * i + 2]};
    int lo[3];
    int hi[3];
    float frac[3];
    for (int d = 0; d < 3; ++d) {
        float x = (float)p[d] + v[d];
        float size = (float)n[d];
        x = x - size * floor(x / size);
        float f = floor(x);
        frac[d] = x - f;
        lo[d] = wrap((int)f, n[d]);
        hi[d] = wrap(lo[d] + 1, n[d]);
    }
    float vq[3] = {0.0f, 0.0f, 0.0f};
    for (int corner = 0; corner < 8; ++corner) {
        int cx = (corner >> 2) & 1;
        int cy = (corner >> 1) & 1;
        int cz = corner & 1;
        float weight = (cx ? frac[0] : 1.0f - frac[0])
                     * (cy ? frac[1] : 1.0f - frac[1])
                     * (cz ? frac[2] : 1.0f - frac[2]);
        int j = base + ((cx ? hi[0] : lo[0]) * ny + (cy ? hi[1] : lo[1])) * nz + (cz ? hi[2] : lo[2]);
        for (int c = 0; c < 3; ++c) {
            vq[c] += weight * vel[3 * j + c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        vel_out[3 * i + c] = v[c] + vq[c];
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the torch loop).
ENABLED = True

# Compiled on the first call of backward_step, then kept here.
_library = None


def _get_library():
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(vel, grad, hess, bound, interpolation) -> bool:
    """True for 3D float32 fields on mps with the dft boundary and linear
    interpolation, gradient (and Hessian) on the velocity's lattice and
    batch, and no autograd."""
    if not ENABLED or vel.device.type != 'mps' or vel.shape[-1] != 3:
        return False
    if vel.dim() < 4 or bound != 'dft' or interpolation not in ('linear', 1):
        return False
    tensors = [vel, grad] if hess is None else [vel, grad, hess]
    for tensor in tensors:
        if tensor.dtype != torch.float32 or tensor.device.type != 'mps':
            return False
        if torch.is_grad_enabled() and tensor.requires_grad:
            return False
    if grad.shape != vel.shape:
        return False
    if hess is not None and hess.shape != vel.shape[:-1] + (6,):
        return False
    return True


def can_square(vel, bound, interpolation) -> bool:
    """True for a 3D float32 velocity on mps with the dft boundary and
    linear interpolation that needs no autograd (exp_forward's loop)."""
    if not ENABLED or vel.device.type != 'mps' or vel.dtype != torch.float32:
        return False
    if vel.dim() < 4 or vel.shape[-1] != 3:
        return False
    if bound != 'dft' or interpolation not in ('linear', 1):
        return False
    return not (torch.is_grad_enabled() and vel.requires_grad)


def square_step(vel):
    """One squaring step v + v(Id + v); returns a new tensor of vel's shape,
    vel is not modified."""
    nx, ny, nz = vel.shape[-4:-1]
    count = math.prod(vel.shape[:-1])
    vel = vel.contiguous()
    vel_out = torch.empty_like(vel)
    _get_library().svf_square_step(vel, vel_out, nx, ny, nz, count,
                                   threads=count)
    return vel_out


def backward_step(vel, grad, hess):
    """One squaring step: returns new (vel, grad, hess) tensors of the input
    shapes (hess may be None); the inputs are not modified."""
    nx, ny, nz = vel.shape[-4:-1]
    count = math.prod(vel.shape[:-1])
    vel = vel.contiguous()
    grad = grad.contiguous()
    vel_out = torch.empty_like(vel)
    grad_out = torch.empty_like(grad)
    if hess is None:
        # the kernel needs a buffer, but does not touch it
        hess_in = hess_out = vel.new_empty(1)
    else:
        hess_in = hess.contiguous()
        hess_out = torch.empty_like(hess_in)
    # sizes go in as Python ints: a tensor built from Python numbers on mps
    # would make the host wait for all queued GPU work
    _get_library().svf_backward_step(vel, grad, hess_in, vel_out, grad_out,
                                     hess_out, nx, ny, nz, count,
                                     int(hess is not None), threads=count)
    return vel_out, grad_out, (None if hess is None else hess_out)
