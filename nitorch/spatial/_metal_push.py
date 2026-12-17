"""Linear push with the zero boundary (splat of an image onto a grid of
voxel coordinates) on the Apple GPU, with one hand-written Metal kernel.

The result matches nitorch's grid_push(input, grid, shape, interpolation=1,
bound='zero', extrapolate=True) up to float32 rounding. Each input point
adds its value times 8 linear weights to the output voxels around its
coordinate. Output voxels outside the output field of view are dropped,
which is the zero boundary.

Two kernels exist. The default one is deterministic: it adds fixed-point
integers, and integer addition does not depend on the order of the additions,
so two calls with the same input give the same bits. The other one adds floats
with atomics, which is a little faster, but the order of the additions changes
from call to call, so the last bits of the result change from call to call.
Set DETERMINISTIC to False to use the float one.

Accuracy of the deterministic kernel: every contribution is rounded to a step
of about 2^-28 times the largest absolute value of its channel, so the error
of an output voxel is at most about that step times the square root of the
number of contributions. Relative to the channel's peak this is as good as
float32. A voxel that is more than about 1e5 times smaller than the peak of
its channel can be off by more than float32 rounding (for example 0.2% for
a channel with one value of 1e4 and all others 1e-2); the float kernel does
not have this limit.

A channel is NaN in the whole output if it holds a value that is not finite,
or if a grid point of its batch item has a coordinate that is not finite.
"""

from __future__ import annotations
import math
from collections.abc import Sequence
from typing import Any

import torch

# The kernel is used for at most this many channels; larger inputs fall back
# to GridPush.apply.
MAX_CHANNELS = 8

# Metal source: one thread per (batch, input point). The thread writes its
# contributions to the output with float atomics, so output voxels that
# several input points hit are summed without a race. Index conventions:
#   inp  (input batch or 1, channels, npoints), contiguous, float32
#   grid (grid batch or 1, npoints, 3), contiguous, float32, voxel coordinates
#   out  (batch, channels, out_x, out_y, out_z), contiguous, float32, zeroed
METAL_SOURCE = '''
using namespace metal;

kernel void push_linear_zero(device const float* inp [[buffer(0)]],
                             device const float* grid [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant int& npoints [[buffer(3)]],
                             constant int& channels [[buffer(4)]],
                             constant int& batch_count [[buffer(5)]],
                             constant int& input_batched [[buffer(6)]],
                             constant int& grid_batched [[buffer(7)]],
                             constant int& out_x [[buffer(8)]],
                             constant int& out_y [[buffer(9)]],
                             constant int& out_z [[buffer(10)]],
                             uint i [[thread_position_in_grid]]) {
    if ((int)i >= batch_count * npoints) return;
    int b = (int)i / npoints;
    int p = (int)i % npoints;
    int in_b = input_batched ? b : 0;
    int grid_b = grid_batched ? b : 0;

    // Per axis: node first = floor(g) gets weight 1 - w and node first + 1
    // gets weight w, where w = g - floor(g).
    device const float* g = grid + 3 * (grid_b * npoints + p);
    int first[3];
    float frac[3];
    for (int a = 0; a < 3; ++a) {
        float f = floor(g[a]);
        first[a] = (int)f;
        frac[a] = g[a] - f;
    }

    int out_size = out_x * out_y * out_z;
    for (int kx = 0; kx < 2; ++kx) {
        int x = first[0] + kx;
        if (x < 0 || x > out_x - 1) continue;
        float wx = (kx == 0) ? 1.0f - frac[0] : frac[0];
        for (int ky = 0; ky < 2; ++ky) {
            int y = first[1] + ky;
            if (y < 0 || y > out_y - 1) continue;
            float wy = (ky == 0) ? 1.0f - frac[1] : frac[1];
            for (int kz = 0; kz < 2; ++kz) {
                int z = first[2] + kz;
                if (z < 0 || z > out_z - 1) continue;
                float wz = (kz == 0) ? 1.0f - frac[2] : frac[2];
                float weight = wx * wy * wz;
                int voxel = (x * out_y + y) * out_z + z;
                for (int c = 0; c < channels; ++c) {
                    float value = inp[(in_b * channels + c) * npoints + p];
                    int index = (b * channels + c) * out_size + voxel;
                    device atomic_float* target = reinterpret_cast<device atomic_float*>(out + index);
                    atomic_fetch_add_explicit(target, value * weight, memory_order_relaxed);
                }
            }
        }
    }
}

// Deterministic version. Each (batch, channel) of the input has its own
// fixed-point scale 2^shift, with shift = 29 - e where 2^e is the smallest
// power of two above the channel's peak (its largest absolute value, from
// the infinity norm). A contribution has |value * weight| <= peak, so it becomes
// an integer q with |q| < 2^29. Every voxel keeps a 64-bit integer in two
// 32-bit words (lo, hi), and a contribution is added like this:
//   lo gets q with a 32-bit atomic add. If that add wraps around, one is
//   carried into hi (a borrow subtracts one).
//   hi gets the high word of q plus the carry, and is only touched when that
//   is not zero.
// The 64-bit total of all the q is the same in whatever order the additions
// happen: integer addition is exact, and the number of wrap-arounds is fixed
// by the total. lo starts at 2^31 so that a running sum near zero, positive
// or negative, stays inside one 32-bit word and the second atomic is rare.
// push_finalize takes the 2^31 off and scales back to float. A channel whose
// peak is not finite, or whose batch item has a grid point with a
// non-finite coordinate, is written as NaN.
//   lo, hi (batch, channel, out_x, out_y, out_z), contiguous, int32,
//          lo filled with -2^31 (the bits of 2^31), hi zeroed
//   peak   (input batch or 1) * channels, float32
//   bad    batch * channels, int32, zeroed; set to 1 by a non-finite grid point
int fixed_shift(float peak) {
    int e;
    frexp(peak, e);
    return min(29 - e, 126);
}

kernel void push_linear_zero_fixed(device const float* inp [[buffer(0)]],
                                   device const float* grid [[buffer(1)]],
                                   device atomic_uint* lo [[buffer(2)]],
                                   device atomic_uint* hi [[buffer(3)]],
                                   device const float* peak [[buffer(4)]],
                                   constant int& npoints [[buffer(5)]],
                                   constant int& channels [[buffer(6)]],
                                   constant int& batch_count [[buffer(7)]],
                                   constant int& input_batched [[buffer(8)]],
                                   constant int& grid_batched [[buffer(9)]],
                                   constant int& out_x [[buffer(10)]],
                                   constant int& out_y [[buffer(11)]],
                                   constant int& out_z [[buffer(12)]],
                                   device uint* bad [[buffer(13)]],
                                   constant int& in_batch_stride [[buffer(14)]],
                                   constant int& in_channel_stride [[buffer(15)]],
                                   constant int& in_point_stride [[buffer(16)]],
                                   uint i [[thread_position_in_grid]]) {
    int b = (int)i / npoints;
    int p = (int)i % npoints;
    int in_b = input_batched ? b : 0;
    int grid_b = grid_batched ? b : 0;

    // A grid point with a non-finite coordinate marks the channels of its
    // batch item; push_finalize makes them NaN. Every thread that finds one
    // stores the same value, so the race is harmless.
    device const float* point = grid + 3 * (grid_b * npoints + p);
    if (!isfinite(point[0]) || !isfinite(point[1]) || !isfinite(point[2])) {
        for (int c = 0; c < channels; ++c) {
            bad[b * channels + c] = 1u;
        }
        return;
    }

    float scale[8];
    for (int c = 0; c < channels; ++c) {
        float channel_peak = peak[in_b * channels + c];
        // A channel with a non-finite peak adds nothing; push_finalize makes
        // it NaN.
        scale[c] = isfinite(channel_peak) ? ldexp(1.0f, fixed_shift(channel_peak)) : 0.0f;
    }

    device const float* g = grid + 3 * (grid_b * npoints + p);
    int first[3];
    float frac[3];
    for (int a = 0; a < 3; ++a) {
        float f = floor(g[a]);
        first[a] = (int)f;
        frac[a] = g[a] - f;
    }

    int out_size = out_x * out_y * out_z;
    for (int kx = 0; kx < 2; ++kx) {
        int x = first[0] + kx;
        if (x < 0 || x > out_x - 1) continue;
        float wx = (kx == 0) ? 1.0f - frac[0] : frac[0];
        for (int ky = 0; ky < 2; ++ky) {
            int y = first[1] + ky;
            if (y < 0 || y > out_y - 1) continue;
            float wy = (ky == 0) ? 1.0f - frac[1] : frac[1];
            for (int kz = 0; kz < 2; ++kz) {
                int z = first[2] + kz;
                if (z < 0 || z > out_z - 1) continue;
                float wz = (kz == 0) ? 1.0f - frac[2] : frac[2];
                float weight = wx * wy * wz;
                int voxel = (x * out_y + y) * out_z + z;
                for (int c = 0; c < channels; ++c) {
                    float value = inp[in_b * in_batch_stride + c * in_channel_stride + p * in_point_stride];
                    int q = (int)rint(value * weight * scale[c]);
                    if (q == 0) continue;
                    int index = (b * channels + c) * out_size + voxel;
                    uint q_low = (uint)q;
                    uint q_high = (q < 0) ? 0xFFFFFFFFu : 0u;
                    uint before = atomic_fetch_add_explicit(lo + index, q_low, memory_order_relaxed);
                    uint carry = (before + q_low < before) ? 1u : 0u;
                    uint add_high = q_high + carry;
                    if (add_high != 0u) {
                        atomic_fetch_add_explicit(hi + index, add_high, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

// One thread per output element: turns the (hi, lo) integer pair back into a
// float.
kernel void push_finalize(device const uint* lo [[buffer(0)]],
                          device const uint* hi [[buffer(1)]],
                          device const float* peak [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant int& channels [[buffer(4)]],
                          constant int& input_batched [[buffer(5)]],
                          constant int& out_size [[buffer(6)]],
                          device const uint* bad [[buffer(7)]],
                          uint i [[thread_position_in_grid]]) {
    int batch_channel = (int)i / out_size;
    int peak_index = input_batched ? batch_channel : batch_channel % channels;
    float channel_peak = peak[peak_index];
    if (!isfinite(channel_peak) || bad[batch_channel] != 0u) {
        out[i] = NAN;
        return;
    }
    ulong word = ((ulong)hi[i] << 32) | (ulong)lo[i];
    long total = (long)word - 2147483648L;
    out[i] = (float)total * ldexp(1.0f, -fixed_shift(channel_peak));
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the GridPush.apply fallback).
ENABLED = hasattr(getattr(torch, 'mps', None), 'compile_shader')

# True: the fixed-point kernel, same bits in every call. False: the float
# atomics kernel, a little faster but the last bits change from call to call.
DETERMINISTIC = True

# Compiled on the first call of push_linear_zero, then kept here.
_library = None


def _get_library() -> Any:
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(input: torch.Tensor, grid: torch.Tensor,
            shape: Sequence[int]) -> bool:
    """Return True when push_linear_zero gives the same answer as grid_push.

    input and grid are the tensors after the batch and channel reshaping of
    grid_push: input (B, C, X, Y, Z) and grid (Bg, X, Y, Z, 3). Both must be
    float32 on mps and need no gradient. Batch sizes must be 1 or equal, and
    the spatial sizes of input and grid must match.
    """
    if not ENABLED:
        return False
    if input.device.type != 'mps' or grid.device.type != 'mps':
        return False
    if input.dtype != torch.float32 or grid.dtype != torch.float32:
        return False
    if torch.is_grad_enabled() and (input.requires_grad or grid.requires_grad):
        return False
    if input.dim() != 5 or grid.dim() != 5 or grid.shape[-1] != 3:
        return False
    if tuple(grid.shape[1:-1]) != tuple(input.shape[2:]):
        return False
    if len(shape) != 3:
        return False
    if input.shape[1] > MAX_CHANNELS:
        return False
    batch_count = max(input.shape[0], grid.shape[0])
    if input.shape[0] not in (1, batch_count) or grid.shape[0] not in (1, batch_count):
        return False
    return True


def _input_layout(input: torch.Tensor) -> tuple[int, int, int] | None:
    """(batch, channel, point) strides, in elements, of an input (B, C, X, Y, Z)
    whose three spatial axes form one run of equal point strides, such as a
    channels-last field seen channels first; None otherwise. The kernel then
    reads such a view without a copy (the copy was 4-6 ms per call on a
    176x256x256 grid)."""
    batch, channels, size_x, size_y, size_z = input.shape
    stride_b, stride_c, stride_x, stride_y, stride_z = input.stride()
    if min(size_x, size_y, size_z) < 2:
        return (channels * size_x * size_y * size_z, size_x * size_y * size_z, 1) \
            if input.is_contiguous() else None
    if stride_y != size_z * stride_z or stride_x != size_y * stride_y:
        return None
    return stride_b, stride_c, stride_z


def push_linear_zero(input: torch.Tensor, grid: torch.Tensor,
                     shape: Sequence[int]) -> torch.Tensor:
    """Splat a batch of 3D images onto a grid of voxel coordinates on mps.

    input: float32 on mps, shape (B, C, X, Y, Z), with C at most MAX_CHANNELS.
    grid: float32 on mps, shape (Bg, X, Y, Z, 3), voxel coordinates into
        `shape`. A batch of 1 is shared by all B inputs.
    shape: the three output sizes (Ox, Oy, Oz), each at least 2.
    Returns float32 on mps with shape (max(B, Bg), C, Ox, Oy, Oz).
    """
    grid = grid.contiguous()
    layout = _input_layout(input) if DETERMINISTIC else None
    if layout is None:
        input = input.contiguous()
        layout = _input_layout(input)
    assert layout is not None, 'a contiguous input always has a layout'
    batch_count = max(input.shape[0], grid.shape[0])
    channels = input.shape[1]
    npoints = math.prod(input.shape[2:])
    out_x, out_y, out_z = (int(size) for size in shape)

    # The sizes go in as plain Python ints: building a tensor from Python
    # numbers on mps would make the host wait for all queued GPU work.
    library = _get_library()
    if not DETERMINISTIC:
        # torch.zeros starts the output at zero; the kernel only adds to it.
        out = torch.zeros((batch_count, channels, out_x, out_y, out_z),
                          dtype=torch.float32, device='mps')
        library.push_linear_zero(input, grid, out, npoints, channels, batch_count,
                                 int(input.shape[0] > 1), int(grid.shape[0] > 1),
                                 out_x, out_y, out_z,
                                 threads=batch_count * npoints)
        return out

    # Largest absolute value of each (input batch, channel), for the scale.
    # The infinity norm keeps NaN and inf, which make the channel NaN.
    # (batch, point, channel): a view for a channels-last field, so no copy
    points_last = input.movedim(1, -1).reshape(input.shape[0], npoints, channels)
    peak = torch.linalg.vector_norm(points_last, ord=float('inf'),
                                    dim=1).reshape(-1).contiguous()
    # Two separate tensors: a view of one tensor would pass the whole buffer
    # to the kernel without the offset.
    # The low words start at 2^31 (the int32 bit pattern of -2^31).
    low_words = torch.full((batch_count, channels, out_x, out_y, out_z), -(2 ** 31),
                           dtype=torch.int32, device='mps')
    high_words = torch.zeros_like(low_words)
    bad = torch.zeros(batch_count * channels, dtype=torch.int32, device='mps')
    out_size = out_x * out_y * out_z
    library.push_linear_zero_fixed(input, grid, low_words, high_words, peak,
                                   npoints, channels, batch_count,
                                   int(input.shape[0] > 1), int(grid.shape[0] > 1),
                                   out_x, out_y, out_z, bad, *layout,
                                   threads=batch_count * npoints)
    out = torch.empty((batch_count, channels, out_x, out_y, out_z),
                      dtype=torch.float32, device='mps')
    library.push_finalize(low_words, high_words, peak, out, channels,
                          int(input.shape[0] > 1), out_size, bad,
                          threads=batch_count * channels * out_size)
    return out
