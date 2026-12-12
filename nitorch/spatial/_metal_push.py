"""Linear push with the zero boundary (splat of an image onto a grid of
voxel coordinates) on the Apple GPU, with one hand-written Metal kernel.

The result matches nitorch's grid_push(input, grid, shape, interpolation=1,
bound='zero', extrapolate=True) up to float32 rounding. Each input point
adds its value times 8 linear weights to the output voxels around its
coordinate. Output voxels outside the output field of view are dropped,
which is the zero boundary.
"""
import math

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
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the GridPush.apply fallback).
ENABLED = True

# Compiled on the first call of push_linear_zero, then kept here.
_library = None


def _get_library():
    """Compile the Metal shader on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use(input: torch.Tensor, grid: torch.Tensor, shape) -> bool:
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


def push_linear_zero(input: torch.Tensor, grid: torch.Tensor, shape) -> torch.Tensor:
    """Splat a batch of 3D images onto a grid of voxel coordinates on mps.

    input: float32 on mps, shape (B, C, X, Y, Z), with C at most MAX_CHANNELS.
    grid: float32 on mps, shape (Bg, X, Y, Z, 3), voxel coordinates into
        `shape`. A batch of 1 is shared by all B inputs.
    shape: the three output sizes (Ox, Oy, Oz), each at least 2.
    Returns float32 on mps with shape (max(B, Bg), C, Ox, Oy, Oz).
    """
    input = input.contiguous()
    grid = grid.contiguous()
    batch_count = max(input.shape[0], grid.shape[0])
    channels = input.shape[1]
    npoints = math.prod(input.shape[2:])
    out_x, out_y, out_z = (int(size) for size in shape)

    # The sizes go in as plain Python ints: building a tensor from Python
    # numbers on mps would make the host wait for all queued GPU work.
    # torch.zeros starts the output at zero; the kernel only adds to it.
    out = torch.zeros((batch_count, channels, out_x, out_y, out_z),
                      dtype=torch.float32, device='mps')
    _get_library().push_linear_zero(input, grid, out, npoints, channels, batch_count,
                                    int(input.shape[0] > 1), int(grid.shape[0] > 1),
                                    out_x, out_y, out_z,
                                    threads=batch_count * npoints)
    return out
