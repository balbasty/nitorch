"""Affine grid and affine matrix-vector product on the Apple GPU (mps), with
two hand-written Metal kernels: one thread per voxel for affine_grid, and one
thread per point for affine_matvec.

The matrix is passed as a device buffer (a contiguous float32 mps tensor
with the rows 0-2 of the affine). It is never read on the host, so the
host does not wait for queued GPU work.
"""
import torch

# Metal source. Matrix layout: mat is 3 rows of 4 floats (row-major),
# mat[r, 0..2] multiply the coordinates and mat[r, 3] is the translation.
METAL_SOURCE = '''
using namespace metal;

// One thread per voxel. The voxel index (i, j, k) is decoded from the flat
// thread index with k fastest, which matches the layout of the output
// (shape_x, shape_y, shape_z, 3).
//   mat   (3, 4), contiguous, float32
//   out   (shape_x, shape_y, shape_z, 3), contiguous, float32
kernel void affine_grid_3d(device const float* mat [[buffer(0)]],
                           device float* out [[buffer(1)]],
                           constant int& shape_y [[buffer(2)]],
                           constant int& shape_z [[buffer(3)]],
                           constant int& voxel_count [[buffer(4)]],
                           uint t [[thread_position_in_grid]]) {
    if ((int)t >= voxel_count) return;
    int k = (int)t % shape_z;
    int j = ((int)t / shape_z) % shape_y;
    int i = (int)t / (shape_y * shape_z);
    float x = (float)i;
    float y = (float)j;
    float z = (float)k;
    for (int r = 0; r < 3; ++r) {
        device const float* row = mat + 4 * r;
        out[3 * (int)t + r] = row[0] * x + row[1] * y + row[2] * z + row[3];
    }
}

// One thread per point. Each point is a 3-vector, not homogeneous.
//   mat   (3, 4), contiguous, float32
//   vec   (point_count, 3), contiguous, float32
//   out   (point_count, 3), contiguous, float32
kernel void affine_matvec_3d(device const float* mat [[buffer(0)]],
                             device const float* vec [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant int& point_count [[buffer(3)]],
                             uint p [[thread_position_in_grid]]) {
    if ((int)p >= point_count) return;
    device const float* v = vec + 3 * (int)p;
    for (int r = 0; r < 3; ++r) {
        device const float* row = mat + 4 * r;
        out[3 * (int)p + r] = row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3];
    }
}
'''

# Set to False to switch the Metal path off (tests do this to compare
# against the existing code).
ENABLED = True

# Compiled on the first call, then kept here.
_library = None


def _get_library():
    """Compile the Metal shaders on first use and return the cached library."""
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(METAL_SOURCE)
    return _library


def can_use_grid(mat: torch.Tensor, shape: list, jitter) -> bool:
    """Return True when affine_grid_metal gives the same answer as affine_grid.

    mat must be float32 on mps, with shape (3, 4) or (4, 4) (no batch axis),
    and shape must have length 3. jitter must be off, and mat must not need
    a gradient while grad mode is on.
    """
    if not ENABLED:
        return False
    if mat.device.type != 'mps' or mat.dtype != torch.float32:
        return False
    if tuple(mat.shape) not in ((3, 4), (4, 4)):
        return False
    if len(shape) != 3:
        return False
    if jitter:
        return False
    if mat.requires_grad and torch.is_grad_enabled():
        return False
    return True


def affine_grid_metal(mat: torch.Tensor, shape: list) -> torch.Tensor:
    """Return the identity grid moved by an affine, on mps (float32).

    mat: float32 on mps, shape (3, 4) or (4, 4), rows 0-2 are used.
    shape: three voxel counts (shape_x, shape_y, shape_z), each an integer.
    Returns float32 on mps with shape (shape_x, shape_y, shape_z, 3), where
    out[i, j, k, r] = mat[r, 0] * i + mat[r, 1] * j + mat[r, 2] * k + mat[r, 3].
    """
    # Only the rows 0-2 are read by the kernel, and the call needs them
    # contiguous.
    matrix_rows = mat[:3, :].contiguous()
    shape_x, shape_y, shape_z = int(shape[0]), int(shape[1]), int(shape[2])
    voxel_count = shape_x * shape_y * shape_z
    # Sizes go in as plain Python ints: building a tensor from Python numbers
    # on mps would make the host wait for all queued GPU work.
    out = torch.empty((shape_x, shape_y, shape_z, 3), dtype=torch.float32, device='mps')
    _get_library().affine_grid_3d(matrix_rows, out, shape_y, shape_z, voxel_count,
                                  threads=voxel_count)
    return out


def can_use_matvec(affine: torch.Tensor, vector: torch.Tensor) -> bool:
    """Return True when affine_matvec_metal gives the same answer as affine_matvec.

    affine must be float32 on mps with shape (3, 4) after the homogeneous
    last row has been removed (so it has no batch axis and 3 input axes).
    vector must be float32 on mps with last axis of size 3, and neither may
    need a gradient while grad mode is on.
    """
    if not ENABLED:
        return False
    if affine.device.type != 'mps' or vector.device.type != 'mps':
        return False
    if affine.dtype != torch.float32 or vector.dtype != torch.float32:
        return False
    if tuple(affine.shape) != (3, 4):
        return False
    if vector.dim() < 1 or vector.shape[-1] != 3:
        return False
    if torch.is_grad_enabled() and (affine.requires_grad or vector.requires_grad):
        return False
    return True


def affine_matvec_metal(affine: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Apply a (3, 4) affine to euclidean points on mps (float32).

    affine: float32 on mps, shape (3, 4); out = affine[:, :3] @ v + affine[:, 3].
    vector: float32 on mps, shape (..., 3). It may be non-contiguous.
    Returns float32 on mps with the same shape as vector.
    """
    matrix_rows = affine.contiguous()
    vector_flat = vector.contiguous()
    # Sizes go in as plain Python ints (see affine_grid_metal).
    point_count = vector.numel() // 3
    out = torch.empty(vector.shape, dtype=torch.float32, device='mps')
    _get_library().affine_matvec_3d(matrix_rows, vector_flat, out, point_count,
                                    threads=point_count)
    return out
