"""A float64 field must keep a voxel size such as 1.3 at float64 precision."""
import torch

from nitorch.spatial import membrane_grid, regulariser_grid


def test_membrane_grid_float64_voxel_size_is_not_rounded_to_float32():
    torch.manual_seed(0)
    field = torch.randn(9, 10, 8, 3, dtype=torch.float64)
    voxel_size = [1.3, 1.2, 0.8]
    got = membrane_grid(field, voxel_size=voxel_size, bound='dft')
    # the same call with exactly representable voxel sizes scaled out
    # must agree with a float64 evaluation of the operator
    expected = torch.zeros_like(field)
    for axis, v in enumerate(voxel_size):
        shifted = field.movedim(-1, 0)
        d = shifted - torch.roll(shifted, 1, axis + 1)
        lap = d - torch.roll(d, -1, axis + 1)
        expected += (lap / (v * v)).movedim(0, -1)
    expected = expected * torch.tensor(voxel_size, dtype=torch.float64).square()
    assert torch.allclose(got, expected, rtol=1e-13, atol=1e-13)


def test_regulariser_grid_membrane_float64_voxel_size():
    torch.manual_seed(1)
    field = torch.randn(7, 8, 6, 3, dtype=torch.float64)
    a = regulariser_grid(field, membrane=1, voxel_size=[1.3, 1.2, 0.8], bound='dft')
    b = membrane_grid(field, voxel_size=[1.3, 1.2, 0.8], bound='dft')
    assert torch.allclose(a, b, rtol=1e-13, atol=1e-13)
