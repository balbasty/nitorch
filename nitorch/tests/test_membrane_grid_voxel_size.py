"""membrane_grid must not change the caller's voxel_size and must
pad or crop it to the grid dimension."""
import torch

from nitorch import spatial


def test_voxel_size_padded_to_grid_dim():
    grid = torch.randn(8, 8, 2)
    padded = spatial.membrane_grid(grid, voxel_size=[1., 2., 3.])
    cropped = spatial.membrane_grid(grid, voxel_size=[1., 2.])
    assert torch.allclose(padded, cropped)


def test_caller_voxel_size_list_unchanged():
    voxel_size = [2.]
    spatial.membrane_grid(torch.randn(8, 8, 8, 3), voxel_size=voxel_size)
    assert voxel_size == [2.]
