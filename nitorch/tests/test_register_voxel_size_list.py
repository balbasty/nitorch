"""Voxel size of register's spatial tensors as Python floats, read back once.

On mps, reading a GPU tensor back (tolist) waits until all queued GPU work
is done. Register used to read the voxel size back at every penalty call and
every solve; `voxel_size_list()` reads it once per affine.
"""
import pytest
import torch

from nitorch import spatial
from nitorch.tools.registration import objects


def make_displacement(voxel_size=(1.5, 2.0, 3.0), device='cpu'):
    """A small displacement field with an anisotropic affine."""
    dtype = torch.float32 if device == 'mps' else torch.float64   # mps has no float64
    affine = torch.diag(torch.tensor([*voxel_size, 1.0], dtype=dtype))
    affine[:3, 3] = torch.tensor([10.0, -5.0, 2.0], dtype=dtype)
    return objects.Displacement([4, 5, 6], affine=affine, device=device)


def count_voxel_size_calls(monkeypatch):
    """Count calls of spatial.voxel_size made through objects.py."""
    calls = []
    original = spatial.voxel_size

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(objects.spatial, 'voxel_size', counting)
    return calls


def test_voxel_size_list_gives_python_floats():
    displacement = make_displacement()
    values = displacement.voxel_size_list()
    assert values == [1.5, 2.0, 3.0]
    assert all(type(value) is float for value in values)


def test_voxel_size_list_reads_once(monkeypatch):
    displacement = make_displacement()
    calls = count_voxel_size_calls(monkeypatch)
    first = displacement.voxel_size_list()
    second = displacement.voxel_size_list()
    assert first == second == [1.5, 2.0, 3.0]
    assert len(calls) == 1


def test_voxel_size_list_follows_new_affine():
    displacement = make_displacement()
    assert displacement.voxel_size_list() == [1.5, 2.0, 3.0]
    displacement.affine = torch.diag(torch.tensor([4.0, 4.0, 4.0, 1.0], dtype=torch.float64))
    assert displacement.voxel_size_list() == [4.0, 4.0, 4.0]


def test_voxel_size_list_follows_in_place_change():
    displacement = make_displacement()
    assert displacement.voxel_size_list() == [1.5, 2.0, 3.0]
    displacement.affine[:3, :3] *= 2
    assert displacement.voxel_size_list() == [3.0, 4.0, 6.0]


def test_voxel_size_list_after_downsample():
    displacement = make_displacement((1.0, 1.0, 1.0))
    displacement.voxel_size_list()
    displacement.downsample_(2)
    expected = spatial.voxel_size(displacement.affine).tolist()
    assert displacement.voxel_size_list() == expected


def test_model_voxel_size_list_matches_tensor():
    model = objects.SVFModel(dat=make_displacement())
    assert model.voxel_size_list() == model.voxel_size.tolist()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs mps')
def test_voxel_size_list_on_mps():
    displacement = make_displacement(device='mps')
    assert displacement.voxel_size_list() == pytest.approx([1.5, 2.0, 3.0])
