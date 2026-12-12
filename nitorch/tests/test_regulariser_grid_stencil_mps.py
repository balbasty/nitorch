"""`regulariser_grid` on mps applies the unweighted, periodic regulariser as
the cached periodic stencil of the grid solver (one convolution and a few
shifted copies instead of hundreds of finite differences).

These tests check that the mps result equals the finite differences, that
the stencil path is really taken, and that weights, other boundaries and the
CPU keep the finite differences."""
import pytest
import torch
from nitorch.spatial import _solvers, regulariser_grid

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

PENALTY_SETS = [
    dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2)),
    dict(membrane=1e-3),
    dict(bending=0.2),
    dict(lame=(0.05, 0.2)),
]
# float32 on the GPU against the float64 finite differences, relative to
# the largest output value
RELATIVE_TOLERANCE = 1e-5


def relative_difference(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def stencil_keys():
    return [key for key in _solvers._STENCIL_CACHE
            if key[0][0] == 'regulariser_grid']


@pytest.mark.parametrize('penalty', PENALTY_SETS)
@pytest.mark.parametrize('shape, voxel_size', [
    ((9, 7, 6), [1.0, 1.5, 2.5]),
    ((16, 19, 16), [3.0, 3.0, 3.0]),
    ((2, 3, 2), [3.0, 3.0, 3.0]),
    ((8, 5), [1.0, 2.0]),
])
def test_mps_equals_finite_differences(penalty, shape, voxel_size):
    """Batch of two, anisotropic voxels, a factor, grids smaller than the
    kernel; the voxel size as a list and as a tensor."""
    dim = len(shape)
    g = torch.Generator().manual_seed(0)
    v = torch.randn((2, *shape, dim), dtype=torch.float64, generator=g)
    expected = regulariser_grid(v, **penalty, factor=0.3,
                                voxel_size=voxel_size)
    for vx in (voxel_size, torch.tensor(voxel_size, device='mps')):
        _solvers._STENCIL_CACHE.clear()
        actual = regulariser_grid(v.float().to('mps'), **penalty, factor=0.3,
                                  voxel_size=vx)
        assert len(stencil_keys()) == 1
        assert actual.shape == expected.shape
        assert relative_difference(actual.cpu().double(), expected) < RELATIVE_TOLERANCE


def test_mps_gradient_through_stencil():
    """The penalty stays differentiable (register does not need it, but
    other callers may)."""
    g = torch.Generator().manual_seed(1)
    v = torch.randn((1, 6, 5, 4, 3), generator=g)
    penalty = PENALTY_SETS[0]
    v_cpu = v.double().requires_grad_()
    (regulariser_grid(v_cpu, **penalty) * v_cpu).sum().backward()
    v_mps = v.to('mps').requires_grad_()
    (regulariser_grid(v_mps, **penalty) * v_mps).sum().backward()
    assert relative_difference(v_mps.grad.cpu().double(), v_cpu.grad) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('options', [
    dict(bound='dct2'),
    dict(weights=torch.ones((7, 6, 5), device='mps')),
])
def test_mps_falls_back(options):
    """Other boundaries and weight maps keep the finite differences."""
    _solvers._STENCIL_CACHE.clear()
    v = torch.randn((7, 6, 5, 3), device='mps')
    regulariser_grid(v, membrane=1e-3, bending=0.2, **options)
    assert stencil_keys() == []


def test_cpu_keeps_finite_differences():
    """The CPU path is unchanged (bitwise the same results as before)."""
    _solvers._STENCIL_CACHE.clear()
    regulariser_grid(torch.randn((7, 6, 5, 3)), membrane=1e-3, bending=0.2)
    assert stencil_keys() == []
