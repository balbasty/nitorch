"""The periodic-stencil path of the displacement-grid multigrid solver.

Without weights and with a periodic ('dft') boundary, the grid regulariser
is a convolution. `_GridFMG` then applies it as one small convolution plus
a few shifted copies (`_periodic_stencil`), which needs far fewer GPU
operations than the finite differences. These tests check that it is the
same operator, that the solver gives the same answer with and without it,
and that other boundaries and weight maps keep the finite differences."""
import pytest
import torch
from nitorch.spatial import _solvers
from nitorch.spatial import (absolute_grid, membrane_grid, bending_grid,
                             lame_shear, lame_div, solve_grid_fmg)

ALL_PENALTIES = dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2))
PENALTY_SETS = [
    ALL_PENALTIES,
    dict(absolute=0, membrane=1e-3, bending=0, lame=(0, 0)),
    dict(absolute=0, membrane=0, bending=0.2, lame=(0, 0)),
    dict(absolute=0, membrane=0, bending=0, lame=(0.05, 0.2)),
]
RELATIVE_TOLERANCE = 1e-12
has_mps = getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()


def penalties(x, voxel_size, absolute, membrane, bending, lame):
    """The finite-difference grid regulariser with a dft boundary."""
    y = absolute * absolute_grid(x, voxel_size=voxel_size)
    y = y + membrane * membrane_grid(x, voxel_size=voxel_size, bound='dft')
    y = y + bending * bending_grid(x, voxel_size=voxel_size, bound='dft')
    y = y + lame[0] * lame_shear(x, voxel_size=voxel_size, bound='dft')
    y = y + lame[1] * lame_div(x, voxel_size=voxel_size, bound='dft')
    return y


def relative_difference(a, b):
    return ((a - b).abs().max() / a.abs().max()).item()


@pytest.mark.parametrize('penalty', PENALTY_SETS)
@pytest.mark.parametrize('shape, voxel_size', [
    ((9, 7, 6), [1.0, 1.5, 2.5]),
    ((2, 3, 2), [3.0, 3.0, 3.0]),
    ((1, 2, 1), [3.0, 3.0, 3.0]),
    ((1, 1, 1), [2.0, 2.0, 2.0]),
    ((8, 5), [1.0, 2.0]),
    ((1, 3), [1.0, 1.0]),
])
def test_stencil_is_the_regulariser(penalty, shape, voxel_size):
    """Stencil and finite differences agree (float64), with a batch of two,
    anisotropic voxels, and grids smaller than the kernel."""
    dim = len(shape)
    def operator(x):
        return penalties(x, voxel_size, **penalty)
    stencil = _solvers._periodic_stencil(operator, dim, torch.float64, 'cpu')
    assert stencil is not None
    g = torch.Generator().manual_seed(0)
    x = torch.randn((2, *shape, dim), dtype=torch.float64, generator=g)
    # Error relative to |x| times the largest weight, not to the result:
    # on tiny grids the derivative terms cancel and the result is about
    # zero, so only rounding (of order 1e-16 of the input) is left.
    scale = x.abs().max() * stencil.inner.abs().max()
    error = (operator(x) - stencil(x)).abs().max()
    assert (error / scale).item() < RELATIVE_TOLERANCE


def test_stencil_refuses_a_kernel_it_cannot_represent():
    """A non-zero weight at a diagonal offset of distance 2 has no tap:
    the builder returns None (and the solver keeps finite differences)."""
    def operator(x):
        # x[p + (2, 2, 0)]: a diagonal neighbour at distance 2
        return torch.roll(x, shifts=(-2, -2), dims=(1, 2))
    assert _solvers._periodic_stencil(operator, 3, torch.float64, 'cpu') is None


class StencilSpy:
    """Counts how often the solver builds a stencil."""

    def __init__(self, monkeypatch):
        self.count = 0
        self._build = _solvers._periodic_stencil
        monkeypatch.setattr(_solvers, '_periodic_stencil', self.build)

    def build(self, *args, **kwargs):
        self.count += 1
        return self._build(*args, **kwargs)


def solve_both_ways(monkeypatch, **options):
    """solve_grid_fmg with the stencil path off, then on; also the spy."""
    g = torch.Generator().manual_seed(0)
    shape = (13, 11, 9)
    hessian = 0.1 * torch.rand((1, *shape, 6), dtype=torch.float64, generator=g)
    hessian[..., :3] += 1
    gradient = torch.randn((1, *shape, 3), dtype=torch.float64, generator=g)
    monkeypatch.setattr(_solvers, '_USE_PERIODIC_STENCIL', False)
    without = solve_grid_fmg(hessian, gradient, **ALL_PENALTIES, **options)
    monkeypatch.setattr(_solvers, '_USE_PERIODIC_STENCIL', True)
    monkeypatch.setattr(_solvers, '_STENCIL_CACHE', {})
    spy = StencilSpy(monkeypatch)
    with_stencil = solve_grid_fmg(hessian, gradient, **ALL_PENALTIES, **options)
    return without, with_stencil, spy


def test_solver_reuses_cached_stencils(monkeypatch):
    """A second solve with the same penalties and voxel size builds no new
    stencil and gives exactly the same answer; another voxel size builds
    its own."""
    without, first, spy = solve_both_ways(
        monkeypatch, voxel_size=3.0, bound='dft', optim='cg')
    built = spy.count
    assert built > 0
    hessian = 0.1 * torch.rand((1, 13, 11, 9, 6), dtype=torch.float64,
                               generator=torch.Generator().manual_seed(0))
    hessian[..., :3] += 1
    gradient = torch.randn((1, 13, 11, 9, 3), dtype=torch.float64,
                           generator=torch.Generator().manual_seed(1))
    options = dict(**ALL_PENALTIES, bound='dft', optim='cg')
    a = solve_grid_fmg(hessian, gradient, voxel_size=3.0, **options)
    assert spy.count == built
    b = solve_grid_fmg(hessian, gradient, voxel_size=3.0, **options)
    assert spy.count == built
    assert torch.equal(a, b)
    solve_grid_fmg(hessian, gradient, voxel_size=2.0, **options)
    assert spy.count > built
    # the cached result equals one built afresh
    monkeypatch.setattr(_solvers, '_STENCIL_CACHE', {})
    fresh = solve_grid_fmg(hessian, gradient, voxel_size=3.0, **options)
    assert torch.equal(a, fresh)


@pytest.mark.parametrize('voxel_size', [3.0, [1.0, 1.5, 2.5]])
def test_solver_same_answer_with_stencil(monkeypatch, voxel_size):
    """register's case (cg, dft, no weights): the stencil is used at every
    level and the solution does not change."""
    without, with_stencil, spy = solve_both_ways(
        monkeypatch, voxel_size=voxel_size, bound='dft', optim='cg', factor=0.5)
    assert spy.count > 0
    assert relative_difference(without, with_stencil) < 1e-10


@pytest.mark.parametrize('options', [
    dict(bound='dct2', optim='cg'),
    dict(bound='dft', optim='relax'),
])
def test_solver_keeps_finite_differences_otherwise(monkeypatch, options):
    """Other boundaries and optimisers do not use the stencil."""
    without, with_stencil, spy = solve_both_ways(monkeypatch, **options)
    assert spy.count == 0
    assert torch.equal(without, with_stencil)


def test_solver_keeps_finite_differences_with_weights(monkeypatch):
    """A weight map breaks shift invariance: no stencil."""
    weights = torch.rand((1, 13, 11, 9), dtype=torch.float64) + 0.5
    without, with_stencil, spy = solve_both_ways(
        monkeypatch, bound='dft', optim='cg', weights=weights)
    assert spy.count == 0
    assert torch.equal(without, with_stencil)


@pytest.mark.skipif(not has_mps, reason='needs the Apple GPU (mps)')
def test_stencil_on_mps_matches_cpu():
    """float32 on mps against float64 on the CPU."""
    voxel_size = [1.0, 1.5, 2.5]
    def operator(x):
        return penalties(x, voxel_size, **ALL_PENALTIES)
    stencil = _solvers._periodic_stencil(operator, 3, torch.float32, 'mps')
    x = torch.randn((1, 10, 9, 8, 3), dtype=torch.float64)
    result = stencil(x.float().to('mps')).cpu().double()
    assert relative_difference(operator(x), result) < 1e-5
