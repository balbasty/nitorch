"""The multigrid restriction is applied as one 1D matrix product per axis.

A linear push on a regular (meshgrid) grid is a tensor product of 1D pushes,
so three small matrix products give the same result as grid_push in far fewer
GPU jobs (mps 61x73x61, 9 channels: 28.8 -> 1.6 ms).
"""
import pytest
import torch

from nitorch.spatial import _solvers

CASES = [((8, 9, 7), 'dft'), ((8, 9, 7), 'dct2'), ((5, 6), 'dft'), ((1, 4, 3), 'dct2')]


def _old_restrict(x: torch.Tensor, shape: list[int], bound: str, dim: int) -> torch.Tensor:
    """The grid_push restriction, forced by passing the regular grid explicitly."""
    grid = _solvers.make_grid(x.shape[-dim - 1:-1], shape, dtype=x.dtype, device=x.device)
    return _solvers.restrict(x, shape, bound=bound, dim=dim, grid=grid)


@pytest.mark.parametrize('spatial, bound', CASES)
def test_separable_restrict_equals_grid_push(spatial: tuple[int, ...], bound: str) -> None:
    """float64, with a leading batch axis and 4 channels: same as grid_push."""
    dim = len(spatial)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, *spatial, 4, generator=generator, dtype=torch.float64)
    coarse = [(s + 1) // 2 for s in spatial]
    expected = _old_restrict(x, coarse, bound, dim)
    out = _solvers.restrict(x, coarse, bound=bound, dim=dim)
    assert out.shape == expected.shape
    assert torch.allclose(out, expected, rtol=0, atol=1e-12)


def test_restrict_of_constant_is_constant() -> None:
    """With the dft boundary every fine voxel spreads weight 1, so a field of 3 stays 3."""
    x = torch.full((8, 6, 4, 2), 3.0, dtype=torch.float64)
    out = _solvers.restrict(x, [4, 3, 2], bound='dft', dim=3)
    assert torch.allclose(out, torch.full((4, 3, 2, 2), 3.0, dtype=torch.float64), atol=1e-12)


def test_restrict_without_grid_does_not_push(monkeypatch) -> None:
    """The default (regular grid) restriction never calls grid_push."""
    calls = []
    original = _solvers.grid_push

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    x = torch.randn(8, 9, 7, 3)
    _solvers.restrict(x, [4, 5, 4], bound='dft', dim=3)   # warm the matrix cache
    monkeypatch.setattr(_solvers, 'grid_push', counting)
    _solvers.restrict(x, [4, 5, 4], bound='dft', dim=3)
    assert calls == []


def test_grid_fmg_solve_does_not_push(monkeypatch) -> None:
    """A whole multigrid solve uses the separable restriction at every level."""
    torch.manual_seed(0)
    hessian = torch.zeros(8, 9, 7, 6)
    hessian[..., :3] = 1.0
    gradient = torch.randn(8, 9, 7, 3)
    options = dict(membrane=0.1, bending=0.1, bound='dft', optim='cg')
    _solvers.solve_grid_fmg(hessian, gradient, **options)   # warm the matrix cache
    calls = []
    original = _solvers.grid_push

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_solvers, 'grid_push', counting)
    _solvers.solve_grid_fmg(hessian, gradient, **options)
    assert calls == []


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs mps')
def test_separable_restrict_on_mps_matches_cpu() -> None:
    """float32 on mps agrees with the float64 grid_push result."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(16, 19, 16, 9, generator=generator, dtype=torch.float64)
    expected = _old_restrict(x, [8, 10, 8], 'dft', 3)
    out = _solvers.restrict(x.float().to('mps'), [8, 10, 8], bound='dft', dim=3)
    assert torch.allclose(out.cpu().double(), expected, atol=1e-5)
