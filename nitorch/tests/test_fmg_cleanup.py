"""The multigrid solver must free its tensors without a full garbage collection.

solve_grid_fmg used to call gc.collect() after every solve (26-45 ms per call),
because the solver object held closures that point back to it.
"""
import gc
import weakref

import torch

from nitorch.spatial import _solvers

SHAPE = (8, 9, 7)


def _make_problem() -> tuple[torch.Tensor, torch.Tensor]:
    """Return a small positive-definite Hessian (6 channels) and a gradient (3 channels)."""
    torch.manual_seed(0)
    hessian = torch.zeros(*SHAPE, 6)
    hessian[..., :3] = 1.0
    gradient = torch.randn(*SHAPE, 3)
    return hessian, gradient


def test_solver_object_is_freed_without_gc() -> None:
    """After solve(), dropping the last reference frees the solver at once."""
    hessian, gradient = _make_problem()
    gc.collect()
    gc.disable()
    try:
        fmg = _solvers._GridFMG(membrane=0.1, bending=0.1, voxel_size=1.0,
                                bound='dft', optim='cg')
        fmg.set_data(hessian, gradient)
        fmg.solve()
        reference = weakref.ref(fmg)
        del fmg
        assert reference() is None
    finally:
        gc.enable()


def test_regulariser_diagonal_is_computed_once(monkeypatch) -> None:
    """Repeated unweighted solves with the same penalties reuse the diagonal."""
    hessian, gradient = _make_problem()
    _solvers._DIAG_CACHE.clear()
    calls = []
    original = _solvers.regulariser_grid_diag

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_solvers, 'regulariser_grid_diag', counting)
    for _ in range(3):
        _solvers.solve_grid_fmg(hessian, gradient, membrane=0.1, bending=0.1,
                                voxel_size=1.0, bound='dft', optim='cg')
    first = len(calls)
    _solvers.solve_grid_fmg(hessian, gradient, membrane=0.1, bending=0.1,
                            voxel_size=1.0, bound='dft', optim='cg')
    assert first > 0
    assert len(calls) == first


def test_cached_diagonal_is_not_scaled_in_place() -> None:
    """A solve with another factor does not change the cached diagonal."""
    hessian, gradient = _make_problem()
    options = dict(membrane=0.1, bending=0.1, voxel_size=1.0, bound='dft', optim='cg')
    _solvers._DIAG_CACHE.clear()
    expected = _solvers.solve_grid_fmg(hessian, gradient, factor=2.0, **options)
    _solvers._DIAG_CACHE.clear()
    _solvers.solve_grid_fmg(hessian, gradient, factor=7.0, **options)
    result = _solvers.solve_grid_fmg(hessian, gradient, factor=2.0, **options)
    assert torch.equal(result, expected)


def test_solve_grid_fmg_does_not_run_gc_collect(monkeypatch) -> None:
    """solve_grid_fmg returns without calling gc.collect()."""
    hessian, gradient = _make_problem()
    calls = []
    monkeypatch.setattr(_solvers.gc, 'collect', lambda *a: calls.append(a) or 0)
    _solvers.solve_grid_fmg(hessian, gradient, membrane=0.1, bending=0.1,
                            voxel_size=1.0, bound='dft', optim='cg')
    assert calls == []
