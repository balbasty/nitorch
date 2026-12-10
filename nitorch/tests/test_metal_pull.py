"""Tests for the Apple GPU (Metal) quadratic pull and its use in prolong().

All tests need the mps device and are skipped without it. Every change to
module state goes through monkeypatch, so no test leaks into another.
"""
import pytest
import torch

from nitorch.spatial import _metal_pull
from nitorch.spatial import grid_pull
from nitorch.spatial._solvers import prolong, solve_grid_fmg

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(),
                                reason='needs the Apple GPU (mps)')

# Largest allowed error, relative to the largest absolute value of the reference.
PULL_TOLERANCE = 1e-5
SOLVE_TOLERANCE = 1e-4


def relative_error(result, reference):
    """Return max |result - reference| divided by max |reference|."""
    scale = reference.abs().max()
    return float(((result - reference).abs().max() / scale).cpu())


@pytest.fixture
def kernel_calls(monkeypatch):
    """Wrap the real kernel with a counter; return the list of calls."""
    calls = []
    original = _metal_pull.pull_quadratic_dft

    def counting_kernel(inp, grid):
        calls.append(1)
        return original(inp, grid)

    monkeypatch.setattr(_metal_pull, 'pull_quadratic_dft', counting_kernel)
    return calls


@pytest.mark.parametrize('grid_batched', [False, True], ids=['grid_unbatched', 'grid_batch2'])
@pytest.mark.parametrize('channels', [1, 6])
@pytest.mark.parametrize('contiguous', [True, False])
def test_pull_quadratic_dft_matches_grid_pull(grid_batched, channels, contiguous):
    # Points lie far outside the 9x8x7 volume (coordinates from -5 to 15),
    # so the periodic wrapping is tested too.
    torch.manual_seed(0)
    if contiguous:
        inp = torch.randn(2, channels, 9, 8, 7, device='mps')
    else:
        inp = torch.randn(2, channels, 7, 8, 9, device='mps').permute(0, 1, 4, 3, 2)
    assert inp.is_contiguous() is contiguous
    grid_shape = (2, 10, 11, 12, 3) if grid_batched else (10, 11, 12, 3)
    grid = torch.rand(grid_shape, device='mps') * 20 - 5
    reference = grid_pull(inp, grid, interpolation=2, bound='dft', extrapolate=True)
    result = _metal_pull.pull_quadratic_dft(inp, grid)
    assert result.shape == reference.shape
    assert relative_error(result, reference) < PULL_TOLERANCE


@pytest.mark.parametrize('shape, options', [
    ((9, 8, 7, 3), {}),
    ((2, 9, 8, 7, 3), {'dim': 3}),
], ids=['single', 'leading_batch'])
def test_prolong_uses_kernel_once(kernel_calls, monkeypatch, shape, options):
    torch.manual_seed(0)
    x = torch.randn(shape, device='mps')
    result = prolong(x, bound='dft', **options)
    assert len(kernel_calls) == 1

    monkeypatch.setattr(_metal_pull, 'ENABLED', False)
    reference = prolong(x, bound='dft', **options)
    assert len(kernel_calls) == 1  # the switched-off run must not call the kernel
    assert relative_error(result, reference) < PULL_TOLERANCE


@pytest.mark.parametrize('shape, device, options, needs_grad', [
    ((9, 8, 7, 3), 'mps', {'bound': 'dct2'}, False),
    ((9, 8, 7, 3), 'mps', {'bound': 'dft', 'order': 1}, False),
    ((9, 8, 2), 'mps', {'bound': 'dft'}, False),
    ((9, 8, 7, 3), 'mps', {'bound': 'dft'}, True),
    ((9, 8, 7, 3), 'cpu', {'bound': 'dft'}, False),
], ids=['bound_dct2', 'order_1', 'field_2d', 'input_needs_grad', 'cpu_input'])
def test_prolong_falls_back_to_grid_pull(kernel_calls, shape, device, options, needs_grad):
    torch.manual_seed(0)
    x = torch.randn(shape, device=device, requires_grad=needs_grad)
    prolong(x, **options)
    assert len(kernel_calls) == 0


def test_prolong_falls_back_for_batched_grid(kernel_calls):
    torch.manual_seed(0)
    x = torch.randn(9, 8, 7, 3, device='mps')
    grid = torch.rand(10, 11, 12, 3, device='mps') * 20 - 5
    prolong(x, bound='dft', grid=grid[None])
    assert len(kernel_calls) == 0


def test_solve_grid_fmg_same_answer_with_kernel(kernel_calls, monkeypatch):
    torch.manual_seed(0)
    shape = (16, 19, 16)
    hessian = torch.zeros(*shape, 6, device='mps')
    hessian[..., :3] = 1 + torch.rand(*shape, 3, device='mps')
    hessian[..., 3:] = 0.1 * torch.randn(*shape, 3, device='mps')
    gradient = torch.randn(*shape, 3, device='mps')
    options = dict(membrane=0.1, bending=0.5, bound='dft')

    with_kernel = solve_grid_fmg(hessian, gradient, **options)
    kernel_calls_with = len(kernel_calls)
    assert kernel_calls_with > 0

    monkeypatch.setattr(_metal_pull, 'ENABLED', False)
    without_kernel = solve_grid_fmg(hessian, gradient, **options)
    assert len(kernel_calls) == kernel_calls_with
    assert relative_error(with_kernel, without_kernel) < SOLVE_TOLERANCE
