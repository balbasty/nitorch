"""Tests for the Apple GPU (Metal) symmetric 3x3 solve and its use in sym_solve().

All tests need the mps device and are skipped without it. Every change to
module state goes through monkeypatch, so no test leaks into another.
"""
import pytest
import torch

from nitorch.core import _metal_sym_solve
from nitorch.core.linalg import sym_solve
from nitorch.spatial import _metal_cg, _solvers

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(),
                                reason='needs the Apple GPU (mps)')

# Largest allowed error, relative to the largest absolute value of the reference.
SOLVE_TOLERANCE = 1e-5
GRID_TOLERANCE = 1e-4


def relative_error(result, reference):
    """Return max |result - reference| divided by max |reference|."""
    scale = reference.abs().max()
    return float(((result - reference).abs().max() / scale).cpu())


def make_system(shape, scale=1.0):
    """Return a diagonally dominant mat (..., 6) and a vec (..., 3) on mps.

    The diagonal is 2 + rand, the off-diagonal is clamped to [-0.6, 0.6].
    Both are multiplied by scale.
    """
    mat = torch.empty(*shape, 6, device='mps')
    mat[..., :3] = 2 + torch.rand(*shape, 3, device='mps')
    mat[..., 3:] = (0.3 * torch.randn(*shape, 3, device='mps')).clamp(-0.6, 0.6)
    vec = torch.randn(*shape, 3, device='mps')
    return mat * scale, vec * scale


def strided_view(tensor):
    """Return a non-contiguous view that holds the same values as tensor."""
    padded = torch.zeros(*tensor.shape[:-1], 2 * tensor.shape[-1], device='mps')
    padded[..., ::2] = tensor
    return padded[..., ::2]


@pytest.fixture(autouse=True)
def seeded_and_enabled(monkeypatch):
    """Fix the random seed and switch the Metal path on for each test."""
    torch.manual_seed(0)
    monkeypatch.setattr(_metal_sym_solve, 'ENABLED', True)


@pytest.fixture
def solve_calls(monkeypatch):
    """Wrap the real kernel with a counter; return the list of calls."""
    calls = []
    original = _metal_sym_solve.sym_solve3

    def counting_kernel(mat, vec, **options):
        calls.append(1)
        return original(mat, vec, **options)

    monkeypatch.setattr(_metal_sym_solve, 'sym_solve3', counting_kernel)
    return calls


@pytest.mark.parametrize('shape', [(1, 1, 1), (16, 19, 16), (2, 9, 8, 7)])
@pytest.mark.parametrize('scale', [1.0, 1e-4])
def test_kernel_matches_sym_solve(monkeypatch, shape, scale):
    mat, vec = make_system(shape, scale)
    mat_before, vec_before = mat.clone(), vec.clone()
    result = _metal_sym_solve.sym_solve3(mat, vec)
    monkeypatch.setattr(_metal_sym_solve, 'ENABLED', False)
    reference = sym_solve(mat, vec)
    assert result.shape == reference.shape
    assert relative_error(result, reference) < SOLVE_TOLERANCE
    assert torch.equal(mat, mat_before) and torch.equal(vec, vec_before)


@pytest.mark.parametrize('mat_strided, vec_strided', [(True, False), (False, True), (True, True)])
def test_kernel_matches_sym_solve_with_strided_inputs(monkeypatch, mat_strided, vec_strided):
    mat, vec = make_system((16, 19, 16))
    mat_in = strided_view(mat) if mat_strided else mat
    vec_in = strided_view(vec) if vec_strided else vec
    assert mat_in.is_contiguous() == (not mat_strided)
    assert vec_in.is_contiguous() == (not vec_strided)
    result = _metal_sym_solve.sym_solve3(mat_in, vec_in)
    monkeypatch.setattr(_metal_sym_solve, 'ENABLED', False)
    reference = sym_solve(mat, vec)
    assert relative_error(result, reference) < SOLVE_TOLERANCE


def test_hand_worked_small_case():
    # The matrix [[2, 1, 0], [1, 2, 0], [0, 0, 2]] times [1, 1, 1] gives
    # [3, 3, 2], so the solution is [1, 1, 1].
    mat = torch.tensor([2., 2., 2., 1., 0., 0.], device='mps')
    vec = torch.tensor([3., 3., 2.], device='mps')
    result = _metal_sym_solve.sym_solve3(mat, vec).cpu()
    expected = torch.tensor([1., 1., 1.])
    assert torch.allclose(result, expected, atol=1e-6, rtol=0)


def test_can_use_truth_table(monkeypatch):
    mat, vec = make_system((9, 8, 7))
    assert _metal_sym_solve.can_use(mat, vec, None)
    assert not _metal_sym_solve.can_use(mat.cpu(), vec.cpu(), None), 'cpu tensors'
    assert not _metal_sym_solve.can_use(mat[..., :3], vec[..., :2], None), '2x2 system'
    assert not _metal_sym_solve.can_use(mat, vec, 1e-3), 'eps given'
    grad_mat = mat.detach().requires_grad_()
    assert not _metal_sym_solve.can_use(grad_mat, vec, None), 'mat needs grad'
    grad_vec = vec.detach().requires_grad_()
    assert not _metal_sym_solve.can_use(mat, grad_vec, None), 'vec needs grad'
    broadcast_mat = make_system((1, 1, 1))[0]
    assert not _metal_sym_solve.can_use(broadcast_mat, vec, None), 'broadcast mat'
    monkeypatch.setattr(_metal_sym_solve, 'ENABLED', False)
    assert not _metal_sym_solve.can_use(mat, vec, None), 'switched off'


@pytest.mark.parametrize('case', ['supported', 'cpu', 'two_by_two', 'broadcast_mat', 'requires_grad'])
def test_sym_solve_calls_kernel_only_when_supported(solve_calls, case):
    mat, vec = make_system((9, 8, 7))
    if case == 'cpu':
        mat, vec = mat.cpu(), vec.cpu()
    elif case == 'two_by_two':
        mat, vec = mat[..., :3], vec[..., :2]
    elif case == 'broadcast_mat':
        mat = make_system((1, 1, 1))[0]
    elif case == 'requires_grad':
        mat = mat.detach().requires_grad_()
    result = sym_solve(mat, vec)
    assert result.shape == vec.shape
    assert len(solve_calls) == (1 if case == 'supported' else 0)


def test_solve_grid_fmg_same_answer_with_and_without_kernel(solve_calls, monkeypatch):
    shape = (16, 19, 16)
    hessian = torch.zeros(*shape, 6, device='mps')
    hessian[..., :3] = 1 + torch.rand(*shape, 3, device='mps')
    hessian[..., 3:] = 0.1 * torch.randn(*shape, 3, device='mps')
    gradient = torch.randn(*shape, 3, device='mps')
    options = dict(bending=0.2, membrane=1e-3, lame=(0.05, 0.2), bound='dft')
    # the fused cg (_metal_cg) solves the 3x3 systems inside its own
    # kernels; switch it off to test this kernel in the unfused cg path
    monkeypatch.setattr(_metal_cg, 'ENABLED', False)

    with_kernel = _solvers.solve_grid_fmg(hessian, gradient, **options)
    calls_with_kernel = len(solve_calls)
    assert calls_with_kernel > 0

    monkeypatch.setattr(_metal_sym_solve, 'ENABLED', False)
    without_kernel = _solvers.solve_grid_fmg(hessian, gradient, **options)
    assert len(solve_calls) == calls_with_kernel  # switched off: no new kernel calls
    assert relative_error(with_kernel, without_kernel) < GRID_TOLERANCE
