"""sym_solve on a 3x3 matrix whose determinant is exactly zero.

A rank-one matrix such as all ones has determinant 0. The closed-form
solve then divided by zero and returned inf or NaN; one such voxel turned a
whole multigrid solve into NaN. The solve now falls back to dividing by the
diagonal in those voxels and leaves every other voxel unchanged.
"""
import pytest
import torch

from nitorch.core import _metal_sym_solve
from nitorch.core._linalg_sym import sym_solve


DEVICES = ['cpu']
if torch.backends.mps.is_available():
    DEVICES.append('mps')


@pytest.mark.parametrize('device', DEVICES)
def test_zero_determinant_falls_back_to_diagonal(device):
    """All-ones matrix (det 0) gives vec / diag; a regular row keeps its exact solve."""
    # Rows: all-ones (det exactly 0), then a regular matrix with a known answer.
    mat = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        [2.0, 2.0, 2.0, 1.0, 0.0, 0.0]], device=device)
    vec = torch.tensor([[1.0, 2.0, 3.0],
                        [3.0, 3.0, 2.0]], device=device)
    result = sym_solve(mat, vec).cpu()
    expected = torch.tensor([[1.0, 2.0, 3.0],
                             [1.0, 1.0, 1.0]])
    assert torch.isfinite(result).all()
    assert torch.allclose(result, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_regular_voxels_unchanged_next_to_singular_one(device):
    """The fallback touches only the zero-determinant voxel."""
    torch.manual_seed(0)
    a = torch.randn(1000, 3, 3, dtype=torch.float64)
    full = a @ a.transpose(-1, -2) + 3 * torch.eye(3, dtype=torch.float64)
    mat = torch.stack([full[:, 0, 0], full[:, 1, 1], full[:, 2, 2],
                       full[:, 0, 1], full[:, 0, 2], full[:, 1, 2]], -1)
    vec = torch.randn(1000, 3, dtype=torch.float64)
    expected = torch.linalg.solve(full, vec.unsqueeze(-1)).squeeze(-1)
    mat[17] = 1.0
    expected[17] = vec[17]
    result = sym_solve(mat.float().to(device), vec.float().to(device)).cpu()
    assert torch.allclose(result.double(), expected, rtol=1e-4, atol=1e-5)


def test_metal_kernel_is_used_for_the_mps_case():
    """The mps case above really runs the Metal kernel, not the fallback code."""
    if 'mps' not in DEVICES:
        pytest.skip('mps not available')
    mat = torch.ones(2, 6, device='mps')
    vec = torch.ones(2, 3, device='mps')
    assert _metal_sym_solve.can_use(mat, vec, None)


# [[1, 2, 0], [2, 2, 0], [0, 0, 4]]: det = 4 * (2 - 4) = -8, indefinite.
INDEFINITE = [[1.0, 2.0, 4.0, 2.0, 0.0, 0.0]]
INDEFINITE_RHS = [[1.0, 2.0, 4.0]]


@pytest.mark.parametrize('device', DEVICES)
def test_general_solve_keeps_exact_answer_for_indefinite_matrix(device):
    """sym_solve is used outside CG too: an indefinite matrix keeps its exact solution [1, 0, 1]."""
    mat = torch.tensor(INDEFINITE, device=device)
    vec = torch.tensor(INDEFINITE_RHS, device=device)
    result = sym_solve(mat, vec).cpu()
    assert torch.allclose(result, torch.tensor([[1.0, 0.0, 1.0]]), atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_positive_definite_solve_uses_diagonal_for_indefinite_matrix(device):
    """sym_solve(fallback=True) (CG preconditioners) uses vec / diag = [1, 1, 1] where det <= 0."""
    mat = torch.tensor(INDEFINITE, device=device)
    vec = torch.tensor(INDEFINITE_RHS, device=device)
    result = sym_solve(mat, vec, fallback=True).cpu()
    assert torch.allclose(result, torch.tensor([[1.0, 1.0, 1.0]]), atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_positive_definite_solve_matches_general_solve_for_spd(device):
    """For SPD matrices sym_solve(fallback=True) gives the same answer as sym_solve."""
    mat = torch.tensor([[2.0, 2.0, 2.0, 1.0, 0.0, 0.0]], device=device)
    vec = torch.tensor([[3.0, 3.0, 2.0]], device=device)
    result = sym_solve(mat, vec, fallback=True).cpu()
    assert torch.allclose(result, torch.tensor([[1.0, 1.0, 1.0]]), atol=1e-6)


def test_grid_multigrid_preconditioner_uses_positive_definite_solve(monkeypatch):
    """solve_grid_fmg preconditions with sym_solve(fallback=True), not the general solve."""
    from nitorch import spatial
    from nitorch.spatial import _solvers

    calls = []

    def counting(mat, vec, fallback=False):
        calls.append(fallback)
        return sym_solve(mat, vec, fallback=fallback)

    monkeypatch.setattr(_solvers, 'sym_solve', counting)
    hess = torch.rand(8, 8, 8, 6)
    hess[..., :3] += 2
    grad = torch.randn(8, 8, 8, 3)
    spatial.solve_grid_fmg(hess, grad, membrane=1e-3, bound='dft')
    assert len(calls) > 0
    assert all(calls)
