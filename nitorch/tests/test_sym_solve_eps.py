"""sym_solve with a smoothing term eps added to the diagonal.

eps is a scalar or one value per diagonal entry; a short list is padded
with its last value. The answer must equal a dense solve of
(mat + diag(eps)) x = vec.
"""
import pytest
import torch

from nitorch.core._linalg_sym import sym_solve, sym_to_full


DEVICES = ['cpu']
if torch.backends.mps.is_available():
    DEVICES.append('mps')


def _random_spd(size: int, count: int) -> torch.Tensor:
    """Return `count` random SPD matrices of order `size` in sparse layout (float64)."""
    torch.manual_seed(size)
    a = torch.randn(count, size, size, dtype=torch.float64)
    full = a @ a.transpose(-1, -2) + torch.eye(size, dtype=torch.float64)
    rows, cols = torch.triu_indices(size, size, offset=1)
    diag = full.diagonal(dim1=-2, dim2=-1)
    uppr = full[:, rows, cols]
    return torch.cat([diag, uppr], -1)


def _expected(mat: torch.Tensor, vec: torch.Tensor,
              eps_per_entry: list) -> torch.Tensor:
    """Dense solve of (mat + diag(eps)) x = vec in float64."""
    full = sym_to_full(mat)
    full = full + torch.diag(torch.tensor(eps_per_entry, dtype=torch.float64))
    return torch.linalg.solve(full, vec.unsqueeze(-1)).squeeze(-1)


CASES = [
    # (matrix order, eps as given, eps per diagonal entry)
    (1, 0.5, [0.5]),
    (2, 0.5, [0.5, 0.5]),
    (3, 0.5, [0.5, 0.5, 0.5]),
    (3, [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]),
    (3, [0.1, 0.2], [0.1, 0.2, 0.2]),
    (4, [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]),
    (5, 0.5, [0.5] * 5),
]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('size, eps, eps_per_entry', CASES)
def test_eps_is_added_to_the_diagonal(device, size, eps, eps_per_entry):
    """sym_solve(mat, vec, eps) equals a dense solve with eps on the diagonal."""
    mat = _random_spd(size, 50)
    vec = torch.randn(50, size, dtype=torch.float64)
    expected = _expected(mat, vec, eps_per_entry)
    dtype = torch.float32 if device == 'mps' else torch.float64
    result = sym_solve(mat.to(device, dtype), vec.to(device, dtype), eps=eps)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10
    # allclose broadcasts, so an empty result would pass without this check.
    assert result.shape == expected.shape
    assert torch.allclose(result.cpu().double(), expected,
                          rtol=tolerance, atol=tolerance)
