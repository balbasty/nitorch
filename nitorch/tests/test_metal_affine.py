"""Tests for the Apple GPU (Metal) affine_grid and affine_matvec.

All tests need the mps device and are skipped without it. The reference for
every comparison is the same call with the Metal path switched off, so the
result must match the existing code.
"""
import pytest
import torch

from nitorch.spatial import _affine
from nitorch.spatial import _grid
from nitorch.spatial import _metal_affine

pytestmark = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, 'compile_shader')),
    reason='needs the Apple GPU (mps) with torch.mps.compile_shader')

# The result may differ from the reference by float32 rounding of the
# matrix product. The absolute tolerance is relative to the largest value.
RTOL = 1e-6
ATOL_RELATIVE = 1e-6


def random_affine(rows, seed):
    """Return a float32 mps matrix: rotation, scaling and a translation of about 50.

    rows: 3 gives a (3, 4) matrix without the last row, 4 gives (4, 4).
    """
    generator = torch.Generator().manual_seed(seed)
    linear = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(linear)
    scale = 0.5 + torch.rand(3, generator=generator, dtype=torch.float64)
    translation = 50 + 5 * torch.randn(3, generator=generator, dtype=torch.float64)
    mat = torch.cat([rotation * scale, translation[:, None]], dim=1)
    if rows == 4:
        last = torch.tensor([[0., 0., 0., 1.]], dtype=torch.float64)
        mat = torch.cat([mat, last], dim=0)
        return mat.float().to('mps')
    # A (3, 4) matrix has no last row, so it must be marked as euclidean;
    # otherwise affine_matvec treats it as homogeneous and drops a row.
    return _affine.as_euclidean(mat.float().to('mps'))


def assert_matches_reference(result, reference):
    """Check the result has the reference shape and values within tolerance."""
    assert result.shape == reference.shape
    assert result.dtype == torch.float32
    scale = float(reference.abs().max().cpu())
    torch.testing.assert_close(result.cpu(), reference.cpu(),
                               rtol=RTOL, atol=ATOL_RELATIVE * scale)


@pytest.fixture
def grid_calls(monkeypatch):
    """Wrap the grid kernel with a counter; return the list of calls."""
    calls = []
    original = _metal_affine.affine_grid_metal

    def counting_grid(mat, shape):
        calls.append(1)
        return original(mat, shape)

    monkeypatch.setattr(_metal_affine, 'affine_grid_metal', counting_grid)
    return calls


@pytest.fixture
def matvec_calls(monkeypatch):
    """Wrap the matrix-vector kernel with a counter; return the list of calls."""
    calls = []
    original = _metal_affine.affine_matvec_metal

    def counting_matvec(affine, vector):
        calls.append(1)
        return original(affine, vector)

    monkeypatch.setattr(_metal_affine, 'affine_matvec_metal', counting_matvec)
    return calls


# ---------------------------------------------------------------------------
# affine_grid: values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', [(1, 1, 1), (5, 6, 7), (17, 23, 19)])
@pytest.mark.parametrize('rows', [3, 4])
def test_affine_grid_matches_reference(monkeypatch, grid_calls, shape, rows):
    mat = random_affine(rows, seed=10 * rows + sum(shape))
    fast = _grid.affine_grid(mat, shape)
    assert len(grid_calls) == 1
    monkeypatch.setattr(_metal_affine, 'ENABLED', False)
    reference = _grid.affine_grid(mat, shape)
    assert_matches_reference(fast, reference)


def test_affine_grid_hand_worked_voxel(grid_calls):
    # out[r] = mat[r, 0] * i + mat[r, 1] * j + mat[r, 2] * k + mat[r, 3]
    # For voxel (i, j, k) = (2, 3, 4):
    #   out[0] = 2*2 + (-1)*3 + 0*4 + 10 = 11
    #   out[1] = 1*2 + 3*3 + 0*4 + (-5)  = 6
    #   out[2] = 0*2 + 1*3 + 4*4 + 7     = 26
    mat = torch.tensor([[2., -1., 0., 10.],
                        [1., 3., 0., -5.],
                        [0., 1., 4., 7.]], device='mps')
    grid = _grid.affine_grid(mat, (5, 6, 7))
    assert len(grid_calls) == 1
    assert grid.shape == (5, 6, 7, 3)
    expected = torch.tensor([11., 6., 26.])
    torch.testing.assert_close(grid[2, 3, 4].cpu(), expected)


# ---------------------------------------------------------------------------
# affine_matvec: values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('vec_shape', [(5, 6, 7, 3), (2, 5, 6, 7, 3)])
@pytest.mark.parametrize('rows', [3, 4])
def test_affine_matvec_matches_reference(monkeypatch, matvec_calls, vec_shape, rows):
    torch.manual_seed(0)
    mat = random_affine(rows, seed=rows)
    vec = 50 * torch.randn(vec_shape, device='mps')
    fast = _affine.affine_matvec(mat, vec)
    assert len(matvec_calls) == 1
    monkeypatch.setattr(_metal_affine, 'ENABLED', False)
    reference = _affine.affine_matvec(mat, vec)
    assert_matches_reference(fast, reference)


def test_affine_matvec_non_contiguous_vec(monkeypatch, matvec_calls):
    torch.manual_seed(1)
    mat = random_affine(4, seed=7)
    base = 50 * torch.randn(7, 6, 5, 3, device='mps')
    vec = base.transpose(0, 2)
    assert not vec.is_contiguous()
    assert vec.shape == (5, 6, 7, 3)
    fast = _affine.affine_matvec(mat, vec)
    assert len(matvec_calls) == 1
    monkeypatch.setattr(_metal_affine, 'ENABLED', False)
    reference = _affine.affine_matvec(mat, vec)
    assert_matches_reference(fast, reference)


def test_affine_matvec_hand_worked_point(matvec_calls):
    # out[r] = mat[r, 0] * v0 + mat[r, 1] * v1 + mat[r, 2] * v2 + mat[r, 3]
    # For v = (2, 3, 4) with the matrix of the grid test:
    #   out = (11, 6, 26)
    mat = _affine.as_euclidean(torch.tensor([[2., -1., 0., 10.],
                                             [1., 3., 0., -5.],
                                             [0., 1., 4., 7.]], device='mps'))
    vec = torch.tensor([2., 3., 4.], device='mps')
    out = _affine.affine_matvec(mat, vec)
    assert len(matvec_calls) == 1
    torch.testing.assert_close(out.cpu(), torch.tensor([11., 6., 26.]))


# ---------------------------------------------------------------------------
# Dispatch: the Metal path is used only where it gives the same answer
# ---------------------------------------------------------------------------

def test_affine_grid_not_used_on_cpu(grid_calls):
    mat = random_affine(4, seed=3).cpu()
    grid = _grid.affine_grid(mat, (4, 5, 6))
    assert grid_calls == []
    assert grid.device.type == 'cpu'


def test_affine_grid_not_used_for_float64_cpu(grid_calls):
    # mps has no float64, so float64 always runs on the cpu.
    mat = random_affine(4, seed=4).cpu().double()
    _grid.affine_grid(mat, (4, 5, 6))
    assert grid_calls == []


def test_affine_grid_not_used_for_batched_mat(grid_calls):
    mat = torch.stack([random_affine(4, seed=5), random_affine(4, seed=6)])
    grid = _grid.affine_grid(mat, (4, 5, 6))
    assert grid_calls == []
    assert grid.shape == (2, 4, 5, 6, 3)


def test_affine_grid_not_used_for_2d(grid_calls):
    mat = random_affine(4, seed=8)[:3, :3]
    grid = _grid.affine_grid(mat, (5, 6))
    assert grid_calls == []
    assert grid.shape == (5, 6, 2)


def test_affine_grid_not_used_with_jitter(grid_calls):
    mat = random_affine(4, seed=9)
    grid = _grid.affine_grid(mat, (4, 5, 6), jitter=True)
    assert grid_calls == []
    assert grid.shape == (4, 5, 6, 3)


def test_affine_grid_requires_grad_falls_back(grid_calls):
    # Gradient of sum(grid) with respect to mat. Each of the rows 0-2 gets
    # the sum of the voxel indices along each column, and the translation
    # column gets the voxel count 5*6*7 = 210. The last row is unused.
    mat = random_affine(4, seed=11).requires_grad_(True)
    grid = _grid.affine_grid(mat, (5, 6, 7))
    (gradient,) = torch.autograd.grad(grid.sum(), mat)
    assert grid_calls == []
    row = torch.tensor([420., 525., 630., 210.])
    expected = torch.stack([row, row, row, torch.zeros(4)]).to('mps')
    torch.testing.assert_close(gradient.cpu(), expected.cpu())


def test_affine_grid_requires_grad_under_no_grad_uses_metal(grid_calls):
    mat = random_affine(4, seed=12).requires_grad_(True)
    with torch.no_grad():
        _grid.affine_grid(mat, (4, 5, 6))
    assert len(grid_calls) == 1


def test_affine_matvec_not_used_on_cpu(matvec_calls):
    mat = random_affine(4, seed=13).cpu()
    vec = torch.randn(4, 5, 3)
    out = _affine.affine_matvec(mat, vec)
    assert matvec_calls == []
    assert out.device.type == 'cpu'


def test_affine_matvec_not_used_for_homogeneous_vec(matvec_calls):
    mat = random_affine(4, seed=14)
    vec = torch.cat([torch.randn(4, 5, 3, device='mps'),
                     torch.ones(4, 5, 1, device='mps')], dim=-1)
    out = _affine.affine_matvec(mat, vec)
    assert matvec_calls == []
    assert out.shape == (4, 5, 4)


def test_affine_matvec_not_used_for_batched_mat(matvec_calls):
    mat = torch.stack([random_affine(4, seed=15), random_affine(4, seed=16)])
    vec = torch.randn(2, 3, device='mps')
    out = _affine.affine_matvec(mat, vec)
    assert matvec_calls == []
    assert out.shape == (2, 3)


def test_affine_matvec_requires_grad_falls_back(matvec_calls):
    # Gradient of sum(out) with respect to mat. Columns 0-2 get the sum of
    # the vectors over all points, and the translation column gets the
    # point count 5*6*7 = 210. The last row is unused.
    torch.manual_seed(2)
    mat = random_affine(4, seed=17).requires_grad_(True)
    vec = 50 * torch.randn(5, 6, 7, 3, device='mps')
    out = _affine.affine_matvec(mat, vec)
    (gradient,) = torch.autograd.grad(out.sum(), mat)
    assert matvec_calls == []
    sums = vec.cpu().reshape(-1, 3).sum(dim=0)
    row = torch.cat([sums, torch.tensor([210.])])
    expected = torch.stack([row, row, row, torch.zeros(4)])
    torch.testing.assert_close(gradient.cpu(), expected, rtol=1e-5, atol=1e-2)


def test_affine_matvec_vec_requires_grad_falls_back(matvec_calls):
    mat = random_affine(4, seed=18)
    vec = torch.randn(4, 5, 3, device='mps', requires_grad=True)
    out = _affine.affine_matvec(mat, vec)
    assert matvec_calls == []
    out.sum().backward()
    assert vec.grad is not None
