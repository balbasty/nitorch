"""The Metal kernel for the separable multigrid restriction (`_metal_restrict`).

On mps, float32, 3D, channels last, no gradient needed and at most 8
channels, `_solvers._restrict_separable` makes one Metal pass instead of
three tensordot passes. The result must equal the tensordot path (the same
call with `_metal_restrict.ENABLED` False) and the matrix product of the
1D restriction matrices in float64. Other cases keep the tensordot path."""
import pytest
import torch

from nitorch.spatial import _metal_restrict, _solvers

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
needs_mps = pytest.mark.skipif(not has_mps, reason='needs mps')

# (fine shape, coarse shape); the coarse side is ceil(fine / 2) as in the FMG
SHAPES = [((16, 19, 16), (8, 10, 8)), ((31, 37, 31), (16, 19, 16)),
          ((7, 6, 5), (4, 3, 3)), ((3, 3, 3), (2, 2, 2))]
BOUNDS = ['dft', 'dct2']
# float32 sums in another order: relative to the largest input value
RELATIVE_TOLERANCE = 1e-5
ABSOLUTE_TOLERANCE = 1e-6


@pytest.fixture
def metal_calls(monkeypatch):
    """Records each call of the Metal restriction; the call still runs."""
    calls = []
    apply = _metal_restrict.apply

    def spy(*args, **kwargs):
        calls.append(1)
        return apply(*args, **kwargs)
    monkeypatch.setattr(_metal_restrict, 'apply', spy)
    return calls


def tensordot_restrict(x, coarse, bound, dim):
    """The same restriction with the Metal path switched off, then back on."""
    was_enabled = _metal_restrict.ENABLED
    _metal_restrict.ENABLED = False
    try:
        return _solvers._restrict_separable(x, list(coarse), bound, dim)
    finally:
        _metal_restrict.ENABLED = was_enabled


def random_field(shape, channels, batch=(), device='cpu', dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(*batch, *shape, channels, generator=generator,
                       dtype=torch.float64).to(dtype=dtype, device=device)


@needs_mps
@pytest.mark.parametrize('fine, coarse', SHAPES)
@pytest.mark.parametrize('bound', BOUNDS)
@pytest.mark.parametrize('channels', [1, 3, 6])
@pytest.mark.parametrize('batch', [(), (2,)])
def test_metal_equals_tensordot_path(fine, coarse, bound, channels, batch,
                                     metal_calls):
    x = random_field(fine, channels, batch, device='mps')
    expected = tensordot_restrict(x, coarse, bound, 3)
    assert metal_calls == []
    actual = _solvers._restrict_separable(x, list(coarse), bound, 3)
    assert metal_calls == [1]
    assert actual.shape == batch + coarse + (channels,)
    assert actual.shape == expected.shape
    scale = x.abs().max().item()
    torch.testing.assert_close(actual.cpu(), expected.cpu(),
                               rtol=RELATIVE_TOLERANCE,
                               atol=ABSOLUTE_TOLERANCE * scale)


@needs_mps
@pytest.mark.parametrize('bound', BOUNDS)
def test_metal_accepts_non_contiguous_input(bound, metal_calls):
    base = random_field((16, 38, 16), 3, device='mps')
    x = base[:, ::2]   # every second voxel along y: strided, not contiguous
    assert not x.is_contiguous()
    coarse = (10, 8, 8)
    expected = tensordot_restrict(x, coarse, bound, 3)
    actual = _solvers._restrict_separable(x, list(coarse), bound, 3)
    assert metal_calls == [1]
    scale = x.abs().max().item()
    torch.testing.assert_close(actual.cpu(), expected.cpu(),
                               rtol=RELATIVE_TOLERANCE,
                               atol=ABSOLUTE_TOLERANCE * scale)


# Cases with fine axes of size 1 are included as far as the existing
# restriction matrix allows them.
MATRIX_CASES = [((4, 3, 5), (2, 2, 3)), ((4, 1, 1), (2, 1, 1))]


@needs_mps
@pytest.mark.parametrize('bound', BOUNDS)
@pytest.mark.parametrize('fine, coarse', MATRIX_CASES)
def test_metal_equals_float64_matrix_product(fine, coarse, bound, metal_calls):
    """out[b, i, j, k, c] = sum over p, q, r of Mx[i, p] My[j, q] Mz[k, r]
    x[b, p, q, r, c], computed in float64 from the 1D matrices alone."""
    x = random_field(fine, 4, (2,), device='mps')
    matrices = [_solvers._restrict_matrix(fine_size, coarse_size, bound,
                                          torch.float64, 'cpu')
                for fine_size, coarse_size in zip(fine, coarse)]
    expected = torch.einsum('ip,jq,kr,bpqrc->bijkc', matrices[0], matrices[1],
                            matrices[2], x.cpu().double())
    actual = _solvers._restrict_separable(x, list(coarse), bound, 3)
    assert metal_calls == [1]
    scale = x.abs().max().item()
    torch.testing.assert_close(actual.cpu().double(), expected,
                               rtol=RELATIVE_TOLERANCE,
                               atol=ABSOLUTE_TOLERANCE * scale)


@needs_mps
def test_metal_used_for_mps_float32_3d(metal_calls):
    x = random_field((16, 19, 16), 3, device='mps')
    _solvers._restrict_separable(x, [8, 10, 8], 'dft', 3)
    assert metal_calls == [1]


def test_metal_not_used_on_cpu_float64(metal_calls):
    x = random_field((16, 19, 16), 3, dtype=torch.float64)
    _solvers._restrict_separable(x, [8, 10, 8], 'dft', 3)
    assert metal_calls == []


@needs_mps
def test_metal_not_used_when_switched_off(metal_calls, monkeypatch):
    x = random_field((16, 19, 16), 3, device='mps')
    monkeypatch.setattr(_metal_restrict, 'ENABLED', False)
    _solvers._restrict_separable(x, [8, 10, 8], 'dft', 3)
    assert metal_calls == []


@needs_mps
def test_metal_not_used_for_2d(metal_calls):
    x = random_field((12, 13), 3, device='mps')
    _solvers._restrict_separable(x, [6, 7], 'dft', 2)
    assert metal_calls == []


@needs_mps
def test_metal_not_used_when_gradient_is_needed(metal_calls):
    x = random_field((16, 19, 16), 3, device='mps').requires_grad_()
    with torch.enable_grad():
        _solvers._restrict_separable(x, [8, 10, 8], 'dft', 3)
    assert metal_calls == []


@needs_mps
def test_metal_not_used_for_nine_channels(metal_calls):
    x = random_field((16, 19, 16), 9, device='mps')
    _solvers._restrict_separable(x, [8, 10, 8], 'dft', 3)
    assert metal_calls == []
