"""Tests for the Apple GPU (Metal) cubic pull used by Displacement.upsample_.

The new path must equal the TorchScript path (switched off through
_metal_pull_cubic.ENABLED) for the case it claims: float32 on mps, order 3,
bound dft, extrapolate True. All tests need mps and are skipped without it.
"""
import pytest
import torch

from nitorch import spatial
from nitorch.spatial import _metal_pull_cubic, grid_pull

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(),
                                reason='needs the Apple GPU (mps)')

# Largest allowed error, relative to the largest absolute value of the reference.
TOLERANCE = 1e-5

RESIZE_OPTIONS = dict(interpolation=3, bound='dft', anchor='e', extrapolate=True,
                      type='displacement')


def relative_error(result, reference):
    """Return max |result - reference| divided by max |reference|."""
    scale = reference.abs().max()
    return float(((result.cpu() - reference.cpu()).abs().max() / scale).cpu())


@pytest.fixture
def kernel_calls(monkeypatch):
    """Wrap the real kernel with a counter; return the list of calls."""
    calls = []
    original = _metal_pull_cubic.pull_cubic_dft

    def counting_kernel(inp, grid):
        calls.append(1)
        return original(inp, grid)

    monkeypatch.setattr(_metal_pull_cubic, 'pull_cubic_dft', counting_kernel)
    return calls


def reference_resize(monkeypatch, field, shape):
    """Resize with the Metal cubic path switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(_metal_pull_cubic, 'ENABLED', False)
        return spatial.resize_grid(field, shape=shape, **RESIZE_OPTIONS)


@pytest.mark.parametrize('in_shape,out_shape', [
    ((5, 6, 7), (10, 12, 14)),
    ((16, 19, 16), (32, 38, 32)),
    ((5, 6, 7), (15, 12, 21)),      # odd factors
    ((9, 8, 7), (13, 11, 10)),      # non-integer factors
    ((1, 6, 7), (1, 12, 14)),       # a singleton axis
])
@pytest.mark.parametrize('batch', [(), (2,)], ids=['nobatch', 'batch2'])
def test_resize_grid_matches_torchscript(monkeypatch, kernel_calls, in_shape, out_shape, batch):
    # A displacement field has 3 components, which become the 3 channels of the pull.
    torch.manual_seed(0)
    field = torch.randn(*batch, *in_shape, 3, device='mps')
    expected = reference_resize(monkeypatch, field, out_shape)
    assert len(kernel_calls) == 0
    result = spatial.resize_grid(field, shape=out_shape, **RESIZE_OPTIONS)
    assert len(kernel_calls) == 1
    assert result.shape == expected.shape
    assert relative_error(result, expected) < TOLERANCE


@pytest.mark.parametrize('grid_batched', [False, True], ids=['grid_unbatched', 'grid_batch2'])
@pytest.mark.parametrize('contiguous', [True, False])
@pytest.mark.parametrize('channels', [1, 3])
def test_pull_matches_torchscript_far_outside(monkeypatch, grid_batched, contiguous, channels):
    # Coordinates from -9 to 17 on a 9x8x7 volume test the periodic wrapping
    # on both sides, with one or several channels.
    torch.manual_seed(1)
    if contiguous:
        inp = torch.randn(2, channels, 9, 8, 7, device='mps')
    else:
        inp = torch.randn(2, 9, 8, 7, channels, device='mps').permute(0, 4, 1, 2, 3)
    grid = (torch.rand(2 if grid_batched else 1, 5, 6, 4, 3, device='mps') * 26 - 9)
    result = _metal_pull_cubic.pull_cubic_dft(inp, grid)
    monkeypatch.setattr(_metal_pull_cubic, 'ENABLED', False)
    expected = grid_pull(inp, grid, interpolation=3, bound='dft', extrapolate=True)
    assert relative_error(result, expected) < TOLERANCE


def test_pull_with_integer_coordinates(monkeypatch):
    # Coordinates exactly on nodes sit on the weight branch points.
    torch.manual_seed(2)
    inp = torch.randn(1, 2, 6, 6, 6, device='mps')
    axis = torch.arange(-3., 9., device='mps')
    grid = torch.stack(torch.meshgrid(axis, axis[:4], axis[:5], indexing='ij'), dim=-1)[None]
    result = _metal_pull_cubic.pull_cubic_dft(inp, grid)
    monkeypatch.setattr(_metal_pull_cubic, 'ENABLED', False)
    expected = grid_pull(inp, grid, interpolation=3, bound='dft', extrapolate=True)
    assert relative_error(result, expected) < TOLERANCE


def test_displacement_upsample_uses_kernel(monkeypatch, kernel_calls):
    from nitorch.tools.registration.objects import Displacement
    torch.manual_seed(3)
    dat = torch.randn(6, 7, 8, 3, device='mps')
    affine = torch.eye(4, device='mps')
    result = Displacement(dat.clone(), affine).upsample_(2)
    assert len(kernel_calls) == 1
    monkeypatch.setattr(_metal_pull_cubic, 'ENABLED', False)
    expected = Displacement(dat.clone(), affine).upsample_(2)
    assert relative_error(result.dat, expected.dat) < TOLERANCE


@pytest.mark.parametrize('case', ['cpu', 'float64', 'float16_mps', 'order2', 'order1', 'bound_dct2',
                                  'extrapolate_false', 'grad', 'mixed_bound'])
def test_other_cases_do_not_take_the_kernel(kernel_calls, case):
    torch.manual_seed(4)
    device, dtype = 'mps', torch.float32
    options = dict(interpolation=3, bound='dft', extrapolate=True)
    if case == 'cpu':
        device = 'cpu'
    elif case == 'float64':
        device, dtype = 'cpu', torch.float64     # mps has no float64
    elif case == 'float16_mps':
        dtype = torch.float16
    elif case == 'order2':
        options['interpolation'] = 2
    elif case == 'order1':
        options['interpolation'] = 1
    elif case == 'bound_dct2':
        options['bound'] = 'dct2'
    elif case == 'extrapolate_false':
        options['extrapolate'] = False
    elif case == 'mixed_bound':
        options['bound'] = ['dft', 'dct2', 'dft']
    inp = torch.randn(1, 2, 6, 6, 6, device=device, dtype=dtype)
    grid = torch.rand(1, 4, 4, 4, 3, device=device, dtype=dtype) * 6
    if case == 'grad':
        inp.requires_grad_(True)
    grid_pull(inp, grid, **options)
    assert len(kernel_calls) == 0


def test_cubic_dft_takes_the_kernel_with_aliases(kernel_calls):
    inp = torch.randn(1, 2, 6, 6, 6, device='mps')
    grid = torch.rand(1, 4, 4, 4, 3, device='mps') * 6
    grid_pull(inp, grid, interpolation='cubic', bound='circular', extrapolate=True)
    grid_pull(inp, grid, interpolation=3, bound=['dft', 'dft', 'dft'], extrapolate=1)
    assert len(kernel_calls) == 2
