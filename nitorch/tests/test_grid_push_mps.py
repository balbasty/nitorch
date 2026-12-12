"""`grid_push` on mps with linear interpolation, the zero boundary and
extrapolation splats through the backward of torch's grid_sample (one GPU
kernel instead of many scatter_add jobs).

These tests check it against the float64 CPU push, that the fast path is
really taken, and that other options keep the general push."""
import pytest
import torch
from nitorch.spatial import _grid, _metal_push, grid_push

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# float32 on the GPU against float64 on the CPU, relative to the largest value
RELATIVE_TOLERANCE = 5e-5
PUSH = dict(bound='zero', extrapolate=True)


def relative_difference(a, b):
    return ((a.cpu().double() - b).abs().max() / b.abs().max()).item()


def random_grid(inshape, shape, batch=None, seed=0):
    """Voxel coordinates into `shape`, spread over `inshape`, with jitter
    that sends some points outside the output field of view."""
    g = torch.Generator().manual_seed(seed)
    axes = [torch.arange(s, dtype=torch.float64) for s in inshape]
    base = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
    base = base * torch.tensor([s / t for s, t in zip(shape, inshape)],
                               dtype=torch.float64)
    lead = () if batch is None else (batch,)
    return base + 1.5 * torch.randn(*lead, *inshape, len(shape),
                                    dtype=torch.float64, generator=g)


@pytest.fixture
def count_fast_path(monkeypatch):
    calls = []
    fast = _grid._push_linear_zero_grid_sample

    def spy(*args):
        calls.append(1)
        return fast(*args)
    monkeypatch.setattr(_grid, '_push_linear_zero_grid_sample', spy)
    # the Metal push (_metal_push) takes the 3D cases first; switch it off
    # so these tests keep testing the grid_sample path
    monkeypatch.setattr(_metal_push, 'ENABLED', False)
    return calls


@pytest.mark.parametrize('inshape, shape, channel_shape, batch', [
    ((9, 7, 6), (9, 7, 6), (3,), None),
    ((20, 17, 18), (16, 19, 16), (6,), None),
    ((5, 4, 3), (2, 3, 2), (), None),
    ((8, 5), (7, 6), (2,), None),
    ((6, 5, 4), (6, 5, 4), (3,), 2),
])
def test_mps_push_equals_cpu(inshape, shape, channel_shape, batch,
                             count_fast_path):
    """3D and 2D, other in/out shapes, no channel, a batch of two."""
    grid = random_grid(inshape, shape, batch)
    lead = () if batch is None else (batch,)
    g = torch.Generator().manual_seed(1)
    image = torch.randn(*lead, *channel_shape, *inshape, dtype=torch.float64,
                        generator=g)
    expected = grid_push(image, grid, shape=shape, **PUSH)
    actual = grid_push(image.float().to('mps'), grid.float().to('mps'),
                       shape=shape, **PUSH)
    assert count_fast_path == [1]
    assert actual.shape == expected.shape
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


def test_mps_push_broadcast_grid(count_fast_path):
    """One grid for a batch of two images."""
    grid = random_grid((6, 5, 4), (6, 5, 4))
    image = torch.randn(2, 3, 6, 5, 4, dtype=torch.float64)
    expected = grid_push(image, grid, **PUSH)
    actual = grid_push(image.float().to('mps'), grid.float().to('mps'), **PUSH)
    assert count_fast_path == [1]
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('options, shape', [
    (dict(bound='dct2', extrapolate=True), (6, 5, 4)),
    (dict(bound='zero', extrapolate=False), (6, 5, 4)),
    (dict(bound='zero', extrapolate=True, interpolation=2), (6, 5, 4)),
    (dict(bound='zero', extrapolate=True), (6, 1, 4)),
])
def test_mps_push_falls_back(options, shape, count_fast_path):
    """Other boundaries, no extrapolation, higher orders and sides of one
    voxel keep the general push."""
    grid = random_grid((6, 5, 4), shape).float().to('mps')
    image = torch.randn(3, 6, 5, 4, device='mps')
    grid_push(image, grid, shape=shape, **options)
    assert count_fast_path == []


def test_mps_push_with_gradients_falls_back(count_fast_path):
    """Inputs that need gradients keep the general push (its backward)."""
    grid = random_grid((6, 5, 4), (6, 5, 4)).float().to('mps')
    image = torch.randn(3, 6, 5, 4, device='mps', requires_grad=True)
    grid_push(image, grid, **PUSH).sum().backward()
    assert count_fast_path == []
    assert image.grad is not None


def test_cpu_keeps_general_push(count_fast_path):
    grid = random_grid((6, 5, 4), (6, 5, 4)).float()
    grid_push(torch.randn(3, 6, 5, 4), grid, **PUSH)
    assert count_fast_path == []
