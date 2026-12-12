"""`grid_push` on mps with linear interpolation and the zero boundary, through
one hand-written Metal kernel with float atomics (nitorch/spatial/_metal_push.py).

The tests compare the kernel with the GridPush.apply fallback on mps and with
the float64 CPU push, check points on and outside the grid edges, check one
hand-worked case, and check that the kernel is used only where it should be."""
from typing import Any

import pytest
import torch

from nitorch.spatial import _metal_push, grid_push

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

PUSH: dict[str, Any] = dict(interpolation='linear', bound='zero', extrapolate=True)


def random_grid(inshape, shape, batch_count, seed=0):
    """Voxel coordinates into `shape`: the identity scaled to the output field
    of view, plus noise of 2 voxels, so that some corners fall outside."""
    generator = torch.Generator().manual_seed(seed)
    axes = [torch.arange(n, dtype=torch.float64) * (m / n)
            for n, m in zip(inshape, shape)]
    base = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)
    noise = 2.0 * torch.randn((batch_count, *inshape, len(shape)),
                              dtype=torch.float64, generator=generator)
    return (base + noise).float()


def check_close(actual, expected, input):
    """Float32 result against a reference: 1e-5 relative to the largest input,
    scaled by about 8 contributions per output voxel."""
    tolerance = 1e-5 * input.abs().max().item() * 8
    torch.testing.assert_close(actual.cpu().double(), expected.cpu().double(),
                               rtol=1e-5, atol=tolerance)


@pytest.fixture
def count_metal_push(monkeypatch):
    """Records each call of the Metal kernel wrapper."""
    calls = []
    kernel = _metal_push.push_linear_zero

    def spy(*args):
        calls.append(1)
        return kernel(*args)
    monkeypatch.setattr(_metal_push, 'push_linear_zero', spy)
    return calls


@pytest.mark.parametrize('inshape, shape, channels, batch, batch_grid', [
    ((5, 6, 7), (6, 7, 8), 1, 1, 1),
    ((5, 6, 7), (6, 7, 8), 3, 1, 1),
    ((5, 6, 7), (6, 7, 8), 6, 1, 1),
    ((16, 19, 16), (17, 20, 17), 1, 1, 1),
    ((16, 19, 16), (17, 20, 17), 3, 1, 1),
    ((16, 19, 16), (17, 20, 17), 6, 1, 1),
    ((5, 6, 7), (6, 7, 8), 3, 2, 1),
    ((5, 6, 7), (6, 7, 8), 3, 1, 2),
    ((5, 6, 7), (6, 7, 8), 3, 2, 2),
])
def test_shapes_and_batches(inshape, shape, channels, batch, batch_grid,
                            monkeypatch, count_metal_push):
    """Output shapes, channel counts and batch broadcasting against the
    GridPush.apply fallback on mps and against the float64 CPU push."""
    generator = torch.Generator().manual_seed(1)
    input = torch.randn((batch, channels, *inshape), generator=generator)
    grid = random_grid(inshape, shape, batch_grid)

    metal = grid_push(input.to('mps'), grid.to('mps'), shape=shape, **PUSH)
    assert len(count_metal_push) == 1
    assert tuple(metal.shape) == (max(batch, batch_grid), channels, *shape)

    monkeypatch.setattr(_metal_push, 'ENABLED', False)
    fallback = grid_push(input.to('mps'), grid.to('mps'), shape=shape, **PUSH)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)

    check_close(metal, fallback, input)
    check_close(metal, cpu, input)


def test_points_on_and_beyond_the_edges(count_metal_push):
    """Points on integer voxels, on the last voxel, just outside (-0.3 and
    n - 0.7) and far outside (-5 and n + 5). Contributions outside the output
    field of view are dropped; the CPU float64 push drops them too."""
    shape = (3, 4, 5)
    xs = torch.tensor([0., 1., 2., -0.3, 2.3, -5., 8.])
    ys = torch.tensor([0., 1., 3., -0.3, 3.3, -5., 9.])
    zs = torch.tensor([0., 2., 4., -0.3, 4.3, -5., 10.])
    grid = torch.stack(torch.meshgrid(xs, ys, zs, indexing='ij'), -1)[None]
    generator = torch.Generator().manual_seed(2)
    input = torch.randn((1, 2, 7, 7, 7), generator=generator)

    metal = grid_push(input.to('mps'), grid.to('mps'), shape=shape, **PUSH)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)

    assert len(count_metal_push) == 1
    check_close(metal, cpu, input)


def test_hand_worked_weights():
    """One input voxel with value 1 at (1.25, 2.5, 0.75) in a (3, 4, 3) output.
    Weights per axis: x nodes 1 and 2 get 0.75 and 0.25; y nodes 2 and 3 get
    0.5 and 0.5; z nodes 0 and 1 get 0.25 and 0.75."""
    input = torch.ones((1, 1, 1, 1, 1))
    grid = torch.tensor([1.25, 2.5, 0.75]).reshape(1, 1, 1, 1, 3)
    expected = torch.zeros((1, 1, 3, 4, 3), dtype=torch.float64)
    expected[0, 0, 1, 2, 0] = 0.75 * 0.5 * 0.25
    expected[0, 0, 1, 2, 1] = 0.75 * 0.5 * 0.75
    expected[0, 0, 1, 3, 0] = 0.75 * 0.5 * 0.25
    expected[0, 0, 1, 3, 1] = 0.75 * 0.5 * 0.75
    expected[0, 0, 2, 2, 0] = 0.25 * 0.5 * 0.25
    expected[0, 0, 2, 2, 1] = 0.25 * 0.5 * 0.75
    expected[0, 0, 2, 3, 0] = 0.25 * 0.5 * 0.25
    expected[0, 0, 2, 3, 1] = 0.25 * 0.5 * 0.75

    metal = grid_push(input.to('mps'), grid.to('mps'), shape=(3, 4, 3), **PUSH)

    assert float(expected.sum()) == pytest.approx(1.0)
    torch.testing.assert_close(metal.cpu().double(), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize('device, dtype, dim, channels, options, needs_grad, uses_metal', [
    pytest.param('mps', torch.float32, 3, 1, {}, False, True, id='mps-3d'),
    pytest.param('mps', torch.float32, 3, 8, {}, False, True, id='mps-3d-8-channels'),
    pytest.param('cpu', torch.float32, 3, 1, {}, False, False, id='cpu'),
    pytest.param('cpu', torch.float64, 3, 1, {}, False, False, id='cpu-float64'),
    pytest.param('mps', torch.float32, 2, 1, {}, False, False, id='mps-2d'),
    pytest.param('mps', torch.float32, 3, 1, dict(bound='dft'), False, False, id='bound-dft'),
    pytest.param('mps', torch.float32, 3, 1, dict(extrapolate=False), False, False, id='no-extrapolate'),
    pytest.param('mps', torch.float32, 3, 1, {}, True, False, id='requires-grad'),
    pytest.param('mps', torch.float32, 3, 9, {}, False, False, id='9-channels'),
])
def test_kernel_only_where_intended(device, dtype, dim, channels, options,
                                    needs_grad, uses_metal, count_metal_push):
    """The kernel runs only for mps, float32, 3D, linear, zero boundary,
    extrapolation on, no gradient, and at most 8 channels."""
    spatial = (8, 7, 6) if dim == 3 else (8, 7)
    shape = (6, 5, 4) if dim == 3 else (6, 5)
    input = torch.rand((1, channels, *spatial), dtype=dtype, requires_grad=needs_grad)
    grid = torch.rand((1, *spatial, dim), dtype=dtype) * 6
    settings = dict(PUSH, **options)

    grid_push(input.to(device), grid.to(device), shape=shape, **settings)

    assert len(count_metal_push) == (1 if uses_metal else 0)


def test_switch_off_keeps_the_fallback_path(monkeypatch, count_metal_push):
    """With ENABLED False the mps push takes the GridPush.apply fallback."""
    monkeypatch.setattr(_metal_push, 'ENABLED', False)
    input = torch.rand((1, 3, 8, 7, 6))
    grid = torch.rand((1, 8, 7, 6, 3)) * 6

    grid_push(input.to('mps'), grid.to('mps'), shape=(6, 5, 4), **PUSH)

    assert count_metal_push == []


@pytest.mark.parametrize('batch, batch_grid', [(1, 2), (2, 1)])
def test_kernel_broadcasts_a_batch_of_one(batch, batch_grid):
    """The kernel called directly, with an input batch of 1 against a grid
    batch of 2 and the reverse. grid_push expands both to the same batch
    first, so only a direct call reaches this case."""
    shape = (6, 7, 8)
    generator = torch.Generator().manual_seed(3)
    input = torch.randn((batch, 2, 5, 6, 7), generator=generator)
    grid = random_grid((5, 6, 7), shape, batch_grid)

    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)

    check_close(metal, cpu, input)


def test_can_use_refuses_cpu_and_float64_tensors():
    """can_use refuses tensors that are not float32 on mps. grid_push checks
    the device before it gets here; this guard is the second check."""
    shape = (6, 5, 4)
    input = torch.zeros((1, 1, 5, 6, 7))
    grid = torch.zeros((1, 5, 6, 7, 3))

    assert not _metal_push.can_use(input, grid, shape)
    assert not _metal_push.can_use(input.double(), grid.double(), shape)
