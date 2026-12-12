"""`grid_push` on mps with linear interpolation and the zero boundary, through
hand-written Metal kernels (nitorch/spatial/_metal_push.py): a deterministic
fixed-point one (the default) and a float-atomics one.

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


def overlapping_case(batch_count=1, channels=3, seed=4, shape=(9, 10, 11)):
    """An input and a grid whose points often land on the same output voxels."""
    generator = torch.Generator().manual_seed(seed)
    input = torch.randn((batch_count, channels, *shape), generator=generator)
    grid = random_grid(shape, shape, batch_count, seed=seed)
    return input, grid, shape


@pytest.mark.parametrize('batch_count, channels', [(1, 1), (1, 3), (2, 3), (1, 8)])
def test_deterministic_kernel_gives_the_same_bits_every_call(batch_count, channels):
    """Twenty calls with the same input give identical tensors; the float
    atomics kernel does not (it adds in a different order each time)."""
    input, grid, shape = overlapping_case(batch_count, channels)
    first = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
    for _ in range(19):
        again = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
        assert torch.equal(first, again)


def test_deterministic_kernel_on_a_large_grid_gives_the_same_bits():
    """Where the float kernel is known to differ between calls: 44 x 64 x 64
    points with a smooth displacement of a few voxels."""
    shape = (44, 64, 64)
    generator = torch.Generator().manual_seed(5)
    identity = torch.stack(torch.meshgrid(
        *[torch.arange(n, dtype=torch.float32) for n in shape], indexing='ij'), -1)
    noise = torch.nn.functional.avg_pool3d(
        torch.randn((1, 3, *shape), generator=generator), 5, 1, 2)
    grid = (identity[None] + 12 * noise.permute(0, 2, 3, 4, 1)).to('mps')
    input = torch.randn((1, 3, *shape), generator=generator).to('mps')
    first = _metal_push.push_linear_zero(input, grid, shape).cpu()
    for _ in range(9):
        assert torch.equal(first, _metal_push.push_linear_zero(input, grid, shape).cpu())


def test_float_kernel_is_still_available_and_close(monkeypatch):
    """With DETERMINISTIC off the float atomics kernel runs and matches the
    CPU push to float32 rounding."""
    monkeypatch.setattr(_metal_push, 'DETERMINISTIC', False)
    input, grid, shape = overlapping_case(2, 3)
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    check_close(metal, cpu, input)


def test_channels_of_very_different_size_each_keep_their_precision():
    """The scale is per channel: a channel of values near 1e-3 next to one
    near 1e4 must still be right to 1e-5 of its own largest value."""
    input, grid, shape = overlapping_case(1, 2)
    input[:, 0] *= 1e-3
    input[:, 1] *= 1e4
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    for channel in range(2):
        check_close(metal[:, channel], cpu[:, channel], input[:, channel])


@pytest.mark.parametrize('sign', [1.0, -1.0, 0.0])
def test_many_points_on_one_voxel_carry_into_the_high_word(sign):
    """8000 points all at voxel (3, 3, 3), each with value `sign` (or random
    signs for 0): the sum is far larger than the largest single value, so the
    32-bit word wraps around many times, in both directions."""
    shape = (20, 20, 20)
    generator = torch.Generator().manual_seed(6)
    input = (torch.randn((1, 1, *shape), generator=generator) if sign == 0.0
             else torch.full((1, 1, *shape), sign))
    grid = torch.full((1, *shape, 3), 3.0)
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    torch.testing.assert_close(metal.cpu().double(), cpu, rtol=1e-5,
                               atol=1e-5 * input.abs().max().item())
    if sign:
        assert metal[0, 0, 3, 3, 3].item() == pytest.approx(sign * 8000, rel=1e-6)


def test_an_all_zero_input_gives_zeros():
    input = torch.zeros((1, 2, 5, 6, 7))
    grid = random_grid((5, 6, 7), (6, 7, 8), 1)
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), (6, 7, 8))
    assert torch.equal(metal.cpu(), torch.zeros((1, 2, 6, 7, 8)))


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
def test_a_channel_with_a_non_finite_value_becomes_nan_and_others_stay_right(bad):
    """The scale needs a finite peak. One bad value turns its channel into
    NaN; the other channel is unaffected."""
    input, grid, shape = overlapping_case(1, 2)
    input[0, 1, 2, 3, 4] = bad
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
    cpu = grid_push(input[:, :1].double(), grid.double(), shape=shape, **PUSH)
    assert torch.isnan(metal[:, 1]).all()
    check_close(metal[:, :1], cpu, input[:, :1])


@pytest.mark.parametrize('size', [1e-34, 1e-30, 1e30])
def test_extreme_value_sizes_stay_finite_and_right(size):
    """Down to 1e-34 the scale 2^126 (the largest the clamp allows) still
    gives about 15 bits to the largest value; without the clamp the scale
    would overflow float32."""
    input, grid, shape = overlapping_case(1, 1)
    input = input * size
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    assert torch.isfinite(metal).all()
    torch.testing.assert_close(metal.cpu().double(), cpu, rtol=1e-3,
                               atol=1e-3 * input.abs().max().item())


@pytest.mark.parametrize('batch_grid', [1, 2])
def test_each_batch_item_has_its_own_scale(batch_grid):
    """Two items whose values differ by a factor 1000 each keep their precision,
    with the grid of the second item shared or its own."""
    input, grid, shape = overlapping_case(2, 2, shape=(7, 8, 9))
    input[1] *= 1e3
    grid = grid[:batch_grid]
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape)
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    for item in range(2):
        check_close(metal[item], cpu[item], input[item])


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('coordinate', [0, 1, 2])
def test_a_grid_point_with_a_non_finite_coordinate_makes_its_batch_item_nan(bad, coordinate):
    """A diverged grid must not be dropped silently: the channels of the batch
    item with the bad point are NaN, the other batch item stays right (the
    grid_push of the other item is the reference)."""
    input, grid, shape = overlapping_case(2, 2, shape=(7, 8, 9))
    grid[0, 3, 4, 5, coordinate] = bad
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
    assert torch.isnan(metal[0]).all()
    cpu = grid_push(input[1:].double(), grid[1:].double(), shape=shape, **PUSH)
    check_close(metal[1:], cpu, input[1:])


def test_a_nan_grid_point_with_a_shared_grid_makes_every_item_nan():
    input, grid, shape = overlapping_case(1, 2, shape=(7, 8, 9))
    input = input.expand(2, -1, -1, -1, -1).contiguous()
    grid[0, 0, 0, 0, 1] = float('nan')
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
    assert torch.isnan(metal).all()


def test_error_is_float_level_relative_to_the_peak_even_with_one_huge_value():
    """The documented accuracy: the largest error is about 2^-28 of the
    channel's peak, however small the other values are."""
    input, grid, shape = overlapping_case(1, 1, shape=(12, 12, 12))
    input[:] = 1e-2
    input[0, 0, 5, 5, 5] = 1e4
    metal = _metal_push.push_linear_zero(input.to('mps'), grid.to('mps'), shape).cpu()
    cpu = grid_push(input.double(), grid.double(), shape=shape, **PUSH)
    assert (metal.double() - cpu).abs().max() < 1e-7 * 1e4



@pytest.mark.parametrize('batch_count', [1, 2])
@pytest.mark.parametrize('channels', [1, 3, 6])
def test_channels_last_input_is_read_without_a_copy(batch_count, channels):
    """A channels-last field seen channels first (the layout of the registration's
    gradients) gives the same bits as its contiguous copy, and the kernel reads
    it in place."""
    inshape = (7, 6, 5)
    generator = torch.Generator().manual_seed(4)
    last = torch.randn(batch_count, *inshape, channels, generator=generator).to('mps')
    view = last.movedim(-1, 1)
    assert _metal_push._input_layout(view) is not None
    grid = random_grid(inshape, inshape, 1).to('mps')
    from_view = grid_push(view, grid, shape=inshape, **PUSH)
    from_copy = grid_push(view.contiguous(), grid, shape=inshape, **PUSH)
    assert torch.equal(from_view, from_copy)


@pytest.mark.parametrize('shape', [(1, 6, 5), (7, 1, 5), (7, 6, 1)])
def test_view_with_a_spatial_axis_of_size_one_falls_back_to_a_copy(shape):
    generator = torch.Generator().manual_seed(5)
    last = torch.randn(1, *shape, 3, generator=generator).to('mps')
    view = last.movedim(-1, 1)
    assert _metal_push._input_layout(view) is None
    grid = random_grid(shape, tuple(max(s, 2) for s in shape), 1).to('mps')
    out_shape = tuple(max(s, 2) for s in shape)
    assert torch.equal(grid_push(view, grid, shape=out_shape, **PUSH),
                       grid_push(view.contiguous(), grid, shape=out_shape, **PUSH))
