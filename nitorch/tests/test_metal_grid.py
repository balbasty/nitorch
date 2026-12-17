"""Tests for the Apple GPU (Metal) linear grid_pull and grid_grad.

Each test compares the Metal path with the TorchScript path. The reference
is the same call with the module switch _metal_grid.ENABLED set to False.
All tests need the mps device and are skipped without it.
"""
from typing import Any
from unittest import mock

import pytest
import torch

from nitorch.spatial import _metal_grid
from nitorch.spatial import grid_pull, grid_grad

pytestmark = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, 'compile_shader')),
    reason='needs the Apple GPU (mps) and torch.mps.compile_shader')

# Largest allowed error: values must agree to this relative tolerance, with an
# absolute floor of ABSOLUTE_FRACTION times the largest input value.
RELATIVE_TOLERANCE = 1e-5
ABSOLUTE_FRACTION = 1e-5

BOUNDS = ['dct2', 'zero']
PULL = 'pull'
GRAD = 'grad'


def run_reference(function, *args, **kwargs):
    """Call a grid function with the Metal path switched off (TorchScript path)."""
    with mock.patch.object(_metal_grid, 'ENABLED', False):
        return function(*args, **kwargs)


def identity_points(out_shape, device='cpu'):
    """Voxel coordinates of every point of out_shape: shape (*out_shape, 3)."""
    axes = [torch.arange(n, dtype=torch.float32) for n in out_shape]
    mesh = torch.meshgrid(*axes, indexing='ij')
    return torch.stack(mesh, -1).to(device)


def displaced_grid(batch, out_shape, seed):
    """Identity grid plus a random displacement of up to 3 voxels per point.

    Returns float32 on mps with shape (batch, *out_shape, 3) when batch is
    not None, else (*out_shape, 3).
    """
    generator = torch.Generator().manual_seed(seed)
    shape = out_shape if batch is None else (batch, *out_shape)
    shifts = (torch.rand((*shape, 3), generator=generator) * 2 - 1) * 3.0
    identity = identity_points(out_shape)
    return (identity + shifts).to('mps')


def zero_pattern(output, function):
    """True where an output point is exactly zero. For grad, a point is zero
    only when all three gradient components are zero."""
    if function == GRAD:
        return output.abs().sum(-1) == 0
    return output == 0


def assert_values_match(result, reference, reference_input):
    """Check the shape and the values against the TorchScript reference."""
    assert result.shape == reference.shape
    absolute = ABSOLUTE_FRACTION * float(reference_input.abs().max())
    torch.testing.assert_close(result.cpu(), reference.cpu(),
                               rtol=RELATIVE_TOLERANCE, atol=absolute)


def call_grid(function_name: str, inp: torch.Tensor, grid: torch.Tensor, bound: Any,
              extrapolate: Any, interpolation: Any = 1) -> torch.Tensor:
    """Call grid_pull or grid_grad on the given arguments."""
    function = grid_pull if function_name == PULL else grid_grad
    return function(inp, grid, interpolation=interpolation, bound=bound,
                    extrapolate=extrapolate)


@pytest.fixture
def metal_calls(monkeypatch):
    """Count the calls that reach the Metal pull and grad functions."""
    calls = {PULL: 0, GRAD: 0}
    original_pull = _metal_grid.pull
    original_grad = _metal_grid.grad

    def counting_pull(*args):
        calls[PULL] += 1
        return original_pull(*args)

    def counting_grad(*args):
        calls[GRAD] += 1
        return original_grad(*args)

    monkeypatch.setattr(_metal_grid, 'pull', counting_pull)
    monkeypatch.setattr(_metal_grid, 'grad', counting_grad)
    return calls


# ---------------------------------------------------------------------------
# 1. Dispatch: which calls take the Metal path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('function_name', [PULL, GRAD])
@pytest.mark.parametrize('interpolation', [1, 'linear', [1, 1, 1], (1, 1, 1), ['linear'] * 3])
@pytest.mark.parametrize('bound', ['dct2', 'reflect', 'zero', 'zeros', ['dct2'] * 3, ('zero',) * 3])
@pytest.mark.parametrize('extrapolate', [False, 0, True, 1])
def test_supported_case_takes_metal_path(metal_calls, function_name, interpolation, bound, extrapolate):
    inp = torch.rand(2, 1, 6, 7, 8, device='mps') + 1
    grid = displaced_grid(2, (5, 6, 7), seed=1)
    call_grid(function_name, inp, grid, bound, extrapolate, interpolation)
    assert metal_calls[function_name] == 1


@pytest.mark.parametrize('function_name', [PULL, GRAD])
@pytest.mark.parametrize('case', [
    'float64_cpu', 'float32_cpu', 'requires_grad', 'quadratic', 'dft_bound',
    'mixed_bounds', 'extrapolate_hist', 'label_input', 'grid_2d'])
def test_unsupported_case_falls_back(metal_calls, function_name, case):
    interpolation, bound, extrapolate = 1, 'dct2', False
    inp = torch.rand(2, 1, 6, 7, 8, device='mps') + 1
    grid = displaced_grid(2, (5, 6, 7), seed=2)
    if case == 'float64_cpu':
        inp, grid = inp.cpu().double(), grid.cpu().double()
    elif case == 'float32_cpu':
        inp, grid = inp.cpu(), grid.cpu()
    elif case == 'requires_grad':
        inp.requires_grad_(True)
    elif case == 'quadratic':
        interpolation = 2
    elif case == 'dft_bound':
        bound = 'dft'
    elif case == 'mixed_bounds':
        bound = ['zero', 'dct2', 'zero']
    elif case == 'extrapolate_hist':
        extrapolate = 2
    elif case == 'label_input':
        if function_name == GRAD:
            pytest.skip('grad has no label path')
        inp = torch.randint(0, 3, (2, 1, 6, 7, 8), device='mps')
    elif case == 'grid_2d':
        inp = torch.rand(1, 1, 6, 7, device='mps') + 1
        grid = identity_points((5, 6), device='mps')[..., :2] * 0.5
    call_grid(function_name, inp, grid, bound, extrapolate, interpolation)
    assert metal_calls[function_name] == 0


# ---------------------------------------------------------------------------
# 2. Values and zero pattern against the TorchScript path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('function_name', [PULL, GRAD])
@pytest.mark.parametrize('bound', BOUNDS)
@pytest.mark.parametrize('extrapolate', [False, True])
@pytest.mark.parametrize('out_shape', [(5, 6, 7), (17, 23, 19)])
@pytest.mark.parametrize('channels', [1, 3])
@pytest.mark.parametrize('batches', [(2, 1), (1, 2), (2, 2)], ids=['B2_Bg1', 'B1_Bg2', 'B2_Bg2'])
def test_matches_torchscript(function_name, bound, extrapolate, out_shape, channels, batches):
    input_batch, grid_batch = batches
    torch.manual_seed(0)
    inp = torch.rand(input_batch, channels, *out_shape, device='mps') + 1
    grid = displaced_grid(grid_batch, out_shape, seed=3)
    result = call_grid(function_name, inp, grid, bound, extrapolate)
    reference = run_reference(call_grid, function_name, inp, grid, bound, extrapolate)
    assert_values_match(result, reference, inp)
    if not extrapolate:
        assert torch.equal(zero_pattern(result, function_name), zero_pattern(reference, function_name))


# ---------------------------------------------------------------------------
# 3. Edge test: the six faces of the inbounds mask, exact float32 thresholds
# ---------------------------------------------------------------------------

def face_candidates(side, n):
    """Coordinates on one face of an axis of size n, as float32.

    Lower face (side 'low'): the threshold is -0.05. Upper face: the threshold
    is n - 1 + 0.05, computed in double and rounded once to float32, as the
    TorchScript path does (its Python double is cast to float32 by torch).
    Returns (coordinate, is_inside) pairs; the test is strict, so the exact
    threshold is outside.
    """
    if side == 'low':
        threshold = torch.tensor(-0.05, dtype=torch.float32)
        below = torch.nextafter(threshold, torch.tensor(-1e30))
        above = torch.nextafter(threshold, torch.tensor(1e30))
        return [(below, False), (threshold, False), (above, True)]
    threshold = torch.tensor(n - 1 + 0.05, dtype=torch.float32)
    below = torch.nextafter(threshold, torch.tensor(-1e30))
    above = torch.nextafter(threshold, torch.tensor(1e30))
    return [(below, True), (threshold, False), (above, False)]


@pytest.mark.parametrize('function_name', [PULL, GRAD])
@pytest.mark.parametrize('bound', BOUNDS)
@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('side', ['low', 'high'])
def test_mask_at_face_thresholds(function_name, bound, axis, side):
    shape = (6, 7, 8)
    inp = torch.rand(1, 2, *shape, device='mps') + 1
    candidates = face_candidates(side, shape[axis])
    # one point per candidate; the two other coordinates sit in the centre
    points = torch.zeros((len(candidates), 3))
    for other, n in enumerate(shape):
        points[:, other] = (n - 1) / 2.0
    for row, (coordinate, _) in enumerate(candidates):
        points[row, axis] = coordinate
    grid = points.reshape(len(candidates), 1, 1, 3).to('mps')
    expected_inside = torch.tensor([inside for _, inside in candidates])

    result = call_grid(function_name, inp, grid, bound, False)
    reference = run_reference(call_grid, function_name, inp, grid, bound, False)
    assert_values_match(result, reference, inp)
    assert torch.equal(zero_pattern(result, function_name), zero_pattern(reference, function_name))
    # the reference itself must agree with the strict threshold rule
    # channel 0 of the reference, one entry per candidate point
    reference_inside = ~zero_pattern(reference, function_name)[0, 0, :, 0, 0]
    assert torch.equal(reference_inside.cpu(), expected_inside)


# ---------------------------------------------------------------------------
# 4. Far points with extrapolate=True and dct2 (several reflections)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('function_name', [PULL, GRAD])
def test_far_points_extrapolate_dct2(function_name):
    shape = (6, 7, 8)
    inp = torch.rand(2, 2, *shape, device='mps') + 1
    axes = []
    for n in shape:
        values = [-2.5 * n, 3.7 * n, -0.3, 0.0, n - 0.5]
        axes.append(torch.tensor(values, dtype=torch.float32))
    grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).to('mps')
    result = call_grid(function_name, inp, grid, 'dct2', True)
    reference = run_reference(call_grid, function_name, inp, grid, 'dct2', True)
    assert_values_match(result, reference, inp)


# ---------------------------------------------------------------------------
# 5. Non-contiguous input, and one grid with batch 1 shared by B inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('function_name', [PULL, GRAD])
def test_non_contiguous_input(function_name):
    base = torch.rand(2, 2, 6, 7, 8, device='mps') + 1
    inp = base.permute(0, 1, 4, 3, 2)
    assert not inp.is_contiguous()
    grid = displaced_grid(2, (5, 6, 4), seed=4)
    result = call_grid(function_name, inp, grid, 'dct2', False)
    reference = run_reference(call_grid, function_name, inp, grid, 'dct2', False)
    assert_values_match(result, reference, inp)


@pytest.mark.parametrize('function_name', [PULL, GRAD])
def test_grid_batch_one_shared_by_three_inputs(function_name):
    inp = torch.rand(3, 2, 6, 7, 8, device='mps') + 1
    grid = displaced_grid(1, (5, 6, 7), seed=5)
    result = call_grid(function_name, inp, grid, 'zero', False)
    reference = run_reference(call_grid, function_name, inp, grid, 'zero', False)
    assert_values_match(result, reference, inp)


@pytest.mark.parametrize('function_name', [PULL, GRAD])
@pytest.mark.parametrize('input_batch, grid_batch', [(1, 3), (3, 1)])
def test_kernel_broadcasts_batch_one_directly(function_name, input_batch, grid_batch):
    # Calls the kernel functions directly, so the broadcast is not done by
    # grid_pull's expand: the kernel itself must read batch 0 of a batch-1 side.
    inp = torch.rand(input_batch, 2, 6, 7, 8, device='mps') + 1
    grid = displaced_grid(grid_batch, (5, 6, 7), seed=6)
    kernel = _metal_grid.pull if function_name == PULL else _metal_grid.grad
    result = kernel(inp, grid, 'dct2', False)
    reference = run_reference(call_grid, function_name, inp, grid, 'dct2', False)
    assert_values_match(result, reference, inp)


# ---------------------------------------------------------------------------
# 6. The smoke test of the output layout of the kernel functions
# ---------------------------------------------------------------------------

def test_kernel_output_shapes():
    inp = torch.rand(2, 3, 6, 7, 8, device='mps') + 1
    grid = displaced_grid(2, (5, 6, 7), seed=7)
    assert _metal_grid.pull(inp, grid, 'dct2', False).shape == (2, 3, 5, 6, 7)
    assert _metal_grid.grad(inp, grid, 'dct2', False).shape == (2, 3, 5, 6, 7, 3)
