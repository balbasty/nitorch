"""`affine_grid_backward` on mps: the Metal reduction kernel.

The kernel must give what the float64 einsum reference gives (up to float32
rounding), the same as the torch code it replaces, and the same bits in every
call.
"""
import pytest
import torch

from nitorch.spatial import _metal_affine_grad
from nitorch.tools.registration import utils as regutils

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

RELATIVE_TOLERANCE = 1e-5
# 3 groups of threads, a single group, an odd shape, one-voxel axes
SHAPES = [(20, 21, 22), (5, 4, 3), (17, 16, 15), (1, 1, 7), (1, 9, 1), (1, 1, 1)]


def reference(grad, hess, grid):
    """float64 sums on the cpu: g[i, j] = sum_n grad[n, i] X[n, j] and
    H[i, j, k, l] = sum_n hess[n, ik] X[n, j] X[n, l], X = [grid, 1]."""
    grad = grad.cpu().double()
    shape = grad.shape[-4:-1]
    if grid is None:
        grid = torch.stack(torch.meshgrid(
            *[torch.arange(n, dtype=torch.float64) for n in shape],
            indexing='ij'), -1)
    x = grid.cpu().double().reshape(-1, 3)
    x = torch.cat([x, torch.ones_like(x[:, :1])], -1)
    batch = grad.shape[:-4]
    g = torch.einsum('...ni,nj->...ij', grad.reshape(*batch, -1, 3), x)
    if hess is None:
        return g, None
    hess = hess.cpu().double().reshape(*batch, -1, 6)
    full = hess.new_zeros([*hess.shape[:-1], 3, 3])
    for c, (i, k) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        full[..., i, k] = full[..., k, i] = hess[..., c]
    return g, torch.einsum('...nik,nj,nl->...ijkl', full, x, x)


def random_inputs(shape, batch, with_hess, with_grid, seed=0):
    generator = torch.Generator().manual_seed(seed)
    grad = torch.randn([*batch, *shape, 3], generator=generator)
    hess = torch.randn([*batch, *shape, 6], generator=generator) if with_hess else None
    grid = 3 * torch.randn([*shape, 3], generator=generator) if with_grid else None
    return tuple(None if t is None else t.to('mps') for t in (grad, hess, grid))


def relative_difference(actual, expected):
    return ((actual.cpu().double() - expected).abs().max()
            / expected.abs().max()).item()


def metal_off(function):
    _metal_affine_grad.ENABLED = False
    try:
        return function()
    finally:
        _metal_affine_grad.ENABLED = True


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('batch', [(), (2,)])
@pytest.mark.parametrize('with_grid', [False, True])
def test_kernel_equals_reference_and_torch(shape, batch, with_grid):
    grad, hess, grid = random_inputs(shape, batch, True, with_grid)
    g_expected, h_expected = reference(grad, hess, grid)
    g, h = regutils.affine_grid_backward(grad, hess, grid=grid)
    assert g.shape == (*batch, 3, 4) and h.shape == (*batch, 3, 4, 3, 4)
    assert relative_difference(g, g_expected) < RELATIVE_TOLERANCE
    assert relative_difference(h, h_expected) < RELATIVE_TOLERANCE
    g_torch, h_torch = metal_off(
        lambda: regutils.affine_grid_backward(grad, hess, grid=grid))
    assert relative_difference(g, g_torch.cpu().double()) < RELATIVE_TOLERANCE
    assert relative_difference(h, h_torch.cpu().double()) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('with_grid', [False, True])
def test_gradient_only(with_grid):
    grad, _, grid = random_inputs((9, 8, 7), (), False, with_grid)
    g = regutils.affine_grid_backward(grad, grid=grid)
    g_both, h = regutils.affine_grid_backward(grad, None, grid=grid)
    assert h is None
    assert torch.equal(g, g_both)
    assert relative_difference(g, reference(grad, None, grid)[0]) < RELATIVE_TOLERANCE


def test_the_kernel_is_used(monkeypatch):
    calls = []
    original = _metal_affine_grad.apply
    monkeypatch.setattr(_metal_affine_grad, 'apply',
                        lambda *args: calls.append(1) or original(*args))
    grad, hess, grid = random_inputs((6, 5, 4), (), True, False)
    regutils.affine_grid_backward(grad, hess, grid=grid)
    assert calls == [1]


def test_same_bits_in_every_call():
    grad, hess, grid = random_inputs((40, 41, 42), (), True, True, seed=1)
    results = [regutils.affine_grid_backward(grad, hess, grid=grid)
               for _ in range(20)]
    for g, h in results[1:]:
        assert torch.equal(g, results[0][0])
        assert torch.equal(h, results[0][1])


def test_non_contiguous_inputs():
    grad, hess, grid = random_inputs((9, 8, 7), (), True, True)
    # channels first in memory, then viewed channels last
    grad_nc = grad.movedim(-1, 0).contiguous().movedim(0, -1)
    hess_nc = hess.movedim(-1, 0).contiguous().movedim(0, -1)
    assert not grad_nc.is_contiguous()
    g, h = regutils.affine_grid_backward(grad_nc, hess_nc, grid=grid)
    g_expected, h_expected = reference(grad, hess, grid)
    assert relative_difference(g, g_expected) < RELATIVE_TOLERANCE
    assert relative_difference(h, h_expected) < RELATIVE_TOLERANCE


def test_inputs_are_not_modified():
    grad, hess, grid = random_inputs((9, 8, 7), (), True, True)
    copies = [t.clone() for t in (grad, hess, grid)]
    regutils.affine_grid_backward(grad, hess, grid=grid)
    for t, copy in zip((grad, hess, grid), copies):
        assert torch.equal(t, copy)


def test_not_used_where_it_would_differ():
    grad, hess, grid = random_inputs((6, 5, 4), (), True, True)
    can_use = _metal_affine_grad.can_use
    assert can_use(grad, hess, grid, 3)
    assert not can_use(grad.cpu(), hess, grid, 3)                    # cpu
    assert not can_use(grad.cpu().double(), None, None, 3)           # float64
    assert not can_use(grad, hess[..., :5], grid, 3)                 # hess shape
    assert not can_use(grad, hess, grid[..., :2], 3)                 # grid shape
    assert not can_use(grad[..., 0, :2], None, None, 2)              # 2D
    assert not can_use(grad.requires_grad_(), hess, grid, 3)         # autograd
