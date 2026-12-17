"""The Metal kernel for J'g and J'HJ (`_metal_jac`).

On mps, `regutils.jg`, `regutils.jhj` and `regutils.jg_jhj` must give the
same result as the torch path (kernel switched off), with the same output
layouts, for the real shapes: jac (..., K, *spatial, 3), grad
(..., K, *spatial) and a sparse Hessian of 1, K or K*(K+1)//2 components.
With a `DispJacobian` (the Jacobian of Id + disp, central differences,
periodic) the Jacobian is computed inside the kernel. Everything else
keeps the torch path."""
import pytest
import torch
from nitorch import spatial
from nitorch.spatial import _metal_jac
from nitorch.tools.registration import utils as regutils

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# the y sizes 24 and 36 give blocks of rows in the thread order of the
# fused Jacobian (`_metal_stencil.block_rows`)
SHAPES = [(5, 6, 7), (16, 19, 16), (31, 37, 31), (5, 24, 6), (3, 36, 5)]
# float32 sums in another order: relative to the largest expected value
RELATIVE_TOLERANCE = 1e-5
# (K, number of Hessian components): scaled identity, diagonal, full
LAYOUTS = [(1, 1), (3, 1), (3, 3), (3, 6)]


def make_inputs(shape, channels, hess_components, batch, device='mps',
                dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    lead = [batch] if batch else []
    jac = torch.randn([*lead, channels, *shape, 3], generator=generator)
    grad = torch.randn([*lead, channels, *shape], generator=generator)
    hess = torch.randn([*lead, hess_components, *shape], generator=generator)
    return [t.to(device=device, dtype=dtype) for t in (jac, grad, hess)]


def torch_path(function, *args, **kwargs):
    _metal_jac.ENABLED = False
    try:
        return function(*args, **kwargs)
    finally:
        _metal_jac.ENABLED = True


def assert_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    scale = expected.abs().max().item()
    difference = (actual - expected).abs().max().item()
    assert difference <= RELATIVE_TOLERANCE * scale


@pytest.fixture
def count_metal(monkeypatch):
    calls = []
    apply = _metal_jac.apply

    def spy(*args, **kwargs):
        calls.append(1)
        return apply(*args, **kwargs)
    monkeypatch.setattr(_metal_jac, 'apply', spy)
    return calls


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('channels, hess_components', LAYOUTS)
@pytest.mark.parametrize('batch', [0, 2])
def test_jg_jhj_equal_torch_path(count_metal, shape, channels,
                                 hess_components, batch):
    jac, grad, hess = make_inputs(shape, channels, hess_components, batch)
    dim = {'dim': 3} if batch else {}
    expected_g = torch_path(regutils.jg, jac, grad, **dim)
    expected_h = torch_path(regutils.jhj, jac, hess, **dim)
    assert count_metal == []

    actual_g = regutils.jg(jac, grad, **dim)
    actual_h = regutils.jhj(jac, hess, **dim)
    assert len(count_metal) == 2
    assert_close(actual_g, expected_g)
    assert_close(actual_h, expected_h)

    count_metal.clear()
    both_g, both_h = regutils.jg_jhj(jac, grad, hess, **dim)
    assert len(count_metal) == 1
    assert both_g is not None and both_h is not None
    assert_close(both_g, expected_g)
    assert_close(both_h, expected_h)
    spatial_dims = [*([batch] if batch else []), *shape]
    assert tuple(both_g.shape) == (*spatial_dims, 3)
    assert tuple(both_h.shape) == (*spatial_dims, 6)


def test_jg_jhj_without_hessian_gives_none(count_metal):
    jac, grad, _ = make_inputs((5, 6, 7), 3, 6, 0)
    expected_g = torch_path(regutils.jg, jac, grad)
    both_g, both_h = regutils.jg_jhj(jac, grad, None)
    assert both_h is None
    assert len(count_metal) == 1
    assert_close(both_g, expected_g)


def test_jhj_is_exact_on_a_hand_worked_voxel():
    # K=2, D=3, one voxel: J = [[1, 2], [3, 4], [5, 6]] (rows = output
    # axes d, columns = channels k), H = [[2, 1], [1, 3]] stored as
    # [h00, h11, h01] = [2, 3, 1]. J H J' =
    # row d: J_d H = [2a+b, a+3b] with J_d = (a, b)
    #   d0: (4, 7)  d1: (10, 15)  d2: (16, 23)
    # out_de = (J_d H) . J_e : 00 = 4+14 = 18, 11 = 30+60 = 90,
    # 22 = 80+138 = 218, 01 = 12+28 = 40, 02 = 20+42 = 62, 12 = 50+90 = 140
    jac = torch.tensor([[1., 3., 5.], [2., 4., 6.]], device='mps')
    jac = jac.reshape(2, 1, 1, 1, 3)
    hess = torch.tensor([2., 3., 1.], device='mps').reshape(3, 1, 1, 1)
    out = regutils.jhj(jac, hess)
    assert out is not None
    expected = torch.tensor([18., 90., 218., 40., 62., 140.]).reshape(1, 1, 1, 6)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('hess_components', [None, 6])
def test_fused_jacobian_equals_grid_jacobian(count_metal, shape,
                                             hess_components):
    generator = torch.Generator().manual_seed(1)
    disp = torch.randn([*shape, 3], generator=generator).to('mps')
    grad = torch.randn([3, *shape], generator=generator).to('mps')
    hess = None
    if hess_components is not None:
        hess = torch.randn([6, *shape], generator=generator).to('mps')

    # what the registration code did before: dense Jacobian, then products
    dense = spatial.grid_jacobian(disp, type='disp')
    dense = dense.movedim(-2, 0)
    expected_g = torch_path(regutils.jg, dense, grad)
    expected_h = None
    if hess is not None:
        expected_h = torch_path(regutils.jhj, dense, hess)

    lazy = _metal_jac.DispJacobian(disp)
    actual_g, actual_h = regutils.jg_jhj(lazy, grad, hess)
    assert len(count_metal) == 1
    assert_close(actual_g, expected_g)
    if hess is None:
        assert actual_h is None
    else:
        assert_close(actual_h, expected_h)


def test_fused_jacobian_dense_matches_grid_jacobian():
    disp = torch.randn(7, 8, 9, 3).to('mps')
    expected = spatial.grid_jacobian(disp, type='disp').movedim(-2, 0)
    assert torch.equal(_metal_jac.DispJacobian(disp).dense().cpu(),
                       expected.cpu())


def test_fused_jacobian_on_torch_path_uses_dense_jacobian(count_metal):
    # kernel switched off: the lazy Jacobian is made dense, same result
    generator = torch.Generator().manual_seed(2)
    disp = torch.randn([6, 7, 8, 3], generator=generator).to('mps')
    grad = torch.randn([3, 6, 7, 8], generator=generator).to('mps')
    hess = torch.randn([6, 6, 7, 8], generator=generator).to('mps')
    dense = spatial.grid_jacobian(disp, type='disp').movedim(-2, 0)
    expected = torch_path(regutils.jg_jhj, dense, grad, hess)
    actual = torch_path(regutils.jg_jhj, _metal_jac.DispJacobian(disp),
                        grad, hess)
    assert count_metal == []
    assert_close(actual[0], expected[0])
    assert_close(actual[1], expected[1])


def test_other_cases_keep_the_torch_path(count_metal):
    # cpu, float64, a tensor that needs gradients, 2D, more channels than
    # the kernel handles
    cases = []
    cases.append(make_inputs((5, 6, 7), 3, 6, 0, device='cpu'))
    cases.append(make_inputs((5, 6, 7), 3, 6, 0, device='cpu',
                             dtype=torch.float64))
    jac, grad, hess = make_inputs((5, 6, 7), 3, 6, 0)
    cases.append([jac.clone().requires_grad_(), grad, hess])
    jac2 = torch.randn(3, 6, 7, 2, device='mps')
    grad2 = torch.randn(3, 6, 7, device='mps')
    hess2 = torch.randn(6, 6, 7, device='mps')
    cases.append([jac2, grad2, hess2])
    cases.append(make_inputs((5, 6, 7), _metal_jac.MAX_CHANNELS + 1, 1, 0))
    for jac, grad, hess in cases:
        regutils.jg(jac, grad)
        regutils.jhj(jac, hess)
        regutils.jg_jhj(jac, grad, hess)
    assert count_metal == []

    # three spatial-looking axes but a 2D lattice with a batch axis: the
    # caller says dim=2, the kernel is for dim=3 only
    jac, grad, hess = make_inputs((6, 7), 3, 6, 2)
    jac = jac.reshape(2, 3, 6, 7, 3)
    regutils.jg(jac, grad, dim=2)
    regutils.jhj(jac, hess, dim=2)
    assert count_metal == []

    # a gradient that needs gradients keeps jg on the torch path; a Hessian
    # that does, jhj
    jac, grad, hess = make_inputs((5, 6, 7), 3, 6, 0)
    regutils.jg(jac, grad.clone().requires_grad_())
    regutils.jhj(jac, hess.clone().requires_grad_())
    assert count_metal == []


def test_no_hessian_or_no_gradient_in_the_single_functions():
    jac, grad, _ = make_inputs((5, 6, 7), 3, 6, 0)
    assert regutils.jhj(jac, None) is None
    assert regutils.jg(jac, None) is None
