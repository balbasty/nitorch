"""The fused forward operator of the grid solver: the Metal kernel
`stencil_plus_symmatvec` computes factor * L x + H x in one pass, where L is
the periodic regulariser stencil and H the per-voxel symmetric Hessian
(6 components: a00, a11, a22, a01, a02, a12). It must equal the unfused
operator (stencil kernel, then sym_matvec), and it must only run where the
unfused path would also use the Metal stencil."""
import pytest
import torch
from nitorch.core.linalg import sym_matvec
from nitorch.spatial import _metal_stencil, _regularisers, _solvers, solve_grid_fmg

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

PENALTY = dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2))
SHAPES = [(5, 6, 7), (16, 19, 16), (31, 37, 31)]
# float32 sums in another order: relative to the largest output value
RELATIVE_TOLERANCE = 1e-5


def random_hessian(shape, device='mps', dtype=torch.float32):
    """Diagonally dominant H with small, different off-diagonal parts."""
    h = torch.rand(*shape, 6, device=device, dtype=dtype) * 0.2 - 0.1
    h[..., :3] += 1.0
    return h


def make_fmg(h, g, **options):
    parameters = dict(PENALTY, voxel_size=[1.0, 1.5, 2.5], factor=1.0,
                      bound='dft', optim='cg')
    parameters.update(options)
    fmg = _solvers._GridFMG(**parameters)
    fmg.set_data(h, g)
    return fmg


def forward_unfused(fmg, x, level=0):
    _metal_stencil.FUSED_ENABLED = False
    try:
        return fmg.forward[level](x)
    finally:
        _metal_stencil.FUSED_ENABLED = True


def relative_difference(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.fixture
def count_fused(monkeypatch):
    calls = []
    original = _metal_stencil.apply_plus_symmatvec

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(_metal_stencil, 'apply_plus_symmatvec', spy)
    return calls


@pytest.mark.parametrize('factor', [1.0, 2.5])
@pytest.mark.parametrize('shape', SHAPES)
def test_fused_equals_unfused(shape, factor, count_fused):
    torch.manual_seed(0)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    x = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g, factor=factor)
    before = x.clone()
    expected = forward_unfused(fmg, x)
    assert count_fused == []
    actual = fmg.forward[0](x)
    assert len(count_fused) == 1
    assert torch.equal(x, before)
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


def test_fused_matches_hand_formula(count_fused):
    """Off-diagonal components must land on the right channels: compare with
    an explicit H x built from the six components."""
    torch.manual_seed(1)
    shape = (5, 6, 7)
    h = random_hessian(shape)
    h[..., 3:] *= 5   # make the off-diagonal parts matter
    g = torch.randn(*shape, 3, device='mps')
    x = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g)
    zero_h = make_fmg(torch.zeros_like(h), g)
    regulariser = zero_h.forward[0](x)
    full = torch.zeros(*shape, 3, 3, device='mps')
    full[..., 0, 0], full[..., 1, 1], full[..., 2, 2] = h[..., 0], h[..., 1], h[..., 2]
    full[..., 0, 1] = full[..., 1, 0] = h[..., 3]
    full[..., 0, 2] = full[..., 2, 0] = h[..., 4]
    full[..., 1, 2] = full[..., 2, 1] = h[..., 5]
    expected = regulariser + (full @ x.unsqueeze(-1)).squeeze(-1)
    actual = fmg.forward[0](x)
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


def test_fused_coarse_levels(count_fused):
    torch.manual_seed(2)
    shape = (17, 16, 15)
    fmg = make_fmg(random_hessian(shape), torch.randn(*shape, 3, device='mps'))
    assert len(fmg.forward) > 1
    for level in range(len(fmg.forward)):
        x = torch.randn(*fmg.pyrn[level], 3, device='mps')
        expected = forward_unfused(fmg, x, level)
        actual = fmg.forward[level](x)
        assert relative_difference(actual, expected) < RELATIVE_TOLERANCE
    assert len(count_fused) == len(fmg.forward)


def test_kernel_with_batch():
    """A batch of two fields, each with its own Hessian."""
    torch.manual_seed(6)
    shape = (2, 9, 8, 7)
    h = random_hessian(shape)
    x = torch.randn(*shape, 3, device='mps')
    stencil = _regularisers._grid_stencil(3, **PENALTY, voxel_size=[1.0, 1.5, 2.5],
                                          dtype=torch.float32, device='mps')
    assert _metal_stencil.can_use_fused(stencil, h, x, 1.5)
    actual = _metal_stencil.apply_plus_symmatvec(stencil, h, x, 1.5)
    expected = stencil(x) * 1.5 + sym_matvec(h, x)
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


def test_cpu_keeps_unfused_path(count_fused):
    torch.manual_seed(3)
    shape = (6, 7, 6)
    h = random_hessian(shape, device='cpu')
    g = torch.randn(*shape, 3)
    fmg = make_fmg(h, g)
    fmg.forward[0](torch.randn(*shape, 3))
    assert count_fused == []


def test_float64_keeps_unfused_path(count_fused):
    """mps has no float64: a float64 problem lives on the cpu."""
    torch.manual_seed(4)
    shape = (6, 7, 6)
    h = random_hessian(shape, device='cpu', dtype=torch.float64)
    g = torch.randn(*shape, 3, dtype=torch.float64)
    fmg = make_fmg(h, g)
    fmg.forward[0](torch.randn(*shape, 3, dtype=torch.float64))
    assert count_fused == []


def test_non_periodic_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g, bound='dct2')
    fmg.forward[0](torch.randn(*shape, 3, device='mps'))
    assert count_fused == []


def test_weights_keep_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    fmg = _solvers._GridFMG(**PENALTY, voxel_size=1.0, bound='dft', optim='cg')
    fmg.set_data(h, g, weights=torch.rand(*shape, device='mps') + 0.5)
    fmg.forward[0](torch.randn(*shape, 3, device='mps'))
    assert count_fused == []


def test_tensor_factor_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g, factor=torch.tensor([2.0, 2.0, 2.0], device='mps'))
    fmg.forward[0](torch.randn(*shape, 3, device='mps'))
    assert count_fused == []


def test_gradient_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g)
    x = torch.randn(*shape, 3, device='mps', requires_grad=True)
    fmg.forward[0](x).sum().backward()
    assert count_fused == []


def test_flag_off_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    fmg = make_fmg(random_hessian(shape), torch.randn(*shape, 3, device='mps'))
    forward_unfused(fmg, torch.randn(*shape, 3, device='mps'))
    assert count_fused == []


def test_whole_solve_matches_unfused(count_fused):
    torch.manual_seed(5)
    shape = (31, 37, 31)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    options = dict(PENALTY, factor=1.0, voxel_size=[1.0, 1.0, 1.0],
                   nb_iter=2, nb_cycles=2, optim='cg')
    fused = solve_grid_fmg(h.clone(), g.clone(), **options)
    assert len(count_fused) > 0
    _metal_stencil.FUSED_ENABLED = False
    try:
        unfused = solve_grid_fmg(h.clone(), g.clone(), **options)
    finally:
        _metal_stencil.FUSED_ENABLED = True
    assert relative_difference(fused, unfused) < 1e-4
