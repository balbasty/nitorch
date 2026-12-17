"""The fused conjugate-gradient steps of the grid solver on mps.

`nitorch.spatial._metal_cg` replaces the separate passes of `cg` (residual
update, preconditioner, inner product, direction update) by three Metal
kernels. The result must equal the unfused mps path up to float32 rounding
(the sums are taken in another order), and the fused path must only run
where `cg` would give the same answer: float32 on mps, the periodic stencil
forward, the per-voxel 3x3 positive-definite preconditioner, tolerance 0.
"""
import pytest
import torch
from nitorch.core import optim
from nitorch.core._linalg_sym import sym_solve
from nitorch.core.linalg import sym_matvec
from nitorch.spatial import _metal_cg, _regularisers, _solvers, solve_grid_fmg

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

PENALTY = dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2))
VOXEL_SIZE = [1.0, 1.5, 2.5]
# 512 voxels is a whole number of threadgroups, the others are not
SHAPES = [(5, 6, 7), (8, 8, 8), (16, 19, 16), (31, 37, 31)]
KERNEL_TOLERANCE = 1e-5
SOLVE_TOLERANCE = 1e-4


def random_hessian(shape, device='mps', dtype=torch.float32):
    """Diagonally dominant (so positive-definite) H, 6 components per voxel."""
    h = torch.rand(*shape, 6, device=device, dtype=dtype) * 0.2 - 0.1
    h[..., :3] += 1.0
    return h


def make_fmg(h, g, **options):
    parameters = dict(PENALTY, voxel_size=VOXEL_SIZE, factor=1.0,
                      bound='dft', optim='cg')
    parameters.update(options)
    fmg = _solvers._GridFMG(**parameters)
    fmg.set_data(h, g)
    return fmg


def relative_difference(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def make_stencil(dtype=torch.float32, device='mps'):
    return _regularisers._grid_stencil(3, **PENALTY, voxel_size=VOXEL_SIZE,
                                       dtype=dtype, device=device)


def scalar(value):
    return torch.tensor(value, dtype=torch.float32, device='mps')


@pytest.fixture
def count_fused(monkeypatch):
    """Calls of the fused cg, counted."""
    calls = []
    original = _metal_cg.cg_fused

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(_metal_cg, 'cg_fused', spy)
    return calls


@pytest.fixture
def flag_off():
    """Switch the fused path off for the test, then on again."""
    _metal_cg.ENABLED = False
    yield
    _metal_cg.ENABLED = True


def solve_with_flag_off(h, g, **options):
    _metal_cg.ENABLED = False
    try:
        return solve_grid_fmg(h.clone(), g.clone(), **options)
    finally:
        _metal_cg.ENABLED = True


# ---------------------------------------------------------------------------
# the three kernels, one by one
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', SHAPES)
def test_start_kernel(shape):
    """r = b - (factor L x + H x), z = M^-1 r, p = z, sum of r.z."""
    torch.manual_seed(0)
    h = random_hessian(shape)
    h_smo = random_hessian(shape)
    b = torch.randn(*shape, 3, device='mps')
    x = torch.randn(*shape, 3, device='mps')
    stencil = make_stencil()
    b_before, x_before = b.clone(), x.clone()

    r, p, rz = _metal_cg.start(stencil, h, h_smo, 1.5, b, x)

    r_expected = b - (stencil(x) * 1.5 + sym_matvec(h, x))
    z_expected = sym_solve(h_smo, r_expected, fallback=True)
    assert r.shape == b.shape and p.shape == b.shape
    assert relative_difference(r, r_expected) < KERNEL_TOLERANCE
    assert relative_difference(p, z_expected) < KERNEL_TOLERANCE
    assert abs(rz.item() - (r_expected * z_expected).sum().item()) \
        < 1e-4 * abs((r_expected * z_expected).sum().item())
    assert rz.dim() == 0
    assert torch.equal(b, b_before) and torch.equal(x, x_before)
    assert p.data_ptr() != r.data_ptr()


@pytest.mark.parametrize('shape', SHAPES)
def test_residual_kernel(shape):
    """r -= alpha Ap in place, z = M^-1 r, sum of r.z."""
    torch.manual_seed(1)
    h_smo = random_hessian(shape)
    r = torch.randn(*shape, 3, device='mps')
    ap = torch.randn(*shape, 3, device='mps')
    alpha = scalar(0.37)
    ap_before = ap.clone()
    r_expected = r - 0.37 * ap
    z_expected = sym_solve(h_smo, r_expected, fallback=True)
    r_address = r.data_ptr()

    z, rz = _metal_cg.update_residual(r, ap, alpha, h_smo)

    assert r.data_ptr() == r_address
    assert relative_difference(r, r_expected) < KERNEL_TOLERANCE
    assert relative_difference(z, z_expected) < KERNEL_TOLERANCE
    expected_rz = (r_expected * z_expected).sum().item()
    assert abs(rz.item() - expected_rz) < 1e-4 * abs(expected_rz)
    assert torch.equal(ap, ap_before)


@pytest.mark.parametrize('shape', SHAPES)
def test_direction_kernel(shape):
    """x += alpha p (the old p), then p = z + beta p, both in place."""
    torch.manual_seed(2)
    x = torch.randn(*shape, 3, device='mps')
    p = torch.randn(*shape, 3, device='mps')
    z = torch.randn(*shape, 3, device='mps')
    alpha, beta = scalar(-0.8), scalar(0.45)
    x_expected = x + (-0.8) * p
    p_expected = z + 0.45 * p
    z_before = z.clone()

    _metal_cg.update_direction(x, p, z, alpha, beta)

    assert relative_difference(x, x_expected) < KERNEL_TOLERANCE
    assert relative_difference(p, p_expected) < KERNEL_TOLERANCE
    assert torch.equal(z, z_before)


def test_precond_falls_back_to_diagonal():
    """A block with det <= 0 divides by the diagonal, as sym_solve(fallback=True) does."""
    shape = (4, 5, 6)
    h_smo = random_hessian(shape)
    h_smo[1, 2, 3] = torch.tensor([1.0, 1.0, 1.0, 2.0, 0.0, 0.0], device='mps')
    r = torch.randn(*shape, 3, device='mps')
    ap = torch.zeros_like(r)
    expected = sym_solve(h_smo, r, fallback=True)
    z, _ = _metal_cg.update_residual(r, ap, scalar(0.0), h_smo)
    assert relative_difference(z, expected) < KERNEL_TOLERANCE
    assert torch.allclose(z[1, 2, 3], r[1, 2, 3] / h_smo[1, 2, 3, :3])


# ---------------------------------------------------------------------------
# the whole cg
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('max_iter', [1, 2, 3])
@pytest.mark.parametrize('with_start', [False, True])
def test_cg_fused_equals_cg(max_iter, with_start):
    torch.manual_seed(3)
    shape = (16, 19, 16)
    h = random_hessian(shape)
    h_smo = h.clone()
    h_smo[..., :3] += 0.3
    b = torch.randn(*shape, 3, device='mps')
    x0 = torch.randn(*shape, 3, device='mps') if with_start else None
    stencil = make_stencil()

    def forward(v):
        return stencil(v).mul_(1.0).add_(sym_matvec(h, v))

    def precond(v):
        return sym_solve(h_smo, v, fallback=True)

    expected = optim.cg(forward, b, x=None if x0 is None else x0.clone(),
                        precond=precond, max_iter=max_iter, tolerance=0,
                        inplace=True)
    b_before = b.clone()
    actual = _metal_cg.cg_fused(stencil, h, h_smo, 1.0, b, x0, max_iter)

    assert actual.shape == b.shape
    assert torch.equal(b, b_before)
    assert relative_difference(actual, expected) < SOLVE_TOLERANCE


def test_cg_fused_without_start_accepts_non_contiguous_b():
    # zeros_like(b) would copy b's strides into x, which the kernels read
    # as contiguous
    torch.manual_seed(5)
    shape = (5, 6, 7)
    h = random_hessian(shape)
    b = torch.randn(3, *shape, device='mps').movedim(0, -1)
    assert not b.is_contiguous()
    stencil = make_stencil()

    def forward(v):
        return stencil(v).mul_(1.0).add_(sym_matvec(h, v))

    def precond(v):
        return sym_solve(h, v, fallback=True)

    expected = optim.cg(forward, b.contiguous(), precond=precond, max_iter=2,
                        tolerance=0, inplace=True)
    actual = _metal_cg.cg_fused(stencil, h, h, 1.0, b, None, 2)
    assert relative_difference(actual, expected) < SOLVE_TOLERANCE


def test_cg_fused_changes_x0_in_place_like_cg():
    torch.manual_seed(4)
    shape = (6, 7, 6)
    h = random_hessian(shape)
    b = torch.randn(*shape, 3, device='mps')
    x0 = torch.randn(*shape, 3, device='mps')
    x0_before = x0.clone()
    result = _metal_cg.cg_fused(make_stencil(), h, h.clone(), 1.0, b, x0, 2)
    assert result.data_ptr() == x0.data_ptr()
    assert not torch.equal(x0, x0_before)


@pytest.mark.parametrize('shape', [(16, 19, 16), (31, 37, 31)])
def test_solve_grid_fmg_equals_unfused(shape, count_fused):
    torch.manual_seed(5)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    options = dict(PENALTY, factor=1.0, voxel_size=VOXEL_SIZE,
                   nb_iter=2, nb_cycles=2, optim='cg')
    g_before = g.clone()

    fused = solve_grid_fmg(h.clone(), g, **options)
    assert len(count_fused) > 0
    n_fused = len(count_fused)
    unfused = solve_with_flag_off(h, g, **options)

    assert len(count_fused) == n_fused
    assert fused.shape == g.shape
    assert torch.equal(g, g_before)
    assert relative_difference(fused, unfused) < SOLVE_TOLERANCE


def test_fused_runs_at_every_level(count_fused):
    shape = (17, 16, 15)
    h = random_hessian(shape)
    g = torch.randn(*shape, 3, device='mps')
    fmg = make_fmg(h, g)
    assert len(fmg.forward) > 1
    fmg.solve()
    # the finest level and the coarser ones are all eligible
    assert len(count_fused) >= len(fmg.forward)


# ---------------------------------------------------------------------------
# where the fused path must not run
# ---------------------------------------------------------------------------

def test_cpu_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    make_fmg(random_hessian(shape, device='cpu'), torch.randn(*shape, 3)).solve()
    assert count_fused == []


def test_float64_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape, device='cpu', dtype=torch.float64)
    make_fmg(h, torch.randn(*shape, 3, dtype=torch.float64)).solve()
    assert count_fused == []


def test_other_preconditioner_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    calls = []

    def own_matsolve(h, x):
        calls.append(1)
        return sym_solve(h, x, fallback=True)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'), matsolve=own_matsolve).solve()
    assert len(calls) > 0
    assert count_fused == []


def test_other_matvec_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'),
             matvec=lambda hh, x: sym_matvec(hh, x)).solve()
    assert count_fused == []


def test_tolerance_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'), tolerance=1e-3).solve()
    assert count_fused == []


def test_verbose_keeps_unfused_path(count_fused, capsys):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'), verbose=2).solve()
    assert count_fused == []


def test_non_periodic_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'), bound='dct2').solve()
    assert count_fused == []


def test_weights_keep_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    fmg = _solvers._GridFMG(**PENALTY, voxel_size=1.0, bound='dft', optim='cg')
    fmg.set_data(h, torch.randn(*shape, 3, device='mps'),
                 weights=torch.rand(*shape, device='mps') + 0.5)
    fmg.solve()
    assert count_fused == []


def test_relax_keeps_unfused_path(count_fused):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps'), optim='relax').solve()
    assert count_fused == []


def test_flag_off_keeps_unfused_path(count_fused, flag_off):
    shape = (6, 7, 6)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps')).solve()
    assert count_fused == []


def test_can_use_edges():
    """can_use refuses what the kernels or cg would treat differently."""
    shape = (6, 7, 6)
    h = random_hessian(shape)
    b = torch.randn(*shape, 3, device='mps')
    stencil = make_stencil()
    start_x = torch.zeros(*shape, 3, device='mps')
    assert _metal_cg.can_use(stencil, h, h, 1.0, b, start_x, 2)
    assert _metal_cg.can_use(stencil, h, h, 1.0, b, None, 1)
    assert not _metal_cg.can_use(stencil, h, h, 1.0, b, start_x, 0)
    assert not _metal_cg.can_use(stencil, h, h, torch.ones(3, device='mps'), b,
                                 start_x, 2)
    assert not _metal_cg.can_use(stencil, h, h[..., :3], 1.0, b, start_x, 2)
    assert not _metal_cg.can_use(stencil, h, h, 1.0, b, start_x[..., :2], 2)
    assert not _metal_cg.can_use(stencil, h, h, 1.0, b.cpu(), start_x, 2)


def test_non_contiguous_x0_is_solved_in_a_copy():
    """The prolonged start of the multigrid solver is a permuted view: the
    fused cg solves from its values and returns a new contiguous tensor."""
    torch.manual_seed(7)
    shape = (9, 8, 7)
    h = random_hessian(shape)
    b = torch.randn(*shape, 3, device='mps')
    x0 = torch.randn(3, *shape, device='mps').permute(1, 2, 3, 0)
    assert not x0.is_contiguous()
    x0_before = x0.clone()
    stencil = make_stencil()
    expected = _metal_cg.cg_fused(stencil, h, h, 1.0, b, x0.contiguous().clone(), 2)
    actual = _metal_cg.cg_fused(stencil, h, h, 1.0, b, x0, 2)
    assert actual.is_contiguous() and actual.shape == b.shape
    assert torch.equal(x0, x0_before)
    assert relative_difference(actual, expected) < KERNEL_TOLERANCE


def test_every_cg_of_a_solve_is_fused(count_fused, monkeypatch):
    """No level is refused (a refusal would fall back silently): one fused
    call per cg call."""
    shape = (31, 37, 31)
    cg_calls = []
    original = optim.cg

    def spy(*args, **kwargs):
        cg_calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(optim, 'cg', spy)
    h = random_hessian(shape)
    make_fmg(h, torch.randn(*shape, 3, device='mps')).solve()
    assert len(count_fused) > 0
    assert cg_calls == []


@pytest.mark.parametrize('shape', [(5, 24, 6), (3, 36, 5), (2, 70, 3)])
def test_start_kernel_with_y_blocks(shape):
    """Grids whose y size gives blocks of rows in the thread order."""
    torch.manual_seed(1)
    h = random_hessian(shape)
    h_smo = random_hessian(shape)
    b = torch.randn(*shape, 3, device='mps')
    x = torch.randn(*shape, 3, device='mps')
    stencil = make_stencil()
    r, p, rz = _metal_cg.start(stencil, h, h_smo, 1.5, b, x)
    r_expected = b - (stencil(x) * 1.5 + sym_matvec(h, x))
    z_expected = sym_solve(h_smo, r_expected, fallback=True)
    assert relative_difference(r, r_expected) < KERNEL_TOLERANCE
    assert relative_difference(p, z_expected) < KERNEL_TOLERANCE
