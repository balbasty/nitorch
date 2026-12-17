"""The stencil kernels compute several consecutive z voxels per thread and
read their weights from constant memory. They must still equal the torch
path, on grids whose z size does and does not divide the run length, with
batches, and at the periodic edges."""
import pytest
import torch
from nitorch.core.linalg import sym_matvec
from nitorch.core._linalg_sym import sym_solve
from nitorch.spatial import _metal_cg, _metal_stencil, _regularisers

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

PENALTY = dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2))
# nz = 7, 16, 37, 9 and 1..3 (smaller than the 2-voxel taps and the run)
SHAPES = [(5, 6, 7), (16, 19, 16), (31, 37, 31), (33, 17, 9), (4, 3, 2), (3, 3, 1)]
BATCH = 2
RELATIVE_TOLERANCE = 1e-5


def make_stencil():
    return _regularisers._grid_stencil(3, **PENALTY, voxel_size=[1.0, 1.5, 2.5],
                                       dtype=torch.float32, device='mps')


def random_hessian(shape):
    h = torch.rand(*shape, 6, device='mps') * 0.2 - 0.1
    h[..., :3] += 1.0
    return h


def relative_difference(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def torch_stencil(stencil, x):
    _metal_stencil.ENABLED = False
    try:
        return stencil(x)
    finally:
        _metal_stencil.ENABLED = True


@pytest.mark.parametrize('shape', SHAPES)
def test_stencil_kernel_equals_torch(shape):
    torch.manual_seed(0)
    stencil = make_stencil()
    x = torch.randn(BATCH, *shape, 3, device='mps')
    expected = torch_stencil(stencil, x)
    actual = _metal_stencil.apply(stencil, x)
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('shape', SHAPES)
def test_fused_kernel_equals_torch(shape):
    torch.manual_seed(1)
    stencil = make_stencil()
    x = torch.randn(BATCH, *shape, 3, device='mps')
    h = random_hessian((BATCH, *shape))
    expected = 1.5 * torch_stencil(stencil, x) + sym_matvec(h, x)
    actual = _metal_stencil.apply_plus_symmatvec(stencil, h, x, 1.5)
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('shape', SHAPES)
def test_cg_start_kernel_equals_torch(shape):
    torch.manual_seed(2)
    stencil = make_stencil()
    x = torch.randn(BATCH, *shape, 3, device='mps')
    b = torch.randn(BATCH, *shape, 3, device='mps')
    h = random_hessian((BATCH, *shape))
    h_smo = random_hessian((BATCH, *shape))
    r, p, rz = _metal_cg.start(stencil, h, h_smo, 1.5, b, x)
    r_expected = b - (1.5 * torch_stencil(stencil, x) + sym_matvec(h, x))
    z_expected = sym_solve(h_smo, r_expected, fallback=True)
    assert relative_difference(r, r_expected) < RELATIVE_TOLERANCE
    assert relative_difference(p, z_expected) < RELATIVE_TOLERANCE
    product = (r_expected * z_expected).sum().item()
    assert abs(rz.item() - product) < 1e-4 * abs(product)


def test_every_voxel_is_written_once():
    """An impulse at each z position reaches exactly its stencil support: a
    skipped or doubled voxel at a run boundary changes the sum."""
    stencil = make_stencil()
    shape = (3, 3, 11)
    for iz in range(shape[2]):
        x = torch.zeros(1, *shape, 3, device='mps')
        x[0, 1, 1, iz, 0] = 1.0
        expected = torch_stencil(stencil, x)
        actual = _metal_stencil.apply(stencil, x)
        assert (actual - expected).abs().max().item() < 1e-5 * expected.abs().max().item()
