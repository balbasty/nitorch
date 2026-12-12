"""On mps the grid multigrid solver stops coarsening before levels whose
largest side is below 4 voxels (2x3x2, 1x2x1, ...): each costs about 10 ms
of fixed GPU overhead per solve, and they change the solution by less than
2e-9 (relative, float64, on register's captured 3 mm solves).

These tests check the pyramid shapes on mps and on the CPU, and that the
mps solve equals the CPU solve with all levels."""
import pytest
import torch
from nitorch.spatial import _solvers, solve_grid_fmg

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# register's default penalties at 3 mm
PENALTY = dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2),
               factor=1e-3, voxel_size=[3.0, 3.0, 3.0], bound='dft')
# float32 on the GPU against float64 on the CPU
RELATIVE_TOLERANCE = 1e-4


def problem(shape, device, dtype=torch.float32, seed=0):
    """A positive-definite Gauss-Newton-like Hessian (diagonal plus small
    off-diagonal terms) and a smooth-ish gradient."""
    g = torch.Generator().manual_seed(seed)
    diag = torch.rand(*shape, 3, generator=g, dtype=torch.float64) + 0.1
    off = 0.02 * torch.randn(*shape, 3, generator=g, dtype=torch.float64)
    hessian = torch.cat([diag, off], -1)
    gradient = torch.randn(*shape, 3, generator=g, dtype=torch.float64)
    return (hessian.to(device=device, dtype=dtype),
            gradient.to(device=device, dtype=dtype))


def pyramid_shapes(shape, device):
    hessian, gradient = problem(shape, device)
    fmg = _solvers._GridFMG(**PENALTY)
    fmg.set_data(hessian, gradient)
    return [tuple(n) for n in fmg.pyrn]


@pytest.mark.parametrize('shape, coarsest', [
    ((61, 73, 61), (4, 5, 4)),
    ((31, 37, 31), (4, 5, 4)),
    ((16, 19, 16), (4, 5, 4)),
    ((8, 7, 8), (4, 4, 4)),
    ((7, 6, 7), (4, 3, 4)),
    ((6, 5, 6), (6, 5, 6)),
    ((20, 14), (5, 4)),
])
def test_mps_pyramid_stops_at_four_voxels(shape, coarsest):
    """The coarsest level is the last one whose largest side is >= 4."""
    assert pyramid_shapes(shape, 'mps')[-1] == coarsest


def test_cpu_pyramid_unchanged():
    assert pyramid_shapes((16, 19, 16), 'cpu')[-1] == (1, 2, 1)


@pytest.mark.parametrize('shape', [(31, 37, 31), (16, 19, 16)])
def test_mps_solve_equals_cpu_solve(shape):
    hessian, gradient = problem(shape, 'cpu', torch.float64)
    expected = solve_grid_fmg(hessian, gradient, **PENALTY)
    actual = solve_grid_fmg(hessian.float().to('mps'),
                            gradient.float().to('mps'), **PENALTY)
    difference = (actual.cpu().double() - expected).norm() / expected.norm()
    assert difference.item() < RELATIVE_TOLERANCE
