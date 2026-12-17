"""The Metal kernel for one scaling-and-squaring step of `exp_backward`
(`_metal_svf`): Jacobian of the velocity, |det|, the pulls of gradient,
Hessian and velocity at Id + v, the push forward and the squaring, fused.

It must give the same result as the torch loop of `exp_backward` (float32
rounding only), with and without a Hessian, for batches, the inverse, and
grids smaller than the stencil, and leave its inputs alone."""
import pytest
import torch
from nitorch.spatial import _metal_svf, _svf

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# float32, eight compounding steps, relative to the largest value
RELATIVE_TOLERANCE = 1e-4


def smooth_velocity(lead, amplitude, seed=0):
    """A smooth random field of `amplitude` voxels (folds stay rare)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(*lead, 3, generator=g)
    spatial = lead[-3:]
    v = v.reshape(-1, *spatial, 3).movedim(-1, 1)
    for _ in range(3):
        for axis in (2, 3, 4):
            v = (v + v.roll(1, axis) + v.roll(-1, axis)) / 3
    v = v.movedim(1, -1).reshape(*lead, 3)
    return (amplitude * v / v.abs().max()).to('mps')


def torch_path(*args, **kwargs):
    _metal_svf.ENABLED = False
    try:
        return _svf.exp_backward(*args, **kwargs)
    finally:
        _metal_svf.ENABLED = True


def relative_difference(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.fixture
def count_metal(monkeypatch):
    calls = []
    step = _metal_svf.backward_step

    def spy(*args):
        calls.append(1)
        return step(*args)
    monkeypatch.setattr(_metal_svf, 'backward_step', spy)
    return calls


@pytest.mark.parametrize('lead, amplitude', [
    ((61, 73, 61), 8.0),
    ((9, 7, 6), 3.0),
    ((2, 9, 7, 6), 3.0),
    ((2, 3, 2), 1.5),
    ((1, 2, 1), 0.7),
])
@pytest.mark.parametrize('inverse', [False, True])
def test_metal_equals_torch_path(lead, amplitude, inverse, count_metal):
    vel = smooth_velocity(lead, amplitude)
    g = torch.Generator().manual_seed(1)
    grad = torch.randn(*lead, 3, generator=g).to('mps')
    hess = torch.rand(*lead, 6, generator=g).to('mps')
    hess[..., :3] += 1
    inputs = [t.clone() for t in (vel, grad, hess)]
    expected = torch_path(vel, grad, hess, steps=8, inverse=inverse)
    actual = _svf.exp_backward(vel, grad, hess, steps=8, inverse=inverse)
    assert len(count_metal) == 8
    for before, after in zip(inputs, (vel, grad, hess)):
        assert torch.equal(before, after)
    for a, e in zip(actual, expected):
        assert a.shape == e.shape
        assert relative_difference(a, e) < RELATIVE_TOLERANCE


def test_metal_folding_field(count_metal):
    """A rough field folds in the late (large) squaring steps: there the
    Jacobian determinant is negative and |det| must be used."""
    g = torch.Generator().manual_seed(2)
    vel = (8 * torch.randn(9, 7, 6, 3, generator=g)).to("mps")
    jac = _svf._disp_jacobian(vel)
    assert (torch.linalg.det(jac.cpu()) < 0).any()
    grad = torch.randn(9, 7, 6, 3, generator=g).to('mps')
    hess = torch.rand(9, 7, 6, 6, generator=g).to('mps')
    expected = torch_path(vel, grad, hess, steps=8)
    actual = _svf.exp_backward(vel, grad, hess, steps=8)
    assert len(count_metal) == 8
    for a, e in zip(actual, expected):
        assert relative_difference(a, e) < RELATIVE_TOLERANCE


def test_metal_without_hessian(count_metal):
    vel = smooth_velocity((9, 7, 6), 3.0)
    grad = torch.randn(9, 7, 6, 3, device='mps')
    expected = torch_path(vel, grad, steps=8)
    actual = _svf.exp_backward(vel, grad, steps=8)
    assert len(count_metal) == 8
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('case', ['dct2', 'cpu', '2d', 'grad'])
def test_other_cases_keep_torch_path(case, count_metal):
    if case == 'dct2':
        vel = smooth_velocity((6, 5, 4), 1.0)
        _svf.exp_backward(vel, torch.randn_like(vel), bound='dct2')
    elif case == 'cpu':
        vel = smooth_velocity((6, 5, 4), 1.0).cpu()
        _svf.exp_backward(vel, torch.randn_like(vel))
    elif case == '2d':
        vel = torch.randn(6, 5, 2, device='mps')
        _svf.exp_backward(vel, torch.randn_like(vel))
    else:
        # exp_backward itself refuses such inputs (its finite differences
        # write with out=), so ask the gate directly
        vel = smooth_velocity((6, 5, 4), 1.0).requires_grad_()
        assert not _metal_svf.can_use(vel, torch.randn_like(vel), None,
                                      'dft', 'linear')
    assert count_metal == []


@pytest.mark.parametrize('ny, rows', [
    (1, 1), (7, 7), (33, 33), (34, 17), (37, 32), (66, 33), (70, 14),
    (132, 33), (264, 33), (73, 32),
])
def test_y_block_rows(ny, rows):
    assert _metal_svf.y_block_rows(ny) == rows


@pytest.mark.parametrize('lead', [
    (4, 33, 3), (3, 34, 3), (3, 37, 3), (2, 4, 70, 3), (5, 66, 2),
])
def test_y_blocks_with_and_without_padded_rows(lead, count_metal):
    """Rows per block that divide ny, and padded rows when none does."""
    vel = smooth_velocity(lead, 2.0)
    g = torch.Generator().manual_seed(3)
    grad = torch.randn(*lead, 3, generator=g).to('mps')
    hess = torch.rand(*lead, 6, generator=g).to('mps')
    hess[..., :3] += 1
    expected = torch_path(vel, grad, hess, steps=3)
    actual = _svf.exp_backward(vel, grad, hess, steps=3)
    assert len(count_metal) == 3
    for a, e in zip(actual, expected):
        assert relative_difference(a, e) < RELATIVE_TOLERANCE
