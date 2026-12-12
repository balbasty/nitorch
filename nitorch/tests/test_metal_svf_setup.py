"""The Metal kernel for the setup of `exp_backward` (`_metal_svf.backward_setup`):
scaling of the velocity, its Jacobian by central differences (periodic) and
the per-voxel 3x3 solve that rotates the gradient before the squaring loop.

It must give the same result as the torch setup (float32 rounding only), and
run only for 3D float32 mps fields with the dft boundary."""
import pytest
import torch
from nitorch.spatial import _metal_svf, _svf

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

RELATIVE_TOLERANCE = 1e-5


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


def rough_velocity(lead, amplitude, seed=2):
    """An unsmoothed random field: folds, so |det| matters."""
    g = torch.Generator().manual_seed(seed)
    return (amplitude * torch.randn(*lead, 3, generator=g)).to('mps')


def run(vel, grad, hess, setup_enabled, **kwargs):
    _metal_svf.SETUP_ENABLED = setup_enabled
    try:
        args = [grad] if hess is None else [grad, hess]
        return _svf.exp_backward(vel, *args, **kwargs)
    finally:
        _metal_svf.SETUP_ENABLED = True


def assert_close(actual, expected):
    scale = expected.abs().max().item()
    difference = (actual - expected).abs().max().item()
    assert difference <= RELATIVE_TOLERANCE * scale + 1e-6


@pytest.fixture
def count_setup(monkeypatch):
    calls = []
    setup = _metal_svf.backward_setup

    def spy(*args):
        calls.append(1)
        return setup(*args)
    monkeypatch.setattr(_metal_svf, 'backward_setup', spy)
    return calls


@pytest.mark.parametrize('lead', [(5, 6, 7), (16, 19, 16), (31, 37, 31),
                                  (2, 6, 5, 4)])
@pytest.mark.parametrize('with_hess', [False, True])
@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('rotate_grad', [False, True])
@pytest.mark.parametrize('rough', [False, True])
def test_setup_kernel_equals_torch_setup(lead, with_hess, inverse,
                                         rotate_grad, rough, count_setup):
    if rough:
        vel = rough_velocity(lead, 8.0)
    else:
        vel = smooth_velocity(lead, 0.5)
    g = torch.Generator().manual_seed(1)
    grad = torch.randn(*lead, 3, generator=g).to('mps')
    hess = None
    if with_hess:
        hess = torch.rand(*lead, 6, generator=g).to('mps')
        hess[..., :3] += 1
    kwargs = dict(steps=8, inverse=inverse, rotate_grad=rotate_grad)
    expected = run(vel, grad, hess, False, **kwargs)
    assert count_setup == []
    inputs = [t.clone() for t in (vel, grad)]
    actual = run(vel, grad, hess, True, **kwargs)
    assert len(count_setup) == 1
    for before, after in zip(inputs, (vel, grad)):
        assert torch.equal(before, after)
    if not with_hess:
        expected, actual = (expected,), (actual,)
    for a, e in zip(actual, expected):
        assert a.shape == e.shape
        assert_close(a, e)


def test_setup_kernel_directly():
    """The kernel's outputs against the torch pieces it replaces."""
    lead = (9, 8, 7)
    vel = rough_velocity(lead, 3.0)
    grad = torch.randn(*lead, 3, device='mps')
    scale = -1 / 2**8
    vel_out, grad_out = _metal_svf.backward_setup(vel, grad, scale)
    scaled = vel * scale
    jac = _svf._disp_jacobian(scaled, 'dft')
    ijac = 2 * torch.eye(3, device='mps') - jac
    from nitorch.core import linalg
    expected = linalg.small_solve(ijac.transpose(-1, -2), grad)
    assert_close(vel_out, scaled)
    assert_close(grad_out, expected)


@pytest.mark.parametrize('case', ['dct2', 'cpu', 'float64', '2d'])
def test_other_cases_keep_torch_setup(case, count_setup):
    if case == 'dct2':
        vel = smooth_velocity((6, 5, 4), 1.0)
        _svf.exp_backward(vel, torch.randn_like(vel), bound='dct2')
    elif case == 'cpu':
        vel = smooth_velocity((6, 5, 4), 1.0).cpu()
        _svf.exp_backward(vel, torch.randn_like(vel))
    elif case == 'float64':
        vel = smooth_velocity((6, 5, 4), 1.0).cpu().double()
        _svf.exp_backward(vel, torch.randn_like(vel))
    else:
        vel = torch.randn(6, 5, 2, device='mps')
        _svf.exp_backward(vel, torch.randn_like(vel))
    assert count_setup == []
