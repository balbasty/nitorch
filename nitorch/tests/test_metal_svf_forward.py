"""The Metal kernel for one scaling-and-squaring step of `exp_forward`
(`_metal_svf.square_step`: v + v(Id + v), linear, dft).

It must give the same field as the torch loop in float64 on the CPU
(float32 rounding only; on rough fields the composition amplifies
rounding, and the float32 torch loop on mps is itself 1e-4 off there),
forward and inverse, as displacement or transformation, for batches and
tiny grids; other cases keep the torch loop."""
import pytest
import torch
from nitorch.spatial import _metal_svf, _svf

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# float32, eight compounding steps, relative to the largest value
RELATIVE_TOLERANCE = 1e-4


def velocity(lead, amplitude, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (amplitude * torch.randn(*lead, 3, generator=g)).to('mps')


def relative_difference(actual, expected):
    actual = actual.cpu().double()
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@pytest.fixture
def count_metal(monkeypatch):
    calls = []
    step = _metal_svf.square_step

    def spy(*args):
        calls.append(1)
        return step(*args)
    monkeypatch.setattr(_metal_svf, 'square_step', spy)
    return calls


@pytest.mark.parametrize('lead, amplitude', [
    ((61, 73, 61), 4.0),
    ((9, 7, 6), 3.0),
    ((2, 9, 7, 6), 3.0),
    ((1, 2, 1), 0.7),
])
@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('displacement', [False, True])
def test_metal_equals_torch_path(lead, amplitude, inverse, displacement,
                                 count_metal):
    vel = velocity(lead, amplitude)
    before = vel.clone()
    options = dict(steps=8, inverse=inverse, displacement=displacement)
    expected = _svf.exp_forward(vel.cpu().double(), **options)
    actual = _svf.exp_forward(vel, **options)
    assert len(count_metal) == 8
    assert torch.equal(vel, before)
    assert actual.shape == expected.shape
    assert relative_difference(actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('case', ['jacobian', 'dct2', 'cpu', '2d', 'autograd'])
def test_other_cases_keep_torch_path(case, count_metal):
    vel = velocity((6, 5, 4), 1.0)
    if case == 'jacobian':
        _svf.exp_forward(vel, jacobian=True)
    elif case == 'dct2':
        _svf.exp_forward(vel, bound='dct2')
    elif case == 'cpu':
        _svf.exp_forward(vel.cpu())
    elif case == '2d':
        _svf.exp_forward(torch.randn(6, 5, 2, device='mps'))
    else:
        vel.requires_grad_()
        _svf.exp_forward(vel).sum().backward()
        assert vel.grad is not None
    assert count_metal == []
