"""The Metal kernel for the periodic grid stencil (`_metal_stencil`).

It must give the same operator as the torch path of `_PeriodicStencil`
(one circular convolution plus axis taps at distance 2), for every
penalty mix, anisotropic voxels, batches and grids smaller than the kernel,
and leave the inputs alone. Other cases keep the torch path."""
import pytest
import torch
from nitorch.spatial import _metal_stencil, _regularisers

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

PENALTY_SETS = [
    dict(absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2)),
    dict(absolute=0, membrane=1e-3, bending=0, lame=0),
    dict(absolute=0, membrane=0, bending=0.2, lame=0),
    dict(absolute=0, membrane=0, bending=0, lame=(0.05, 0.2)),
]
# float32 sums in another order. Relative to the largest output value or,
# on tiny grids where the wrapped taps cancel and the result is about zero,
# to |x| times the largest weight
RELATIVE_TOLERANCE = 1e-5


def relative_difference(st, x, actual, expected):
    scale = torch.maximum(expected.abs().max(), x.abs().max() * st.inner.abs().max())
    return ((actual - expected).abs().max() / scale).item()


def stencil(penalty, voxel_size, dim=3):
    return _regularisers._grid_stencil(dim, **penalty, voxel_size=voxel_size,
                                       dtype=torch.float32, device='mps')


def torch_path(st, x):
    _metal_stencil.ENABLED = False
    try:
        return st(x)
    finally:
        _metal_stencil.ENABLED = True


@pytest.fixture
def count_metal(monkeypatch):
    calls = []
    apply = _metal_stencil.apply

    def spy(*args):
        calls.append(1)
        return apply(*args)
    monkeypatch.setattr(_metal_stencil, 'apply', spy)
    return calls


@pytest.mark.parametrize('penalty', PENALTY_SETS)
@pytest.mark.parametrize('lead, voxel_size', [
    ((61, 73, 61), [3.0, 3.0, 3.0]),
    ((9, 7, 6), [1.0, 1.5, 2.5]),
    ((2, 9, 7, 6), [1.0, 1.5, 2.5]),
    ((2, 3, 2), [3.0, 3.0, 3.0]),
    ((1, 2, 1), [3.0, 3.0, 3.0]),
    ((1, 1, 1), [2.0, 2.0, 2.0]),
])
def test_metal_equals_torch_path(penalty, lead, voxel_size, count_metal):
    st = stencil(penalty, voxel_size)
    x = torch.randn(*lead, 3, device='mps')
    before = x.clone()
    expected = torch_path(st, x)
    actual = st(x)
    assert count_metal == [1]
    assert torch.equal(x, before)
    assert actual.shape == expected.shape
    assert relative_difference(st, x, actual, expected) < RELATIVE_TOLERANCE


def test_metal_non_contiguous_input(count_metal):
    """A channels-first view moved back to channels last."""
    st = stencil(PENALTY_SETS[0], [1.0, 1.5, 2.5])
    x = torch.randn(3, 9, 7, 6, device='mps').movedim(0, -1)
    expected = torch_path(st, x)
    actual = st(x)
    assert count_metal == [1]
    assert relative_difference(st, x, actual, expected) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('case', ['2d', 'grad', 'cpu'])
def test_other_cases_keep_torch_path(case, count_metal):
    if case == '2d':
        st = stencil(PENALTY_SETS[0], [1.0, 2.0], dim=2)
        st(torch.randn(8, 5, 2, device='mps'))
    elif case == 'grad':
        st = stencil(PENALTY_SETS[0], [1.0, 1.0, 1.0])
        x = torch.randn(6, 5, 4, 3, device='mps', requires_grad=True)
        st(x).sum().backward()
        assert x.grad is not None
    else:
        st = _regularisers._grid_stencil(3, **PENALTY_SETS[0],
                                         voxel_size=[1.0, 1.0, 1.0],
                                         dtype=torch.float32, device='cpu')
        st(torch.randn(6, 5, 4, 3))
    assert count_metal == []
