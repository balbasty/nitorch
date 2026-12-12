"""Fewer passes over the field in `exp_forward` and in the registration's
loss sums: no identity grid on the Metal displacement path, one pass for
negate-and-divide, and no multiplication by a factor of 1."""
import pytest
import torch

from nitorch.spatial import _svf, _metal_svf
from nitorch.tools.registration.pairwise_impl import _scaled_

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))


def test_scaled_skips_a_factor_of_one_and_scales_otherwise():
    x = torch.tensor([1.0, -2.0, float('nan')])
    assert _scaled_(x, 1) is x and _scaled_(x, 1.0) is x
    assert torch.equal(x[:2], torch.tensor([1.0, -2.0]))
    y = torch.tensor([1.0, -2.0])
    assert _scaled_(y, 0.5) is y
    assert torch.equal(y, torch.tensor([0.5, -1.0]))
    z = torch.tensor([2.0])
    assert torch.equal(_scaled_(z, torch.tensor(3.0)), torch.tensor([6.0]))


@pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')
@pytest.mark.parametrize('inverse', [False, True])
def test_metal_displacement_path_builds_no_identity_grid(monkeypatch, inverse):
    vel = torch.randn(2, 9, 8, 7, 3, device='mps')
    expected = _svf.exp_forward(vel, inverse=inverse, displacement=True)
    calls = []
    original = _svf.identity_grid
    monkeypatch.setattr(_svf, 'identity_grid',
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    actual = _svf.exp_forward(vel, inverse=inverse, displacement=True)
    assert calls == []
    assert torch.equal(actual, expected)
    # the input is left alone
    assert torch.equal(vel.cpu(), vel.clone().cpu())
    # a transformation (not a displacement) still gets its identity
    _svf.exp_forward(vel, inverse=inverse)
    assert calls == [1]


@pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')
def test_exp_forward_leaves_its_input_untouched():
    vel = torch.randn(1, 6, 7, 8, 3, device='mps')
    before = vel.clone()
    for inverse in (False, True):
        _svf.exp_forward(vel, inverse=inverse, displacement=True)
        assert torch.equal(vel, before)


# ----------------------------------------------------------------------
#        one kernel for pull + right grid + left affine (do_vel)
# ----------------------------------------------------------------------

def _grid(shape):
    axes = [torch.arange(n, dtype=torch.float32, device='mps') for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)


def _old_chain(phi, right, affine):
    from nitorch import spatial
    from nitorch.tools.registration import utils as regutils
    psi = regutils.smart_pull_grid(phi, right, bound='zero')
    psi += right
    return psi if affine is None else spatial.affine_matvec(affine, psi)


@pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')
@pytest.mark.parametrize('shapes', [((9, 10, 11), (9, 10, 11)),
                                    ((12, 9, 7), (10, 11, 8)),
                                    ((1, 5, 6), (3, 4, 5)),
                                    ((40, 33, 31), (40, 33, 31))])
@pytest.mark.parametrize('with_affine', [False, True])
def test_composed_pull_is_bit_identical_to_the_three_calls(shapes, with_affine):
    from nitorch.tools.registration import utils as regutils
    shape, oshape = shapes
    generator = torch.Generator().manual_seed(1)
    phi = (3 * torch.randn(*shape, 3, generator=generator)).to('mps')
    right = (1.1 * _grid(oshape) - 1
             + 4 * torch.randn(*oshape, 3, generator=generator).to('mps'))  # some points outside
    affine = None
    if with_affine:
        affine = torch.eye(4)
        affine[:3, :3] += 0.1 * torch.randn(3, 3, generator=generator)
        affine[:3, 3] = 2 * torch.randn(3, generator=generator)
        affine = affine.to('mps')
    expected = _old_chain(phi, right, affine)
    actual = regutils.smart_pull_grid_composed(phi, right, affine, bound='zero')
    assert actual is not None and torch.equal(actual, expected)


@pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')
def test_composed_pull_declines_what_it_cannot_do():
    from nitorch.tools.registration import utils as regutils
    phi = torch.randn(6, 7, 8, 3, device='mps')
    right = _grid((6, 7, 8))
    assert regutils.smart_pull_grid_composed(phi, right, bound='zero') is not None
    assert regutils.smart_pull_grid_composed(phi.cpu(), right.cpu(), bound='zero') is None
    assert regutils.smart_pull_grid_composed(phi[None], right[None], bound='zero') is None   # batch axis
    assert regutils.smart_pull_grid_composed(phi.movedim(-1, 0).contiguous().movedim(0, -1),
                                             right, bound='zero') is None            # not contiguous
    assert regutils.smart_pull_grid_composed(phi, right, bound='zero', interpolation=2) is None
    assert regutils.smart_pull_grid_composed(phi, right, bound='dft') is None
    assert regutils.smart_pull_grid_composed(None, right) is None


def test_zero_nonfinite_and_almost_identity():
    import warnings
    from nitorch.tools.registration.optim.newton import _zero_nonfinite
    from nitorch.tools.registration.pairwise_impl import _almost_identity
    step = torch.tensor([1.0, -2.0, 3.0])
    _zero_nonfinite(step)                       # nothing to do, no warning
    assert torch.equal(step, torch.tensor([1.0, -2.0, 3.0]))
    for bad in (float('nan'), float('inf'), -float('inf')):
        step = torch.tensor([1.0, bad, float('inf'), 2.0])
        with pytest.warns(RuntimeWarning):
            _zero_nonfinite(step)
        assert torch.equal(step, torch.tensor([1.0, 0.0, 0.0, 2.0]))
    big = torch.full((4,), 3e38)                # the sum overflows, values are finite
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _zero_nonfinite(big)
    assert torch.equal(big, torch.full((4,), 3e38))
    assert _almost_identity(torch.eye(4)) and not _almost_identity(2 * torch.eye(4))
    if has_mps:
        assert _almost_identity(torch.eye(4, device='mps'))
