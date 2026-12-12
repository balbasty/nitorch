"""`MSE` on mps computes the residual once and takes the loss from its sum of
squares (`MSE._evaluate_mps`). With a given precision the gradient and the
Hessian are bit-identical to the general path; with an estimated precision
everything agrees to float32 rounding, and the same inputs give the same
bits every time. The prior variance of the fixed image is kept between calls."""
import pytest
import torch

import importlib
from nitorch.tools.registration.losses.mse import MSE

mse_module = importlib.import_module('nitorch.tools.registration.losses.mse')

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

@pytest.fixture(autouse=True)
def metal_mse_on(monkeypatch):
    from nitorch.spatial import _metal_mse
    monkeypatch.setattr(_metal_mse, 'ENABLED', True)


SHAPES = [(1, 12, 10, 9), (3, 8, 7, 6), (2, 3, 6, 5, 4)]


def images(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    moving = torch.rand(shape, generator=generator).to('mps')
    fixed = torch.rand(shape, generator=generator).to('mps')
    return moving, fixed


def general(monkeypatch, loss, method, *args, **kwargs):
    with monkeypatch.context() as patch:
        patch.setattr(MSE, '_evaluate_mps', lambda *a, **k: None)
        return getattr(loss, method)(*args, **kwargs)


@pytest.mark.parametrize('shape', SHAPES)
def test_given_precision_gives_the_same_gradient_and_hessian(monkeypatch, shape):
    moving, fixed = images(shape)
    lam = torch.tensor([1.5, 0.7, 2.2][:shape[-4]], device='mps')
    loss = MSE(lam=lam, dim=3)
    ll, g, h = loss.loss_grad_hess(moving, fixed)
    ll0, g0, h0 = general(monkeypatch, loss, 'loss_grad_hess', moving, fixed)
    assert torch.equal(g, g0) and torch.equal(h, h0)
    torch.testing.assert_close(ll.cpu(), ll0.cpu(), rtol=2e-6, atol=0)


@pytest.mark.parametrize('shape', SHAPES)
def test_estimated_precision_agrees_with_the_general_path(monkeypatch, shape):
    moving, fixed = images(shape)
    loss = MSE(dim=3)
    ll, g, h = loss.loss_grad_hess(moving, fixed)
    ll0, g0, h0 = general(monkeypatch, loss, 'loss_grad_hess', moving, fixed)
    torch.testing.assert_close(ll.cpu(), ll0.cpu(), rtol=1e-5, atol=0)
    torch.testing.assert_close(g.cpu(), g0.cpu(), rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(h.cpu(), h0.cpu(), rtol=1e-5, atol=0)


@pytest.mark.parametrize('method', ['loss', 'loss_grad', 'loss_grad_hess'])
def test_loss_alone_and_with_gradient_match_the_full_call(method):
    moving, fixed = images((1, 11, 9, 8))
    loss = MSE()
    full_ll, full_g, _ = loss.loss_grad_hess(moving, fixed)
    out = getattr(loss, method)(moving, fixed)
    ll = out[0] if isinstance(out, tuple) else out
    assert torch.equal(ll, full_ll)
    if method != 'loss':
        assert torch.equal(out[1], full_g)


def test_same_bits_every_call():
    moving, fixed = images((1, 40, 33, 31))
    loss = MSE()
    first = loss.loss_grad_hess(moving, fixed)
    second = loss.loss_grad_hess(moving, fixed)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_inputs_are_not_modified():
    moving, fixed = images((1, 9, 8, 7))
    before = moving.clone(), fixed.clone()
    MSE().loss_grad_hess(moving, fixed)
    assert torch.equal(moving, before[0]) and torch.equal(fixed, before[1])


@pytest.mark.parametrize('case', ['mask', 'cpu', 'grad', 'float16'])
def test_other_cases_take_the_general_path(case, monkeypatch):
    moving, fixed = images((1, 8, 7, 6))
    kwargs = {}
    if case == 'mask':
        kwargs['mask'] = torch.ones(8, 7, 6, device='mps')
    elif case == 'cpu':
        moving, fixed = moving.cpu(), fixed.cpu()
    elif case == 'grad':
        moving = moving.clone().requires_grad_()
    elif case == 'float16':
        moving, fixed = moving.half(), fixed.half()
    called = []
    original = MSE._evaluate_mps
    monkeypatch.setattr(MSE, '_evaluate_mps',
                        lambda *a, **k: called.append(1) or original(*a, **k))
    loss = MSE()
    assert loss._evaluate_mps(moving, fixed, None, None, kwargs.get('mask'), True, True) is None
    out = loss.loss_grad_hess(moving, fixed, **kwargs)
    assert len(out) == 3 and called


def test_prior_variance_is_kept_for_the_same_fixed_image(monkeypatch):
    moving, fixed = images((1, 12, 10, 9))
    calls = []
    original = mse_module._prior_variance
    monkeypatch.setattr(mse_module, '_prior_variance',
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    loss = MSE()
    loss.loss_grad_hess(moving, fixed)
    loss.loss_grad_hess(moving * 0.9, fixed)
    assert calls == [1]
    # a changed fixed image is not served from the cache
    fixed.mul_(1.5)
    loss.loss_grad_hess(moving, fixed)
    assert calls == [1, 1]
    # another tensor with the same shape neither
    other = fixed.clone()
    loss.loss_grad_hess(moving, other)
    assert calls == [1, 1, 1]


def test_cached_prior_gives_the_same_result_as_a_fresh_one():
    moving, fixed = images((1, 12, 10, 9))
    cached = MSE()
    cached.loss_grad_hess(moving, fixed)
    a = cached.loss_grad_hess(moving, fixed)
    b = MSE().loss_grad_hess(moving, fixed)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# ----------------------------------------------------------------------
#                    with a mask of the shape of the images
# ----------------------------------------------------------------------

MASKED_SHAPES = [(1, 9, 10, 11), (1, 40, 33, 31), (3, 8, 7, 6), (2, 3, 12, 10, 9)]


def soft_mask(shape, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=generator) * 1.3).clamp(0, 1).to('mps')


def general_masked(monkeypatch, loss, method, *args, **kwargs):
    with monkeypatch.context() as patch:
        patch.setattr(MSE, '_evaluate_masked', lambda *a, **k: None)
        return getattr(loss, method)(*args, **kwargs)


@pytest.mark.parametrize('shape', MASKED_SHAPES)
def test_masked_given_precision_gives_the_same_gradient_and_hessian(monkeypatch, shape):
    moving, fixed = images(shape)
    mask = soft_mask(shape)
    lam = torch.tensor([1.5, 0.7, 2.2][:shape[-4]], device='mps')
    loss = MSE(lam=lam, dim=3)
    ll, g, h = loss.loss_grad_hess(moving, fixed, mask=mask)
    ll0, g0, h0 = general_masked(monkeypatch, loss, 'loss_grad_hess', moving, fixed, mask=mask)
    assert torch.equal(g, g0) and torch.equal(h, h0)
    assert g.shape == g0.shape and h.shape == h0.shape
    torch.testing.assert_close(ll.cpu(), ll0.cpu(), rtol=2e-6, atol=0)


@pytest.mark.parametrize('shape', MASKED_SHAPES)
def test_masked_estimated_precision_agrees_with_the_general_path(monkeypatch, shape):
    moving, fixed = images(shape)
    mask = soft_mask(shape)
    loss = MSE(dim=3)
    ll, g, h = loss.loss_grad_hess(moving, fixed, mask=mask)
    ll0, g0, h0 = general_masked(monkeypatch, loss, 'loss_grad_hess', moving, fixed, mask=mask)
    torch.testing.assert_close(ll.cpu(), ll0.cpu(), rtol=1e-5, atol=0)
    torch.testing.assert_close(g.cpu(), g0.cpu(), rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(h.cpu(), h0.cpu(), rtol=1e-5, atol=0)


@pytest.mark.parametrize('kwargs', [dict(prior_dof=0), dict(prior_variance=0.05),
                                    dict(prior_fraction=0)])
def test_masked_prior_options_agree_with_the_general_path(monkeypatch, kwargs):
    moving, fixed = images((2, 12, 10, 9))
    mask = soft_mask((2, 12, 10, 9))
    loss = MSE(dim=3, **kwargs)
    out = loss.loss_grad_hess(moving, fixed, mask=mask)
    ref = general_masked(monkeypatch, loss, 'loss_grad_hess', moving, fixed, mask=mask)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=1e-5, atol=1e-12)


def test_masked_loss_alone_and_with_gradient_match_the_full_call():
    moving, fixed = images((1, 30, 20, 15))
    mask = soft_mask((1, 30, 20, 15))
    loss = MSE(dim=3)
    full = loss.loss_grad_hess(moving, fixed, mask=mask)
    assert torch.equal(loss.loss(moving, fixed, mask=mask), full[0])
    only = loss.loss_grad(moving, fixed, mask=mask)
    assert torch.equal(only[0], full[0]) and torch.equal(only[1], full[1])


def test_masked_same_bits_every_call_and_inputs_untouched():
    moving, fixed = images((1, 40, 33, 31))
    mask = soft_mask((1, 40, 33, 31))
    before = moving.clone(), fixed.clone(), mask.clone()
    loss = MSE(dim=3)
    first = loss.loss_grad_hess(moving, fixed, mask=mask)
    second = loss.loss_grad_hess(moving, fixed, mask=mask)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert all(torch.equal(a, b) for a, b in zip((moving, fixed, mask), before))


def test_masked_kernel_is_used_only_where_it_should_be():
    from nitorch.spatial import _metal_mse
    moving, fixed = images((1, 8, 7, 6))
    mask = soft_mask((1, 8, 7, 6))
    assert _metal_mse.can_use(moving, fixed, mask)
    assert not _metal_mse.can_use(moving, fixed, None)
    assert not _metal_mse.can_use(moving, fixed, mask[:, :4])        # other shape
    assert not _metal_mse.can_use(moving, fixed, mask.transpose(1, 2))
    assert not _metal_mse.can_use(moving.cpu(), fixed.cpu(), mask.cpu())
    assert not _metal_mse.can_use(moving.half(), fixed.half(), mask.half())
    # a mask that is not of the shape of the images: the general path
    broadcast = soft_mask((1, 1, 7, 6))
    out = MSE(dim=3).loss_grad_hess(moving, fixed, mask=broadcast)
    assert len(out) == 3


def test_inference_mode_does_not_use_the_version_cache():
    with torch.inference_mode():
        moving, fixed = images((1, 12, 10, 9))
        out = MSE(dim=3).loss_grad_hess(moving, fixed)
        again = MSE(dim=3).loss_grad_hess(moving, fixed)
    assert len(out) == 3 and all(torch.equal(a, b) for a, b in zip(out, again))
