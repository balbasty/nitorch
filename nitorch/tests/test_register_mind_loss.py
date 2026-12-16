import copy

import pytest
import torch

from nitorch import spatial
from nitorch.cli.registration.register.parser import parser
from nitorch.cli.registration.register.cli import check_options
from nitorch.core.cli import ParseError
from nitorch.tools.registration import losses
from nitorch.tools.registration.pairwise_makeobj import make_loss


def _images(shape=(8, 9, 10)):
    torch.manual_seed(0)
    fixed = spatial.smooth(torch.rand(1, *shape, dtype=torch.double),
                           fwhm=[1.5] * 3, dim=3)
    moving = spatial.smooth(torch.rand(1, *shape, dtype=torch.double),
                            fwhm=[1.5] * 3, dim=3)
    return moving, fixed


@pytest.mark.parametrize('base, kwargs', [
    ('mse', dict(lam=1.)),
    ('lcc', dict(patch=4)),
])
def test_mind_loss_gradient_matches_finite_differences(base, kwargs):
    moving, fixed = _images()
    loss = losses.MINDLoss(base=base, dim=3, **kwargs)
    ll, g = loss.loss_grad(moving, fixed, dim=3)
    assert torch.allclose(ll, loss.loss(moving, fixed, dim=3))
    torch.manual_seed(1)
    for _ in range(3):
        d = torch.randn_like(moving)
        eps = 1e-5
        num = (loss.loss(moving + eps * d, fixed, dim=3)
               - loss.loss(moving - eps * d, fixed, dim=3)) / (2 * eps)
        assert torch.allclose((g * d).sum(), num, rtol=1e-4, atol=1e-8)


def test_mind_loss_zero_when_identical():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    ll, g = loss.loss_grad(fixed.clone(), fixed, dim=3)
    assert ll.abs() < 1e-12 and g.abs().max() < 1e-10


def test_mind_loss_contrast_invariance():
    # MIND features (hence the loss) do not change under an affine
    # change of contrast of the moving image
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    assert torch.allclose(loss.loss(moving, fixed, dim=3),
                          loss.loss(5 - 3 * moving, fixed, dim=3))


def test_mind_loss_caches_fixed_features():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    f1 = loss.fixed_features(fixed, 3)
    assert loss.fixed_features(fixed, 3) is f1          # cached
    fixed.add_(1)                                        # in-place change
    assert loss.fixed_features(fixed, 3) is not f1      # recomputed
    other = fixed.clone()
    assert loss.fixed_features(other, 3) is not f1


def test_mind_loss_deepcopy_drops_cache():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    loss.fixed_features(fixed, 3)
    new = copy.deepcopy(loss)
    assert new._fixed_cache is None and loss._fixed_cache is not None
    assert isinstance(new.base, losses.MSE) and new.base is not loss.base


def test_make_loss_mind():
    obj = make_loss('mind', fwhm=[2.], radius=1, base='lcc', patch=[5],
                    weight=None)
    assert isinstance(obj, losses.MINDLoss)
    assert obj.spatial and obj.order == 2
    assert obj.fwhm == 2 and obj.radius == 1
    assert isinstance(obj.base, losses.LCC) and obj.base.patch == [5]
    obj = make_loss('mind', weight=3.)
    assert isinstance(obj.base, losses.MSE) and obj.base.lam == 3.


IMAGES = ['@@fix', 'fix.nii', '@@mov', 'mov.nii']


def test_register_parse_mind_loss():
    opt = parser.parse(['@loss', 'mind', '-f', '2', '-r', '1', '--base', 'lcc',
                        '-p', '5'] + IMAGES)
    loss = opt.loss[0]
    assert loss.name == 'mind'
    assert loss.fwhm == 2. and loss.radius == 1
    assert loss.base == 'lcc' and loss.patch == [5.]
    opt = parser.parse(['@loss', 'mind'] + IMAGES)
    assert opt.loss[0].base == 'mse'


def test_register_mind_loss_rejects_image_mind():
    opt = parser.parse(['@loss', 'mind', '@@fix', 'fix.nii', '--mind',
                        '@@mov', 'mov.nii'])
    with pytest.raises(ParseError, match='--mind'):
        check_options(opt)


def test_mind_loss_hessian_is_unbiased_diagonal_estimate():
    # exact diag(J^T H J) on a tiny volume vs the average of many probes
    torch.manual_seed(0)
    moving = spatial.smooth(torch.rand(1, 5, 5, 5, dtype=torch.double),
                            fwhm=[1.5] * 3, dim=3)
    fixed = spatial.smooth(torch.rand(1, 5, 5, 5, dtype=torch.double),
                           fwhm=[1.5] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', lam=2., dim=3, presmooth=0,
                           hessian='probes', probes=4000, probe_smooth=0)
    ll, g, h = loss.loss_grad_hess(moving, fixed, dim=3)
    ll2, g2 = loss.loss_grad(moving, fixed, dim=3)
    assert torch.allclose(ll, ll2) and torch.allclose(g, g2)
    J = torch.autograd.functional.jacobian(
        lambda x: loss.features(x, 3), moving).reshape(-1, moving.numel())
    _, _, hf = loss.base.loss_grad_hess(loss.features(moving, 3),
                                        loss.fixed_features(fixed, 3), dim=3)
    hf = hf.expand(loss.features(moving, 3).shape).reshape(-1)
    exact = (J.square() * hf[:, None]).sum(0).reshape(moving.shape)
    assert (h >= 0).all()
    rel = (h - exact).abs().sum() / exact.abs().sum()
    assert rel < 0.05, rel


@pytest.mark.parametrize('radius, presmooth', [(0, 0), (0, 1.5), (1, 1.5)])
def test_mind_loss_majorizer_bounds_gauss_newton(radius, presmooth):
    torch.manual_seed(0)
    n = 8
    w = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    f = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', dim=3, radius=radius, presmooth=presmooth,
                           hessian='majorizer')
    fm = loss.features(w, 3)
    _, _, lam = loss.base.loss_grad_hess(fm, loss.features(f, 3), dim=3)
    J = torch.autograd.functional.jacobian(
        lambda t: loss.features(t, 3), w).reshape(fm.numel(), -1)
    H = J.T @ (lam.expand_as(fm).reshape(-1)[:, None] * J)
    M = loss.majorizer(w, lam, 3).reshape(-1)
    Mi = M.rsqrt()
    assert torch.linalg.eigvalsh(Mi[:, None] * H * Mi[None, :]).max() <= 1
    # loss_grad_hess returns the majorizer when asked to
    _, _, h = loss.loss_grad_hess(w, f, dim=3)
    assert torch.allclose(h.reshape(-1), M)


def test_mind_loss_mixed_hessian():
    moving, fixed = _images()
    kw = dict(base='mse', lam=1., dim=3, probe_smooth=0)
    _, _, hp = losses.MINDLoss(hessian='probes', **kw).loss_grad_hess(moving, fixed, dim=3)
    _, _, hm = losses.MINDLoss(hessian='majorizer', **kw).loss_grad_hess(moving, fixed, dim=3)
    for a in (0., 0.3, 1.):
        _, _, h = losses.MINDLoss(hessian='mix', hessian_weight=a, **kw).loss_grad_hess(
            moving, fixed, dim=3)
        ref = hp.clamp_min(1e-300) ** (1 - a) * hm ** a
        assert torch.allclose(h, ref, rtol=1e-6)


def test_register_parse_mind_hessian():
    opt = parser.parse(['@loss', 'mind', '--hessian', 'majorizer',
                        '--hessian-weight', '0.5'] + IMAGES)
    assert opt.loss[0].hessian == 'majorizer' and opt.loss[0].hessian_weight == 0.5
    opt = parser.parse(['@loss', 'mind'] + IMAGES)
    assert opt.loss[0].hessian == 'mix' and opt.loss[0].hessian_weight == 0.4
    obj = make_loss('mind', hessian='probes', hessian_weight=[0.4])
    assert obj.hessian == 'probes' and obj.hessian_weight == 0.4


def test_mind_loss_default_hessian_does_not_overshoot():
    # with the default (mixed, smoothed) Hessian, a unit Gauss-Newton step
    # does not overshoot: lambda_max(h^-1/2 H h^-1/2) < 2
    torch.manual_seed(0)
    n = 8
    w = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    f = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', dim=3)
    fm = loss.features(w, 3)
    _, _, lam = loss.base.loss_grad_hess(fm, loss.features(f, 3), dim=3)
    J = torch.autograd.functional.jacobian(
        lambda t: loss.features(t, 3), w).reshape(fm.numel(), -1)
    H = J.T @ (lam.expand_as(fm).reshape(-1)[:, None] * J)
    _, _, h = loss.loss_grad_hess(w, f, dim=3)
    hi = h.reshape(-1).rsqrt()
    assert torch.linalg.eigvalsh(hi[:, None] * H * hi[None, :]).max() < 2
