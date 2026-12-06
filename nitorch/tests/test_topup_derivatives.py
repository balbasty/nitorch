"""Derivatives of `TopUpFlexiStep` (with and without Jacobian modulation)

- the gradient is the gradient of the objective (it used to be half of it)
- the Hessian is a diagonal majorizer of the Gauss-Newton Hessian
  (the modulation term used to be negative in places)
- the SVF gradient (DARTEL's approximate backward pass) points along the
  true gradient
"""
import torch
import pytest

from nitorch.spatial import smooth
from nitorch.tools.registration import topup as T
from nitorch.tools.registration.losses import MSE

dt = torch.double


def problem(nc=1, shape=(3, 4, 20), seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = smooth(torch.rand([nc, *shape], dtype=dt, generator=g), fwhm=3, dim=3)
    neg = smooth(torch.rand([nc, *shape], dtype=dt, generator=g), fwhm=3, dim=3)
    vel = smooth(torch.randn([1, *shape], dtype=dt, generator=g), fwhm=4, dim=3)
    return 10 * pos, 10 * neg, vel


def warp(v, img, model, mod, side):
    phi, iphi, jac, ijac = T._exp_1d(v[0], model=model)
    if side < 0:
        phi, jac = iphi, ijac
    w, _ = T._deform_1d(img, phi)
    return w * jac if mod else w


def autograd_gradient(pos, neg, vel, model, mod):
    v = vel.clone().requires_grad_()
    p = warp(v, pos, model, mod, 1)
    n = warp(v, neg, model, mod, -1)
    ll = 0.5 * (p - n).square().sum() / p[0].numel()
    return torch.autograd.grad(ll, v)[0]


def step(pos, neg, vel, model, mod):
    reg = lambda v: torch.zeros_like(v)
    fn = T.TopUpFlexiStep(pos, neg, MSE(lam=1., dim=3), reg,
                          model=model, modulation=mod)
    return fn(vel.clone(), grad=True, hess=True)


@pytest.mark.parametrize('nc', [1, 2])
@pytest.mark.parametrize('mod', [False, True])
def test_smalldef_gradient(mod, nc):
    pos, neg, vel = problem(nc)
    _, g, h = step(pos, neg, vel, 'smalldef', mod)
    ga = autograd_gradient(pos, neg, vel, 'smalldef', mod)
    assert torch.allclose(g, ga, atol=1e-12)
    assert (h >= 0).all()


@pytest.mark.parametrize('mod', [False, True])
def test_svf_gradient(mod):
    pos, neg, vel = problem()
    _, g, h = step(pos, neg, vel, 'svf', mod)
    ga = autograd_gradient(pos, neg, vel, 'svf', mod)
    cos = (g * ga).sum() / (g.norm() * ga.norm())
    assert cos > 0.99
    assert (g.norm() / ga.norm() - 1).abs() < 0.2
    assert (h >= 0).all()


@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('mod', [False, True])
def test_smalldef_hessian_majorizes(mod, side):
    pos, neg, vel = problem(nc=2, shape=(1, 2, 12))
    img = pos if side > 0 else neg
    h0 = 1 / img[0].numel()
    J = torch.autograd.functional.jacobian(
        lambda v: warp(v, img, 'smalldef', mod, side).flatten(), vel.clone())
    J = J.reshape(J.shape[0], -1)
    gn = h0 * J.T @ J
    phi, iphi, jac, ijac = T._exp_1d(vel[0], model='smalldef')
    w, grd = T._deform_1d(img, phi if side > 0 else iphi, grad=True)
    _, a, b = T._linearize(w, grd, jac if side > 0 else ijac, 'smalldef', mod)
    _, h = T._chain(torch.ones_like(img), torch.full_like(img, h0), a, b)
    eig = torch.linalg.eigvalsh(torch.diag(h.flatten()) - gn)
    assert eig.min() > -1e-12 * gn.diagonal().max()


def test_topup_fit_decreases_loss():
    pos, neg, vel = problem(shape=(4, 4, 24))
    for mod in (False, True):
        v = T.topup_fit(pos, neg, ndim=3, lam=1e-3, max_iter=10,
                        modulation=mod, verbose=False)
        p, n = T.topup_apply(pos, neg, v, modulation=mod)
        assert (p - n).square().mean() < (pos - neg).square().mean()
