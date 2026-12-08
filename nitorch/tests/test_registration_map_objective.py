"""`MSE` and `edt` return the full (profiled) MAP objective.

- at the returned (MAP) lam, d(objective)/d(lam) = 0
- the analytical gradient matches autograd of the objective
- normalising constants match torch.distributions / scipy.stats
- the robust (half-Student-t) edt recovers a translation with outliers
"""
import math
import pytest
import torch
from scipy import stats

from nitorch.tools.registration.losses.mse import (
    MSE, weighted_precision, prior_s0, gamma_nlp, halft_const,
    HALFNORMAL_CONST, NORMAL_CONST)
from nitorch.tools.registration.losses.edt import edt, EDTLoss

dt = torch.double


def _images(seed=0, K=2):
    g = torch.Generator().manual_seed(seed)
    fix = torch.rand([K, 8, 8, 8], generator=g, dtype=dt)
    mov = fix + 0.1 * torch.randn([K, 8, 8, 8], generator=g, dtype=dt)
    mask = torch.rand([1, 8, 8, 8], generator=g, dtype=dt)
    return mov, fix, mask


def _mse_objective(lam, mov, fix, mask, loss):
    """Full MSE objective as a function of the (per-channel) precision"""
    w = mask / mask.sum()
    lam_ = lam.reshape(-1, 1, 1, 1)
    nll = (w * (0.5 * lam_ * (mov - fix).square() + NORMAL_CONST
                - 0.5 * lam_.log())).sum()
    s0 = prior_s0(fix, mask, 3, loss.prior_fraction).reshape(-1)
    return nll + gamma_nlp(lam, 1, loss.prior_dof, s0).sum() / mask.sum()


# ----------------------------------------------------------------------
#   constants
# ----------------------------------------------------------------------


def test_gamma_nlp_matches_torch():
    lam = torch.tensor([0.3, 2., 7.], dtype=dt)
    k, nu0, s0 = 1, 4, 0.25
    ref = -torch.distributions.Gamma(
        torch.tensor(k * nu0 / 2 + 1, dtype=dt),
        torch.tensor(k * nu0 * s0 / 2, dtype=dt)).log_prob(lam)
    assert torch.allclose(gamma_nlp(lam, k, nu0, s0), ref)
    # mode = 1/s0
    assert gamma_nlp(torch.tensor(1 / s0 * 1.01), k, nu0, s0) > \
        gamma_nlp(torch.tensor(1 / s0), k, nu0, s0)


@pytest.mark.parametrize('nu', [1, 3.5])
def test_halft_const_matches_scipy(nu):
    lam, d = 2.3, 0.7
    nll = (0.5 * (nu + 1) * math.log1p(lam * d * d / nu)
           + halft_const(nu) - 0.5 * math.log(lam))
    ref = -stats.halfcauchy.logpdf(d, scale=1 / math.sqrt(lam)) if nu == 1 \
        else -(math.log(2) + stats.t.logpdf(d, nu, scale=1 / math.sqrt(lam)))
    assert nll == pytest.approx(ref)


def test_halfnormal_and_normal_const():
    lam, d = 2.3, 0.7
    nll = 0.5 * lam * d * d + HALFNORMAL_CONST - 0.5 * math.log(lam)
    ref = -stats.halfnorm.logpdf(d, scale=1 / math.sqrt(lam))
    assert nll == pytest.approx(ref)
    nll = 0.5 * lam * d * d + NORMAL_CONST - 0.5 * math.log(lam)
    ref = -torch.distributions.Normal(0., 1 / math.sqrt(lam)).log_prob(
        torch.tensor(d, dtype=dt))
    assert nll == pytest.approx(float(ref))


# ----------------------------------------------------------------------
#   MSE
# ----------------------------------------------------------------------


def test_mse_value_and_stationary_lam():
    mov, fix, mask = _images()
    loss = MSE(dim=3)
    ll, g, h = loss.loss_grad_hess(mov, fix, mask=mask)
    lam = weighted_precision(mov, fix, weights=mask, dim=3)
    lam = lam.clone().requires_grad_()
    f = _mse_objective(lam, mov, fix, mask, loss)
    assert torch.allclose(ll, f)
    gl, = torch.autograd.grad(f, lam)
    assert gl.abs().max() < 1e-8


def test_mse_gradient_matches_autograd():
    mov, fix, mask = _images(1)
    loss = MSE(dim=3)
    _, g, _ = loss.loss_grad_hess(mov, fix, mask=mask)
    x = mov.clone().requires_grad_()
    # profiled objective: lam is a function of x
    lam = weighted_precision(x, fix, weights=mask, dim=3)
    f = _mse_objective(lam, x, fix, mask, loss)
    ga, = torch.autograd.grad(f, x)
    assert torch.allclose(g, ga)


def test_mse_fixed_lam_value():
    mov, fix, _ = _images(2, K=1)
    ll = MSE(lam=3., dim=3).loss(mov, fix)
    ref = -torch.distributions.Normal(fix, 1 / math.sqrt(3.)).log_prob(
        mov).mean()
    assert torch.allclose(ll, ref)


# ----------------------------------------------------------------------
#   EDT
# ----------------------------------------------------------------------


def _edt_data(seed=0):
    g = torch.Generator().manual_seed(seed)
    lab = (torch.rand([2, 8, 8, 8], generator=g) > 0.7).to(dt)
    dist = 3 * torch.rand([2, 8, 8, 8], generator=g, dtype=dt)
    return dist, lab


@pytest.mark.parametrize('nu', [None, 1, 4.])
def test_edt_stationary_lam_and_gradient(nu):
    dist, lab = _edt_data()
    s0, nu0 = 0.25, 4
    ll, g, _ = edt(dist, lab, dim=3, nu=nu, lam=None, prior_variance=s0,
                   prior_dof=nu0, tol=1e-12)
    # recover lam from the value: objective at fixed lam + log-prior
    d2 = dist.square()
    N = lab.sum([1, 2, 3])
    W = N.sum()

    def objective(lam, x):
        lam_ = lam.reshape(-1, 1, 1, 1)
        x2 = x.square()
        if nu is None:
            nll = 0.5 * (lab * lam_ * x2).sum()
            c = HALFNORMAL_CONST
        else:
            nll = 0.5 * (nu + 1) * (lab * (lam_ * x2 / nu).log1p()).sum()
            c = halft_const(nu)
        nll = nll + (N * (c - 0.5 * lam.log())).sum()
        return (nll + gamma_nlp(lam, 1, nu0, s0).sum()) / W

    # MAP lam by brute-force minimisation of the objective
    lam = torch.ones(2, dtype=dt, requires_grad=True)
    opt = torch.optim.LBFGS([lam], max_iter=500, tolerance_grad=1e-14,
                            tolerance_change=1e-16, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        f = objective(lam.abs(), dist)
        f.backward()
        return f
    opt.step(closure)
    lam = lam.detach().abs().requires_grad_()
    f = objective(lam, dist)
    gl, = torch.autograd.grad(f, lam)
    assert gl.abs().max() < 1e-6
    assert torch.allclose(ll, f.detach(), rtol=1e-8)
    # gradient at fixed (MAP) lam = gradient of the profiled objective
    x = dist.clone().requires_grad_()
    ga, = torch.autograd.grad(objective(lam.detach(), x), x)
    assert torch.allclose(g, ga)
    # and the fixed-lam call returns the NLL without the prior
    llf = edt(dist, lab, dim=3, nu=nu, lam=lam.detach(), grad=False,
              hess=False)
    nlp = gamma_nlp(lam.detach(), 1, nu0, s0).sum() / W
    assert torch.allclose(ll, llf + nlp, rtol=1e-8)


def test_edt_sigma_deprecated():
    with pytest.warns(DeprecationWarning):
        loss = EDTLoss(sigma=2)
    assert loss.nu == 1


def test_edt_student_recovers_translation_with_outliers():
    # 1D-like problem: fixed labels on a line x = 10 plus outlier
    # structures absent from the moving image; moving distance map to a
    # line at x = 13. Gauss-Newton on a translation t along x.
    shape = (32, 8, 1)
    lab = torch.zeros([1, *shape], dtype=dt)
    lab[:, 10] = 1
    lab[:, 28, :2] = 1          # outliers: 2 voxels at distance 15
    lab[:, 0, :2] = 1           # outliers: 2 voxels at distance 13
    x = torch.arange(shape[0], dtype=dt).reshape(1, -1, 1, 1)

    def run(nu):
        t = torch.zeros([], dtype=dt)
        for _ in range(50):
            d = (x + t - 13)
            dist = d.abs().expand(1, *shape)
            sgn = d.sign().expand(1, *shape)
            _, g, h = edt(dist, lab, dim=3, nu=nu, lam=None,
                          prior_variance=0.25)
            gt = (g * sgn).sum()
            ht = (h * sgn.square()).sum()
            t = t - gt / ht.clamp_min(1e-12)
        return float(t)

    assert run(1) == pytest.approx(3, abs=0.05)
    assert abs(run(None) - 3) > 0.3   # least squares is biased
