"""Tests for the point-cloud losses (nitorch.tools.registration.losses.points)

Analytical gradients are compared with autograd on dense (N x M)
reference implementations, in double precision. Hessians are compared
with the autograd Hessian of the loss (where it is exactly Gauss-Newton)
or of the IRLS / EM / MM surrogate (weights held fixed).
"""
import math
import pytest
import torch
from nitorch.tools.registration.losses import points as P
from nitorch.tools.registration import losses

dbl = dict(dtype=torch.double)


def _rand(*shape, seed=0, scale=1.):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, **dbl) * scale


def _weights(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(*shape, generator=g, **dbl) + 0.5


def _autograd(fn, x):
    x = x.clone().requires_grad_()
    val = fn(x)
    g, = torch.autograd.grad(val, x)
    return val.detach(), g


def _ag_hessian(fn, x):
    """Autograd Hessian of a function of a single (N, D) point set"""
    n = x.numel()
    H = torch.autograd.functional.hessian(lambda v: fn(v.reshape(x.shape)),
                                          x.reshape(-1))
    return H.reshape(n, n)


def _assert_diag_hessian(h, H):
    """h: (N, D) diagonal Hessian; H: dense autograd Hessian"""
    assert torch.allclose(torch.diag(h.reshape(-1)), H, atol=1e-8), \
        (h.reshape(-1), H.diag())


def _sqdist(x, y):
    return (x.unsqueeze(-2) - y.unsqueeze(-3)).square().sum(-1)


# ----------------------------------------------------------------------
#   Paired
# ----------------------------------------------------------------------


@pytest.mark.parametrize('lam', [1., 2.5, torch.tensor([1., 2., 3.], **dbl)])
@pytest.mark.parametrize('weighted', [False, True])
def test_point_mse_fixed_lam(lam, weighted):
    x, y = _rand(9, 3, seed=1), _rand(9, 3, seed=2)
    a = _weights(9, seed=3) if weighted else None
    ll, g, h = P.point_mse(x, y, lam=lam, weights=a)

    def ref(x):
        w = a if a is not None else torch.ones(9, **dbl)
        return 0.5 * (w[:, None] * lam * (x - y).square()).sum() / w.sum()

    llr, gr = _autograd(ref, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    _assert_diag_hessian(h, _ag_hessian(ref, x))


@pytest.mark.parametrize('isotropic', [True, False])
def test_point_mse_map_profiled_gradient(isotropic):
    """With lam=None, the value is the profiled objective and the
    gradient its exact gradient (autograd through the closed-form lam)."""
    x, y = _rand(2, 11, 3, seed=1), _rand(2, 11, 3, seed=2)
    a = _weights(2, 11, seed=3)
    s0, nu0 = 0.7, 4.
    ll, g, h, lam = P.point_mse(x, y, lam=None, weights=a,
                                isotropic=isotropic, prior_variance=s0,
                                prior_dof=nu0, return_lam=True)

    def ref(x, lam=None):
        S = (a[..., None] * (x - y).square()).sum(-2)   # (B, D)
        W = a.sum(-1, keepdim=True)
        k = 3 if isotropic else 1
        if isotropic:
            S = S.sum(-1, keepdim=True)
        if lam is None:
            lam = k * (W + nu0) / (S + k * nu0 * s0)
        F = 0.5 * lam * (S + k * nu0 * s0) - 0.5 * k * (W + nu0) * lam.log()
        return (F / W).sum()

    llr, gr = _autograd(ref, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    # lam is a stationary point of F(x, lam)
    lam_ = lam.reshape(2, -1).clone().requires_grad_()
    dlam, = torch.autograd.grad(ref(x, lam_), lam_)
    assert dlam.abs().max() < 1e-10
    assert (h > 0).all()


def test_point_mse_map_sanity():
    torch.manual_seed(0)
    N, sd = 20000, torch.tensor([0.5, 1., 2.], **dbl)
    y = torch.randn(N, 3, **dbl) * 10
    x = y + torch.randn(N, 3, **dbl) * sd
    *_, lam = P.point_mse(x, y, lam=None, isotropic=False, return_lam=True)
    assert torch.allclose(lam, 1 / sd.square(), rtol=0.05)
    *_, lam = P.point_mse(x, y, lam=None, isotropic=True, return_lam=True)
    assert torch.allclose(lam, 1 / sd.square().mean(), rtol=0.05)
    # perfect alignment: finite precision, set by the prior
    *_, lam = P.point_mse(y, y, lam=None,
                          prior_variance=0.25, prior_dof=4, return_lam=True)
    assert torch.allclose(lam, torch.tensor((N + 4) / (4 * 0.25), **dbl))
    # class
    loss = losses.PointMSE()
    ll, g, h = loss.loss_grad_hess(x, y)
    assert torch.isfinite(ll) and g.shape == x.shape == h.shape


_ROBUST = ['tukey', 'cauchy', 'student', 'l1']


def _rho_ref(name, s2, D, c=None, nu=None):
    if name == 'tukey':
        c = P._tukey_c(D, 4.685) if c is None else c
        return c ** 2 / 6 * (1 - (1 - s2.clamp_max(c * c) / c ** 2) ** 3)
    if name in ('cauchy', 'student'):
        nu = 1. if name == 'cauchy' else 4.
        return (nu + D) / 2 * torch.log1p(s2 / nu)
    return s2.sqrt()


@pytest.mark.parametrize('rho', _ROBUST)
def test_point_robust_fixed_lam(rho):
    x = _rand(10, 3, seed=1, scale=2)
    y = _rand(10, 3, seed=2, scale=2)
    a = _weights(10, seed=4)
    lam = torch.tensor([0.5, 1., 2.], **dbl)
    ll, g, h = P.point_robust(x, y, rho=rho, lam=lam, weights=a)

    def ref(x):
        s2 = (lam * (x - y).square()).sum(-1)
        return (a * _rho_ref(rho, s2, 3)).sum() / a.sum()

    llr, gr = _autograd(ref, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    # IRLS Hessian: a w lam / W, with w = 2 drho/ds2 >= 0
    s2 = (lam * (x - y).square()).sum(-1).requires_grad_()
    w = 2 * torch.autograd.grad(_rho_ref(rho, s2, 3).sum(), s2)[0]
    assert torch.allclose(h, (a * w / a.sum())[:, None] * lam)
    assert (h >= 0).all()


@pytest.mark.parametrize('rho', _ROBUST)
@pytest.mark.parametrize('isotropic', [True, False])
def test_point_robust_estimated_lam(rho, isotropic):
    """Envelope theorem: gradient at the IRLS fixed point (lam, w) is
    the gradient of the profiled objective, and lam is stationary."""
    x = _rand(40, 3, seed=1)
    y = x + _rand(40, 3, seed=2, scale=0.3)
    y[:4] += 10                                         # outliers
    nu0, s0 = 4., 0.1
    ll, g, h, lam = P.point_robust(x, y, rho=rho, lam=None, prior_dof=nu0,
                                   prior_variance=s0, isotropic=isotropic,
                                   return_lam=True, tol=1e-12, max_iter=500)
    _, _, kappa = P._robust_fn(rho, 3)
    k = 3 if isotropic else 1

    def ref(x, lam):
        s2 = (lam * (x - y).square()).sum(-1)
        W = 40.
        F = _rho_ref(rho, s2, 3).sum()
        F = F + (0.5 * k * nu0 * s0 * lam).sum()
        F = F - 0.5 * kappa * k * (W + nu0) * lam.log().sum()
        return F / W

    lam = lam.detach()
    llr, gr = _autograd(lambda x: ref(x, lam), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    lam_ = lam.clone().requires_grad_()
    dlam, = torch.autograd.grad(ref(x, lam_), lam_)
    assert dlam.abs().max() < 1e-8
    assert (h >= 0).all()


def test_point_tukey_outliers():
    """Tukey's precision is not driven by gross outliers (MSE's is)"""
    torch.manual_seed(0)
    N = 5000
    y = torch.randn(N, 3, **dbl) * 10
    x = y + torch.randn(N, 3, **dbl) * 0.5
    x[:N // 5] += torch.randn(N // 5, 3, **dbl) * 50
    *_, lam_t = P.point_robust(x, y, rho='tukey', return_lam=True)
    *_, lam_m = P.point_mse(x, y, lam=None, return_lam=True)
    # Outliers have zero weight but count in the mean (as in robust.py),
    # so the M-estimate is inflated by ~1/(1 - 20%) (the fixed point of
    # 0.8 E[w(aX) aX] = kappa is a ~ 1.36), not driven to zero.
    assert 1 < lam_t.item() / 4 < 1.5
    assert lam_m.item() < 0.1
    loss = losses.PointTukey()
    loss.loss_grad_hess(x, y)
    assert loss.get_state()['lam'] is not None
    loss.clear_state()
    assert loss.get_state()['lam'] is None


# ----------------------------------------------------------------------
#   Chamfer
# ----------------------------------------------------------------------


def _chamfer_ref(x, y, side, a=None, b=None, lam=1., truncate=None,
                 sigma=None, prior=(1., 4.)):
    s0, nu0 = prior

    def one(src, tgt, w):
        d2 = _sqdist(src, tgt).min(-1).values
        if truncate is not None:
            rho = 0.5 * d2.clamp_max(truncate ** 2)
        elif sigma is not None:
            rho = 0.5 * sigma ** 2 * torch.log1p(d2 / sigma ** 2)
        else:
            rho = 0.5 * d2
        w = torch.ones_like(d2) if w is None else w
        W, S = w.sum(-1), (w * rho).sum(-1)
        if lam is None:
            l_ = (W + nu0) / (2 * S + nu0 * s0)
            return ((l_ * (S + 0.5 * nu0 * s0)
                     - 0.5 * (W + nu0) * l_.log()) / W).sum()
        return (lam * S / W).sum()

    if side == 'forward':
        return one(x, y, a)
    if side == 'reverse':
        return one(y, x, b)
    return 0.5 * (one(x, y, a) + one(y, x, b))


def test_nearest_neighbours_brute_force():
    x = _rand(3, 257, 3, seed=1, scale=20).float()
    y = _rand(3, 101, 3, seed=2, scale=20).float() + 100
    idx, d2 = P.nearest_neighbours(x, y, chunk_size=17)
    dref = _sqdist(x.double(), y.double())
    assert torch.equal(idx, dref.argmin(-1))
    assert torch.allclose(d2.double(), dref.min(-1).values, rtol=1e-5)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
@pytest.mark.parametrize('penalty', [{}, dict(truncate=1.), dict(sigma=0.7)])
@pytest.mark.parametrize('lam', [1.5, None])
def test_chamfer_value_grad(side, penalty, lam):
    x = _rand(2, 9, 3, seed=1)
    y = _rand(2, 14, 3, seed=2)
    a, b = _weights(2, 9, seed=3), _weights(2, 14, seed=4)
    ll, g, h = P.chamfer(x, y, side=side, lam=lam, weights=a,
                         fixed_weights=b, chunk_size=4, **penalty)

    def ref(x):
        return _chamfer_ref(x, y, side, a, b, lam=lam, **penalty)

    llr, gr = _autograd(ref, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    assert (h >= 0).all()


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
@pytest.mark.parametrize('penalty', [{}, dict(truncate=1.)])
def test_chamfer_hessian_is_gn(side, penalty):
    """Quadratic / truncated chamfer: the autograd Hessian is exactly the
    (block-diagonal, isotropic) GN Hessian, including the scattered
    reverse terms (moving points matched by several fixed points)."""
    x, y = _rand(6, 3, seed=5), _rand(13, 3, seed=6)
    _, _, h = P.chamfer(x, y, side=side, lam=2., **penalty)
    H = _ag_hessian(lambda x: _chamfer_ref(x, y, side, lam=2., **penalty), x)
    _assert_diag_hessian(h, H)


def test_chamfer_cauchy_hessian_irls():
    """Cauchy: Hessian = autograd Hessian of the IRLS surrogate"""
    x, y = _rand(6, 3, seed=5), _rand(13, 3, seed=6)
    sigma = 0.5
    _, _, h = P.chamfer(x, y, side='forward', sigma=sigma)
    d2 = _sqdist(x, y).min(-1).values
    w = 1 / (1 + d2 / sigma ** 2)
    idx = _sqdist(x, y).argmin(-1)
    H = _ag_hessian(lambda x: 0.5 * (w * (x - y[idx]).square().sum(-1))
                    .sum() / 6, x)
    _assert_diag_hessian(h, H)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
def test_chamfer_chunked_equals_dense(side):
    x, y = _rand(2, 50, 3, seed=7), _rand(2, 33, 3, seed=8)
    full = P.chamfer(x, y, side=side, lam=None, chunk_size=10 ** 6)
    for chunk in (1, 7):
        part = P.chamfer(x, y, side=side, lam=None, chunk_size=chunk)
        for u, v in zip(full, part):
            assert torch.allclose(u, v)


def test_chamfer_batch_broadcast():
    x = _rand(9, 3, seed=1)
    y = _rand(2, 12, 3, seed=2)
    ll, g, h = P.chamfer(x, y, side='symmetric')
    l0, g0, h0 = P.chamfer(x, y[0], side='symmetric')
    l1, g1, h1 = P.chamfer(x, y[1], side='symmetric')
    assert g.shape == h.shape == x.shape
    assert torch.allclose(ll, l0 + l1) and torch.allclose(g, g0 + g1)
    assert torch.allclose(h, h0 + h1)


# ----------------------------------------------------------------------
#   GMM / CPD
# ----------------------------------------------------------------------


def _gmm_ref(x, y, sigma, w, side, V, a=None, b=None, detach_P=False):
    D = x.shape[-1]

    def one(src, tgt, aw, bw):
        bw = (torch.ones(tgt.shape[0], **dbl) if bw is None else bw)
        aw = (torch.ones(src.shape[0], **dbl) if aw is None else aw)
        logits = (math.log1p(-w) + (bw / bw.sum()).log()
                  - 0.5 * D * math.log(2 * math.pi * sigma ** 2)
                  - _sqdist(src, tgt) / (2 * sigma ** 2))
        out = torch.full_like(logits[:, :1], math.log(w / V))
        lse = torch.cat([logits, out], -1).logsumexp(-1)
        if not detach_P:
            return -(aw * lse).sum() / aw.sum()
        # EM surrogate: responsibilities held fixed
        R = (logits - lse[:, None]).exp().detach()
        return (aw[:, None] * R * _sqdist(src, tgt)).sum() \
            / (2 * sigma ** 2) / aw.sum()

    if side == 'forward':
        return one(x, y, a, b)
    if side == 'reverse':
        return one(y, x, b, a)
    return 0.5 * (one(x, y, a, b) + one(y, x, b, a))


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
@pytest.mark.parametrize('weighted', [False, True])
def test_gmm_grad_hess(side, weighted):
    x, y = _rand(8, 3, seed=1), _rand(11, 3, seed=2)
    a = _weights(8, seed=3) if weighted else None
    b = _weights(11, seed=4) if weighted else None
    sigma, w, V = 0.8, 0.2, 30.
    ll, g, h, s2 = P.gmm(x, y, sigma, w=w, side=side, volume=V, weights=a,
                         fixed_weights=b, chunk_size=3, return_sigma2=True)
    llr, gr = _autograd(lambda x: _gmm_ref(x, y, sigma, w, side, V, a, b), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    # EM Hessian == autograd Hessian of the EM surrogate
    H = _ag_hessian(lambda x: _gmm_ref(x, y, sigma, w, side, V, a, b,
                                       detach_P=True), x)
    _assert_diag_hessian(h, H)
    assert (h >= 0).all()
    # the surrogate has the same gradient as the NLL (EM tangency)
    _, gs = _autograd(lambda x: _gmm_ref(x, y, sigma, w, side, V, a, b,
                                         detach_P=True), x)
    assert torch.allclose(gs, g)
    assert s2 > 0


def test_gmm_sigma2_em_update():
    x, y = _rand(8, 3, seed=1), _rand(11, 3, seed=2)
    sigma, w, V = 0.8, 0.2, 30.
    *_, s2 = P.gmm(x, y, sigma, w=w, volume=V, return_sigma2=True)
    # dense: sum P d2 / (D sum P), P over moving centroids (reverse)
    logits = (math.log1p(-w) - math.log(8) - 1.5 * math.log(2 * math.pi
              * sigma ** 2) - _sqdist(y, x) / (2 * sigma ** 2))
    lse = torch.cat([logits, torch.full_like(logits[:, :1],
                                             math.log(w / V))], -1)
    R = (logits - lse.logsumexp(-1, keepdim=True)).exp()
    ref = (R * _sqdist(y, x)).sum() / (3 * R.sum())
    assert torch.allclose(s2, ref)
    init = P.gmm_sigma2_init(x, y)
    assert torch.allclose(init, _sqdist(x, y).mean() / 3)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
def test_gmm_chunked_equals_dense(side):
    x, y = _rand(2, 40, 3, seed=7), _rand(2, 27, 3, seed=8)
    full = P.gmm(x, y, 1., side=side, chunk_size=10 ** 6, return_sigma2=True)
    for chunk in (1, 6):
        part = P.gmm(x, y, 1., side=side, chunk_size=chunk,
                     return_sigma2=True)
        for u, v in zip(full, part):
            assert torch.allclose(u, v)


# ----------------------------------------------------------------------
#   Kernel correlation / GMM-L2
# ----------------------------------------------------------------------


def _kc_ref(x, y, sigma, self_term, a=None, b=None, lam=1., majorizer=None):
    a = torch.ones(x.shape[0], **dbl) if a is None else a
    b = torch.ones(y.shape[0], **dbl) if b is None else b
    a, b = a / a.sum(), b / b.sum()
    k = (-_sqdist(x, y) / (4 * sigma ** 2)).exp()
    if majorizer is not None:
        # tangent (in |r|^2) of the cross term at the current points
        k0 = majorizer
        return lam * 2 * (a[:, None] * b * k0 * _sqdist(x, y)).sum() \
            / (4 * sigma ** 2)
    F = -2 * (a[:, None] * b * k).sum()
    if self_term:
        F = F + (a[:, None] * a * (-_sqdist(x, x) / (4 * sigma ** 2)).exp()).sum()
    return lam * F


@pytest.mark.parametrize('self_term', [True, False])
def test_kc_grad_hess(self_term):
    x, y = _rand(7, 3, seed=1), _rand(10, 3, seed=2)
    a, b = _weights(7, seed=3), _weights(10, seed=4)
    sigma, lam = 0.9, 2.
    ll, g, h = P.kernel_correlation(x, y, sigma, self_term=self_term,
                                    lam=lam, weights=a, fixed_weights=b,
                                    chunk_size=3)
    llr, gr = _autograd(lambda x: _kc_ref(x, y, sigma, self_term, a, b,
                                          lam), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    k0 = (-_sqdist(x, y) / (4 * sigma ** 2)).exp()
    H = _ag_hessian(lambda x: _kc_ref(x, y, sigma, self_term, a, b, lam,
                                      majorizer=k0), x)
    _assert_diag_hessian(h, H)
    assert (h >= 0).all()
    full = P.kernel_correlation(x, y, sigma, self_term=self_term, lam=lam,
                                weights=a, fixed_weights=b)
    for u, v in zip(full, (ll, g, h)):
        assert torch.allclose(u, v)


# ----------------------------------------------------------------------
#   Unpaired, N != M, outliers: translation recovered by GN steps
# ----------------------------------------------------------------------


def _translation_fit(loss, x0, y, steps):
    t = torch.zeros(3, **dbl)
    for _ in range(steps):
        _, g, h = loss.loss_grad_hess(x0 + t, y)
        t = t - g.sum(0) / h.sum(0)
    return t


@pytest.fixture
def unpaired_problem():
    g = torch.Generator().manual_seed(0)
    inliers = torch.rand(120, 3, generator=g, **dbl) * 60
    t_true = torch.tensor([2., -1.5, 1.], **dbl)
    # fixed: all inliers + 30 gross outliers
    y = torch.cat([inliers, torch.rand(30, 3, generator=g, **dbl) * 300
                   - 120])
    # moving: 80 of the inliers, displaced, + 8 outliers (N != M)
    x = torch.cat([inliers[:80] - t_true,
                   torch.rand(8, 3, generator=g, **dbl) * 300 - 120])
    return x, y, t_true


# Soft losses with a fixed width are slightly biased by the fixed points
# that have no counterpart (they still get some responsibility), which
# vanishes as sigma -> 0 (see the EM-sigma test). Chamfer with
# truncation is exact once the nearest neighbours are right.
@pytest.mark.parametrize('loss,steps,tol', [
    (losses.PointChamfer(side='forward', truncate=5.), 10, 1e-8),
    (losses.PointChamfer(side='forward', sigma=2.), 30, 1e-2),
    (losses.PointGMM(sigma=2., w=0.3, side='forward'), 30, 1e-2),
    (losses.PointGMM(sigma=1., w=0.3, side='reverse'), 30, 5e-2),
    (losses.PointGMM(sigma=1., w=0.3, side='symmetric'), 30, 5e-2),
    (losses.PointKC(sigma=1., self_term=False), 30, 1e-2),
])
def test_unpaired_outliers_translation(unpaired_problem, loss, steps, tol):
    x, y, t_true = unpaired_problem
    t = _translation_fit(loss, x, y, steps)
    assert (t - t_true).abs().max() < tol, t


def test_gmm_em_sigma_translation(unpaired_problem):
    """CPD-style: sigma estimated by EM (state), translation by GN"""
    x, y, t_true = unpaired_problem
    loss = losses.PointGMM(w=0.3, side='reverse')
    t = _translation_fit(loss, x, y, 60)
    assert (t - t_true).abs().max() < 1e-2, t
    assert loss.get_state()['sigma2'] < 1
    loss.clear_state()
    assert loss.get_state()['sigma2'] is None


def test_paired_translation():
    x = _rand(30, 3, seed=1, scale=10)
    t_true = torch.tensor([2., -1.5, 1.], **dbl)
    y = x + t_true
    y[:3] += 40                                       # outliers
    t = _translation_fit(losses.PointMSE(lam=1.), x, y, 1)
    assert not torch.allclose(t, t_true, atol=1e-2)   # biased by outliers
    t = _translation_fit(losses.PointMSE(lam=1.), x[3:], y[3:], 1)
    assert torch.allclose(t, t_true)                  # exact in one step
    t = _translation_fit(losses.PointTukey(), x, y, 20)
    assert (t - t_true).abs().max() < 1e-6
