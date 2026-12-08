"""Tests for the point-cloud losses (nitorch.tools.registration.losses.points)

Analytical gradients are compared with autograd on dense (N x M)
reference implementations, in double precision. Reference likelihoods
and priors are built from `torch.distributions` / `scipy.stats`, so that
the normalising terms are checked independently. With estimated
parameters, the reference is the full MAP objective at the returned
parameters, which must be a stationary point (so that the analytical
gradient is the exact gradient of the profiled objective). Hessians are
compared with the autograd Hessian of the loss (where it is exactly
Gauss-Newton) or of the IRLS / EM / MM surrogate (weights held fixed).
"""
import math
import pytest
import torch
from torch import distributions as dist
from nitorch.tools.registration.losses import points as P
from nitorch.tools.registration import losses

dbl = dict(dtype=torch.double)
NU0 = P.PRIOR_DOF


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


def _stationary(fn, *prm, atol=1e-7):
    """All partial derivatives of fn wrt prm vanish"""
    prm = [torch.as_tensor(p, **dbl).detach().clone().requires_grad_()
           for p in prm]
    grads = torch.autograd.grad(fn(*prm), prm)
    for p, g in zip(prm, grads):
        assert g.abs().max() < atol * max(1, p.abs().max().item()), (p, g)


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


def _gamma_lp(lam, k, s0=1., nu0=NU0):
    """log Gamma prior (mode 1/s0, nu0 pseudo-points of k components)"""
    lam = torch.as_tensor(lam, **dbl)
    a = torch.tensor(k * nu0 / 2 + 1, **dbl)
    return dist.Gamma(a, k * nu0 * s0 / 2).log_prob(lam)


def _beta_lp(p, mode=P.OUTLIER_PRIOR, dof=NU0):
    a = torch.tensor(1 + dof * mode, **dbl)
    b = torch.tensor(1 + dof * (1 - mode), **dbl)
    return dist.Beta(a, b).log_prob(p)


# ----------------------------------------------------------------------
#   Priors
# ----------------------------------------------------------------------


def test_priors_match_distributions():
    lam = torch.tensor([0.3, 1., 4.], **dbl)
    for k in (1, 3):
        assert torch.allclose(P._gamma_nlp(lam, k, NU0, 0.7),
                              -_gamma_lp(lam, k, 0.7))
        # MAP precision is the posterior mode
        S, n = torch.tensor(5., **dbl), torch.tensor(10., **dbl)
        lam_map = P._map_precision(S, n, k, NU0, 0.7)
        _stationary(lambda l: 0.5 * l * S - 0.5 * k * n * l.log()
                    - _gamma_lp(l, k, 0.7), lam_map)
    p = torch.tensor([0.05, 0.3], **dbl)
    assert torch.allclose(P._beta_nlp(p, 0.1, NU0), -_beta_lp(p))
    n_out, n = torch.tensor(3., **dbl), torch.tensor(20., **dbl)
    p_map = P._map_fraction(n_out, n, 0.1, NU0)
    _stationary(lambda q: -(n_out * q.log() + (n - n_out) * (-q).log1p())
                - _beta_lp(q), p_map)


# ----------------------------------------------------------------------
#   Paired
# ----------------------------------------------------------------------


def _gauss_nll(x, y, lam, a):
    """Weighted mean Gaussian NLL, lam: () or (D,) precision"""
    lam = torch.as_tensor(lam, **dbl).expand(x.shape[-1])
    lp = dist.Normal(y, lam.rsqrt()).log_prob(x).sum(-1)
    return -(a * lp).sum() / a.sum()


@pytest.mark.parametrize('lam', [2.5, torch.tensor([1., 2., 3.], **dbl)])
@pytest.mark.parametrize('weighted', [False, True])
def test_point_mse_fixed_lam(lam, weighted):
    x, y = _rand(9, 3, seed=1), _rand(9, 3, seed=2)
    a = _weights(9, seed=3) if weighted else None
    ll, g, h = P.point_mse(x, y, lam=lam, weights=a)
    aw = a if weighted else torch.ones(9, **dbl)
    llr, gr = _autograd(lambda x: _gauss_nll(x, y, lam, aw), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    _assert_diag_hessian(h, _ag_hessian(lambda x: _gauss_nll(x, y, lam, aw),
                                        x))


@pytest.mark.parametrize('isotropic', [True, False])
def test_point_mse_map_objective(isotropic):
    """lam=None: value = NLL - log prior (/W) at the MAP lam, which is
    stationary, and the gradient is exact for the profiled objective
    (autograd through the closed-form lam)."""
    x, y = _rand(11, 3, seed=1), _rand(11, 3, seed=2)
    a = _weights(11, seed=3)
    s0 = 0.7
    k = 3 if isotropic else 1
    ll, g, h, lam = P.point_mse(x, y, lam=None, weights=a,
                                isotropic=isotropic, prior_variance=s0,
                                return_lam=True)

    def objective(x, lam):
        lp = _gamma_lp(lam, k, s0).sum()
        return _gauss_nll(x, y, lam, a) - lp / a.sum()

    def profiled(x):
        S = (a[:, None] * (x - y).square()).sum(0)
        if isotropic:
            S = S.sum()
        lam = k * (a.sum() + NU0) / (S + k * NU0 * s0)
        return objective(x, lam)

    lam = lam.reshape(-1) if not isotropic else lam.reshape([])
    assert torch.allclose(ll, objective(x, lam))
    _stationary(lambda l: objective(x, l), lam)
    llr, gr = _autograd(profiled, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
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
    ll, *_, lam = P.point_mse(y, y, lam=None, prior_variance=0.25,
                              return_lam=True)
    assert torch.allclose(lam, torch.tensor((N + 4) / (4 * 0.25), **dbl))
    assert torch.isfinite(ll)
    loss = losses.PointMSE()
    ll, g, h = loss.loss_grad_hess(x, y)
    assert torch.isfinite(ll) and g.shape == x.shape == h.shape


_ROBUST = ['tukey', 'cauchy', 'student', 'l1']


def _robust_nll(name, x, y, lam, a):
    """Weighted mean NLL (Tukey: penalty only), independent references"""
    D = x.shape[-1]
    lam = torch.as_tensor(lam, **dbl).expand(D)
    r = x - y
    s2 = (lam * r.square()).sum(-1)
    if name == 'tukey':
        c = P._tukey_c(D, 4.685)
        val = c ** 2 / 6 * (1 - (1 - s2.clamp_max(c * c) / c ** 2) ** 3)
    elif name in ('cauchy', 'student'):
        nu = 1. if name == 'cauchy' else 4.
        if D == 1:
            val = -dist.StudentT(nu, 0., lam.rsqrt()).log_prob(r[..., 0])
        else:
            val = ((nu + D) / 2 * torch.log1p(s2 / nu)
                   - 0.5 * lam.log().sum() + math.lgamma(nu / 2)
                   - math.lgamma((nu + D) / 2)
                   + D / 2 * math.log(nu * math.pi))
    else:
        # exp(-|s|) normalised: 2, 2 pi, 8 pi for D = 1, 2, 3
        logz = {1: math.log(2), 2: math.log(2 * math.pi),
                3: math.log(8 * math.pi)}[D]
        val = s2.sqrt() - 0.5 * lam.log().sum() + logz
    return (a * val).sum() / a.sum()


@pytest.mark.parametrize('D', [1, 2, 3])
def test_robust_normalisers(D):
    """Student-t NLL vs scipy's multivariate_t; Laplace vs integration"""
    scipy_stats = pytest.importorskip('scipy.stats')
    r = _rand(1, D, seed=D)
    lam = torch.linspace(0.5, 2, D, **dbl)
    for nu in (1., 4.):
        ll = P.point_robust(r, torch.zeros_like(r), rho='student', nu=nu,
                            lam=lam, grad=False, hess=False)
        ref = -scipy_stats.multivariate_t(
            loc=[0.] * D, shape=torch.diag(1 / lam).numpy(),
            df=nu).logpdf(r[0].numpy())
        assert abs(ll.item() - ref) < 1e-10
    # Laplace: exp(-|u|) integrates to its normaliser (radial integral)
    _, _, _, logz = P._robust_fn('l1', D)
    t = torch.linspace(0, 60, 200001, **dbl)
    area = 2 * math.pi ** (D / 2) / math.gamma(D / 2)
    z = torch.trapezoid(area * t ** (D - 1) * (-t).exp(), t)
    assert abs(logz - z.log().item()) < 1e-6
    if D == 1:
        ll = P.point_robust(r, torch.zeros_like(r), rho='l1', lam=lam,
                            grad=False, hess=False)
        ref = -dist.Laplace(0., lam.rsqrt()).log_prob(r).sum()
        assert torch.allclose(ll, ref)


@pytest.mark.parametrize('rho', _ROBUST)
def test_point_robust_fixed_lam(rho):
    x = _rand(10, 3, seed=1, scale=2)
    y = _rand(10, 3, seed=2, scale=2)
    a = _weights(10, seed=4)
    lam = torch.tensor([0.5, 1., 2.], **dbl)
    ll, g, h = P.point_robust(x, y, rho=rho, lam=lam, weights=a)
    llr, gr = _autograd(lambda x: _robust_nll(rho, x, y, lam, a), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    # IRLS Hessian: a w lam / W, with w = 2 drho/ds2 >= 0
    rho_fn, w_fn, _, _ = P._robust_fn(rho, 3)
    s2 = (lam * (x - y).square()).sum(-1)
    assert torch.allclose(h, (a * w_fn(s2) / a.sum())[:, None] * lam)
    assert (h >= 0).all()


@pytest.mark.parametrize('rho', _ROBUST)
@pytest.mark.parametrize('isotropic', [True, False])
def test_point_robust_map_objective(rho, isotropic):
    """Value = NLL - log prior at the IRLS fixed point, which is
    stationary (envelope: the analytical gradient is exact)."""
    x = _rand(40, 3, seed=1)
    y = x + _rand(40, 3, seed=2, scale=0.3)
    y[:4] += 10                                         # outliers
    s0 = 0.1
    ll, g, h, lam = P.point_robust(x, y, rho=rho, lam=None,
                                   prior_variance=s0, isotropic=isotropic,
                                   return_lam=True, tol=1e-13, max_iter=2000)
    k = 3 if isotropic else 1
    a = torch.ones(40, **dbl)
    _, _, kappa, _ = P._robust_fn(rho, 3)

    def objective(x, lam):
        if rho == 'tukey':
            # M-estimator: kappa-scaled log term + Gamma-like penalty
            lam_ = lam.expand(3) if isotropic else lam
            F = _robust_nll(rho, x, y, lam_, a) * 40
            lam = lam.reshape(-1)
            F = F + (0.5 * k * NU0 * s0 * lam).sum()
            F = F - 0.5 * kappa * k * (40 + NU0) * lam.log().sum()
            return F / 40
        lp = _gamma_lp(lam, k, s0).sum()
        return _robust_nll(rho, x, y, lam, a) - lp / 40

    lam = lam.reshape([]) if isotropic else lam.reshape(-1)
    llr, gr = _autograd(lambda x: objective(x, lam), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    _stationary(lambda l: objective(x, l), lam)
    assert (h >= 0).all()


def test_point_tukey_outliers():
    """Tukey's precision is not driven by gross outliers (MSE's is)"""
    torch.manual_seed(0)
    N = 5000
    y = torch.randn(N, 3, **dbl) * 10
    x = y + torch.randn(N, 3, **dbl) * 0.5
    x[:N // 5] += torch.randn(N // 5, 3, **dbl) * 50
    *_, lam_t = P.point_robust(x, y, rho='tukey', return_lam=True)
    *_, lam_s = P.point_robust(x, y, rho='student', nu=1., return_lam=True)
    *_, lam_m = P.point_mse(x, y, lam=None, return_lam=True)
    # Outliers have zero weight but count in the mean (as in robust.py),
    # so the M-estimate is inflated by ~1/(1 - 20%), not driven to zero.
    assert 1 < lam_t.item() / 4 < 1.5
    assert 0.5 < lam_s.item() / 4 < 2
    assert lam_m.item() < 0.1
    loss = losses.PointTukey()
    loss.loss_grad_hess(x, y)
    assert loss.get_state()['lam'] is not None
    loss.clear_state()
    assert loss.get_state()['lam'] is None


# ----------------------------------------------------------------------
#   Chamfer
# ----------------------------------------------------------------------


def _dist_lp(d, model, lam, pi=None, L=None, nu=1.):
    """log density of the nearest-neighbour distances"""
    scale = torch.as_tensor(lam, **dbl).rsqrt()
    if model == 'student':
        return math.log(2) + dist.StudentT(nu, 0., scale).log_prob(d)
    lp = dist.HalfNormal(scale).log_prob(d)
    if model == 'mixture':
        lp = torch.logaddexp(torch.log1p(-pi) + lp,
                             (pi.log() - math.log(L)).expand_as(lp))
    return lp


def _chamfer_objective(x, y, side, model, prm, a=None, b=None, est=(),
                       s0=1., L=None, nu=1.):
    """Mean NLL - log prior (estimated parameters only) per side"""

    def one(src, tgt, w, p):
        d = _sqdist(src, tgt).min(-1).values.sqrt()
        w = torch.ones_like(d) if w is None else w
        lp = _dist_lp(d, model, p['lam'], p.get('outlier'), L, nu)
        F = -(w * lp).sum()
        if 'lam' in est:
            F = F - _gamma_lp(p['lam'], 1, s0)
        if 'outlier' in est:
            F = F - _beta_lp(p['outlier'])
        return F / w.sum()

    out = 0
    if side in ('forward', 'symmetric'):
        out = out + one(x, y, a, prm['forward'])
    if side in ('reverse', 'symmetric'):
        out = out + one(y, x, b, prm['reverse'])
    return out / (2 if side == 'symmetric' else 1)


def test_nearest_neighbours_brute_force():
    x = _rand(3, 257, 3, seed=1, scale=20).float()
    y = _rand(3, 101, 3, seed=2, scale=20).float() + 100
    idx, d2 = P.nearest_neighbours(x, y, chunk_size=17)
    dref = _sqdist(x.double(), y.double())
    assert torch.equal(idx, dref.argmin(-1))
    assert torch.allclose(d2.double(), dref.min(-1).values, rtol=1e-5)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
@pytest.mark.parametrize('model', ['gaussian', 'mixture', 'student'])
@pytest.mark.parametrize('estimate', [False, True])
def test_chamfer_objective_grad(side, model, estimate):
    x = _rand(9, 3, seed=1)
    y = _rand(14, 3, seed=2)
    y[:2] += 8                                          # outliers
    a, b = _weights(9, seed=3), _weights(14, seed=4)
    L = 20.
    kw = dict(side=side, model=model, weights=a, fixed_weights=b,
              outlier_range=L, chunk_size=4, return_params=True,
              tol=1e-14, max_iter=5000)
    if not estimate:
        kw.update(lam=1.5, outlier=0.2 if model == 'mixture' else None)
    ll, g, h, prm = P.chamfer(x, y, **kw)
    est = ()
    if estimate:
        est = ('lam', 'outlier') if model == 'mixture' else ('lam',)
    else:
        for p in prm.values():
            p['lam'] = torch.tensor(1.5, **dbl)
            if model == 'mixture':
                p['outlier'] = torch.tensor(0.2, **dbl)

    def objective(x, prm=prm):
        return _chamfer_objective(x, y, side, model, prm, a, b, est, L=L)

    llr, gr = _autograd(objective, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    assert (h >= 0).all()
    if estimate:
        for s, p in prm.items():
            names = list(est)

            def f(*v, s=s):
                q = {k: dict(prm[k]) for k in prm}
                q[s].update(dict(zip(names, v)))
                return objective(x, q)

            _stationary(f, *[p[n] for n in names])


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
def test_chamfer_gaussian_hessian_is_gn(side):
    """Gaussian chamfer with fixed lam: the autograd Hessian is exactly the
    (block-diagonal, isotropic) GN Hessian, including the scattered
    reverse terms (moving points matched by several fixed points)."""
    x, y = _rand(6, 3, seed=5), _rand(13, 3, seed=6)
    _, _, h, prm = P.chamfer(x, y, side=side, lam=2., return_params=True)
    for p in prm.values():
        p['lam'] = torch.tensor(2., **dbl)
    H = _ag_hessian(lambda x: _chamfer_objective(x, y, side, 'gaussian',
                                                 prm), x)
    _assert_diag_hessian(h, H)


@pytest.mark.parametrize('model', ['mixture', 'student'])
def test_chamfer_hessian_surrogate(model):
    """Mixture (EM) / Student (IRLS): Hessian = autograd Hessian of the
    surrogate 1/2 sum q lam d^2 / W with q held fixed"""
    x, y = _rand(6, 3, seed=5), _rand(13, 3, seed=6)
    _, _, h, prm = P.chamfer(x, y, model=model, outlier_range=10.,
                             return_params=True)
    lam = prm['forward']['lam']
    d2 = _sqdist(x, y).min(-1).values
    if model == 'student':
        q = 2 / (1 + lam * d2)
    else:
        pi = prm['forward']['outlier']
        lin = torch.log1p(-pi) + dist.HalfNormal(lam.rsqrt()).log_prob(
            d2.sqrt())
        q = (lin - torch.logaddexp(lin, pi.log() - math.log(10.))).exp()
    idx = _sqdist(x, y).argmin(-1)
    H = _ag_hessian(lambda x: 0.5 * lam * (q * (x - y[idx]).square().sum(-1))
                    .sum() / 6, x)
    _assert_diag_hessian(h, H)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
@pytest.mark.parametrize('model', ['gaussian', 'mixture'])
def test_chamfer_chunked_equals_dense(side, model):
    x, y = _rand(2, 50, 3, seed=7), _rand(2, 33, 3, seed=8)
    full = P.chamfer(x, y, side=side, model=model, chunk_size=10 ** 6)
    for chunk in (1, 7):
        part = P.chamfer(x, y, side=side, model=model, chunk_size=chunk)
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


def _directions(n, g):
    u = torch.randn(n, 3, generator=g, **dbl)
    return u / u.norm(dim=-1, keepdim=True)


def test_chamfer_mixture_recovers_parameters():
    """Data drawn from the model (fixed points far apart, so that each
    moving point's nearest neighbour is its source): 80% half-normal
    distances (scale 0.5 mm), 20% uniform on [0, L]"""
    g = torch.Generator().manual_seed(0)
    n_in, n_out, s, L = 1600, 400, 0.5, 50.
    grid = torch.stack(torch.meshgrid(*[torch.arange(13, **dbl)] * 3,
                                      indexing='ij'), -1).reshape(-1, 3)
    y = grid[:n_in + n_out] * 200                       # spacing >> L
    d = torch.cat([torch.randn(n_in, generator=g, **dbl).abs() * s,
                   torch.rand(n_out, generator=g, **dbl) * L])
    x = y + d[:, None] * _directions(n_in + n_out, g)
    *_, prm = P.chamfer(x, y, model='mixture', outlier_range=L,
                        return_params=True)
    p = prm['forward']
    assert abs(p['lam'].item() * s * s - 1) < 0.1, p
    assert abs(p['outlier'].item() - 0.2) < 0.03, p
    *_, prm = P.chamfer(x, y, model='gaussian', return_params=True)
    assert prm['forward']['lam'].item() * s * s < 0.01


def test_chamfer_mixture_random_outliers():
    """20% outlier points scattered among dense fixed points: their
    distances are not uniform on [0, L] (they are bounded by the point
    spacing), but the fraction is still recovered and the precision is
    only mildly biased (a few outliers are close to a fixed point)."""
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2000, 3, generator=g, **dbl) * 100
    n_in, n_out, s = 1600, 400, 0.5
    d = torch.randn(n_in, generator=g, **dbl).abs() * s
    x_in = y[:n_in] + d[:, None] * _directions(n_in, g)
    x_out = torch.rand(n_out, 3, generator=g, **dbl) * 100
    x = torch.cat([x_in, x_out])
    *_, prm = P.chamfer(x, y, model='mixture', return_params=True)
    p = prm['forward']
    assert abs(p['lam'].item() * s * s - 1) < 0.2, p
    assert abs(p['outlier'].item() - 0.2) < 0.03, p


# ----------------------------------------------------------------------
#   GMM / CPD
# ----------------------------------------------------------------------


def _gmm_nll(x, y, sigma2, w, side, V, a=None, b=None, detach_P=False):
    D = x.shape[-1]

    def one(src, tgt, aw, bw):
        bw = (torch.ones(tgt.shape[0], **dbl) if bw is None else bw)
        aw = (torch.ones(src.shape[0], **dbl) if aw is None else aw)
        comp = dist.MultivariateNormal(
            tgt, sigma2 * torch.eye(D, **dbl)).log_prob(src.unsqueeze(-2))
        logits = torch.log1p(-w) + (bw / bw.sum()).log() + comp
        out = (torch.as_tensor(w, **dbl).log() - math.log(V)).expand(
            logits.shape[0], 1)
        lse = torch.cat([logits, out], -1).logsumexp(-1)
        if not detach_P:
            return -(aw * lse).sum() / aw.sum()
        # EM surrogate: responsibilities held fixed
        R = (logits - lse[:, None]).exp().detach()
        return (aw[:, None] * R * _sqdist(src, tgt)).sum() \
            / (2 * sigma2) / aw.sum()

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
    sigma, w, V = 0.8, torch.tensor(0.2, **dbl), 30.
    ll, g, h = P.gmm(x, y, sigma, w=w, side=side, volume=V, weights=a,
                     fixed_weights=b, chunk_size=3)

    def nll(x, detach_P=False):
        return _gmm_nll(x, y, sigma ** 2, w, side, V, a, b, detach_P)

    llr, gr = _autograd(nll, x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    # EM Hessian == autograd Hessian of the EM surrogate
    _assert_diag_hessian(h, _ag_hessian(lambda x: nll(x, True), x))
    assert (h >= 0).all()
    # the surrogate has the same gradient as the NLL (EM tangency)
    _, gs = _autograd(lambda x: nll(x, True), x)
    assert torch.allclose(gs, g)


@pytest.mark.parametrize('side', ['reverse', 'symmetric'])
def test_gmm_map_objective(side):
    """sigma, w estimated by EM to convergence: value = NLL - log priors
    (Gamma on 1/sigma^2 with k = D, Beta on w), stationary in (sigma, w)"""
    x, y = _rand(8, 3, seed=1), _rand(11, 3, seed=2) * 1.5
    V, s0 = 30., 0.5
    ll, g, h, (s2, w) = P.gmm(x, y, side=side, volume=V, prior_variance=s0,
                              max_iter=5000, tol=1e-14, return_params=True)
    cprior = (1 / 11) if side == 'reverse' else (0.5 / 8 + 0.5 / 11)

    def objective(x, s2, w):
        F = _gmm_nll(x, y, s2, w, side, V)
        return F - cprior * (_gamma_lp(1 / s2, 3, s0) + _beta_lp(w))

    llr, gr = _autograd(lambda x: objective(x, s2, w), x)
    assert torch.allclose(ll, llr) and torch.allclose(g, gr)
    _stationary(lambda s2_, w_: objective(x, s2_, w_), s2, w)


def test_gmm_em_update():
    x, y = _rand(8, 3, seed=1), _rand(11, 3, seed=2)
    sigma, w, V = 0.8, 0.2, 30.
    for nu0 in (0, NU0):
        *_, (s2, _) = P.gmm(x, y, w=w, sigma_init=sigma, max_iter=0,
                            volume=V, prior_dof=nu0, return_params=True)
        # dense: (sum P d2 + D nu0 s0) / (D (sum P + nu0)), P over the
        # moving centroids (reverse)
        logits = (math.log1p(-w) - math.log(8) - 1.5 * math.log(
            2 * math.pi * sigma ** 2) - _sqdist(y, x) / (2 * sigma ** 2))
        lse = torch.cat([logits, torch.full_like(logits[:, :1],
                                                 math.log(w / V))], -1)
        R = (logits - lse.logsumexp(-1, keepdim=True)).exp()
        ref = ((R * _sqdist(y, x)).sum() + 3 * nu0) / (3 * (R.sum() + nu0))
        assert torch.allclose(s2, ref)
    init = P.gmm_sigma2_init(x, y)
    assert torch.allclose(init, _sqdist(x, y).mean() / 3)


@pytest.mark.parametrize('side', ['forward', 'reverse', 'symmetric'])
def test_gmm_chunked_equals_dense(side):
    x, y = _rand(2, 40, 3, seed=7), _rand(2, 27, 3, seed=8)
    full = P.gmm(x, y, side=side, chunk_size=10 ** 6, max_iter=3,
                 return_params=True)
    for chunk in (1, 6):
        part = P.gmm(x, y, side=side, chunk_size=chunk, max_iter=3,
                     return_params=True)
        for u, v in zip(full[:3], part[:3]):
            assert torch.allclose(u, v)
        for u, v in zip(full[3], part[3]):
            assert torch.allclose(u, v)


def test_gmm_recovers_parameters():
    """CPD with 20% uniform outliers: EM recovers sigma and w"""
    g = torch.Generator().manual_seed(0)
    N, sigma, L = 300, 0.7, 100.
    x = torch.rand(N, 3, generator=g, **dbl) * L
    y_in = x + torch.randn(N, 3, generator=g, **dbl) * sigma
    y_out = torch.rand(N // 4, 3, generator=g, **dbl) * L   # 20%
    y = torch.cat([y_in, y_out])
    *_, (s2, w) = P.gmm(x, y, volume=L ** 3, max_iter=200,
                        return_params=True)
    assert abs(s2.sqrt().item() / sigma - 1) < 0.05, s2.sqrt()
    assert abs(w.item() - 0.2) < 0.03, w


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
        F = F + (a[:, None] * a
                 * (-_sqdist(x, x) / (4 * sigma ** 2)).exp()).sum()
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
    # fixed: all inliers + 30 gross outliers (20%)
    y = torch.cat([inliers, torch.rand(30, 3, generator=g, **dbl) * 300
                   - 120])
    # moving: 80 of the inliers, displaced, + 8 outliers (N != M)
    x = torch.cat([inliers[:80] - t_true,
                   torch.rand(8, 3, generator=g, **dbl) * 300 - 120])
    return x, y, t_true


# Soft losses with a fixed width are slightly biased by the fixed points
# that have no counterpart (they still get some responsibility), which
# vanishes as sigma -> 0 (estimated by EM).
@pytest.mark.parametrize('loss,steps,tol', [
    (losses.PointChamfer(model='mixture'), 30, 1e-6),
    (losses.PointChamfer(model='cauchy'), 60, 1e-3),
    (losses.PointChamfer(side='symmetric', model='mixture'), 60, 1e-2),
    (losses.PointGMM(sigma=2., w=0.3, side='forward'), 30, 1e-2),
    (losses.PointGMM(sigma=1., w=0.3, side='reverse'), 30, 5e-2),
    (losses.PointGMM(), 60, 1e-2),
    (losses.PointGMM(side='symmetric'), 60, 1e-2),
    (losses.PointKC(sigma=1., self_term=False), 30, 1e-2),
])
def test_unpaired_outliers_translation(unpaired_problem, loss, steps, tol):
    x, y, t_true = unpaired_problem
    t = _translation_fit(loss, x, y, steps)
    assert (t - t_true).abs().max() < tol, t


def test_gmm_state(unpaired_problem):
    """CPD-style: sigma and w estimated by EM (state), translation by GN"""
    x, y, t_true = unpaired_problem
    loss = losses.PointGMM()
    t = _translation_fit(loss, x, y, 60)
    assert (t - t_true).abs().max() < 1e-2, t
    state = loss.get_state()
    assert state['sigma2'] < 1 and 0 < state['w'] < 1
    # `loss` does not change the state
    loss.loss(x + t, y)
    assert loss.get_state()['sigma2'] is state['sigma2']
    loss.clear_state()
    assert loss.get_state()['sigma2'] is None


def test_paired_translation():
    x = _rand(30, 3, seed=1, scale=10)
    t_true = torch.tensor([2., -1.5, 1.], **dbl)
    y = x + t_true
    y[:3] += 40                                       # outliers
    t = _translation_fit(losses.PointMSE(lam=1.), x, y, 1)
    assert not torch.allclose(t, t_true, atol=1e-2)   # biased by outliers
    t = _translation_fit(losses.PointMSE(), x[3:], y[3:], 1)
    assert torch.allclose(t, t_true)                  # exact in one step
    for loss in (losses.PointTukey(), losses.PointStudent()):
        t = _translation_fit(loss, x, y, 50)
        assert (t - t_true).abs().max() < 1e-3, (loss, t)


def test_gmm_em_iter0_initialises_once():
    """em_iter=0 and no state: the initial sigma2/w are stored, so they
    do not follow the warped points at later calls"""
    from nitorch.tools.registration.losses.points import PointGMM
    g = torch.Generator().manual_seed(0)
    fixed = torch.randn([60, 3], generator=g, dtype=torch.double) * 5
    loss = PointGMM(em_iter=0)
    loss.loss(fixed + 1, fixed)
    s2 = loss.get_state()['sigma2']
    assert s2 is not None
    loss.loss(fixed + 3, fixed)
    assert torch.equal(loss.get_state()['sigma2'], s2)
