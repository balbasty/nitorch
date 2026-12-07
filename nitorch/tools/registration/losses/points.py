"""Point-cloud losses for registration (paired and unpaired landmarks).

All losses take *moving* points `(..., N, D)` and *fixed* points
`(..., M, D)`, in mm, with optional non-negative per-point weights
`weights` `(..., N)` and `fixed_weights` `(..., M)`. Each returns the
loss (summed across batch elements), its gradient with respect to the
moving points `(..., N, D)`, and a positive semi-definite Hessian
approximation with respect to the moving points.

Hessian format
--------------
The Hessian is block-diagonal across points (no cross-point terms) and
each `D x D` block is diagonal, so it is returned as `(..., N, D)`: the
block of point `n` is `diag(h[..., n, :])`. All entries are >= 0. For
isotropic losses, the `D` entries of a point are equal. Depending on the
loss, it is the exact Hessian (paired MSE, quadratic chamfer, where the
nearest neighbours are locally constant), the IRLS / half-quadratic
Hessian (robust penalties), the EM Hessian (GMM: responsibilities held
fixed, i.e. the curvature of the EM surrogate, which majorises the
negative log-likelihood), or the curvature of a majoriser (kernel
correlation). A Gauss-Newton step `x - g / h` is therefore an
IRLS / EM / MM step.

Conventions
-----------
Losses are means over points (weighted), not sums, and distances are in
mm, as in `edt`: with a fixed `lam`, the value is in `lam * mm^2`.
`lam=None` MAP-estimates the precision under a Gamma prior (expected
variance `prior_variance`, in mm^2, with `prior_dof` pseudo-points, see
`mse.weighted_precision`). Unlike `MSE` and `EDTLoss`, the returned value
includes the prior terms, so that it is the *profiled* objective
`min_lam F(x, lam)`: the gradient (computed at the estimated `lam`) is
then its exact gradient.

Unpaired losses never build the `N x M` distance matrix: they loop over
chunks of `chunk_size` rows (default: so that a `B x chunk x M` matrix has
about `CHUNK_ELEMENTS` elements), so that memory is `O(chunk x M)`.
These functions compute gradients analytically and are not meant to be
differentiated by autograd.

Integration (design note, not implemented)
------------------------------------------
* nitorch's transforms pull: phi maps fixed-space coordinates to moving
  space. The natural point term therefore warps the *fixed* landmarks,
  `x_n = phi(p_n)`, and compares them with the static moving landmarks:
  call these losses as `loss(phi(p), q)`. Then side='forward' (mean over
  the fixed landmarks of the distance to the nearest moving landmark) is
  the point analogue of `edt`.
* Affine: `x_n = A p_n`. Chain rule, exact GN: `g_A = sum_n g_n [p_n;1]^T`,
  `H_A = sum_n [p_n;1][p_n;1]^T (x) diag(h_n)`, then through the Lie
  basis `dA/dtheta` as in the affine image pipeline (no grid involved).
* Dense (displacement/velocity on the fixed lattice): sample the
  displacement at the voxel coordinates of `p_n` (`grid_pull`, linear),
  call the loss, and splat `g` back with the adjoint (`grid_push`, same
  weights). Push `h` with the same weights `w_i` (not `w_i^2`): since
  `sum_i w_i = 1`, `diag(w_i h)` majorises the GN block `w w^T h`, so the
  result stays PSD and a valid preconditioner. For SVF/geodesic models,
  use the same small-deformation approximation as the image losses.
* Code: a `PointSimilarity` term next to `Similarity` in `pairwise_*`
  (added to the image terms with a user weight; with `lam=None` the
  point term is an NLL on the same scale as image NLLs), and a CLI
  block `@points <loss> --fix f --mov m [--weight w]` reading landmark
  files (csv/fcsv/json) in RAS mm, converted to voxels with the fixed
  image affine only for the dense splatting step.
"""
import math
import torch
from .base import OptimizationLoss
from .mse import PRIOR_DOF
from .robust import _tukey_kappa_joint, _tukey_c

__all__ = [
    'nearest_neighbours', 'point_mse', 'point_robust', 'chamfer', 'gmm',
    'gmm_sigma2_init', 'kernel_correlation',
    'PointLoss', 'PointMSE', 'PointRobust', 'PointMAD', 'PointTukey',
    'PointCauchy', 'PointStudent', 'PointChamfer', 'PointGMM', 'PointKC',
]

#: Target number of elements of a (batch x chunk x M) block
CHUNK_ELEMENTS = 2 ** 22


# ----------------------------------------------------------------------
#   Helpers
# ----------------------------------------------------------------------


def _prepare(moving, fixed, weights=None, fixed_weights=None, paired=False):
    """Broadcast batch dimensions and flatten them.

    Returns x (B, N, D), y (B, M, D), a (B, N) or None, b (B, M) or None,
    and the batch shape. Points are centred on the mean fixed point (all
    losses only depend on differences): this reduces cancellation in
    the `|x|^2 + |y|^2 - 2 x.y` expansion of squared distances.
    """
    if not torch.is_tensor(moving) or not torch.is_tensor(fixed):
        raise TypeError('Points must be tensors')
    if moving.dim() < 2 or fixed.dim() < 2:
        raise ValueError('Points must have shape (..., N, D)')
    N, D = moving.shape[-2:]
    M = fixed.shape[-2]
    if fixed.shape[-1] != D:
        raise ValueError(f'Moving and fixed points have different dimensions '
                         f'({D} vs {fixed.shape[-1]})')
    if paired and M != N:
        raise ValueError(f'Paired losses need as many moving ({N}) as '
                         f'fixed ({M}) points')
    dtype = torch.promote_types(moving.dtype, fixed.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    device = moving.device
    shapes = [moving.shape[:-2], fixed.shape[:-2]]
    if weights is not None:
        weights = torch.as_tensor(weights, dtype=dtype, device=device)
        shapes.append(weights.shape[:-1])
    if fixed_weights is not None:
        fixed_weights = torch.as_tensor(fixed_weights, dtype=dtype,
                                        device=device)
        shapes.append(fixed_weights.shape[:-1])
    batch = torch.broadcast_shapes(*shapes)
    x = moving.detach().to(dtype).expand(*batch, N, D).reshape(-1, N, D)
    y = fixed.detach().to(dtype=dtype, device=device)
    y = y.expand(*batch, M, D).reshape(-1, M, D)
    center = y.mean(-2, keepdim=True)
    x, y = x - center, y - center
    a = b = None
    if weights is not None:
        a = weights.expand(*batch, N).reshape(-1, N)
    if fixed_weights is not None:
        b = fixed_weights.expand(*batch, M).reshape(-1, M)
    return x, y, a, b, batch


def _sum_to(t, shape):
    """Sum a broadcast tensor back to `shape`"""
    while t.dim() > len(shape):
        t = t.sum(0)
    dims = [i for i, (s, ts) in enumerate(zip(shape, t.shape))
            if s == 1 and ts != 1]
    if dims:
        t = t.sum(dims, keepdim=True)
    return t


def _unbatch(t, batch, moving_shape):
    """(B, N, D) -> moving_shape (summing broadcast dimensions)"""
    t = t.reshape(*batch, *t.shape[1:])
    return _sum_to(t, moving_shape)


def _batch_param(p, batch, x):
    """Scalar or (*batch)-broadcastable tensor -> (B,) tensor"""
    p = torch.as_tensor(p, dtype=x.dtype, device=x.device)
    return p.expand(batch).reshape(-1)


def _sumweights(a, n, x):
    """Sum of weights per batch element: (B,)"""
    if a is None:
        return x.new_full([x.shape[0]], float(n))
    return a.sum(-1)


def _chunk(chunk_size, B, M):
    if chunk_size:
        return int(chunk_size)
    return max(1, CHUNK_ELEMENTS // max(1, B * M))


def _sqdist(x, y, y2):
    """Squared distances between x (B, c, D) and y (B, M, D) -> (B, c, M)"""
    d = torch.baddbmm(y2.unsqueeze(-2), x, y.transpose(-1, -2), alpha=-2)
    d += x.square().sum(-1, keepdim=True)
    return d.clamp_min_(0)


def _tiny(x):
    return torch.finfo(x.dtype).tiny


def _nn_index(src, tgt, chunk_size=None):
    """Index of the nearest target point for each source point (chunked)

    src (B, S, D), tgt (B, T, D) -> (B, S) long
    """
    B, S, _ = src.shape
    T = tgt.shape[-2]
    if T == 0:
        raise ValueError('Cannot match points to an empty point set')
    chunk = _chunk(chunk_size, B, T)
    t2 = tgt.square().sum(-1)
    idx = torch.empty([B, S], dtype=torch.long, device=src.device)
    for i in range(0, S, chunk):
        idx[:, i:i + chunk] = _sqdist(src[:, i:i + chunk], tgt, t2).argmin(-1)
    return idx


def _gather(points, idx):
    """points (B, T, D), idx (B, S) -> (B, S, D)"""
    return points.gather(1, idx.unsqueeze(-1).expand(-1, -1, points.shape[-1]))


def nearest_neighbours(source, target, chunk_size=None):
    """Nearest target point of each source point (exact, chunked).

    Parameters
    ----------
    source : (..., S, D) tensor
    target : (..., T, D) tensor
    chunk_size : int, optional
        Number of source points processed at once
        (memory is O(chunk_size * T)).

    Returns
    -------
    idx : (..., S) long tensor
        Index of the nearest target point.
    dist2 : (..., S) tensor
        Squared distance to it (computed from the coordinates, not from
        the `|x|^2 + |y|^2 - 2 x.y` expansion used for the search).
    """
    src, tgt, _, _, batch = _prepare(source, target)
    idx = _nn_index(src, tgt, chunk_size)
    d2 = (src - _gather(tgt, idx)).square().sum(-1)
    S = src.shape[-2]
    return idx.reshape(*batch, S), d2.reshape(*batch, S)


def _map_lam(srho, W, k, prior_variance, prior_dof, kappa=1.):
    """MAP precision and profiled objective

    F(lam) = [lam * (srho + k nu0 s0 / 2) - kappa k (W + nu0) / 2 log lam] / W
    with srho = sum(a rho) = sum(a w r^2) / 2 (quadratic). k is the number
    of squared residual components that share this precision.

    Returns lam and F(lam) at the minimiser
    lam = kappa k (W + nu0) / (2 srho + k nu0 s0).
    """
    nu0, s0 = prior_dof or 0, prior_variance
    num = kappa * k * (W + nu0)
    den = 2 * srho + k * nu0 * s0
    lam = num / den.clamp_min(_tiny(den))
    ll = (lam * (srho + 0.5 * k * nu0 * s0) - 0.5 * num * lam.log()) / W
    return lam, ll


# ----------------------------------------------------------------------
#   Paired losses
# ----------------------------------------------------------------------


def _lam_tensor(lam, batch, x):
    """lam: scalar or (..., 1|D) -> (B, 1, 1|D)"""
    lam = torch.as_tensor(lam, dtype=x.dtype, device=x.device)
    if lam.dim() == 0:
        return lam.reshape(1, 1, 1).expand(x.shape[0], 1, 1)
    return lam.expand(*batch, lam.shape[-1]).reshape(x.shape[0], 1, -1)


def point_mse(moving, fixed, lam=1, weights=None, isotropic=True,
              prior_variance=1., prior_dof=PRIOR_DOF, grad=True, hess=True,
              return_lam=False):
    """Mean squared error between paired points (Gaussian NLL).

        F = 1/2 sum_n a_n sum_d lam_d (x_nd - y_nd)^2 / sum_n a_n

    Parameters
    ----------
    moving, fixed : (..., N, D) tensor
        Paired points (mm).
    lam : float or (..., 1|D) tensor or None, default=1
        Precision (1/mm^2), isotropic or per axis. If None, MAP-estimated
        (per batch element) and the profiled objective is returned:
        `lam = k (W + nu0) / (S + k nu0 s0)` with `S = sum a r^2`
        (summed over axes if isotropic, `k = D`; per axis otherwise, `k=1`),
        `W = sum a`, `s0 = prior_variance` (per-axis variance, mm^2).
    weights : (..., N) tensor, optional
    isotropic : bool, default=True
        If `lam` is estimated: one precision for all axes.
    prior_variance : float, default=1
    prior_dof : float, default=PRIOR_DOF
    grad, hess, return_lam : bool

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess` (exact, diagonal)
    lam : (..., 1|D) tensor, if `return_lam`
    """
    x, y, a, _, batch = _prepare(moving, fixed, weights, paired=True)
    B, N, D = x.shape
    W = _sumweights(a, N, x)
    r = x - y
    ar2 = r.square()
    if a is not None:
        ar2 = ar2 * a.unsqueeze(-1)
    S = ar2.sum(-2)                                     # (B, D)
    if lam is None:
        k = D if isotropic else 1
        if isotropic:
            S = S.sum(-1, keepdim=True)
        lam, ll = _map_lam(0.5 * S, W.unsqueeze(-1), k,
                           prior_variance, prior_dof)
        ll = ll.sum()
        lam = lam.unsqueeze(-2)                         # (B, 1, 1|D)
    else:
        lam = _lam_tensor(lam, batch, x)
        ll = 0.5 * (S * lam.squeeze(-2)).sum(-1).div(W).sum()
    coef = (lam / W.reshape(B, 1, 1))
    if a is not None:
        coef = coef * a.unsqueeze(-1)
    out = [ll]
    if grad:
        out.append(_unbatch(coef * r, batch, moving.shape))
    if hess:
        out.append(_unbatch(coef.expand(B, N, D), batch, moving.shape))
    if return_lam:
        out.append(lam.reshape(*batch, lam.shape[-1]))
    return tuple(out) if len(out) > 1 else out[0]


# Robust penalties, as functions of the squared standardised norm s2.
# rho(s2): penalty, with rho ~ s2/2 near zero (except l1: rho = s)
# w(s2) = 2 d rho / d s2: IRLS weight
# kappa: target of mean(w s2)/C at the estimated precision (see robust.py)


def _robust_fn(name, C, c=None, nu=None, eps=1e-5):
    name = name.lower()
    if name in ('tukey', 'tuk'):
        c = _tukey_c(C, 4.685) if c is None else float(c)
        c2 = c * c

        def rho(s2):
            return (1 - (1 - s2.clamp_max(c2) / c2) ** 3) * (c2 / 6)

        def weight(s2):
            return (1 - s2 / c2).clamp_min(0).square()

        kappa = _tukey_kappa_joint(c, C)
    elif name in ('student', 'cauchy', 't'):
        if name == 'cauchy':
            if nu is not None and nu != 1:
                raise ValueError('Cauchy is Student-t with nu = 1')
            nu = 1.
        nu = 4. if nu is None else float(nu)
        h = nu + C

        def rho(s2):
            return (0.5 * h) * (s2 / nu).log1p()

        def weight(s2):
            return h / (nu + s2)

        kappa = 1.
    elif name in ('l1', 'mad', 'laplace'):
        def rho(s2):
            return s2.sqrt()

        def weight(s2):
            return s2.sqrt().clamp_min(eps).reciprocal()

        kappa = 1.
    else:
        raise ValueError(f'Unknown robust penalty {name}')
    return rho, weight, kappa


def point_robust(moving, fixed, rho='tukey', lam=None, weights=None,
                 isotropic=True, c=None, nu=None, prior_variance=1.,
                 prior_dof=PRIOR_DOF, lam_init=None, max_iter=64, tol=1e-6,
                 grad=True, hess=True, return_lam=False):
    """Robust (IRLS) loss between paired points.

    The penalty acts on the norm of the standardised residual vector,
    `s_n^2 = sum_d lam_d r_nd^2` (joint across axes, as `joint=True` in
    `robust.py`, with C = D):

        F = [sum_n a_n rho(s_n) + prior/log terms] / sum_n a_n

    rho :
        'tukey'   : c^2/6 (1 - (1 - s^2/c^2)^3)_+ (default c = c(D),
                    see `robust._tukey_c`)
        'student' : (nu + D)/2 log(1 + s^2/nu) (multivariate Student-t
                    NLL, default nu = 4)
        'cauchy'  : Student with nu = 1
        'l1'      : s (multivariate Laplace NLL; weights clamped at
                    s >= 1e-5)

    If `lam` is None, the precision is jointly estimated by IRLS (as in
    `RobustLoss`), as the minimiser of
        F = [sum a rho(s) + lam k nu0 s0/2 - kappa k (W + nu0)/2 log lam] / W
    (per precision component, k = D if isotropic else 1, kappa as in
    `robust.py`), and the profiled value is returned. By the envelope
    theorem the returned gradient `a w lam r / W` is its exact gradient.
    The Hessian is the IRLS (half-quadratic) one, `a w lam / W >= 0`.

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess`
    lam : (..., 1|D) tensor, if `return_lam`
    """
    x, y, a, _, batch = _prepare(moving, fixed, weights, paired=True)
    B, N, D = x.shape
    W = _sumweights(a, N, x).reshape(B, 1)
    rho_fn, w_fn, kappa = _robust_fn(rho, D, c, nu)
    r = x - y
    r2 = r.square()                                     # (B, N, D)
    a_ = a if a is not None else torch.ones_like(r2[..., 0])

    def reweight(lam):
        s2 = (r2 * lam).sum(-1)                         # (B, N)
        return s2, w_fn(s2)

    def stats(w):
        S = ((w * a_).unsqueeze(-1) * r2).sum(-2)       # (B, D)
        return S.sum(-1, keepdim=True) if isotropic else S

    if lam is None:
        k = D if isotropic else 1
        nu0, s0 = prior_dof or 0, prior_variance
        if lam_init is None:
            S = stats(torch.ones_like(a_))
            lam = k * (W + nu0) / (S + k * nu0 * s0).clamp_min(_tiny(S))
        else:
            lam = torch.as_tensor(lam_init, dtype=x.dtype, device=x.device)
            lam = lam.expand(*batch, 1 if isotropic else D).reshape(B, -1)
        lam = lam.unsqueeze(-2)                         # (B, 1, 1|D)
        num = kappa * k * (W + nu0)
        for _ in range(max_iter):
            lam_prev = lam
            _, w = reweight(lam)
            S = stats(w) + k * nu0 * s0
            lam = (num / S.clamp_min(_tiny(S))).unsqueeze(-2)
            if (lam / lam_prev).log().abs().max() < tol:
                break
        s2, w = reweight(lam)
        lam_ = lam.squeeze(-2)                          # (B, 1|D)
        ll = (a_ * rho_fn(s2)).sum(-1, keepdim=True)
        ll = ll + 0.5 * k * nu0 * s0 * lam_.sum(-1, keepdim=True)
        ll = ll - 0.5 * num * lam_.log().sum(-1, keepdim=True)
        ll = ll.div(W).sum()
    else:
        lam = _lam_tensor(lam, batch, x)
        s2, w = reweight(lam)
        ll = (a_ * rho_fn(s2)).sum(-1, keepdim=True).div(W).sum()

    coef = (a_ * w / W).unsqueeze(-1) * lam             # (B, N, 1|D)
    out = [ll]
    if grad:
        out.append(_unbatch(coef * r, batch, moving.shape))
    if hess:
        out.append(_unbatch(coef.expand(B, N, D), batch, moving.shape))
    if return_lam:
        out.append(lam.reshape(*batch, lam.shape[-1]))
    return tuple(out) if len(out) > 1 else out[0]


# ----------------------------------------------------------------------
#   Chamfer / closest point
# ----------------------------------------------------------------------


def _distance_penalty(d2, truncate=None, sigma=None):
    """rho(d) (~ d^2/2 near zero) and IRLS weight w = 2 drho/d(d^2)"""
    if truncate is not None and sigma is not None:
        raise ValueError('Use either `truncate` or `sigma`, not both')
    if truncate is not None:
        t2 = float(truncate) ** 2
        return 0.5 * d2.clamp_max(t2), (d2 < t2).to(d2.dtype)
    if sigma is not None:
        s2 = float(sigma) ** 2
        z = d2 / s2
        return (0.5 * s2) * z.log1p(), (1 + z).reciprocal()
    return 0.5 * d2, torch.ones_like(d2)


def _chamfer_side(src, tgt, a, lam, batch, truncate, sigma,
                  prior_variance, prior_dof, chunk_size):
    """One-sided chamfer: mean over `src` of rho(distance to tgt)

    Returns ll (B,), residuals r = src - nn(src) (B, S, D), nn index
    (B, S) and the per-point coefficient lam a w / W (B, S).
    """
    B, S, _ = src.shape
    idx = _nn_index(src, tgt, chunk_size)
    r = src - _gather(tgt, idx)
    rho, w = _distance_penalty(r.square().sum(-1), truncate, sigma)
    W = _sumweights(a, S, src)
    if a is not None:
        rho, w = rho * a, w * a
    srho = rho.sum(-1)
    if lam is None:
        lam, ll = _map_lam(srho, W, 1, prior_variance, prior_dof)
    else:
        lam = _batch_param(lam, batch, src)
        ll = lam * srho / W
    coef = w * (lam / W).unsqueeze(-1)
    return ll, r, idx, coef


def chamfer(moving, fixed, side='forward', lam=1, truncate=None, sigma=None,
            weights=None, fixed_weights=None, prior_variance=1.,
            prior_dof=PRIOR_DOF, chunk_size=None, grad=True, hess=True):
    """Chamfer (closest point) distance between unpaired point sets.

    forward : F = lam sum_n a_n rho(d(x_n, Y)) / sum a   (moving -> fixed)
    reverse : F = lam sum_m b_m rho(d(y_m, X)) / sum b   (fixed -> moving)
    symmetric : (forward + reverse) / 2

    where d(p, Q) is the distance from p to its nearest neighbour in Q
    (exact, computed blockwise with O(chunk * M) memory). In the reverse
    direction, the gradient of each fixed point's term goes to its
    nearest moving point (scattered with `scatter_add`); moving points
    that are nobody's nearest neighbour get zero gradient and Hessian.

    Parameters
    ----------
    moving : (..., N, D) tensor
    fixed : (..., M, D) tensor
    side : {'forward', 'reverse', 'symmetric'}
    lam : float or (...) tensor or None, default=1
        Precision of the distances (1/mm^2). If None, MAP-estimated per
        side and batch element, `lam = (W + nu0) / (2 sum a rho + nu0 s0)`
        (which is `edt`'s estimate for the quadratic penalty), and the
        profiled objective is returned.
    truncate : float, optional
        Truncated quadratic: rho(d) = min(d, truncate)^2 / 2 (mm).
    sigma : float, optional
        Cauchy penalty: rho(d) = sigma^2/2 log(1 + d^2/sigma^2) (mm).
        Default: quadratic, rho(d) = d^2/2.
    weights : (..., N) tensor, optional
    fixed_weights : (..., M) tensor, optional
    prior_variance, prior_dof : float
        Gamma prior on lam (expected squared distance, in mm^2).
    chunk_size : int, optional

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess`
        GN / IRLS Hessian `lam a w / W` (exact for the quadratic penalty
        while the nearest neighbours do not change).
    """
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    B, N, D = x.shape
    if side not in ('forward', 'reverse', 'symmetric'):
        raise ValueError(f'Unknown side {side}')
    opt = dict(truncate=truncate, sigma=sigma, prior_variance=prior_variance,
               prior_dof=prior_dof, chunk_size=chunk_size)
    ll = 0
    g = torch.zeros_like(x)
    h = torch.zeros_like(x[..., 0])
    half = 0.5 if side == 'symmetric' else 1.
    if side in ('forward', 'symmetric'):
        llf, r, _, coef = _chamfer_side(x, y, a, lam, batch, **opt)
        ll += half * llf.sum()
        g += (half * coef).unsqueeze(-1) * r
        h += half * coef
    if side in ('reverse', 'symmetric'):
        llr, r, idx, coef = _chamfer_side(y, x, b, lam, batch, **opt)
        ll += half * llr.sum()
        # r = y_m - x_n(m): d rho / d x_n(m) = -w r
        g.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, D),
                       (-half * coef).unsqueeze(-1) * r)
        h.scatter_add_(1, idx, half * coef)
    out = [ll]
    if grad:
        out.append(_unbatch(g, batch, moving.shape))
    if hess:
        out.append(_unbatch(h.unsqueeze(-1).expand(B, N, D), batch,
                            moving.shape))
    return tuple(out) if len(out) > 1 else out[0]


# ----------------------------------------------------------------------
#   Gaussian mixture / CPD
# ----------------------------------------------------------------------


def gmm_sigma2_init(moving, fixed, weights=None, fixed_weights=None):
    """CPD's initial variance: mean_{n,m} |x_n - y_m|^2 / D (closed form,
    no N x M matrix). Returns a (...) tensor."""
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    D = x.shape[-1]

    def moments(p, w):
        if w is None:
            return p.mean(-2), p.square().sum(-1).mean(-1)
        w = w / w.sum(-1, keepdim=True)
        return (w.unsqueeze(-1) * p).sum(-2), (w * p.square().sum(-1)).sum(-1)

    mx, sx = moments(x, a)
    my, sy = moments(y, b)
    s2 = (sx + sy - 2 * (mx * my).sum(-1)) / D
    return s2.reshape(batch)


def _bbox_volume(y, sigma2):
    """Volume of the bounding box of y, each extent >= sqrt(2 pi) sigma"""
    ext = y.max(-2).values - y.min(-2).values           # (B, D)
    ext = torch.maximum(ext, (2 * math.pi * sigma2).sqrt().unsqueeze(-1))
    return ext.prod(-1)


def _gmm_side(src, tgt, a, b, sigma2, w_out, volume, src_moving, chunk_size):
    """NLL of `src` under the GMM with centroids `tgt` (+ uniform outliers)

        F = -sum_s a_s log[(1-w) sum_t b~_t N(src_s; tgt_t, sigma2 I) + w/V]
            / sum_s a_s

    Returns ll (B,), gradient and EM Hessian wrt the moving set (src if
    `src_moving`, else tgt), and the EM statistics for sigma2.
    """
    B, S, D = src.shape
    T = tgt.shape[-2]
    A = _sumweights(a, S, src)
    if b is None:
        logpi = src.new_full([B, T], -math.log(T))
    else:
        logpi = (b / b.sum(-1, keepdim=True)).log()
    s2 = sigma2.reshape(B, 1, 1)
    lognorm = -0.5 * D * (2 * math.pi * sigma2).log()   # (B,)
    logpi = logpi + lognorm.unsqueeze(-1)
    if w_out > 0:
        logpi = logpi + math.log1p(-w_out)
        logout = (math.log(w_out) - volume.log()).reshape(B, 1)
    else:
        logout = None
    chunk = _chunk(chunk_size, B, T)
    t2 = tgt.square().sum(-1)

    nll = src.new_zeros([B])
    em_num = src.new_zeros([B])
    em_den = src.new_zeros([B])
    if src_moving:
        g = torch.empty_like(src)
        h = src.new_empty([B, S])
    else:
        csum = src.new_zeros([B, T])
        vsum = torch.zeros_like(tgt)
    for i in range(0, S, chunk):
        sc = src[:, i:i + chunk]
        ac = a[:, i:i + chunk] if a is not None else None
        d2 = _sqdist(sc, tgt, t2)                       # (B, c, T)
        logits = d2.div(-2 * s2).add_(logpi.unsqueeze(-2))
        lse = logits.logsumexp(-1)                      # (B, c)
        if logout is not None:
            lse = torch.logaddexp(lse, logout.expand_as(lse))
        P = logits.sub_(lse.unsqueeze(-1)).exp_()       # responsibilities
        del logits
        if ac is not None:
            nll -= (ac * lse).sum(-1)
            aP = P * ac.unsqueeze(-1)
        else:
            nll -= lse.sum(-1)
            aP = P
        em_num += (aP * d2).sum([-1, -2])
        em_den += aP.sum([-1, -2])
        del d2
        if src_moving:
            rows = aP.sum(-1)                           # (B, c)
            g[:, i:i + chunk] = sc * rows.unsqueeze(-1) - aP.bmm(tgt)
            h[:, i:i + chunk] = rows
        else:
            csum += aP.sum(-2)
            vsum += aP.transpose(-1, -2).bmm(sc)
    if not src_moving:
        g = tgt * csum.unsqueeze(-1) - vsum
        h = csum
    scale = (sigma2 * A).reshape(B, 1)
    g = g / scale.unsqueeze(-1)
    h = h / scale
    return nll / A, g, h, em_num / A, em_den / A


def gmm(moving, fixed, sigma, w=0.1, side='reverse', volume=None,
        weights=None, fixed_weights=None, chunk_size=None, grad=True,
        hess=True, return_sigma2=False):
    """Gaussian mixture (soft-assignment) negative log-likelihood.

    reverse (default, CPD: Myronenko & Song) : the fixed points are
        samples of a GMM centred on the moving points, with a uniform
        outlier component:
            F = -sum_m b_m log[(1-w) sum_n a~_n N(y_m; x_n, sigma^2 I)
                               + w/V] / sum b
    forward : the moving points are samples of a GMM centred on the
        fixed points (soft version of the forward chamfer distance).
    symmetric : (forward + reverse) / 2

    a~, b~ are the weights normalised to sum to one (uniform if not
    given). Responsibilities are computed blockwise with a chunked
    logsumexp, so memory is O(chunk * M) (forward) or O(chunk * N)
    (reverse).

    Parameters
    ----------
    moving : (..., N, D) tensor
    fixed : (..., M, D) tensor
    sigma : float or (...) tensor
        Standard deviation of the Gaussian components (mm).
    w : float in [0, 1), default=0.1
        Weight of the uniform outlier component.
    side : {'reverse', 'forward', 'symmetric'}
    volume : float or (...) tensor, optional
        Volume of the support of the uniform outlier density (mm^D).
        Default: bounding box of the fixed points, each extent being at
        least sqrt(2 pi) sigma.
    weights, fixed_weights : (..., N), (..., M) tensor, optional
    chunk_size : int, optional
    return_sigma2 : bool
        Also return the EM update of sigma^2 (`sum P d^2 / (D sum P)`,
        (...) tensor), computed in the same pass.

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
        Exact gradient: sum P (x_n - y_m) / sigma^2 (weighted).
    hess : (..., N, D) tensor, if `hess`
        EM Hessian: sum P / sigma^2 (weighted), the curvature of the EM
        surrogate (majoriser) of the NLL. PSD; a GN step is an EM M-step.
    sigma2 : (...) tensor, if `return_sigma2`
    """
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    B, N, D = x.shape
    if side not in ('forward', 'reverse', 'symmetric'):
        raise ValueError(f'Unknown side {side}')
    if not 0 <= w < 1:
        raise ValueError('The outlier weight must be in [0, 1)')
    sigma2 = _batch_param(sigma, batch, x).square()
    if volume is None:
        volume = _bbox_volume(y, sigma2)
    else:
        volume = _batch_param(volume, batch, x)
    opt = dict(w_out=w, volume=volume, chunk_size=chunk_size)
    half = 0.5 if side == 'symmetric' else 1.
    ll = 0
    g = torch.zeros_like(x)
    h = torch.zeros_like(x[..., 0])
    num = den = 0
    if side in ('forward', 'symmetric'):
        llf, gf, hf, nf, df = _gmm_side(x, y, a, b, sigma2, src_moving=True,
                                        **opt)
        ll, g, h = ll + half * llf.sum(), g + half * gf, h + half * hf
        num, den = num + nf, den + df
    if side in ('reverse', 'symmetric'):
        llr, gr, hr, nr, dr = _gmm_side(y, x, b, a, sigma2, src_moving=False,
                                        **opt)
        ll, g, h = ll + half * llr.sum(), g + half * gr, h + half * hr
        num, den = num + nr, den + dr
    out = [ll]
    if grad:
        out.append(_unbatch(g, batch, moving.shape))
    if hess:
        out.append(_unbatch(h.unsqueeze(-1).expand(B, N, D), batch,
                            moving.shape))
    if return_sigma2:
        s2 = num / (D * den).clamp_min(_tiny(den))
        out.append(s2.reshape(batch))
    return tuple(out) if len(out) > 1 else out[0]


# ----------------------------------------------------------------------
#   Kernel correlation / GMM-L2
# ----------------------------------------------------------------------


def _kc_pass(src, tgt, a, b, s2, chunk_size):
    """sum_{s,t} a_s b_t k(src_s - tgt_t), k = exp(-d^2 / (2 s2)), and
    d/dsrc_s, sum_t b_t k / s2 (all weights normalised)"""
    B, S, D = src.shape
    T = tgt.shape[-2]
    chunk = _chunk(chunk_size, B, T)
    t2 = tgt.square().sum(-1)
    s2_ = s2.reshape(B, 1, 1)
    val = src.new_zeros([B])
    g = torch.empty_like(src)
    h = src.new_empty([B, S])
    for i in range(0, S, chunk):
        sc = src[:, i:i + chunk]
        k = _sqdist(sc, tgt, t2).div_(-2 * s2_).exp_()  # (B, c, T)
        k = k * b.unsqueeze(-2)
        rows = k.sum(-1)                                # (B, c)
        ac = a[:, i:i + chunk]
        val += (ac * rows).sum(-1)
        # d/dsrc_s of a_s sum_t b_t k_st = -a_s sum_t b_t k_st (s - t) / s2
        g[:, i:i + chunk] = (sc * rows.unsqueeze(-1) - k.bmm(tgt)) \
            * (-ac / s2_.squeeze(-1)).unsqueeze(-1)
        h[:, i:i + chunk] = ac * rows / s2_.squeeze(-1)
    return val, g, h


def kernel_correlation(moving, fixed, sigma, self_term=True, lam=1,
                       weights=None, fixed_weights=None, chunk_size=None,
                       grad=True, hess=True):
    """GMM-L2 distance (Jian & Vemuri) / kernel correlation (Tsin & Kanade).

    With f = sum a~_n N(x_n, sigma^2) and g = sum b~_m N(y_m, sigma^2)
    (weights normalised to one), ||f - g||^2 = int f^2 - 2 int fg + int g^2
    and int N(x, s^2) N(y, s^2) is a Gaussian kernel of variance 2 sigma^2.
    With kernels scaled to a unit peak, k(r) = exp(-|r|^2 / (4 sigma^2)):

        F = lam [sum_{n,n'} a~ a~' k(x_n - x_n') - 2 sum_{n,m} a~ b~ k(x_n - y_m)]

    (the constant int g^2 is omitted, so F >= -sum b~ b~' k(y - y')).
    With `self_term=False`, only the cross (kernel correlation) term is
    kept: this is enough for rigid transforms, but the self term
    penalises the collapse of the moving points for flexible ones.

    The Hessian majorises the cross term: since -exp(-u) is concave in
    u = |r|^2, it lies under its tangent in u, whose curvature in x is
    `2 lam a~_n sum_m b~_m k_nm / (2 sigma^2) I`. This is the PSD part of
    the exact cross-term Hessian. The self term (repulsive) only
    contributes to the gradient.

    Parameters
    ----------
    moving : (..., N, D) tensor
    fixed : (..., M, D) tensor
    sigma : float or (...) tensor
        Width of the Gaussians (mm). The kernel has variance 2 sigma^2.
    self_term : bool, default=True
    lam : float or (...) tensor, default=1
    weights, fixed_weights, chunk_size

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess`
    """
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    B, N, D = x.shape
    M = y.shape[-2]
    a = (torch.full_like(x[..., 0], 1 / N) if a is None
         else a / a.sum(-1, keepdim=True))
    b = (torch.full_like(y[..., 0], 1 / M) if b is None
         else b / b.sum(-1, keepdim=True))
    s2 = 2 * _batch_param(sigma, batch, x).square()
    lam = _batch_param(lam, batch, x)
    val, g, h = _kc_pass(x, y, a, b, s2, chunk_size)
    ll = -2 * val
    g = -2 * g
    h = 2 * h
    if self_term:
        vs, gs, _ = _kc_pass(x, x, a, a, s2, chunk_size)
        ll = ll + vs
        g = g + 2 * gs      # x_n appears as both source and target
    ll = (lam * ll).sum()
    g = g * lam.reshape(B, 1, 1)
    h = h * lam.reshape(B, 1)
    out = [ll]
    if grad:
        out.append(_unbatch(g, batch, moving.shape))
    if hess:
        out.append(_unbatch(h.unsqueeze(-1).expand(B, N, D), batch,
                            moving.shape))
    return tuple(out) if len(out) > 1 else out[0]


# ----------------------------------------------------------------------
#   OptimizationLoss wrappers
# ----------------------------------------------------------------------


class PointLoss(OptimizationLoss):
    """Base class for point-cloud losses.

    `loss(moving, fixed, weights=None, fixed_weights=None, **overload)`
    with moving (..., N, D) and fixed (..., M, D) points in mm.
    The Hessian returned by `loss_grad_hess` is (..., N, D): the
    diagonal of the per-point blocks of a PSD Hessian (see module doc).
    """

    order = 2           # Hessian defined
    options = []        # attributes that can be overloaded per call

    def _options(self, kwargs):
        if 'mask' in kwargs:
            mask = kwargs.pop('mask')
            if kwargs.get('weights', None) is None:
                kwargs['weights'] = mask
        for key in self.options:
            kwargs.setdefault(key, getattr(self, key))
        return kwargs

    def _call(self, moving, fixed, grad, hess, **kwargs):
        raise NotImplementedError

    def loss(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, False, False, **kwargs)

    def loss_grad(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, False, **kwargs)

    def loss_grad_hess(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, True, **kwargs)


class PointMSE(PointLoss):
    """Mean squared error between paired points (see `point_mse`)."""

    options = ['lam', 'isotropic', 'prior_variance', 'prior_dof']

    def __init__(self, lam=None, isotropic=True, prior_variance=1.,
                 prior_dof=PRIOR_DOF):
        """
        Parameters
        ----------
        lam : float or (..., 1|D) tensor, optional
            Precision (1/mm^2). If None, MAP-estimated at each call.
        isotropic : bool, default=True
            Estimate one precision for all axes (else one per axis).
        prior_variance : float, default=1
            Prior expected per-axis variance (mm^2).
        prior_dof : float, default=PRIOR_DOF
            Prior degrees of freedom (pseudo-points).
        """
        super().__init__()
        self.lam = lam
        self.isotropic = isotropic
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        kwargs.pop('fixed_weights', None)
        return point_mse(moving, fixed, grad=grad, hess=hess, **kwargs)


class PointRobust(PointLoss):
    """Robust loss between paired points, by IRLS (see `point_robust`)."""

    options = ['rho', 'isotropic', 'c', 'nu', 'prior_variance', 'prior_dof']
    rho = 'tukey'

    def __init__(self, rho=None, lam=None, isotropic=True, c=None, nu=None,
                 prior_variance=1., prior_dof=PRIOR_DOF, cache=True):
        """
        Parameters
        ----------
        rho : {'tukey', 'student', 'cauchy', 'l1'}
        lam : float or (..., 1|D) tensor, optional
            Precision (1/mm^2). If None, estimated by IRLS at each call.
        isotropic : bool, default=True
        c : float, optional
            Tukey's threshold (on the standardised residual norm).
        nu : float, optional
            Student-t degrees of freedom (default 4).
        prior_variance, prior_dof : float
            Gamma prior on the precision.
        cache : bool, default=True
            Start the IRLS from the last estimated precision.
        """
        super().__init__()
        if rho is not None:
            self.rho = rho
        self.lam = lam
        self.compute_lam = lam is None
        self.isotropic = isotropic
        self.c = c
        self.nu = nu
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof
        self.cache = cache
        self._last_lam = None

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        kwargs.pop('fixed_weights', None)
        lam = kwargs.pop('lam', None if self.compute_lam else self.lam)
        lam_init = self._last_lam if (self.cache and lam is None) else None
        if lam_init is not None and lam_init.shape[:-1] != torch.broadcast_shapes(
                moving.shape[:-2], fixed.shape[:-2]):
            lam_init = None
        out = point_robust(moving, fixed, lam=lam, lam_init=lam_init,
                           grad=grad, hess=hess, return_lam=True, **kwargs)
        if lam is None:
            self._last_lam = out[-1]
        out = out[:-1]
        return out if len(out) > 1 else out[0]

    def clear_state(self):
        self._last_lam = None

    def get_state(self):
        return dict(lam=self._last_lam)

    def set_state(self, state):
        self._last_lam = state.get('lam', self._last_lam)


class PointMAD(PointRobust):
    """Paired l1 (multivariate Laplace) loss"""
    rho = 'l1'


class PointTukey(PointRobust):
    """Paired Tukey's biweight loss"""
    rho = 'tukey'


class PointCauchy(PointRobust):
    """Paired Cauchy loss"""
    rho = 'cauchy'


class PointStudent(PointRobust):
    """Paired multivariate Student-t loss"""
    rho = 'student'


class PointChamfer(PointLoss):
    """Chamfer / closest-point distance between unpaired points
    (see `chamfer`)."""

    options = ['side', 'lam', 'truncate', 'sigma', 'prior_variance',
               'prior_dof', 'chunk_size']

    def __init__(self, side='forward', lam=None, truncate=None, sigma=None,
                 prior_variance=1., prior_dof=PRIOR_DOF, chunk_size=None):
        """
        Parameters
        ----------
        side : {'forward', 'reverse', 'symmetric'}
            forward: mean over moving points of the distance to the
            fixed set. reverse: mean over fixed points of the distance to
            the moving set.
        lam : float, optional
            Precision of the distances (1/mm^2). If None, MAP-estimated.
        truncate : float, optional
            Truncation distance (mm) of the quadratic penalty.
        sigma : float, optional
            Scale (mm) of the Cauchy penalty.
        prior_variance, prior_dof : float
            Gamma prior on the precision (mm^2, pseudo-points).
        chunk_size : int, optional
            Number of points matched at once.
        """
        super().__init__()
        self.side = side
        self.lam = lam
        self.truncate = truncate
        self.sigma = sigma
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof
        self.chunk_size = chunk_size

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        return chamfer(moving, fixed, grad=grad, hess=hess, **kwargs)


class PointGMM(PointLoss):
    """GMM / CPD negative log-likelihood between unpaired points
    (see `gmm`).

    If `sigma` is None, sigma^2 is initialised with `gmm_sigma2_init`
    and updated by EM (as in CPD): each call of `loss_grad` or
    `loss_grad_hess` evaluates the loss at the current sigma^2 and
    stores its EM update (computed in the same pass) for the next call;
    `loss` (e.g. in a line search) does not change it. `clear_state`
    resets it.
    """

    options = ['w', 'side', 'volume', 'chunk_size']

    def __init__(self, sigma=None, w=0.1, side='reverse', volume=None,
                 sigma_min=0.1, chunk_size=None):
        """
        Parameters
        ----------
        sigma : float, optional
            Width of the Gaussians (mm). If None, estimated by EM.
        w : float, default=0.1
            Weight of the uniform outlier component.
        side : {'reverse', 'forward', 'symmetric'}
            reverse: CPD (fixed points are samples of the GMM centred
            on the moving points).
        volume : float, optional
            Volume of the outlier support (default: fixed bounding box).
        sigma_min : float, default=0.1
            Lower bound of the estimated sigma (mm).
        chunk_size : int, optional
        """
        super().__init__()
        self.sigma = sigma
        self.w = w
        self.side = side
        self.volume = volume
        self.sigma_min = sigma_min
        self.chunk_size = chunk_size
        self._sigma2 = None

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        sigma = kwargs.pop('sigma', self.sigma)
        if sigma is not None:
            return gmm(moving, fixed, sigma, grad=grad, hess=hess, **kwargs)
        batch = torch.broadcast_shapes(moving.shape[:-2], fixed.shape[:-2])
        s2 = self._sigma2
        if s2 is None or s2.shape != batch:
            s2 = gmm_sigma2_init(moving, fixed, kwargs.get('weights'),
                                 kwargs.get('fixed_weights'))
            s2 = s2.clamp_min(self.sigma_min ** 2)
        out = gmm(moving, fixed, s2.sqrt(), grad=grad, hess=hess,
                  return_sigma2=True, **kwargs)
        if grad or hess:
            self._sigma2 = out[-1].clamp_min(self.sigma_min ** 2)
        elif self._sigma2 is None:
            self._sigma2 = s2
        out = out[:-1]
        return out if len(out) > 1 else out[0]

    def clear_state(self):
        self._sigma2 = None

    def get_state(self):
        return dict(sigma2=self._sigma2)

    def set_state(self, state):
        self._sigma2 = state.get('sigma2', self._sigma2)


class PointKC(PointLoss):
    """GMM-L2 / kernel correlation between unpaired points
    (see `kernel_correlation`)."""

    options = ['sigma', 'self_term', 'lam', 'chunk_size']

    def __init__(self, sigma=1., self_term=True, lam=1, chunk_size=None):
        """
        Parameters
        ----------
        sigma : float, default=1
            Width of the Gaussians (mm). Typically annealed from coarse
            to fine.
        self_term : bool, default=True
            Include the self term of the L2 distance (GMM-L2). Otherwise,
            kernel correlation.
        lam : float, default=1
            Weight of the loss.
        chunk_size : int, optional
        """
        super().__init__()
        self.sigma = sigma
        self.self_term = self_term
        self.lam = lam
        self.chunk_size = chunk_size

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        return kernel_correlation(moving, fixed, grad=grad, hess=hess,
                                  **kwargs)
