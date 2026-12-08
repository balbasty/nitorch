"""Point-cloud losses for registration (paired and unpaired landmarks).

All losses take *moving* points `(..., N, D)` and *fixed* points
`(..., M, D)`, in mm, with optional non-negative per-point weights
`weights` `(..., N)` and `fixed_weights` `(..., M)` (weights act as point
multiplicities). Each returns the loss (summed across batch elements),
its gradient with respect to the moving points `(..., N, D)`, and a
positive semi-definite Hessian approximation with respect to the moving
points.

Probabilistic losses
--------------------
Except for `kernel_correlation` (a distance between densities) and
Tukey's biweight (an M-estimator), every loss is a negative
log-likelihood (NLL) with all its normalising terms (log-determinants,
mixture weights, uniform-outlier densities), plus the negative log-prior
of the parameters that are estimated, divided by the (weighted) number
of points:

    F(x) = min_theta [-log p(data | x, theta) - log p(theta)] / W

Parameters that are not given (`lam=None`, `sigma=None`, `outlier=None`,
...) are MAP-estimated, and the returned value is this *profiled*
objective. Since `theta` is a stationary point, the gradient computed
with `theta` held fixed is the exact gradient of the profiled objective
(envelope theorem). Parameters that are given are constants, and only
the NLL is returned. (The GMM's sigma and outlier weight are estimated
by EM, see `gmm` and `PointGMM`.)

Priors
------
Precisions (`lam`, in 1/mm^2, or `1/sigma^2`) have a Gamma prior with
mode `1/prior_variance` and `prior_dof` pseudo-points (`PRIOR_DOF`, as
in `mse.py`). For a precision shared by `k` squared residual components
per point (k = D for an isotropic Gaussian, 1 for a distance or a single
axis), the prior is `Gamma(shape = k nu0/2 + 1, rate = k nu0 s0/2)`, so
that the MAP estimate is

    lam = k (W + nu0) / (S + k nu0 s0),    S = sum_n a_n |r_n|^2

which is `mse.weighted_precision`'s estimate. There is no voxel grid
here, so `prior_variance` (s0, mm^2) defaults to 1 mm^2; in `nitorch
register`, the unpaired losses set it from the density of the points,
`spacing_variance(point_spacing(...)) = D h^2 / 12` (as `edt` uses
`grid_variance(vx)` of its grid). Outlier fractions have a Beta prior with mode
`outlier_prior` (default 0.1) and `outlier_dof` pseudo-points (default
`PRIOR_DOF`): `Beta(1 + n pi0, 1 + n (1 - pi0))`. With n -> 0, it is flat
(maximum likelihood).

Hessian format
--------------
The Hessian is block-diagonal across points (no cross-point terms) and
each `D x D` block is diagonal, so it is returned as `(..., N, D)`: the
block of point `n` is `diag(h[..., n, :])`. All entries are >= 0. It is
the exact Hessian (Gaussian losses while the nearest neighbours are
locally constant), the IRLS Hessian (Student-t, Laplace, Tukey), the EM
Hessian (mixtures: responsibilities held fixed, i.e. the curvature of the
EM surrogate, which majorises the NLL), or the curvature of a majoriser
(kernel correlation). A Gauss-Newton step `x - g / h` is therefore an
IRLS / EM / MM step.

Memory
------
Unpaired losses never build the `N x M` distance matrix: they loop over
chunks of `chunk_size` rows (default: so that a `B x chunk x M` block has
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
  (added to the image terms; with estimated parameters, the point term
  is an NLL on the same scale as the image NLLs), with `prior_variance`
  set from the fixed grid (`grid_variance`), and a CLI block
  `@points <loss> --fix f --mov m [--weight w]` reading landmark files
  (csv/fcsv/json) in RAS mm.
"""
import math
import torch
from .base import OptimizationLoss
from .mse import PRIOR_DOF
from .robust import _tukey_kappa_joint, _tukey_c

__all__ = [
    'nearest_neighbours', 'point_spacing', 'spacing_variance', 'point_mse', 'point_robust', 'chamfer', 'gmm',
    'gmm_sigma2_init', 'kernel_correlation',
    'PointLoss', 'PointMSE', 'PointRobust', 'PointMAD', 'PointTukey',
    'PointCauchy', 'PointStudent', 'PointChamfer', 'PointGMM', 'PointKC',
]

#: Target number of elements of a (batch x chunk x M) block
CHUNK_ELEMENTS = 2 ** 22
#: Default prior mode of outlier fractions
OUTLIER_PRIOR = 0.1

_LOG2PI = math.log(2 * math.pi)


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


def _ones_if_none(a, x):
    return torch.ones_like(x[..., 0]) if a is None else a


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


def _nn_index(src, tgt, chunk_size=None, src_labels=None, tgt_labels=None):
    """Index of the nearest target point for each source point (chunked)

    src (B, S, D), tgt (B, T, D) -> (B, S) long
    If labels (S,) and (T,) are given, each source point is matched to
    the nearest target point *with the same label*.
    """
    B, S, _ = src.shape
    T = tgt.shape[-2]
    if T == 0:
        raise ValueError('Cannot match points to an empty point set')
    chunk = _chunk(chunk_size, B, T)
    t2 = tgt.square().sum(-1)
    idx = torch.empty([B, S], dtype=torch.long, device=src.device)
    for i in range(0, S, chunk):
        d = _sqdist(src[:, i:i + chunk], tgt, t2)
        if src_labels is not None:
            d.masked_fill_(_label_mismatch(src_labels[i:i + chunk],
                                           tgt_labels), float('inf'))
        idx[:, i:i + chunk] = d.argmin(-1)
    return idx


def _label_mismatch(src_labels, tgt_labels):
    """(c,), (T,) labels -> (1, c, T) bool mask of different labels"""
    return (src_labels.unsqueeze(-1) != tgt_labels.unsqueeze(-2)).unsqueeze(0)


def _prepare_labels(labels, fixed_labels, N, M, device):
    """Check (N,) and (M,) labels (shared across batch elements)"""
    if labels is None and fixed_labels is None:
        return None, None
    if labels is None or fixed_labels is None:
        raise ValueError('Labels must be given for both point sets')
    labels = torch.as_tensor(labels, device=device).reshape(-1)
    fixed_labels = torch.as_tensor(fixed_labels, device=device).reshape(-1)
    if len(labels) != N or len(fixed_labels) != M:
        raise ValueError('Labels must have shape (N,) and (M,) (one label '
                         'per point, shared across batch elements)')
    missing = set(labels.unique().tolist()) ^ set(fixed_labels.unique().tolist())
    if missing:
        raise ValueError(f'Labels {sorted(missing)} are not present in '
                         f'both point sets')
    return labels, fixed_labels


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


def point_spacing(points, method='nn', nsamples=1024, q=0.5,
                  generator=None, chunk_size=None):
    """Typical spacing between the points of a cloud (mm).

    Parameters
    ----------
    points : (N, D) tensor
    method : {'nn', 'bbox'}, default='nn'
        'nn' : the `q`-quantile of the distance from `nsamples` randomly
               drawn points to their nearest neighbour (excluding
               themselves) in the full cloud. Exact, chunked:
               O(nsamples * N) time, O(chunk * N) memory.
        'bbox' : `(prod(extent of the bounding box) / N) ** (1/D)`.
               O(N), but it overestimates the spacing of structures of
               lower dimension than the space (vessels, surfaces) by up
               to an order of magnitude, since their points do not fill
               the box.
    nsamples : int, default=1024
        Number of query points ('nn'). All points if N <= nsamples.
    q : float, default=0.5
        Quantile of the nearest-neighbour distances ('nn').
    generator : torch.Generator, optional
        Random generator used to draw the queries (default: seeded, so
        that the result is reproducible).

    Returns
    -------
    h : float
        Spacing, in the units of the points. 0 if there are fewer than
        two (distinct) points.
    """
    points = torch.as_tensor(points)
    if not points.dtype.is_floating_point:
        points = points.to(torch.get_default_dtype())
    points = points.reshape(-1, points.shape[-1]).detach()
    N, D = points.shape
    if N < 2:
        return 0.
    if method == 'bbox':
        ext = points.max(0).values - points.min(0).values
        return float((ext.double().prod() / N) ** (1 / D))
    if method != 'nn':
        raise ValueError(f'Unknown spacing method {method}')
    points = points - points.mean(0)
    if N > nsamples:
        if generator is None:
            generator = torch.Generator().manual_seed(0)
        query = torch.randperm(N, generator=generator)[:nsamples]
        query = query.to(points.device)
    else:
        query = torch.arange(N, device=points.device)
    src = points[query][None]
    tgt = points[None]
    t2 = tgt.square().sum(-1)
    chunk = _chunk(chunk_size, 1, N)
    d2 = []
    for i in range(0, len(query), chunk):
        d = _sqdist(src[:, i:i + chunk], tgt, t2)[0]
        rows = torch.arange(len(d), device=d.device)
        d[rows, query[i:i + chunk]] = float('inf')      # exclude self
        d2.append(d.min(-1).values)
    d = torch.cat(d2).sqrt()
    return float(torch.quantile(d.double(), q))


def spacing_variance(h, dim=3):
    """Prior variance of point residuals for a cloud of spacing h:
    `dim * h^2 / 12`, the expected squared distance between a point
    uniformly distributed in a cube of side h and its centre (as
    `edt.grid_variance` for an isotropic grid of voxel size h)."""
    return dim * float(h) ** 2 / 12


# ----------------------------------------------------------------------
#   Priors
# ----------------------------------------------------------------------


def _gamma_prm(k, nu0, s0):
    """Gamma(shape, rate) prior of a precision shared by k components"""
    if s0 is None or s0 <= 0:
        raise ValueError('prior_variance must be positive')
    return k * nu0 / 2 + 1, k * nu0 * s0 / 2


def _gamma_nlp(lam, k, nu0, s0):
    """-log Gamma(lam; k nu0/2 + 1, k nu0 s0/2) (0 if nu0 = 0: flat)"""
    if not nu0:
        return torch.zeros_like(lam)
    alpha, beta = _gamma_prm(k, nu0, s0)
    return (beta * lam - (alpha - 1) * lam.log()
            - alpha * math.log(beta) + math.lgamma(alpha))


def _map_precision(S, n, k, nu0, s0):
    """MAP precision from the weighted sum of squares S of n points with k
    components each: argmin 1/2 lam S - k n/2 log lam - log Gamma(lam)"""
    nu0 = nu0 or 0
    num = k * (n + nu0)
    den = S + k * nu0 * s0
    return num / den.clamp_min(_tiny(den))


def _beta_prm(mode, dof):
    return 1 + dof * mode, 1 + dof * (1 - mode)


def _beta_nlp(p, mode, dof):
    """-log Beta(p; 1 + dof mode, 1 + dof (1 - mode)) (0 if dof = 0)"""
    if not dof:
        return torch.zeros_like(p)
    a, b = _beta_prm(mode, dof)
    out = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    out = out - (a - 1) * p.log() if a != 1 else out + 0 * p
    out = out - (b - 1) * (-p).log1p() if b != 1 else out
    return out


def _map_fraction(n_out, n, mode, dof):
    """MAP outlier fraction from the (soft) number of outliers"""
    if not dof:
        return n_out / n
    a, b = _beta_prm(mode, dof)
    return (n_out + a - 1) / (n + a + b - 2)


# ----------------------------------------------------------------------
#   Paired losses
# ----------------------------------------------------------------------


def _lam_tensor(lam, batch, x):
    """lam: scalar or (..., 1|D) -> (B, 1, 1|D)"""
    lam = torch.as_tensor(lam, dtype=x.dtype, device=x.device)
    if lam.dim() == 0:
        return lam.reshape(1, 1, 1).expand(x.shape[0], 1, 1)
    return lam.expand(*batch, lam.shape[-1]).reshape(x.shape[0], 1, -1)


def _logdet(lam, D):
    """sum_d log lam_d for lam (B, 1, 1|D) -> (B,)"""
    return lam.log().expand(lam.shape[0], 1, D).sum([-1, -2])


def point_mse(moving, fixed, lam=None, weights=None, isotropic=True,
              prior_variance=1., prior_dof=PRIOR_DOF, grad=True, hess=True,
              return_lam=False):
    """Gaussian NLL of paired point residuals.

        F = sum_n a_n [1/2 sum_d lam_d r_nd^2 - 1/2 sum_d log lam_d
                       + D/2 log(2 pi)] / W  [- log p(lam) / W]

    with r = x - y and W = sum_n a_n.

    Parameters
    ----------
    moving, fixed : (..., N, D) tensor
        Paired points (mm).
    lam : float or (..., 1|D) tensor or None, default=None
        Precision (1/mm^2), isotropic or per axis. If None, MAP-estimated
        per batch element, `lam = k (W + nu0) / (S + k nu0 s0)` (k = D,
        S summed over axes, if isotropic; per axis with k = 1 otherwise),
        and the profiled objective (including the Gamma log-prior) is
        returned.
    weights : (..., N) tensor, optional
    isotropic : bool, default=True
        If `lam` is estimated: one precision for all axes.
    prior_variance : float, default=1
        Prior per-axis variance s0 (mm^2) = inverse of the prior mode.
    prior_dof : float, default=PRIOR_DOF
        Prior pseudo-points nu0 (0: flat prior, ML estimate).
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
    a = _ones_if_none(a, x)
    W = a.sum(-1)
    r = x - y
    S = (r.square() * a.unsqueeze(-1)).sum(-2)          # (B, D)
    nlp = 0
    if lam is None:
        k = D if isotropic else 1
        if isotropic:
            S = S.sum(-1, keepdim=True)
        lam = _map_precision(S, W.unsqueeze(-1), k, prior_dof, prior_variance)
        nlp = _gamma_nlp(lam, k, prior_dof, prior_variance).sum(-1)
        lam = lam.unsqueeze(-2)                         # (B, 1, 1|D)
    else:
        lam = _lam_tensor(lam, batch, x)
    nll = (0.5 * (S * lam.squeeze(-2)).sum(-1)
           + 0.5 * W * (D * _LOG2PI - _logdet(lam, D)))
    ll = ((nll + nlp) / W).sum()
    coef = (lam / W.reshape(B, 1, 1)) * a.unsqueeze(-1)
    out = [ll]
    if grad:
        out.append(_unbatch(coef * r, batch, moving.shape))
    if hess:
        out.append(_unbatch(coef.expand(B, N, D), batch, moving.shape))
    if return_lam:
        out.append(lam.reshape(*batch, lam.shape[-1]))
    return tuple(out) if len(out) > 1 else out[0]


# Robust penalties, as functions of the squared standardised norm s2,
# with C jointly standardised components:
#   rho(s2) : penalty; w(s2) = 2 d rho / d s2 : IRLS weight
#   const   : log-normaliser of exp(-rho) (None: not a likelihood)
#   kappa   : target of mean(w s2)/C at the estimated precision


def _robust_fn(name, C, c=None, nu=None, eps=1e-5):
    name = name.lower()
    if name in ('tukey', 'tuk'):
        c = _tukey_c(C, 4.685) if c is None else float(c)
        c2 = c * c

        def rho(s2):
            return (1 - (1 - s2.clamp_max(c2) / c2) ** 3) * (c2 / 6)

        def weight(s2):
            return (1 - s2 / c2).clamp_min(0).square()

        # Not a likelihood: kappa makes lam consistent at the Gaussian
        return rho, weight, _tukey_kappa_joint(c, C), None
    if name in ('student', 'cauchy', 't'):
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

        # multivariate Student-t
        const = (math.lgamma(nu / 2) - math.lgamma(h / 2)
                 + 0.5 * C * math.log(nu * math.pi))
        return rho, weight, 1., const
    if name in ('l1', 'mad', 'laplace'):
        def rho(s2):
            return s2.sqrt()

        def weight(s2):
            return s2.sqrt().clamp_min(eps).reciprocal()

        # multivariate Laplace exp(-|s|): int = 2 pi^(C/2) G(C) / G(C/2)
        const = (math.log(2) + 0.5 * C * math.log(math.pi)
                 + math.lgamma(C) - math.lgamma(C / 2))
        return rho, weight, 1., const
    raise ValueError(f'Unknown robust penalty {name}')


def point_robust(moving, fixed, rho='student', lam=None, weights=None,
                 isotropic=True, c=None, nu=None, prior_variance=1.,
                 prior_dof=PRIOR_DOF, lam_init=None, max_iter=64, tol=1e-6,
                 grad=True, hess=True, return_lam=False):
    """Robust loss between paired points (IRLS).

    The penalty acts on the norm of the standardised residual vector,
    `s_n^2 = sum_d lam_d r_nd^2` (joint across axes, as `joint=True` in
    `robust.py`, with C = D):

    rho :
        'student' : multivariate Student-t NLL (default nu = 4):
                    (nu + D)/2 log(1 + s^2/nu) - 1/2 sum_d log lam_d + const
        'cauchy'  : Student-t with nu = 1
        'l1'      : multivariate Laplace NLL, |s| - 1/2 sum log lam + const
                    (IRLS weights clamped at |s| >= 1e-5)
        'tukey'   : Tukey's biweight c^2/6 (1 - (1 - s^2/c^2)^3)_+
                    (default c = c(D), see `robust._tukey_c`). Not a
                    likelihood (M-estimator), kept for parity with
                    `robust.Tukey`: its value has no normalising term,
                    and the log-precision term is scaled by kappa(D) so
                    that the estimated precision is consistent at the
                    Gaussian (and inflated by ~1/(1 - outlier fraction)).

    If `lam` is None, the precision is MAP-estimated by IRLS (same Gamma
    prior as `point_mse`), and the profiled objective
        F = [sum_n a_n (rho(s_n) - 1/2 sum_d log lam_d + const)
             - log p(lam)] / W
    is returned. By the envelope theorem the returned gradient
    `a w lam r / W` is its exact gradient. The Hessian is the IRLS
    (half-quadratic) one, `a w lam / W >= 0`.

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess`
    lam : (..., 1|D) tensor, if `return_lam`
    """
    x, y, a, _, batch = _prepare(moving, fixed, weights, paired=True)
    B, N, D = x.shape
    a = _ones_if_none(a, x)
    W = a.sum(-1).reshape(B, 1)
    rho_fn, w_fn, kappa, const = _robust_fn(rho, D, c, nu)
    r = x - y
    r2 = r.square()                                     # (B, N, D)

    def reweight(lam):
        s2 = (r2 * lam).sum(-1)                         # (B, N)
        return s2, w_fn(s2)

    def stats(w):
        S = ((w * a).unsqueeze(-1) * r2).sum(-2)        # (B, D)
        return S.sum(-1, keepdim=True) if isotropic else S

    if lam is None:
        k = D if isotropic else 1
        nu0, s0 = prior_dof or 0, prior_variance
        if lam_init is None:
            lam = _map_precision(stats(torch.ones_like(a)), W, k, nu0, s0)
        else:
            lam = torch.as_tensor(lam_init, dtype=x.dtype, device=x.device)
            lam = lam.expand(*batch, 1 if isotropic else D).reshape(B, -1)
        lam = lam.unsqueeze(-2)                         # (B, 1, 1|D)
        for _ in range(max_iter):
            lam_prev = lam
            _, w = reweight(lam)
            # (kappa = 1 for likelihoods: MAP fixed point)
            lam = kappa * _map_precision(stats(w), W, k, nu0, s0)
            lam = lam.unsqueeze(-2)
            if (lam / lam_prev).log().abs().max() < tol:
                break
        s2, w = reweight(lam)
        lam_ = lam.squeeze(-2)                          # (B, 1|D)
        W1 = W.squeeze(-1)
        if const is None:
            # M-estimator (Tukey): objective whose minimiser in lam is
            # the kappa-scaled fixed point (includes the log-det term)
            nlp = (0.5 * k * nu0 * s0 * lam_.sum(-1)
                   - 0.5 * kappa * k * (W1 + nu0) * lam_.log().sum(-1))
        else:
            nlp = _gamma_nlp(lam_, k, nu0, s0).sum(-1)
    else:
        lam = _lam_tensor(lam, batch, x)
        s2, w = reweight(lam)
        nlp = 0
    W1 = W.squeeze(-1)
    nll = (a * rho_fn(s2)).sum(-1)
    if const is not None:
        nll = nll + W1 * (const - 0.5 * _logdet(lam, D))
    ll = ((nll + nlp) / W1).sum()

    coef = (a * w / W).unsqueeze(-1) * lam              # (B, N, 1|D)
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


_CHAMFER_MODELS = {
    'gaussian': 'gaussian', 'normal': 'gaussian', 'l2': 'gaussian',
    'mixture': 'mixture', 'truncated': 'mixture',
    'student': 'student', 'cauchy': 'student',
}


def _halft_const(nu):
    """-log of the half-Student-t normaliser (without the precision)"""
    return (-math.log(2) - math.lgamma((nu + 1) / 2) + math.lgamma(nu / 2)
            + 0.5 * math.log(nu * math.pi))


#: -log of the half-normal normaliser 2 / sqrt(2 pi)
_HALFNORM_CONST = 0.5 * math.log(math.pi / 2)


def _outlier_range(y, s0):
    """Default support of the outlier distances: diagonal of the fixed
    points' bounding box (at least sqrt(prior_variance))"""
    ext = y.max(-2).values - y.min(-2).values
    return ext.square().sum(-1).sqrt().clamp_min(math.sqrt(s0))


def _chamfer_side(src, tgt, a, batch, model, lam, outlier, nu, L,
                  prior_variance, prior_dof, outlier_prior, outlier_dof,
                  chunk_size, max_iter, tol, src_labels=None,
                  tgt_labels=None):
    """One-sided chamfer NLL: distances from `src` to its NN in `tgt`

    Returns ll (B,), residuals r = src - nn(src) (B, S, D), nn index
    (B, S), the per-point gradient coefficient (B, S) (gradient = coef r,
    Hessian = coef) and the parameters.
    """
    B, S, _ = src.shape
    idx = _nn_index(src, tgt, chunk_size, src_labels, tgt_labels)
    r = src - _gather(tgt, idx)
    d2 = r.square().sum(-1)
    a = _ones_if_none(a, src)
    W = a.sum(-1)
    nu0, s0 = prior_dof or 0, prior_variance
    est_lam = lam is None
    if est_lam:
        lam = _map_precision((a * d2).sum(-1), W, 1, nu0, s0)
    else:
        lam = _batch_param(lam, batch, src)
    prm = {}
    nlp = 0

    if model == 'gaussian':
        # half-normal distances
        q = torch.ones_like(d2)
        nll = (a * d2).sum(-1) * (0.5 * lam) + W * (
            _HALFNORM_CONST - 0.5 * lam.log())

    elif model == 'student':
        # half-Student-t distances (scale 1/sqrt(lam))
        nu = 1. if nu is None else float(nu)

        def weight(lam):
            return (nu + 1) / (nu + lam.unsqueeze(-1) * d2)

        if est_lam:
            for _ in range(max_iter):
                prev = lam
                lam = _map_precision((a * weight(lam) * d2).sum(-1), W, 1,
                                     nu0, s0)
                if (lam / prev).log().abs().max() < tol:
                    break
        q = weight(lam)
        nll = (a * (lam.unsqueeze(-1) * d2 / nu).log1p()).sum(-1)
        nll = nll * (0.5 * (nu + 1)) + W * (_halft_const(nu)
                                            - 0.5 * lam.log())
        prm['nu'] = nu

    elif model == 'mixture':
        # (1 - pi) half-normal + pi uniform(0, L) on the distances
        est_pi = outlier is None
        if est_pi:
            pi = torch.full_like(lam, max(outlier_prior, OUTLIER_PRIOR))
        else:
            pi = _batch_param(outlier, batch, src)
        logL = L.log()
        if est_lam:
            # Robust initialisation (the non-robust MAP is dominated by
            # the outliers, and EM would stay in the "one broad Gaussian"
            # basin): median(d^2) = 0.455 / lam for half-normal distances
            med = d2.median(-1).values.clamp_min(1e-3 * s0)
            lam = 0.4549 / med

        def estep(lam, pi):
            log_in = ((-pi).log1p() - _HALFNORM_CONST + 0.5 * lam.log()
                      ).unsqueeze(-1) - (0.5 * lam).unsqueeze(-1) * d2
            log_out = (pi.log() - logL).unsqueeze(-1)
            lse = torch.logaddexp(log_in, log_out.expand_as(log_in))
            return lse, (log_in - lse).exp()

        if est_lam or est_pi:
            for _ in range(max_iter):
                prev_lam, prev_pi = lam, pi
                _, q = estep(lam, pi)
                n_in = (a * q).sum(-1)
                if est_lam:
                    lam = _map_precision((a * q * d2).sum(-1), n_in, 1,
                                         nu0, s0)
                if est_pi:
                    pi = _map_fraction(W - n_in, W, outlier_prior,
                                       outlier_dof)
                    pi = pi.clamp(_tiny(pi), 1 - 1e-12)
                if ((lam / prev_lam).log().abs().max() < tol and
                        (pi - prev_pi).abs().max() < tol):
                    break
        lse, q = estep(lam, pi)
        nll = -(a * lse).sum(-1)
        if est_pi:
            nlp = nlp + _beta_nlp(pi, outlier_prior, outlier_dof)
        prm['outlier'] = pi
    else:
        raise ValueError(f'Unknown model {model}')

    if est_lam:
        nlp = nlp + _gamma_nlp(lam, 1, nu0, s0)
    prm['lam'] = lam
    ll = (nll + nlp) / W
    coef = a * q * (lam / W).unsqueeze(-1)
    return ll, r, idx, coef, prm


def chamfer(moving, fixed, side='forward', model='gaussian', lam=None,
            outlier=None, nu=None, weights=None, fixed_weights=None,
            outlier_range=None, prior_variance=1., prior_dof=PRIOR_DOF,
            outlier_prior=OUTLIER_PRIOR, outlier_dof=PRIOR_DOF,
            chunk_size=None, max_iter=256, tol=1e-8, grad=True, hess=True,
            return_params=False, labels=None, fixed_labels=None):
    """Chamfer (closest point) NLL between unpaired point sets.

    forward : distances d_n from the moving points to their nearest fixed
              point (mean over the moving points)
    reverse : distances d_m from the fixed points to their nearest moving
              point (mean over the fixed points). The gradient of each
              term goes to the matched moving point (`scatter_add`);
              moving points that are nobody's nearest neighbour get zero
              gradient and Hessian.
    symmetric : (forward + reverse) / 2, each side with its parameters.

    Nearest neighbours are exact, computed blockwise (O(chunk * M)).
    As in `edt`, `lam` is the precision of the *distance* (a scalar,
    1/mm^2), whose density is (all normalised on d >= 0):

    'gaussian' : half-normal, -log p = lam d^2/2 - 1/2 log lam + 1/2 log(pi/2)
    'mixture'  : (1 - pi) half-normal + pi / L (uniform outliers on
                 [0, L], L = `outlier_range`, default: diagonal of the
                 fixed bounding box; its density is used for any d).
                 Alias: 'truncated' (the soft version of a truncated
                 quadratic). EM on (lam, pi), with lam initialised from
                 the median distance (robust to < 50% outliers). pi is
                 identifiable when the outlier distances are spread
                 over [0, L] and separated from the inliers'; outlier
                 points scattered among dense fixed points have
                 distances bounded by the point spacing, which biases
                 lam (and pi, if they overlap with the inliers).
    'student'  : half-Student-t with `nu` degrees of freedom and scale
                 1/sqrt(lam) (alias 'cauchy': nu = 1, the default).
                 -log p = (nu+1)/2 log(1 + lam d^2/nu) - 1/2 log lam + c

    Parameters `lam` and `outlier` (pi) that are None are MAP-estimated
    per side and batch element (Gamma prior on lam, Beta prior on pi, see
    the module doc) and the profiled objective, including the
    log-priors, is returned.

    Parameters
    ----------
    moving : (..., N, D) tensor
    fixed : (..., M, D) tensor
    side : {'forward', 'reverse', 'symmetric'}
    model : {'gaussian', 'mixture', 'student'}
    lam : float or (...) tensor, optional
    outlier : float or (...) tensor, optional ('mixture' only)
    nu : float, default=1 ('student' only)
    weights : (..., N) tensor, optional
    fixed_weights : (..., M) tensor, optional
    outlier_range : float or (...) tensor, optional
    prior_variance : float, default=1
        Prior expected squared distance s0 (mm^2) (inverse prior mode).
    prior_dof : float, default=PRIOR_DOF
    outlier_prior : float, default=0.1
        Prior mode of the outlier fraction.
    outlier_dof : float, default=PRIOR_DOF
        Pseudo-points of the Beta prior (0: maximum likelihood).
    chunk_size : int, optional
    max_iter, tol : EM / IRLS iterations (cheap: the distances are fixed)
    return_params : bool
        Also return a dict {side: {'lam', ['outlier'], ...}}.
    labels, fixed_labels : (N,) and (M,) tensor, optional
        Integer labels of the points (shared across batch elements).
        Each point is matched to the nearest point *with the same label*
        in the other set, and all labels share the noise parameters
        (lam, outlier fraction). Every label must be present in both
        sets.

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
    hess : (..., N, D) tensor, if `hess`
        IRLS / EM Hessian `lam a q / W`, q = 1 (gaussian, exact while
        the nearest neighbours do not change), the inlier
        responsibility (mixture) or the IRLS weight (student).
    params : dict, if `return_params`
    """
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    B, N, D = x.shape
    lx, ly = _prepare_labels(labels, fixed_labels, N, y.shape[-2], x.device)
    if side not in ('forward', 'reverse', 'symmetric'):
        raise ValueError(f'Unknown side {side}')
    if model not in _CHAMFER_MODELS:
        raise ValueError(f'Unknown model {model}')
    if model == 'cauchy':
        if nu is not None and nu != 1:
            raise ValueError('Cauchy is Student-t with nu = 1')
        nu = 1.
    model = _CHAMFER_MODELS[model]
    if model == 'mixture':
        L = (_outlier_range(y, prior_variance) if outlier_range is None
             else _batch_param(outlier_range, batch, x))
    else:
        L = None
    opt = dict(model=model, lam=lam, outlier=outlier, nu=nu, L=L,
               prior_variance=prior_variance, prior_dof=prior_dof,
               outlier_prior=outlier_prior, outlier_dof=outlier_dof,
               chunk_size=chunk_size, max_iter=max_iter, tol=tol)
    ll = 0
    g = torch.zeros_like(x)
    h = torch.zeros_like(x[..., 0])
    half = 0.5 if side == 'symmetric' else 1.
    params = {}
    if side in ('forward', 'symmetric'):
        llf, r, _, coef, params['forward'] = _chamfer_side(
            x, y, a, batch, **opt, src_labels=lx, tgt_labels=ly)
        ll += half * llf.sum()
        g += (half * coef).unsqueeze(-1) * r
        h += half * coef
    if side in ('reverse', 'symmetric'):
        llr, r, idx, coef, params['reverse'] = _chamfer_side(
            y, x, b, batch, **opt, src_labels=ly, tgt_labels=lx)
        ll += half * llr.sum()
        # r = y_m - x_n(m): d/dx_n(m) = -coef r
        g.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, D),
                       (-half * coef).unsqueeze(-1) * r)
        h.scatter_add_(1, idx, half * coef)
    out = [ll]
    if grad:
        out.append(_unbatch(g, batch, moving.shape))
    if hess:
        out.append(_unbatch(h.unsqueeze(-1).expand(B, N, D), batch,
                            moving.shape))
    if return_params:
        out.append({s: {k: (v.reshape(batch) if torch.is_tensor(v) else v)
                        for k, v in p.items()} for s, p in params.items()})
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


def _bbox_volume(y, s0):
    """Volume of the bounding box of y, each extent >= sqrt(2 pi s0)"""
    ext = y.max(-2).values - y.min(-2).values           # (B, D)
    return ext.clamp_min(math.sqrt(2 * math.pi * s0)).prod(-1)


def _gmm_side(src, tgt, a, b, sigma2, w_out, volume, src_moving, chunk_size,
              need_grad=True, src_labels=None, tgt_labels=None):
    """NLL of `src` under the GMM with centroids `tgt` (+ uniform outliers)

        sum_s a_s -log[(1-w) sum_t b~_t N(src_s; tgt_t, sigma2 I) + w/V]

    Returns (unnormalised sums) nll (B,), gradient and EM Hessian wrt the
    moving set (src if `src_moving`, else tgt), sum a P d^2, sum a P and
    sum a, with P the responsibilities of the Gaussian components.

    With labels, a source point of label l is a sample of the mixture of
    the target points of label l only (whose weights b~ are normalised
    within the label).
    """
    B, S, D = src.shape
    T = tgt.shape[-2]
    a = _ones_if_none(a, src)
    b_ = torch.ones_like(tgt[..., 0]) if b is None else b
    if tgt_labels is None:
        logpi = (b_ / b_.sum(-1, keepdim=True)).log()
    else:
        _, inv = tgt_labels.unique(return_inverse=True)
        sums = b_.new_zeros([B, int(inv.max()) + 1])
        sums.index_add_(1, inv, b_)
        logpi = (b_ / sums[:, inv]).log()
    s2 = sigma2.reshape(B, 1, 1)
    lognorm = -0.5 * D * (2 * math.pi * sigma2).log()   # (B,)
    logpi = logpi + lognorm.unsqueeze(-1) + (-w_out).log1p().unsqueeze(-1)
    logout = (w_out.log() - volume.log()).reshape(B, 1)
    chunk = _chunk(chunk_size, B, T)
    t2 = tgt.square().sum(-1)

    nll = src.new_zeros([B])
    em_num = src.new_zeros([B])
    em_den = src.new_zeros([B])
    g = h = None
    if need_grad:
        if src_moving:
            g = torch.empty_like(src)
            h = src.new_empty([B, S])
        else:
            csum = src.new_zeros([B, T])
            vsum = torch.zeros_like(tgt)
    for i in range(0, S, chunk):
        sc = src[:, i:i + chunk]
        ac = a[:, i:i + chunk]
        d2 = _sqdist(sc, tgt, t2)                       # (B, c, T)
        logits = d2.div(-2 * s2).add_(logpi.unsqueeze(-2))
        if src_labels is not None:
            logits.masked_fill_(_label_mismatch(src_labels[i:i + chunk],
                                                tgt_labels), -float('inf'))
        lse = logits.logsumexp(-1)                      # (B, c)
        lse = torch.logaddexp(lse, logout.expand_as(lse))
        aP = logits.sub_(lse.unsqueeze(-1)).exp_()      # responsibilities
        aP *= ac.unsqueeze(-1)
        del logits
        nll -= (ac * lse).sum(-1)
        em_num += (aP * d2).sum([-1, -2])
        em_den += aP.sum([-1, -2])
        del d2
        if not need_grad:
            continue
        if src_moving:
            rows = aP.sum(-1)                           # (B, c)
            g[:, i:i + chunk] = sc * rows.unsqueeze(-1) - aP.bmm(tgt)
            h[:, i:i + chunk] = rows
        else:
            csum += aP.sum(-2)
            vsum += aP.transpose(-1, -2).bmm(sc)
    if need_grad:
        if not src_moving:
            g = tgt * csum.unsqueeze(-1) - vsum
            h = csum
        g = g / s2
        h = h / s2.squeeze(-1)
    return nll, g, h, em_num, em_den, a.sum(-1)


def gmm(moving, fixed, sigma=None, w=None, side='reverse', volume=None,
        weights=None, fixed_weights=None, prior_variance=1.,
        prior_dof=PRIOR_DOF, outlier_prior=OUTLIER_PRIOR,
        outlier_dof=PRIOR_DOF, sigma_init=None, w_init=None, max_iter=64,
        tol=1e-6, chunk_size=None, grad=True, hess=True,
        return_params=False, labels=None, fixed_labels=None):
    """Gaussian mixture (soft-assignment) negative log-likelihood.

    reverse (default, CPD: Myronenko & Song) : the fixed points are
        samples of a GMM centred on the moving points, with a uniform
        outlier component of weight w on a box of volume V:
            -log p(y_m) = -log[(1-w) sum_n a~_n N(y_m; x_n, sigma^2 I) + w/V]
    forward : the moving points are samples of a GMM centred on the
        fixed points (soft version of the forward chamfer distance).
    symmetric : (forward + reverse) / 2, with shared sigma and w.

    The loss is the mean NLL over the data points (a~, b~ are the weights
    normalised to sum to one), plus, for estimated parameters, the
    negative log-prior (Gamma prior on the precision 1/sigma^2, with
    k = D components per point; Beta prior on w) divided by the number
    of data points. Responsibilities are computed blockwise with a
    chunked logsumexp (O(chunk * M) memory).

    Parameters `sigma` and `w` that are None are MAP-estimated by EM
    (M-steps: 1/sigma^2 = D (n_in + nu0) / (sum P d^2 + D nu0 s0) and
    w = MAP Beta-Binomial fraction of the outlier responsibilities),
    starting from `sigma_init` (default: `gmm_sigma2_init`) and `w_init`
    (default: `outlier_prior`), with at most `max_iter` EM passes (each
    a full pass over the N x M pairs). The loss is then evaluated at the
    final parameters: at convergence, it is the profiled MAP objective
    and the gradient is its exact gradient; otherwise it is the exact
    gradient of the MAP objective at the current parameters (CPD-style
    alternation, see `PointGMM`).

    Parameters
    ----------
    moving : (..., N, D) tensor
    fixed : (..., M, D) tensor
    sigma : float or (...) tensor, optional
        Standard deviation of the Gaussian components (mm).
    w : float in [0, 1) or (...) tensor, optional
        Weight of the uniform outlier component.
    side : {'reverse', 'forward', 'symmetric'}
    volume : float or (...) tensor, optional
        Volume V of the support of the uniform density (mm^D).
        Default: bounding box of the fixed points, each extent being at
        least sqrt(2 pi prior_variance).
    weights, fixed_weights : (..., N), (..., M) tensor, optional
    prior_variance : float, default=1
        Prior mode of sigma^2 (mm^2).
    prior_dof : float, default=PRIOR_DOF
    outlier_prior : float, default=0.1
    outlier_dof : float, default=PRIOR_DOF
    sigma_init, w_init : float or (...) tensor, optional
    max_iter : int, default=64
    tol : float, default=1e-6
    chunk_size : int, optional
    return_params : bool
        Also return the EM update of (sigma^2, w), computed in the
        evaluation pass (the next iterate).
    labels, fixed_labels : (N,) and (M,) tensor, optional
        Integer labels of the points (shared across batch elements).
        A data point of label l is a sample of the mixture of the
        components of label l only (plus the outlier component); all
        labels share sigma and w. Every label must be present in both
        sets.

    Returns
    -------
    ll : () tensor
    grad : (..., N, D) tensor, if `grad`
        Exact gradient: sum P (x_n - y_m) / sigma^2 (weighted).
    hess : (..., N, D) tensor, if `hess`
        EM Hessian: sum P / sigma^2 (weighted), the curvature of the EM
        surrogate (majoriser) of the NLL. PSD; a GN step is an EM M-step.
    params : ((...) tensor, (...) tensor), if `return_params`
        Next (sigma^2, w).
    """
    x, y, a, b, batch = _prepare(moving, fixed, weights, fixed_weights)
    B, N, D = x.shape
    lx, ly = _prepare_labels(labels, fixed_labels, N, y.shape[-2], x.device)
    if side not in ('forward', 'reverse', 'symmetric'):
        raise ValueError(f'Unknown side {side}')
    nu0, s0 = prior_dof or 0, prior_variance
    est_s, est_w = sigma is None, w is None
    if est_s:
        if sigma_init is None:
            s2 = gmm_sigma2_init(x, y, a, b).reshape(-1).clamp_min(s0 * 1e-3)
        else:
            s2 = _batch_param(sigma_init, batch, x).square()
    else:
        s2 = _batch_param(sigma, batch, x).square()
    if est_w:
        w_ = _batch_param(max(outlier_prior, OUTLIER_PRIOR) if w_init is None
                          else w_init, batch, x)
    else:
        w_ = _batch_param(w, batch, x)
        if (w_ < 0).any() or (w_ >= 1).any():
            raise ValueError('The outlier weight must be in [0, 1)')
    if volume is None:
        volume = _bbox_volume(y, s0)
    else:
        volume = _batch_param(volume, batch, x)
    half = 0.5 if side == 'symmetric' else 1.
    sides = []
    if side in ('forward', 'symmetric'):
        sides.append((x, y, a, b, True, lx, ly))
    if side in ('reverse', 'symmetric'):
        sides.append((y, x, b, a, False, ly, lx))

    def run(s2, w_, need_grad):
        ll = 0
        g = torch.zeros_like(x) if need_grad else None
        h = torch.zeros_like(x[..., 0]) if need_grad else None
        num = n_in = mass = cprior = 0
        for src, tgt, aw, bw, src_moving, lsrc, ltgt in sides:
            nll, gs, hs, ns, ds, Ws = _gmm_side(
                src, tgt, aw, bw, s2, w_, volume, src_moving, chunk_size,
                need_grad, lsrc, ltgt)
            c = half / Ws
            ll = ll + c * nll
            num, n_in = num + c * ns, n_in + c * ds
            mass, cprior = mass + c * Ws, cprior + c
            if need_grad:
                g = g + c.reshape(B, 1, 1) * gs
                h = h + c.reshape(B, 1) * hs
        # M-step (weights c per data point, c_prior on the log-prior)
        new_s2, new_w = s2, w_
        if est_s:
            # 1/sigma^2 = D (n_in + c nu0) / (sum P d^2 + c D nu0 s0)
            new_s2 = (num + cprior * D * nu0 * s0) / (
                D * (n_in + cprior * nu0)).clamp_min(_tiny(num))
        if est_w:
            if outlier_dof:
                pa, pb = _beta_prm(outlier_prior, outlier_dof)
                new_w = ((mass - n_in) + cprior * (pa - 1)) / (
                    mass + cprior * (pa + pb - 2))
            else:
                new_w = (mass - n_in) / mass
            new_w = new_w.clamp(_tiny(new_w), 1 - 1e-12)
        return ll, g, h, new_s2, new_w, cprior

    if est_s or est_w:
        for _ in range(max_iter):
            _, _, _, n_s2, n_w, _ = run(s2, w_, False)
            done = ((n_s2 / s2).log().abs().max() < tol
                    and (n_w - w_).abs().max() < tol)
            s2, w_ = n_s2, n_w
            if done:
                break
    ll, g, h, n_s2, n_w, cprior = run(s2, w_, grad or hess)
    if est_s:
        ll = ll + cprior * _gamma_nlp(1 / s2, D, nu0, s0)
    if est_w:
        ll = ll + cprior * _beta_nlp(w_, outlier_prior, outlier_dof)
    out = [ll.sum()]
    if grad:
        out.append(_unbatch(g, batch, moving.shape))
    if hess:
        out.append(_unbatch(h.unsqueeze(-1).expand(B, N, D), batch,
                            moving.shape))
    if return_params:
        out.append((n_s2.reshape(batch), n_w.reshape(batch)))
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

    **Not a likelihood**: this is an L2 distance between two kernel
    density estimates, with a fixed kernel width and a fixed weight
    `lam`. It has no probabilistic interpretation and no estimated
    parameter (no MAP machinery); its value is not on the scale of the
    NLL losses. Use it as a smooth, non-probabilistic distance.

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
    """Gaussian NLL of paired point residuals (see `point_mse`)."""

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
            Prior per-axis variance (mm^2) (inverse prior mode).
            In `nitorch register`: `grid_variance(vx)` of the fixed image.
        prior_dof : float, default=PRIOR_DOF
            Prior pseudo-points.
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
    rho = 'student'

    def __init__(self, rho=None, lam=None, isotropic=True, c=None, nu=None,
                 prior_variance=1., prior_dof=PRIOR_DOF, cache=True):
        """
        Parameters
        ----------
        rho : {'student', 'cauchy', 'l1', 'tukey'}
            'tukey' is not a likelihood (see `point_robust`).
        lam : float or (..., 1|D) tensor, optional
            Precision (1/mm^2). If None, MAP-estimated by IRLS.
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
        batch = torch.broadcast_shapes(moving.shape[:-2], fixed.shape[:-2])
        if lam_init is not None and lam_init.shape[:-1] != batch:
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
    """Paired l1 (multivariate Laplace) NLL"""
    rho = 'l1'


class PointTukey(PointRobust):
    """Paired Tukey's biweight loss (not a likelihood)"""
    rho = 'tukey'


class PointCauchy(PointRobust):
    """Paired multivariate Cauchy NLL"""
    rho = 'cauchy'


class PointStudent(PointRobust):
    """Paired multivariate Student-t NLL"""
    rho = 'student'


class PointChamfer(PointLoss):
    """Chamfer / closest-point NLL between unpaired points
    (see `chamfer`)."""

    options = ['side', 'model', 'lam', 'outlier', 'nu', 'outlier_range',
               'prior_variance', 'prior_dof', 'outlier_prior',
               'outlier_dof', 'chunk_size']

    def __init__(self, side='forward', model='gaussian', lam=None,
                 outlier=None, nu=None, outlier_range=None,
                 prior_variance=1., prior_dof=PRIOR_DOF,
                 outlier_prior=OUTLIER_PRIOR, outlier_dof=PRIOR_DOF,
                 chunk_size=None):
        """
        Parameters
        ----------
        side : {'forward', 'reverse', 'symmetric'}
            forward: mean over moving points of the distance to the
            fixed set. reverse: mean over fixed points of the distance to
            the moving set.
        model : {'gaussian', 'mixture' (or 'truncated'), 'student' (or
                'cauchy')}
            Density of the nearest-neighbour distances.
        lam : float, optional
            Precision of the distances (1/mm^2). If None, MAP-estimated.
        outlier : float, optional
            Outlier fraction ('mixture'). If None, MAP-estimated.
        nu : float, optional
            Degrees of freedom ('student', default 1).
        outlier_range : float, optional
            Support of the uniform outlier distances (mm).
        prior_variance : float, default=1
            Prior expected squared distance (mm^2). In `nitorch
            register`: `grid_variance(vx)` of the fixed image.
        prior_dof : float, default=PRIOR_DOF
        outlier_prior, outlier_dof : float
            Beta prior on the outlier fraction (mode, pseudo-points).
        chunk_size : int, optional
            Number of points matched at once.
        """
        super().__init__()
        self.side = side
        self.model = model
        self.lam = lam
        self.outlier = outlier
        self.nu = nu
        self.outlier_range = outlier_range
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof
        self.outlier_prior = outlier_prior
        self.outlier_dof = outlier_dof
        self.chunk_size = chunk_size

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        return chamfer(moving, fixed, grad=grad, hess=hess, **kwargs)


class PointGMM(PointLoss):
    """GMM / CPD negative log-likelihood between unpaired points
    (see `gmm`).

    By default, sigma and the outlier weight w are MAP-estimated by EM,
    alternating with the registration as in CPD: each call of
    `loss_grad` or `loss_grad_hess` runs `em_iter` EM passes from the
    stored parameters, evaluates the MAP objective (and its exact
    gradient) at the resulting parameters, and stores these parameters.
    `loss` (e.g. in a line search) evaluates at the stored parameters
    without changing them, so that a line search sees the same function
    as the gradient evaluation that started it. `clear_state` resets
    them.
    """

    options = ['side', 'volume', 'prior_variance', 'prior_dof',
               'outlier_prior', 'outlier_dof', 'chunk_size']

    def __init__(self, sigma=None, w=None, side='reverse', volume=None,
                 prior_variance=1., prior_dof=PRIOR_DOF,
                 outlier_prior=OUTLIER_PRIOR, outlier_dof=PRIOR_DOF,
                 em_iter=1, chunk_size=None):
        """
        Parameters
        ----------
        sigma : float, optional
            Width of the Gaussians (mm). If None, estimated by EM.
        w : float, optional
            Weight of the uniform outlier component. If None, estimated.
        side : {'reverse', 'forward', 'symmetric'}
            reverse: CPD (fixed points are samples of the GMM centred
            on the moving points).
        volume : float, optional
            Volume of the outlier support (default: fixed bounding box).
        prior_variance : float, default=1
            Prior mode of sigma^2 (mm^2).
        prior_dof : float, default=PRIOR_DOF
        outlier_prior, outlier_dof : float
            Beta prior on w (mode, pseudo-points).
        em_iter : int, default=1
            EM passes per gradient evaluation.
        chunk_size : int, optional
        """
        super().__init__()
        self.sigma = sigma
        self.w = w
        self.side = side
        self.volume = volume
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof
        self.outlier_prior = outlier_prior
        self.outlier_dof = outlier_dof
        self.em_iter = em_iter
        self.chunk_size = chunk_size
        self._sigma2 = None
        self._w = None

    def _call(self, moving, fixed, grad, hess, **kwargs):
        kwargs = self._options(kwargs)
        sigma = kwargs.pop('sigma', self.sigma)
        w = kwargs.pop('w', self.w)
        if sigma is not None and w is not None:
            return gmm(moving, fixed, sigma, w, grad=grad, hess=hess,
                       **kwargs)
        batch = torch.broadcast_shapes(moving.shape[:-2], fixed.shape[:-2])
        s2, w_ = self._sigma2, self._w
        fresh = s2 is None or s2.shape != batch
        if fresh:
            s2 = w_ = None
        update = grad or hess
        if (update or fresh) and self.em_iter > 0:
            # EM passes (the last one is the evaluation pass of `gmm`,
            # which returns the next update)
            s2, w_ = gmm(moving, fixed, sigma, w, grad=False, hess=False,
                         sigma_init=None if s2 is None else s2.sqrt(),
                         w_init=w_, max_iter=self.em_iter - 1,
                         return_params=True, **kwargs)[-1]
        out = gmm(moving, fixed, sigma, w, grad=grad, hess=hess,
                  sigma_init=None if s2 is None else s2.sqrt(), w_init=w_,
                  max_iter=0, **kwargs)
        if update or fresh:
            # (if sigma or w is fixed, its "estimate" is that value)
            self._sigma2, self._w = s2, w_
        return out

    def clear_state(self):
        self._sigma2 = self._w = None

    def get_state(self):
        return dict(sigma2=self._sigma2, w=self._w)

    def set_state(self, state):
        self._sigma2 = state.get('sigma2', self._sigma2)
        self._w = state.get('w', self._w)


class PointKC(PointLoss):
    """GMM-L2 / kernel correlation between unpaired points
    (see `kernel_correlation`). Not a likelihood: fixed width and
    weight, no estimated parameter."""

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
