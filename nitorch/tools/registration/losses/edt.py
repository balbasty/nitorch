"""Euclidean distance transform (EDT) loss for registering sparse label
maps (e.g., vessels).

The *static* image is a label map (`K` channels) and the *moving* image
is a distance map (`K` channels: distance to the structures of each label,
in mm, zero on the structures). The loss evaluates the distance map of
the warped image at the labels of the static image:

    L = sum_k sum_x f_k(x) * rho(D^m_k(phi(x))) / sum_k sum_x f_k(x)

where `f_k` are the fixed labels and `D^m_k` the moving distance maps.
This is the (one-sided) chamfer distance, i.e., ICP in Gauss-Newton form:
with `rho(d) = d^2 / 2`, the gradient wrt the displacement is
`f * D * grad(D)` (= `f * (x - closest point)`) and the Gauss-Newton
Hessian is `f * grad(D) grad(D)^T`.

Because the sum runs over the voxels of the *static* labels, warping
cannot decrease the loss by shrinking the warped structures (which is
what happens when warped labels are dotted with a static distance map).
The symmetric version adds the other half of the chamfer distance: the
moving labels (static) against the fixed distance map (warped by the
inverse transform).

The warped images must be extrapolated out of the field of view
(`Image(..., extrapolate=True)`, the default of `nitorch register`):
otherwise, out-of-bounds distances are zero, and pushing the structures
out of the field of view is a perfect match.

The distance maps of the warped image are in the units of the *moving*
space: an affine that scales by `s` scales all residual distances by `s`,
which biases the scale when some structures have no counterpart. In
`nitorch register`, the distance maps are therefore modulated by the
Jacobian of the transformation (`Image(..., modulation='distance')`,
see `registration.modulation`): its affine part in affine-only
registration, and its local Jacobian (affine and nonlinear components)
otherwise. With `EDTLoss(cheap=True)`, the local modulation is held fixed
in the derivatives (cheaper, but not the gradient of the objective).

Weighting
---------
Distances are in mm and the loss is a mean over the static labels, so its
value (mm^2) does not depend on the voxel size or pyramid level. With a
fixed weight `lam`, the loss is the negative log-likelihood of a Gaussian
distance error with precision `lam` (in 1/mm^2), i.e., `lam = 1` assumes
a residual standard deviation of 1 mm whatever the resolution.
With `lam=None` (`EDTLoss` default), the precision is instead MAP-estimated
(per label channel) before each step, as in `MSE`, under a Gamma prior
`Gamma(nu0/2 + 1, nu0 s0/2)` (mode `1/s0`) whose expected variance `s0`
defaults to the quantization variance of the voxel grid (`sum(vx**2)/12`,
see `grid_variance`).

Probabilistic model
-------------------
The returned value is the full negative log-likelihood of the distances
(which are >= 0, hence a *half*-normal or *half*-Student-t model), plus
the negative log-prior of the precision when it is estimated, divided by
the (weighted) number of static label voxels `W = sum_k N_k`:

    gaussian: F = sum_k [ lam_k S_k / 2
                          + N_k (1/2 log(pi/2) - 1/2 log lam_k)
                          + [-log Gamma(lam_k)] ] / W
    student:  F = sum_k [ (nu+1)/2 sum f log(1 + lam_k d^2 / nu)
                          + N_k (c(nu) - 1/2 log lam_k)
                          + [-log Gamma(lam_k)] ] / W

where `c(nu)` is the half-Student-t normaliser (`nu=1`: half-Cauchy),
with scale `1/sqrt(lam)`. With `lam=None`, `lam_k` is the MAP estimate
(closed form for the Gaussian, IRLS fixed point for the Student-t), so
the value is the profiled MAP objective and the gradient computed with
`lam` held fixed is exact. The Student-t gradient/Hessian are in IRLS
(Gauss-Newton) form, with weights `(nu+1)/(nu + lam d^2)`.

.. note:: Before, the robust option was a Cauchy penalty with a *fixed*
   scale `sigma` (mm), and `lam` was estimated from the IRLS-weighted
   sum of squares, which was not the stationary point of the returned
   value. `sigma` is deprecated: it now selects the half-Cauchy model
   (`nu=1`), whose scale is `1/sqrt(lam)` (estimated if `lam=None`).
"""
import math
import warnings
import torch

__all__ = ["edt", "EDTLoss", "distance_map", "grid_variance"]
from nitorch.core import utils
from nitorch import spatial
from .base import OptimizationLoss
from .mse import (PRIOR_DOF, HALFNORMAL_CONST, halft_const, gamma_nlp,
                  map_precision)


def grid_variance(vx):
    """Quantization variance of a voxel grid: `sum(vx**2) / 12`.

    This is the expected squared distance between a point uniformly
    distributed in a voxel and the voxel center, i.e., the residual
    squared distance expected at perfect alignment.
    """
    vx = torch.as_tensor(vx, dtype=torch.double).flatten()
    return float(vx.square().sum() / 12)


def distance_map(labels, dim=None, vx=1, threshold=0.5):
    """Euclidean distance maps of label maps.

    Parameters
    ----------
    labels : (..., K, *spatial) tensor
        Label maps (hard or soft)
    dim : int, default=`labels.dim() - 1`
        Number of spatial dimensions
    vx : [sequence of] float, default=1
        Voxel size (the distances are in the same unit)
    threshold : float, default=0.5
        Voxels whose label value is above this threshold are foreground

    Returns
    -------
    dist : (..., K, *spatial) tensor
        Distance to the nearest foreground voxel (zero on the foreground).
    """
    dim = dim or (labels.dim() - 1)
    dtype = labels.dtype if labels.dtype.is_floating_point else torch.float32
    background = labels.to(dtype) <= threshold
    if background.all():
        raise ValueError('Cannot compute a distance map: empty label map')
    dist = spatial.euclidean_distance_transform(background, dim=dim, vx=vx)
    return dist.to(dtype)


def _sigma_to_nu(sigma, nu):
    if sigma:
        warnings.warn('edt: `sigma` (fixed Cauchy scale) is deprecated. '
                      'It now selects the half-Cauchy model (nu=1), whose '
                      'scale 1/sqrt(lam) is MAP-estimated if lam=None; the '
                      'value of sigma is ignored. Use `nu=1` instead.',
                      DeprecationWarning, stacklevel=3)
        if nu is None:
            nu = 1
    return nu


def edt(moving, fixed, dim=None, nu=None, lam=1, grad=True, hess=True,
        mask=None, prior_variance=1, prior_dof=PRIOR_DOF, sigma=None,
        max_iter=256, tol=1e-6):
    """EDT loss between a (warped) distance map and a (static) label map.

    Full negative log-likelihood (+ log-prior if `lam=None`) of the
    distances, see the module docstring.

    Parameters
    ----------
    moving : (..., K, *spatial) tensor
        Warped distance maps (one per label).
    fixed : (..., K, *spatial) tensor
        Static label maps (hard or soft, in [0, 1]).
    dim : int, default=`fixed.dim() - 1`
        Number of spatial dimensions.
    nu : float, optional
        Degrees of freedom of the robust half-Student-t model
        (`nu=1`: half-Cauchy). Distances much larger than `1/sqrt(lam)`
        (structures present in only one image) barely contribute.
        If None, half-normal model (quadratic penalty).
    lam : float or (K|1,) tensor_like or None, default=1
        Precision of the distances (in 1/distance^2): inverse squared
        scale. If None, MAP-estimated per channel (closed form, or IRLS
        if `nu`) and treated as a constant in the derivatives.
    grad, hess : bool
        Compute and return the gradient and (diagonal) Hessian.
    mask : (..., 1|K, *spatial) tensor, optional
        Mask of voxels to include.
    prior_variance : float, default=1
        Mode s0 of the prior on the variance `1/lam` (if `lam=None`),
        in distance units squared. See `grid_variance`.
    prior_dof : float, default=4
        Prior degrees of freedom nu0 (pseudo-voxels). 0 disables the prior.
    sigma : float, optional
        Deprecated: same as `nu=1` (the value is ignored).
    max_iter, tol
        IRLS options for the Student-t precision.

    Returns
    -------
    ll : () tensor
        Negative log-posterior, divided by the number of static labels.
    g : (..., K, *spatial) tensor, if `grad`
        Gradient wrt `moving`.
    h : (..., K, *spatial) tensor, if `hess`
        Diagonal Gauss-Newton (IRLS, if `nu`) Hessian wrt `moving`.
    """
    nu = _sigma_to_nu(sigma, nu)
    dim = dim or (fixed.dim() - 1)
    nc = fixed.shape[-dim-1]
    if moving.shape[-dim-1] != nc:
        raise ValueError(
            f'edt expects as many distance maps (moving: '
            f'{moving.shape[-dim-1]}) as label maps (fixed: {nc}).')
    sumspatial = list(range(-dim, 0))

    lab = fixed.clamp(0, 1)
    dist = moving
    if mask is not None:
        lab = lab * mask.to(lab)
    nvox = lab.sum(sumspatial, keepdim=True)            # per channel
    norm = nvox.sum(-dim-1, keepdim=True).clamp_min_(1e-3)
    d2 = dist.square()
    nu0 = prior_dof or 0

    est_lam = lam is None
    if est_lam:
        ssq = (lab * d2).sum(sumspatial, keepdim=True)
        lam = map_precision(ssq.detach(), nvox.detach(), 1, nu0,
                            prior_variance)
    else:
        lam = torch.as_tensor(lam, dtype=lab.dtype, device=lab.device)
        if lam.dim() > 0:
            lam = utils.unsqueeze(lam.flatten(), -1, dim)

    if nu:
        nu = float(nu)

        def weight(lam):
            return (nu + 1) / (nu + lam * d2)

        if est_lam:
            labd2 = (lab * d2).detach()
            for _ in range(max_iter):
                prev = lam
                ssq = (labd2 * weight(lam).detach()).sum(sumspatial,
                                                         keepdim=True)
                lam = map_precision(ssq, nvox.detach(), 1, nu0,
                                    prior_variance)
                if (lam / prev).log().abs().max() < tol:
                    break
        irls = weight(lam)
        nll = (0.5 * (nu + 1)) * (lab * (lam * d2 / nu).log1p()).sum()
        const = halft_const(nu)
    else:
        irls = 1
        nll = 0.5 * (lab * lam * d2).sum()
        const = HALFNORMAL_CONST
    nll = nll + (nvox * (const - 0.5 * lam.log())).sum()
    if est_lam and nu0:
        nll = nll + gamma_nlp(lam, 1, nu0, prior_variance).sum()
    ll = nll / norm.sum()

    weight = lab * irls * (lam / norm)
    out = [ll]
    if grad:
        out.append(weight * dist)
    if hess:
        out.append(weight)

    return tuple(out) if len(out) > 1 else out[0]


class EDTLoss(OptimizationLoss):
    """Distance-map (EDT) loss between sparse label maps (see `edt`).

    The moving image is a distance map and the fixed image a label map.
    """

    order = 2  # Hessian defined

    def __init__(self, sigma=None, lam=None, dim=None, prior_variance=1,
                 prior_dof=PRIOR_DOF, nu=None, cheap=False):
        """
        Parameters
        ----------
        sigma : float, optional
            Deprecated (value ignored): same as `nu=1` (half-Cauchy).
        lam : float or (K|1,) tensor_like, optional
            Precision of the distances (in 1/distance^2).
            If None, MAP-estimated (per channel) before each step.
        dim : int, default=`fixed.dim() - 1`
            Number of spatial dimensions
        prior_variance : float, default=1
            Prior expected variance of the distances (if `lam=None`).
            `nitorch register` sets it to `grid_variance(vx)`.
        prior_dof : float, default=4
            Prior degrees of freedom (pseudo-voxels).
        nu : float, optional
            Degrees of freedom of the robust half-Student-t model
            (1: half-Cauchy). Default: half-normal.
        cheap : bool, default=False
            Only used by `nitorch register`, when the transformation has
            a nonlinear component: the local distance modulation of the
            warped distance map is held fixed in the derivatives (its
            derivatives wrt the transformation are dropped).
        """
        super().__init__()
        self.nu = _sigma_to_nu(sigma, nu)
        self.cheap = cheap
        self.sigma = sigma
        self.lam = lam
        self.dim = dim
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof

    def _call(self, moving, fixed, grad, hess, **kwargs):
        for key in ('dim', 'nu', 'lam', 'prior_variance', 'prior_dof'):
            kwargs.setdefault(key, getattr(self, key))
        return edt(moving, fixed, grad=grad, hess=hess, **kwargs)

    def loss(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, False, False, **kwargs)

    def loss_grad(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, False, **kwargs)

    def loss_grad_hess(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, True, **kwargs)
