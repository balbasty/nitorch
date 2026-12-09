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
whose expected variance defaults to the quantization variance of the
voxel grid (`sum(vx**2)/12`, see `grid_variance`).
"""
import torch

__all__ = ["edt", "EDTLoss", "distance_map", "grid_variance"]
from nitorch.core import utils
from nitorch import spatial
from .base import OptimizationLoss
from .mse import PRIOR_DOF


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


def edt(moving, fixed, dim=None, sigma=None, lam=1, grad=True, hess=True,
        mask=None, prior_variance=1, prior_dof=PRIOR_DOF):
    """EDT loss between a (warped) distance map and a (static) label map.

    Parameters
    ----------
    moving : (..., K, *spatial) tensor
        Warped distance maps (one per label).
    fixed : (..., K, *spatial) tensor
        Static label maps (hard or soft, in [0, 1]).
    dim : int, default=`fixed.dim() - 1`
        Number of spatial dimensions.
    sigma : float, optional
        Scale of the robust (Cauchy) penalty, in the units of the distance
        maps: `rho(d) = sigma^2/2 * log(1 + d^2/sigma^2)`.
        Distances much larger than `sigma` (structures that are present
        in only one image) barely contribute.
        If None, use the quadratic penalty `rho(d) = d^2/2`.
    lam : float or (K|1,) tensor_like or None, default=1
        Weight (= precision of the distance error, in 1/distance^2).
        If None, MAP-estimated per channel (treated as a constant in the
        derivatives), and `-log(lam)/2` (averaged over the labels) is
        added to the loss:
            lam = (nu0 + N) / (nu0 * s0^2 + S)
        with `N = sum(f)` and `S = sum(f * w * D^2)`, where `w` are the
        IRLS weights (1 if quadratic).
    grad, hess : bool
        Compute and return the gradient and (diagonal) Hessian.
    mask : (..., 1|K, *spatial) tensor, optional
        Mask of voxels to include.
    prior_variance : float, default=1
        Prior expected variance s0^2 of the distances (if `lam=None`),
        in distance units squared. See `grid_variance`.
    prior_dof : float, default=4
        Prior degrees of freedom nu0 (pseudo-voxels). 0 disables the prior.

    Returns
    -------
    ll : () tensor
        Mean penalized distance over the static labels.
    g : (..., K, *spatial) tensor, if `grad`
        Gradient wrt `moving`.
    h : (..., K, *spatial) tensor, if `hess`
        Diagonal Gauss-Newton (IRLS, if `sigma`) Hessian wrt `moving`.
    """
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

    if sigma:
        sigma2 = sigma * sigma
        z = dist.square() / sigma2
        rho = (0.5 * sigma2) * z.log1p()
        irls = 1 / (1 + z)
    else:
        rho = 0.5 * dist.square()
        irls = 1

    lll = 0
    if lam is None:
        ssq = (lab * irls * dist.square()).sum(sumspatial, keepdim=True)
        if prior_dof:
            lam = (prior_dof + nvox) / (ssq + prior_dof * prior_variance)
        else:
            lam = nvox / ssq.clamp_min(torch.finfo(ssq.dtype).tiny)
        lll = -0.5 * (nvox * lam.log()).sum() / norm.sum()
    else:
        lam = torch.as_tensor(lam, dtype=lab.dtype, device=lab.device)
        if lam.dim() > 0:
            lam = utils.unsqueeze(lam.flatten(), -1, dim)
    lab = lab * (lam / norm)

    ll = (lab * rho).sum() + lll
    weight = lab * irls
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
                 prior_dof=PRIOR_DOF, cheap=False):
        """
        Parameters
        ----------
        sigma : float, optional
            Scale of the robust (Cauchy) penalty. Default: quadratic.
        lam : float or (K|1,) tensor_like, optional
            Weight (= precision of the distances, in 1/distance^2).
            If None, MAP-estimated (per channel) before each step.
        dim : int, default=`fixed.dim() - 1`
            Number of spatial dimensions
        prior_variance : float, default=1
            Prior expected variance of the distances (if `lam=None`).
            `nitorch register` sets it to `grid_variance(vx)`.
        prior_dof : float, default=4
            Prior degrees of freedom (pseudo-voxels).
        cheap : bool, default=False
            Only used by `nitorch register`, when the transformation has
            a nonlinear component: the local distance modulation of the
            warped distance map is held fixed in the derivatives (its
            derivatives wrt the transformation are dropped).
        """
        super().__init__()
        self.cheap = cheap
        self.sigma = sigma
        self.lam = lam
        self.dim = dim
        self.prior_variance = prior_variance
        self.prior_dof = prior_dof

    def _call(self, moving, fixed, grad, hess, **kwargs):
        for key in ('dim', 'sigma', 'lam', 'prior_variance', 'prior_dof'):
            kwargs.setdefault(key, getattr(self, key))
        return edt(moving, fixed, grad=grad, hess=hess, **kwargs)

    def loss(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, False, False, **kwargs)

    def loss_grad(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, False, **kwargs)

    def loss_grad_hess(self, moving, fixed, **kwargs):
        return self._call(moving, fixed, True, True, **kwargs)
