from nitorch.core import utils, py
from nitorch.core.optim import mps_dot
from nitorch.spatial import _metal_mse
from .base import OptimizationLoss
import torch
import weakref


def preproc_lam(lam, dim):
    if lam is None:
        lam = 1
    elif lam.dim() <= 2:
        if lam.dim() == 0:
            lam = lam.flatten()
        lam = utils.unsqueeze(lam, -1, dim)  # pad spatial dimensions
    return lam


def sumweights(weights, spatial, keepdim=True):
    dim = len(spatial)
    if torch.is_tensor(weights):
        return weights.sum(list(range(-dim, 0)), keepdim=keepdim)
    else:
        nvox = py.prod(spatial)
        if weights:
            nvox *= weights
        return nvox


#: Default prior expected variance, as a fraction of the (weighted)
#: per-channel intensity variance of the fixed image. 1e-3 corresponds to a
#: residual standard deviation of ~3% of the image's ("near-perfect"
#: alignment): it caps the precision on (nearly) identical images while
#: barely biasing ordinary estimates.
PRIOR_FRACTION = 1e-3
#: Default prior degrees of freedom (pseudo-voxels). A few voxels' worth:
#: enough to dominate when S -> 0 on tiny masks, negligible (relative
#: weight nu0/(nu0+N)) on any realistic image.
PRIOR_DOF = 4


def weighted_precision(moving, fixed, weights=None, dim=None, keepdim=False,
                       prior_fraction=PRIOR_FRACTION, prior_dof=PRIOR_DOF,
                       prior_variance=None):
    """Estimate the (weighted) error precision (= inverse variance)

    A conjugate Gamma prior is placed on the precision, parameterised by
    the prior expected variance s0^2 and the prior degrees of freedom nu0::

        lam ~ Gamma(shape = nu0/2, rate = nu0*s0^2/2)
        posterior: Gamma(nu0/2 + N/2, nu0*s0^2/2 + S/2),
                   with S = sum(w * r^2) and N = sum(w)
        estimate:  lam = (nu0 + N) / (nu0*s0^2 + S),
                   i.e. 1/lam = (nu0*s0^2 + N*sigma^2) / (nu0 + N)
                   with sigma^2 = S/N

    i.e. the (posterior-mean) estimate's inverse is a weighted average of
    the prior variance and the sample variance, with weights nu0 and N.
    All quantities are per channel. Unless given, s0^2 is estimated from
    the intensities: `s0^2 = prior_fraction * var(fixed)`, with `var` the
    (weighted) intensity variance within the mask (the second moment if
    the image is constant there; machine epsilon if it is all zeros).

    With nu0 = 0 this is the ML estimate N/S. Identical images (S = 0)
    give lam = (nu0 + N) / (nu0 * s0^2): finite, and equal to 1/s0^2
    when N << nu0 and (1 + N/nu0) / s0^2 in general.

    Parameters
    ----------
    moving : (..., *spatial) tensor
    fixed : (... *spatial) tensor
    weights : (..., *spatial) tensor, optional
    dim : int, default=`fixed.dim()-1`
    keepdim
    prior_fraction : float, default=PRIOR_FRACTION
        s0^2 as a fraction of the intensity variance (if `prior_variance`
        is not given).
    prior_dof : float, default=PRIOR_DOF
        nu0, prior degrees of freedom (pseudo-voxels). 0 disables the prior.
    prior_variance : float or (K|1,) tensor, optional
        s0^2, prior expected variance (per channel).

    Returns
    -------
    lam : (...) tensor or (..., *ones) tensor
        Precision. If `keepdim`, the spatial dimensions are preserved.

    """
    dim = dim or fixed.dim() - 1
    dims = list(range(-dim, 0))
    residuals = (moving - fixed).square_()
    if weights is not None:
        residuals.mul_(weights)
        nvox = weights.sum(dim=dims, keepdim=True)
    else:
        nvox = py.prod(residuals.shape[-dim:])
    ssq = residuals.sum(dim=dims, keepdim=True)
    if prior_dof:
        if prior_variance is None:
            s0 = _prior_variance(fixed, weights, dim, prior_fraction)
        else:
            s0 = utils.unsqueeze(torch.as_tensor(
                prior_variance, dtype=ssq.dtype, device=ssq.device), -1, dim)
        lam = (prior_dof + nvox) / (ssq + prior_dof * s0)
    else:
        lam = nvox / ssq
    if not keepdim:
        lam = lam.reshape(lam.shape[:-dim])
    return lam


def _prior_variance(fixed, weights, dim, fraction):
    """`max(fraction * var(fixed), eps)`, spatial dims kept as ones"""
    dims = list(range(-dim, 0))
    if weights is not None:
        wsum = weights.sum(dim=dims, keepdim=True)
        mean = (fixed * weights).sum(dim=dims, keepdim=True).div_(wsum)
        var = (fixed - mean).square_().mul_(weights)
        var = var.sum(dim=dims, keepdim=True).div_(wsum)
    else:
        var = fixed.var(dim=dims, unbiased=False, keepdim=True)
    if not fraction:
        return var.mul_(0)
    # constant image (within the mask): fall back to its second moment
    eps = torch.finfo(var.dtype).eps
    if weights is not None:
        msq = (fixed.square() * weights).sum(dim=dims, keepdim=True).div_(wsum)
    else:
        msq = fixed.square().mean(dim=dims, keepdim=True)
    var = torch.where(var > eps * msq, var, msq)
    return var.mul_(fraction).clamp_min_(eps)


def mse(moving, fixed, lam=1, dim=None, grad=True, hess=True, mask=None):
    """Mean-squared error loss for optimisation-based registration.

    (A factor 1/2 is included, and the loss is averaged across voxels,
    but not across channels or batches)

    Parameters
    ----------
    moving : ([B], K, *spatial) tensor
        Moving image
    fixed : ([B], K, *spatial) tensor
        Fixed image
    lam : float or ([B], K|1, [*spatial]) tensor_like
        Gaussian noise precision (or IRLS weights)
    dim : int, default=`fixed.dim() - 1`
        Number of spatial dimensions
    grad : bool, default=True
        Compute and return gradient
    hess : bool, default=True
        Compute and return Hessian

    Returns
    -------
    ll : () tensor
        Negative log-likelihood
    g : (..., K, *spatial) tensor, optional
        Gradient with respect to the moving imaged
    h : (..., K, *spatial) tensor, optional
        (Diagonal) Hessian with respect to the moving image

    """
    fixed, moving, lam = utils.to_max_backend(fixed, moving, lam)
    mask = mask.to(fixed.device) if mask is not None else 1
    dim = dim or (fixed.dim() - 1)
    lam = preproc_lam(lam, dim)
    nvox = sumweights(mask, fixed.shape[-dim:])

    ll = moving - fixed
    ll = ll.square() if moving.requires_grad else ll.square_()
    ll = 0.5 * ll.mul_(mask).mul_(lam).div_(nvox).sum()

    out = [ll]
    if grad:
        g = (moving - fixed).mul_(mask).mul_(lam).div_(nvox)
        out.append(g)
    if hess:
        h = lam * mask / nvox
        out.append(h)

    return tuple(out) if len(out) > 1 else out[0]


class MSE(OptimizationLoss):
    """Mean-squared error"""

    order = 2  # Hessian defined

    def __init__(self, lam=None, dim=None, prior_fraction=PRIOR_FRACTION,
                 prior_dof=PRIOR_DOF, prior_variance=None):
        """

        Parameters
        ----------
        lam : (K|1,) tensor_like
            Precision. If None, MAP-estimated (per channel) before each
            step, under a Gamma prior on the precision
            (see `weighted_precision`).
        prior_fraction : float, default=1e-3
            Prior expected variance s0^2, as a fraction of the fixed
            image's intensity variance (within the mask, per channel).
        prior_dof : float, default=4
            Prior degrees of freedom nu0 (pseudo-voxels).
        prior_variance : float or (K|1,) tensor_like, optional
            Prior expected variance s0^2 (overrides `prior_fraction`).
        dim : int, default=`fixed.dim() - 1`
            Number of spatial dimensions
        """
        super().__init__()
        self.lam = lam
        self.dim = dim
        self.prior_fraction = prior_fraction
        self.prior_dof = prior_dof
        self.prior_variance = prior_variance

    def compute_lam(self, lam, moving, fixed, mask, dim):
        dim = dim or fixed.dim() - 1
        lll = 0
        if lam is None:
            nvox = sumweights(mask, fixed.shape[-dim:], keepdim=True)
            nvoxsum = nvox.sum() if torch.is_tensor(nvox) else nvox
            lam = weighted_precision(moving, fixed, dim=dim, weights=mask, keepdim=True,
                                     prior_fraction=self.prior_fraction,
                                     prior_dof=self.prior_dof,
                                     prior_variance=self.prior_variance)
            lll = -0.5 * lam.log().mul(nvox).sum().div(nvoxsum)
            for _ in range(dim):
                lam = lam.squeeze(-1)
        return lam, lll

    def loss(self, moving, fixed, **kwargs):
        """Compute the [weighted] mse (* 0.5)

        Parameters
        ----------
        moving : ([B], K, *spatial) tensor
            Moving image
        fixed : ([B], K, *spatial) tensor
            Fixed image

        Returns
        -------
        ll : () tensor
            Loss
        grad : ([B], K, *spatial) tensor
            Gradient

        """
        ll, = self._evaluate(moving, fixed, kwargs, grad=False, hess=False)
        return ll

    def loss_grad(self, moving, fixed, **kwargs):
        """Compute the [weighted] mse (* 0.5)

        Parameters
        ----------
        moving : ([B], K, *spatial) tensor
            Moving image
        fixed : ([B], K, *spatial) tensor
            Fixed image

        Returns
        -------
        ll : () tensor
            Loss
        grad : ([B], K, *spatial) tensor
            Gradient

        """
        return self._evaluate(moving, fixed, kwargs, grad=True, hess=False)

    def loss_grad_hess(self, moving, fixed, **kwargs):
        """Compute the [weighted] mse (* 0.5)

        Parameters
        ----------
        moving : ([B], K, *spatial) tensor
            Moving image
        fixed : ([B], K, *spatial) tensor
            Fixed image

        Returns
        -------
        ll : () tensor
            Loss
        grad : ([B], K, *spatial) tensor
            Gradient
        hess : ([B], K, *spatial) tensor
            Diagonal Hessian

        """
        return self._evaluate(moving, fixed, kwargs, grad=True, hess=True)

    def _evaluate(self, moving, fixed, kwargs, grad, hess):
        """Loss, and optionally gradient and Hessian, as a tuple."""
        lam = kwargs.pop('lam', self.lam)
        dim = kwargs.pop('dim', self.dim)
        mask = kwargs.pop('mask', None)
        fast = self._evaluate_mps(moving, fixed, lam, dim, mask, grad, hess)
        if fast is not None:
            return fast
        lam, lll = self.compute_lam(lam, moving, fixed, mask, dim)
        out = mse(moving, fixed, dim=dim, lam=lam, mask=mask,
                  grad=grad, hess=hess)
        out = out if isinstance(out, tuple) else (out,)
        return (out[0] + lll, *out[1:])

    def _prior_variance_cached(self, fixed, dim):
        """`_prior_variance` of an unmasked fixed image, kept from the last
        call for the same tensor (the fixed image does not change during a
        registration, and its variance takes four passes over it)."""
        if fixed.is_inference():
            # inference tensors have no version counter to detect changes
            return _prior_variance(fixed, None, dim, self.prior_fraction)
        cache = self.__dict__.get('_prior_cache')
        key = (self.prior_fraction, dim)
        if (cache is not None and cache[0]() is fixed and cache[1] == key
                and cache[2] == fixed._version):
            return cache[3]
        s0 = _prior_variance(fixed, None, dim, self.prior_fraction)
        self._prior_cache = (weakref.ref(fixed), key, fixed._version, s0)
        return s0

    def _evaluate_masked(self, moving, fixed, lam, dim, mask, grad, hess):
        """`_evaluate_mps` with a mask of the shape of the images: three Metal
        kernels (nitorch/spatial/_metal_mse.py) instead of about 30 passes;
        None for anything else."""
        if not _metal_mse.can_use(moving, fixed, mask):
            return None
        dim = dim or (fixed.dim() - 1)
        lead = fixed.shape[:-dim]
        rows = py.prod(lead)
        if len(lead) not in (1, 2) or rows > 64:
            return None
        if lam is not None:
            if not torch.is_tensor(lam) or lam.device.type != 'mps' \
                    or lam.dtype != torch.float32 or lam.dim() > 2 \
                    or (torch.is_grad_enabled() and lam.requires_grad):
                return None
        nvox = py.prod(fixed.shape[-dim:])
        ones = (1,) * dim
        total = mask.sum(list(range(-dim, 0)), keepdim=True)
        lll = 0
        if lam is None:
            needs_prior = bool(self.prior_dof) and self.prior_variance is None
            if needs_prior:
                moments = _metal_mse.moments(fixed, mask, rows, nvox)
                wsum = total.reshape(rows)
                mean = moments[:, 0] / wsum
            else:
                mean = torch.zeros(rows, dtype=torch.float32, device=fixed.device)
            sums = _metal_mse.residual_sums(moving, fixed, mask, mean, rows, nvox)
            ssq = sums[:, 1].reshape(*lead, *ones)
            if self.prior_dof:
                if self.prior_variance is None:
                    var = (sums[:, 0] / wsum).reshape(*lead, *ones)
                    if not self.prior_fraction:
                        s0 = var.mul_(0)
                    else:
                        eps = torch.finfo(var.dtype).eps
                        msq = (moments[:, 1] / wsum).reshape(*lead, *ones)
                        var = torch.where(var > eps * msq, var, msq)
                        s0 = var.mul_(self.prior_fraction).clamp_min_(eps)
                else:
                    s0 = utils.unsqueeze(torch.as_tensor(
                        self.prior_variance, dtype=ssq.dtype, device=ssq.device),
                        -1, dim)
                lam = (self.prior_dof + total) / (ssq + self.prior_dof * s0)
            else:
                lam = total / ssq
            lll = -0.5 * lam.log().mul(total).sum().div(total.sum())
        else:
            lam = preproc_lam(lam, dim)
            zeros = torch.zeros(rows, dtype=torch.float32, device=fixed.device)
            sums = _metal_mse.residual_sums(moving, fixed, mask, zeros, rows, nvox)
            ssq = sums[:, 1].reshape(*lead, *ones)
            if torch.broadcast_shapes(ssq.shape, lam.shape) != ssq.shape:
                return None
        ll = 0.5 * (ssq * lam).div_(total).sum()
        out = [ll + lll]
        if grad or hess:
            lam_rows = torch.broadcast_to(lam, ssq.shape).reshape(rows)
            g, h = _metal_mse.grad_hess(moving, fixed, mask, lam_rows,
                                        total.reshape(rows), nvox, grad, hess)
            if grad:
                out.append(g)
            if hess:
                out.append(h)
        return tuple(out)

    def _evaluate_mps(self, moving, fixed, lam, dim, mask, grad, hess):
        """The same as `compute_lam` and `mse`, in fewer passes over the
        images, for unmasked float32 images on mps; None for anything else.

        The residual is computed once, its sum of squares (per channel) by
        `mps_dot`, and the loss follows from that sum instead of a second
        pass over the images. The gradient is the residual scaled in place,
        bit for bit what `mse` returns. The loss and the precision differ
        from the other path in the last bits (another order of summation),
        and are the same from call to call.
        """
        if mask is not None:
            return self._evaluate_masked(moving, fixed, lam, dim, mask, grad, hess)
        if not (torch.is_tensor(moving) and torch.is_tensor(fixed)):
            return None
        if moving.device.type != 'mps' or fixed.device.type != 'mps':
            return None
        if moving.dtype != torch.float32 or fixed.dtype != torch.float32:
            return None
        if moving.shape != fixed.shape:
            return None
        if torch.is_grad_enabled() and (moving.requires_grad or fixed.requires_grad):
            return None
        dim = dim or (fixed.dim() - 1)
        lead = fixed.shape[:-dim]
        if len(lead) not in (1, 2) or py.prod(lead) > 16:
            return None
        if lam is not None:
            if not torch.is_tensor(lam) or lam.device.type != 'mps' \
                    or lam.dtype != torch.float32 or lam.dim() > 2 \
                    or (torch.is_grad_enabled() and lam.requires_grad):
                return None
        nvox = py.prod(fixed.shape[-dim:])
        residual = moving - fixed
        if not residual.is_contiguous():
            return None
        rows = residual.reshape(-1, nvox)
        ssq = torch.stack([mps_dot(row, row) for row in rows])
        ssq = ssq.reshape(*lead, *([1] * dim))
        lll = 0
        if lam is None:
            if self.prior_dof:
                if self.prior_variance is None:
                    s0 = self._prior_variance_cached(fixed, dim)
                else:
                    s0 = utils.unsqueeze(torch.as_tensor(
                        self.prior_variance, dtype=ssq.dtype, device=ssq.device),
                        -1, dim)
                lam = (self.prior_dof + nvox) / (ssq + self.prior_dof * s0)
            else:
                lam = nvox / ssq
            lll = -0.5 * lam.log().mul(nvox).sum().div(nvox)
        else:
            lam = preproc_lam(lam, dim)
            if torch.broadcast_shapes(ssq.shape, lam.shape) != ssq.shape:
                return None
        ll = 0.5 * (ssq * lam).div_(nvox).sum()
        out = [ll + lll]
        if grad:
            out.append(residual.mul_(lam).div_(nvox))
        del residual, rows
        if hess:
            out.append(lam * 1 / nvox)
        return tuple(out)
