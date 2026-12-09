"""MIND loss: modality-independent neighbourhood descriptors computed on
the *warped* moving image, compared with those of the fixed image."""
import torch
from nitorch import spatial
from nitorch.core import utils
from .base import OptimizationLoss
from .mse import MSE
from .cc import LCC

__all__ = ['MINDLoss']


class MINDLoss(OptimizationLoss):
    """Loss between the MIND features of the warped moving image and
    those of the fixed image.

    Unlike precomputing MIND features on both images and warping the
    moving features (`--mind`), the features of the moving image are
    recomputed on the warped image at each evaluation, and the gradient
    is backpropagated through the feature extraction. The descriptor is
    therefore computed in the fixed space, for any transform (affine or
    nonlinear, including local rotations), so that it does not need to
    be rotation invariant or reoriented.

    The features of the fixed image do not depend on the transform:
    they are computed once (per pyramid level) and cached.

    This loss depends on the spatial arrangement of the voxels
    (`spatial = True`). Its Gauss-Newton Hessian with respect to the
    warped intensities, J^T H J (J: Jacobian of the features, H: Hessian
    of the base loss with respect to the features), is not diagonal:
    `loss_grad_hess` returns an unbiased stochastic estimate of its
    diagonal, diag(J^T H J) = E[(J^T (sqrt(H) r))^2] with Rademacher
    vectors r (one backpropagation per probe; fixed seed).
    """

    order = 2       # (stochastic) diagonal Gauss-Newton Hessian
    spatial = True  # depends on the spatial arrangement of the voxels

    def __init__(self, base='mse', fwhm=1, radius=0, presmooth=1.5,
                 bound='dct2', dim=None, probes=2, seed=0, **base_kwargs):
        """

        Parameters
        ----------
        base : {'mse', 'lcc'} or OptimizationLoss, default='mse'
            Loss used to compare the features
        fwhm : float, default=1
            Patch size of the MIND descriptor (FWHM of Gaussian weights)
        radius : int, default=0
            Search region of the MIND descriptor
            (0 = six-neighbourhood, r > 0 = dense (2r+1)^D - 1 neighbours)
        presmooth : float, default=1.5
            FWHM (in voxels) of a Gaussian smoothing applied to both
            images before computing their descriptors (the moving image
            is smoothed after being warped). MIND is normalized by the
            local noise variance, so that, without it, the change of
            noise texture caused by the interpolation of the moving
            image (which depends on the sub-voxel shift) dominates the
            loss, which then favours the identity.
        bound : str, default='dct2'
            Boundary condition used to compute the descriptor
        probes : int, default=2
            Number of random probes used to estimate the diagonal of
            the Gauss-Newton Hessian
        seed : int, default=0
            Seed of the probes (fixed, so that the Hessian is the same
            across evaluations at the same point)
        dim : int, optional
            Number of spatial dimensions
        base_kwargs : dict
            Options of the base loss (e.g., `lam` for 'mse',
            `patch`, `stride`, `kernel` for 'lcc')
        """
        super().__init__()
        self.dim = dim
        self.fwhm = fwhm
        self.radius = radius
        self.presmooth = presmooth
        self.bound = bound
        self.probes = probes
        self.seed = seed
        if isinstance(base, str):
            base = base.lower()
            if base in ('mse', 'l2'):
                base = MSE(dim=dim, **base_kwargs)
            elif base in ('lcc', 'lncc'):
                base = LCC(dim=dim, **base_kwargs)
            else:
                raise ValueError(f'Unsupported base loss for MIND: {base}')
        self.base = base
        self._fixed_cache = None

    # ------------------------------------------------------------------
    #   features
    # ------------------------------------------------------------------

    def features(self, x, dim=None):
        """MIND features of an image

        Parameters
        ----------
        x : (C, *spatial) tensor
        dim : int, optional

        Returns
        -------
        f : (C*K, *spatial) tensor
        """
        dim = dim or self.dim or (x.dim() - 1)
        if self.presmooth:
            x = spatial.smooth(x, fwhm=[self.presmooth] * dim, dim=dim,
                               bound=self.bound)
        f = spatial.mind(x, dim=dim, radius=self.radius, fwhm=self.fwhm,
                         bound=self.bound)                 # (C, *spatial, K)
        f = utils.movedim(f, -1, 0)                        # (K, C, *spatial)
        return f.reshape([-1, *x.shape[-dim:]])

    def fixed_features(self, fixed, dim=None):
        """Features of the fixed image (computed once and cached)"""
        key = (id(fixed), getattr(fixed, '_version', None), tuple(fixed.shape),
               fixed.dtype, fixed.device, dim)
        if self._fixed_cache is None or self._fixed_cache[0] != key:
            with torch.no_grad():
                feat = self.features(fixed.detach(), dim)
            self._fixed_cache = (key, feat)
        return self._fixed_cache[1]

    def support(self):
        """Half-width (in voxels) of the neighbourhood that a feature
        depends on: pre-smoothing + patch + search region."""
        import math
        to_halfwidth = lambda fwhm: math.ceil(1.5 * fwhm / 2.355) if fwhm else 0
        return (to_halfwidth(self.presmooth) + to_halfwidth(self.fwhm)
                + max(1, int(self.radius)))

    def erode_mask(self, mask, dim):
        """Remove voxels whose features depend on masked-out voxels
        (e.g., out of the field of view of the warped moving image,
        which is zero-filled)."""
        if mask is None:
            return None
        r = self.support()
        if r <= 0:
            return mask
        pool = getattr(torch.nn.functional, f'max_pool{dim}d')
        shape = mask.shape
        m = mask.reshape([-1, 1, *shape[-dim:]]).to(torch.float32 if not mask.dtype.is_floating_point else mask.dtype)
        # pad with ones (outside of the image is not "masked out")
        m = torch.nn.functional.pad(1 - m, [r] * (2 * dim), value=0.)
        m = 1 - pool(m, 2 * r + 1, stride=1)
        return m.reshape(shape).to(mask.dtype) * (mask > 0)

    def __deepcopy__(self, memo):
        # do not copy the cached features (they are tied to a tensor id)
        import copy
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, None if k == '_fixed_cache' else copy.deepcopy(v, memo))
        return new

    # ------------------------------------------------------------------
    #   loss
    # ------------------------------------------------------------------

    def loss(self, moving, fixed, **kwargs):
        """
        Parameters
        ----------
        moving : (C, *spatial) tensor
            Warped moving image (intensities)
        fixed : (C, *spatial) tensor
            Fixed image (intensities)

        Returns
        -------
        ll : () tensor
        """
        dim = kwargs.pop('dim', None) or self.dim or (fixed.dim() - 1)
        kwargs['mask'] = self.erode_mask(kwargs.get('mask', None), dim)
        ff = self.fixed_features(fixed, dim)
        with torch.no_grad():
            fm = self.features(moving, dim)
        return self.base.loss(fm, ff, dim=dim, **kwargs)

    def loss_grad(self, moving, fixed, **kwargs):
        """
        Parameters
        ----------
        moving : (C, *spatial) tensor
            Warped moving image (intensities)
        fixed : (C, *spatial) tensor
            Fixed image (intensities)

        Returns
        -------
        ll : () tensor
        g : (C, *spatial) tensor
            Gradient with respect to the (warped) moving image
        """
        dim = kwargs.pop('dim', None) or self.dim or (fixed.dim() - 1)
        kwargs['mask'] = self.erode_mask(kwargs.get('mask', None), dim)
        ff = self.fixed_features(fixed, dim)
        with torch.enable_grad():
            w = moving.detach().requires_grad_()
            fm = self.features(w, dim)
            # analytic gradient of the base loss in feature space ...
            ll, g = self.base.loss_grad(fm.detach(), ff, dim=dim, **kwargs)
            # ... backpropagated through the feature extraction
            g, = torch.autograd.grad(fm, w, g)
        return ll, g

    def loss_grad_hess(self, moving, fixed, **kwargs):
        """
        Parameters
        ----------
        moving : (C, *spatial) tensor
            Warped moving image (intensities)
        fixed : (C, *spatial) tensor
            Fixed image (intensities)

        Returns
        -------
        ll : () tensor
        g : (C, *spatial) tensor
            Gradient with respect to the (warped) moving image
        h : (C, *spatial) tensor
            Diagonal of the Gauss-Newton Hessian (stochastic estimate)
        """
        dim = kwargs.pop('dim', None) or self.dim or (fixed.dim() - 1)
        mask = self.erode_mask(kwargs.get('mask', None), dim)
        kwargs['mask'] = mask
        ff = self.fixed_features(fixed, dim)
        with torch.enable_grad():
            w = moving.detach().requires_grad_()
            fm = self.features(w, dim)
            ll, g, h = self.base.loss_grad_hess(fm.detach(), ff, dim=dim,
                                                **kwargs)
            g, = torch.autograd.grad(fm, w, g, retain_graph=True)
            # diagonal part of the Hessian wrt the features
            h = h[:fm.shape[0]].clamp_min(0).sqrt()
            if mask is not None:
                h = h * mask.to(h)
            gen = torch.Generator(device=fm.device).manual_seed(self.seed)
            hw = torch.zeros_like(w)
            for p in range(self.probes):
                r = torch.randint(0, 2, fm.shape, generator=gen,
                                  device=fm.device).to(fm.dtype).mul_(2).sub_(1)
                u, = torch.autograd.grad(fm, w, h * r,
                                         retain_graph=p < self.probes - 1)
                hw.addcmul_(u, u)
            hw /= self.probes
        return ll, g, hw.detach()

    # ------------------------------------------------------------------
    #   state (delegated to the base loss)
    # ------------------------------------------------------------------

    def clear_state(self):
        return self.base.clear_state()

    def get_state(self):
        return self.base.get_state()

    def set_state(self, state):
        return self.base.set_state(state)
