"""MIND loss: modality-independent neighbourhood descriptors computed on
the *warped* moving image, compared with those of the fixed image."""
import itertools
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
    warped intensities, J^T L J (J: Jacobian of the features, L: Hessian
    of the base loss with respect to the features), is not diagonal.
    `loss_grad_hess` can return an
    unbiased stochastic estimate D of the diagonal of J^T L J,
    E[(J^T (sqrt(L) r))^2] with Rademacher vectors r (one
    backpropagation per probe, fixed seed). The diagonal is not a
    majorizer: along smooth directions, the curvature can be larger
    (worst case ~13x with the default pre-smoothing, ~4x without).
    With `hessian='majorizer'`, it returns |J|^T L |J| 1 (|J|: the chain
    of operations of the descriptor, with each factor replaced by its
    absolute value), which is >= J^T L J in the Loewner order. It is
    safe but very loose (10-90x, because the finite differences of the
    descriptor cancel on smooth directions while their absolute values
    do not), so that Gauss-Newton barely moves. By default
    (`hessian='mix'`), the geometric mix D^(1-a) M^a is returned, which
    gives well-scaled Gauss-Newton steps (see `hessian_weight`).

    With `lagged=True`, the features of the moving image are still
    recomputed on the warped image at each evaluation, but they are
    not differentiated: they are treated as a (multi-channel) image
    that moves with the transform. The derivatives are those of the base
    loss with respect to the features, and the registration chains them
    with the spatial gradients of the features (computed in the fixed
    space), instead of those of the moving image. Since MIND commutes
    with translations, this is exact for updates that are locally
    constant over the support of the descriptor; it neglects how the
    descriptor changes under small local rotations or stretches. The
    Gauss-Newton Hessian is then the usual sum of outer products of the
    feature gradients (one D x D block per voxel), with no probe or
    majorizer. Only transforms whose warp is evaluated on the fixed
    lattice (affine, svf, shoot) are supported.
    """

    order = 2       # diagonal Gauss-Newton Hessian (majorizer or estimate)
    spatial = True  # depends on the spatial arrangement of the voxels

    def __init__(self, base='mse', fwhm=1, radius=0, presmooth=1.5,
                 bound='dct2', dim=None, hessian='mix', hessian_weight=0.4,
                 hessian_scale=1., probes=2, probe_smooth=3., seed=0,
                 lagged=False, **base_kwargs):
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
            FWHM (in voxels of the finest pyramid level) of a Gaussian
            smoothing applied to both images before computing their
            descriptors (the moving image is smoothed after being
            warped). It is kept constant in mm across pyramid levels
            (divided by 2 at each coarser level, see `set_level`): in
            voxels, it would blur most of the anatomy at coarse levels,
            and give them minima far from those of the finest level. MIND is normalized by the
            local noise variance, so that, without it, the change of
            noise texture caused by the interpolation of the moving
            image (which depends on the sub-voxel shift) dominates the
            loss, which then favours the identity.
        bound : str, default='dct2'
            Boundary condition used to compute the descriptor
        hessian : {'mix', 'probes', 'majorizer'}, default='mix'
            Diagonal Gauss-Newton Hessian returned by `loss_grad_hess`:
            * 'probes': stochastic estimate D of diag(J^T L J)
              (under-estimates the curvature along smooth directions)
            * 'majorizer': |J|^T L |J| 1 =: M (safe but very loose)
            * 'mix': geometric mix D^(1-a) M^a, with a = `hessian_weight`
        hessian_weight : float, default=0.4
            Weight `a` of the majorizer in the 'mix' Hessian. Chosen on
            24 small test volumes (phantom, brain and noise patches;
            with and without pre-smoothing; six- and 26-neighbourhoods)
            with the default estimate of D (2 probes, smoothed): unit
            Gauss-Newton steps achieve 32% (median; 17% worst case) of
            the exact Newton decrease without overshooting (largest
            eigenvalue of h^-1/2 J^T L J h^-1/2 below 2).
        hessian_scale : float, default=1
            Factor applied to the Hessian
        probes : int, default=2
            Number of random probes used to estimate the diagonal D
            (if `hessian` is 'probes' or 'mix')
        probe_smooth : float, default=3
            FWHM (in voxels) of the smoothing applied to the probe
            estimate of D. With few probes, the estimate is close to
            zero in some voxels by chance, which gives huge steps there;
            the curvature varies smoothly, so smoothing removes this.
        seed : int, default=0
            Seed of the probes (fixed, so that the Hessian is the same
            across evaluations at the same point)
        lagged : bool, default=False
            Do not differentiate through the features of the warped
            image: chain the derivatives wrt the features with their
            spatial gradients (see class docstring). `hessian`,
            `hessian_weight`, `probes` and `probe_smooth` are then unused.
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
        self.presmooth_finest = presmooth   # (finest pyramid level)
        self.bound = bound
        if hessian not in ('mix', 'majorizer', 'probes'):
            raise ValueError(f'Unknown hessian type: {hessian}')
        self.hessian = hessian
        self.hessian_weight = hessian_weight
        self.hessian_scale = hessian_scale
        self.probes = probes
        self.probe_smooth = probe_smooth
        self.seed = seed
        self.lagged = lagged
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
        self._lag_grad = None   # (warped image, dim) of the last evaluation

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

    def _diffs(self, x, dim, absolute=False):
        """Differences used by `spatial.mind` (same order and boundary
        conditions): first-ring forward/backward differences, then (if
        radius > 0) x - x(. + n) for the other offsets of the cube.
        With `absolute=True`, the same stencils with absolute
        coefficients (sums instead of differences) are applied."""
        out = []
        for d in range(-dim, 0):
            for side in 'fb':
                dx = spatial.diff1d(x, dim=d, side=side, bound=self.bound)
                if absolute:
                    # f: x[i+1] - x[i] -> x[i+1] + x[i] = dx + 2x
                    # b: x[i] - x[i-1] -> x[i] + x[i-1] = 2x - dx
                    dx = dx + 2 * x if side == 'f' else 2 * x - dx
                out.append(dx)
        r = int(self.radius)
        if r > 0:
            for index in itertools.product(*[range(-r, r + 1)] * dim):
                if sum(map(abs, index)) <= 1:
                    continue
                dx = x - utils.roll(x, index, range(-dim, 0), bound=self.bound)
                if absolute:
                    dx = 2 * x - dx
                out.append(dx)
        return torch.stack(out)                         # (K, C, *spatial)

    def _mind_parts(self, w, dim, robust=3):
        """Intermediate quantities of the descriptor of `w` (after
        pre-smoothing), as computed by `spatial.mind`:
        differences d, patch distances D, variance V, features m and the
        index of the smallest distance."""
        x = w
        if self.presmooth:
            x = spatial.smooth(x, fwhm=[self.presmooth] * dim, dim=dim,
                               bound=self.bound)
        d = self._diffs(x, dim)
        D = spatial.smooth(d.square(), fwhm=[self.fwhm] * dim, dim=dim,
                           bound=self.bound)
        V = D[:2 * dim].mean(0)
        if robust:
            meanvar = V.mean(list(range(-dim, 0)), keepdim=True)
            V = torch.min(torch.max(V, 10 ** (-robust) * meanvar),
                          10 ** robust * meanvar)
        Dmin, imin = D.min(0)
        m = torch.exp(-(D - Dmin) / V)                  # max-normalized
        return d, D, V, m, Dmin, imin

    def _abs_jacobian(self, u, parts, dim):
        """Apply |J| (linear in u): |A| 2 G[|d| |Delta| S u], with
        |A z|_n <= (m_n / V) (z_n + z_min + q_n mean_{first ring}(z))."""
        d, D, V, m, Dmin, imin = parts
        if self.presmooth:
            u = spatial.smooth(u, fwhm=[self.presmooth] * dim, dim=dim,
                               bound=self.bound)
        z = self._diffs(u, dim, absolute=True) * d.abs()
        z = 2 * spatial.smooth(z, fwhm=[self.fwhm] * dim, dim=dim,
                               bound=self.bound)
        q = (D - Dmin) / V
        zmin = z.gather(0, imin[None])
        zring = z[:2 * dim].mean(0, keepdim=True)
        return (m / V) * (z + zmin + q * zring)

    def majorizer(self, w, lam, dim, mask=None):
        """Diagonal majorizer |J|^T L |J| 1 of the Gauss-Newton Hessian

        Parameters
        ----------
        w : (C, *spatial) tensor
            Warped moving image
        lam : (K*C, *spatial|1) tensor
            Diagonal Hessian of the base loss wrt the features
        mask : (1|C, *spatial) tensor, optional

        Returns
        -------
        h : (C, *spatial) tensor
        """
        with torch.no_grad():
            parts = self._mind_parts(w.detach(), dim)
        K = parts[0].shape[0]
        lam = lam.clamp_min(0)
        if lam.shape[0] == 1:   # same weight for all features
            lam = lam.expand([K * w.shape[0], *lam.shape[1:]])
        lam = lam.reshape([K, -1, *lam.shape[1:]])
        with torch.enable_grad():
            u = torch.ones_like(w).requires_grad_()
            z = self._abs_jacobian(u, parts, dim)
            y = lam * z.detach()
            if mask is not None:
                y = y * mask.to(y)
            h, = torch.autograd.grad(z, u, y)
        return h

    def fixed_features(self, fixed, dim=None):
        """Features of the fixed image (computed once and cached)"""
        key = (id(fixed), getattr(fixed, '_version', None), tuple(fixed.shape),
               fixed.dtype, fixed.device, dim)
        if self._fixed_cache is None or self._fixed_cache[0] != key:
            with torch.no_grad():
                feat = self.features(fixed.detach(), dim)
            self._fixed_cache = (key, feat)
        return self._fixed_cache[1]

    def set_level(self, level):
        """Adapt the voxel-sized parameters to a pyramid level
        (0 = finest, each level halves the resolution): the pre-smoothing
        is kept constant in mm. (The descriptor itself compares
        neighbouring voxels, so it cannot be finer than a voxel.)"""
        if self.presmooth_finest:
            self.presmooth = self.presmooth_finest / 2 ** level
        self._fixed_cache = None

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

    def dilate_mask(self, mask, dim):
        """Voxels whose intensity influences features inside `mask`."""
        r = self.support()
        pool = getattr(torch.nn.functional, f'max_pool{dim}d')
        shape = mask.shape
        m = mask.reshape([-1, 1, *shape[-dim:]]).to(torch.float32)
        m = pool(m, 2 * r + 1, stride=1, padding=r)
        return m.reshape(shape)

    def __deepcopy__(self, memo):
        # do not copy the cached features (they are tied to a tensor id)
        import copy
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, None if k in ('_fixed_cache', '_lag_grad')
                    else copy.deepcopy(v, memo))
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

    def _lagged(self, moving, fixed, hess, **kwargs):
        """Derivatives wrt the features of the warped image (lagged)"""
        dim = kwargs.pop('dim', None) or self.dim or (fixed.dim() - 1)
        kwargs['mask'] = self.erode_mask(kwargs.get('mask', None), dim)
        ff = self.fixed_features(fixed, dim)
        with torch.no_grad():
            fm = self.features(moving, dim)
        # kept to compute the feature gradients when they are requested
        self._lag_grad = (moving.detach(), dim)
        if hess:
            ll, g, h = self.base.loss_grad_hess(fm, ff, dim=dim, **kwargs)
            # diagonal part of the Hessian wrt the features
            h = h[:fm.shape[0]]
            if self.hessian_scale != 1:
                h = h * self.hessian_scale
            return ll, g, h
        return self.base.loss_grad(fm, ff, dim=dim, **kwargs)

    def feature_jvp(self, x, tangents, dim=None):
        """Directional derivatives of the features of `x`.

        Parameters
        ----------
        x : (C, *spatial) tensor
            Image (e.g., warped moving image)
        tangents : (C, *spatial, N) tensor
            Directions (e.g., spatial gradients of the image)

        Returns
        -------
        df : (C*K, *spatial, N) tensor
            J_MIND(x) applied to each direction
        """
        dim = dim or self.dim or (x.dim() - 1)
        # JVPs by the double-backward trick (the descriptor uses `out=`
        # operations, which forward-mode AD does not support): the VJP
        # u -> J'u is linear in u, and the gradient of <J'u, t> wrt u
        # is J t.
        n = tangents.shape[-1]
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            fm = self.features(x, dim)
            u = torch.zeros_like(fm, requires_grad=True)
            ju, = torch.autograd.grad(fm, x, u, create_graph=True)
            out = []
            for d in range(n):
                df, = torch.autograd.grad(ju, u, tangents[..., d].to(x),
                                          retain_graph=d < n - 1)
                out.append(df)
        return torch.stack(out, -1)

    def gradient_image(self, moving):
        """Image whose spatial gradients the registration chains with
        the derivatives returned by the last call to `loss_grad` or
        `loss_grad_hess`.

        Parameters
        ----------
        moving : Image
            Moving image

        Returns
        -------
        moving : Image
            `moving` itself, or (if `lagged`) a proxy whose `pull_grad`
            returns the gradients of the features of the warped image,
            expressed in moving voxels.
        """
        if not self.lagged:
            return moving
        if self._lag_grad is None:
            raise RuntimeError('lagged MIND: no features were computed')
        return _LaggedGradients(moving, self, *self._lag_grad)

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
            (if `lagged`: (K*C, *spatial), wrt its features)
        """
        if self.lagged:
            return self._lagged(moving, fixed, False, **kwargs)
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
            Diagonal Gauss-Newton Hessian (majorizer or estimate,
            see `hessian`)
            (if `lagged`: g and h are (K*C, *spatial), wrt the features)
        """
        if self.lagged:
            return self._lagged(moving, fixed, True, **kwargs)
        dim = kwargs.pop('dim', None) or self.dim or (fixed.dim() - 1)
        mask = self.erode_mask(kwargs.get('mask', None), dim)
        kwargs['mask'] = mask
        ff = self.fixed_features(fixed, dim)
        with torch.enable_grad():
            w = moving.detach().requires_grad_()
            fm = self.features(w, dim)
            ll, g, h = self.base.loss_grad_hess(fm.detach(), ff, dim=dim,
                                                **kwargs)
            probes = self.hessian in ('probes', 'mix')
            g, = torch.autograd.grad(fm, w, g, retain_graph=probes)
            # diagonal part of the Hessian wrt the features
            h = h[:fm.shape[0]]
            if self.hessian in ('majorizer', 'mix'):
                hmaj = self.majorizer(w, h, dim, mask)
            if probes:
                sqh = h.clamp_min(0).sqrt()
                if mask is not None:
                    sqh = sqh * mask.to(sqh)
                gen = torch.Generator(device=fm.device).manual_seed(self.seed)
                hw = torch.zeros_like(w)
                for p in range(self.probes):
                    r = torch.randint(0, 2, fm.shape, generator=gen,
                                      device=fm.device).to(fm.dtype)
                    r = r.mul_(2).sub_(1)
                    u, = torch.autograd.grad(fm, w, sqh * r,
                                             retain_graph=p < self.probes - 1)
                    hw.addcmul_(u, u)
                hw /= self.probes
                if self.probe_smooth:
                    hw = spatial.smooth(hw, fwhm=[self.probe_smooth] * dim,
                                        dim=dim, bound=self.bound)
                    if mask is not None:
                        hw = hw * (self.dilate_mask(mask, dim) > 0)
            if self.hessian == 'majorizer':
                hw = hmaj
            elif self.hessian == 'mix':
                a = self.hessian_weight
                # geometric mix; where the estimate is zero (e.g., masked
                # out), the majorizer is zero as well
                tiny = torch.finfo(hw.dtype).tiny
                hw = hw.clamp_min(tiny).log().mul_(1 - a)
                hw = hw.add_(hmaj.clamp_min(tiny).log(), alpha=a).exp_()
                hw = hw * (hmaj > 0)
        if self.hessian_scale != 1:
            hw = hw * self.hessian_scale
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


class _LaggedGradients:
    """Proxy of the moving image whose spatial gradients are those of
    the features of the warped image (see `MINDLoss.gradient_image`).

    The registration samples the gradients of the moving image at the
    warp `psi` (fixed lattice -> moving voxels), grad_y mu(psi(x)): the
    derivative of the warped image w = mu o psi when the moving image is
    translated in moving voxels. If the features F = MIND(w) move with
    the transform, their derivative under the same translation is
    J_MIND(w) grad_y mu(psi(x)), which this proxy returns. It is the
    exact derivative of the features under a translation (MIND commutes
    with translations); the approximation (lag) is to use it for
    displacements that vary across the support of the descriptor.
    """

    def __init__(self, image, loss, warped, dim):
        self._image = image
        self._loss = loss
        self._warped = warped   # (C, *fixed)
        self._dim = dim

    def __getattr__(self, key):
        return getattr(self._image, key)

    def pull_grad(self, grid, rotate=False):
        mugrad = self._image.pull_grad(grid, rotate=rotate)  # (C, *fixed, D)
        if tuple(mugrad.shape[:-1]) != tuple(self._warped.shape):
            raise NotImplementedError(
                'lagged MIND: the warp must be sampled on the fixed lattice')
        return self._loss.feature_jvp(self._warped, mugrad, self._dim)
