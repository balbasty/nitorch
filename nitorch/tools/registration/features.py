"""Image features recomputed after warping (e.g., MIND).

A feature image (`objects.FeatureImage`) holds an intensity image and a
feature extractor. When it is warped, the intensities are warped and the
features are computed on the warped image, in the space of the fixed
image: directional features (such as MIND) are then always expressed in
the frame of the fixed image, whatever the voxel axes of the moving
image and the transform (including local rotations), and do not need to
be rotation invariant or reoriented.

The features are not differentiated through: they are treated as a
multi-channel image that moves with the transform ("lagged" features).
Their spatial gradients are the response of the extractor to the
spatial gradients of the (interpolated) intensities,
J_F(w) grad mu(psi(x)), i.e., the exact derivatives of the features
under a translation (if the extractor commutes with translations, as
MIND does). Any loss can then compare the features, with its own
derivatives, and its Gauss-Newton Hessian is the usual one (outer
products of the feature gradients). The approximation is to neglect how
the features change when the displacement varies within their support.
"""
import itertools
import math
import torch
from nitorch import spatial
from nitorch.core import utils

__all__ = ['MINDFeatures']


class MINDFeatures:
    """MIND features (Heinrich et al., 2012) of an intensity image.

    For each channel, the descriptor has one feature per offset of the
    search region (6 for the six-neighbourhood).
    """

    def __init__(self, fwhm=1., radius=0, presmooth=1.5, bound='dct2',
                 scale=1.):
        """
        Parameters
        ----------
        fwhm : float, default=1
            Patch size of the descriptor (FWHM of Gaussian weights, voxels)
        radius : int, default=0
            Search region (0 = six-neighbourhood,
            r > 0 = dense (2r+1)^D - 1 neighbours)
        presmooth : float, default=1.5
            FWHM (in voxels, at `scale` = 1) of a Gaussian smoothing applied
            before computing the descriptor. MIND is normalized by the
            local noise variance, so that, without it, the change of noise
            texture caused by interpolating the moving image (which
            depends on the sub-voxel shift) dominates the comparison.
        bound : str, default='dct2'
            Boundary condition used to compute the descriptor
        scale : float, default=1
            Voxel size of the image, relative to the image on which
            `presmooth` is defined (e.g., 2**level in a pyramid): the
            pre-smoothing is kept constant in mm.
        """
        self.fwhm = float(fwhm)
        self.radius = int(radius)
        self.presmooth = float(presmooth)
        self.bound = bound
        self.scale = float(scale)

    def __repr__(self):
        return (f'MINDFeatures(fwhm={self.fwhm}, radius={self.radius}, '
                f'presmooth={self.presmooth}, scale={self.scale})')

    @property
    def smoothing(self):
        """Pre-smoothing FWHM, in voxels of the image"""
        return self.presmooth / self.scale if self.presmooth else 0.

    def nb_features(self, dim=3):
        """Number of features per channel"""
        if self.radius > 0:
            return (2 * self.radius + 1) ** dim - 1
        return 2 * dim

    def __call__(self, x, dim=None):
        """Features of an image (same as `spatial.mind` after the
        pre-smoothing, with `robust=3, norm='max'`)

        Parameters
        ----------
        x : (C, *spatial) tensor

        Returns
        -------
        f : (K*C, *spatial) tensor
        """
        dim = dim or (x.dim() - 1)
        parts = self._forward(x, dim)
        return parts['F'].reshape([-1, *x.shape[-dim:]])

    def _forward(self, x, dim):
        """Intermediate quantities of the descriptor of `x`.
        The last ones are cached (for the JVP that follows a pull)."""
        cache = getattr(self, '_cache', None)
        if (cache is not None and cache['x'] is x
                and cache['version'] == x._version and cache['dim'] == dim):
            return cache
        x0 = x
        x = x.detach()
        if self.smoothing:
            x = self._smooth(x, self.smoothing, dim)
        sdims = list(range(-dim, 0))
        delta = self._stencils(x, dim)                     # (K, C, *spatial)
        D = self._smooth(delta.square(), self.fwhm, dim)
        var = D[:2 * dim].mean(0)                          # (C, *spatial)
        meanvar = var.mean(sdims, keepdim=True)
        lo, hi = 10 ** (-self.ROBUST) * meanvar, 10 ** self.ROBUST * meanvar
        varc = torch.min(torch.max(var, lo), hi)
        E = torch.exp(-D / varc)
        M, idx = E.max(0)                                  # (C, *spatial)
        F = E / M
        self._cache = dict(x=x0, version=x0._version, dim=dim, delta=delta,
                           D=D, var=var, lo=lo, hi=hi, varc=varc, E=E, M=M,
                           idx=idx, F=F)
        return self._cache

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        new.__dict__.update({k: v for k, v in self.__dict__.items()
                             if k != '_cache'})
        return new

    def _smooth(self, x, fwhm, dim):
        """Gaussian smoothing of the last `dim` dimensions, one volume
        at a time (`spatial.smooth` is several times slower per volume
        on batches, on CPU)."""
        shape = x.shape
        flat = x.reshape([-1, *shape[-dim:]])
        out = torch.stack([spatial.smooth(v, fwhm=[fwhm] * dim, dim=dim,
                                          bound=self.bound) for v in flat])
        return out.reshape(shape)

    # ------------------------------------------------------------------
    #   Analytic JVP (mirrors `spatial.mind`, with `robust=3, norm='max'`)
    # ------------------------------------------------------------------

    ROBUST = 3

    def _stencils(self, x, dim):
        """Differences of `spatial.mind` (same order and boundary
        conditions): first-ring forward/backward differences, then
        (if radius > 0) x - x(. + n) for the other offsets of the cube.
        Any leading batch dimensions are kept."""
        out = []
        for d in range(-dim, 0):
            for side in 'fb':
                out.append(spatial.diff1d(x, dim=d, side=side,
                                          bound=self.bound))
        if self.radius > 0:
            for index in itertools.product(*[range(-self.radius,
                                                   self.radius + 1)] * dim):
                if sum(map(abs, index)) <= 1:
                    continue
                out.append(x - utils.roll(x, index, range(-dim, 0),
                                          bound=self.bound))
        return torch.stack(out, -dim - 2)          # (..., K, C, *spatial)

    def jvp(self, x, tangents, dim=None):
        """Directional derivatives of the features of `x`.

        Computed analytically (a few stencils and blurs per direction,
        no autograd graph).

        Parameters
        ----------
        x : (C, *spatial) tensor
            Image (e.g., warped moving image)
        tangents : (C, *spatial, N) tensor
            Directions (e.g., spatial gradients of the image)

        Returns
        -------
        df : (K*C, *spatial, N) tensor
            J_F(x) applied to each direction
        """
        dim = dim or (x.dim() - 1)
        sdims = list(range(-dim, 0))
        p = self._forward(x, dim)
        delta, D, var, lo, hi, varc, E, M, idx = [
            p[k] for k in ('delta', 'D', 'var', 'lo', 'hi', 'varc', 'E', 'M',
                           'idx')]
        t = utils.movedim(tangents.to(delta), -1, 0)      # (N, C, *spatial)
        if self.smoothing:
            t = self._smooth(t, self.smoothing, dim)
        nring = 2 * dim

        # tangent pass (all directions at once)
        ddelta = self._stencils(t, dim)                    # (N, K, C, *spatial)
        dD = self._smooth(2 * delta * ddelta, self.fwhm, dim)
        dvar = dD[:, :nring].mean(1)                       # (N, C, *spatial)
        # clamped voxels follow the (global) thresholds
        dmean = dvar.mean(sdims, keepdim=True)
        dvarc = torch.where(var < lo, 10 ** (-self.ROBUST) * dmean,
                            torch.where(var > hi, 10 ** self.ROBUST * dmean,
                                        dvar))
        dE = E * (D * (dvarc / varc).unsqueeze(1) - dD) / varc
        dM = dE.gather(1, idx[None, None].expand(len(t), 1, *idx.shape))
        dF = (dE - E * (dM / M)) / M                       # (N, K, C, *spatial)
        dF = dF.reshape([len(t), -1, *t.shape[-dim:]])     # (N, K*C, *spatial)
        return utils.movedim(dF, 0, -1)

    def reference(self, x, dim=None):
        """Features computed with `spatial.mind` (differentiable; tests)"""
        dim = dim or (x.dim() - 1)
        if self.smoothing:
            x = spatial.smooth(x, fwhm=[self.smoothing] * dim, dim=dim,
                               bound=self.bound)
        f = spatial.mind(x, dim=dim, radius=self.radius, fwhm=self.fwhm,
                         bound=self.bound, robust=self.ROBUST)
        f = utils.movedim(f, -1, 0)                        # (K, C, *spatial)
        return f.reshape([-1, *x.shape[-dim:]])

    def jvp_autograd(self, x, tangents, dim=None):
        """Same as `jvp`, by automatic differentiation of `reference`
        (slower; tests)."""
        dim = dim or (x.dim() - 1)
        # JVPs by the double-backward trick (the descriptor uses `out=`
        # operations, which forward-mode AD does not support): the VJP
        # u -> J'u is linear in u, and the gradient of <J'u, t> wrt u
        # is J t.
        n = tangents.shape[-1]
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            f = self.reference(x, dim)
            u = torch.zeros_like(f, requires_grad=True)
            ju, = torch.autograd.grad(f, x, u, create_graph=True)
            out = []
            for d in range(n):
                df, = torch.autograd.grad(ju, u, tangents[..., d].to(x),
                                          retain_graph=d < n - 1)
                out.append(df)
        return torch.stack(out, -1)

    def support(self):
        """Half-width (in voxels) of the neighbourhood that a feature
        depends on: pre-smoothing + patch + search region."""
        halfwidth = lambda fwhm: math.ceil(1.5 * fwhm / 2.355) if fwhm else 0
        return (halfwidth(self.smoothing) + halfwidth(self.fwhm)
                + max(1, self.radius))

    def erode_mask(self, mask, dim):
        """Remove voxels whose features depend on masked-out voxels
        (e.g., out of the field of view of the warped moving image,
        which is zero-filled). The outside of the image is not masked
        out (the boundary condition is used there)."""
        if mask is None:
            return None
        r = self.support()
        if r <= 0:
            return mask
        pool = getattr(torch.nn.functional, f'max_pool{dim}d')
        shape = mask.shape
        dtype = mask.dtype if mask.dtype.is_floating_point else torch.float32
        m = mask.reshape([-1, 1, *shape[-dim:]]).to(dtype)
        m = torch.nn.functional.pad(1 - m, [r] * (2 * dim), value=0.)
        m = 1 - pool(m, 2 * r + 1, stride=1)
        return m.reshape(shape).to(mask.dtype) * (mask > 0)
