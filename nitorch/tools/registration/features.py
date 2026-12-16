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
        """Features of an image

        Parameters
        ----------
        x : (C, *spatial) tensor

        Returns
        -------
        f : (K*C, *spatial) tensor
        """
        dim = dim or (x.dim() - 1)
        fwhm = self.smoothing
        if fwhm:
            x = spatial.smooth(x, fwhm=[fwhm] * dim, dim=dim,
                               bound=self.bound)
        f = spatial.mind(x, dim=dim, radius=self.radius, fwhm=self.fwhm,
                         bound=self.bound)                 # (C, *spatial, K)
        f = utils.movedim(f, -1, 0)                        # (K, C, *spatial)
        return f.reshape([-1, *x.shape[-dim:]])

    def jvp(self, x, tangents, dim=None):
        """Directional derivatives of the features of `x`.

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
        # JVPs by the double-backward trick (the descriptor uses `out=`
        # operations, which forward-mode AD does not support): the VJP
        # u -> J'u is linear in u, and the gradient of <J'u, t> wrt u
        # is J t.
        n = tangents.shape[-1]
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            f = self(x, dim)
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
