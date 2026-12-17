"""Object-oriented representation of images, losses, transforms, etc."""
from nitorch import spatial, io
from nitorch.core import py, utils, linalg
import torch
from . import losses, utils as regutils
import copy
import functools
import math


class BaseSimilarity:

    def copy(self):
        return copy.copy(self)

    def deepcopy(self):
        return copy.deepcopy(self)


class Similarity(BaseSimilarity):
    """
    Similarity measure between two images

    A similarity term between a fixed and moving image is instantiated
    by e.g. `sim = Similarity(NCC(), mov, fix)`, where `mov` and `fix`
    are pre-instantiated `Image` objects.

    A Similarity instance can be multiplied or divided by a scalar number,
    with the effect of modulating its weight (one by default) in the loss.
    E.g., `loss = 10 * sim`.

    The `reverse()` method generates a function that expects `moving` to
    be warped to `fixed` using the inverse transform. The `symmetrize()`
    method generates a symmetric similarity that contains both the
    forward and reverse similarities.

    Multiple similarity terms can be combined by addition, e.g.
    `loss = 10 * sim1 + 0.5 * sim2`
    """

    def __init__(self, loss, moving, fixed, factor=1, backward=False,
                 jitter=None):
        """

        Parameters
        ----------
        loss : OptimizationLoss (or its name)
            Similarity loss to minimize.
        moving, fixed : Image
            Fixed and moving images.
        factor : float, default=1
            Weight of the loss
        backward : bool, default=False
            If True, apply the backward transform instead of the forward.
        jitter : {'none', 'auto', 'random', 'half'} or (str, float), optional
            Evaluate the loss at points jittered off the lattice of the
            fixed image (see `Image.jittered`), with an amplitude of
            0.5 voxel unless specified. 'auto': 'half' for images of
            spatial features (`image.spatial`, e.g., MIND), none
            otherwise. Default: none.
        """
        self.moving = moving
        self.fixed = fixed
        self.loss = losses.make_loss(loss, self.moving.dim)
        self.factor = factor
        self.backward = backward
        self.jitter = jitter

    def resolved_jitter(self):
        """Jitter mode actually used: None, 'random' or 'half'
        (or a (mode, amplitude) tuple), see `jitter`."""
        jitter = self.jitter
        mode = jitter[0] if isinstance(jitter, (list, tuple)) else jitter
        if mode in (None, False, 'none'):
            return None
        if mode == 'auto':
            # Images of features that compare neighbouring voxels (e.g.,
            # MIND): half-voxel shift. On a coinciding lattice, the
            # identity is a kink of the objective, where registration
            # used to stall. Otherwise, none: random jitter did not
            # help (it often hurt) mutual information on phantoms.
            spatial_images = (getattr(self.fixed, 'spatial', False) or
                              getattr(self.moving, 'spatial', False))
            if not spatial_images:
                return None
            mode = 'half'
            if isinstance(jitter, (list, tuple)):
                return (mode, *jitter[1:])
            return mode
        if mode not in ('random', 'half'):
            raise ValueError(f'Unknown jitter mode: {mode}')
        return jitter

    def images(self):
        yield self.moving
        yield self.fixed

    def losses(self):
        yield self.loss

    def reverse(self):
        """
        Return the reverse similarity, where `fixed` is warped to `moving`
        """
        return type(self)(copy.deepcopy(self.loss),
                          self.fixed, self.moving, self.factor,
                          not self.backward, self.jitter)

    def symmetrize(self):
        """
        Return a symmetric loss, that includes both the forward and
        reverse losses.
        """
        return SumSimilarity([self, self.reverse()]) * 0.5

    def __len__(self):
        return 1

    def __iter__(self):
        yield self

    def __getitem__(self, item):
        if item > 0:
            raise IndexError
        return self

    def __mul__(self, factor: float):
        obj = self.copy()
        obj.factor = factor * obj.factor
        return obj

    def __rmul__(self, factor: float):
        obj = self.copy()
        obj.factor = obj.factor * factor
        return obj

    def __imul__(self, factor: float):
        self.factor *= factor
        return self

    def __truediv__(self, factor: float):
        obj = self.copy()
        obj.factor = obj.factor / factor
        return obj

    def __itruediv__(self, factor: float):
        self.factor /= factor
        return self

    def __add__(self, other: BaseSimilarity):
        if isinstance(other, (int, float)) and other == 0:
            return self
        if isinstance(other, SumSimilarity):
            return SumSimilarity([self, *other])
        elif isinstance(other, BaseSimilarity):
            return SumSimilarity([self, other])
        raise TypeError(f'Cannot add a {type(self)} and a {type(other)}')

    def __radd__(self, other: BaseSimilarity):
        if isinstance(other, (int, float)) and other == 0:
            return self
        if isinstance(other, SumSimilarity):
            return SumSimilarity([*other, self])
        elif isinstance(other, BaseSimilarity):
            return SumSimilarity([other, self])
        raise TypeError(f'Cannot add a {type(other)} and a {type(self)}')

    def _prm_as_str(self):
        s = []
        if self.backward:
            s += ['backward=True']
        p = getattr(self.loss, 'patch', None)
        if p is not None:
            s += [f'patch={p}']
        s += [f'moving={self.moving}', f'fixed={self.fixed}']
        return s

    def __repr__(self):
        s = ', '.join(self._prm_as_str())
        s = f'{type(self.loss).__name__}({s})'
        if self.factor != 1:
            s = f'{self.factor:.1g} * {s}'
        return s

    __str_ = __repr__


class SumSimilarity(BaseSimilarity):
    """A sum of Similarity losses"""

    def __init__(self, similarities):
        """
        Parameters
        ----------
        similarities : sequence[Similarity]
        """
        def flatten_losses(similarities):
            if isinstance(similarities, Similarity):
                return [similarities]
            flat_similarities = []
            for similarity in similarities:
                flat_similarities += flatten_losses(similarity)
            return flat_similarities
        self.similarities = flatten_losses(similarities)

    @classmethod
    def sum(cls, losses):
        obj = SumSimilarity(losses)
        if len(obj) == 1:
            return obj[0]
        return obj

    def images(self):
        for loss in self.similarities:
            for image in loss.images():
                yield image

    def losses(self):
        for similarity in self.similarities:
            for loss in similarity.losses():
                yield loss

    def __len__(self):
        return len(self.similarities)

    def __iter__(self):
        for loss in self.similarities:
            yield loss

    def __getitem__(self, item):
        return self.similarities[item]

    def __setitem__(self, item, value):
        self.similarities[item] = value

    def reverse(self):
        return SumSimilarity([loss.reverse() for loss in self])

    def symmetrize(self):
        return SumSimilarity([*self, *self.reverse()]) * 0.5

    def __mul__(self, factor):
        return SumSimilarity([factor * loss for loss in self])

    def __rmul__(self, factor):
        return SumSimilarity([loss * factor for loss in self])

    def __imul__(self, factor):
        for loss in self:
            loss *= factor
        return self

    def __truediv__(self, factor):
        return SumSimilarity([loss / factor for loss in self])

    def __itruediv__(self, factor):
        for loss in self:
            loss /= factor
        return self

    def __add__(self, other):
        if isinstance(other, (int, float)) and other == 0:
            return self
        if isinstance(other, SumSimilarity):
            return SumSimilarity([*self, *other])
        elif isinstance(other, BaseSimilarity):
            return SumSimilarity([*self, other])
        raise TypeError(f'Cannot add a {type(self)} and a {type(other)}')

    def __radd__(self, other):
        if isinstance(other, (int, float)) and other == 0:
            return self
        if isinstance(other, SumSimilarity):
            return SumSimilarity([*other, *self])
        elif isinstance(other, BaseSimilarity):
            return SumSimilarity([other, *self])
        raise TypeError(f'Cannot add a {type(other)} and a {type(self)}')

    def __iadd__(self, other):
        if isinstance(other, (int, float)) and other == 0:
            return self
        if isinstance(other, SumSimilarity):
            self.similarities += other.losses
        elif isinstance(other, BaseSimilarity):
            self.similarities.append(other)
        else:
            raise TypeError(f'Cannot add a {type(self)} and a {type(other)}')
        return self

    def __repr__(self):
        s = ' + '.join([repr(loss) for loss in self])
        return f'[{s}]'

    __str_ = __repr__


class Space:
    """An oriented lattice (shape and affine)"""
    def __init__(self, shape, affine=None, voxel_size=None):
        if affine is None:
            affine = spatial.affine_default(shape, voxel_size)
        self.shape = shape
        self.affine = affine

    def __repr__(self):
        vx = spatial.voxel_size(self.affine).tolist()
        return f'{type(self).__name__}(shape={self.shape}, vx={vx})'


class MeanSpace(Space):
    """Compute a mean space from a bunch of affine + shape"""
    def __init__(self, images, voxel_size=None, vx_unit='mm', pad=0, pad_unit='%'):
        mat, shape = spatial.mean_space(
            [image.affine for image in images],
            [image.shape for image in images],
            voxel_size=voxel_size, vx_unit=vx_unit,
            pad=pad, pad_unit=pad_unit)
        super().__init__(shape, mat)


class SpatialTensor:
    """Base class for tensors with an orientation"""

    def __init__(self, dat, affine=None, **backend):
        """
        Parameters
        ----------
        dat : (C, *spatial) tensor or MappedArray or SpatialTensor
            Image data
        affine : (D+1, D+1) tensor, optional
            Orientation matrix.
        dtype : torch.dtype, optional
        device : torch.device, optional
        """
        if isinstance(dat, io.MappedArray):
            if affine is None:
                affine = dat.affine
            dat = dat.fdata(rand=True, **backend)
        if isinstance(dat, SpatialTensor):
            if affine is None:
                affine = dat.affine
            dat = dat.dat
        self.dim = dat.dim() - 1
        self.dat = dat.to(**backend)
        if affine is None:
            affine = spatial.affine_default(self.shape, **utils.backend(dat))
        self.affine = affine.to(self.dat.device)

    def to(self, *args, **kwargs):
        return copy.copy(self).to_(*args, **kwargs)

    def to_(self, *args, **kwargs):
        self.dat = self.dat.to(*args, **kwargs)
        self.affine = self.affine.to(*args, **kwargs)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        return self.to('cpu')

    def cuda_(self):
        return self.to_('cuda')

    def cpu_(self):
        return self.to_('cpu')

    voxel_size = property(lambda self: spatial.voxel_size(self.affine))
    shape = property(lambda self: self.dat.shape[-self.dim:])
    ndim = property(lambda self: len(self.shape))
    dtype = property(lambda self: self.dat.dtype)
    device = property(lambda self: self.dat.device)

    @property
    def _float_dtype(self):
        """Floating point dtype to use for computations on this image"""
        dtype = self.dtype
        return dtype if dtype.is_floating_point else torch.get_default_dtype()

    def _prm_as_str(self):
        s = [f'shape={list(self.shape)}']
        v = [f'{vx:.2g}' for vx in self.voxel_size.tolist()]
        v = ', '.join(v)
        s += [f'voxel_size=[{v}]']
        if self.dtype != torch.float32:
            s += [f'dtype={str(self.dtype).split(".")[-1]}']
        if self.device.type != 'cpu':
            s += [f'device={self.device.type}']
        return s

    def __repr__(self):
        s = ', '.join(self._prm_as_str())
        s = f'{self.__class__.__name__}({s})'
        return s

    __str__ = __repr__


class Image(SpatialTensor):
    """Data + Metadata (affine, boundary) of an Image"""
    def __init__(self, dat, affine=None, mask=None,
                 bound='dct2', extrapolate=False, preview=None):
        """
        Parameters
        ----------
        dat : (C, *spatial) tensor or MappedArray or SpatialTensor
            Image data
        affine : tensor, optional
            Orientation matrix
        mask : (C|1, *spatial) tensor, optional
            Mask of valid voxels
        bound : str, default='dct2'
            Boundary conditions for interpolation
        extrapolate : bool, default=True
            Whether to extrapolate out-of-bound data
        preview : (C|1, *spatial) tensor, optional
            Image used when plotting
        """
        super().__init__(dat, affine)
        self.bound = bound
        self.extrapolate = extrapolate
        if mask is not None:
            while mask.dim() < self.dim + 1:
                mask = mask[None]
        self.mask = mask
        if self.masked and mask.shape[-self.dim:] != self.shape:
            raise ValueError('Wrong shape for mask')
        if preview is not None:
            while preview.dim() < self.dim + 1:
                preview = preview[None]
        self._preview = preview
        if self.previewed and preview.shape[-self.dim:] != self.shape:
            raise ValueError('Wrong shape for preview')

    masked = property(lambda self: self.mask is not None)
    previewed = property(lambda self: self._preview is not None)
    #: Sub-voxel offsets of the sampled points (see `jittered`)
    offsets = None
    #: Image before jittering (see `jittered`)
    unjittered = None
    preview = property(lambda self: self._preview if self.previewed else self.dat)

    @preview.setter
    def preview(self, x):
        self._preview = x

    def pull(self, grid, dat=True, mask=False, preview=False):
        """Sample the image at dense coordinates.

        Parameters
        ----------
        grid : (*spatial, dim) tensor or None
            Dense transformation field.
        dat : bool, default=True
            Return warped image
        mask : bool, default=False
            Return warped mask
        preview : bool, default=False
            Return warped preview image

        Returns
        -------
        warped, if `dat` : (C, *spatial) tensor
        warped_mask, if `mask` : (C|1, *spatial) tensor
        warpe_previewd, if `preview` : (C|1, *spatial) tensor

        """
        out = []
        # Interpolation must happen in floating point, even if the
        # image is not (e.g., discretized images are integers).
        dtype = self._float_dtype
        if dat or (preview and not self.previewed):
            img = regutils.smart_pull(self.dat.to(dtype), grid,
                                      bound=self.bound,
                                      extrapolate=self.extrapolate)
            if dat:
                out += [img]
        if mask:
            msk = None
            if self.masked:
                msk = self.mask.to(dtype)
                msk = regutils.smart_pull(msk, grid, bound=self.bound,
                                          extrapolate=self.extrapolate)
            out += [msk]
        if preview:
            if self.previewed:
                prv = self.preview.to(dtype)
                prv = regutils.smart_pull(prv, grid, bound=self.bound,
                                          extrapolate=self.extrapolate)
            else:
                prv = img
            out += [prv]
        return tuple(out) if len(out) > 1 else out[0]

    def jittered(self, mode='random', amplitude=0.5, seed=0):
        """Copy of the image sampled at points jittered off its lattice.

        When this image is the fixed image of a registration, the warp is
        evaluated at the jittered points, so that both images are
        interpolated. Otherwise, when both lattices coincide, the
        moving image is sampled exactly at its voxel centres at the
        identity (or any integer shift): linear interpolation makes the
        objective non-differentiable there (its one-sided derivatives can
        have opposite signs, on noisy images), and the moving image is
        less smoothed there than elsewhere (a bias towards these
        positions).

        Parameters
        ----------
        mode : {'random', 'half'}
            'random': independent offsets, uniform in
            [-amplitude, amplitude] in each voxel and direction (the
            kinks of the voxels are not aligned: the objective is smooth).
            'half': the same offset `amplitude` in all voxels and
            directions (a shifted regular lattice, for losses that
            compare neighbouring voxels).
        amplitude : float, default=0.5
            Amplitude of the offsets, in voxels.
        seed : int, default=0
            Seed of the random offsets (fixed, so that the objective is
            the same function across evaluations and stages).

        Returns
        -------
        image : Image
            Image whose `dat`, `mask` are sampled at the jittered points,
            whose `offsets` are these offsets (in voxels; `(D,)` or
            `(*spatial, D)`), whose `preview` is the original data, and
            whose `unjittered` is the original image.
        """
        base = self.unjittered or self
        dim, shape = base.dim, list(base.shape)
        dtype = base._float_dtype
        backend = dict(dtype=dtype, device=base.device)
        if mode == 'half':
            offsets = torch.full([dim], float(amplitude), **backend)
        elif mode == 'random':
            gen = torch.Generator().manual_seed(seed)
            offsets = torch.rand([*shape, dim], generator=gen, dtype=dtype)
            offsets = offsets.mul_(2 * amplitude).sub_(amplitude)
            offsets = offsets.to(base.device)
        else:
            raise ValueError(f'Unknown jitter mode: {mode}')
        grid = spatial.identity_grid(shape, **backend).add_(offsets)
        # sample within the image (its own boundary condition beyond the
        # last voxel centre)
        dat = regutils.smart_pull(base.dat.to(dtype), grid, bound=base.bound,
                                  extrapolate=True)
        mask = None
        if base.masked:
            mask = regutils.smart_pull(base.mask.to(dtype), grid,
                                       bound=base.bound, extrapolate=True)
        new = copy.copy(base)
        new.dat, new.mask = dat, mask
        new._preview = base.preview
        new.offsets, new.unjittered = offsets, base
        return new

    def lattice(self, aff=None):
        """Coordinates of the sampled points (voxel centres, plus their
        jitter if any), optionally mapped through a voxel-to-voxel affine.

        Parameters
        ----------
        aff : (D+1, D+1) tensor, optional

        Returns
        -------
        grid : (*spatial, D) tensor
        """
        if aff is None:
            aff = torch.eye(self.dim + 1, dtype=self._float_dtype,
                            device=self.device)
        grid = spatial.affine_grid(aff, self.shape)
        if self.offsets is not None:
            grid = grid + linalg.matvec(aff[:-1, :-1], self.offsets.to(grid))
        return grid

    def pull_grad(self, grid, rotate=False):
        """Sample the image gradients at dense coordinates.

        Parameters
        ----------
        grid : (*spatial, dim) tensor or None
            Dense transformation field.
        rotate : bool, default=False
            Rotate the gradients using the Jacobian of the transformation.

        Returns
        -------
        grad : (C, *spatial, dim) tensor

        """
        if grid is None:
            return self.grad()
        dat = self.dat.to(self._float_dtype)
        grad = spatial.grid_grad(dat, grid, bound=self.bound,
                                 extrapolate=self.extrapolate)
        if rotate:
            jac = spatial.grid_jacobian(grid)
            jac = jac.transpose(-1, -2)
            grad = linalg.matvec(jac, grad)
        return grad

    def grad(self):
        """Compute the image gradients in each voxel.
        Almost equivalent to `self.pull_grad(identity)`.

        Returns
        -------
        grad : (C, *spatial, dim) tensor

        """
        dat = self.dat.to(self._float_dtype)
        return spatial.diff(dat, dim=list(range(-self.dim, 0)),
                            bound=self.bound)

    def get_center(self):
        """Compute the RAS coordinate of the center of the field of view."""
        ndim = self.ndim
        dtype = self._float_dtype
        backend = dict(dtype=dtype, device=self.device)
        affine = self.affine.to(**backend)
        shape = torch.as_tensor(self.shape, **backend)
        center = affine[:ndim, :ndim].matmul((shape[:, None] - 1)*0.5)
        center += affine[:ndim, -1:]
        return center.squeeze(-1)

    def get_center_of_mass(self, masked=True):
        """Compute the RAS coordinate of the center of mass.

        Intensities (of the preview image, i.e., before MIND features
        or discretization) are made non-negative by subtracting their
        per-channel minimum (within the mask), and each channel is
        normalized to unit mass, so that the result does not depend on
        the intensity offset or scale. Non-finite values are ignored.
        Falls back to the center of the field of view if the image is
        constant.
        """
        ndim = self.ndim
        dat = self.preview
        dtype = dat.dtype if dat.dtype.is_floating_point else torch.float32
        dat = dat.to(dtype).reshape([-1, *self.shape])
        valid = torch.isfinite(dat)
        msk = None
        if masked and self.masked:
            msk = self.mask.to(dat)
            valid = valid & (msk > 0)
        spatial_dims = list(range(1, ndim + 1))
        mn = dat.masked_fill(~valid, float('inf'))
        mn = mn.reshape([len(dat), -1]).min(-1).values
        mn = mn.reshape([-1] + [1] * ndim)
        wgt = (dat - mn).masked_fill(~valid, 0)
        if msk is not None:
            wgt = wgt * msk
        mass = wgt.sum(spatial_dims, keepdim=True)
        ok = (mass > 0) & torch.isfinite(mass)
        if not ok.any():
            return self.get_center()
        wgt = (wgt / mass.masked_fill(~ok, 1)) * ok
        wgt = wgt.sum(0) / ok.sum()
        com = []
        for d in range(ndim):
            others = [i for i in range(ndim) if i != d]
            marginal = wgt.sum(others) if others else wgt
            index = torch.arange(len(marginal), dtype=marginal.dtype,
                                 device=marginal.device)
            com.append((marginal * index).sum())
        com = torch.stack(com)
        affine = self.affine.to(com)
        return affine[:ndim, :ndim].matmul(com) + affine[:ndim, -1]

    def _prm_as_str(self):
        s = []
        if self.bound != 'dct2':
            s += [f'bound={self.bound}']
        if self.extrapolate:
            s += ['extrapolate=True']
        if self.masked:
            s += ['masked=True']
        s = super()._prm_as_str() + s
        return s


class ImageSequence(Image):
    """A list of images that can also be used as an image"""
    def __init__(self, dat, affine=None, dim=None, mask=None,
                 bound='dct2', extrapolate=False, **backend):
        # I don't call super().__init__() on purpose
        if torch.is_tensor(affine):
            affine = [affine] * len(dat)
        elif affine is None:
            affine = []
            for dat1 in dat:
                dim1 = dim or dat1.dim
                if callable(dim1):
                    dim1 = dim1()
                if hasattr(dat1, 'affine'):
                    aff1 = dat1.affine
                else:
                    shape1 = dat1.shape[-dim1:]
                    aff1 = spatial.affine_default(shape1, **utils.backend(dat1))
                affine.append(aff1)
        affine = py.make_list(affine, len(dat))
        mask = py.make_list(mask, len(dat))
        self._dat = []
        for dat1, aff1, mask1 in zip(dat, affine, mask):
            if not isinstance(dat1, Image):
                dat1 = Image(dat1, aff1, mask=mask1,
                             bound=bound, extrapolate=extrapolate)
            self._dat.append(dat1)

    def __len__(self):
        return len(self._dat)

    def __getitem__(self, item):
        if isinstance(item, int):
            return self._dat[item]
        return ImageSequence(self._dat[item])

    def __iter__(self):
        for dat in self._dat:
            yield dat

    dim = property(lambda self: self[0].dim)
    shape = property(lambda self: self[0].shape)
    dat = property(lambda self: self[0].dat)
    affine = property(lambda self: self[0].affine)
    bound = property(lambda self: self[0].bound)
    extrapolate = property(lambda self: self[0].extrapolate)
    voxel_size = property(lambda self: self[0].voxel_size)
    mask = property(lambda self: self[0].mask)
    preview = property(lambda self: self[0].preview)

    def to(self, *args, **kwargs):
        return copy.deepcopy(self).to_(*args, **kwargs)

    def to_(self, *args, **kwargs):
        for dat in self:
            dat.to_(*args, **kwargs)
        return self

    def _prm_as_str(self):
        return [f'nb_images={len(self)}'] + super()._prm_as_str()


# FWHM (in input voxels) of the Gaussian filter of the gaussian pyramid
_GAUSS_PYRAMID_FWHM = math.sqrt(3)


def _gauss_pyramid_kernel_size():
    """Size of the (odd) kernel that `spatial.smooth` uses for the
    gaussian pyramid"""
    from nitorch.core import kernels
    kernel = kernels.smooth('gauss', _GAUSS_PYRAMID_FWHM, basis=1)
    if isinstance(kernel, (list, tuple)):
        kernel = kernel[0]
    return kernel.numel()


class ImagePyramid(ImageSequence):
    """
    Compute a multiscale image pyramid.
    This object can be used as an Image (in which case the highest
    resolution is returned) or as a list of Images.
    """

    def __init__(self, dat, levels=1, affine=None, dim=None,
                 mask=None, preview=None,
                 bound='dct2', extrapolate=False, method='gauss', **backend):
        """

        Parameters
        ----------
        dat : [list of] (..., *shape) tensor or Image
        levels : int or list[int] or range, default=0
            If an int, it is the number of levels.
            If a range or list, they are the indices of levels to compute.
            `0` is the native resolution, `1` is half of it, etc.
        affine : [list of] tensor, optional
        dim : int, optional
        bound : str, default='dct2'
        extrapolate : bool, default=True
        method : {'gauss', 'average', 'median', 'stride'}, default='gauss'
        """
        # I don't call super().__init__() on purpose
        self.method = method

        if isinstance(dat, Image):
            if affine is None:
                affine = dat.affine
            dim = dat.dim
            mask = dat.mask
            preview = getattr(dat, '_preview', None)
            bound = dat.bound
            extrapolate = dat.extrapolate
            dat = dat.dat
        if isinstance(dat, str):
            dat = io.map(dat)
        if isinstance(dat, io.MappedArray):
            if affine is None:
                affine = dat.affine
            dat = dat.fdata(rand=True, **backend)[None]

        if isinstance(levels, int):
            levels = range(levels)
        if isinstance(levels, range):
            levels = list(levels)

        if not isinstance(dat, (list, tuple)):
            dim = dim or dat.dim() - 1
            if not levels:
                raise ValueError('levels required to compute pyramid')
            if isinstance(levels, int):
                levels = range(1, levels+1)
            if affine is None:
                shape = dat.shape[-dim:]
                affine = spatial.affine_default(shape, **utils.backend(dat[0]))
            dat, mask, preview = self._build_pyramid(
                dat, levels, method, dim, bound, mask, preview)
        dat = list(dat)
        if not mask:
            mask = [None] * len(dat)
        if not preview:
            preview = [None] * len(dat)

        if all(isinstance(d, Image) for d in dat):
            self._dat = dat
            return

        dim = dim or (dat[0].dim() - 1)
        if affine is None:
            shape = dat[0].shape[-dim:]
            affine = spatial.affine_default(shape, **utils.backend(dat[0]))
        if not isinstance(affine, (list, tuple)):
            if not levels:
                raise ValueError('levels required to compute affine pyramid')
            shape = dat[0].shape[-dim:]
            affine = self._build_affine_pyramid(affine, shape, levels, method)
        self._dat = [Image(d, aff, mask=m, preview=p,
                           bound=bound, extrapolate=extrapolate)
                     for d, m, p, aff in zip(dat, mask, preview, affine)]

    def _prm_as_str(self):
        s = []
        if self.method[0] != 'g':
            s += [f'method={self.method}']
        return [f'nb_levels={len(self)}'] + super()._prm_as_str() + s

    def _build_pyramid(self, dat, levels, method, dim, bound,
                       mask=None, preview=None):
        levels = list(levels)
        indexed_levels = list(enumerate(levels))
        indexed_levels.sort(key=lambda x: x[1])
        nb_levels = max(levels)
        if mask is not None:
            mask = mask.to(dat.device)
        dats = [dat] * levels.count(0)
        masks = [mask] * levels.count(0)
        previews = [preview] * levels.count(0)
        if mask is not None:
            mask = mask.to(dat.dtype)
        if preview is not None:
            preview = preview.to(dat.dtype)
        for level in range(1, nb_levels+1):
            shape = dat.shape[-dim:]
            kernel_size = [min(2, s) for s in shape]
            if method[0] == 'g':  # gaussian pyramid
                # We assume the original data has a PSF of FWHM 1 input
                # voxel. FWHMs add in quadrature, so smoothing by a FWHM of
                # sqrt(3) input voxels gives a PSF of FWHM sqrt(1 + 3) = 2
                # input voxels == 1 output voxel; after subsampling, the
                # data again has a PSF of FWHM 1 (output) voxel.
                smooth = lambda x: spatial.smooth(x, fwhm=_GAUSS_PYRAMID_FWHM,
                                                  stride=2, dim=dim,
                                                  bound=bound)
            elif method[0] == 'a':  # average window
                smooth = lambda x: spatial.pool(dim, x, kernel_size=kernel_size,
                                                stride=2, reduction='mean')
            elif method[0] == 'm':  # median window
                smooth = lambda x: spatial.pool(dim, x, kernel_size=kernel_size,
                                                stride=2, reduction='median')
            elif method[0] == 's':  # strides
                slicer = [slice(None, None, 2)] * dim
                smooth = lambda x: x[(Ellipsis, *slicer)]
            else:
                raise ValueError(method)
            dat = smooth(dat)
            if mask is not None:
                mask = smooth(mask)
            if preview is not None:
                preview = smooth(preview)
            dats += [dat] * levels.count(level)
            masks += [mask] * levels.count(level)
            previews += [preview] * levels.count(level)
        reordered_dats = [None] * len(levels)
        reordered_masks = [None] * len(levels)
        reordered_previews = [None] * len(levels)
        for (i, level), dat, mask, preview \
                in zip(indexed_levels, dats, masks, previews):
            reordered_dats[i] = dat
            reordered_masks[i] = mask
            reordered_previews[i] = preview
        return reordered_dats, reordered_masks, reordered_previews

    def _build_affine_pyramid(self, affine, shape, levels, method):
        levels = list(levels)
        indexed_levels = list(enumerate(levels))
        indexed_levels.sort(key=lambda x: x[1])
        nb_levels = max(levels)
        affines = [affine] * levels.count(0)
        for level in range(1, nb_levels+1):
            if method[0] == 's':  # stride pyramid
                slicer = (slice(None, None, 2),) * len(shape)
                affine, shape = spatial.affine_sub(affine, shape, slicer)
            else:  # conv pyramid
                if method[0] == 'g':  # gaussian pyramid
                    # same (odd) kernel and 'same' padding as `smooth`
                    padding = 'auto'
                    kernel = _gauss_pyramid_kernel_size()
                else:  # moving window
                    padding = 0
                    kernel = [min(2, s) for s in shape]
                affine, shape = spatial.affine_conv(affine, shape, kernel, 2,
                                                    padding=padding)
            affines += [affine] * levels.count(level)
        reordered_affines = [None] * len(levels)
        for (i, level), affine in zip(indexed_levels, affines):
            reordered_affines[i] = affine
        return reordered_affines


class SpatialTransform:
    pass

    def _prm_as_str(self):
        return []

    def __repr__(self):
        s = ', '.join(self._prm_as_str())
        s = f'{self.__class__.__name__}({s})'
        return s

    def __str__(self):
        return repr(self)


class AffineTransform(SpatialTransform):
    pass


class DenseTransform(SpatialTransform):
    pass


class Displacement(SpatialTensor, DenseTransform):
    """
    Data + Metadata (affine) of a displacement or velocity field (in voxels)
    """

    def __init__(self, dat, affine=None, **backend):
        """
        Parameters
        ----------
        dat : (*spatial, dim) tensor or list[int]
            Pre-allocated displacement field, or its shape.
        affine : tensor, optional
            Orientation matrix
        """
        if isinstance(dat, (list, tuple)):
            shape = dat
            dim = len(shape)
            dat = torch.zeros([*shape, dim], **backend)
        super().__init__(dat, affine)

    @property
    def shape(self):
        return self.dat.shape[-self.dim-1:-1]

    _upkwargs = dict(
        interpolation=3,
        bound='dft',
        anchor='e',
        extrapolate=True,
        type='displacement',
    )

    def downsample_(self, factor=2, **kwargs):
        new_shape = [int(math.ceil(s/factor)) for s in self.shape]
        kwargs.setdefault('shape', new_shape)
        upkwargs = dict(self._upkwargs)
        upkwargs.update(kwargs)
        self.dat, self.affine = spatial.resize_grid(
            self.dat, affine=self.affine, **upkwargs)
        return self

    def downsample(self, factor=2, **kwargs):
        new_shape = [int(math.ceil(s/factor)) for s in self.shape]
        kwargs.setdefault('shape', new_shape)
        upkwargs = dict(self._upkwargs)
        upkwargs.update(kwargs)
        dat, aff = spatial.resize_grid(
            self.dat, affine=self.affine, **upkwargs)
        return type(self)(dat, aff, dim=self.dim)

    def upsample_(self, factor=2, **kwargs):
        new_shape = [int(math.floor(s*factor)) for s in self.shape]
        kwargs.setdefault('shape', new_shape)
        upkwargs = dict(self._upkwargs)
        upkwargs.update(kwargs)
        self.dat, self.affine = spatial.resize_grid(
            self.dat, affine=self.affine, **upkwargs)
        return self

    def upsample(self, factor=2, **kwargs):
        new_shape = [int(math.floor(s*factor)) for s in self.shape]
        kwargs.setdefault('shape', new_shape)
        upkwargs = dict(self._upkwargs)
        upkwargs.update(kwargs)
        dat, aff = spatial.resize_grid(
            self.dat, affine=self.affine, **upkwargs)
        return type(self)(dat, aff, dim=self.dim)


# --- Affine Lie bases ------------------------------------------------
#
# All the affine bases used by the registration are orthonormal for the
# Frobenius inner product <A, B> = trace(A^T B) of homogeneous
# (D+1, D+1) matrices: translations E_{i,D}, rotations
# (E_ij - E_ji)/sqrt(2), zooms E_ii, shears (E_ij + E_ji)/sqrt(2) and the
# similitude scale I_D/sqrt(D) (zero in the homogeneous corner).
# The bases of `LogAffine2d` are the 2D bases embedded in a plane of
# the 3D space, so they are orthonormal too.
#
# Let B_X be the (F_X, (D+1)**2) matrix whose rows are the flattened
# generators of basis X, so that x in X encodes the log-matrix x^T B_X.
# Its orthogonal projection onto span(B_Y) has coordinates
#       y = M x,    with M = B_Y B_X^T    (Gram matrix, [F_Y, F_X]).
# If span(B_X) is contained in span(B_Y), the log-matrix (hence the
# matrix) is kept, and M^T M = I.
# If the model lives in Y but only the parameters of X are optimised,
# a step d is applied as M d, so the chain rule gives the gradient
# M^T g, and <M^T g, d> = <g, M d> holds by construction.

_AFFINE_PREFIXES = {'tr': 'T', 'ro': 'SO', 'ri': 'SE', 'si': 'CSO', 'af': 'Aff+'}


def _affine_group(name):
    """Canonical `spatial.affine_basis` group of an affine basis name.

    Accepts the registration names ('rigid', ...) and their prefixes
    ('rig', ...), as well as the `spatial.affine_basis` groups and aliases.
    """
    group = _AFFINE_PREFIXES.get(str(name)[:2].lower(), None)
    if group is not None:
        return group
    if name in spatial.affine_basis_choices:
        return name
    for group, aliases in spatial.affine_basis_aliases.items():
        if name in aliases:
            return group
    raise ValueError(f'Unknown affine basis: {name}')


def _affine_generators(name, dim=3, plane=None, **backend):
    """Lie generators of an affine basis, as a (F, dim+1, dim+1) tensor.

    If `plane` is not None, these are the generators of the
    (dim-1)-dimensional basis, embedded in the hyperplane orthogonal
    to axis `plane` (as used by `LogAffine2d`).
    """
    group = _affine_group(name)
    if plane is None:
        return spatial.affine_basis(group, dim, **backend)
    basis = spatial.affine_basis(group, dim - 1, **backend)
    axes = [d for d in range(dim) if d != plane] + [dim]
    axes = torch.as_tensor(axes, device=basis.device)
    out = basis.new_zeros([len(basis), dim + 1, dim + 1])
    out[:, axes[:, None], axes[None, :]] = basis
    return out


@functools.lru_cache(maxsize=None)
def _affine_gram_double(src, dst, dim, plane):
    """Gram matrix B_dst B_src^T (CPU, double) and whether dst contains src"""
    bsrc = _affine_generators(src, dim, plane, dtype=torch.double)
    bdst = _affine_generators(dst, dim, plane, dtype=torch.double)
    gram = bdst.reshape([len(bdst), -1]).matmul(bsrc.reshape([len(bsrc), -1]).T)
    # Shared generators give entries that are integers up to rounding
    # (e.g. 2 * (1/sqrt(2))**2): snap them so that they are copied exactly.
    rgram = gram.round()
    gram = torch.where((gram - rgram).abs() < 1e-12, rgram, gram)
    eye = torch.eye(len(bsrc), dtype=torch.double)
    contains = torch.allclose(gram.T.matmul(gram), eye, atol=1e-12, rtol=0)
    return gram, contains


@functools.lru_cache(maxsize=None)
def _affine_gram_cached(src, dst, dim, plane, dtype, device):
    return _affine_gram_double(src, dst, dim, plane)[0].to(dtype=dtype, device=device)


def _affine_gram(src, dst, dim=3, plane=None, dtype=None, device=None):
    """Map from Lie parameters in basis `src` to Lie parameters in basis `dst`.

    Returns the Gram matrix M = B_dst B_src^T, of shape [F_dst, F_src]
    (see the comment above). It is cached and shared: do not modify it.
    """
    src, dst = _affine_group(src), _affine_group(dst)
    plane = None if plane is None else int(plane)
    dtype = dtype or torch.get_default_dtype()
    device = torch.device(device or 'cpu')
    return _affine_gram_cached(src, dst, dim, plane, dtype, device)


def _affine_contains(dst, src, dim=3, plane=None):
    """True if span(basis `dst`) contains span(basis `src`)"""
    plane = None if plane is None else int(plane)
    src, dst = _affine_group(src), _affine_group(dst)
    return _affine_gram_double(src, dst, dim, plane)[1]


def _affine_switch(dat, src, dst, dim=3, plane=None):
    """Map Lie parameters `dat` (..., F_src) from basis `src` to basis `dst`.

    Exact if `dst` contains `src`, orthogonal projection of the
    log-matrix onto `dst` otherwise.
    """
    if _affine_group(src) == _affine_group(dst):
        return dat.clone()
    gram = _affine_gram(src, dst, dim, plane, dat.dtype, dat.device)
    return dat.matmul(gram.T)


class LogAffine(AffineTransform):
    """Data + Metadata (basis) of a "Lie" affine matrix"""
    def __init__(self, dat=None, basis=None, *, optim=None, dim=3, **backend):
        """
        Parameters
        ----------
        [dat : tensor, optional]
            Pre-allocated log-affine
        basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Name of an Affine basis
        optim : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Subset of parameters to optimize. If `None`, all of them.
        dim : int, default=3
            Number of spatial dimensions
        **backend
        """
        if isinstance(dat, str):
            if basis is not None:
                raise ValueError('`basis` provided but `dat` looks like '
                                 'a basis.')
            basis, dat = dat, None
        elif basis is None:
            raise ValueError('A basis should be provided')
        self._basis = None
        if torch.is_tensor(basis):
            dim = basis.shape[-1] - 1
        dim = dim or 3
        self.dim = dim
        self.basis = basis
        self.optim = optim
        if dat is None:
            dat = torch.zeros(spatial.affine_basis_size(basis, dim), **backend)
        self.dat = dat
        self._cache = None
        self._icache = None

    dtype = property(lambda self: self.dat.dtype if self.dat is not None else None)
    device = property(lambda self: self.dat.device if self.dat is not None else None)

    def to(self, *args, **kwargs):
        return copy.copy(self).to_(*args, **kwargs)

    def to_(self, *args, **kwargs):
        if self.dat is not None:
            self.dat = self.dat.to(*args, **kwargs)
        if self._basis is not None:
            self._basis = self._basis.to(*args, **kwargs)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        return self.to('cpu')

    def cuda_(self):
        return self.to_('cuda')

    def cpu_(self):
        return self.to_('cpu')

    _plane = None  # `LogAffine2d`: normal axis of the plane of the 2D basis

    @property
    def basis(self):
        if self._basis is None:
            self._basis = _affine_generators(self._basis_name, self.dim,
                                             self._plane,
                                             **utils.backend(self.dat))
        return self._basis

    @basis.setter
    def basis(self, x):
        self._basis_name = x
        self._basis = None

    def _optim_grad(self, grad):
        """
        Transform gradients wrt to all parameters into gradients wrt
        optimized parameters.

        grad : (..., F_basis, D+1, D+1) -> (..., F_optim, D+1, D+1)
        """
        if self.optim is None:
            return grad
        optim, basis = _affine_group(self.optim), _affine_group(self._basis_name)
        if optim == basis:
            return grad
        if not _affine_contains(basis, optim, self.dim, self._plane):
            raise ValueError(f"Cannot optimize {self.optim} in a "
                             f"{self._basis_name} basis")
        # Steps are applied as `M @ step` (`_switch_basis`), so the
        # gradient wrt the optimised parameters is `M.T @ grad`.
        gram = _affine_gram(optim, basis, self.dim, self._plane,
                            grad.dtype, grad.device)
        return torch.einsum('...kij,kl->...lij', grad, gram)

    @classmethod
    def _switch_basis(cls, dat, src, dst, dim=3):
        """Map Lie parameters from basis `src` to basis `dst`.

        `dst` = M `src`, with M = B_dst B_src^T the Gram matrix of the
        (orthonormal) generators. If `dst` contains `src`, the log-matrix
        (hence the matrix) is kept; otherwise this is its orthogonal
        projection onto the `dst` generators.
        """
        return _affine_switch(dat, src, dst, dim)

    def switch_basis(self, basis):
        """Return the same transform, encoded in a different basis

        If the new basis cannot represent the transform exactly, its
        log-matrix is projected (orthogonally) onto the new basis.

        Parameters
        ----------
        basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Name of an Affine basis

        Returns
        -------
        affine : LogAffine
            LogAffine with a different basis

        """
        dat = None
        if self._basis_name is not None and self.dat is not None:
            dat = self._switch_basis(self.dat, self._basis_name, basis, self.dim)
        return LogAffine(dat, basis, dim=self.dim, optim=self.optim)

    def clear_cache(self):
        self._cache = None
        self._icache = None

    def exp(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        if q is None:
            q = self.dat
        if sqrt:
            q = q * 0.5
        if grad:
            recompute = True
        if recompute or getattr(self, '_cache') is None:
            aff = linalg._expm(q.double(), self.basis, grad_X=grad)
            if grad:
                aff = list(aff)
                aff[1] = self._optim_grad(aff[1])
                if sqrt:
                    aff[1].mul_(0.5)
            aff = (list(map(lambda x: x.to(q.dtype), aff))
                   if isinstance(aff, (list, tuple)) else aff.to(q.dtype))
        else:
            aff = self._cache
        if cache_result:
            self._cache = aff[0] if grad else aff
        return aff

    def iexp(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        if q is None:
            q = self.dat
        if sqrt:
            q = q * 0.5
        if grad:
            recompute = True
        if recompute or self._icache is None:
            iaff = linalg._expm(-q.double(), self.basis, grad_X=grad)
            if grad:
                iaff = list(iaff)
                iaff[1] = self._optim_grad(iaff[1])
                if sqrt:
                    iaff[1].mul_(0.5)
            iaff = (list(map(lambda x: x.to(q.dtype), iaff))
                    if isinstance(iaff, (list, tuple)) else iaff.to(q.dtype))
        else:
            iaff = self._icache
        if cache_result:
            self._icache = iaff[0] if grad else iaff
        return iaff

    def exp2(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        if grad:
            a, g = self.exp(q, True, sqrt=sqrt)
            ia, ig = self.iexp(q, True, sqrt=sqrt)
            return a, ia, g, ig
        else:
            return (self.exp(q, cache_result=cache_result, recompute=recompute, sqrt=sqrt),
                    self.iexp(q, cache_result=cache_result, recompute=recompute, sqrt=sqrt))

    def _prm_as_str(self):
        return [f'shape={list(self.dat.shape)}', f'dim={self.dim}']

    def __repr__(self):
        s = [f'shape={list(self.dat.shape)}', f'dim={self.dim}']
        s = ', '.join(s)
        return f'{self.__class__.__name__}({s})'

    __str__ = __repr__


class LogAffine2d(LogAffine):
    """2d affine transform in a 3D world space"""
    def __init__(self, dat=None, basis=None, rotation=None,
                 plane=0, *, optim=None, dim=3, **backend):
        """
        Parameters
        ----------
        [dat : tensor, optional]
            Pre-allocated log-affine
        basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Name of an Affine basis
        rotation : tensor, default=identity
            Rotation matrix from 2d space to 3d space
        dim : int, default=3
            Number of spatial dimensions
        **backend
        """
        if dat is None:
            dat = torch.zeros(spatial.affine_basis_size(basis, 2), **backend)
        super().__init__(dat, basis, dim=dim, optim=optim, **backend)
        if rotation is None:
            rotation = torch.eye(self.dim + 1, **backend)
        self.rotation = rotation
        if isinstance(plane, str):
            plane = plane.upper()
            plane = (0 if plane in 'RL' else 1 if plane in 'AP' else 2)
        self.plane = plane

    _plane = property(lambda self: self.plane)

    @classmethod
    def _switch_basis(cls, dat, src, dst, plane=0, dim=3):
        """Map Lie parameters from 2D basis `src` to 2D basis `dst`
        (see `LogAffine._switch_basis`)."""
        return _affine_switch(dat, src, dst, dim, plane)

    def switch_basis(self, basis):
        """Return the same transform, encoded in a different basis

        If the new basis cannot represent the transform exactly, its
        log-matrix is projected (orthogonally) onto the new basis.

        Parameters
        ----------
        basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Name of an Affine basis

        Returns
        -------
        affine : LogAffine2d
            LogAffine2d with a different basis

        """
        dat = None
        if self._basis_name is not None and self.dat is not None:
            dat = self._switch_basis(self.dat, self._basis_name, basis,
                                     self.plane, self.dim)
        return LogAffine2d(dat, basis, dim=self.dim, optim=self.optim,
                           plane=self.plane, rotation=self.rotation)

    def exp(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        aff = super().exp(q, grad, cache_result, recompute, sqrt=sqrt)
        if grad:
            aff, gaff = aff
        dtype = aff.dtype
        aff = aff.double()
        rot = self.rotation.to(aff)
        aff = (rot @ aff @ rot.T).to(dtype)
        if grad:
            gaff = gaff.double()
            gaff = rot.matmul(gaff).matmul(rot.T).to(dtype)
            return aff, gaff
        return aff

    def iexp(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        aff = super().iexp(q, grad, cache_result, recompute, sqrt=sqrt)
        if grad:
            aff, gaff = aff
        dtype = aff.dtype
        aff = aff.double()
        rot = self.rotation.to(aff)
        aff = (rot @ aff @ rot.T).to(dtype)
        if grad:
            gaff = gaff.double()
            gaff = rot.matmul(gaff).matmul(rot.T).to(dtype)
            return aff, gaff
        return aff

    def exp2(self, q=None, grad=False, cache_result=False, recompute=True, sqrt=False):
        aff = super().exp2(q, grad, cache_result, recompute, sqrt=sqrt)
        if grad:
            aff, iaff, gaff, giaff = aff
        else:
            aff, iaff = aff
        dtype = aff.dtype
        aff = aff.double()
        iaff = iaff.double()
        rot = self.rotation.to(aff)
        aff = (rot @ aff @ rot.T).to(dtype)
        iaff = (rot @ iaff @ rot.T).to(dtype)
        if grad:
            gaff = gaff.double()
            giaff = giaff.double()
            gaff = rot.matmul(gaff).matmul(rot.T).to(dtype)
            giaff = rot.matmul(giaff).matmul(rot.T).to(dtype)
            return aff, iaff, gaff, giaff
        return aff, iaff

    def _prm_as_str(self):
        s = super()._prm_as_str()
        s += [f'plane={self.plane}']
        return s


def _rotate_grad(grad, aff=None, dense=None):
    """Rotate grad by the jacobian of `aff o dense`.
    grad : (..., dim) tensor       Spatial gradients
    aff : (dim+1, dim+1) tensor    Affine matrix
    dense : (..., dim) tensor      Dense vox2vox displacement field
    returns : (..., dim) tensor    Rotated gradients.
    """
    if aff is None and dense is None:
        return grad
    dim = grad.shape[-1]
    if dense is not None:
        jac = spatial.grid_jacobian(dense, type='disp')
        if aff is not None:
            jac = torch.matmul(aff[:dim, :dim], jac)
    else:
        jac = aff[:dim, :dim]
    grad = linalg.matvec(jac.transpose(-1, -2), grad)
    return grad


def _right_grid(right, shape):
    """Dense right grid, from a (D+1, D+1) affine or a (*shape, D) grid."""
    if right is None or right.shape[-1] == len(shape):
        return right
    return spatial.affine_grid(right, shape)


def _push_grad_fixed(g, h, moving, disp, left, right, shape, psi=None):
    """Chain rule on the fixed lattice, then push to the nonlinear lattice.

    Used when the fixed lattice differs from the nonlinear lattice.
    The warp of the forward pass is `psi = Left o (Id + D) o Right`, with the
    displacement D linearly interpolated at `Right` with zero boundary.
    Its exact gradient wrt the nodes of D is
        push_Right( g * Left' (∇mu o psi) ),
    so the image gradients are sampled at the fixed voxels, and the
    (vector) gradient is pushed afterwards. The per-fixed-voxel
    Gauss-Newton blocks are pushed with the linear weights, i.e. the
    block row-sums of P' diag(H) P (P: linear interpolation at `Right`).
    This majorises the full Gauss-Newton Hessian (inter-node cross terms
    are dropped) and inflates its diagonal (about 3-4x for a 2x coarser
    field), so steps are conservative but the fixed point is unchanged.
    The left-affine rotation is applied to the (*fixed, D) gradient after
    the chain rule; the Hessian still uses the rotated image gradients.

    g : (K, *fixed) tensor              Gradient wrt warped image
    h : (K|K*(K+1)//2, *fixed) tensor   Hessian wrt warped image, optional
    moving : Image                      Moving image
    disp : (*shape, D) tensor           Displacement (nonlinear lattice)
    left : (D+1, D+1) tensor            Left affine, optional
    right : (D+1, D+1) or (*fixed, D)   Right affine, matrix or dense grid
    shape : list[int]                   Nonlinear lattice
    psi : (*fixed, D) tensor            Full forward warp, in moving voxels,
                                        optional (recomputed if None)
    returns : (D, *shape) tensor        Pushed gradient wrt D
              (D*(D+1)//2, *shape)      Pushed Hessian wrt D (or None)
    """
    dim = disp.shape[-1]
    right = _right_grid(right, g.shape[-dim:])
    if psi is None:
        # same warp as in the forward pass
        psi = regutils.smart_pull_grid(disp, right, bound='zero')
        psi += right
        if left is not None:
            psi = spatial.affine_matvec(left, psi)
    mugrad = moving.pull_grad(psi, rotate=False)
    del psi

    # same boundary as when sampling the displacement in the forward pass
    kwargs = dict(shape=shape, bound='zero', extrapolate=True)
    # rotation commutes with the channel sum: rotate the (*fixed, D) result
    g = _rotate_grad(regutils.jg(mugrad, g), left)
    if h is not None:
        mugrad = _rotate_grad(mugrad, left)
    g = regutils.smart_push(utils.fast_movedim(g, -1, 0), right, **kwargs)
    h = regutils.jhj(mugrad, h)
    del mugrad
    if h is not None:
        h = regutils.smart_push(utils.fast_movedim(h, -1, 0), right, **kwargs)
    return g, h


class TransformationModel:
    def parameters(self):
        raise NotImplementedError

    def _prm_as_str(self):
        return []

    def __repr__(self):
        s = ', '.join(self._prm_as_str())
        s = f'{self.__class__.__name__}({s})'
        return s

    def __str__(self):
        return repr(self)


class NonLinModel(TransformationModel):
    """Base class for non-linear deformations."""
    # TODO: currently tailored for dense fields but could be adapted
    #   to spline-encoded deformations (or velocities)

    @classmethod
    def subclass(cls, model):
        model = model.lower()
        if model == 'shoot':
            return ShootModel
        elif model == 'svf':
            return SVFModel
        elif model == 'smalldef':
            return SmallDefModel
        else:
            raise ValueError('unknown:', model)

    def __new__(cls, *args, **kwargs):
        if cls is NonLinModel:
            if args:
                model, *args = args
            else:
                model = kwargs.pop('model', None)
            if isinstance(model, NonLinModel):
                return model
            elif model.lower() == 'shoot':
                return ShootModel(*args, **kwargs)
            elif model.lower() == 'svf':
                return SVFModel(*args, **kwargs)
            elif model.lower() == 'smalldef':
                return SmallDefModel(*args, **kwargs)
            else:
                raise ValueError('unknown:', model)
        else:
            obj = object.__new__(cls)
            obj.__init__(*args, **kwargs)
            return obj

    def __init__(self, dat=None, factor=1, penalty=None,
                 steps=8, kernel=None, inversion='default', **backend):
        """

        Parameters
        ----------
        dat : Displacement or tensor or list[int], optional
            Pre-allocated displacement or its shape
        factor : float, default=1
            Regularization factor
        penalty : dict(absolute, membrane, bending, lame), optional
            Regularization factor for each component.
            Informed values are used by default.
        steps : int, default=8
            Number of integration steps.
        kernel : tensor, optional
            Pre-computed Greens kernel.
        inversion : {'default', 'push', 'newton'}, default='default'
            How the transform that is not computed directly is
            obtained, by numerical inversion (`spatial.grid_inv`) of
            the one that is:

            - smalldef: the inverse, from the displacement
              ('default' and 'push' are the same push inverse);
            - svf: the inverse, from the forward exponential
              (default: exponential of the negated velocity);
            - shoot: the forward, from the inverse, which geodesic
              shooting integrates more accurately
              (default: composition along the geodesic).

            'newton' refines the push inverse with regularised
            Gauss-Newton steps: it is the most inverse-consistent, and
            the slowest.
        **backend
        """
        super().__init__()
        self.inversion = spatial.check_inversion(inversion)
        self.factor = factor
        self.penalty = dict(penalty or regutils.defaults_velocity())
        if factor is not None:
            self.penalty['factor'] = factor
        self.penalty.pop('voxel_size', None)
        self.steps = steps
        self.kernel = kernel
        if dat is not None:
            self.set_dat(dat, **backend)
        else:
            self.dat = None
        self._cache = None
        self._icache = None

    affine = property(lambda self: self.dat.affine if self.dat is not None else None)
    shape = property(lambda self: self.dat.shape if self.dat is not None else None)
    dim = property(lambda self: self.dat.dim if self.dat is not None else None)
    voxel_size = property(lambda self: self.dat.voxel_size if self.dat is not None else None)

    def to(self, *args, **kwargs):
        return copy.copy(self).to_(*args, **kwargs)

    def to_(self, *args, **kwargs):
        if self.dat is not None:
            self.dat.to_(*args, **kwargs)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        return self.to('cpu')

    def cuda_(self):
        return self.to_('cuda')

    def cpu_(self):
        return self.to_('cpu')

    def parameters(self):
        if not self.dat:
            return None
        return self.dat.dat

    def set_dat(self, dat, affine=None, **backend):
        if isinstance(dat, io.MappedArray):
            if affine is None:
                affine = dat.affine
            dat = dat.fdata()
        self.dat = Displacement(dat, affine=affine, **backend)
        return self

    def set_kernel(self, kernel=None):
        if kernel is None:
            penalty = dict(self.penalty)
            factor = penalty.pop('factor')
            kernel = spatial.greens(self.shape, **penalty,
                                    factor=factor / py.prod(self.shape),
                                    voxel_size=self.voxel_size,
                                    **utils.backend(self.dat))
        self.kernel = kernel
        return self

    def reset_kernel(self, kernel=None):
        return self.set_kernel(kernel)  # backward compatibility

    @classmethod
    def add_identity(cls, disp):
        dim = disp.shape[-1]
        shape = disp.shape[-dim-1:-1]
        return spatial.identity_grid(shape, **utils.backend(disp)).add_(disp)

    def clear_cache(self):
        self._cache = None
        self._icache = None

    def regulariser(self, v=None):
        if v is None:
            v = self.dat
        penalty = dict(self.penalty)
        factor = penalty.pop('factor')
        return spatial.regulariser_grid(v, **penalty,
                                        factor=factor / py.prod(self.shape),
                                        voxel_size=self.voxel_size)

    def greens_apply(self, m):
        return spatial.greens_apply(m, self.kernel, self.factor, self.voxel_size)

    def downsample_(self, factor=2, **kwargs):
        self.clear_cache()
        self.dat.downsample_(factor, **kwargs)
        if self.kernel is not None:
            self.set_kernel()
        return self

    def downsample(self, factor=2, **kwargs):
        dat = self.dat.downsample(factor, **kwargs)
        obj = type(self)(dat, self.factor, self.penalty, self.steps,
                         **self._init_options())
        if self.kernel is not None:
            obj.set_kernel()
        return obj

    def upsample_(self, factor=2, **kwargs):
        self.clear_cache()
        self.dat.upsample_(factor, **kwargs)
        if self.kernel is not None:
            self.set_kernel()
        return self

    def upsample(self, factor=2, **kwargs):
        dat = self.dat.upsample(factor, **kwargs)
        obj = type(self)(dat, self.factor, self.penalty, self.steps,
                         **self._init_options())
        if self.kernel is not None:
            obj.set_kernel()
        return obj

    def _init_options(self):
        """Options (other than data and penalty) that copies of this
        model (pyramid levels) must keep"""
        return dict(inversion=self.inversion)

    def _prm_as_str(self):
        s = []
        if self.dat is not None:
            s += self.dat._prm_as_str()
        else:
            s += ['<uninitialized>']
        s += [f'{key}={value}' for key, value in self.penalty.items()]
        if self.inversion != 'default':
            s += [f'inversion={self.inversion}']
        return s


class ShootModel(NonLinModel):
    """Initial velocity exponentiated by geodesic shooting"""

    model = 'shoot'

    def __init__(self, *args, fast=True, **kwargs):
        """

        Parameters
        ----------
        fast : bool, default=True
            Integration scheme of the geodesic (`spatial.shoot(fast=)`).
            True: chain one-step transports of the momentum (cheaper,
            but it does not converge to the geodesic as `steps` grows).
            False: transport the initial momentum along the integrated
            warp at each step ("exact" scheme, converges).
        Other parameters: see `NonLinModel`.
        """
        self.fast = bool(fast)
        super().__init__(*args, **kwargs)

    def _init_options(self):
        return dict(super()._init_options(), fast=self.fast)

    def _prm_as_str(self):
        s = super()._prm_as_str()
        if not self.fast:
            s += ['fast=False']
        return s

    def set_dat(self, dat, affine=None, **backend):
        super().set_dat(dat, affine, **backend)
        self.reset_kernel()
        return self

    def exp(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate forward transform"""
        if v is None:
            v = self.dat.dat
        if recompute or self._cache is None:
            penalty = dict(self.penalty)
            factor = penalty.pop('factor')
            grid = spatial.shoot(v, self.kernel, steps=self.steps,
                                 factor=factor / py.prod(self.shape),
                                 voxel_size=self.voxel_size, **penalty,
                                 displacement=True, inversion=self.inversion,
                                 fast=self.fast)
        else:
            grid = self._cache
        if cache_result:
            self._cache = grid
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
            if add_identity:
                grid = self.add_identity(grid)
            return grid, jac
        else:
            if add_identity:
                grid = self.add_identity(grid)
            return grid

    def iexp(self, v=None, jacobian=False, add_identity=False,
             cache_result=False, recompute=True):
        """Exponentiate inverse transform"""
        if v is None:
            v = self.dat.dat
        if recompute or self._icache is None:
            penalty = dict(self.penalty)
            factor = penalty.pop('factor')
            # (the inverse is integrated directly, whatever `inversion`)
            _, grid = spatial.shoot(v, self.kernel, steps=self.steps,
                                    factor=factor / py.prod(self.shape),
                                    voxel_size=self.voxel_size, **penalty,
                                    return_inverse=True, displacement=True,
                                    fast=self.fast)
        else:
            grid = self._icache
        if cache_result:
            self._icache = grid
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
            if add_identity:
                grid = self.add_identity(grid)
            return grid, jac
        else:
            if add_identity:
                grid = self.add_identity(grid)
            return grid

    def exp2(self, v=None, jacobian=False, add_identity=False,
             cache_result=False, recompute=True):
        """Exponentiate both forward and inverse transforms"""
        if v is None:
            v = self.dat.dat
        if recompute or self._cache is None or self._icache is None:
            penalty = dict(self.penalty)
            factor = penalty.pop('factor')
            grid, igrid = spatial.shoot(v, self.kernel, steps=self.steps,
                                        factor=factor / py.prod(self.shape),
                                        voxel_size=self.voxel_size, **penalty,
                                        return_inverse=True, displacement=True,
                                        inversion=self.inversion,
                                        fast=self.fast)
        if cache_result:
            self._cache = grid
            self._icache = igrid
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
            ijac = spatial.grid_jacobian(igrid, type='displacement')
            if add_identity:
                grid = self.add_identity(grid)
                igrid = self.add_identity(igrid)
            return grid, igrid, jac, ijac
        else:
            if add_identity:
                grid = self.add_identity(grid)
                igrid = self.add_identity(igrid)
            return grid, igrid

    def propagate_grad(self, g, h, moving, phi, left=None, right=None, inv=False,
                       psi=None):
        """Convert derivatives wrt warped image in loss space to
        to derivatives wrt parameters
        (does not use `_push_grad_fixed`: lattice mismatch is handled
        as before.)
        parameters:
            g (tensor) : gradient wrt warped image
            h (tensor) : hessian wrt warped image
            moving (Image) : moving image
            phi (tensor) : dense (exponentiated) displacement field
            left (matrix) : left affine
            right (matrix or tensor) : right affine, as a (D+1, D+1)
                matrix or a dense (*fixed, D) grid
            inv (bool) : whether we're in a backward symmetric pass
            psi (tensor) : full forward warp `Left o (Id + phi) o Right`,
                on the fixed lattice, optional
        returns:
            g (tensor) : pushed gradient
            h (tensor) : pushed hessian
            gmu (tensor) : rotated spatial gradients
        """
        # build bits of warp
        dim = phi.shape[-1]
        fixed_shape = g.shape[-dim:]
        moving_shape = moving.shape
        if inv:
            # differentiate wrt δ in: Left o (Id + D) o (Id + δ) o Right
            right = _right_grid(right, fixed_shape)
            g = regutils.smart_push(g, right, shape=self.shape)
            h = regutils.smart_push(h, right, shape=self.shape)
            del right

            phi_left = spatial.identity_grid(self.shape, **utils.backend(phi))
            phi_left += phi
            if left is not None:
                phi_left = spatial.affine_matvec(left, phi_left)
            mugrad = moving.pull_grad(phi_left, rotate=False)
            del phi_left

            mugrad = _rotate_grad(mugrad, left, phi)

        else:
            # differentiate wrt δ in: Left o (Id - δ) o (Id + D) o Right
            if right is not None:
                right = _right_grid(right, fixed_shape)
                phi_right = regutils.smart_pull_grid(phi, right)
                phi_right += right
            else:
                phi_right = spatial.identity_grid(self.shape, **utils.backend(phi))
                phi_right += phi

            g = g.neg_()
            g = regutils.smart_push(g, phi_right, shape=self.shape)
            h = regutils.smart_push(h, phi_right, shape=self.shape)
            del phi_right

            if left is not None:
                grid_left = spatial.affine_grid(left, self.shape)
            else:
                grid_left = left
            mugrad = moving.pull_grad(grid_left)
            del grid_left
            mugrad = _rotate_grad(mugrad, left)

        return g, h, mugrad


class SVFModel(NonLinModel):
    """Stationary velocity field exponentiated by scaling and squaring."""

    model = 'svf'

    def _invert(self, grid, jacobian=False):
        """Inverse displacement (and its Jacobian) by numerical
        inversion of the forward displacement (`inversion` != 'default')"""
        igrid = spatial.grid_inv(grid, type='disp', method=self.inversion)
        if jacobian:
            return igrid, spatial.grid_jacobian(igrid, type='displacement')
        return igrid

    def exp(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate forward transform"""
        if v is None:
            v = self.dat.dat
        if jacobian:
            recompute = True
        if recompute or self._cache is None:
            grid = spatial.exp_forward(v, steps=self.steps,
                                       jacobian=jacobian,
                                       displacement=True)
        else:
            grid = self._cache
        if cache_result:
            self._cache = grid[0] if jacobian else grid
        if add_identity:
            if jacobian:
                grid = (self.add_identity(grid[0]), grid[1])
            else:
                grid = self.add_identity(grid)
        return grid

    def iexp(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate inverse transform"""
        if v is None:
            v = self.dat.dat
        if jacobian:
            recompute = True
        if recompute or self._icache is None:
            if self.inversion == 'default':
                igrid = spatial.exp_forward(v, steps=self.steps,
                                            jacobian=jacobian, inverse=True,
                                            displacement=True)
            else:
                if recompute or self._cache is None:
                    grid = spatial.exp_forward(v, steps=self.steps,
                                               displacement=True)
                else:
                    grid = self._cache
                igrid = self._invert(grid, jacobian)
        else:
            igrid = self._icache
        if cache_result:
            self._icache = igrid[0] if jacobian else igrid
        if add_identity:
            if jacobian:
                igrid = (self.add_identity(igrid[0]), igrid[1])
            else:
                igrid = self.add_identity(igrid)
        return igrid

    def exp2(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate both forward and inverse transforms"""
        if v is None:
            v = self.dat.dat
        if jacobian:
            grid, jac = spatial.exp_forward(v, steps=self.steps,
                                            jacobian=True,
                                            displacement=True)
            if self.inversion == 'default':
                igrid, ijac = spatial.exp_forward(v, steps=self.steps,
                                                  jacobian=True, inverse=True,
                                                  displacement=True)
            else:
                igrid, ijac = self._invert(grid, jacobian=True)
            if cache_result:
                self._cache = grid
                self._icache = igrid
            if add_identity:
                grid = self.add_identity(grid)
                igrid = self.add_identity(igrid)
            return grid, igrid, jac, ijac
        else:
            if recompute or self._cache is None:
                grid = spatial.exp_forward(v, steps=self.steps,
                                           jacobian=False,
                                           displacement=True)
            else:
                grid = self._cache
            if recompute or self._icache is None:
                if self.inversion == 'default':
                    igrid = spatial.exp_forward(v, steps=self.steps,
                                                jacobian=False, inverse=True,
                                                displacement=True)
                else:
                    igrid = self._invert(grid)
            else:
                igrid = self._icache
            if cache_result:
                self._cache = grid
                self._icache = igrid
            if add_identity:
                grid = self.add_identity(grid)
                igrid = self.add_identity(igrid)
            return grid, igrid

    def propagate_grad(self, g, h, moving, phi, left=None, right=None, inv=False,
                       psi=None):
        """Convert derivatives wrt warped image in loss space to
        to derivatives wrt parameters
        parameters:
            g (tensor) : gradient wrt warped image
            h (tensor) : hessian wrt warped image
            moving (Image) : moving image
            phi (tensor) : dense (exponentiated) displacement field
            left (matrix) : left affine
            right (matrix or tensor) : right affine, as a (D+1, D+1)
                matrix or a dense (*fixed, D) grid
            inv (bool) : whether we're in a backward symmetric pass
            psi (tensor) : full forward warp `Left o (Id + phi) o Right`,
                on the fixed lattice, optional
        returns:
            g (tensor) : pushed gradient
            h (tensor) : pushed hessian
            gmu (tensor) : rotated spatial gradients
                If `right` is used, `g` and `h` are already wrt the
                displacement and `gmu` is Jac(Phi) as a (D, *spatial, D)
                tensor, so that the caller's `jg`/`jhj` apply Jac(Phi)'.
        """
        if inv:
            g = g.neg_()

        # differentiate wrt δ in: Left o Phi o (Id + δ) o Right
        # we'll then propagate them through Phi by scaling and squaring
        if right is not None:
            # chain rule on the fixed lattice, wrt the displacement D;
            # Phi o (Id + δ) ~ Phi + Jac(Phi) δ, hence the rotation.
            g, h = _push_grad_fixed(g, h, moving, phi, left, right, self.shape,
                                    psi=psi)
            jac = spatial.grid_jacobian(phi, type='disp')
            return g, h, utils.fast_movedim(jac, -2, 0)

        if psi is not None:
            # same warp as in the forward pass
            phi_left = psi
        else:
            phi_left = spatial.identity_grid(self.shape, **utils.backend(phi))
            phi_left += phi
            if left is not None:
                phi_left = spatial.affine_matvec(left, phi_left)
        mugrad = moving.pull_grad(phi_left, rotate=False)
        del phi_left, psi

        mugrad = _rotate_grad(mugrad, left, phi)

        return g, h, mugrad


class SmallDefModel(NonLinModel):
    """Dense displacement field."""

    model = 'smalldef'

    @property
    def _inv_options(self):
        # the inverse is always a push inverse ('default' == 'push')
        return dict(method='newton') if self.inversion == 'newton' else {}

    def exp(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate forward transform"""
        if v is None:
            v = self.dat.dat
        grid = v
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
        if add_identity:
            grid = self.add_identity(grid)
        return (grid, jac) if jacobian else grid

    def iexp(self, v=None, jacobian=False, add_identity=False,
             cache_result=False, recompute=True):
        """Exponentiate inverse transform"""
        if v is None:
            v = self.dat.dat
        if recompute or self._icache is None:
            grid = spatial.grid_inv(v, type='disp', **self._inv_options,
                                    **self.penalty)
        else:
            grid = self._icache
        if cache_result:
            self._icache = grid
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
        if add_identity:
            grid = self.add_identity(grid)
        return (grid, jac) if jacobian else grid

    def exp2(self, v=None, jacobian=False, add_identity=False,
            cache_result=False, recompute=True):
        """Exponentiate both forward and inverse transforms"""
        if v is None:
            v = self.dat.dat
        grid = v
        if recompute or self._icache is None:
            igrid = spatial.grid_inv(v, type='disp', **self._inv_options,
                                     **self.penalty)
        else:
            igrid = self._icache
        if cache_result:
            self._icache = igrid
        if jacobian:
            jac = spatial.grid_jacobian(grid, type='displacement')
            ijac = spatial.grid_jacobian(igrid, type='displacement')
        if add_identity:
            grid = self.add_identity(grid)
            igrid = self.add_identity(igrid)
        return (grid, igrid, jac, ijac) if jacobian else (grid, igrid)

    def propagate_grad(self, g, h, moving, phi, left=None, right=None, inv=False,
                       psi=None):
        """Convert derivatives wrt warped image in loss space to
        to derivatives wrt parameters
        parameters:
            g (tensor) : gradient wrt warped image
            h (tensor) : hessian wrt warped image
            moving (Image) : moving image
            phi (tensor) : dense (exponentiated) displacement field
            left (matrix) : left affine
            right (matrix or tensor) : right affine, as a (D+1, D+1)
                matrix or a dense (*fixed, D) grid
            inv (bool) : whether we're in a backward symmetric pass
            psi (tensor) : full forward warp `Left o (Id + phi) o Right`,
                on the fixed lattice, optional
        returns:
            g (tensor) : pushed gradient
            h (tensor) : pushed hessian
            gmu (tensor) : rotated spatial gradients
                If `right` is used, `g` and `h` are already wrt the
                displacement and `gmu` is None (the identity).
        """
        if inv:
            g = g.neg_()

        # differentiate wrt δ in: Left o (Id + D + δ) o Right
        # (If `inv`, we assume that inv(Id + D) = Id - D)
        if right is not None:
            # chain rule on the fixed lattice, wrt the displacement D
            g, h = _push_grad_fixed(g, h, moving, phi, left, right, self.shape,
                                    psi=psi)
            return g, h, None

        if psi is not None:
            # same warp as in the forward pass
            phi_left = psi
        else:
            phi_left = spatial.identity_grid(self.shape, **utils.backend(phi))
            phi_left += phi
            if left is not None:
                phi_left = spatial.affine_matvec(left, phi_left)
        mugrad = moving.pull_grad(phi_left, rotate=False)
        del phi_left, psi

        mugrad = _rotate_grad(mugrad, left)
        return g, h, mugrad


class Nonlin2dModel(NonLinModel):
    """A 3D Nonlinear field pointing along a 2D direction"""

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(Nonlin2dModel)
        cls.__init__(obj, *args, **kwargs)
        return obj

    def __init__(self, model, plane, ref_affine=None, *args, **kwargs):
        if isinstance(plane, str):
            plane = plane.upper()
            plane = (0 if plane in 'RL' else 1 if plane in 'AP' else 2)
        self.plane = plane
        if ref_affine is None:
            rot = None
        else:
            rot = ref_affine.clone().double()
            rot[:-1, -1] = 0
            rot[:-1, :-1] /= rot[:-1, :-1].square().sum(0, keepdim=True).sqrt()
        self.rotation = rot
        self._model = model

    model = property(lambda self: self._model.model)
    factor = property(lambda self: self._model.factor)
    penalty = property(lambda self: self._model.penalty)
    steps = property(lambda self: self._model.steps)
    inversion = property(lambda self: self._model.inversion)
    fast = property(lambda self: getattr(self._model, 'fast', True))
    kernel = property(lambda self: self._model.kernel)
    dat = property(lambda self: self._model.dat)
    affine = property(lambda self: self._model.affine)
    shape = property(lambda self: self._model.shape)
    dim = property(lambda self: self._model.dim)
    voxel_size = property(lambda self: self._model.voxel_size)

    def exp(self, v=None, jacobian=False, add_identity=False, *args, **kwargs):
        phi = self._model.exp(v, jacobian, add_identity, *args, **kwargs)
        P = self.projection()
        if jacobian:
            phi, jac = phi
            P = P.to(phi)
            jac = P.matmul(jac).matmul(P.T)
            phi = linalg.matvec(P, phi)
            return phi, jac
        else:
            phi = linalg.matvec(P.to(phi), phi)
            return phi

    def iexp(self, v=None, jacobian=False, add_identity=False, *args, **kwargs):
        iphi = self._model.iexp(v, jacobian, add_identity, *args, **kwargs)
        P = self.projection()
        if jacobian:
            iphi, ijac = iphi
            P = P.to(iphi)
            ijac = P.matmul(ijac).matmul(P.T)
            iphi = linalg.matvec(P, iphi)
            return iphi, ijac
        else:
            iphi = linalg.matvec(P.to(iphi), iphi)
            return iphi

    def exp2(self, v=None, jacobian=False, add_identity=False, *args, **kwargs):
        phi = self._model.exp2(v, jacobian, add_identity, *args, **kwargs)
        P = self.projection()
        if jacobian:
            phi, iphi, jac, ijac = phi
            P = P.to(phi)
            jac = P.matmul(jac).matmul(P.T)
            ijac = P.matmul(ijac).matmul(P.T)
            phi = linalg.matvec(P, phi)
            iphi = linalg.matvec(P, iphi)
            return phi, iphi, jac, ijac
        else:
            phi, iphi = phi
            P = P.to(phi)
            phi = linalg.matvec(P, phi)
            iphi = linalg.matvec(P, iphi)
            return phi, iphi

    def projection(self):
        A = self.dat.affine[:-1, :-1].clone().double()
        A /= A.square().sum(0, keepdim=True).sqrt()
        R = self.rotation[:-1, :-1].double()
        R = R[:, list(range(self.plane)) + list(range(self.plane+1, len(R)))]
        P = A.T @ (R @ R.T) @ A
        # P.masked_fill_(P.abs() < 1e-3, 0)
        return P

    def load(self, hess):
        dim = self.dim
        A = self.dat.affine[:-1, :-1].clone().double()
        A /= A.square().sum(0, keepdim=True).sqrt()
        R = self.rotation[:-1, :-1].clone().double()
        R = A.T @ R
        for d in range(dim):
            R = R.unsqueeze(-2)
        R = R.expand([dim, *hess.shape[-dim-1:-1], dim])
        hess = utils.movedim(hess, -1, -dim-1)
        hess = regutils.jhj(R.transpose(0, -1), hess)
        hess[..., self.plane] += hess[..., :dim].abs().max(-1).values
        hess = utils.movedim(hess, -1, -dim-1)
        hess = regutils.jhj(R, hess)
        return hess

    def propagate_grad(self, g, h, moving, phi, left=None, right=None, inv=False,
                       psi=None):
        g, h, mugrad = self._model.propagate_grad(
            g, h, moving, phi, left, right, inv, psi=psi)

        P = self.projection()
        if mugrad is None:
            # identity Jacobian: P * I' = P, laid out as (D, *spatial, D)
            dim = len(self.shape)
            P = P.T.to(g).reshape([dim] + [1] * dim + [dim])
            return g, h, P.expand([dim, *self.shape, dim])
        mugrad = linalg.matvec(P.to(mugrad), mugrad)
        return g, h, mugrad


_AFFINE_PENALTY_GROUPS = ('translation', 'rotation', 'zoom', 'shear')


def auto_samples(nb_params, histogram_cells=None):
    """Number of voxel samples for an affine-only fit (`samples='auto'`)

        max(2^16, 2^14 * nb_params, 256 * histogram_cells)

    - at least 2^16 voxels;
    - 2^14 voxels per affine parameter: the error of the sampled fit
      decreases as 1/sqrt(N); for MSE, 2^16 voxels give 0.07 voxel and
      2^18 0.02 voxel on a rigid fit of 0.8 mm brains;
    - 256 voxels per cell of the joint histogram of the loss, if it
      estimates one (MI, NMI, entropy, EMMI): with the default 32x32
      bins, 2^18 voxels, with which NMI fits land in the same basin as
      on all voxels.

    The constants were calibrated on a few pairs of 0.8 mm brain images
    and are a heuristic.
    """
    n = max(2 ** 16, 2 ** 14 * int(nb_params))
    if histogram_cells:
        n = max(n, 256 * int(histogram_cells))
    return n


def _affine_penalty_group(key):
    """Canonical group name of a dict-penalty key"""
    k = str(key).lower()
    if k == 't' or k.startswith('tr'):
        return 'translation'
    if k == 'r' or k.startswith('ro'):
        return 'rotation'
    if k == 'z' or k.startswith('zo') or k.startswith('sc'):
        return 'zoom'
    if k == 's' or k.startswith('sh'):
        return 'shear'
    raise ValueError(f'Unknown affine penalty group: {key!r} (expected one '
                     f'of {_AFFINE_PENALTY_GROUPS})')


@functools.lru_cache(maxsize=None)
def _affine_param_groups(basis, dim):
    """Group of each parameter of an affine basis, classified from the
    structure of its Lie generator."""
    gens = spatial.affine_basis(_affine_group(basis), dim, dtype=torch.double)
    groups = []
    for g in gens:
        lin = g[:-1, :-1]
        if g[:-1, -1].abs().max() > 0:
            groups.append('translation')
        elif (lin + lin.T).abs().max() == 0:
            groups.append('rotation')
        elif (lin - lin.diag().diag_embed()).abs().max() == 0:
            groups.append('zoom')
        else:
            groups.append('shear')
    return tuple(groups)


def _affine_penalty_vector(penalty, basis, dim, **backend):
    """Per-parameter precision vector of an AffineModel penalty"""
    groups = _affine_param_groups(basis, dim)
    if isinstance(penalty, dict):
        return torch.as_tensor([penalty.get(g, 0.) for g in groups], **backend)
    penalty = torch.as_tensor(penalty, **backend)
    if len(penalty) == len(groups):
        return penalty.clone()
    # given in another basis: identify it from its length
    for other in ('affine', 'similitude', 'rigid', 'translation', 'rotation'):
        src = _affine_param_groups(other, dim)
        if len(src) == len(penalty):
            break
    else:
        raise ValueError(f'Affine penalty of length {len(penalty)} does not '
                         f'match any {dim}D affine basis')
    out = torch.zeros(len(groups), **backend)
    for group in _AFFINE_PENALTY_GROUPS:
        dst = [i for i, g in enumerate(groups) if g == group]
        sub = [i for i, g in enumerate(src) if g == group]
        if not dst or not sub:
            continue
        val = penalty[sub]
        out[dst] = val if len(val) == len(dst) else val.mean()
    return out


class AffineModel(TransformationModel):
    """Affine transformation model encoded in a Lie algebra"""

    class Parameters:

        def __init__(self, model: "AffineModel"):
            self.model = model
            self._dat = None  # own storage (set by `clone`)

        dat = property(lambda self: (self.model.dat.dat if self._dat is None
                                     else self._dat))
        shape = property(lambda self: self.dat.shape)
        dtype = property(lambda self: self.dat.dtype)
        device = property(lambda self: self.dat.device)
        double = lambda self: self.dat.double()
        float = lambda self: self.dat.float()

        optim = property(lambda self: self.model.optim)
        basis = property(lambda self: self.model.basis_name)

        def _gram(self, value):
            # map from the optimised parameters to the model parameters
            dat = self.model.dat
            return _affine_gram(self.optim, self.basis, dat.dim, dat._plane,
                                value.dtype, value.device)

        def _switch(self, value):
            if self.optim not in (None, self.basis):
                value = torch.as_tensor(value, dtype=self.dtype,
                                        device=self.device)
                value = value.matmul(self._gram(value).T)
            return value

        def __len__(self):
            # number of optimized parameters (= length of a step)
            if self.optim not in (None, self.basis):
                return spatial.affine_basis_size(self.optim, self.model._truedim)
            return len(self.dat)

        def clone(self):
            """Copy of the parameters, detached from the model's storage"""
            new = type(self)(self.model)
            new._dat = self.dat.clone()
            return new

        def copy_(self, other):
            """Copy values (Parameters or tensor in the full basis)"""
            if isinstance(other, AffineModel.Parameters):
                other = other.dat
            self.dat.copy_(other)
            return self

        def add_(self, value, **kwargs):
            self.dat.add_(self._switch(value), **kwargs)
            return self

        def add(self, value, **kwargs):
            return self.dat.add(self._switch(value), **kwargs)

        def _switch_mul(self, value):
            # Factor for the optimised parameters; one for the others.
            # A model parameter takes the factor of the optimised
            # parameter it is made of (e.g., all zooms take the factor of
            # the similitude scale), hence the support of the Gram matrix.
            if self.optim not in (None, self.basis):
                value = torch.as_tensor(value, dtype=self.dtype,
                                        device=self.device)
                value = value.expand([len(self)]) - 1
                value = value.matmul((self._gram(value) != 0).to(value).T) + 1
            return value

        def mul_(self, value, **kwargs):
            self.dat.mul_(self._switch_mul(value), **kwargs)
            return self

        def mul(self, value, **kwargs):
            return self.dat.mul(self._switch_mul(value), **kwargs)

        def __add__(self, other):
            return self.add(other)

        def __radd__(self, other):
            return self.add(other)

        def __iadd__(self, other):
            return self.add_(other)

        def __mul__(self, other):
            return self.mul(other)

        def __rmul__(self, other):
            return self.mul(other)

        def __imul__(self, other):
            return self.mul_(other)

    def __init__(self, basis, factor=1, penalty=None, optim=None,
                 position='symmetric', dat=None, samples=None):
        """

        Parameters
        ----------
        basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Affine basis name
        factor : float, default=1
            Regularization factor
        penalty : float or list[float] or dict, optional
            Precision P of a Gaussian prior N(0, P^-1) on the
            (orthonormal, model-basis) Lie parameters q, i.e. the
            penalty 1/2 q' P q. None or 0 means no penalty.
            - float lambda: P = lambda * I (what `@affine FACTOR` sets).
            - list: one precision per parameter (diagonal P), in this
              basis, or in another affine basis (identified by its
              length) and then mapped group-wise (an isotropic zoom is
              broadcast; anisotropic zooms are averaged).
            - dict: one precision per group of parameters, with keys
              "translation", "rotation", "zoom" and "shear"
              (or "t", "r", "z", "sh"; "scale" for "zoom").
              Missing groups have precision 0.
            The `register` CLI follows the @nonlin convention: the
            precision of each group is the global FACTOR times the
            group factor (`-t/-r/-z/-s`, default 1), and is passed here
            as a float (all group factors 1) or a dict.
        optim : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}
            Parameters to optimize.
        position : {'moving', 'fixed', 'symmetric'}, default='symmetric'
            Where the affine sits in the forward (fixed-to-moving) model.
            If 'moving', the model is A(phi(x)); if 'fixed', it is
            phi(A(x)); if 'symmetric', half of the affine is on each side,
            A^(1/2)(phi(A^(1/2)(x))), which makes the model symmetric.
            The loss is always computed in fixed space (and also in moving
            space if the loss is symmetric), whatever the position.
        dat : LogAffine or tensor, optional
            Pre-allocated log-parameters.
        samples : int or 'auto', optional
            Fit the affine alone (no nonlinear component) on a fixed
            random subset of `samples` voxels of each fixed image, drawn
            once per pyramid level, each weighted by the inverse of its
            probability of being drawn. 'auto': see `auto_samples`.
            None: all voxels.
        """
        self.factor = factor
        self.samples = samples or None
        self.penalty = penalty
        self._basis = basis
        self._optim = optim
        self.position = position.lower()[0]
        if dat is not None:
            self.set_dat(dat)
        else:
            self.dat = None

    @property
    def _truedim(self):
        return self.dat.dim if self.dat else None

    @property
    def penalty(self):
        """Prior precision on the model-basis log-parameters, or None (off).

        A float lambda (precision lambda * I), or a (F,) tensor with one
        precision per model-basis parameter (diagonal precision), built
        from a vector or a dict and cached.
        """
        if self._penalty is None or isinstance(self._penalty, float):
            return self._penalty
        if not self.dat:
            return None
        backend = dict(dtype=self.dat.dtype, device=self.dat.device)
        key = (self._basis, self._truedim, backend['dtype'], backend['device'])
        if self._penalty_cache is None or self._penalty_cache[0] != key:
            vec = _affine_penalty_vector(self._penalty, self._basis,
                                         self._truedim, **backend)
            self._penalty_cache = (key, vec)
        return self._penalty_cache[1]

    @penalty.setter
    def penalty(self, value):
        self._penalty_cache = None
        if value is None:
            self._penalty = None
            return
        if isinstance(value, dict):
            value = {_affine_penalty_group(k): float(v)
                     for k, v in value.items()}
            if any(v < 0 for v in value.values()):
                raise ValueError('Affine penalty must be non-negative')
            self._penalty = value if any(value.values()) else None
            return
        value = torch.as_tensor(value, dtype=torch.double)
        if (value < 0).any():
            raise ValueError('Affine penalty must be non-negative')
        if value.dim() == 0:
            self._penalty = float(value) or None
        else:
            value = value.flatten()
            self._penalty = value if value.any() else None

    def switch_basis(self, basis):
        obj = copy.deepcopy(self)
        if obj.dat:
            obj.dat = obj.dat.switch_basis(basis)
        obj._basis = basis
        obj._penalty_cache = None
        return obj

    def set_dat(self, dat=None, dim=None, **backend):
        self.dat = LogAffine(dat, basis=self._basis, optim=self._optim, dim=dim, **backend)
        return self

    def parameters(self):
        if not self.dat:
            return None
        return self.Parameters(self)
        # return self.dat.dat

    basis = property(lambda self: self.dat.basis if self.dat is not None else None)
    basis_name = property(lambda self: self._basis)

    @property
    def optim(self):
        return self.dat.optim if self.dat else self._optim

    @optim.setter
    def optim(self, value):
        if self.dat:
            self.dat.optim = value
        self._optim = value

    def to(self, *args, **kwargs):
        return copy.copy(self).to_(*args, **kwargs)

    def to_(self, *args, **kwargs):
        if self.dat is not None:
            self.dat.to_(*args, **kwargs)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        return self.to('cpu')

    def cuda_(self):
        return self.to_('cuda')

    def cpu_(self):
        return self.to_('cpu')

    def clear_cache(self):
        if self.dat is not None:
            self.dat.clear_cache()

    def _logaffine(self):
        """Log-affine parameters, or zeros (identity) if not allocated.

        Parameters are only allocated when an optimiser runs (or when an
        initial transform is provided). A model whose optimiser is
        disabled therefore has no data, and stands for the identity.
        """
        if self.dat is not None:
            return self.dat
        return copy.copy(self).set_dat().dat

    def exp(self, q=None, grad=False, cache_result=False, recompute=True):
        return self._logaffine().exp(q, grad, cache_result, recompute,
                                     sqrt=self.position[0] == 's')

    def iexp(self, q=None, grad=False, cache_result=False, recompute=True):
        return self._logaffine().iexp(q, grad, cache_result, recompute,
                                      sqrt=self.position[0] == 's')

    def exp2(self, q=None, grad=False, cache_result=False, recompute=True):
        return self._logaffine().exp2(q, grad, cache_result, recompute,
                                      sqrt=self.position[0] == 's')

    def __repr__(self):
        s = []
        if self.dat is not None:
            s += [f'log={self.dat}']
        else:
            s += ['<uninitialized>']
        s += [f'basis={self._basis}']
        if self.optim is not None:
            s += [f'optim={self.optim}']
        s += [f'factor={self.factor}']
        s += [f'position={self.position}']
        if self.penalty is not None:
            s += [f'penalty={self._penalty}']
        if getattr(self, 'samples', None):
            s += [f'samples={self.samples}']
        s = ', '.join(s)
        return f'{self.__class__.__name__}({s})'


class Affine2dModel(AffineModel):
    """A 2D affine in a 3D world"""

    def __init__(self, basis, plane, ref_affine=None, factor=1, penalty=None,
                 dat=None, position='symmetric', samples=None):
        self._plane = plane
        self.ref_affine = ref_affine
        if ref_affine is None:
            rot = None
        else:
            rot = ref_affine.clone().double()
            rot[:-1, -1] = 0
            rot[:-1, :-1] /= rot[:-1, :-1].square().sum(0, keepdim=True).sqrt()
            rot = rot.to(ref_affine)
        self._rotation = rot
        super().__init__(basis, factor=factor, penalty=penalty, dat=dat,
                         position=position, samples=samples)

    rotation = property(lambda self: self.dat.rotation if self.dat is not None else None)
    plane = property(lambda self: self.dat.plane if self.dat is not None else None)

    @property
    def _truedim(self):
        return 2

    @property
    def plane_name(self):
        return self._plane

    def set_dat(self, dat=None, dim=None, **backend):
        self.dat = LogAffine2d(
            dat,
            basis=self._basis,
            optim=self._optim,
            dim=dim,
            rotation=self._rotation,
            plane=self._plane,
            **backend
        )
        return self
