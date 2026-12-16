__all__ = ['preproc_image', 'map_image', 'load_image',
           'prepare_pyramid_levels', 'native_levels', 'level_affine',
           'rescale_image', 'discretize_image', 'soft_quantize_image',
           'auto_bins']

from nitorch import io
from nitorch.core.py import make_list, flatten
from nitorch.core import dtypes, utils
from nitorch import spatial
from . import pairwise_pyramid as pyrutils
import torch
import math as pymath


def preproc_image(input, mask=None, label=False, missing=0,
                  world=None, affine=None, rescale=.95,
                  pad=None, bound='zero', fwhm=None, channels=None,
                  dim=None, device=None, level=None, stats=None, **kwargs):
    """Load an image and preprocess it as required

    Parameters
    ----------
    input : (C, *spatial) Tensor or MappedTensor or [sequence of] str
        Input image.
        Either a filename, or a mapped tensor, or a pre-loaded tensor
    mask : (C|1, *spatial) Tensor  or MappedTensor or str
        Input mask of voxels to include in the loss.
        Either a filename, or a mapped tensor, or a pre-loaded tensor
    label : bool, default=False
        Input image contains hard labels
    missing : [list of] int, default=0
        Values to consider as missing values in the input volume and mask out
    world : (D+1, D+1) tensor or str, optional
        Voxel-to-world matrix that takes precedence over whatever is
        read from disk. It describes the finest level of multiscale
        inputs, and is propagated to the level being read.
    affine : [sequence of] (D+1, D+1) tensor or str, optional
        A series of affine transforms that should be applied to the image.
    rescale : float or (float, float), default=(0, 0.95)
        Rescale intensities so that these quantiles map to (0, 1)
    pad : [sequence of] int or float, optional
        Pad the volume by this amount.
        If last element is "mm", values are in mm and converted to voxels.
    bound : [sequence of] str
        Boundary conditions
    fwhm : [sequence of] float
        Smooth the volume with a Gaussian kernel of that FWHM.
        If last element is "mm", values are in mm and converted to voxels.
    channels : [sequence of] int or range or slice
        Channels to load
    dim : int, optional
        Number of spatial dimensions
    device : torch.device
        Move data to this device
    level : int, optional
        Native (on-disk) pyramid level to read, for multiscale inputs
        (e.g., OME-Zarr). Default: the finest level.
    stats : dict, optional
        Statistics shared across calls (e.g., across the levels of a
        pyramid): the intensity range used for rescaling (`'rescale'`)
        and the label values (`'labels'`). Values already in the
        dictionary are used; missing ones are computed and stored.

    Returns
    -------
    dat : (C, *spatial) tensor
        Loaded and preprocessed data
    mask : (C|1, *spatial) tensor
        Mask of voxels to include
    affine : (D+1, D+1) tensor
        Orientation matrix

    """
    dat, mask0, affine0 = load_image(input, dim=dim, device=device,
                                     label=label, missing=missing,
                                     channels=channels, level=level,
                                     stats=stats)

    # if not torch.is_tensor(input):
    #     dat, mask0, affine0 = load_image(input, dim=dim, device=device,
    #                                      label=label, missing=missing,
    #                                      channels=channels)
    # else:
    #     dat = input
    #     if channels is not None:
    #         channels = make_list(channels)
    #         channels = [
    #             list(c) if isinstance(c, range) else
    #             list(range(len(dat)))[c] if isinstance(c, slice) else
    #             c for c in channels
    #         ]
    #         if not all([isinstance(c, int) for c in channels]):
    #             raise ValueError('Channel list should be a list of integers')
    #     dat = dat[channels]
    #     mask0 = torch.isfinite(dat)
    #     dat = dat.masked_fill(~mask0, 0)
    #     affine0 = spatial.affine_default(dat.shape[1:])

    dim = dat.dim() - 1

    # load user-defined mask
    if mask is not None:
        mask1 = mask0
        mask_level = level if native_levels(mask) else None
        mask0, _, mask_affine = load_image(mask, dim=dim, device=device,
                                           missing=None, level=mask_level,
                                           rand=False)
        if (mask_level is None and level is not None and
                mask0.shape[-dim:] != dat.shape[-dim:]):
            # single-resolution mask, multiscale image: resample the mask
            # onto the grid of the level being read
            mask0 = _resample(mask0, mask_affine, affine0, dat.shape[-dim:])
        if mask0.shape[-dim:] != dat.shape[-dim:]:
            raise ValueError('Mask should have the same shape as the image. '
                             f'Got {mask0.shape[-dim:]} and {dat.shape[-dim:]}')
        if mask1 is not None:
            mask0 = mask0 * mask1
        del mask1

    # overwrite orientation matrix
    # (`world` describes the finest level: propagate it to `level`)
    if world is not None:
        if level is not None and not torch.is_tensor(input):
            affine0 = level_affine(input, level, world)
        elif isinstance(world, str):
            affine0 = io.transforms.map(world).fdata().squeeze()
        else:
            affine0 = world
        affine0 = affine0.to(dat.device, torch.float32)

    # apply input affines
    if not torch.is_tensor(affine) and not affine:
        affine = []
    affine = make_list(affine)
    for transform in affine:
        if isinstance(transform, str):
            transform = io.transforms.map(transform).fdata().squeeze()
        affine0 = spatial.affine_lmdiv(transform.to(affine0), affine0)

    # rescale intensities
    rescale = make_list(rescale)
    if not label and any(rescale):
        if stats is not None and 'rescale' in stats:
            mn, mx = stats['rescale']
            dat = dat.sub_(mn).div_(mx - mn)
        else:
            dat, mn, mx = rescale_image(dat, rescale, return_range=True)
            if stats is not None:
                stats['rescale'] = (mn, mx)

    # pad image
    if pad:
        pad = make_list(pad)
        if isinstance(pad[-1], str):
            *pad, unit = pad
        else:
            unit = 'vox'
        pad = make_list(pad, dim)
        if unit == 'mm':
            voxel_size = spatial.voxel_size(affine0)
            pad = torch.as_tensor(pad, **utils.backend(voxel_size))
            pad = pad / voxel_size
            pad = pad.floor().int().tolist()
        elif unit in ('%', 'pct'):
            pad = [int(pymath.ceil(p * s / 100)) for p, s in zip(pad, dat.shape[1:])]
        else:
            pad = [int(p) for p in pad]
        if any(pad):
            affine0, _ = spatial.affine_pad(affine0, dat.shape[-dim:], pad,
                                            side='both')
            dat = utils.pad(dat, pad, side='both', mode=bound)
            if mask0 is not None:
                mask0 = utils.pad(mask0, pad, side='both', mode=bound)

    # smooth image
    if fwhm:
        fwhm = make_list(fwhm)
        if isinstance(fwhm[-1], str):
            *fwhm, unit = fwhm
        else:
            unit = 'vox'
    # FWHM = 0 (the CLI default) is not a no-op in `spatial.smooth`
    # (it leaks ~1e-7 into neighbours): skip it
    if fwhm and any(float(f) for f in fwhm):
        if unit == 'mm':
            voxel_size = spatial.voxel_size(affine0)
            fwhm = torch.as_tensor(fwhm, **utils.backend(voxel_size))
            fwhm = fwhm / voxel_size
        dat = spatial.smooth(dat, dim=dim, fwhm=fwhm, bound=bound)

    return dat, mask0, affine0


def prepare_pyramid_levels(images, levels, dim=None, **opt):
    """
    For each loss, compute the pyramid levels of `fix` and `mov` that
    must be computed.

    Parameters
    ----------
    images : [list of] str or MappedArray or tensor or (tensor, tensor)
        images
    dim : int, optional
        Number of spatial dimensions
    min_size, max_size : int, optional
        Minimum and maximum acceptable size, in voxels
    min_vx, max_vx : float
        Minimum and maximum acceptable voxel size, in mm

    Returns
    -------
    levels : [list of] list[int]
        Level to compute in the fixed and moving image for each global
        pyramid level

    """
    if not images:
        return [] if isinstance(images, (list, tuple)) else None

    if not levels:
        if isinstance(images, (list, tuple)):
            return [None] * len(images)
        else:
            return None

    vxs = []
    shapes = []
    for image in images:
        if torch.is_tensor(image):
            dat = image
            dim = dim or dat.ndim
            if dat.ndim == dim:
                dat = dat[None]
            affine = spatial.affine_default(dat.shape[-dim:])
        elif isinstance(image, (list, tuple)):
            dat, affine = image
        elif not isinstance(image, io.MappedArray):
            dat, affine = map_image(image, dim=dim)
        else:
            affine = image.affine
            dat = image
        if affine.dim() > 2:
            affine = affine[0]
        dim = dat.ndim - 1
        vx = spatial.voxel_size(affine).tolist()
        shape = dat.shape[-dim:]
        vxs.append(vx)
        shapes.append(shape)

    return pyrutils.pyramid_levels(vxs, shapes, levels, **opt)


def map_image(fnames, dim=None, channels=None, level=None):
    """Map an ND image from disk

    Parameters
    ----------
    fnames : [sequence of] str
        Input filenames. If multiple filenames are provided, they
        should map to volumes tht have the same spatial shape (and
        same orientation matrix) and will be considered as different
        channels.
    dim : int, optional
        Number of spatial dimensions.
        By default, try to guess form the orientation matrix.
    channels : [sequence of] int or range or slice, optional
        Channels to load
    level : int, optional
        Native (on-disk) pyramid level to map, for multiscale inputs.
        Default: the finest level.

    Returns
    -------
    image : (C, *spatial) MappedTensor
        A MappedTensor with channels in the first dimension
    affine: (D+1, D+1) tensor
        Orientation matrix
    """
    fnames = make_list(fnames)
    affine = None
    imgs = []
    for fname in fnames:
        img = _map_level(fname, level)
        if affine is None:
            affine = img.affine
        if dim is None:
            dim = img.affine.shape[-1] - 1
        while len(img.shape) > dim and img.shape[dim] == 1:
            img = img.squeeze(dim)
        if img.dim > dim:
            img = img.movedim(-1, 0)
        else:
            img = img[None]
        img = img.unsqueeze(-1, dim + 1 - img.dim)
        if img.dim > dim + 1:
            raise ValueError(f'Don\'t know how to deal with an image of '
                             f'shape {tuple(img.shape)}')
        imgs.append(img)
        del img
    imgs = io.cat(imgs, dim=0)

    # select a subset of channels
    if channels is not None:
        channels = make_list(channels)
        channels = [
            list(c) if isinstance(c, range) else
            list(range(len(imgs)))[c] if isinstance(c, slice) else
            c for c in channels
        ]
        channels = flatten(channels)
        if not all([isinstance(c, int) for c in channels]):
            raise ValueError(
                'Channel list should be a list of integers but received:',
                channels
            )
        imgs = io.stack([imgs[c] for c in channels])

    return imgs, affine


def load_image(input, dim=None, device=None, label=False, missing=0,
               channels=None, level=None, stats=None, rand=True):
    """
    Load a N-D image from disk

    Parameters
    ----------
    input : (C, *spatial) Tensor or MappedTensor or [sequence of] str
        Either a filename, or a mapped tensor, or a pre-loaded tensor
    dim : int, optional
        Number of spatial dimensions.
        By default, try to guess form the orientation matrix.
    device : torch.device, default='cpu'
        Device on which to load the data
    label : bool, default=False
        Whether the tensor contains a volume of hard labels
    missing : [sequence of] int
        Values to consider missing and that will be masked out.
    channels : [sequence of] int or range or slice, optional
        Channels to load
    level : int, optional
        Native (on-disk) pyramid level to load, for multiscale inputs.
    stats : dict, optional
        If `label is True`, the label values are read from (or stored in)
        `stats['labels']`, so that all levels of a pyramid share them.

    Returns
    -------
    dat : (C, *spatial) tensor
        Image
    mask : (C, *spatial) tensor
        Mask of voxels to include
    affine: (D+1, D+1) tensor
        Orientation matrix
    """
    if not torch.is_tensor(input):
        dat, affine = map_image(input, dim, channels=channels, level=level)
    else:
        dat, affine = input, spatial.affine_default(input.shape[1:])

        if channels is not None:
            channels = make_list(channels)
            channels = [
                list(c) if isinstance(c, range) else
                list(range(len(dat)))[c] if isinstance(c, slice) else
                c for c in channels
            ]
            if not all([isinstance(c, int) for c in channels]):
                raise ValueError('Channel list should be a list of integers')
            dat = dat[channels]

    if label:
        dtype = dat.dtype
        if isinstance(dtype, (list, tuple)):
            dtype = dtype[0]
        dtype = dtypes.as_torch(dtype, upcast=True)
        if torch.is_tensor(dat):
            dat0 = dat[0]
        else:
            dat0 = dat.data(device=device, dtype=dtype)[0]  # assume single channel
        if label is True and stats is not None and 'labels' in stats:
            label = stats['labels']
        if label is True:
            label = dat0.unique(sorted=True)
            label = label[label != 0].tolist()
            if stats is not None:
                stats['labels'] = label
        dat = torch.zeros([len(label), *dat0.shape], device=device)
        for i, l in enumerate(label):
            dat[i] = dat0 == l
        mask = None
    else:
        if torch.is_tensor(dat):
            if missing is not None:
                mask = utils.isin(dat, make_list(missing))
                dat = dat.to(torch.float32).masked_fill(mask, float('nan'))
        else:
            dat = dat.fdata(device=device, rand=rand, missing=missing)
        mask = torch.isfinite(dat)
        mask = mask.all(dim=0)
        dat.masked_fill_(~mask, 0)
    affine = affine.to(dat.device, torch.float32)
    return dat, mask, affine


def rescale_image(dat, quantiles=0.95, return_range=False):
    """Rescale an image (in-place) between (0, 1) based on two quantiles

    Parameters
    ----------
    dat : (C, *shape) tensor
        Input image
    quantiles : float or (float, float)
    return_range : bool, default=False
        Also return the intensities that were mapped to (0, 1)

    Returns
    -------
    dat : (C, *shape) tensor
    mn, mx : (C, *ones) tensor, if `return_range`

    """
    dim = dat.dim() - 1
    quantiles = utils.make_vector(quantiles).tolist()
    if len(quantiles) == 0:
        mn = 0
        mx = 95
    elif len(quantiles) == 1:
        mn = 0
        mx = quantiles[0]
    else:
        mn, mx = quantiles
    mn, mx = mn / 100, mx / 100
    mn, mx = utils.quantile(dat, (mn, mx), dim=range(-dim, 0),
                            keepdim=True, bins=1024).unbind(-1)
    dat = dat.sub_(mn).div_(mx - mn)
    if return_range:
        return dat, mn, mx
    return dat


def auto_bins(nvox, nclasses=16, max_bins=256, min_count=5):
    """Number of fixed bins J for a joint histogram with K classes

    The joint histogram has J*K cells and is estimated from N voxels.
    We keep the expected count per cell, N / (J*K), at least `min_count`
    (the usual rule of thumb for a chi-square/multinomial estimate,
    default 5), so that it does not overfit when N is small (e.g., on
    coarse pyramid levels):

        J = clip(floor(N / (min_count * K)), 2, max_bins)

    Parameters
    ----------
    nvox : int
        Number of (valid) voxels N
    nclasses : int, default=16
        Number of moving classes K
    max_bins : int, default=256
        Upper bound (the user value)
    min_count : float, default=5
        Minimum expected count per joint-histogram cell

    Returns
    -------
    nbins : int
    """
    nbins = int(float(nvox) // (min_count * max(int(nclasses), 1)))
    return max(2, min(int(max_bins), nbins))


def discretize_image(dat, nbins=256):
    """Discretize an image into a number of bins

    Parameters
    ----------
    dat : (C, *spatial) tensor[float, double]
        Input image
    nbins : int, default=256
        Number of bins

    Returns
    -------
    lab : (C, *spatial) tensor[long]
        Discretized image
    """
    dim = dat.dim() - 1
    mn, mx = utils.quantile(dat, (0.0005, 0.9995), dim=range(-dim, 0), keepdim=True).unbind(-1)
    dat = dat.sub_(mn).div_(mx - mn).clamp_(0, 1).mul_(nbins-1)
    dat = dat.long()
    return dat


def soft_quantize_image(dat, nbins=16):
    """Discretize an image into a number of soft bins using a Gaussian window

    Parameters
    ----------
    dat : (1, *spatial) tensor
        Input image
    nbins : int, default=16
        Number of bins

    Returns
    -------
    soft : (nbins, *spatial) tensor
        Soft-quantized image
    """
    dim = dat.dim() - 1
    dat = dat[0]
    mn, mx = utils.quantile(dat, (0.0005, 0.9995), dim=range(-dim, 0), keepdim=True).unbind(-1)
    dat = dat.sub_(mn).div_(mx - mn).clamp_(0, 1).mul_(nbins)
    centers = torch.linspace(0, nbins, nbins+1, **utils.backend(dat))
    centers = (centers[1:] + centers[:-1]) / 2
    centers = centers.flip(0)
    centers = centers[(Ellipsis,) + (None,) * dim]
    dat = (centers - dat).square().mul_(-2.355**2).exp_()
    dat /= dat.sum(0, keepdims=True)
    return dat


def _map_level(fname, level=None):
    """Map a file, bound to one of its native pyramid levels"""
    img = fname if isinstance(fname, io.MappedArray) else io.map(fname)
    if level is None:
        return img
    nb_levels = getattr(img, 'nb_levels', 1)
    if hasattr(img, 'level'):
        if not 0 <= level < nb_levels:
            raise ValueError(f'{fname} has {nb_levels} native level(s): '
                             f'cannot read level {level}.')
        return img.level(level)
    if level != 0:
        raise ValueError(f'{fname} is not a multiscale image: '
                         f'cannot read level {level}.')
    return img


def native_levels(fnames, dim=None):
    """Voxel size and spatial shape of each native level of a multiscale
    image (read from its metadata only, no data is loaded).

    Parameters
    ----------
    fnames : [sequence of] str or MappedArray
        Input file(s). Only the first one is inspected (all channels
        must share the same space).
    dim : int, optional
        Number of spatial dimensions

    Returns
    -------
    levels : list[(list[float], list[int])] or None
        None if the image does not have several native levels.

    """
    if isinstance(fnames, (list, tuple)):
        fnames = fnames[0] if fnames else None
    if fnames is None or torch.is_tensor(fnames):
        return None
    img = fnames if isinstance(fnames, io.MappedArray) else io.map(fnames)
    if not hasattr(img, 'level') or getattr(img, 'nb_levels', 1) < 2:
        return None
    levels = []
    for i in range(img.nb_levels):
        lvl = img.level(i)
        affine = lvl.affine
        ndim = dim or (affine.shape[-1] - 1)
        levels.append((spatial.voxel_size(affine).tolist()[:ndim],
                       list(lvl.shape[:ndim])))
    return levels


def level_affine(fnames, level, world=None):
    """Voxel-to-world matrix of a native pyramid level.

    Parameters
    ----------
    fnames : [sequence of] str
        Input file(s)
    level : int or None
        Native level
    world : (D+1, D+1) tensor or str, optional
        User-provided voxel-to-world matrix of the *finest* level, which
        overrides the one stored on disk. It is propagated to `level`
        through the on-disk relationship between the two levels.

    Returns
    -------
    affine : (D+1, D+1) tensor

    """
    fname = make_list(fnames)[0]
    affine = _map_level(fname, level).affine
    if world is not None:
        if isinstance(world, str):
            world = io.transforms.map(world).fdata().squeeze()
        affine0 = _map_level(fname, 0 if level is not None else None).affine
        world = world.to(affine0)
        affine = world.matmul(torch.linalg.solve(affine0, affine.to(affine0)))
    return affine


def _resample(dat, affine, target_affine, target_shape):
    """Resample a (C, *spatial) volume onto another voxel grid (linear)"""
    affine = affine.to(dat.device, torch.float64)
    target_affine = target_affine.to(dat.device, torch.float64)
    vox2vox = torch.linalg.solve(affine, target_affine)
    grid = spatial.affine_grid(vox2vox.to(torch.float32), target_shape)
    out = spatial.grid_pull(dat.to(torch.float32), grid, bound='zero',
                            extrapolate=False)
    return out.to(dat.dtype) if dat.dtype.is_floating_point else (out > 0.5)
