__all__ = ['warp_images']

from nitorch import io
from nitorch.core.py import fileparts, make_list
from nitorch.core import utils
from nitorch.core.struct import Structure
from nitorch import spatial
from . import objects, pairwise_preproc as preproc, utils as regutils
import torch
import os


def warp_images(fix, mov, affine=None, nonlin=None, dim=None, device=None, odir=None, verbose=True):
    """Warp and save the moving and fixed images from a loss object

    Parameters
    ----------
    fix, mov : dict or Structure with fields
        files : [list of] str
            Path to input images
        output : str
            Path to output moved (but not resliced) file
        resliced : str
            Path to output resliced file
        world : (D+1, D+1) tensor or str, optional
            Voxel-to-world matrix that takes precedence over whatever is
            read from disk.
        affine : [sequence of] (D+1, D+1) tensor or str, optional
            A series of affine transforms that should be applied to the image.
        bound : str, default='dct2'
            Boundary conditions for out-of-bound data
        extrapolate : bool, default=False
            Extrapolate out-of-bound data
        order : int, default=1
            Interpolation order
        level : int, optional
            Native level of a multiscale input to read and write.
            The orientation matrix of the target spaces is that of this
            level (if `world` is given, it describes the finest level and
            is propagated to this level).

    affine : objects.AffineModel, optional
        An affine transform (fitted using `PairwiseRegister`)
    nonlin : objects.NonlinModel, optional
        A non-linear transform (fitted using `PairwiseRegister`)
    dim : int, optional
        Number of spatial dimensions
    device : torch.device
        Device to use to perform the warping
    odir : str, optional
        Output directory
    verbose : bool, optional
        Whether to print progress messages. Default is True.

    """

    if isinstance(fix, dict):
        fix = dict(fix)
        fix.setdefault('world', None)
        fix.setdefault('affine', None)
        fix.setdefault('output', None)
        fix.setdefault('resliced', None)
        fix.setdefault('bound', 'dct2')
        fix.setdefault('extrapolate', False)
        fix.setdefault('label', False)
        fix.setdefault('order', 1)
        fix.setdefault('level', None)
        fix = Structure(fix)
    if isinstance(mov, dict):
        mov = dict(mov)
        mov.setdefault('world', None)
        mov.setdefault('affine', None)
        mov.setdefault('output', None)
        mov.setdefault('resliced', None)
        mov.setdefault('bound', 'dct2')
        mov.setdefault('extrapolate', False)
        mov.setdefault('label', False)
        mov.setdefault('order', 1)
        mov.setdefault('level', None)
        mov = Structure(mov)

    if not (mov.output or mov.resliced or fix.output or fix.resliced):
        return

    fix_level = getattr(fix, 'level', None)
    mov_level = getattr(mov, 'level', None)
    dat_fix, fix_affine = preproc.map_image(fix.files, dim=dim, level=fix_level)
    dat_mov, mov_affine = preproc.map_image(mov.files, dim=dim, level=mov_level)
    fix_affine = fix_affine.float()
    mov_affine = mov_affine.float()
    dim = dim or (fix.dim - 1)

    if affine:
        affine.to_(device)
        affine.clear_cache()
    if nonlin:
        nonlin.to_(device)
        nonlin.clear_cache()

    if fix.world:  # overwrite orientation matrix
        fix_affine = preproc.level_affine(fix.files, fix_level, fix.world).float()
    for transform in (fix.affine or []):
        transform = io.transforms.map(transform).fdata().squeeze()
        fix_affine = spatial.affine_lmdiv(transform, fix_affine)

    if mov.world:  # overwrite orientation matrix
        mov_affine = preproc.level_affine(mov.files, mov_level, mov.world).float()
    for transform in (mov.affine or []):
        transform = io.transforms.map(transform).fdata().squeeze()
        mov_affine = spatial.affine_lmdiv(transform, mov_affine)

    # moving
    if mov.output or mov.resliced:
        ifname = make_list(mov.files)[0]
        idir, base, ext, like = _output_parts(ifname)
        odir_mov = odir or idir or '.'

        dat = dat_mov.data(device=device) if mov.label else dat_mov.fdata(rand=True, device=device)
        image = objects.Image(dat, affine=mov_affine, bound=mov.bound,
                              extrapolate=mov.extrapolate)

        if mov.output:
            target_affine = mov_affine
            target_shape = image.shape
            if affine:
                # Keep the full affine in the output orientation matrix
                # (whatever its position), so that the residual warp
                # that is resampled is (close to) the identity.
                target_affine = spatial.affine_lmdiv(
                    _full_affine(affine), target_affine)

            fname = mov.output.format(dir=odir_mov, base=base, sep=os.path.sep, ext=ext)
            if verbose:
                print(f'Minimal reslice: {ifname} -> {fname} ...', end=' ')
            warped = warp_one_image(image, target_affine, target_shape,
                                    affine=affine, nonlin=nonlin,
                                    order=mov.order, label=bool(mov.label))
            save = io.save if mov.label else io.savef
            save(warped, fname, like=like, affine=target_affine)
            if verbose:
                print('done.')
            del warped

        if mov.resliced:
            target_affine = fix_affine
            target_shape = dat_fix.shape[1:]

            fname = mov.resliced.format(dir=odir_mov, base=base, sep=os.path.sep, ext=ext)
            if verbose:
                print(f'Full reslice: {ifname} -> {fname} ...', end=' ')
            warped = warp_one_image(image, target_affine, target_shape,
                                    affine=affine, nonlin=nonlin, reslice=True,
                                    order=mov.order, label=bool(mov.label))
            save = io.save if mov.label else io.savef
            save(warped, fname, like=like, affine=target_affine)
            if verbose:
                print('done.')
            del warped

    # fixed
    if fix.output or fix.resliced:
        ifname = make_list(fix.files)[0]
        idir, base, ext, like = _output_parts(ifname)
        odir_fix = odir or idir or '.'

        dat = dat_fix.data(device=device) if fix.label else dat_fix.fdata(rand=True, device=device)
        image = objects.Image(dat, affine=fix_affine, bound=fix.bound,
                              extrapolate=fix.extrapolate)

        if fix.output:
            target_affine = fix_affine
            target_shape = image.shape
            if affine:
                # Keep the full affine in the output orientation matrix
                # (whatever its position), so that the residual warp
                # that is resampled is (close to) the identity.
                target_affine = spatial.affine_matmul(
                    _full_affine(affine), target_affine)

            fname = fix.output.format(dir=odir_fix, base=base, sep=os.path.sep, ext=ext)
            if verbose:
                print(f'Minimal reslice: {ifname} -> {fname} ...', end=' ')
            warped = warp_one_image(image, target_affine, target_shape,
                                    affine=affine, nonlin=nonlin, backward=True,
                                    order=fix.order, label=bool(fix.label))
            save = io.save if fix.label else io.savef
            save(warped, fname, like=like, affine=target_affine)
            if verbose:
                print('done.')
            del warped

        if fix.resliced:
            target_affine = mov_affine
            target_shape = dat_mov.shape[1:]

            fname = fix.resliced.format(dir=odir_fix, base=base, sep=os.path.sep, ext=ext)
            if verbose:
                print(f'Full reslice: {ifname} -> {fname} ...', end=' ')
            warped = warp_one_image(image, target_affine, target_shape,
                                    affine=affine, nonlin=nonlin,
                                    backward=True, reslice=True,
                                    order=fix.order, label=bool(fix.label))
            save = io.save if fix.label else io.savef
            save(warped, fname, like=like, affine=target_affine)
            if verbose:
                print('done.')
            del warped


def _full_affine(affine):
    """Return the full affine (fixed world -> moving world) of a model.

    With `position='symmetric'`, `AffineModel.exp` returns the square
    root of the transform, so it is squared here.
    """
    aff = affine.exp(recompute=False, cache_result=True)
    if affine.position[0].lower() == 's':
        aff = aff.matmul(aff)
    return aff


def _output_parts(ifname):
    """Directory, base name and extension of the outputs of an input file,
    and the file whose header outputs should be modelled on.

    Writing Zarr stores is not supported: outputs of a (nifti-/OME-)Zarr
    input are written as NIfTI files (`<base>.nii.gz`, where `.nii`/`.ome`
    are stripped from the input's base name).
    """
    idir, base, ext = fileparts(ifname)
    like = ifname
    if ext.lower() == '.zarr':
        for sub in ('.nii', '.ome'):
            if base.lower().endswith(sub):
                base = base[:-len(sub)]
        ext, like = '.nii.gz', None
    return idir, base, ext, like


def _almost_identity(aff):
    """Return True if an affine is almost the identity matrix"""
    return torch.allclose(aff, torch.eye(*aff.shape, **utils.backend(aff)))


def warp_one_image(image, target, shape=None, affine=None, nonlin=None,
                   backward=False, reslice=False, order=1, label=False):
    """Returns the warped image, with channel dimension last

    Parameters
    ----------
    image : objects.Image
        Image to warp
    target : (D+1, D+1) tensor
        Orientation matrix of the target space
    shape : list[int]
        Spatial shape of the target space
    affine : objects.AffineModel, optional
        An affine transform (fitted using `PairwiseRegister`)
    nonlin : objects.NonlinModel, optional
        A non-linear transform (fitted using `PairwiseRegister`)
    backward : bool, default=False
        Whether to apply the transform backward (moving to fixed)
    reslice : bool, default=False
        Whether to reslice to the target grid, or keep the input grid.
    order : int, default=1
        Interpolation order.
    label : bool, default=False
        Whether the image is a label map. Intensity images are
        prefiltered (spline interpolation); label maps (or integer
        data) are not.

    Returns
    -------
    warped : (*spatial, C) tensor
        Warped image

    """
    # build transform
    aff_right = target
    aff_left = spatial.affine_inv(image.affine)
    aff = None
    if affine:
        # exp = affine.iexp if backward else affine.exp
        exp = affine.exp
        aff = exp(recompute=False, cache_result=True)
        if backward:
            aff = spatial.affine_inv(aff)
    if nonlin:
        if affine:
            if affine.position[0].lower() in ('ms' if backward else 'fs'):
                aff_right = spatial.affine_matmul(aff, aff_right)
            if affine.position[0].lower() in ('fs' if backward else 'ms'):
                aff_left = spatial.affine_matmul(aff_left, aff)
        exp = nonlin.iexp if backward else nonlin.exp
        phi = exp(recompute=False, cache_result=True)
        aff_left = spatial.affine_matmul(aff_left, nonlin.affine)
        aff_right = spatial.affine_lmdiv(nonlin.affine, aff_right)
        if _almost_identity(aff_right) and nonlin.shape == shape:
            phi = nonlin.add_identity(phi)
        else:
            tmp = spatial.affine_grid(aff_right.to(phi), shape)
            phi = regutils.smart_pull_grid(phi, tmp).add_(tmp)
            del tmp
        if not _almost_identity(aff_left):
            phi = spatial.affine_matvec(aff_left.to(phi), phi)
    else:
        # no nonlin: single affine even if position == 'symmetric'
        if reslice:
            if aff is None:
                aff = torch.eye(len(aff_right), **utils.backend(aff_right))
            elif affine.position[0].lower() == 's':
                # symmetric: `exp` returns the square root of the transform
                aff = aff.matmul(aff)
            aff = spatial.affine_matmul(aff, aff_right)
            aff = spatial.affine_matmul(aff_left, aff)
            phi = spatial.affine_grid(aff, shape)
        else:
            phi = None

    # warp image
    if phi is not None:
        prefilter = not label and image.dat.dtype.is_floating_point
        warped = regutils.smart_pull(image.dat, phi, bound=image.bound,
                                     extrapolate=image.extrapolate,
                                     interpolation=order,
                                     prefilter=prefilter)
    else:
        warped = image.dat

    # write to disk
    if len(warped) == 1:
        warped = warped[0]
    else:
        warped = utils.movedim(warped, 0, -1)
    return warped
