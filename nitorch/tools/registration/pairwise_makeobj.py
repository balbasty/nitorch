__all__ = ['make_image', 'make_multiscale_image', 'make_loss',
           'make_affine', 'make_affine_2d', 'make_affine_optim',
           'make_nonlin', 'make_nonlin_2d', 'make_nonlin_optim']

import torch
from nitorch import spatial, io
from nitorch.core.py import make_list
from nitorch.core import utils
from . import losses, objects, optim as opt
from .pairwise_preproc import (
    soft_quantize_image, discretize_image, preproc_image, auto_bins,
    native_levels)


def make_image(dat, mask=None, affine=None,
               pyramid=0, pyramid_method='gaussian',
               discretize=False, soft=False, mind=None,
               bound='zero', extrapolate=False, **kwargs):
    """Create an image pyramid (eventually with a single level)

    Parameters
    ----------
    dat : (C, *spatial) tensor
        Input image
    mask : (C|1, *spatial) tensor, optional
        Mask of voxels to include
    affine : (D+1, D+1) tensor, optional
        Orientation matrix
    pyramid : [sequence of] int, default=[0]
        Pyramid level to compute
    pyramid_method : {'gauss', 'average', 'median', 'stride'}, default='gauss'
        Method used to compute the pyramid
    discretize : int or 'auto' or ('auto', [max_bins], [nclasses]), optional
        Discretize the image at each level into this many bins.
        With 'auto', the number of bins is chosen per pyramid level
        from the number of valid voxels N at that level (see
        `auto_bins`): J = clip(N // (5 * nclasses), 2, max_bins),
        with default max_bins=256 and nclasses=16.
    soft : bool, default=False
        Use soft discretization instead of hard discretization
    mind : pair(float, int), optional
        Compute MIND features at each pyramid level.
        First parameter is the FWHM (default = 1)
        Second parameter is the radius (default = 0 = first-ring neighbors)
    bound : [sequence of] str
        Boundary conditions
    extrapolate : bool, default=True
        Extrapolate input data when sampling out-of-bound

    Returns
    -------
    image: ImagePyramid

    """
    pyramid = make_list(pyramid)

    if isinstance(dat, objects.ImagePyramid):
        # pyramid already built (e.g., from native levels): only compute
        # features / discretize
        return _postproc_pyramid(dat, discretize=discretize, soft=soft,
                                 mind=mind)

    if isinstance(dat, (str, io.MappedArray)):
        dat, mask0, aff0 = preproc_image(dat, **kwargs, bound=bound)
        if mask is None:
            mask = mask0
        if affine is None:
            affine = aff0
        del mask0, aff0

    dim = dat.dim() - 1
    is_label = not dat.dtype.is_floating_point
    if affine is None:
        affine = spatial.affine_default(dat.shape[1:])

    image = objects.ImagePyramid(
        dat,
        levels=pyramid,
        affine=affine,
        dim=dim,
        bound=bound,
        mask=mask,
        extrapolate=extrapolate,
        method=pyramid_method
    )
    return _postproc_pyramid(image, discretize=discretize, soft=soft,
                             mind=mind)


def _postproc_pyramid(image, discretize=False, soft=False, mind=None):
    """Compute MIND features and/or discretize each level of a pyramid"""
    dim = image[0].dim
    is_label = not image[0].dat.dtype.is_floating_point
    nb_channels = len(image[0].dat)

    mind = [] if mind is False else [1, 2] if mind is True else mind
    mind = make_list(mind or [])
    if mind:
        fwhm, radius = make_list(mind, 2, default=2)
        for level in image:
            level.preview = level.dat
            level.dat = spatial.rmind(level.dat, dim=dim,
                                     radius=int(radius), fwhm=fwhm,
                                     bound=level.bound)
            level.dat = utils.movedim(level.dat, -1, 0)
            level.dat = level.dat.reshape([-1, *level.shape])

    if discretize:
        auto = None
        if isinstance(discretize, str) or isinstance(discretize, (list, tuple)):
            auto = make_list(discretize)
            if auto[0] != 'auto':
                raise ValueError(f'Unknown discretize value: {discretize}')
            auto = auto[1:]
            max_bins = int(auto[0]) if len(auto) > 0 and auto[0] else 256
            nclasses = int(auto[1]) if len(auto) > 1 and auto[1] else 16
            auto = (max_bins, nclasses)

        def nbins_at(level):
            if auto is None:
                return discretize
            valid = torch.isfinite(level.dat).all(0)
            mask = getattr(level, 'mask', None)
            if mask is not None:
                mask = mask > 0
                if mask.dim() == level.dat.dim():
                    mask = mask.all(0)
                valid = valid & mask
            return auto_bins(int(valid.sum()), auto[1], auto[0])

        if soft:
            if nb_channels > 1:
                raise ValueError('Cannot soft-quantize a multi-channel image')
            for level in image:
                level.preview = level.dat
                level.dat = soft_quantize_image(level.dat, nbins_at(level))
        elif not is_label:
            for level in image:
                level.preview = level.dat
                level.dat = discretize_image(level.dat, nbins_at(level))
    return image


def _per_level(value, scale):
    """Convert a pad/fwhm option, given in voxels of the finest level or in
    mm, into voxels of a level whose voxels are `scale` times larger"""
    value = make_list(value)
    if not any(v for v in value if not isinstance(v, str)):
        return value
    *value, unit = value if isinstance(value[-1], str) else (*value, 'vox')
    if unit in ('%', 'pct'):
        return [*value, unit]
    if unit == 'mm':
        return [*value, unit]  # converted by preproc_image, per level
    value = make_list(value, len(scale))
    return [v / s for v, s in zip(value, scale)]


def make_multiscale_image(files, pyramid=0, pyramid_method='gaussian',
                          mask=None, world=None, affine=None, pad=None,
                          fwhm=None, bound='zero', extrapolate=False,
                          discretize=False, soft=False, mind=None,
                          dim=None, device=None, **kwargs):
    """Create an image pyramid from the native levels of a multiscale file.

    Only the native levels that are needed are read from disk: the
    requested native levels, and, if levels coarser than the coarsest
    native one are requested, the coarsest native level (from which they
    are computed by binning). In particular, the finest level is only
    read if it is requested.

    Each native level keeps its own voxel-to-world matrix, so that
    pyramids with non-standard downsampling factors or offsets are
    handled correctly. Pad and smoothing options (in voxels of the finest
    level) are converted to the voxels of each level; intensity rescaling
    and label values are computed once (on the finest level read) and
    shared by all levels.

    Parameters
    ----------
    files : [sequence of] str
        Input file(s), with native levels.
    pyramid : [sequence of] int
        Pyramid levels to build. Level `i < N` is native level `i`, level
        `N + j` (with N native levels) is the coarsest native level
        downsampled `j + 1` times.
    pyramid_method : {'gauss', 'average', 'median', 'stride'}
        Method used to compute levels beyond the native ones
    mask, world, affine, pad, fwhm, bound, ...
        Same as `preproc_image`/`make_image`, with `world` describing the
        finest level.

    Returns
    -------
    image : ImagePyramid

    """
    pyramid = make_list(pyramid)
    native = native_levels(files, dim)
    nb_native = len(native)
    vx0 = native[0][0]
    needed = sorted(set(
        [l for l in pyramid if l < nb_native] +
        ([nb_native - 1] if any(l >= nb_native for l in pyramid) else [])
    ))

    stats = {}
    loaded = {}
    for level in needed:
        scale = [v / v0 for v, v0 in zip(native[level][0], vx0)]
        dat, mask_level, aff = preproc_image(
            files, mask=mask, world=world, affine=affine,
            pad=_per_level(pad, scale) if pad else pad,
            fwhm=_per_level(fwhm, scale) if fwhm else fwhm,
            bound=bound, dim=dim, device=device, level=level,
            stats=stats, **kwargs)
        loaded[level] = objects.Image(dat, aff, mask=mask_level, bound=bound,
                                      extrapolate=extrapolate)

    computed = sorted(set(l - nb_native + 1 for l in pyramid
                          if l >= nb_native))
    if computed:
        coarsest = loaded[nb_native - 1]
        sub = objects.ImagePyramid(
            coarsest.dat, levels=computed, affine=coarsest.affine,
            mask=coarsest.mask, bound=bound, extrapolate=extrapolate,
            method=pyramid_method)
        for j, img in zip(computed, sub):
            loaded[nb_native - 1 + j] = img

    image = objects.ImagePyramid([loaded[l] for l in pyramid])
    return _postproc_pyramid(image, discretize=discretize, soft=soft,
                             mind=mind)


def make_affine(basis='rigid', position='symmetric', penalty=None, init=None,
                samples=None):
    """Build an AffineModel object

    Parameters
    ----------
    basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}, default='rigid'
        Affine basis name
    position : {'moving', 'fixed', 'symmetric'}, default='symmetric'
        Where the affine sits in the forward (fixed-to-moving) model.
        If 'moving', the model is A(phi(x)); if 'fixed', it is phi(A(x));
        if 'symmetric', half of the affine is on each side,
        A^(1/2)(phi(A^(1/2)(x))), which makes the model symmetric.
        The loss is always computed in fixed space (and also in moving
        space if the loss is symmetric), whatever the position.
    penalty : float or list[float] or dict, optional
        Precision of a Gaussian prior on the Lie parameters
        (see `objects.AffineModel`). A float lambda gives the penalty
        1/2 lambda ||q||^2. None or 0: no penalty.
    init : str | MappedAffine | (4, 4) tensor
        Initial affine
    samples : int, optional
        Number of fixed voxels on which the data terms of an affine-only
        fit are evaluated (see `objects.AffineModel`). None: all voxels.

    Returns
    -------
    affine : objects.AffineModel

    """
    if not basis:
        return None
    if basis is True:
        basis = 'rigid'
    if init is not None:
        if isinstance(init, str):
            init = io.map(init)
        if isinstance(init, io.transforms.MappedAffine):
            init = init.fdata().squeeze()
        if init.dim() > 1:
            init, _ = spatial.affine_parameters(init, basis)
    return objects.AffineModel(basis, position=position, penalty=penalty,
                               dat=init, samples=samples)


def make_affine_2d(plane, affine_ref, basis='rigid', position='symmetric',
                   penalty=None, init=None, samples=None):
    """Build an Affine2dModel object

    An Affine2dModel represents an in-plane affine within a 3D space.
    The plane in which it lies is defined by an orientation matrix
    (that maps from a space in which the plane is a canonical axis to
    the "world" space) and an axis name.

    Parameters
    ----------
    plane : int or {'LR', 'IS', 'AP'}
        Plane in which the 2D transform lives.
    affine_ref : (D+1, D+1) tensor
        Orientation matrix of the reference space
    basis : {'translation', 'rotation', 'rigid', 'similitude', 'affine'}, default='rigid'
        Affine basis name
    position : {'moving', 'fixed', 'symmetric'}, default='symmetric'
        Where the affine sits in the forward (fixed-to-moving) model.
        If 'moving', the model is A(phi(x)); if 'fixed', it is phi(A(x));
        if 'symmetric', half of the affine is on each side,
        A^(1/2)(phi(A^(1/2)(x))), which makes the model symmetric.
        The loss is always computed in fixed space (and also in moving
        space if the loss is symmetric), whatever the position.

    samples : int, optional
        Number of fixed voxels on which the data terms of an affine-only
        fit are evaluated (see `objects.AffineModel`). None: all voxels.

    Returns
    -------
    affine : objects.AffineModel

    """
    if not basis:
        return None
    if basis is True:
        basis = 'rigid'
    obj = objects.Affine2dModel(basis, plane=plane, ref_affine=affine_ref,
                                position=position, penalty=penalty,
                                samples=samples)
    if init is not None:
        if isinstance(init, str):
            init = io.map(init)
        if isinstance(init, io.transforms.MappedAffine):
            init = init.fdata().squeeze()
        if init.dim() > 1:
            obj.set_dat()
            rot = obj.rotation.to(init)
            init = rot.T @ init @ rot
            init, _ = spatial.affine_parameters(init, obj.basis.to(init))
        obj.set_dat(init)
    return obj


def make_nonlin(shape_or_init=None, model='svf', affine=None, voxel_size=None,
                pad=None, factor=1, penalty=None, device=None, **kwargs):
    """Build an NonlinModel object

    Parameters
    ----------
    shape or init : list[int] or list[objects.Image] or str or MappedArray
        Shape or a list of images from which to compute a mean space.
        If a str or MappedArray, read from file
    model : {'smalldef', 'svf', 'shoot'}, default='svf'
        Nonlinear model name
    affine : (D+1, D+1) tensor, optional
        Orientation matrix of the nonlinear space
    voxel_size : [list of] float, optional
        Voxel size of the nonlinear space
    pad : [list of] int or float, optional
    penalty : dict, optional
    device : torch.device, optional

    Returns
    -------
    nonlin : objects.NonlinModel

    """
    if not model:
        return None

    if kwargs.get('shape', None) is not None:
        shape_or_init = kwargs.pop('shape')
    elif kwargs.get('init', None) is not None:
        shape_or_init = kwargs.pop('init')

    if shape_or_init is None:
        raise ValueError('`shape` or `init` required')

    # check if file provided
    if isinstance(shape_or_init, str):
        shape_or_init = io.map(shape_or_init)

    if isinstance(shape_or_init, io.MappedArray):
        vel = shape_or_init.fdata(device=device)
        if vel.shape[3:4] == (1,):
            # unused time axis in some niftis
            vel = vel.squeeze(3)
        if vel.shape[-1] != (vel.ndim-1):
            # This assumes we only care about the space of the input
            vel = vel.new_zeros(vel.shape + (len(vel.shape),))
        if vel.shape[-1] not in (2, 3):
            raise ValueError("Expected a 2D or 3D displacement field")
        vel = objects.Displacement(vel, affine=shape_or_init.affine)

    else:
        shape = shape_or_init

        do_mean_space = isinstance(shape[0], objects.Image)
        dim = shape[0].dim if do_mean_space else len(shape)

        voxel_size = make_list(voxel_size or [])
        if voxel_size and isinstance(voxel_size[-1], str):
            *voxel_size, vx_unit = voxel_size
        else:
            vx_unit = 'mm'
        if voxel_size:
            voxel_size = make_list(voxel_size, dim)
        else:
            voxel_size = None

        pad = make_list(pad or [])
        if pad and isinstance(pad[-1], str):
            *pad, pad_unit = pad
        else:
            pad_unit = '%'
        if pad:
            pad = make_list(pad, dim)
        else:
            pad = None

        # build mean space
        if do_mean_space:
            space = objects.MeanSpace(shape,
                                      voxel_size=voxel_size, vx_unit=vx_unit,
                                      pad=pad, pad_unit=pad_unit)
        else:
            space = objects.Space(shape, affine, voxel_size)

        # allocate data
        vel = objects.Displacement(space.shape, affine=space.affine, device=device)

    # build model
    Model = objects.NonLinModel.subclass(model)
    if isinstance(factor, (list, tuple)):
        factor = factor[0]
    nonlin = Model(dat=vel, factor=factor, penalty=penalty, **kwargs)
    return nonlin


def make_nonlin_2d(plane, affine_ref, *args, **kwargs):
    """Build an Nonlin2dModel object

    An Nonlin2dModel represents nonlinear warp along a plane within a 3D space.
    The plane in which it lies is defined by an orientation matrix
    (that maps from a space in which the plane is a canonical axis to
    the "world" space) and an axis name.

    Parameters
    ----------
    plane : int or {'LR', 'IS', 'AP'}
        Plane in which the 2D transform lives.
    affine_ref : (D+1, D+1) tensor
        Orientation matrix of the reference space
    shape : list[int] or list[objects.Image]
        Shape or a list of images from which to compute a mean space.
    model : {'smalldef', 'svf', 'shoot'}, default='svf'
        Nonlinear model name
    affine : (D+1, D+1) tensor, optional
        Orientation matrix of the nonlinear space
    voxel_size : [list of] float, optional
        Voxel size of the nonlinear space
    padding : [list of] int or float, optional
    penalty : dict, optional
    device : torch.device, optional

    Returns
    -------
    nonlin : objects.Nonlin2dModel

    """
    nonlin = make_nonlin(*args, **kwargs)
    if not nonlin:
        return None
    nonlin = objects.Nonlin2dModel(nonlin, plane, affine_ref)
    return nonlin


# Default tolerances on the size of an accepted update (#266): RMS, over the
# (masked) voxels of the images the losses are evaluated on (the fixed
# images, and both images of symmetric losses), of the displacement it
# causes, each in the voxel coordinates of its own image at the current
# pyramid level. Deliberately conservative: they only stop runs whose
# updates have become negligible.
AFFINE_DISP_TOLERANCE = 1e-3
NONLIN_DISP_TOLERANCE = 1e-2


def make_affine_optim(optim=None, order=None, line_search='wolfe', lr=None,
                      max_iter=50, tolerance=1e-5, crit='diff',
                      disp_tolerance=None, **kwargs):
    """Build an Optimizer for the affine model

    Parameters
    ----------
    optim : {'gn', 'lbfgs', 'gd', 'cg', 'mom', 'nes', 'ogm', 'pow'}, optional
        Optimizer name. If None, use one automatically based on `order`
    order : {0, 1, 2}, optional
        Maximum differentiability order of the loss
    line_search : 'wolfe' or int, default='wolfe'
        Line search.
        If a number, use a backtracking line search with maximum this
        number of iterations.
        If 'wolfe' use a cubic line search until Wolfe conditions are
        satisfied.
    lr : float, optional
        Learning rate.
        By default: 1 for second order methods, 1e-3 for first order
        methods, and Powell's own default (0.02) for Powell.
    max_iter : int, default=50
        Maximum number of iterations
    tolerance : float, default=1e-5
        Tolerance for early stopping
    crit : {'diff', 'gain'}, default='diff'
        Stopping criterion
    disp_tolerance : float, default=AFFINE_DISP_TOLERANCE
        Tolerance for early stopping on the size of the accepted update:
        RMS of the displacement it causes over the images the losses are
        evaluated on, in their voxels (current pyramid level). 0 disables
        it. Iterations stop as soon as either tolerance is met.

    Keyword Parameters
    ------------------
    beta, if 'cg' : {'fletcher_reeves', 'polak_ribiere', 'hestenes_stiefel', 'dai_yuan'}
    momentum, if 'mom' or 'nes' or 'ogm' : float
    auto_restart, if 'nes' or 'ogm' : bool
    relaxation, if 'ogm' : float
    marquardt, if 'gn' : float
    history, if 'lbfgs' : int

    Returns
    -------
    optim : objects.Optim

    """
    optim = (optim or '').lower()
    if not optim or optim == 'unset':
        order = order or 0
        if order >= 2:
            optim = 'gn'
        elif order == 1:
            optim = 'lbfgs'
        else:
            optim = 'pow'

    if optim == 'gd':
        affine_optim = opt.GradientDescent
    elif optim == 'cg' or optim.startswith('conj'):
        affine_optim = opt.ConjugateGradientDescent
    elif optim.startswith('mom'):
        affine_optim = opt.Momentum
    elif optim.startswith('nes'):
        affine_optim = opt.Nesterov
    elif optim == 'ogm':
        affine_optim = opt.OGM
    elif optim == 'gn' or optim.startswith('gauss') or optim.startswith('newt'):
        affine_optim = opt.GaussNewton
    elif optim == 'lbfgs':
        affine_optim = opt.LBFGS
    elif optim.startswith('pow'):
        affine_optim = opt.Powell
    elif optim == 'none':
        return None
    else:
        raise ValueError(optim)

    _rename_optim_kwargs(kwargs)
    if not lr and issubclass(affine_optim, opt.Powell):
        affine_optim = affine_optim(**kwargs)  # Powell's own default step
    else:
        lr = lr or (1 if issubclass(affine_optim, opt.SecondOrder) else 1e-3)
        affine_optim = affine_optim(lr, **kwargs)

    if line_search and not isinstance(affine_optim, (opt.Powell, opt.LBFGS)):
        affine_optim.search = line_search

    if disp_tolerance is None:
        disp_tolerance = AFFINE_DISP_TOLERANCE
    affine_optim.iter = opt.OptimIterator(max_iter=max_iter, tol=tolerance,
                                          stop=crit, disp_tol=disp_tolerance)
    return affine_optim


def make_nonlin_optim(optim=None, order=None, line_search='wolfe', lr=None,
                      max_iter=50, tolerance=1e-5, crit='diff',
                      disp_tolerance=None, nonlin=None, penalty=None, voxel_size=None,
                      preconditioner=None, **kwargs):
    """Build an Optimizer for the affine model

    Parameters
    ----------
    optim : {'gn', 'lbfgs', 'gd', 'cg', 'mom', 'nes', 'ogm', 'pow'}, optional
        Optimizer name. If None, use one automatically based on `order`
    order : {0, 1, 2}, optional
        Maximum differentiability order of the loss
    line_search : 'wolfe' or int, default='wolfe'
        Line search.
        If a number, use a backtracking line search with maximum this
        number of iterations.
        If 'wolfe' use a cubic line search until Wolfe conditions are
        satisfied.
    lr : float, optional
        Learning rate.
        By default: 1 for second order methods, 1e-3 for first order methods.
    max_iter : int, default=50
        Maximum number of iterations
    tolerance : float, default=1e-5
        Tolerance for early stopping
    crit : {'diff', 'gain'}, default='diff'
        Stopping criterion
    disp_tolerance : float, default=NONLIN_DISP_TOLERANCE
        Tolerance for early stopping on the size of the accepted update:
        RMS of the update of the displacement (smalldef) or velocity
        (svf, shoot: first-order estimate of the displacement change),
        over the images the losses are evaluated on, in their voxels
        (current pyramid level). 0 disables it. Iterations stop as soon
        as either tolerance is met.
    nonlin : NonlinModel, optional
        Nonlinear model, from which the penalty, voxel size and
        preconditioner can be guessed.
    penalty : dict, default=`nonlin.penalty`
    voxel_size : dict, default=`nonlin.voxel_size`
    preconditioner : callable, default=`nonlin.greens_apply`
        Preconditioner for 1st order methods.
        It is advised to use `nonlin.greens_apply`

    Keyword Parameters
    ------------------
    beta, if 'cg' : {'fletcher_reeves', 'polak_ribiere', 'hestenes_stiefel', 'dai_yuan'}
    momentum, if 'mom' or 'nes' or 'ogm' : float
    auto_restart, if 'nes' or 'ogm' : bool
    relaxation, if 'ogm' : float
    fmg, if 'gn' : bool
    solver, if 'gn' : {'cg', 'relax'}
    marquardt, if 'gn' : float
    sub_iter, if 'gn' : int
    history, if 'lbfgs' : int

    Returns
    -------
    optim : objects.Optim

    """
    optim = (optim or '').lower()
    if not optim or optim == 'unset':
        order = order or 0
        if order >= 2:
            optim = 'gn'
        elif order == 1:
            optim = 'lbfgs'
        else:
            optim = 'pow'

    if nonlin:
        preconditioner = preconditioner or nonlin.greens_apply
        penalty = penalty or dict(nonlin.penalty)
        penalty['voxel_size'] = voxel_size or nonlin.voxel_size
        if 'factor' not in penalty:
            penalty['factor'] = nonlin.factor

    if optim == 'gd':
        nonlin_optim = opt.GradientDescent
    elif optim == 'cg' or optim.startswith('conj'):
        nonlin_optim = opt.ConjugateGradientDescent
    elif optim.startswith('mom'):
        nonlin_optim = opt.Momentum
    elif optim.startswith('nes'):
        nonlin_optim = opt.Nesterov
    elif optim == 'ogm':
        nonlin_optim = opt.OGM
    elif optim == 'gn' or optim.startswith('gauss') or optim.startswith('newt'):
        fmg = kwargs['fmg'] = kwargs.pop('fmg', 2)
        kwargs['max_iter'] = kwargs.pop('sub_iter', None) or (2 if fmg else 16)
        solver = kwargs.pop('solver', 'cg')
        kwargs['penalty'] = penalty
        nonlin_optim = opt.GridCG if solver == 'cg' else opt.GridRelax
    elif optim == 'lbfgs':
        nonlin_optim = opt.LBFGS
    elif optim.startswith('pow'):
        nonlin_optim = opt.Powell
    elif optim == 'none':
        return None
    else:
        raise ValueError(optim)

    lr = lr or (1 if issubclass(nonlin_optim, opt.SecondOrder) else 1e-3)
    _rename_optim_kwargs(kwargs)
    nonlin_optim = nonlin_optim(lr, **kwargs)

    if preconditioner and isinstance(nonlin_optim, opt.FirstOrder):
        nonlin_optim.preconditioner = preconditioner

    if line_search and not isinstance(nonlin_optim, (opt.Powell, opt.LBFGS)):
        nonlin_optim.search = line_search

    if disp_tolerance is None:
        disp_tolerance = NONLIN_DISP_TOLERANCE
    nonlin_optim.iter = opt.OptimIterator(max_iter=max_iter, tol=tolerance,
                                          stop=crit, disp_tol=disp_tolerance)
    return nonlin_optim


def _rename_optim_kwargs(kwargs):
    """Map command-line option names to optimizer arguments (in-place)"""
    if 'restart' in kwargs:
        kwargs['auto_restart'] = kwargs.pop('restart')
    if 'relax' in kwargs:
        kwargs['relaxation'] = kwargs.pop('relax')
    return kwargs


def make_loss(loss, slicewise=False, **kwargs):
    """Instantiate a loss object

    Parameters
    ----------
    loss : str
        - mi:            Mutual Information
        - nmi:           Normalized Mutual Information
        - emmi:          Mutual Information by Expectation-Maximization
        - mse or l2:     Mean Squared Error
        - mad or l1:     Median Absolute Deviation
        - tuk[ey]:       Tukey's biweight
        - ncc:           Normalized Cross Correlation
        - lncc:          Local Normalized Cross Correlation
        - gmmi or gmm:   Gaussian Mixture Mutual Information
        - lgmmi or lgmm: Local Gaussian Mixture Mutual Information
        - cat[egorical]: Categorical cross-entropy
        - dice:          Dice
        - dot:           Dot product
        - ndot:          Normalized Dot product
        - sqz:           Squeezed Product
        - edt:           Distance-map loss between sparse labels (stacked [labels, distances])
    slicewise : int, optional
        Make the loss slicewise

    Keyword Parameters
    ------------------
    bins, if 'mi' : int
    norm, if 'nmi': {'studholme', 'arithmetic', 'geometric'}
    fwhm, if 'mi' or 'emmi' : float
    spline (or order), if 'mi' : {0..7}
    weight, if 'mse', 'mad' or 'tuk' : float or None
    joint, if 'mad' or 'tuk' : bool
    patch, if 'lcc' or 'lgmmi' : [list of] float
    stride, if 'lcc' or 'lgmmi' : [list of] int
    kernel, if 'lcc' or 'lgmmi' : {'gaussian', 'hat'}
    max_iter, if 'gmmi', 'lgmmi' : int
    bins, if 'gmmi', 'lgmmi' : int
    measure, if 'gmmi', 'lgmmi' : {'mi', 'joint'}, default='mi'
    weighted, if 'dice' : list[float]

    Returns
    -------
    loss : Loss

    """
    loss = loss.lower()
    if loss in ('mi', 'nmi') and 'order' in kwargs:
        # the command line calls the histogram spline order `order`
        kwargs['spline'] = kwargs.pop('order')
    mi_keys = ('dim', 'bins', 'spline', 'fwhm', 'norm')
    if loss == 'mi':
        kwargs.setdefault('norm', None)
        mi_kwargs = {k: v for k, v in kwargs.items() if k in mi_keys}
        lossobj = losses.MI(**mi_kwargs)
    elif loss == 'nmi':
        kwargs.setdefault('norm', 'studholme')
        mi_kwargs = {k: v for k, v in kwargs.items() if k in mi_keys}
        lossobj = losses.MI(**mi_kwargs)
    elif loss in ('mse', 'l2'):
        kwargs['lam'] = kwargs.pop('weight', None)
        lossobj = losses.MSE(**kwargs)
    elif loss in ('mad', 'l1'):
        kwargs['lam'] = kwargs.pop('weight', None)
        lossobj = losses.MAD(**kwargs)
    elif loss.startswith('tuk'):
        kwargs['lam'] = kwargs.pop('weight', None)
        lossobj = losses.Tukey(**kwargs)
    elif loss in ('cc', 'ncc'):
        lossobj = losses.CC()
    elif loss in ('lcc', 'lncc'):
        lossobj = losses.LCC(**kwargs)
    elif loss in ('gmmi', 'gmm'):
        lossobj = losses.GMMH(**kwargs)
    elif loss in ('lgmmi', 'lgmm'):
        lossobj = losses.LGMMH(**kwargs)
    elif loss == 'cat':
        lossobj = losses.Cat(log=False)
    elif loss == 'dice':
        lossobj = losses.Dice(**kwargs)
    elif loss in ('dot', 'prod'):
        lossobj = losses.ProdLoss()
    elif loss == 'ndot':
        lossobj = losses.NormProdLoss()
    elif loss in ('sqz', 'squeezed'):
        weight = kwargs.pop('weight', None)
        if weight is not None:  # None/auto: keep the loss' default (1)
            kwargs['lam'] = weight
        lossobj = losses.SqueezedProdLoss(**kwargs)
    elif loss == 'edt':
        lossobj = losses.EDTLoss(sigma=kwargs.pop('sigma', None))
    elif loss == 'emmi':
        lossobj = losses.EMMI(**kwargs)
    elif loss == 'extra':
        # Not a proper loss, we just want to warp these images at the end
        lossobj = None
    else:
        raise ValueError(loss)
    if slicewise is not False:
        lossobj = losses.SliceWiseLoss(lossobj, slicewise)
    return lossobj
