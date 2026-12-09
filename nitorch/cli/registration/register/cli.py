from nitorch.cli.cli import commands
from nitorch.cli.utils import setup_device as _setup_device
from nitorch.core.cli import ParseError
from .parser import (
    parser, help, default_momentum, default_affine_momentum
)
from nitorch.tools.registration import objects
from nitorch.tools.registration.losses import distance_map, grid_variance
from nitorch.tools.registration.pairwise_preproc import (
    map_image, load_image, preproc_image
)
from nitorch.tools.registration.pairwise_postproc import (
    warp_images
)
from nitorch.tools.registration.pairwise_pyramid import (
    pyramid_levels, concurrent_pyramid, sequential_pyramid
)
from nitorch.tools.registration.pairwise_makeobj import (
    make_image, make_loss,
    make_affine, make_affine_2d, make_affine_optim,
    make_nonlin, make_nonlin_2d, make_nonlin_optim
)
from nitorch.tools.registration.pairwise_run import run
from nitorch import io, spatial
from nitorch.core import py, dtypes
import torch
import sys
import os
import json
import copy
import warnings


def cli(args=None):
    f"""Command-line interface for `register`

    {help[1]}

    """

    # Exceptions are dealt with here
    try:
        _cli(args)
    except ParseError as e:
        print(help[1])
        print(f'[ERROR] {str(e)}', file=sys.stderr)
        return 1
    except Exception as e:
        print(f'[ERROR] {str(e)}', file=sys.stderr)
        return 1


commands['register'] = cli
commands['register2'] = cli  # hidden key that I keep to nod break U01 scripts


def _cli(args):
    """Command-line interface for `register` without exception handling"""
    args = args or sys.argv[1:]

    options = parser.parse(args)
    if not options:
        return
    if options.help:
        print(help[options.help])
        return

    if options.verbose > 3:
        print(options)
        print('')

    check_options(options)
    _main(options)


def _check_template(value, what, **keys):
    """Check that an output path (template) can be formatted, so that
    a bad value fails before the fit rather than after it."""
    if value in (None, False, ''):
        return
    if not isinstance(value, str):
        raise ParseError(f'{what}: expected a path or true/false, '
                         f'got {value!r}')
    try:
        value.format(sep=os.path.sep, **keys)
    except (KeyError, IndexError, ValueError) as e:
        raise ParseError(f'{what}: invalid path template {value!r} '
                         f'(available keys: '
                         f'{", ".join(["sep", *keys])}): {e}')


def check_options(options):
    """Validate options that the parser cannot check by itself."""
    if options.dim != 3:
        raise ParseError(f'-d/--dim: only 3 spatial dimensions are '
                         f'supported (got {options.dim}). 2D images are '
                         f'registered as single-slice volumes; use -2d in '
                         f'@affine/@nonlin for in-plane transforms.')
    filekeys = dict(dir='', base='', ext='')
    for loss in options.loss:
        if loss.name == 'sqz' and getattr(loss, 'weight', None) == 'auto':
            raise ParseError('@loss sqz -w/--weight: `auto` is not '
                             'supported (the squeezed product has no '
                             'automatic weighting); give a number.')
        for side in ('fix', 'mov'):
            opt = getattr(loss, side)
            if opt.edt and loss.name != 'edt':
                raise ParseError(f'@@{side} -e/--edt: only valid with '
                                 f'`@loss edt` (got `@loss {loss.name}`)')
            if opt.edt and opt.label is not False:
                raise ParseError(f'@@{side}: -e/--edt (distance map) and '
                                 f'-l/--label (label map) are exclusive')
            _check_template(opt.output, f'@@{side} -o/--output', **filekeys)
            _check_template(opt.resliced, f'@@{side} -r/--resliced', **filekeys)
    for group in ('affine', 'nonlin'):
        opt = getattr(options, group, None)
        if opt:
            _check_template(opt.output, f'@{group} -o/--output',
                            dir='', name='')
            optim = getattr(opt, 'optim', None)
            if optim:
                _check_template(getattr(optim, 'output', None),
                                f'@{group} @@optim -o/--output',
                                dir='', name='')
    if options.nonlin:
        _check_template(options.nonlin.hessian, '@nonlin -h/--hessian',
                        dir='', name='')


def _main(options):
    device = setup_device(*options.device)
    dim = options.dim or 3  # only 3 is supported (see `check_options`)

    if options.odir:
        os.makedirs(options.odir, exist_ok=True)

    # ------------------------------------------------------------------
    #                       COMPUTE PYRAMID
    # ------------------------------------------------------------------
    vxs, shapes = get_spaces([file.files[0] for loss in options.loss
                              for file in (loss.fix, loss.mov)])
    pyramids = pyramid_levels(vxs, shapes, **options.pyramid)

    # refold as loss/image/level
    pyramids0 = list(pyramids)
    pyramid_per_loss = []
    for _ in options.loss:
        pyramid_per_image = {'fix': pyramids0[0], 'mov': pyramids0[1]}
        pyramid_per_loss.append(pyramid_per_image)
        pyramids0 = pyramids0[2:]

    # ------------------------------------------------------------------
    #                       BUILD LOSSES
    # ------------------------------------------------------------------
    losses, image_dict = build_losses(options, pyramid_per_loss, device)

    # ------------------------------------------------------------------
    #                           BUILD AFFINE
    # ------------------------------------------------------------------
    affine = None
    if options.affine:

        # initialization
        affine_init = options.affine.init
        if isinstance(affine_init, str):
            if affine_init.lower() in ('fov', 'com'):
                if affine_init.lower() == 'fov':
                    get_center = 'get_center'
                else:
                    get_center = 'get_center_of_mass'
                loss_list = losses if isinstance(losses, list) else [losses]
                num = den = 0
                for loss_sum in loss_list:
                    for loss in loss_sum:
                        fix = getattr(loss.fixed, get_center)()
                        mov = getattr(loss.moving, get_center)()
                        wgt = 0.5 * (
                            torch.Size(loss.fixed.shape).numel() +
                            torch.Size(loss.moving.shape).numel()
                        )
                        num += (mov - fix) * wgt
                        den += wgt
                shift = num / den
                affine_init = torch.eye(4)
                affine_init[:-1, -1] = shift

        # affine prior precision: as for @nonlin, the precision of each
        # group is FACTOR (global, 0 = no penalty) x its group factor
        # (-t/-r/-z/-s, default 1)
        factor = options.affine.factor
        if isinstance(factor, (list, tuple)):
            factor = factor[0] if factor else 0.
        factor = float(factor)
        groups = ('translation', 'rotation', 'zoom', 'shear')
        per_group = {g: getattr(options.affine, g, 1.) for g in groups}
        per_group = {g: 1. if v is None else float(v)
                     for g, v in per_group.items()}
        if not factor:
            affine_penalty = None
        elif all(v == 1. for v in per_group.values()):
            affine_penalty = factor     # lambda * I, as without -t/-r/-z/-s
        else:
            affine_penalty = {g: factor * v for g, v in per_group.items()}

        # build affine object
        if options.affine.is2d is not False:
            if isinstance(losses[0], objects.SumSimilarity):
                affine0 = losses[0][0].fixed.affine
            else:
                affine0 = losses[0].fixed.affine
            affine = make_affine_2d(options.affine.is2d, affine0,
                                    options.affine.name, options.affine.position,
                                    penalty=affine_penalty, init=affine_init,
                                    samples=options.affine.samples)
        else:
            affine = make_affine(options.affine.name, options.affine.position,
                                 penalty=affine_penalty, init=affine_init,
                                 samples=options.affine.samples)

    # ------------------------------------------------------------------
    #                           BUILD DENSE
    # ------------------------------------------------------------------
    images = [image_dict[key] for key in (getattr(options.nonlin, 'fov', None) or image_dict)]
    nonlin = None
    if options.nonlin:
        options.nonlin.penalty = dict(
            absolute=options.nonlin.absolute,
            membrane=options.nonlin.membrane,
            bending=options.nonlin.bending,
            lame=options.nonlin.lame,
        )
        nonlin_options = dict(options.nonlin)
        if 'exact' in nonlin_options:
            # `@nonlin shoot --exact` -> `ShootModel(fast=False)`
            nonlin_options['fast'] = not nonlin_options.pop('exact')
        if options.nonlin.is2d is not False:
            if isinstance(losses[0], objects.SumSimilarity):
                affine0 = losses[0][0].fixed.affine
            else:
                affine0 = losses[0].fixed.affine
            nonlin = make_nonlin_2d(options.nonlin.is2d, affine0,
                                    images, options.nonlin.name, **nonlin_options)
        else:
            nonlin = make_nonlin(images, options.nonlin.name, **nonlin_options)

    if not affine and not nonlin:
        raise ValueError('At least one of @affine or @nonlin must be used.')

    # ------------------------------------------------------------------
    #                           BUILD OPTIM
    # ------------------------------------------------------------------
    first_level = losses if options.pyramid.concurrent else losses[0]
    order = min(loss.order for loss in first_level.losses())
    interleaved = options.optim.name[0] == 'i'

    affine_optim = None
    affine_momentum_output = None
    momentum_output = None
    if affine and options.affine.optim.name != 'none':
        if not options.affine.optim.max_iter:
            options.affine.optim.max_iter = 50 if interleaved else 100
        optim_kwargs = dict(options.affine.optim)
        # The momentum of an affine optimizer is a vector of a few
        # Lie-algebra coefficients, not a map: written as JSON.
        affine_momentum_output = optim_kwargs.pop('output', None)
        if affine_momentum_output == default_momentum:
            affine_momentum_output = default_affine_momentum
        affine_optim = make_affine_optim(options.affine.optim.name, order,
                                         **optim_kwargs)
    elif affine and options.affine.optim.name == 'none':
        affine_optim = 'none'

    nonlin_optim = None
    if nonlin and options.nonlin.optim.name != 'none':
        if not options.nonlin.optim.max_iter:
            options.nonlin.optim.max_iter = 10 if interleaved else 50
        optim_kwargs = dict(options.nonlin.optim)
        momentum_output = optim_kwargs.pop('output', None)
        nonlin_optim = make_nonlin_optim(options.nonlin.optim.name, order,
                                         **optim_kwargs, nonlin=nonlin)
    elif nonlin and options.nonlin.optim.name == 'none':
        nonlin_optim = 'none'

    # ------------------------------------------------------------------
    #                           BACKEND STUFF
    # ------------------------------------------------------------------
    # Plotting (-v >= 3) uses matplotlib's default backend selection, which
    # honours MPLBACKEND / matplotlibrc and falls back to a non-interactive
    # backend (Agg) when no display is available. Without matplotlib, the
    # registration runs without live plots.
    if options.verbose > 2:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            warnings.warn('matplotlib is not installed: live plotting is '
                          'disabled.')

    # local losses may benefit from selecting the best conv
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

    # ------------------------------------------------------------------
    #                      PERFORM REGISTRATION
    # ------------------------------------------------------------------
    affine, nonlin = run(
        losses, affine, nonlin, affine_optim, nonlin_optim,
        pyramid=not options.pyramid.concurrent,
        reg_modulation=options.pyramid.reg_modulation,
        interleaved=options.optim.name != 'sequential',
        progressive=getattr(options.affine, 'progressive', False),
        max_iter=options.optim.max_iter,
        tolerance=options.optim.tolerance,
        verbose=options.verbose,
        framerate=options.framerate,
        hessian=bool(options.nonlin and options.nonlin.hessian),
    )

    # ------------------------------------------------------------------
    #                           WRITE RESULTS
    # ------------------------------------------------------------------
    odir = options.odir or py.fileparts(options.loss[0].fix.files[0])[0] or '.'

    if affine:
        if options.affine.output:
            fname = options.affine.output.format(
                dir=odir, sep=os.path.sep, name=options.affine.name)
            if options.verbose:
                print('Affine ->', fname)
            aff = affine.exp(cache_result=True, recompute=True)
            if affine.position[0] == 's':
                aff = aff.matmul(aff)
            io.transforms.savef(aff.cpu(), fname, type=1)  # 1 = RAS_TO_RAS

        # final momentum of nes/ogm (`delta`: last step of the auxiliary
        # sequence, in the basis of the optimised Lie parameters)
        delta = getattr(affine_optim, 'delta', None)
        if affine_momentum_output and torch.is_tensor(delta):
            fname = affine_momentum_output.format(
                dir=odir, sep=os.path.sep, name=options.affine.name)
            basis = affine.optim or affine.basis_name
            with open(fname, 'w') as f:
                json.dump({'basis': basis,
                           'momentum': delta.detach().cpu().tolist()}, f)
            if options.verbose:
                print('Affine momentum ->', fname)

    if nonlin:
        if options.nonlin.output:
            fname = options.nonlin.output.format(
                dir=odir, sep=os.path.sep, name=options.nonlin.name)
            io.savef(nonlin.dat.dat, fname, affine=nonlin.affine)
            nldir, nlbase, _ = py.fileparts(fname)
            fjson = os.path.join(nldir, nlbase + '.json')
            if isinstance(nonlin, objects.ShootModel):
                with open(fjson, 'w') as f:
                    prm = dict(nonlin.penalty)
                    prm['factor'] = nonlin.factor / py.prod(nonlin.shape)
                    # integration parameters actually used, so that
                    # `reslice` exponentiates the velocity the same way
                    prm['steps'] = nonlin.steps
                    prm['fast'] = getattr(nonlin, 'fast', True)
                    prm['inversion'] = nonlin.inversion
                    prm['model'] = 'shoot'
                    json.dump(prm, f)
            elif isinstance(nonlin, (objects.SVFModel, objects.SmallDefModel)):
                # `reslice`/`compose`/`vexp` invert the warp the same way
                with open(fjson, 'w') as f:
                    json.dump(dict(model=nonlin.model,
                                   inversion=nonlin.inversion), f)
            if options.verbose:
                print('Nonlin ->', fname)

        # final momentum of nes/ogm (`delta`: last step of the auxiliary
        # sequence, on the lattice of the velocity)
        delta = getattr(nonlin_optim, 'delta', None)
        if momentum_output and torch.is_tensor(delta):
            fname = momentum_output.format(
                dir=odir, sep=os.path.sep, name=options.nonlin.name)
            io.savef(delta, fname, affine=nonlin.affine)
            if options.verbose:
                print('Momentum ->', fname)

        hessian = options.nonlin.hessian
        if hessian and getattr(nonlin, 'hess', None) is not None:
            fname = hessian.format(
                dir=odir, sep=os.path.sep, name=options.nonlin.name)
            io.savef(nonlin.hess, fname, affine=nonlin.affine)
            if options.verbose:
                print('Hessian ->', fname)

    for loss in options.loss:
        warp_images(loss.fix, loss.mov, affine=affine, nonlin=nonlin,
                    dim=dim, device=device, odir=options.odir,
                    verbose=options.verbose)


def setup_device(device='cpu', ndevice=0):
    return _setup_device(device, ndevice)


def get_spaces(fnames):
    """Return the voxel size and spatial shape of all volumes"""
    vxs = []
    shapes = []
    for fname in fnames:
        f, affine = map_image(fname)
        shapes.append(f.shape[1:])
        vxs.append(spatial.voxel_size(affine).tolist())
    return vxs, shapes


def _edt_images(dat, mask, affine, files, label=False, edt=False,
                labels=True, distances=True):
    """Label and/or distance maps of an image, for the edt loss.

    If `edt`, the input is a distance map, and the labels are its zeros.
    Otherwise, the input is a label map (binarized unless loaded
    with `-l`) and its distance map (in mm) is computed.

    Returns
    -------
    labels : (dat, mask, affine) or None
        If `labels`
    distances : (dat, mask, affine) or None
        If `distances`
    """
    # integer files are loaded with dequantization noise in [x, x+1)
    integer = not any(dtypes.dtype(io.map(f).dtype).is_floating_point
                      for f in py.make_list(files))
    lab = dist = None
    if edt:
        dist = dat
        if labels:
            lab = (dat < 1) if integer else (dat <= 0)
            if not lab.any():
                raise ValueError(f'{files}: a distance map (-e/--edt) must '
                                 f'be zero on the structures, but it has '
                                 f'no zero')
            lab = lab.to(dat.dtype)
    else:
        lab = dat
        if label is False:
            # integer files: thresholding at 1 recovers the nonzero labels.
            # floating point files are (hard or soft) labels in [0, 1].
            lab = (dat >= 1 if integer else dat > 0.5).to(dat.dtype)
        if distances:
            vx = spatial.voxel_size(affine).tolist()
            dist = distance_map(lab, dim=lab.dim() - 1, vx=vx)
    lab = (lab, mask, affine) if labels else None
    dist = (dist, mask, affine) if distances else None
    return lab, dist


def _modulation(opt, distance=False):
    """Jacobian modulation of an image (`--modulate`).

    Distance maps (`@loss edt`) are modulated as distances by default.
    """
    kind = getattr(opt, 'modulate', None)
    if distance:
        return kind or 'distance'
    return kind


def _edt_prior_variance(affine):
    """Prior variance of the edt distances: quantization of the grid"""
    return grid_variance(spatial.voxel_size(affine))


def build_losses(options, pyramids, device):
    dim = 3

    losskeys = ('kernel', 'patch', 'bins', 'norm', 'fwhm', 'order',
                'spline', 'weight', 'weighted', 'max_iter', 'slicewise',
                'joint', 'stride', 'sigma', 'cheap')
    loadkeys = ('label', 'missing', 'world', 'affine', 'rescale',
                'pad', 'bound', 'fwhm', 'mask', 'channels')
    imagekeys = ('pyramid', 'pyramid_method', 'discretize',
                 'soft', 'bound', 'extrapolate', 'mind')

    image_dict = {}
    sumloss = 0
    owners = []  # index (into options.loss) of each similarity term
    for n, (loss, pyramid) in enumerate(zip(options.loss, pyramids)):
        lossobj = make_loss(loss.name, **include(loss, losskeys))
        if not lossobj:
            # not a proper loss
            continue
        if not loss.fix.rescale[-1]:
            loss.fix.rescale = (0, 0)
        if not loss.mov.rescale[-1]:
            loss.mov.rescale = (0, 0)
        if loss.name in ('cat', 'dice'):
            loss.fix.rescale = (0, 0)
            loss.mov.rescale = (0, 0)
        if loss.name == 'edt':
            # Label maps: zero is the background, not a missing value,
            # and intensities must not be rescaled.
            # Only override the defaults, not explicit user values.
            # Distance maps must be extrapolated: zero out of the field
            # of view would be a perfect (and trivial) match.
            for img in (loss.fix, loss.mov):
                img.extrapolate = True
                if tuple(img.rescale) == (0, 95):
                    img.rescale = (0, 0)
                if list(img.missing) == [0]:
                    img.missing = []
        if loss.name == 'emmi':
            loss.mov.rescale = (0, 0)
            loss.fix.discretize = loss.fix.discretize or 256
            # moving image: soft-quantized into (default) 16 bins
            loss.mov.discretize = loss.mov.discretize or 16
            if isinstance(loss.fix.discretize, tuple):
                # `-d auto[:MX]`: J chosen per level from N and K
                loss.fix.discretize = ('auto', loss.fix.discretize[1],
                                       loss.mov.discretize)
            loss.mov.soft = True
            loss.mov.missing = []
        loss.fix.pyramid = pyramid['fix']
        loss.mov.pyramid = pyramid['mov']
        loss.fix.pyramid_method = options.pyramid.name
        loss.mov.pyramid_method = options.pyramid.name
        fix = preproc_image(loss.fix.files, **include(loss.fix, loadkeys), dim=dim, device=device)
        mov = preproc_image(loss.mov.files, **include(loss.mov, loadkeys), dim=dim, device=device)
        if loss.name == 'edt':
            # forward: fixed labels vs warped moving distance map.
            # backward (symmetric): moving labels vs warped fixed
            # distance map.
            sym = loss.symmetric
            fix_lab, fix_dist = _edt_images(
                *fix, loss.fix.files, label=loss.fix.label, edt=loss.fix.edt,
                labels=True, distances=sym)
            mov_lab, mov_dist = _edt_images(
                *mov, loss.mov.files, label=loss.mov.label, edt=loss.mov.edt,
                labels=sym, distances=True)
            # prior on the (automatic) precision: residual expected at
            # perfect alignment, given the static image's voxel grid
            lossobj.prior_variance = _edt_prior_variance(fix[2])
            bwd_prior_variance = _edt_prior_variance(mov[2])
            fix = make_image(*fix_lab, **include(loss.fix, imagekeys))
            mov = make_image(*mov_dist, **include(loss.mov, imagekeys),
                             modulation=_modulation(loss.mov, distance=True))
            if sym:
                bwd_fix = make_image(*mov_lab, **include(loss.mov, imagekeys))
                bwd_mov = make_image(*fix_dist, **include(loss.fix, imagekeys),
                                     modulation=_modulation(loss.fix,
                                                            distance=True))
            del fix_lab, fix_dist, mov_lab, mov_dist
        else:
            fix = make_image(*fix, **include(loss.fix, imagekeys),
                             modulation=_modulation(loss.fix))
            mov = make_image(*mov, **include(loss.mov, imagekeys),
                             modulation=_modulation(loss.mov))
            bwd_fix, bwd_mov = mov, fix
        image_dict[loss.fix.name or loss.fix.files[0]] = fix
        image_dict[loss.mov.name or loss.mov.files[0]] = mov

        # Forward loss
        loss.factor = py.ensure_list(loss.factor, len(pyramid))[::-1]
        factor = loss.factor[-1] / (2 if loss.symmetric else 1)
        sumloss = sumloss + factor * objects.Similarity(lossobj, mov, fix)
        owners.append(n)

        # Backward loss: the fixed image is warped to the moving image
        # with the inverse transform (the images swap roles)
        if loss.symmetric:
            lossobj = make_loss(loss.name, **include(loss, losskeys))
            if loss.name == 'edt':
                lossobj.prior_variance = bwd_prior_variance
            if loss.name == 'emmi':
                # emmi preprocesses fixed and moving differently:
                # reload both images with their roles swapped
                optfix, optmov = copy.deepcopy(loss.mov), copy.deepcopy(loss.fix)
                for key in ('rescale', 'missing', 'discretize'):
                    setattr(optfix, key, getattr(loss.fix, key))
                    setattr(optmov, key, getattr(loss.mov, key))
                optfix.soft, optmov.soft = False, True
                bwd_fix = make_image(*preproc_image(optfix.files, **include(optfix, loadkeys), dim=dim, device=device),
                                     **include(optfix, imagekeys))
                bwd_mov = make_image(*preproc_image(optmov.files, **include(optmov, loadkeys), dim=dim, device=device),
                                     **include(optmov, imagekeys))
            sumloss = sumloss + factor * objects.Similarity(lossobj, bwd_mov, bwd_fix, backward=True)
            owners.append(n)

    pyramid_fn = (concurrent_pyramid if options.pyramid.concurrent else
                  sequential_pyramid)
    loss_list = pyramid_fn(sumloss)

    if options.pyramid.concurrent:
        if not isinstance(loss_list, objects.SumSimilarity):
            loss_list = objects.SumSimilarity([loss_list])
        loss_list = list(loss_list)
        new_list = []
        nb_levels = len(loss_list) // len(owners)
        nb_losses = len(owners)
        for i in range(nb_levels):
            for j in range(nb_losses):
                ii = min(i, len(options.loss[owners[j]].factor) - 1)
                rel_factor = (
                    options.loss[owners[j]].factor[ii] /
                    options.loss[owners[j]].factor[-1]
                )
                new_list.append(loss_list[i*nb_losses+j] * rel_factor)
        loss_list = objects.SumSimilarity.sum(new_list)
    else:
        new_list = []
        for i, level in enumerate(loss_list):
            if not isinstance(level, objects.SumSimilarity):
                level = objects.SumSimilarity([level])
            level = list(level)
            new_level = []
            for j, loss_elem in enumerate(level):
                factors = options.loss[owners[j]].factor
                k = min(i, len(factors) - 1)
                rel_factor = factors[k] / factors[-1]
                new_level.append(loss_elem * rel_factor)
            new_level = objects.SumSimilarity.sum(new_level)
            new_list.append(new_level)
        loss_list = new_list

    return loss_list, image_dict


def include(dict_like, keys):
    return {key: value for key, value in dict_like.items()
            if key in keys}


def exclude(dict_like, keys):
    return {key: value for key, value in dict_like.items()
            if key in keys}
