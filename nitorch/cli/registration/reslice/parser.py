import os.path
import json
from . import struct
from nitorch.core import cli
from nitorch.core.pyutils import file_mod
from ..helpers import find_shoot_json, pop_velocity_values

help = r"""[nitorch] Reslice volumes

usage:
    nitorch reslice *FILES <*TRF> FILE [-t FILE] [-o *FILE]
                    [-i ORDER] [-b BND] [-p [YES|NO]] [-x] [-cpu|gpu]

    <FILES> can be paths to volumes or to streamlines.

    <TRF> can take values (with additional options):
    -l, --linear            Linear transform (i.e., affine matrix)
    -d, --displacement      Dense or free-form displacement field
        -n, --order             Order of the encoding splines (1)
        -u, --unit              Unit/Space of the displacement (mm or [vox])
    -v, --velocity          Diffeomorphic velocity field [JSON] [T0 T1]
                            [JSON]: file of shooting parameters (default:
                            <vel>.json, if written by `nitorch register`).
                            If no JSON file, assume stationary velocity.
                            [T0 T1]: integrate the velocity from time T0
                            to time T1 (default: 0 1), i.e., reslice an
                            image at time T0 along the path to time T1
                            (time 0: moving image, time 1: fixed image).
                            Bounds outside [0, 1] extrapolate the path.

    Each of these transforms can be inverted by prepending 'i' in the
    short form or appending '-inverse' in the long form:
    -il, --linear-inverse            Inverse of a linear transform
    -id, --displacement-inverse      Inverse of a dense or ffd displacement field
    -iv, --velocity-inverse          Inverse of a diffeomorphic velocity field

    It is also possible to append a '2' to specify that the affine is the
    square of the transform to apply (i.e., its square root will be applied):
    -l2, --linear-square            Square of a linear transform
    -v2, --velocity-square          Square of a diffeomorphic velocity field

    For velocities, these are shorthands for time bounds:
    -v2 VEL  = -v VEL 0 0.5,   -iv VEL = -v VEL 1 0,   -iv2 VEL = -v VEL 0.5 0

    Other tags are:
    -t, --target            Defines the target space.
                            If not provided, minimal reslicing is performed:
                            all linear transforms are absorbed in the output
                            orientation matrix and only the nonlinear part
                            is resampled.
    -o,  --output           Name of the output file (default: '*.resliced*')
    -i,  --interpolation    Interpolation order. Use `l` for labels. (1)
    -p,  --prefilter        Apply spline prefilter [yes|no]; bare -p = yes (yes)
    -b,  --bound            Boundary conditions (dct2)
    -x,  --extrapolate      Extrapolate out-of-bounds data (no)
    -vx, --voxel-size       Voxel size of the resliced space (from target)
    -c,  --channels         Channels to load. Can be a list of indices and/or
                            Python-style ranges start:stop:step (all)
    -k,  --chunk            Process data one chunk--of this size--at a time (no)
    -dt, --dtype            Output data type (from input)
         --log              Interpolate in log space (no)
         --logit [implicit] Interpolate in logit space (no)
         --clip             Clip values outside of the input range (no)
    -cpu, -gpu              Device to use (cpu); -gpu is the Apple GPU
                            on a Mac without CUDA
    -q,  --quiet            Suppress output messages (no)

   The output image is
    input_dat(inv(inpt_aff) o trf[0] o trf[1] o ... trf[-1] o target_aff)

    For example, if `autoreg` has been run to register 'mov.nii' to 'fix.nii'
    and has generated transforms 'affine.lta' and 'velocity.nii':
    - reslicing mov to fix:
        nireslice mov.nii -il affine.lta -v velocity.nii -t fix.nii
    - reslicing fix to mov:
        nireslice fix.nii -iv velocity.nii -l affine.lta -t mov.nii
    - reslicing mov and fix to the midpoint of the (nonlinear) path:
        nireslice mov.nii -il affine.lta -v velocity.nii 0 0.5 -t fix.nii
        nireslice fix.nii -v velocity.nii 1 0.5 -t fix.nii
"""

lin = ('-l', '--linear')
disp = ('-d', '--displacement')
vel = ('-v', '--velocity')
trf = [*lin, *disp, *vel]
itrf = [t + '-inverse' if t.startswith('--') else '-i' + t[1:]
        for t in trf]
# squared transforms are only defined for linear and velocity fields
sqtrf = [*lin, *vel]
isqtrf = [t + '-inverse' if t.startswith('--') else '-i' + t[1:]
          for t in sqtrf]
trf2 = [t + '-square' if t.startswith('--') else t + '2'
        for t in sqtrf]
itrf2 = [t + '-square' if t.startswith('--') else t + '2'
         for t in isqtrf]
itrf2 += [t + '-inverse' if t.startswith('--') else '-i' + t[1:]
          for t in trf2]
alltrf = trf + itrf + trf2 + itrf2
# squared displacement fields are explicitly rejected
disp2 = ['-d2', '--displacement-square', '-id2',
         '--displacement-inverse-square', '--displacement-square-inverse']


# --- TRF PARSER -------------------------------------------------------
def parse_transform(args, options):

    tag, *args = args

    # is it an inversed transform?
    inv = 'inverse' in tag or tag.startswith('-i')
    square = 'square' in tag or tag.endswith('2')
    if tag.startswith('--'):
        if 'linear' in tag:
            opt = struct.Linear
        elif 'displacement' in tag:
            opt = struct.Displacement
        else:
            assert 'velocity' in tag
            opt = struct.Velocity
    else:
        if 'l' in tag:
            opt = struct.Linear
        elif 'd' in tag:
            opt = struct.Displacement
        else:
            assert 'v' in tag
            opt = struct.Velocity

    opt = opt()
    opt.inv = inv
    opt.square = square

    cli.check_next_isvalue(args, tag)
    opt.file, *args = args
    if isinstance(opt, struct.Velocity):
        # optional JSON file of shooting parameters and time bounds
        opt.json, bounds, args = pop_velocity_values(args, tag)
        if not opt.json:
            opt.json = find_shoot_json(opt.file)
        if bounds:
            opt.t0, opt.t1 = bounds

    while cli.next_istag(args):
        tag, *args = args
        if isinstance(opt, struct.Displacement) and tag in ('-n', '--order'):
            cli.check_next_isvalue(args, tag)
            opt.order, *args = args
            opt.order = int(opt.order)
        elif isinstance(opt, struct.Displacement) and tag in ('-u', '--unit'):
            cli.check_next_isvalue(args, tag)
            opt.unit, *args = args
        else:
            args = [tag, *args]
            break

    options.transformations.append(opt)

    return args


# --- MAIN PARSER ------------------------------------------------------
def parse(args):
    """Parse AutoGrad's command-line arguments"""

    # This is the object that we will populate
    options = struct.Reslicer()

    # Get input files (`--` ends option parsing: what follows are files)
    args, files_after_dd = cli.split_double_dash(args)
    while cli.next_isvalue(args):
        val, *args = args
        options.files.append(val)
    options.files += files_after_dd

    while args:
        if not cli.next_istag(args):
            raise cli.ParseError(f'Value {args[0]} does not seem to belong '
                                 f'to a tag.')
        tag, *args = args

        # Parse transforms
        if tag in disp2:
            raise cli.ParseError(f'Squared displacement fields are not '
                                 f'supported ({tag})')
        elif tag in alltrf:
            args = parse_transform([tag, *args], options)

        # Help -> return empty option
        elif tag in ('-h', '--help'):
            print(help)
            return {}

        # Parse remaining top-level tags
        elif tag in ('-t', '--target'):
            cli.check_next_isvalue(args, tag)
            options.target, *args = args
        elif tag in ('-o', '--output'):
            options.output = []
            while cli.next_isvalue(args):
                val, *args = args
                options.output.append(val)
        elif tag in ('-i', '-inter', '--interpolation'):
            cli.check_next_isvalue(args, tag)
            options.interpolation, *args = args
            try:
                options.interpolation = int(options.interpolation)
            except ValueError:
                if options.interpolation[0] != 'l':
                    raise cli.ParseError('interpolation should be an integer of "l"')
                options.interpolation = 'l'
        elif tag in ('-b', '-bnd', '--bound'):
            cli.check_next_isvalue(args, tag)
            options.bound, *args = args
        elif tag in ('-p', '--prefilter'):
            # the value is optional: a bare `-p` means "yes"
            options.prefilter = True
            if cli.next_isvalue(args):
                val, *args = args
                options.prefilter = (
                    True if val.lower()[0] in 'ty' else
                    False if val.lower()[0] in 'fn' else
                    bool(int(val)))
        elif tag in ('-x', '-ex', '--extrapolate'):
            options.extrapolate = True
        elif tag in ('-vx', '--voxel-size'):
            options.voxel_size = []
            while cli.next_isvalue(args):
                val, *args = args
                options.voxel_size.append(float(val))
        elif tag in ('-k', '--chunk'):
            options.chunk = []
            while cli.next_isvalue(args):
                val, *args = args
                options.chunk.append(int(val))
            if not options.chunk:
                options.chunk = [128]
        elif tag in ('-c', '--channels'):
            options.channels = []
            while cli.next_isvalue(args):
                val, *args = args
                options.channels.append(parse_range(val))
        elif tag in ('-dt', '--dtype'):
            cli.check_next_isvalue(args, tag)
            options.dtype, *args = args
        elif tag in ('--log',):
            options.log = True
        elif tag in ('--logit',):
            if cli.next_isvalue(args):
                options.logit, *args = args
            else:
                options.logit = True
        elif tag in ('--clip',):
            options.clip = True
        elif tag in ('-cpu', '--cpu'):
            options.device = 'cpu'
        elif tag in ('-gpu', '--gpu'):
            options.device = 'cuda'
            if cli.next_isvalue(args):
                gpu, *args = args
                options.device = 'cuda:{:d}'.format(int(gpu))
        elif tag in ('-q', '--quiet'):
            options.verbose = False

        # Something went wrong
        else:
            print(help)
            raise cli.ParseError(f'Argument {tag} does not seem to '
                                 f'belong to a group')

    return options


def parse_range(x):
    if ':' not in x:
        return int(x)
    x = x.split(':')
    if len(x) == 2:
        x = [*x, '']
    elif len(x) == 1:
        x = ['', *x, '']
    start, stop, step = x
    start = int(start or 0)
    step = int(step or 1)
    if stop == '':
        return slice(start, None, step)
    else:
        return range(start, int(stop), step)
