from nitorch.core import cli
from nitorch.core.cli import _n_to_minmax


help1 = r"""[nitorch] register

usage:
    nitorch register [options]
                     @loss [NAME] [FACTOR] @@fix *FILE @@mov *FILE ...
                     @points [NAME] [FACTOR] @@fix *FILE @@mov *FILE ...
                     @affine [NAME] [FACTOR] @@optim [NAME] ...
                     @nonlin [NAME] [FACTOR] @@optim [NAME] ...
                     @optim [NAME] ...

    nitorch register -h [LEVEL]
        LEVEL can be:
           [1]      This help
            2       This help + NAME choices
            3       This help + NAME choices + options
"""


help2 = r"""[nitorch] register

usage:
    nitorch register [options]
                     @loss    [NAME] [FACTOR] @@fix *FILE @@mov *FILE ...
                     @points  [NAME] [FACTOR] @@fix *FILE @@mov *FILE ...
                     @affine  [NAME] [FACTOR] @@optim [NAME] ...
                     @nonlin  [NAME] [FACTOR] @@optim [NAME] ...
                     @optim   [NAME] ...
                     @pyramid [NAME] ...

@loss options:
    NAME can take values (with specific sub-options):
       [mi, nmi]                        Mutual information (can be normalized)
        mse, l2                         Mean squared error (can be weighted)
        mad, l1                         Median absolute deviation (can be weighted)
        tuk, tukey                      Tukey's biweight function (can be weighted)
        cc, ncc                         Correlation coefficient (= Normalized cross correlation)
        lcc, lncc                       Local correlation coefficient
        gmmi, gmm                       Gaussian Mixture Mutual Information
        lgmmi, lgmm                     Local Gaussian Mixture Mutual Information
        emmi                            EM-based Mutual Information
        cat, cce                        Categorical cross-entropy
        dice, f1                        Dice coefficient
        dot, prod                       Dot product
        ndot                            Normalized dot product
        sqz, squeezed                   Squeezed product (can be weighted)
        edt                             Distance-map loss between sparse labels (e.g., vessels)

@points options:
    NAME can take values:
        mse                             Paired points (landmarks): Gaussian
        robust                          Paired points: robust (--rho)
        student, cauchy, laplace, tukey Paired points: robust
       [chamfer]                        Unpaired points: closest point
        gmm, cpd                        Unpaired points: Gaussian mixture (CPD)
        kc                              Unpaired points: kernel correlation

@affine options:
    NAME can take values:
        t, translation                  Translations only
        o, rotation                     Rotations only
       [r, rigid]                       Translations + Rotations
        s, similitude                   Translations + Rotations + Iso zoom
        a, affine                       Full affine

@nonlin options:
    NAME can take values:
       [v, svf]                         Stationary velocity field
        g, shoot                        Geodesic shooting
        d, smalldef                     Dense deformation field

@optim options:
    NAME can take values:
       [i, interleaved]                 Interleaved optimization of affine and nonlin
        s, sequential                   Sequential optimization of affine, then nonlin

@@optim options:
    NAME can take values:
        gn, gauss-newton                Second-order method. Not all losses can be used.
        gd, gradient-descent            Simple gradient descent
        mom, momentum                   Gradient descent with momentum
        nes, nesterov                   Gradient descent with Nesterov momentum
        ogm, optimized-gradient         Optimized gradient method of Kim & Fessler
        lbfgs                           Limited-memory BFGS

General options:
    --cpu [THREADS], --gpu          Device to use [cpu]
    -d, --dim DIM                   Number of spatial dimensions. Only [3] is supported:
                                    2D images are registered as single-slice volumes
                                    (use -2d in @affine/@nonlin for in-plane transforms)
    -o, --output-dir                Output directory [same as input files]
    -h, --help [LEVEL]              Display this help: [1=minimal], 2=normal, 3=more details
    -v, --verbose [LVL]             Level of verbosity [1=print], 2=plot
    -r, --framerate                 Framerate of plotting function, in Hz [1]

"""

help3 = r"""[nitorch] register

usage:
    nitorch register [options]
                    @loss [NAME] [FACTOR] ...
                        @@fix *FILE [-o *FILE] [-r *FILE] [-p *LVL] ...
                        @@mov *FILE [-o *FILE] [-r *FILE] [-p *LVL] ...
                    @points [NAME] [FACTOR] ...
                        @@fix *FILE [-o [FILE]] [-a *FILE] [-m KEY] [-l [KEY]] ...
                        @@mov *FILE [-o [FILE]] [-a *FILE] [-m KEY] [-l [KEY]] ...
                    @affine [NAME] [FACTOR] [-i *FILE] ...
                        @@optim [NAME] ...
                    @nonlin [NAME] [FACTOR] [-i *FILE] ...
                        @@optim [NAME] ...
                    @optim [NAME] ...
                    @pyramid [NAME] ...

@loss options:
    NAME can take values (with specific sub-options):
       [mi, nmi]                        Mutual information (can be normalized)
            -m, --norm NAME                 Normalization: [studholme], arithmetic, geometric, no
            -b, --bins VAL [VAL]            Number of bins in the joint histogram [32]
            -f, --fwhm VAL                  Full width half-max of histogram smoothing [0]
            -n, --order VAL                 Spline order of parzen window [3]
        mse, l2                         Mean squared error (can be weighted)
            -w, --weight VAL|auto           Weight (= Gaussian precision): [auto]
        mad, l1                         Median absolute deviation (can be weighted)
            -w, --weight VAL|auto           Weight (= Laplace precision): [auto]
            -j, --joint                     Joint weight map across channels [false]
        tuk, tukey                      Tukey's biweight function (can be weighted)
            -w, --weight VAL|auto           Weight (= Laplace precision): [auto]
            -j, --joint                     Joint weight map across channels [false]
        cc, ncc                         Correlation coefficient (= Normalized cross correlation)
        lcc, lncc                       Local correlation coefficient
            -p, --patch *VAL [UNIT]         Patch size [10] and unit: vox, mm, [pct]
                                            (gauss: FWHM; square: full width)
                --stride *VAL               Stride between patches [1]
            -k, --kernel VAL                Kernel type: [gauss]/square
        gmmi, gmm                       Gaussian Mixture Mutual Information
            -b, --bins                      Number of clusters in the mixture [6]
            -n, --max-iter VAL              Number of EM iterations [128]
        lgmmi, lgmm                     Local Gaussian Mixture Mutual Information
            -b, --bins                      Number of clusters in the mixture [3]
            -n, --max-iter VAL              Number of EM iterations [128]
            -p, --patch *VAL [UNIT]         Patch size [10] and unit: vox, mm, [pct]
                                            (gauss: FWHM; square: full width)
            -k, --kernel VAL                Kernel type: [gauss]/square
                --stride *VAL               Stride between patches [1]
        emmi                            EM-based Mutual Information
        cat, cce                        Categorical cross-entropy
        dice, f1                        Dice coefficient
            -w, --weight *VAL               Weight per class [1]
        dot, prod                       Dot product
        ndot                            Normalized dot product
        sqz, squeezed                   Squeezed product (can be weighted)
            -w, --weight VAL                Weight [1]
        edt                             Distance-map loss between sparse labels (e.g., vessels)
                                        Inputs are label maps (binarized at 0.5, or one
                                        channel per label with -l); their distance maps
                                        (in mm) are computed internally, unless the input
                                        is already a distance map (@@fix/@@mov -e). Mean squared
                                        distance of the static labels to the warped
                                        structures; use -s for the symmetric version.
                                        The distance maps are modulated by the Jacobian of the
                                        transform (@@fix/@@mov --modulate distance, the default), so
                                        that distances are measured in mm of the static space: its
                                        affine part if there is no @nonlin, else the local Jacobian of
                                        the full (affine + nonlinear) transform at each static voxel.
            -r, --robust SIGMA              Robust (Cauchy) scale, in distance units [quadratic]
            -w, --weight VAL|auto           Weight (= precision of the distances, in 1/mm^2) [auto]
                                            auto: estimated from the residual distances, with a
                                            prior variance of sum(vx^2)/12 (voxel quantization)
                --cheap                     With @nonlin: hold the local distance modulation fixed
                                            in the derivatives (cheaper; the step is no longer
                                            along the exact gradient) [False]
    FACTOR must be a scalar value [1]
    Common options:
            --space SPACE               Space in which the loss is evaluated: [fixed], moving, both
                                        fixed: the moving image is warped to the fixed image;
                                        moving: the fixed image is warped (with the inverse
                                        transform) to the moving image; both: mean of the two.
        -s, --symmetric                 Make loss symmetric (= --space both) [False]
        -z, --slicewise [AXIS=-1]       Make loss slice-wise [False]
    Jacobian modulation (--modulate) applies to the image that is warped:
    @@mov in fixed space, @@fix in moving space.

@@fix/mov options:
    *FILES must be one or several filenames, which will be concatenated
    across the channel dimension.
    -o, --output [PATH]             Path to the output with minimal reslicing: [True={base}.moved{ext}], False
                                    (bare -o or `true` = default path)
    -r, --resliced [PATH]           Path to the output resliced to the other image's space: [False], True={base}.resliced{ext}
                                    (bare -r or `true` = default path)
    -b, --bound BND                 Boundary conditions [dct2]
    -n, --order N                   Interpolation order [1]
    -a, --affine *PATH              Path to one or more affine transforms to apply
    -w, --world PATH                Path to an orientation matrix. Overrides the one from the data file.
    -f, --fwhm *F                   Smooth image before using it.
    -z, --pad *P                    Pad image before using it.
    -s, --rescale [[MN], MX]        Rescale image so that its MN/MX percentiles match (0, 1). [0, 95]
    -d, --discretize [auto]:[N]      Discretize the image into N [default: 256] bins. [False]
    -l, --label *VAL                Specifies that the file is a label map [False]
                                    If no argument given, labels are [all but zero]
    -e, --edt                       The file is a (precomputed) distance map, in mm, that is
                                    zero on the structures (`@loss edt` only) [False]:
                                    labels are derived from its zeros instead of computing it
    -m, --mask FILE                 Path to a mask of voxels to *include* [all]
        --modulate KIND             Jacobian modulation of the image when it is warped:
                                    [none], density, distance.
                                    density: x |det J| (conserved signal; affine part of
                                    the transform);
                                    distance: distance map, rescaled to fixed-space mm (affine
                                    part of the transform if there is no @nonlin, else its
                                    local Jacobian, affine + nonlinear).
                                    Default with `@loss edt`: distance (on the distance maps)
        --name NAME                 A name to use with `@nonlin --fov`
    -x, --missing *VAL              Values that should be considered missing [0]
        --no-missing                No value should be considered missing
        --mind  [FWHM=1 [RADIUS=2]] Compute MIND features
    -c, --channels *C               Channels to load. Can be a range start:stop:step [:]

@points options:
    Point clouds (or landmarks), in world (RAS, mm) coordinates, read from
    text (.txt, .csv, .tsv, .xyz), NIfTI or GIFTI point sets. Several files are
    concatenated, with the file index as label. Terms are evaluated in fixed
    space by default: the moving points are warped by the inverse transform
    (moving space: the fixed points are warped by the forward transform).
    Unless fixed with -w/--sigma, the noise parameters are estimated (MAP), with
    a prior variance D h^2/12 from the spacing h of the points (unpaired losses)
    or 1 mm^2 (paired losses). Labelled points are only matched within their
    label, with one noise model per label (or --shared-noise).
    NAME can take values (with specific sub-options):
        mse                             Paired points (landmarks): Gaussian NLL
            -w, --weight VAL|auto           Precision (1/mm^2) [auto]
        robust                          Paired points: robust NLL (IRLS)
            -w, --weight VAL|auto           Precision (1/mm^2) [auto]
                --rho NAME                  Penalty: [student], cauchy, laplace, tukey
        student, cauchy, laplace, tukey Paired points: robust NLL with this penalty
            -w, --weight VAL|auto           Precision (1/mm^2) [auto]
       [chamfer]                        Unpaired points: closest-point NLL
            -w, --weight VAL|auto           Precision of the distances (1/mm^2) [auto]
                --truncate                  Mixture with uniform outliers [false]
                --outliers W                Fixed outlier fraction (implies --truncate) [auto]
                --match SIDE                Nearest-neighbour direction: [static], warped, both
                                            static: from each static point to the warped cloud
                                            warped: from each warped point to the static cloud
                --spacing METHOD            Point spacing (prior variance): [nn], bbox
                                            (bbox overestimates the spacing of curves and
                                            surfaces, whose points do not fill their box)
        gmm, cpd                        Unpaired points: Gaussian mixture NLL (CPD)
                --sigma VAL                 Width of the Gaussians (mm) [auto: EM]
                --outliers W                Weight of the uniform component [auto: EM]
                --match SIDE                static: the static points are samples of the
                                            mixture centred on the warped points [static],
                                            warped, both
                --spacing METHOD            Point spacing (prior variance): [nn], bbox
        kc                              Unpaired points: kernel correlation (GMM-L2, not a likelihood)
                --sigma VAL                 Width of the Gaussians (mm) [1]
            -w, --weight VAL                Weight of the loss [1]
    FACTOR must be a scalar value [1]
    Common options:
            --space SPACE               Space in which the term is evaluated: [fixed], moving, both
        -s, --symmetric                 Same as --space both [False]
            --prior-variance VAL        Prior variance of the residuals, in mm^2
                                        [paired: 1, unpaired: from the point spacing] (not kc)
            --shared-noise              One noise model for all labels [false] (not kc)

@@fix/mov options (@points):
    *FILES must be one or several point-cloud files, which are concatenated.
    -o, --output [PATH]             Path to the points warped to the other space:
                                    [False], True={base}.moved{ext}
    -a, --affine *PATH              Path to one or more affine transforms to apply
    -m, --mask KEY                  Scalar column of non-negative point weights [none]
    -l, --label [KEY]               Scalar column of integer labels [none]
                                    (without KEY: the only scalar column, or "label")
        --name NAME                 A name to use with `@nonlin --fov`

@affine options:
    NAME can take values:
        t, translation                  Translations only
        o, rotation                     Rotations only
       [r, rigid]                       Translations + Rotations
        s, similitude                   Translations + Rotations + Iso zoom
        a, affine                       Full affine
    FACTOR must be a scalar value [0] and is the precision lambda of a
    Gaussian prior N(0, (lambda I)^-1) on the (orthonormal) affine Lie
    parameters q, i.e. a penalty 1/2 lambda ||q||^2. 0 means no penalty.
    Per-group factors, multiplied by FACTOR (as for @nonlin), so that the
    precision of a group is FACTOR x its factor:
        -t, --translation-penalty F     Penalty factor of translations [1]
        -r, --rotation-penalty F        Penalty factor of rotations [1]
        -z, --zoom-penalty F            Penalty factor of zooms [1]
        -s, --shear-penalty F           Penalty factor of shears [1]
    Common options:
        -p, --position                  Position of the affine in the forward model: [sym], mov, fix
        -g, --progressive               Progressive optimization (t -> r -> s -> a) [false]
        -i, --input                     Path to initial transform (fov, com, or file path)
        -o, --output                    Path to the output transform: [{dir}/{name}.lta]
        -2d [AXIS=2]                    Force transform to be 2d about AXIS
        --samples N                     Fit the affine alone (before any @nonlin) on N
                                        random fixed voxels, drawn once per level [all].
                                        N: a number (262144, 2^18, 64^3, 256k, 1e5),
                                        auto (from the parameters and the histogram
                                        of the loss), or all

@nonlin options:
    NAME can take values:
       [v, svf]                         Stationary velocity field
        g, shoot                        Geodesic shooting
        d, smalldef                     Dense deformation field
    FACTOR must be a scalar value [1] and is a global penalty factor
    Common options:
        -i, --input                     Path to initial transform
        -o, --output                    Path to the output transform: [{dir}/{name}.nii.gz]
        -h, --hessian [PATH]            Path to the output hessian: [False], True={dir}/{name}_hessian.nii.gz
        -s, --steps                     Number of integration steps [8]
        -a, --absolute                  Penalty on absolute displacements (0th) [1e-4]
        -m, --membrane                  Penalty on membrane energy (1st) [1e-3]
        -b, --bending                   Penalty on bending energy (2nd) [0.2]
        -l, --lame                      Penalty on linear elastic energy [0.05, 0.2]
        -v, --voxel-size VAL [UNIT]     Voxel size and unit [100 %]
        -f, --fov *NAMES                Name of inputs used to compute mean space [all images]
                                        Point clouds are used only if named here (@points
                                        @@fix/@@mov --name), or if there is no image.
                                        A cloud counts as a RAS-aligned image whose voxel
                                        size is its point spacing.
        -p, --pad VAL [UNIT]            Pad field of view by some amount [0 %]
        -2d [AXIS=2]                    Force transform to be 2d about AXIS
        --inversion {default,push,newton}
                                        Compute one side of the warp by inverting the
                                        other [default]: smalldef/svf: the inverse;
                                        shoot: the forward (from the more accurate
                                        inverse). push: robust; newton: push + Gauss-
                                        Newton steps, most inverse-consistent, slowest.
    Shoot options:
        --exact [BOOL]                  Exact geodesic shooting [false]: transport the
                                        initial momentum along the integrated warp at
                                        each step (spatial.shoot(fast=False)), which
                                        converges to the geodesic as --steps grows.
                                        Default (fast): chained one-step transports,
                                        cheaper but biased (does not converge).

@optim options:
    NAME can take values:
       [i, interleaved]                 Interleaved optimization of affine and nonlin
            -n, --max-iter                  Maximum number of iterations [5]
            -t, --tolerance                 Tolerance for early stopping [1e-5]
        s, sequential                   Sequential optimization of affine, then nonlin
            -n, --max-iter                  Number of (full affine, then full nonlin) passes [1]
            -t, --tolerance                 Tolerance for early stopping between passes [0]

@@optim options:
    The default solver is chosen based on the loss.
    Usually, losses that define a Hessian are solved by Gauss-Newton,
    and the others by LBFGS.

    NAME can take values (with options):
        gn, gauss-newton                Second-order method. Not all losses can be used.
            -m, --marquardt                  Levenberg-Marquardt regularization [auto]
            -q, --solver                     Linear solver: [cg], relax (used for @nonlin only)
            -j, --sub-iter                   Number of linear solver iterations
                                             [2 per FMG cycle, 16 without FMG] (@nonlin only)
            -g, --fmg                        Number of FMG cycles, 0 = no FMG [2] (@nonlin only)
        gd, gradient-descent            Simple gradient descent
        cg, conjugate-gradient          Conjugate gradient descent
            -b, --beta                      Update rule: [pr], fr, hs, dy
        mom, momentum                   Gradient descent with momentum
            -m, --momentum                  Momentum factor [0.9]
        nes, nesterov                   Gradient descent with Nesterov momentum
            -m, --momentum                  Momentum factor [0=auto]
            -r, --restart                   Automatic restart [True]
            -o, --output [PATH]             Write the final momentum: [False],
                                            True={dir}/momentum.nii.gz (@nonlin) or
                                            True={dir}/affine_momentum.json (@affine)
        ogm, optimized-gradient         Optimized gradient method of Kim & Fessler
            -m, --momentum                  Momentum factor [0=auto]
            -x, --relax                     Relaxation factor [0=auto]
            -r, --restart                   Automatic restart [True]
            -o, --output [PATH]             Write the final momentum: [False],
                                            True={dir}/momentum.nii.gz (@nonlin) or
                                            True={dir}/affine_momentum.json (@affine)
        lbfgs                           Limited-memory BFGS
            -h, --history                   History size [100]
        none                            Do not optimize
    Common options:
        -l, --lr                        Learning rate [2nd order: 1, 1st order: 1e-3]
        -s, --line-search               Number of backtracking line search [wolfe]
        -t, --tolerance                 Tolerance for early stopping [1e-4]
        -c, --crit                      Stopping criterion: [diff], gain
        -d, --disp-tolerance            Tolerance for early stopping on the RMS displacement of
                                        an update, in voxels [affine: 1e-3, nonlin: 1e-2]
        -n, --max-iter                  Maximum number of iterations
                                        [interleaved: affine=50,  nonlin=10,
                                         sequential:  affine=100, nonlin=50]

@pyramid options:
    NAME can take values:
       [g, gaussian]                    Gaussian pyramid
        a, average                      Average pooling
        m, median                       Median pooling
        s, stride                       Strides
    Common options:
            --max-size                  Maximum size along a dimension
            --min-size                  Minimum size along a dimension
            --max-vx                    Maximum voxel size along a dimension
            --min-vx                    Minimum voxel size along a dimension
        -l, --levels *LVL               Pyramid levels. Can be a range start:stop:step [:3]
        -c, --concurrent                Register pyramid levels concurrently [false]
        -m, --reg-modulation MOD        Multiply the nonlin regularisation by MOD each time
                                        the voxel size doubles [1] (1 = same at all levels)

General options:
    --cpu [THREADS], --gpu [ID]     Device to use [cpu]
    -d, --dim DIM                   Number of spatial dimensions. Only [3] is supported:
                                    2D images are registered as single-slice volumes
                                    (use -2d in @affine/@nonlin for in-plane transforms)
    -o, --output-dir                Output directory [same as input files]
    -h, --help [LEVEL]              Display this help: [1=minimal], 2=normal, 3=more details
    -v, --verbose [LVL]             Level of verbosity [0], 1=print, 2=plot
    -r, --framerate                 Framerate of plotting function, in Hz [1]

"""

help = {1: help1, 2: help2, 3: help3}


def number_or_str(type=float):
    def _number_or_str(x):
        try:
            return type(x)
        except ValueError:
            return x
    return _number_or_str


default_hessian = '{dir}{sep}{name}_hessian.nii.gz'
default_affine = '{dir}{sep}{name}.lta'
default_nonlin = '{dir}{sep}{name}.nii.gz'
default_moved = '{dir}{sep}{base}.moved{ext}'
default_resliced = '{dir}{sep}{base}.resliced{ext}'
default_momentum = '{dir}{sep}momentum.nii.gz'
default_affine_momentum = '{dir}{sep}affine_momentum.json'


def bool_or_str(x):
    if x.lower() in ('true', 'yes'):
        return True
    if x.lower() in ('false', 'no'):
        return False
    try:
        return bool(int(x))
    except ValueError:
        return x


def path_or_bool(default):
    """'true'/'yes'/1 -> `default` (a path template), 'false'/'no'/0 -> False,
    anything else is kept as a path (template)."""
    def _convert(x):
        x = bool_or_str(x)
        if x is True:
            return default
        return x
    return _convert


def weight_or_auto(x):
    """'auto' -> None (automatic weighting), else float"""
    if x.lower() == 'auto':
        return None
    return float(x)


def float_or_auto(x):
    """'auto' (or 'true') -> True, 'false' -> False, else float"""
    if x.lower() in ('auto', 'true', 'yes'):
        return True
    if x.lower() in ('false', 'no'):
        return False
    return float(x)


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
        out = slice(start, None, step)
    else:
        out = range(start, int(stop), step)
    return out


# Main options
def convert_device(device):
    def _convert(x):
        return (device, int(x))
    return _convert


parser = cli.CommandParser('register', help=help1, add_help=False)
parser.add_option('verbose', ('-v', '--verbose'),
                  nargs='?', default=0, convert=int,
                  action=cli.Actions.store_value(1),
                  help='Level of verbosity')
parser.add_option('device', '--gpu', default=('cpu', None),
                  nargs='?', convert=convert_device('gpu'),
                  action=cli.Actions.store_value(('gpu', None)),
                  help='Use GPU (if available)')
parser.add_option('device', '--cpu',
                  nargs='?', convert=convert_device('cpu'),
                  action=cli.Actions.store_value(('cpu', None)),
                  help='Use CPU')
parser.add_option('help', ('-h', '--help'),
                  nargs='?', default=False, convert=int,
                  action=cli.Actions.store_value(1),
                  help='Display this help. Call it with 1, 2, or 3 for '
                       'different levels of detail.')
parser.add_option('dim', ('-d', '--dim'), nargs=1, convert=int, default=3,
                  help='Number of spatial dimensions (only 3 is supported)')
parser.add_option('odir', ('-o', '--output-dir'), nargs=1,
                  help='Output directory')
parser.add_option('framerate', ('-r', '--framerate'), nargs=1, convert=float,
                  default=1., help='Framerate of plotting function, in Hz')

# Loss group
loss_aliases = {'nmi': 'mi', 'l1': 'mad', 'l2': 'mse', 'tukey': 'tuk',
                'ncc': 'cc', 'lncc': 'lcc', 'cce': 'cat', 'f1': 'dice',
                'squeezed': 'sqz', 'prod': 'dot',
                'gmm': 'gmmi', 'lgmm': 'lgmmi'}
loss_choices = list(loss_aliases.values()) + ['emmi', 'ndot', 'edt', 'extra']
loss_choices = cli.Positional('name', nargs='?', default='mi',
                              validation=cli.Validations.choice(loss_choices),
                              convert=lambda x: loss_aliases.get(x, x),
                              help='Name of the image loss')
class _LossGroup(cli.NamedGroup):
    """`@loss` group that reports a stray value (e.g. `lcc -s 2`, where
    `-s` is `--symmetric` and takes no value) by naming the loss and
    the option that preceded it, instead of failing later with a
    generic "No @@fix ... (Last unknown argument was 2)"."""

    def parse(self, args, stops=tuple()):
        all_stops = list(stops) + list(self.options.tags)
        for option in self.suboptions.values():
            all_stops += option.tags
        all_stops += self.groups.tags
        results = cli.Parsed()
        nargs0 = len(args)
        results.name = self.switch.parse(args, all_stops)
        results.merge(self.positionals.parse(args, all_stops))
        options = self.options + self.suboptions.get(results.name, [])
        before = list(args)
        results.merge(options.parse(args, all_stops))
        if args and args[0] not in all_stops and not args[0].startswith('@'):
            if len(args) == nargs0 and not args[0].startswith('-'):
                # first value is neither a loss name nor a factor
                # (e.g. `@loss foo`): report it as an invalid loss name
                raise self.switch._invalid_value(args[0])
            self._stray(results.name, options, before, args)
        if (args and args[0] not in stops and args[0] not in options.tags
                and args[0] not in self.groups.tags):
            # an option of another loss (e.g. `@points mse --match`)
            raise cli.ParseError(f'{self.tags[0]} {results.name}: option '
                                 f'{args[0]} is not available for this '
                                 f'loss')
        results.merge(self.groups.parse(args, all_stops))
        return results

    def _stray(self, name, options, before, args):
        nconsumed = len(before) - len(args)
        msg = f'{self.tags[0]} {name}: unexpected value {args[0]!r}'
        prev = before[nconsumed - 1] if nconsumed else None
        prev_opt = [o for o in options if prev in o.tags]
        if prev_opt:
            prev_opt = prev_opt[0]
            msg += f" after {'/'.join(prev_opt.tags)}"
            if _n_to_minmax(prev_opt.nargs)[1] == 0:
                msg += ' (which takes no value)'
            if prev.startswith('-') and not prev.startswith('--'):
                # suggest long-only options starting with the same
                # letter (their short tag was taken, e.g. `--stride`)
                similar = [o.tags[0] for o in options
                           if o is not prev_opt
                           and all(t.startswith('--') for t in o.tags)
                           and o.tags[0].startswith('--' + prev[1:])]
                if similar:
                    msg += f"; did you mean {' or '.join(similar)}?"
        raise cli.ParseError(msg)


loss = _LossGroup('loss', loss_choices, '@loss', n='*', make_default=False,
                  help='A loss between two images')
loss.add_positional('factor', nargs='*', default=[1.], convert=float,
                    help='Weight it this component in the global loss')
space_option = cli.Option('space', '--space', nargs=1, default=None,
                          validation=cli.Validations.choice(
                              ['fixed', 'moving', 'both']),
                          help='Space in which the term is evaluated '
                               '[fixed]')
loss.add_option(space_option)
loss.add_option('symmetric', ('-s', '--symmetric'), nargs=0, default=False,
                help='Make the loss symmetric')
loss.add_option('slicewise', ('-z', '--slicewise'), nargs='?', default=False,
                action=cli.Actions.store_value(-1), convert=int,
                help='Make the loss slice-wise')
# conditional options
weight_option = cli.Option('weight', ('-w', '--weight'), nargs='1',
                           default=None, convert=weight_or_auto,
                           help='Weight (= precision) or the loss '
                                '(`auto`: estimated from the data).')
joint_option = cli.Option('joint', ('-j', '--joint'), nargs='0',
                          default=False, action=cli.Actions.store_true,
                          help='Joint weight map across channels.')
patch_option = cli.Option('patch', ('-p', '--patch'), nargs='1*', default=10,
                          convert=number_or_str(float), help='Patch size')
# no short tag: `-s` is `--symmetric` in the @loss group
stride_option = cli.Option('stride', ('--stride',), nargs='1*', default=1,
                           convert=int, help='Strides between patches.')
cluster_option = cli.Option('bins', ('-b', '--bins'), nargs=1, default=6,
                            convert=int, help='Number of bins in the mixture')
local_cluster_option = cli.Option('bins', ('-b', '--bins'), nargs=1, default=3,
                                  convert=int, help='Number of bins in the mixture')
kernel_option = cli.Option('kernel', ('-k', '--kernel'), nargs=1, default='g',
                           help='Kernel type: [gauss], square')
iter_option = cli.Option('max_iter', ('-n', '--max-iter'), nargs=1, default=128,
                         convert=int, help='Maximum number of EM iterations')
loss.add_suboption('mi', 'norm', ('-m', '--norm'),
                   validation=cli.Validations.choice(['studholme', 'arithmetic', 'geometric', 'no']),
                   nargs='1', default='studholme',
                   help='Normalization method')
loss.add_suboption('mi', 'bins', ('-b', '--bins'), nargs='1*2?', default=32,
                   convert=int, help='Number of bins in joint histogram')
loss.add_suboption('mi', 'fwhm', ('-f', '--fwhm'), nargs='1*', default=0,
                   convert=float, help='Smoothing of the joint histogram, in bins.')
loss.add_suboption('mi', 'order', ('-n', '--order'), nargs='1*2?', default=[3],
                   convert=int, help='Spline order of the joint histogram')
loss.add_suboption('lcc', patch_option)
loss.add_suboption('lcc', stride_option)
loss.add_suboption('lcc', kernel_option)
loss.add_suboption('mse', weight_option)
loss.add_suboption('mad', weight_option)
loss.add_suboption('tuk', weight_option)
# SqueezedProdLoss has no automatic weighting: keep 'auto' as a marker
# so that `check_options` can reject it with a clear message
loss.add_suboption('sqz', 'weight', ('-w', '--weight'), nargs='1',
                   default=None,
                   convert=lambda x: 'auto' if x.lower() == 'auto' else float(x),
                   help='Weight of the loss (no automatic weighting)')
loss.add_suboption('edt', 'sigma', ('-r', '--robust'), nargs='1',
                   default=None, convert=float,
                   help='Robust half-Cauchy model (Student-t, nu=1), whose '
                        'scale is MAP-estimated. The value is deprecated '
                        'and ignored [half-normal]')
loss.add_suboption('edt', weight_option)
# no short tag: none is free and meaningful (-c is @@fix/@@mov --channels)
loss.add_suboption('edt', 'cheap', ('--cheap',), nargs=0, default=False,
                   action=cli.Actions.store_true,
                   help='Hold the local distance modulation fixed in the '
                        'derivatives')
loss.add_suboption('mad', joint_option)
loss.add_suboption('tuk', joint_option)
loss.add_suboption('dice', 'weight', ('-w', '--weight'), nargs='*', default=False,
                   convert=float, action=cli.Actions.store_true,
                   help='Weight of each class')
loss.add_suboption('gmmi', cluster_option)
loss.add_suboption('gmmi', iter_option)
loss.add_suboption('lgmmi', local_cluster_option)
loss.add_suboption('lgmmi', patch_option)
loss.add_suboption('lgmmi', stride_option)
loss.add_suboption('lgmmi', kernel_option)
loss.add_suboption('lgmmi', iter_option)
# fix/mov subgroups
file = cli.Group('file', n=1, help='Volume to register')
file.add_positional('files', nargs='1*', help='File names')
file.add_option('output', ('-o', '--output'), nargs='?',
                default=default_moved,
                convert=path_or_bool(default_moved),
                action=cli.Actions.store_value(default_moved),
                help='Path to the output with minimal reslicing')
file.add_option('resliced', ('-r', '--resliced'), nargs='?',
                default=False, convert=path_or_bool(default_resliced),
                action=cli.Actions.store_value(default_resliced),
                help='Path to the output resliced to the other \'s space')
file.add_option('fwhm', ('-f', '--fwhm'), nargs='0*',
                default=[0], convert=number_or_str(float),
                action=cli.Actions.store_value([1, 'vox']),
                help='Smooth the image. A unit can be provided (default: vox)')
file.add_option('pad', ('-z', '--pad'), nargs='0*',
                default=[0], convert=number_or_str(float),
                help='Pad the image. A unit can be provided (default: vox)')
file.add_option('bound', ('-b', '--bound'), nargs=1, default='dct2',
                validation=cli.Validations.choice(['dct2', 'dct1', 'dft', 'dst2', 'dst1', 'zero', 'replicate']),
                help='Boundary condition')
file.add_option('order', ('-n', '--order'), nargs=1, default=1,
                convert=int, help='Interpolation order')
file.add_option('extrapolate', ('--extrapolate',), nargs=0, default=False,
                convert=bool, help='Extrapolate out-of-bounds')
file.add_option('affine', ('-a', '--affine'), nargs='+', default=[],
                help='Path to one or more world-to-world affine transforms to apply')
file.add_option('world', ('-w', '--world'), nargs=1,
                help='Path to a voxel-to-world orientation matrix. Overrides the one form the data file')
file.add_option('rescale', ('-s', '--rescale'), nargs='1*2', convert=float,
                default=(0, 95), help='Rescale image so that its MN/MX percentiles match (0, 1)')
file.add_option('name', '--name', nargs=1,
                help='Give a unique name to te file so that it can be referenced in other options')
file.add_option('label', ('-l', '--label'), nargs='*', default=False,
                action=cli.Actions.store_true, convert=int,
                help='The file is a label map (and specify labels)')
def _convert_discretize(x):
    x = str(x)
    if x.startswith('auto'):
        mx = x[5:] if x.startswith('auto:') else ''
        return ('auto', int(mx) if mx else 256)
    return int(x)


file.add_option('discretize', ('-d', '--discretize'), nargs='?', convert=_convert_discretize,
                action=cli.Actions.store_value(256),
                default=0, help='Discretize the image into N discrete bins')
file.add_option('edt', ('-e', '--edt'), nargs=0, default=False,
                action=cli.Actions.store_true,
                help='The file is a distance map (`@loss edt` only)')
file.add_option('mask', ('-m', '--mask'), nargs=1, default=None,
                help='Path to a mask of voxels to include')
file.add_option('modulate', ('--modulate',), nargs=1, default=None,
                validation=cli.Validations.choice(['none', 'density',
                                                   'distance']),
                help='Jacobian modulation of the warped image')
file.add_option('missing', ('-x', '--missing'), nargs='+', convert=float,
                default=[0], help='Missing values')
file.add_option('missing', '--no-missing', nargs=0,
                action=cli.Actions.store_value([]), help='No missing values')
file.add_option('mind', '--mind', nargs='*2', default=[], convert=float,
                action=cli.Actions.store_value([1, 2]))
file.add_option('channels', ('-c', '--channels'), nargs='1*', convert=parse_range, default=[slice(None)])
fix = cli.Group('fix', '@@fix', n=1)
fix.copy_from(file)
mov = cli.Group('mov', '@@mov', n=1)
mov.copy_from(file)
loss.add_group(fix)
loss.add_group(mov)

# ----------------------------------------------------------------------
#   @points group: its own namespace of names, options and files
# ----------------------------------------------------------------------
points_aliases = {'cpd': 'gmm'}
points_names = ['mse', 'robust', 'student', 'cauchy', 'laplace', 'tukey',
                'chamfer', 'gmm', 'kc']
points_choices = cli.Positional(
    'name', nargs='?', default='chamfer',
    validation=cli.Validations.choice(points_names),
    convert=lambda x: points_aliases.get(x, x),
    help='Name of the point loss')
points = _LossGroup('points', points_choices, '@points', n='*',
                    make_default=False,
                    help='A loss between two point clouds')
points.add_positional('factor', nargs='*', default=[1.], convert=float,
                      help='Weight it this component in the global loss')
points.add_option(space_option)
points.add_option('symmetric', ('-s', '--symmetric'), nargs=0, default=False,
                  help='Same as --space both')
_paired = ['mse', 'robust', 'student', 'cauchy', 'laplace', 'tukey']
_unpaired = ['chamfer', 'gmm']
for _name in _paired + ['chamfer']:
    points.add_suboption(_name, weight_option)
for _name in _paired + _unpaired:
    points.add_suboption(_name, 'prior_variance', '--prior-variance',
                         nargs=1, default=None, convert=float,
                         help='Prior variance of the residuals (mm^2)')
    points.add_suboption(_name, 'shared_noise', '--shared-noise', nargs=0,
                         default=False, action=cli.Actions.store_true,
                         help='One noise model shared by all labels')
for _name in _unpaired:
    points.add_suboption(_name, 'match', '--match', nargs=1,
                         default='static',
                         validation=cli.Validations.choice(
                             ['static', 'warped', 'both']),
                         help='Nearest-neighbour direction')
    points.add_suboption(_name, 'outliers', '--outliers', nargs=1,
                         default=None, convert=float,
                         help='Fixed outlier fraction')
    points.add_suboption(_name, 'spacing', '--spacing', nargs=1,
                         default='nn',
                         validation=cli.Validations.choice(['nn', 'bbox']),
                         help='Estimator of the point spacing')
for _name in ('gmm', 'kc'):
    points.add_suboption(_name, 'sigma', '--sigma', nargs=1, default=None,
                         convert=float, help='Width of the Gaussians (mm)')
points.add_suboption('kc', 'weight', ('-w', '--weight'), nargs=1,
                     default=None, convert=float, help='Weight of the loss')
points.add_suboption('chamfer', 'truncate', '--truncate', nargs=0,
                     default=False, action=cli.Actions.store_true,
                     help='Mixture with uniform outliers')
points.add_suboption('robust', 'rho', '--rho', nargs=1, default='student',
                     validation=cli.Validations.choice(
                         ['student', 'cauchy', 'laplace', 'tukey']),
                     help='Robust penalty')


class _PointFileGroup(cli.Group):
    """@@fix/@@mov of @points: reports image-only options (which do not
    exist for point clouds) instead of reading them as file names."""

    def parse(self, args, stops=tuple()):
        results = super().parse(args, stops)
        if args and cli.istag(args[0]) and args[0] not in stops:
            raise cli.ParseError(
                f'{self.tags[0]} (@points): option {args[0]} is not '
                f'available for point clouds (available: '
                f'{", ".join(self.options.tags)})')
        return results


def _not_a_tag(x):
    return not cli.istag(x)


for _tag in ('fix', 'mov'):
    _group = _PointFileGroup(_tag, '@@' + _tag, n=1)
    _group.add_positional('files', nargs='1*', validation=_not_a_tag,
                          help='File names')
    _group.add_option('output', ('-o', '--output'), nargs='?',
                      default=False, convert=path_or_bool(default_moved),
                      action=cli.Actions.store_value(default_moved),
                      help='Path to the points warped to the other space')
    _group.add_option('affine', ('-a', '--affine'), nargs='+', default=[],
                      help='Path to one or more world-to-world affine '
                           'transforms to apply')
    _group.add_option('mask', ('-m', '--mask'), nargs=1, default=None,
                      help='Scalar column of point weights')
    _group.add_option('label', ('-l', '--label'), nargs='?', default=False,
                      action=cli.Actions.store_value(True),
                      help='Scalar column of integer labels')
    _group.add_option('name', '--name', nargs=1,
                      help='A name to use with `@nonlin --fov`')
    points.add_group(_group)


# optim subgroup
optim_aliases = {'gauss-newton': 'gn',
                 'gradient-descent': 'gd',
                 'conjugate-gradient': 'cg',
                 'momentum': 'mom',
                 'nesterov': 'nes',
                 'optimized-gradient': 'ogm',
                 'powell': 'pow'}
optim_choices = list(optim_aliases.values()) + ['lbfgs', 'unset', 'none']
optim_choices = cli.Positional('name', nargs='?', default='unset',
                               validation=cli.Validations.choice(optim_choices),
                               convert=lambda x: optim_aliases.get(x, x),
                               help='Name of the optimizer')
optim = cli.NamedGroup('optim', optim_choices, '@@optim', n='?')
optim.add_option('lr', ('-l', '--lr'), nargs=1, default=None, convert=float,
                 help='Learning rate')
optim.add_option('max_iter', ('-n', '--max-iter'), nargs=1, default=None,
                 convert=int, help='Maximum number of iterations')
optim.add_option('fmg', ('-g', '--fmg'), nargs=1, default=2,
                 convert=int, help='Number of FMG cycles (do no use FMG if 0)')
optim.add_option('line_search', ('-s', '--line-search'), nargs=1,
                 default='wolfe', convert=number_or_str(int),
                 help='Number of backtracking line search')
optim.add_option('tolerance', ('-t', '--tolerance'), nargs=1,
                 convert=float, default=1e-4, help='Tolerance for early stopping')
optim.add_option('disp_tolerance', ('-d', '--disp-tolerance'), nargs=1,
                 convert=float, default=None,
                 help='Tolerance for early stopping on the size of an '
                      'update (RMS displacement, in image voxels at the '
                      'current level; 0 = off)')
optim.add_option('crit', ('-c', '--crit'), nargs=1,
                 default='diff', validation=cli.Validations.choice(['gain', 'diff']),
                 help='Criterion for early stopping')
optim.add_suboption('gn', 'marquardt', ('-m', '--marquardt'), nargs=1,
                    default=True, convert=float_or_auto,
                    help='Levenberg-Marquardt regularization')
optim.add_suboption('gn', 'solver', ('-q', '--solver'), nargs=1,
                    default='cg', validation=cli.Validations.choice(['cg', 'relax']),
                    help='Linear solver')
optim.add_suboption('gn', 'sub_iter', ('-j', '--sub-iter'), nargs=1,
                    default=None, convert=int,
                    help='Number of linear solver iterations')
optim.add_suboption('mom', 'momentum', ('-m', '--momentum'), nargs=1,
                    default=0.9, convert=float, help='Momentum factor')
optim.add_suboption('nes', 'momentum', ('-m', '--momentum'), nargs=1,
                    default=0, convert=float, help='Momentum factor')
optim.add_suboption('nes', 'restart', ('-r', '--restart'), nargs=1,
                    default=True, convert=bool_or_str, help='Automatic restart')
optim.add_suboption('nes', 'output', ('-o', '--output'), nargs='?',
                    default=False, convert=path_or_bool(default_momentum),
                    action=cli.Actions.store_value(default_momentum),
                    help='Write the final momentum (map for @nonlin, '
                         'JSON for @affine)')
optim.add_suboption('ogm', 'momentum', ('-m', '--momentum'), nargs=1,
                    default=0, convert=float, help='Momentum factor')
optim.add_suboption('ogm', 'relax', ('-x', '--relax'), nargs=1,
                    default=0, convert=float, help='Relaxation factor')
optim.add_suboption('ogm', 'restart', ('-r', '--restart'), nargs=1,
                    default=True, convert=bool_or_str, help='Automatic restart')
optim.add_suboption('ogm', 'output', ('-o', '--output'), nargs='?',
                    default=False, convert=path_or_bool(default_momentum),
                    action=cli.Actions.store_value(default_momentum),
                    help='Write the final momentum (map for @nonlin, '
                         'JSON for @affine)')
optim.add_suboption('lbfgs', 'history', ('-h', '--history'), nargs=1,
                    default=100, convert=int, help='History size')
cg_aliases = {'fletcher-reeves': 'fr',
              'polak-ribiere': 'pr',
              'hestenes-stiefel': 'hs',
              'dai-yuan': 'dy'}
cg_choices = list(cg_aliases.values())
optim.add_suboption('cg', 'beta', ('-b', '--beta'), nargs=1, default='pr',
                    validation=cli.Validations.choice(cg_choices),
                    convert=lambda x: cg_aliases.get(x, x))

# affine group
affine_aliases = {'t': 'translation',
                  'o': 'rotation',
                  'r': 'rigid',
                  's': 'similitude',
                  'a': 'affine'}
affine_choices = list(affine_aliases.values()) + ['unset']
affine_choices = cli.Positional('name', nargs='?', default='rigid',
                                validation=cli.Validations.choice(affine_choices),
                                convert=lambda x: affine_aliases.get(x, x),
                                help='Name of the affine transform')
affine = cli.NamedGroup('affine', affine_choices, '@affine', n='?', make_default=False)
affine.add_positional('factor', nargs='*', default=[0.], convert=float,
                      help='Prior precision (0 = no penalty)')
for _grp, _flags in (('translation', ('-t', '--translation-penalty')),
                     ('rotation', ('-r', '--rotation-penalty')),
                     ('zoom', ('-z', '--zoom-penalty')),
                     ('shear', ('-s', '--shear-penalty'))):
    affine.add_option(_grp, _flags, nargs=1, convert=float, default=1.,
                      help=f'Penalty factor of the {_grp} parameters '
                           f'(times FACTOR)')
affine.add_option('position', ('-p', '--position'), default='sym', nargs=1,
                  validation=cli.Validations.choice(['sym', 'mov', 'fix']),
                  help='Position of the affine transform in the model')
affine.add_option('output', ('-o', '--output'), nargs='?',
                  default=default_affine,
                  convert=path_or_bool(default_affine),
                  action=cli.Actions.store_value(default_affine),
                  help='Path to the output transform (false: none)')
affine.add_option('init', ('-i', '--input', '--init'), nargs=1,
                  help='Path to the input transform')
affine.add_option('progressive', ('-g', '--progressive'), default=False,
                  nargs='?',  convert=bool_or_str)
affine.add_option('is2d', '-2d', default=False, nargs='?',
                  action=cli.Actions.store_value(2),
                  convert=number_or_str(int))
def parse_samples(samples):
    """Parse `@affine --samples`: the number of voxels on which an
    affine-only fit evaluates its data terms (see `AffineModel`).

    Parameters
    ----------
    samples : int or float or str or None
        - None, 0, 'all', 'inf' or float('inf'): all voxels (None)
        - 'auto': chosen from the problem (see `auto_samples`)
        - a number, possibly written 'a^b' (e.g. '2^18', '64^3'), with
          an SI suffix ('256k', '1M') or in scientific notation ('1e5')

    Returns
    -------
    samples : int or 'auto' or None
    """
    if samples is None:
        return None
    if isinstance(samples, str):
        text = samples.strip().lower().replace(' ', '')
        if text in ('', 'all', 'inf', 'none', '0'):
            return None
        if text == 'auto':
            return 'auto'
        scale = 1
        if text[-1] in 'km':
            scale = 1000 if text[-1] == 'k' else 1000000
            text = text[:-1]
        try:
            if '^' in text or '**' in text:
                base, exp = text.replace('**', '^').split('^')
                value = float(base) ** float(exp)
            else:
                value = float(text)
        except ValueError:
            raise ValueError(f"Invalid number of samples: {samples!r}. "
                             f"Expected a number (e.g. 262144, 2^18, 256k, "
                             f"1e5), 'auto' or 'all'.")
        samples = value * scale
    if samples == float('inf') or samples == 0:
        return None
    if samples < 0:
        raise ValueError(f'The number of samples must be positive, '
                         f'got {samples}')
    return int(round(samples))



affine.add_option('samples', '--samples', default=None, nargs=1,
                  convert=parse_samples,
                  help='Number of fixed voxels sampled to fit the affine '
                       'alone: a number (2^18, 256k, 1e5), auto, or all')
affine.add_group(optim)

# nonlin group
nonlin_aliases = {'v': 'svf',
                  'g': 'shoot',
                  'd': 'smalldef'}
nonlin_choices = list(nonlin_aliases.values()) + ['unset']
nonlin_choices = cli.Positional('name', nargs='?', default='svf',
                                validation=cli.Validations.choice(nonlin_choices),
                                convert=lambda x: nonlin_aliases.get(x, x),
                                help='Name of the nonlinear transform')
nonlin = cli.NamedGroup('nonlin', nonlin_choices, '@nonlin', n='?', make_default=False)
nonlin.add_positional('factor', nargs='*', default=[1.], convert=float,
                      help='Penalty factor')
nonlin.add_option('steps', ('-s', '--steps'), nargs=1, default=8, convert=int,
                  help='Number of integration steps')
nonlin.add_option('absolute', ('-a', '--absolute'), nargs=1, default=1e-4, convert=float,
                  help='Penalty on absolute displacements (0th derivatives)')
nonlin.add_option('membrane', ('-m', '--membrane'), nargs=1, default=1e-3, convert=float,
                  help='Penalty on membrane energy (1st derivatives)')
nonlin.add_option('bending', ('-b', '--bending'), nargs=1, default=0.2, convert=float,
                  help='Penalty on bending energy (2nd derivatives)')
nonlin.add_option('lame', ('-l', '--lame'), nargs='1*2?', default=(0.05, 0.2), convert=float,
                  help='Penalty on linear elastic energy (zooms and shears)')
nonlin.add_option('voxel_size', ('-v', '--voxel-size'), nargs='1*', default=[100, '%'],
                  convert=number_or_str(float), help='Voxel size and unit')
nonlin.add_option('pad', ('-p', '--pad'), nargs='1*', default=[0, '%'],
                  convert=number_or_str(float), help='Pad field of view by some amount')
nonlin.add_option('fov', ('-f', '--fov'), nargs='1*',
                  help='Name of inputs used to compute mean space')
nonlin.add_option('init', ('-i', '--input', '--init'), nargs=1,
                  help='Path to the input transform')
nonlin.add_option('output', ('-o', '--output'), nargs='?',
                  default=default_nonlin,
                  convert=path_or_bool(default_nonlin),
                  action=cli.Actions.store_value(default_nonlin),
                  help='Path to the output transform (false: none)')
nonlin.add_option('hessian', ('-h', '--hessian'), nargs='?',
                  default=False, convert=path_or_bool(default_hessian),
                  action=cli.Actions.store_value(default_hessian),
                  help='Path to the output hessian (false: none)')
nonlin.add_option('is2d', '-2d', default=False, nargs='?',
                  action=cli.Actions.store_value(2),
                  convert=number_or_str(int))
nonlin.add_option('inversion', '--inversion', nargs=1, default='default',
                  validation=cli.Validations.choice(
                      ['default', 'push', 'newton']),
                  help='How the side of the warp that is not computed '
                       'directly is obtained by inverting the other one')
# shoot only (svf/smalldef have no such option: `--exact` is rejected)
nonlin.add_suboption('shoot', 'exact', '--exact', nargs='?', default=False,
                     convert=cli.Conversions.strict_bool,
                     action=cli.Actions.store_true,
                     help='Exact geodesic shooting (`spatial.shoot('
                          'fast=False)`): converges to the geodesic as the '
                          'number of steps grows, unlike the default')
nonlin.add_group(optim)


# interleaved optim group
joptim_aliases = {'i': 'interleaved',
                  's': 'sequential'}
joptim_choices = list(joptim_aliases.values()) + ['unset']
joptim_choices = cli.Positional('name', nargs='?', default='interleaved',
                                validation=cli.Validations.choice(joptim_choices),
                                convert=lambda x: joptim_aliases.get(x, x),
                                help='Joint optimization strategy ')
joptim = cli.NamedGroup('optim', joptim_choices, '@optim', n='?')
joptim.add_suboption('interleaved', 'max_iter', ('-n', '--max-iter'), nargs=1,
                     default=5, convert=int, help='Maximum number of iterations')
joptim.add_suboption('interleaved', 'tolerance', ('-t', '--tolerance'), nargs=1,
                     convert=float, default=1e-5, help='Tolerance for early stopping')
joptim.add_suboption('sequential', 'max_iter', ('-n', '--max-iter'), nargs=1,
                     default=1, convert=int,
                     help='Number of (full affine, then full nonlin) passes')
joptim.add_suboption('sequential', 'tolerance', ('-t', '--tolerance'), nargs=1,
                     convert=float, default=0,
                     help='Tolerance for early stopping between passes')

# pyramid group
pyr_aliases = {'g': 'gaussian',
               'a': 'average',
               'm': 'median',
               's': 'stride',
               'n': 'none'}
pyr_choices = list(pyr_aliases.values()) + ['unset']
pyr_choices = cli.Positional('name', nargs='?', default='gaussian',
                             validation=cli.Validations.choice(pyr_choices),
                             convert=lambda x: pyr_aliases.get(x, x),
                             help='Pyramid strategy ')
pyr = cli.NamedGroup('pyramid', pyr_choices, '@pyramid', n='?')
pyr.add_option('min_size', '--min-size', nargs=1, convert=int)
pyr.add_option('max_size', '--max-size', nargs=1, convert=int)
pyr.add_option('min_vx', '--min-vx', nargs=1, convert=float)
pyr.add_option('max_vx', '--max-vx', nargs=1, convert=float)
pyr.add_option('levels', ('-l', '--levels'), nargs='1*', convert=parse_range, default=[range(3)])
pyr.add_option('concurrent', ('-c', '--concurrent'), nargs='?', convert=bool_or_str,
               default=False, action=cli.Actions.store_true)
pyr.add_option('reg_modulation', ('-m', '--reg-modulation'), nargs=1, convert=float, default=1.,
               help='Multiply the nonlinear regularisation by MOD each time '
                    'the voxel size doubles across pyramid levels')

# register groups
parser.add_group(loss)
parser.add_group(points)
parser.add_group(affine)
parser.add_group(nonlin)
parser.add_group(joptim)
parser.add_group(pyr)
