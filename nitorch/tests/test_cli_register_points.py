"""`nitorch register`: `@points` and `--space`.

- Parsing: `--space`, its conflict with `-s`, `--match`, the `@points`
  block and its sub-options; image-only options are rejected there.
- Image spaces: `--space both` is `-s`; `--space moving` is a
  fixed-space fit with the images swapped (inverse transform); `edt` in
  moving space warps the fixed distance map, with the fixed image's
  modulation; unused `--modulate` is reported; the `fov` initialisation
  of inverse terms.
- Points: build, mean space, end-to-end runs (points only, and images
  with points) that write the warped clouds.
"""
import os
import warnings
import numpy as np
import torch
import pytest

nib = pytest.importorskip('nibabel')

from nitorch import spatial
from nitorch.core.cli import ParseError
from nitorch.cli.registration.register import cli as cli_mod
from nitorch.cli.registration.register.parser import parser
from nitorch.cli.registration.register.cli import (
    build_losses, build_points, check_options, _cli, _nonlin_inputs)
from nitorch.tools.registration import objects
from nitorch.tools.registration.losses import points as P
from nitorch.tools.registration.pairwise_points import PointSimilarity
from nitorch.tools.registration.pairwise_pyramid import pyramid_levels


def write_image(path, dat, affine=None):
    affine = np.eye(4) if affine is None else affine
    nib.save(nib.Nifti1Image(np.asarray(dat, dtype='float32'), affine), path)
    return str(path)


def write_points(path, pts, labels=None, weights=None):
    with open(path, 'w') as f:
        cols = ['x', 'y', 'z']
        if labels is not None:
            cols.append('label')
        if weights is not None:
            cols.append('w')
        f.write(','.join(cols) + '\n')
        for i, p in enumerate(np.asarray(pts).tolist()):
            row = [f'{v:.8f}' for v in p]
            if labels is not None:
                row.append(str(int(labels[i])))
            if weights is not None:
                row.append(f'{weights[i]:.6f}')
            f.write(','.join(row) + '\n')
    return str(path)


def read_points(path):
    return np.loadtxt(path, delimiter=',', skiprows=1)


def smooth_volume(shape, seed=0, n=4):
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(rng.random(shape))
    for _ in range(n):
        for d in range(3):
            x = (x + x.roll(1, d) + x.roll(-1, d)) / 3
    return x.numpy()


def ellipsoid(n, seed=0, axes=(8., 7., 6.)):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn([n, 3], generator=g, dtype=torch.double)
    u = u / u.norm(dim=-1, keepdim=True)
    r = 1 + 0.15 * torch.sin(3 * u[:, 0]) * torch.cos(2 * u[:, 1])
    return (u * r[:, None] * torch.tensor(axes, dtype=torch.double)).numpy()


@pytest.fixture
def capture_run(monkeypatch):
    """Capture the transforms returned by `run` in the CLI"""
    out = {}
    orig = cli_mod.run

    def spy(*args, **kwargs):
        affine, nonlin = orig(*args, **kwargs)
        out['affine'], out['nonlin'] = affine, nonlin
        out['losses'] = args[0]
        return affine, nonlin
    monkeypatch.setattr(cli_mod, 'run', spy)
    return out


def full_affine(affine):
    aff = affine.exp(recompute=True).double()
    if affine.position[0] == 's':
        aff = aff.matmul(aff)
    return aff


# ----------------------------------------------------------------------
#   Parsing
# ----------------------------------------------------------------------

IMG = ['@@fix', 'f.nii', '@@mov', 'm.nii']
PTS = ['@@fix', 'f.csv', '@@mov', 'm.csv']


@pytest.mark.parametrize('args,space', [
    ([], 'fixed'), (['--space', 'fixed'], 'fixed'),
    (['--space', 'moving'], 'moving'), (['--space', 'both'], 'both'),
    (['-s'], 'both'), (['-s', '--space', 'both'], 'both'),
])
@pytest.mark.parametrize('group', ['@loss mse', '@points chamfer'])
def test_space_parsed(group, args, space):
    files = IMG if group.startswith('@loss') else PTS
    options = parser.parse([*group.split(), *args, *files, '@affine'])
    check_options(options)
    term = (options.loss or options.points)[0]
    assert term.space == space


@pytest.mark.parametrize('group', ['@loss mse', '@points gmm'])
@pytest.mark.parametrize('other', ['fixed', 'moving'])
def test_space_symmetric_conflict(group, other):
    files = IMG if group.startswith('@loss') else PTS
    options = parser.parse([*group.split(), '-s', '--space', other, *files,
                            '@affine'])
    with pytest.raises(ParseError, match='conflicts'):
        check_options(options)


def test_space_invalid():
    with pytest.raises(ParseError):
        parser.parse(['@loss', 'mse', '--space', 'both2', *IMG, '@affine'])


def test_points_block():
    options = parser.parse([
        '@loss', 'mse', *IMG,
        '@points', 'cpd', '2', '--match', 'both', '--sigma', '3',
        '--outliers', '0.2', '--prior-variance', '4', '--shared-noise',
        '--spacing', 'bbox',
        '@@fix', 'a.csv', 'b.csv', '-l', '-o', '--name', 'F',
        '@@mov', 'c.csv', '-m', 'w', '-l', 'lab', '-a', 'x.lta', '-o', 'o.csv',
        '@points', 'robust', '--rho', 'tukey', '-w', '3', *PTS,
        '@points', *PTS,
        '@affine'])
    check_options(options)
    assert len(options.loss) == 1 and len(options.points) == 3
    gmm, rob, default = options.points
    assert gmm.name == 'gmm' and gmm.factor == [2.] and gmm.match == 'both'
    assert gmm.sigma == 3 and gmm.outliers == 0.2 and gmm.shared_noise
    assert gmm.prior_variance == 4 and gmm.spacing == 'bbox'
    assert gmm.fix.files == ['a.csv', 'b.csv'] and gmm.fix.label is True
    assert gmm.fix.name == 'F' and gmm.fix.output
    assert gmm.mov.mask == 'w' and gmm.mov.label == 'lab'
    assert gmm.mov.affine == ['x.lta'] and gmm.mov.output == 'o.csv'
    assert rob.rho == 'tukey' and rob.weight == 3
    assert default.name == 'chamfer' and default.match == 'static'
    assert default.fix.output is False and default.space == 'fixed'


@pytest.mark.parametrize('opt', [['-r'], ['--mind'], ['-d', '4'],
                                 ['--modulate', 'density'], ['-e'],
                                 ['-s', '0', '95'], ['-p', '1']])
@pytest.mark.parametrize('side', ['@@fix', '@@mov'])
def test_points_rejects_image_options(side, opt):
    args = ['@points', 'chamfer', '@@fix', 'f.csv', '@@mov', 'm.csv',
            '@affine']
    i = args.index(side) + 2
    args[i:i] = opt
    with pytest.raises(ParseError):
        parser.parse(args)


@pytest.mark.parametrize('args', [
    ['@points', 'mse', '--match', 'static'],     # paired: no NN
    ['@points', 'kc', '--prior-variance', '1'],
    ['@points', 'chamfer', '--rho', 'tukey'],
    ['@points', 'chamfer', '--modulate', 'none'],
    ['@points', 'foo'],
    ['@points', 'gmm', '--match', 'fixed'],
])
def test_points_rejects_options(args):
    with pytest.raises(ParseError):
        parser.parse(args + PTS + ['@affine'])


def test_points_or_loss_required():
    options = parser.parse(['@affine'])
    with pytest.raises(ParseError, match='@loss or @points'):
        check_options(options)


# ----------------------------------------------------------------------
#   Image spaces
# ----------------------------------------------------------------------


@pytest.fixture
def image_pair(tmp_path):
    vol = smooth_volume([16, 16, 16])
    shifted = np.roll(vol, 1, axis=0)
    aff_mov = np.eye(4)
    aff_mov[:3, -1] = [0.3, -0.4, 0.2]
    fix = write_image(tmp_path / 'fix.nii.gz', vol)
    mov = write_image(tmp_path / 'mov.nii.gz', shifted, aff_mov)
    return fix, mov


AFF = ['@affine', 'rigid', '-o', 'false', '@@optim', 'gn', '-n', '10',
       '@pyramid', '-l', '0']


def _fit(capture_run, args):
    _cli(args)
    return full_affine(capture_run['affine'])


def test_space_both_is_symmetric(image_pair, capture_run):
    fix, mov = image_pair
    a = _fit(capture_run, ['@loss', 'mse', '-s', '@@fix', fix, '-o', 'false',
                           '@@mov', mov, '-o', 'false', *AFF])
    b = _fit(capture_run, ['@loss', 'mse', '--space', 'both', '@@fix', fix,
                           '-o', 'false', '@@mov', mov, '-o', 'false', *AFF])
    assert torch.equal(a, b)
    assert not torch.allclose(a, torch.eye(4, dtype=a.dtype), atol=1e-2)


def test_space_moving_is_swapped_fixed(image_pair, capture_run):
    """moving space (fixed image warped by T^-1) = fixed space with the
    images swapped, whose transform is T^-1"""
    fix, mov = image_pair
    a = _fit(capture_run, ['@loss', 'mse', '--space', 'moving',
                           '@@fix', fix, '-o', 'false',
                           '@@mov', mov, '-o', 'false', *AFF])
    losses = capture_run['losses']
    terms = list(objects.SumSimilarity([losses]))
    assert len(terms) == 1 and terms[0].backward
    b = _fit(capture_run, ['@loss', 'mse', '@@fix', mov, '-o', 'false',
                           '@@mov', fix, '-o', 'false', *AFF])
    assert torch.allclose(a.matmul(b), torch.eye(4, dtype=a.dtype),
                          atol=1e-4)
    assert not torch.allclose(a, torch.eye(4, dtype=a.dtype), atol=1e-2)


def _built(args, images):
    options = parser.parse(args + ['@affine', '@pyramid', '-l', '0'])
    check_options(options)
    shapes = [nib.load(f).shape for f in images]
    levels = list(pyramid_levels([[1.] * 3] * 2, shapes, **options.pyramid))
    losses, _ = build_losses(options, [{'fix': levels[0], 'mov': levels[1]}],
                             torch.device('cpu'))
    return list(objects.SumSimilarity([losses[0]]))


@pytest.fixture
def label_pair(tmp_path):
    lab = np.zeros([12, 12, 12])
    lab[4:8, 3:9, 5:7] = 1
    fix = write_image(tmp_path / 'fixlab.nii.gz', lab)
    mov = write_image(tmp_path / 'movlab.nii.gz', np.roll(lab, 1, 0))
    return fix, mov


@pytest.mark.parametrize('space,nterms', [('fixed', 1), ('moving', 1),
                                          ('both', 2)])
def test_edt_spaces(label_pair, space, nterms):
    fix, mov = label_pair
    terms = _built(['@loss', 'edt', '--space', space,
                    '@@fix', fix, '--modulate', 'none', '@@mov', mov],
                   label_pair)
    assert len(terms) == nterms
    for term in terms:
        assert term.factor == pytest.approx(1 / nterms)
        if term.backward:
            # the fixed distance map is warped: @@fix's modulation
            assert term.moving.modulation in (None, 'none')
            assert term.moving.affine is not None
            # moving labels are static
            assert set(term.fixed.dat.unique().tolist()) <= {0., 1.}
        else:
            assert term.moving.modulation == 'distance'
    terms = _built(['@loss', 'edt', '--space', 'moving',
                    '@@fix', fix, '@@mov', mov, '--modulate', 'none'],
                   label_pair)
    assert terms[0].moving.modulation == 'distance'


@pytest.mark.parametrize('space,side,warn', [
    ('fixed', '@@fix', True), ('fixed', '@@mov', False),
    ('moving', '@@mov', True), ('moving', '@@fix', False),
    ('both', '@@fix', False),
])
def test_unused_modulation_warns(image_pair, space, side, warn):
    fix, mov = image_pair
    args = ['@loss', 'mse', '--space', space, '@@fix', fix, '@@mov', mov]
    args.insert(args.index(side) + 2, '--modulate')
    args.insert(args.index(side) + 3, 'density')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _built(args, image_pair)
    unused = [x for x in w if 'unused' in str(x.message)]
    assert bool(unused) == warn


def test_fov_init_with_inverse_terms(image_pair, monkeypatch):
    """`@affine -i fov` with inverse terms: the images swap roles, so
    the shift is the same in every space"""
    fix, mov = image_pair
    inits = []
    orig = cli_mod.make_affine

    def spy(*args, init=None, **kwargs):
        inits.append(init)
        return orig(*args, init=init, **kwargs)
    monkeypatch.setattr(cli_mod, 'make_affine', spy)
    for space in ('fixed', 'moving', 'both'):
        _cli(['@loss', 'mse', '--space', space, '@@fix', fix, '-o', 'false',
              '@@mov', mov, '-o', 'false', '@affine', 'translation', '-i',
              'fov', '-o', 'false', '@@optim', 'none'])
    shifts = [init[:3, -1] for init in inits]
    assert torch.allclose(shifts[0], torch.tensor([0.3, -0.4, 0.2]),
                          atol=1e-5)
    for shift in shifts[1:]:
        assert torch.allclose(shift, shifts[0])


# ----------------------------------------------------------------------
#   Points
# ----------------------------------------------------------------------


@pytest.fixture
def clouds(tmp_path):
    fixed = ellipsoid(600)
    T = np.eye(4)
    T[:3, -1] = [1.5, -1., 0.5]
    c, s = np.cos(0.1), np.sin(0.1)
    T[:2, :2] = [[c, -s], [s, c]]
    moved = fixed @ T[:3, :3].T + T[:3, -1]
    lab = (fixed[:, 2] > 0).astype(int) + 1
    keep = np.random.default_rng(0).permutation(len(fixed))[:500]
    fix = write_points(tmp_path / 'fix.csv', fixed, lab,
                       np.ones(len(fixed)))
    mov = write_points(tmp_path / 'mov.csv', moved[keep], lab[keep],
                       np.ones(len(keep)))
    return fix, mov, fixed, moved


def test_build_points(clouds):
    fix, mov, fixed, _ = clouds
    options = parser.parse(['@points', 'chamfer', '-s', '@@fix', fix, '-l',
                            '-m', 'w', '@@mov', mov, '-l', '--name', 'M',
                            '@affine'])
    check_options(options)
    terms, named = build_points(options, torch.device('cpu'))
    assert [t.space for t, _ in terms] == ['fixed', 'moving']
    assert all(t.factor == 0.5 for t, _ in terms)
    sim = terms[0][0]
    assert len(sim.fixed) == len(fixed) and sim.fixed.weights is not None
    assert len(list(sim.losses())) == 2             # two labels
    assert sim._proto.side == 'reverse'             # --match static
    assert set(named) == {fix, 'M'}
    assert named['M'][1] == 'mov'
    pv = sim._terms[0].loss.prior_variance
    h = P.point_spacing(sim.moving.dat[sim.moving.labels == 1])
    assert pv == pytest.approx(3 * h * h / 12)


def test_points_mean_space_selection(clouds, image_pair):
    fix, mov, _, _ = clouds
    options = parser.parse(['@points', 'gmm', '@@fix', fix, '--name', 'F',
                            '@@mov', mov, '@nonlin', '@pyramid',
                            '--min-vx', '3'])
    check_options(options)
    terms, named = build_points(options, torch.device('cpu'))
    image = objects.Image(torch.zeros([1, 4, 4, 4]))
    # images only by default
    assert _nonlin_inputs(options, {'img': image}, named, None) == [image]
    # no image: all clouds, spacing clamped by --min-vx
    inputs = _nonlin_inputs(options, {}, named, None)
    assert len(inputs) == 2 and all(p.spacing == 3 for p in inputs)
    # selected by name
    options.nonlin.fov = ['img', 'F']
    inputs = _nonlin_inputs(options, {'img': image}, named, None)
    assert inputs[0] is image and len(inputs) == 2
    options.nonlin.fov = ['nope']
    with pytest.raises(ValueError):
        _nonlin_inputs(options, {'img': image}, named, None)


@pytest.mark.parametrize('name,extra', [('gmm', []), ('chamfer', []),
                                        ('chamfer', ['--space', 'moving'])])
def test_points_only_affine_run(clouds, capture_run, tmp_path, name, extra):
    fix, mov, fixed, moved = clouds
    out = str(tmp_path / 'fix_in_mov.csv')
    _cli(['-o', str(tmp_path), '@points', name, *extra,
          '@@fix', fix, '-o', out, '@@mov', mov, '-o',
          '@affine', 'rigid', '-o', 'false'])
    assert os.path.exists(out)
    assert os.path.exists(tmp_path / 'mov.moved.csv')
    warped = read_points(out)
    assert warped.shape == (len(fixed), 5)          # scalars are kept
    tre = np.linalg.norm(warped[:, :3] - moved, axis=-1).mean()
    assert tre < 0.1, tre
    back = read_points(tmp_path / 'mov.moved.csv')
    assert back.shape == (500, 5)


def test_points_only_nonlin_run(clouds, capture_run, tmp_path):
    fix, mov, fixed, moved = clouds
    _cli(['@points', 'gmm', '@@fix', fix, '@@mov', mov,
          '@affine', 'rigid', '-o', 'false',
          '@nonlin', 'svf', '-v', '200', '%', '-p', '10', '-o', 'false',
          '@@optim', '-n', '3', '@optim', '-n', '2', '@pyramid', '-l', '0:2'])
    nonlin = capture_run['nonlin']
    losses = capture_run['losses']
    assert isinstance(losses, list) and len(losses) == 2
    # lattice: twice the spacing of the clouds, covering them
    h = P.point_spacing(torch.as_tensor(fixed))
    assert nonlin.voxel_size.max() < 4 * h
    corners = spatial.affine_matvec(nonlin.affine.double(), torch.tensor(
        [[0., 0, 0], [s - 1. for s in nonlin.shape]], dtype=torch.double))
    assert (corners[0] <= torch.as_tensor(fixed).min(0).values).all()
    assert (corners[1] >= torch.as_tensor(fixed).max(0).values).all()


def test_images_and_points_run(image_pair, tmp_path, capture_run):
    fix, mov = image_pair
    pts = ellipsoid(200, axes=(4., 4., 3.)) + 8
    fixp = write_points(tmp_path / 'p_fix.csv', pts)
    movp = write_points(tmp_path / 'p_mov.csv', pts + [1., 0., 0.])
    _cli(['@loss', 'mse', '@@fix', fix, '-o', 'false', '@@mov', mov,
          '-o', 'false',
          '@points', 'mse', '0.5', '@@fix', fixp, '@@mov', movp, '-o',
          '@affine', 'translation', '-o', 'false',
          '@nonlin', 'svf', '-v', '4', 'mm', '-o', 'false',
          '@@optim', '-n', '2', '@optim', '-n', '1',
          '@pyramid', '-l', '0:2'])
    levels = capture_run['losses']
    assert len(levels) == 2
    for level in levels:
        kinds = [type(t).__name__ for t in level]
        assert kinds == ['Similarity', 'PointSimilarity']
    assert os.path.exists(tmp_path / 'p_mov.moved.csv')
    # the mean space comes from the images only
    nonlin = capture_run['nonlin']
    assert torch.allclose(nonlin.voxel_size.double(),
                          torch.full([3], 4., dtype=torch.double), atol=1e-4)


def test_point_levels_pad_like_loss():
    """A multi-valued `@points` factor shorter than the pyramid is padded
    (finest first) then reversed, as `@loss` factors"""
    from types import SimpleNamespace
    from nitorch.tools.registration.pairwise_makeobj import make_point_loss
    from nitorch.tools.registration.pairwise_points import PointSet
    pts = torch.as_tensor(ellipsoid(50))
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(pts),
                          PointSet(pts))
    dat = torch.rand([1, 8, 8, 8])
    img = objects.ImagePyramid(dat, levels=[0], affine=torch.eye(4))
    images = [objects.Similarity('mse', img, img) for _ in range(4)]
    options = SimpleNamespace(pyramid=SimpleNamespace(concurrent=False))
    levels = cli_mod._point_levels(options, images, [(sim, [1., 0.5])],
                                   None)
    factors = [[t for t in level if isinstance(t, PointSimilarity)][0].factor
               for level in levels]
    assert factors == pytest.approx([0.5, 0.5, 0.5, 1.])
