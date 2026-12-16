"""Jittered sampling of the fixed image (`@loss ... --jitter`).

When the fixed and moving lattices coincide, the moving image is sampled
at its voxel centres at the identity: with linear interpolation, the
objective is not differentiable there, and the derivative computed by
the registration (one-sided) can even have the wrong sign on noisy
images, so that the first step fails. With a jittered fixed image (the
warp is evaluated at the jittered points), the objective is
differentiable there, the derivatives are exact, and both images are
interpolated.
"""
import copy
import pytest
import torch
from nitorch import spatial
from nitorch.tools.registration import objects
from nitorch.tools.registration.losses import MSE
from nitorch.tools.registration.pairwise_impl import (
    PairwiseRegisterStep, PairwiseRegister, _jitter_fixed)
from nitorch.tools.registration.pairwise_makeobj import make_affine_optim

dt = torch.double
SHAPE = (12, 13, 14)


def _smooth(x, n=3):
    for _ in range(n):
        for d in range(1, 4):
            x = (x + x.roll(1, d) + x.roll(-1, d)) / 3
    return x


def _images(noise=0.3):
    g = torch.Generator().manual_seed(0)
    x = _smooth(torch.rand([1, *SHAPE], dtype=dt, generator=g))
    y = _smooth(torch.rand([1, *SHAPE], dtype=dt, generator=g))
    aff = spatial.affine_default(SHAPE, 1., dtype=dt)
    nf = noise * torch.randn([1, *SHAPE], dtype=dt, generator=g)
    nm = noise * torch.randn([1, *SHAPE], dtype=dt, generator=g)
    return (objects.Image(x + nf, affine=aff),
            objects.Image(0.7 * x + 0.3 * y + nm, affine=aff))


def test_jittered_image_half():
    fix, _ = _images()
    jit = fix.jittered('half')
    assert jit.unjittered is fix and fix.offsets is None
    assert jit.offsets.shape == (3,) and (jit.offsets == 0.5).all()
    grid = spatial.identity_grid(SHAPE, dtype=dt) + 0.5
    ref = spatial.grid_pull(fix.dat, grid, bound='dct2', extrapolate=True)
    assert torch.allclose(jit.dat, ref)
    assert torch.equal(jit.preview, fix.dat)           # plots: original
    assert torch.allclose(jit.lattice(), grid)
    aff = torch.eye(4, dtype=dt)
    aff[:3, :3] = 2 * aff[:3, :3]
    aff[:3, 3] = 1
    assert torch.allclose(jit.lattice(aff), 2 * grid + 1)
    # jittering a jittered image starts from the original
    assert jit.jittered('half').unjittered is fix


def test_jittered_image_random():
    fix, _ = _images()
    jit = fix.jittered('random')
    assert jit.offsets.shape == (*SHAPE, 3)
    assert jit.offsets.abs().max() <= 0.5
    assert jit.offsets.std() > 0.2
    assert torch.equal(fix.jittered('random').offsets, jit.offsets)  # seeded
    assert not torch.equal(fix.jittered('random', seed=1).offsets,
                           jit.offsets)
    with pytest.raises(ValueError):
        fix.jittered('nope')


def _check(kind, jitter, noise, samples=None):
    """Analytic vs central finite difference directional derivative"""
    fix, mov = _images(noise)
    sim = objects.Similarity(MSE(lam=1, dim=3), mov, fix, jitter=jitter)
    _jitter_fixed([sim])
    affine = nonlin = None
    if kind in ('affine', 'joint'):
        affine = objects.AffineModel('rigid', position='sym')
        affine = affine.set_dat(dim=3, dtype=dt)
        affine.samples = samples
    if kind in ('nonlin', 'joint'):
        nonlin = objects.SVFModel(steps=4, penalty=dict(
            absolute=1e-4, membrane=1e-3, bending=0.2, lame=(0.05, 0.2),
            factor=1.))
        nonlin.set_dat(fix.shape, affine=fix.affine, dtype=dt)
    step = PairwiseRegisterStep([sim], affine, nonlin, verbose=0)
    if kind == 'nonlin':
        p0 = nonlin.parameters()
        gen = torch.Generator().manual_seed(1)
        d = torch.randn(p0.shape, dtype=dt, generator=gen).movedim(-1, 0)
        d = _smooth(d).movedim(0, -1)
        f = lambda e: float(step.do_vel(p0 + e * d, in_line_search=True))
        _, g = step.do_vel(p0, grad=True)
        ana = float((g * d).sum())
    else:
        p0 = affine.parameters()
        fn = step.do_affine if kind == 'joint' else step.do_affine_only
        d = torch.as_tensor([.3, -.2, .5, .02, -.03, .01], dtype=dt)

        def f(e):
            p = p0.clone()
            p.add_(e * d)
            return float(fn(p, in_line_search=True))
        _, g = fn(p0, grad=True)
        ana = float(g @ d)
    eps = 1e-4
    fd = (f(eps) - f(-eps)) / (2 * eps)
    return ana, fd


@pytest.mark.parametrize('kind', ['affine', 'joint', 'nonlin'])
@pytest.mark.parametrize('jitter', ['half', 'random'])
def test_jitter_gives_exact_derivatives_at_identity(kind, jitter):
    ana, fd = _check(kind, jitter, noise=0.3)
    assert abs(ana - fd) <= 1e-3 * abs(fd), (ana, fd)


@pytest.mark.parametrize('jitter', ['half', 'random'])
def test_jitter_with_sampled_voxels(jitter):
    # affine-only fit on a random subset of the fixed voxels
    ana, fd = _check('affine', jitter, noise=0.3, samples=500)
    assert abs(ana - fd) <= 1e-3 * abs(fd), (ana, fd)


@pytest.mark.parametrize('kind', ['affine', 'joint', 'nonlin'])
def test_no_jitter_kink_at_identity(kind):
    # what the jitter fixes: on noisy images on the same lattice, the
    # objective has a kink at the identity, where the derivative used by
    # the registration is one-sided (here off by orders of magnitude from
    # the central finite difference). (Using the average of the one-sided
    # derivatives instead is not better in general: it is not a descent
    # direction when the solution is on one side of the kink.)
    ana, fd = _check(kind, None, noise=0.3)
    assert abs(ana - fd) > abs(fd), (ana, fd)


def test_resolved_jitter():
    from nitorch.tools.registration.losses import LCC
    fix, mov = _images()
    sim = lambda loss, j, f=fix: objects.Similarity(loss, mov, f, jitter=j)
    assert sim(MSE(), None).resolved_jitter() is None
    assert sim(MSE(), 'none').resolved_jitter() is None
    assert sim(MSE(), 'auto').resolved_jitter() == 'random'
    assert sim(MSE(), ('auto', 0.3)).resolved_jitter() == ('random', 0.3)
    assert sim(LCC(), 'auto').resolved_jitter() is None       # spatial loss
    assert sim(LCC(), 'half').resolved_jitter() == 'half'     # explicit
    ifix = objects.Image((fix.dat * 10).long(), affine=fix.affine)
    assert sim(MSE(), 'auto', ifix).resolved_jitter() is None  # discretized
    spatial_fix = copy.copy(fix)
    spatial_fix.spatial = True                                 # e.g. features
    assert sim(MSE(), 'auto', spatial_fix).resolved_jitter() is None
    with pytest.raises(ValueError):
        sim(MSE(), 'nope').resolved_jitter()


def test_fit_restores_fixed_image():
    fix, mov = _images()
    sim = objects.Similarity(MSE(lam=1, dim=3), mov, fix, jitter='half')
    affine = objects.AffineModel('rigid', position='sym')
    optim = make_affine_optim(None, 2, max_iter=2)
    PairwiseRegister([sim], affine, None, optim, verbose=0).fit()
    assert sim.fixed is fix
    assert sim.reverse().jitter == 'half'
    assert copy.deepcopy(sim).jitter == 'half'


def test_register_parse_jitter():
    from nitorch.cli.registration.register.parser import parser
    images = ['@@fix', 'f.nii', '@@mov', 'm.nii']
    jitter = lambda *a: parser.parse(['@loss', 'mse', *a] + images).loss[0].jitter
    assert jitter() == 'none'
    assert jitter('--jitter') == 'auto'
    assert jitter('--jitter', 'random') == 'random'
    assert jitter('--jitter', 'half') == 'half'
