"""MIND features recomputed after warping (`--mind`, `@loss mind`).

The features of the moving image are computed on the warped image (in
the fixed space) and treated as an image that moves with the transform:
their spatial gradients are the response of MIND to the gradients of the
warped intensities, which is exact for translations.
"""
import pytest
import torch
from nitorch import spatial
from nitorch.tools.registration import objects
from nitorch.tools.registration.features import MINDFeatures
from nitorch.tools.registration.losses import MSE
from nitorch.tools.registration.pairwise_impl import PairwiseRegisterStep
from nitorch.tools.registration.pairwise_makeobj import make_image
from nitorch.cli.registration.register.parser import parser
from nitorch.cli.registration.register.cli import (
    check_options, expand_mind_loss)
from nitorch.core.cli import ParseError

dt = torch.double
N = 16


def _smooth(x, n=3):
    for _ in range(n):
        for d in range(1, 4):
            x = (x + x.roll(1, d) + x.roll(-1, d)) / 3
    return x


def _images():
    g = torch.Generator().manual_seed(0)
    x = _smooth(torch.randn([1, N, N, N], dtype=dt, generator=g), 4)
    y = _smooth(torch.randn([1, N, N, N], dtype=dt, generator=g), 4)
    fix = x + 0.2 * y
    mov = (-2 * x + 1).exp()                       # another "contrast"
    return fix, mov


def test_features_shapes_and_scale():
    f = MINDFeatures()
    x = torch.rand(2, 8, 9, 10, dtype=dt)
    assert f(x).shape == (12, 8, 9, 10) and f.nb_features(3) == 6
    assert MINDFeatures(radius=1)(x).shape == (2 * 26, 8, 9, 10)
    assert MINDFeatures(presmooth=1.5, scale=4).smoothing == 1.5 / 4
    assert MINDFeatures(presmooth=1.5, scale=4).support() <= f.support()
    m = torch.ones(1, 8, 9, 10, dtype=dt)
    m[..., 4, :, :] = 0
    e = f.erode_mask(m, 3)
    r = f.support()
    assert (e[..., 4 - r:4 + r + 1, :, :] == 0).all()
    assert (e[..., 0, :, :] == 1).all()      # image border is not masked


@pytest.mark.parametrize('radius', [0, 1])
@pytest.mark.parametrize('presmooth', [0, 1.5])
def test_features_match_spatial_mind_and_analytic_jvp(radius, presmooth):
    torch.manual_seed(0)
    f = MINDFeatures(radius=radius, presmooth=presmooth)
    x = torch.rand(2, 12, 13, 14, dtype=dt)
    x[:, 3:6] = 0.3                     # flat: clamped local variance
    t = torch.randn(2, 12, 13, 14, 3, dtype=dt)
    assert torch.allclose(f(x), f.reference(x), rtol=0, atol=1e-14)
    a, b = f.jvp(x, t), f.jvp_autograd(x, t)
    assert a.shape == (f.nb_features() * 2, 12, 13, 14, 3)
    assert torch.allclose(a, b, rtol=0, atol=1e-12 * b.abs().max())


def test_features_cache_follows_input():
    f = MINDFeatures()
    x = torch.rand(1, 10, 10, 10, dtype=dt)
    t = torch.randn(1, 10, 10, 10, 3, dtype=dt)
    f(x)
    x.mul_(2).add_(torch.rand_like(x))  # in place: the cache is stale
    assert torch.allclose(f.jvp(x, t), f.jvp_autograd(x, t), atol=1e-10)
    y = x.clone()                       # other tensor
    assert torch.allclose(f(y), f.reference(y), atol=1e-14)
    import copy
    assert '_cache' not in copy.deepcopy(f).__dict__


def test_feature_image_pull_and_gradient_exact_for_translations():
    fix, mov = _images()
    img = objects.FeatureImage(objects.Image(mov, bound='dct2',
                                             extrapolate=True),
                               MINDFeatures())
    idt = spatial.identity_grid([N] * 3, dtype=dt)
    assert torch.allclose(img.pull(idt), img.dat)
    t0 = torch.as_tensor([.3, -.2, .1], dtype=dt)
    g = img.pull_grad(idt + t0)                      # (K, *spatial, D)
    assert g.shape == (6, N, N, N, 3)
    eps = 1e-4
    for d in range(3):
        e = torch.zeros(3, dtype=dt)
        e[d] = eps
        fd = (img.pull(idt + t0 + e) - img.pull(idt + t0 - e)) / (2 * eps)
        inner = (slice(None), *[slice(4, -4)] * 3)
        assert torch.allclose(g[..., d][inner], fd[inner], atol=1e-6), d


def _step(kind):
    fix, mov = _images()
    ex = MINDFeatures()
    F = objects.FeatureImage(objects.Image(fix, bound='dct2', extrapolate=True), ex)
    M = objects.FeatureImage(objects.Image(mov, bound='dct2', extrapolate=True), ex)
    sim = objects.Similarity(MSE(lam=1, dim=3), M, F)
    affine = objects.AffineModel(kind, position='sym').set_dat(dim=3, dtype=dt)
    affine.samples = 1000             # ignored: the images are spatial
    return PairwiseRegisterStep([sim], affine, None, verbose=0), affine


def test_registration_gradient_exact_for_translations():
    step, affine = _step('translation')
    p0 = affine.parameters()
    p0.add_(torch.as_tensor([.37, -.21, .13], dtype=dt))     # off the kink
    _, g = step.do_affine_only(p0, grad=True)

    def f(e):
        p = p0.clone()
        p.add_(e)
        return float(step.do_affine_only(p, in_line_search=True))
    for d in range(3):
        e = torch.zeros(3, dtype=dt)
        e[d] = 1e-4
        fd = (f(e) - f(-e)) / 2e-4
        assert abs(float(g[d]) - fd) <= 1e-3 * abs(fd) + 1e-12, (d, g, fd)
    assert step._samples and all(not v.sampled for v in step._samples.values()
                                 if hasattr(v, 'sampled'))


def test_registration_gauss_newton_step_decreases():
    step, affine = _step('rigid')
    p0 = affine.parameters()
    p0.add_(torch.as_tensor([.37, -.21, .13, .02, -.01, .03], dtype=dt))
    ll, g, h = step.do_affine_only(p0, grad=True, hess=True)
    delta = -torch.linalg.solve(h, g)
    p = p0.clone()
    p.add_(delta)
    assert float(step.do_affine_only(p, in_line_search=True)) < float(ll)


def test_make_image_mind_levels():
    x = torch.rand(1, 16, 16, 16)
    img = make_image(x, affine=spatial.affine_default([16] * 3),
                     pyramid=[0, 1, 2], mind=True)
    assert all(isinstance(level, objects.FeatureImage) for level in img)
    scales = [level.extractor.scale for level in img]
    assert scales == pytest.approx([1, 2, 4], rel=1e-3)
    assert img[0].dat.shape[0] == 6 and img[0].spatial
    img = make_image(x, mind=[2, 1])
    ex = img[0].extractor
    assert (ex.fwhm, ex.radius, ex.presmooth) == (2, 1, 1.5)


IMAGES = ['@@fix', 'fix.nii', '@@mov', 'mov.nii']


def test_register_parse_mind_image_option():
    opt = parser.parse(['@loss', 'mse', '@@fix', 'f.nii', '--mind',
                        '@@mov', 'm.nii', '--mind', '2', '1', '1'])
    assert list(opt.loss[0].fix.mind) == [1, 0, 1.5]
    assert list(opt.loss[0].mov.mind) == [2, 1, 1]


def test_mind_loss_is_a_shortcut():
    opt = parser.parse(['@loss', 'mind', '-f', '2', '-g', '1'] + IMAGES)
    check_options(opt)
    expand_mind_loss(opt)
    loss = opt.loss[0]
    assert loss.name == 'mse'
    assert list(loss.fix.mind) == list(loss.mov.mind) == [2, 0, 1]
    opt = parser.parse(['@loss', 'mind', '--base', 'lcc', '-p', '5'] + IMAGES)
    expand_mind_loss(opt)
    assert opt.loss[0].name == 'lcc' and opt.loss[0].patch == [5.]
    opt = parser.parse(['@loss', 'mse'] + IMAGES)
    expand_mind_loss(opt)
    assert opt.loss[0].name == 'mse' and not opt.loss[0].fix.mind


def test_mind_loss_rejects_image_mind():
    opt = parser.parse(['@loss', 'mind', '@@fix', 'fix.nii', '--mind',
                        '@@mov', 'mov.nii'])
    with pytest.raises(ParseError):
        check_options(opt)


def test_make_image_rmind():
    from nitorch.core import utils
    x = torch.rand(1, 16, 16, 16)
    img = make_image(x, affine=spatial.affine_default([16] * 3),
                     pyramid=[0, 1], rmind=True)
    assert not any(isinstance(level, objects.FeatureImage) for level in img)
    ref = spatial.rmind(img[0].preview, dim=3, radius=2, fwhm=1,
                        bound=img[0].bound)
    ref = utils.movedim(ref, -1, 0).reshape([-1, 16, 16, 16])
    assert torch.allclose(img[0].dat, ref)
    assert torch.equal(img[0].preview, x)            # display: intensities
    with pytest.raises(ValueError):
        make_image(x, mind=True, rmind=True)


def test_register_parse_rmind():
    opt = parser.parse(['@loss', 'mse', '@@fix', 'f.nii', '--rmind',
                        '@@mov', 'm.nii', '--rmind', '2', '1'])
    assert list(opt.loss[0].fix.rmind) == [1, 2]
    assert list(opt.loss[0].mov.rmind) == [2, 1]
    check_options(opt)
    opt = parser.parse(['@loss', 'mse', '@@fix', 'f.nii', '--rmind', '--mind',
                        '@@mov', 'm.nii'])
    with pytest.raises(ParseError):
        check_options(opt)
    opt = parser.parse(['@loss', 'mind', '@@fix', 'f.nii', '--rmind',
                        '@@mov', 'm.nii'])
    with pytest.raises(ParseError):
        check_options(opt)
