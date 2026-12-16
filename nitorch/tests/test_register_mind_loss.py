import copy

import pytest
import torch

from nitorch import spatial
from nitorch.cli.registration.register.parser import parser
from nitorch.cli.registration.register.cli import check_options
from nitorch.core.cli import ParseError
from nitorch.tools.registration import losses
from nitorch.tools.registration.pairwise_makeobj import make_loss


def _images(shape=(8, 9, 10)):
    torch.manual_seed(0)
    fixed = spatial.smooth(torch.rand(1, *shape, dtype=torch.double),
                           fwhm=[1.5] * 3, dim=3)
    moving = spatial.smooth(torch.rand(1, *shape, dtype=torch.double),
                            fwhm=[1.5] * 3, dim=3)
    return moving, fixed


@pytest.mark.parametrize('base, kwargs', [
    ('mse', dict(lam=1.)),
    ('lcc', dict(patch=4)),
])
def test_mind_loss_gradient_matches_finite_differences(base, kwargs):
    moving, fixed = _images()
    loss = losses.MINDLoss(base=base, dim=3, **kwargs)
    ll, g = loss.loss_grad(moving, fixed, dim=3)
    assert torch.allclose(ll, loss.loss(moving, fixed, dim=3))
    torch.manual_seed(1)
    for _ in range(3):
        d = torch.randn_like(moving)
        eps = 1e-5
        num = (loss.loss(moving + eps * d, fixed, dim=3)
               - loss.loss(moving - eps * d, fixed, dim=3)) / (2 * eps)
        assert torch.allclose((g * d).sum(), num, rtol=1e-4, atol=1e-8)


def test_mind_loss_zero_when_identical():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    ll, g = loss.loss_grad(fixed.clone(), fixed, dim=3)
    assert ll.abs() < 1e-12 and g.abs().max() < 1e-10


def test_mind_loss_contrast_invariance():
    # MIND features (hence the loss) do not change under an affine
    # change of contrast of the moving image
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    assert torch.allclose(loss.loss(moving, fixed, dim=3),
                          loss.loss(5 - 3 * moving, fixed, dim=3))


def test_mind_loss_caches_fixed_features():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    f1 = loss.fixed_features(fixed, 3)
    assert loss.fixed_features(fixed, 3) is f1          # cached
    fixed.add_(1)                                        # in-place change
    assert loss.fixed_features(fixed, 3) is not f1      # recomputed
    other = fixed.clone()
    assert loss.fixed_features(other, 3) is not f1


def test_mind_loss_deepcopy_drops_cache():
    moving, fixed = _images()
    loss = losses.MINDLoss(base='mse', lam=1., dim=3)
    loss.fixed_features(fixed, 3)
    new = copy.deepcopy(loss)
    assert new._fixed_cache is None and loss._fixed_cache is not None
    assert isinstance(new.base, losses.MSE) and new.base is not loss.base


def test_make_loss_mind():
    obj = make_loss('mind', fwhm=[2.], radius=1, base='lcc', patch=[5],
                    weight=None)
    assert isinstance(obj, losses.MINDLoss)
    assert obj.spatial and obj.order == 2
    assert obj.fwhm == 2 and obj.radius == 1
    assert isinstance(obj.base, losses.LCC) and obj.base.patch == [5]
    obj = make_loss('mind', weight=3.)
    assert isinstance(obj.base, losses.MSE) and obj.base.lam == 3.


IMAGES = ['@@fix', 'fix.nii', '@@mov', 'mov.nii']


def test_register_parse_mind_loss():
    opt = parser.parse(['@loss', 'mind', '-f', '2', '-r', '1', '--base', 'lcc',
                        '-p', '5'] + IMAGES)
    loss = opt.loss[0]
    assert loss.name == 'mind'
    assert loss.fwhm == 2. and loss.radius == 1
    assert loss.base == 'lcc' and loss.patch == [5.]
    opt = parser.parse(['@loss', 'mind'] + IMAGES)
    assert opt.loss[0].base == 'mse'


def test_register_mind_loss_rejects_image_mind():
    opt = parser.parse(['@loss', 'mind', '@@fix', 'fix.nii', '--mind',
                        '@@mov', 'mov.nii'])
    with pytest.raises(ParseError, match='--mind'):
        check_options(opt)


def test_mind_loss_hessian_is_unbiased_diagonal_estimate():
    # exact diag(J^T H J) on a tiny volume vs the average of many probes
    torch.manual_seed(0)
    moving = spatial.smooth(torch.rand(1, 5, 5, 5, dtype=torch.double),
                            fwhm=[1.5] * 3, dim=3)
    fixed = spatial.smooth(torch.rand(1, 5, 5, 5, dtype=torch.double),
                           fwhm=[1.5] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', lam=2., dim=3, presmooth=0,
                           hessian='probes', probes=4000, probe_smooth=0)
    ll, g, h = loss.loss_grad_hess(moving, fixed, dim=3)
    ll2, g2 = loss.loss_grad(moving, fixed, dim=3)
    assert torch.allclose(ll, ll2) and torch.allclose(g, g2)
    J = torch.autograd.functional.jacobian(
        lambda x: loss.features(x, 3), moving).reshape(-1, moving.numel())
    _, _, hf = loss.base.loss_grad_hess(loss.features(moving, 3),
                                        loss.fixed_features(fixed, 3), dim=3)
    hf = hf.expand(loss.features(moving, 3).shape).reshape(-1)
    exact = (J.square() * hf[:, None]).sum(0).reshape(moving.shape)
    assert (h >= 0).all()
    rel = (h - exact).abs().sum() / exact.abs().sum()
    assert rel < 0.05, rel


@pytest.mark.parametrize('radius, presmooth', [(0, 0), (0, 1.5), (1, 1.5)])
def test_mind_loss_majorizer_bounds_gauss_newton(radius, presmooth):
    torch.manual_seed(0)
    n = 8
    w = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    f = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', dim=3, radius=radius, presmooth=presmooth,
                           hessian='majorizer')
    fm = loss.features(w, 3)
    _, _, lam = loss.base.loss_grad_hess(fm, loss.features(f, 3), dim=3)
    J = torch.autograd.functional.jacobian(
        lambda t: loss.features(t, 3), w).reshape(fm.numel(), -1)
    H = J.T @ (lam.expand_as(fm).reshape(-1)[:, None] * J)
    M = loss.majorizer(w, lam, 3).reshape(-1)
    Mi = M.rsqrt()
    assert torch.linalg.eigvalsh(Mi[:, None] * H * Mi[None, :]).max() <= 1
    # loss_grad_hess returns the majorizer when asked to
    _, _, h = loss.loss_grad_hess(w, f, dim=3)
    assert torch.allclose(h.reshape(-1), M)


def test_mind_loss_mixed_hessian():
    moving, fixed = _images()
    kw = dict(base='mse', lam=1., dim=3, probe_smooth=0)
    _, _, hp = losses.MINDLoss(hessian='probes', **kw).loss_grad_hess(moving, fixed, dim=3)
    _, _, hm = losses.MINDLoss(hessian='majorizer', **kw).loss_grad_hess(moving, fixed, dim=3)
    for a in (0., 0.3, 1.):
        _, _, h = losses.MINDLoss(hessian='mix', hessian_weight=a, **kw).loss_grad_hess(
            moving, fixed, dim=3)
        ref = hp.clamp_min(1e-300) ** (1 - a) * hm ** a
        assert torch.allclose(h, ref, rtol=1e-6)


def test_register_parse_mind_hessian():
    opt = parser.parse(['@loss', 'mind', '--hessian', 'majorizer',
                        '--hessian-weight', '0.5'] + IMAGES)
    assert opt.loss[0].hessian == 'majorizer' and opt.loss[0].hessian_weight == 0.5
    opt = parser.parse(['@loss', 'mind'] + IMAGES)
    assert opt.loss[0].hessian == 'mix' and opt.loss[0].hessian_weight == 0.4
    obj = make_loss('mind', hessian='probes', hessian_weight=[0.4])
    assert obj.hessian == 'probes' and obj.hessian_weight == 0.4


def test_mind_loss_default_hessian_does_not_overshoot():
    # with the default (mixed, smoothed) Hessian, a unit Gauss-Newton step
    # does not overshoot: lambda_max(h^-1/2 H h^-1/2) < 2
    torch.manual_seed(0)
    n = 8
    w = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    f = spatial.smooth(torch.rand(1, n, n, n, dtype=torch.double), fwhm=[1.] * 3, dim=3)
    loss = losses.MINDLoss(base='mse', dim=3)
    fm = loss.features(w, 3)
    _, _, lam = loss.base.loss_grad_hess(fm, loss.features(f, 3), dim=3)
    J = torch.autograd.functional.jacobian(
        lambda t: loss.features(t, 3), w).reshape(fm.numel(), -1)
    H = J.T @ (lam.expand_as(fm).reshape(-1)[:, None] * J)
    _, _, h = loss.loss_grad_hess(w, f, dim=3)
    hi = h.reshape(-1).rsqrt()
    assert torch.linalg.eigvalsh(hi[:, None] * H * hi[None, :]).max() < 2


# ----------------------------------------------------------------------
#   lagged mode
# ----------------------------------------------------------------------

def _lagged_setup(n=16):
    from nitorch.tools.registration.objects import Image
    torch.manual_seed(0)
    x = spatial.smooth(torch.randn(1, n, n, n, dtype=torch.double),
                       fwhm=[4] * 3, dim=3)
    fix = spatial.smooth(torch.randn(1, n, n, n, dtype=torch.double),
                         fwhm=[4] * 3, dim=3) + x
    mov = Image(x, bound='dct2', extrapolate=True)
    mask = torch.zeros(1, n, n, n, dtype=torch.double)
    mask[:, 4:-4, 4:-4, 4:-4] = 1
    c, s = 0.955336489125606, 0.29552020666133955     # rotation of 0.3 rad
    rot = torch.as_tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.double)
    c0 = (n - 1) / 2
    idt = spatial.identity_grid([n] * 3, dtype=torch.double)
    grid = lambda t: (idt - c0) @ rot.T + c0 + t
    return mov, fix, mask, grid


def test_mind_loss_lagged_translation_gradient_is_exact():
    # MIND commutes with translations: the lagged gradient wrt a
    # translation (in moving voxels) is the exact one
    from nitorch.tools.registration import utils as regutils
    mov, fix, mask, grid = _lagged_setup()
    t0 = torch.as_tensor([.3, -.2, .1], dtype=torch.double)
    lagged = losses.MINDLoss(lagged=True, lam=1.)
    exact = losses.MINDLoss(lam=1.)
    w = mov.pull(grid(t0))
    ll, g, h = lagged.loss_grad_hess(w, fix, dim=3, mask=mask)
    assert g.shape[0] == 6 and h.shape[0] in (1, 6) and (h >= 0).all()
    mugrad = lagged.gradient_image(mov).pull_grad(grid(t0))
    assert mugrad.shape == (6, 16, 16, 16, 3)
    gl = regutils.jg(mugrad, g).sum([0, 1, 2])
    _, g0 = exact.loss_grad(w, fix, dim=3, mask=mask)
    ge = regutils.jg(mov.pull_grad(grid(t0)), g0).sum([0, 1, 2])
    assert torch.allclose(gl, ge, rtol=1e-6, atol=1e-10)
    eps = 1e-4
    for d in range(3):
        e = torch.zeros(3, dtype=torch.double)
        e[d] = eps
        fd = (lagged.loss(mov.pull(grid(t0 + e)), fix, dim=3, mask=mask) -
              lagged.loss(mov.pull(grid(t0 - e)), fix, dim=3, mask=mask)) / (2 * eps)
        assert torch.allclose(gl[d], fd, rtol=1e-3, atol=1e-8)


def test_mind_loss_lagged_requires_fixed_lattice():
    mov, fix, mask, grid = _lagged_setup()
    lagged = losses.MINDLoss(lagged=True, lam=1.)
    assert losses.MINDLoss().gradient_image(mov) is mov
    with pytest.raises(RuntimeError):   # no evaluation yet
        lagged.gradient_image(mov)
    t0 = torch.zeros(3, dtype=torch.double)
    lagged.loss_grad(mov.pull(grid(t0)), fix, dim=3, mask=mask)
    assert lagged.gradient_image(mov) is not mov
    with pytest.raises(NotImplementedError):
        lagged.gradient_image(mov).pull_grad(grid(t0)[:8])
    assert copy.deepcopy(lagged)._lag_grad is None


def test_register_parse_mind_lagged():
    opt = parser.parse(['@loss', 'mind', '--lagged'] + IMAGES)
    assert opt.loss[0].lagged is True
    opt = parser.parse(['@loss', 'mind'] + IMAGES)
    assert not opt.loss[0].lagged
    assert make_loss('mind', lagged=True).lagged
    assert not make_loss('mind').lagged


def test_mind_loss_presmooth_constant_in_mm_across_levels():
    from nitorch.tools.registration import objects
    from nitorch.tools.registration.pairwise_pyramid import sequential_pyramid
    loss = losses.MINDLoss(presmooth=1.5)
    loss._fixed_cache = 'stale'
    loss.set_level(2)
    assert loss.presmooth == 1.5 / 4 and loss.presmooth_finest == 1.5
    assert loss._fixed_cache is None
    loss.set_level(0)
    assert loss.presmooth == 1.5
    assert losses.MINDLoss(presmooth=0).support() <= loss.support()

    # each level of a pyramid gets its own copy, with its own scale
    x = torch.rand(1, 16, 16, 16)
    fix = objects.ImagePyramid(x, levels=3)
    mov = objects.ImagePyramid(x, levels=3)
    pyr = sequential_pyramid(objects.Similarity(losses.MINDLoss(), mov, fix))
    smooth = [level.loss.presmooth for level in pyr]     # coarse to fine
    assert smooth == [1.5 / 4, 1.5 / 2, 1.5], smooth
