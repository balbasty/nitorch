"""Point terms of `nitorch register`: recovery, labels, pyramids.

- Recovery of known rigid / affine / smooth nonlinear transforms from
  unpaired clouds (N != M, outliers) and paired landmarks, in both
  spaces; an affine with zooms does not collapse with `--match static`.
- Labels: one term per label (or one shared noise model).
- Point spacing and the prior variance it sets (constant across levels).
- Pyramids: the point term is at every level, state carried over.
"""
import math
import warnings
import pytest
import torch
from nitorch import spatial
from nitorch.core import linalg
from nitorch.tools.registration import objects, losses
from nitorch.tools.registration.losses.points import (
    point_spacing, spacing_variance, chamfer, gmm)
from nitorch.tools.registration.pairwise_points import (
    PointSet, PointSimilarity, transform_points, mean_space)
from nitorch.tools.registration.pairwise_pyramid import (
    sequential_pyramid, concurrent_pyramid)
from nitorch.tools.registration.pairwise_run import (
    run, _carry_point_states)
from nitorch.tools.registration.pairwise_makeobj import (
    make_affine, make_point_loss)

DTYPE = torch.double


def _ellipsoid(n, seed=0, axes=(30., 24., 18.)):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn([n, 3], generator=g, dtype=DTYPE)
    u = u / u.norm(dim=-1, keepdim=True)
    # a few bumps, so that the surface has no symmetry
    r = 1 + 0.15 * torch.sin(3 * u[:, 0]) * torch.cos(2 * u[:, 1])
    return u * r[:, None] * torch.tensor(axes, dtype=DTYPE)


def _true_affine(basis='rigid', seed=0):
    g = torch.Generator().manual_seed(seed)
    B = spatial.affine_basis(basis, 3).to(DTYPE)
    q = torch.randn([len(B)], generator=g, dtype=DTYPE) * 0.08
    q[:3] = torch.tensor([3., -2., 1.5], dtype=DTYPE)
    return linalg.expm(q, B)


def _clouds(A, n=1200, frac=0.8, outliers=0.2, seed=0):
    """fixed (n), moving: a subset of A(fixed) plus uniform outliers"""
    g = torch.Generator().manual_seed(seed + 1)
    fixed = _ellipsoid(n, seed)
    moved = spatial.affine_matvec(A, fixed)
    keep = torch.randperm(n, generator=g)[:int(frac * n)]
    moving = moved[keep]
    nout = int(outliers * len(moving))
    lo, hi = moved.min(0).values - 10, moved.max(0).values + 10
    out = lo + (hi - lo) * torch.rand([nout, 3], generator=g, dtype=DTYPE)
    return fixed, torch.cat([moving, out]), moved


def _tre(fixed, moved, affine, nonlin=None):
    est = transform_points(fixed, affine, nonlin)
    return (est - moved).norm(dim=-1).mean().item()


def _fit_affine(sim, basis='rigid', position='sym'):
    aff = make_affine(basis, position=position)
    aff, _ = run(sequential_pyramid(sim), aff, None, 'gn', None,
                 verbose=0, progressive=False)
    return aff


# ----------------------------------------------------------------------
#   Recovery
# ----------------------------------------------------------------------


@pytest.mark.parametrize('name,opt', [('gmm', {}),
                                      ('chamfer', dict(truncate=True))])
@pytest.mark.parametrize('space', ['fixed', 'moving'])
@pytest.mark.parametrize('basis', ['rigid', 'affine'])
def test_recover_affine_unpaired(name, opt, space, basis):
    A = _true_affine(basis)
    fixed, moving, moved = _clouds(A)
    sim = PointSimilarity(make_point_loss(name, **opt), PointSet(moving),
                          PointSet(fixed), space=space)
    aff = _fit_affine(sim, basis)
    tre0 = (fixed - moved).norm(dim=-1).mean().item()
    tre = _tre(fixed, moved, aff)
    assert tre < 0.3, (tre0, tre)


@pytest.mark.parametrize('name', ['mse', 'student'])
@pytest.mark.parametrize('space', ['fixed', 'moving'])
def test_recover_affine_paired(name, space):
    A = _true_affine('affine')
    g = torch.Generator().manual_seed(3)
    fixed = _ellipsoid(30)
    moving = spatial.affine_matvec(A, fixed)
    moving = moving + 0.1 * torch.randn(moving.shape, generator=g, dtype=DTYPE)
    sim = PointSimilarity(make_point_loss(name), PointSet(moving),
                          PointSet(fixed), space=space)
    aff = _fit_affine(sim, 'affine')
    assert _tre(fixed, spatial.affine_matvec(A, fixed), aff) < 0.15


@pytest.mark.parametrize('name', ['chamfer', 'gmm'])
def test_zoom_does_not_collapse(name):
    """An affine with zooms fitted with `--match static` (the default)
    recovers the scale: the warped cloud cannot shrink onto a few
    static points"""
    B = spatial.affine_basis('affine', 3).to(DTYPE)
    q = torch.zeros(len(B), dtype=DTYPE)
    A = linalg.expm(q, B)
    A[:3, :3] *= 1.3                    # moving is 30% larger
    fixed, moving, moved = _clouds(A, outliers=0.)
    sim = PointSimilarity(make_point_loss(name), PointSet(moving),
                          PointSet(fixed), space='fixed')
    aff = _fit_affine(sim, 'affine')
    full = aff.exp().double()
    full = full.matmul(full)            # symmetric position
    scale = full[:3, :3].det().abs() ** (1 / 3)
    assert abs(scale - 1.3) < 0.03, scale
    assert _tre(fixed, moved, aff) < 0.5


def _true_field(p):
    return 2. * torch.stack([torch.sin(p[:, 1] / 12),
                             torch.cos(p[:, 0] / 14),
                             torch.sin(p[:, 2] / 10)], -1)


@pytest.mark.parametrize('space', ['fixed', 'moving'])
def test_recover_svf(space):
    """Smooth nonlinear deformation of a dense surface cloud"""
    fixed = _ellipsoid(3000, axes=(30., 26., 22.))
    moved = fixed + _true_field(fixed)
    g = torch.Generator().manual_seed(5)
    moving = moved[torch.randperm(len(moved), generator=g)[:2500]]
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(moving),
                          PointSet(fixed), space=space)
    space_ = mean_space(pointsets=[sim.fixed, sim.moving],
                        voxel_size=4, pad=10)
    nonlin = objects.SVFModel(steps=8)
    nonlin.set_dat(space_.shape, affine=space_.affine.to(DTYPE), dtype=DTYPE)
    from nitorch.tools.registration.pairwise_makeobj import make_nonlin_optim
    optim = make_nonlin_optim('gn', 2, nonlin=nonlin, max_iter=20)
    _, nonlin = run(sequential_pyramid(sim, levels=2), None, nonlin,
                    None, optim, verbose=0)
    tre0 = (fixed - moved).norm(dim=-1).mean().item()
    tre = _tre(fixed, moved, None, nonlin)
    assert tre < 0.25 * tre0, (tre0, tre)
    assert tre < 0.6, (tre0, tre)


# ----------------------------------------------------------------------
#   Labels
# ----------------------------------------------------------------------


def _labelled(shared):
    fixed = _ellipsoid(400)
    moving = fixed + 1.
    lab = (fixed[:, 2] > 0).long() + 1
    mov_lab = lab.clone()
    mov_lab[:5] = 7                 # only in the moving cloud
    sim = PointSimilarity(make_point_loss('chamfer'),
                          PointSet(moving, labels=mov_lab),
                          PointSet(fixed, labels=lab),
                          shared_noise=shared)
    return sim, fixed, moving


def test_labels_per_label_terms():
    with pytest.warns(UserWarning, match='not present in both'):
        sim, fixed, moving = _labelled(False)
    assert len(list(sim.losses())) == 2
    ll, g, h = sim.evaluate(sim.warped_set.dat, grad=True, hess=True)
    assert torch.isfinite(ll)
    assert (g[:5] == 0).all() and (h[:5] == 0).all()    # ignored points
    # each label has its own precision
    lams = []
    for term in sim._terms:
        x = sim.warped_set.dat[term.widx]
        y = sim.static_set.dat[term.sidx]
        _, _, _, prm = chamfer(x, y, side='reverse', grad=True, hess=True,
                               prior_variance=term.loss.prior_variance,
                               return_params=True)
        lams.append(prm['reverse']['lam'])
    assert len(lams) == 2


def test_labels_shared_noise():
    with pytest.warns(UserWarning):
        sim, fixed, moving = _labelled(True)
    assert len(list(sim.losses())) == 1
    ll, g, h = sim.evaluate(sim.warped_set.dat, grad=True, hess=True)
    assert torch.isfinite(ll) and (g[:5] == 0).all()


def test_shared_labels_match_within_label():
    """chamfer / gmm with labels only match points of the same label"""
    x = torch.tensor([[0., 0, 0], [10., 0, 0]], dtype=DTYPE)
    y = torch.tensor([[0.5, 0, 0], [9.5, 0, 0]], dtype=DTYPE)
    lx = torch.tensor([1, 2])
    ly = torch.tensor([2, 1])       # swapped: nearest point is not allowed
    ll_lab = chamfer(x, y, side='forward', lam=1., labels=lx,
                     fixed_labels=ly, grad=False, hess=False)
    ll_ref = chamfer(x[:1], y[1:], side='forward', lam=1., grad=False,
                     hess=False) + \
        chamfer(x[1:], y[:1], side='forward', lam=1., grad=False, hess=False)
    assert torch.allclose(ll_lab, 0.5 * ll_ref)
    ll_lab = gmm(x, y, sigma=1., w=0., labels=lx, fixed_labels=ly,
                 grad=False, hess=False)
    ll_ref = gmm(x[:1], y[1:], sigma=1., w=0., grad=False, hess=False) + \
        gmm(x[1:], y[:1], sigma=1., w=0., grad=False, hess=False)
    assert torch.allclose(ll_lab, 0.5 * ll_ref)


def test_paired_labels_must_match():
    p = _ellipsoid(20)
    with pytest.raises(ValueError):
        PointSimilarity(make_point_loss('mse'),
                        PointSet(p, labels=torch.arange(20)),
                        PointSet(p, labels=torch.arange(20).flip(0)))
    with pytest.raises(ValueError):
        PointSimilarity(make_point_loss('mse'), PointSet(p), PointSet(p[:10]))


# ----------------------------------------------------------------------
#   Spacing and prior variance
# ----------------------------------------------------------------------


def test_point_spacing():
    grid = torch.stack(torch.meshgrid(*[torch.arange(12.)] * 3,
                                      indexing='ij'), -1).reshape(-1, 3)
    grid = grid * 1.5
    assert abs(point_spacing(grid) - 1.5) < 1e-6
    assert abs(point_spacing(grid, nsamples=100000) - 1.5) < 1e-6
    # bbox: (prod(extent) / N)^(1/3) ~ h (1 - 1/12) for a full grid
    assert abs(point_spacing(grid, 'bbox') - 1.5 * 11 / 12) < 1e-6
    # a curve: bbox overestimates its spacing, nn does not
    t = torch.linspace(0, 1, 1000)[:, None]
    curve = torch.cat([100 * t, 50 * t.square(), 30 * t.sqrt()], -1)
    assert point_spacing(curve, 'bbox') > 5 * point_spacing(curve)
    assert spacing_variance(2., 3) == pytest.approx(1.)


@pytest.mark.parametrize('match', ['static', 'warped'])
def test_prior_variance_from_spacing(match):
    fixed = _ellipsoid(500, seed=0)
    moving = _ellipsoid(2000, seed=1)       # denser
    sim = PointSimilarity(make_point_loss('chamfer', match=match),
                          PointSet(moving), PointSet(fixed), space='fixed')
    # static -> nearest warped (moving) point; warped -> nearest fixed
    h = point_spacing(moving if match == 'static' else fixed)
    pv = sim._terms[0].loss.prior_variance
    assert pv == pytest.approx(3 * h * h / 12)
    # explicit value wins; paired losses: 1 mm^2
    sim = PointSimilarity(make_point_loss('gmm', prior_variance=2.),
                          PointSet(moving), PointSet(fixed))
    assert sim._terms[0].loss.prior_variance == 2.
    sim = PointSimilarity(make_point_loss('mse'), PointSet(fixed),
                          PointSet(fixed))
    assert sim._terms[0].loss.prior_variance == 1.


# ----------------------------------------------------------------------
#   Pyramids and state
# ----------------------------------------------------------------------


def _image_term():
    dat = torch.rand([1, 16, 16, 16])
    img = objects.ImagePyramid(dat, levels=[0, 1, 2], affine=torch.eye(4))
    return objects.Similarity('mse', img, img)


def test_sequential_pyramid_replicates_points():
    fixed = _ellipsoid(300)
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(fixed + 1),
                          PointSet(fixed))
    levels = sequential_pyramid(_image_term() + 2 * sim)
    assert len(levels) == 3
    pvs = set()
    for level in levels:
        terms = [t for t in level if isinstance(t, PointSimilarity)]
        assert len(terms) == 1 and terms[0].factor == 2
        assert terms[0].moving is sim.moving        # shared data
        assert terms[0]._terms[0].loss is not sim._terms[0].loss
        pvs.add(terms[0]._terms[0].loss.prior_variance)
    assert len(pvs) == 1        # constant across levels
    # pure points: as many levels as asked
    assert len(sequential_pyramid(sim, levels=3)) == 3
    assert len(sequential_pyramid(sim)) == 1


def test_concurrent_pyramid_keeps_points_once():
    fixed = _ellipsoid(300)
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(fixed + 1),
                          PointSet(fixed))
    loss = concurrent_pyramid(_image_term() + 2 * sim)
    terms = [t for t in loss if isinstance(t, PointSimilarity)]
    assert len(terms) == 1 and terms[0].factor == pytest.approx(2)
    assert len(list(loss)) == 4
    loss = concurrent_pyramid(sim)
    assert len(list(loss)) == 1


def test_state_carried_across_levels():
    fixed = _ellipsoid(500)
    moving = fixed + 1.
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(moving),
                          PointSet(fixed))
    levels = sequential_pyramid(sim, levels=2)
    levels[0].evaluate(levels[0].warped_set.dat, grad=True)
    state = levels[0].get_state()
    assert state[0]['sigma2'] is not None
    assert levels[1].get_state() is None or \
        levels[1].get_state()[0]['sigma2'] is None
    _carry_point_states(levels[0], levels[1])
    assert torch.equal(levels[1].get_state()[0]['sigma2'], state[0]['sigma2'])

    # in a run: the finest level starts from the coarse level's estimate
    seen = []
    from nitorch.tools.registration import pairwise_run as pr

    def spy(src, dst):
        _carry_point_states(src, dst)
        seen.append(dst.get_state()[0]['sigma2'])

    orig, pr._carry_point_states = pr._carry_point_states, spy
    try:
        levels = sequential_pyramid(sim, levels=2)
        _fit_levels = run(levels, make_affine('rigid'), None, 'gn', None,
                          verbose=0, progressive=False)
    finally:
        pr._carry_point_states = orig
    assert len(seen) == 1 and seen[0] is not None


def test_affine_shoot_fixed_space():
    """affine + shoot with a point term in fixed space: the cached
    shoot transform is read back (regression: UnboundLocalError)"""
    A = _true_affine('rigid')
    fixed, moving, moved = _clouds(A, n=400, outliers=0.)
    sim = PointSimilarity(make_point_loss('gmm'), PointSet(moving),
                          PointSet(fixed), space='fixed')
    space_ = mean_space(pointsets=[sim.fixed, sim.moving],
                        voxel_size=8, pad=10)
    nonlin = objects.ShootModel()
    nonlin.set_dat(space_.shape, affine=space_.affine.to(DTYPE), dtype=DTYPE)
    from nitorch.tools.registration.pairwise_makeobj import (
        make_nonlin_optim, make_affine_optim)
    aff = make_affine('rigid', position='sym')
    optim = make_nonlin_optim('gn', 2, nonlin=nonlin, max_iter=3)
    aoptim = make_affine_optim('gn', 2, max_iter=10)
    aff, nonlin = run(sequential_pyramid(sim, levels=2), aff, nonlin,
                      aoptim, optim, verbose=0)
    tre0 = (fixed - moved).norm(dim=-1).mean().item()
    tre = _tre(fixed, moved, aff, nonlin)
    assert tre < 0.5 * tre0, (tre0, tre)
