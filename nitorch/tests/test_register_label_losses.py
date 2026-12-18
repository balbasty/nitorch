"""Losses for sparse label maps (e.g., vessels): dot/ndot/sqz and edt.

- derivatives of `prod`, `normprod`, `squeezed_prod` and `edt`
- Hessian shapes when a (C|1, *spatial) mask is passed (as the
  registration loop does)
- `edt` in `nitorch register`: distance maps computed internally
"""
import math
import numpy as np
import torch
import pytest

from nitorch.tools.registration.losses.prod import (
    prod, normprod, squeezed_prod)
from nitorch.tools.registration.losses.edt import (
    edt, distance_map, grid_variance, EDTLoss)
from nitorch.tools.registration.losses.mse import gamma_nlp

dt = torch.double


def autograd_derivatives(fn, moving, fixed, **kwargs):
    """Gradient and diagonal Hessian (by autograd) wrt `moving`"""
    x = moving.clone().requires_grad_()
    ll = fn(x, fixed, grad=False, hess=False, **kwargs)
    g, = torch.autograd.grad(ll, x, create_graph=True)
    if not g.requires_grad:  # linear loss
        return g, torch.zeros_like(g)
    h = torch.stack([
        torch.autograd.grad(g.flatten()[i], x, retain_graph=True)[0]
        .flatten()[i] for i in range(x.numel())]).reshape(x.shape)
    return g.detach(), h


def random_images(nc=1, shape=(5, 4, 3), seed=0):
    g = torch.Generator().manual_seed(seed)
    moving = torch.rand([nc, *shape], dtype=dt, generator=g)
    fixed = 3 * torch.rand([nc, *shape], dtype=dt, generator=g)
    return moving, fixed


@pytest.mark.parametrize('fn', [prod, normprod, squeezed_prod])
def test_prod_gradients(fn):
    moving, fixed = random_images()
    _, g, h = fn(moving, fixed, dim=3)
    ga, ha = autograd_derivatives(fn, moving, fixed, dim=3)
    assert torch.allclose(g, ga)
    assert (h >= 0).all()
    if fn is squeezed_prod:
        # magnitude of the (concave) true Hessian
        assert torch.allclose(h, ha.abs())
    if fn is normprod:
        # upper bound of the Gauss-Newton diagonal
        nvox_m = moving.sum()
        r = (moving * fixed).sum() / nvox_m
        assert (h >= (fixed - r).square() / nvox_m.square() - 1e-12).all()


@pytest.mark.parametrize('fn', [prod, normprod, squeezed_prod, edt])
def test_hessian_shape_with_mask(fn):
    moving, fixed = random_images(1)
    mask = torch.rand([1, *moving.shape[1:]], dtype=dt)
    _, g, h = fn(moving, fixed, dim=3, mask=mask)
    assert g.shape == moving.shape
    assert h.dim() == moving.dim()
    assert torch.broadcast_shapes(h.shape, moving.shape) == moving.shape


def test_normprod_perfect_fit_is_finite():
    moving = torch.zeros([1, 6, 5, 1], dtype=dt)
    moving[:, 2] = 1
    fixed = 1 - moving    # distance map: zero on the moving labels
    out = normprod(moving, fixed, dim=3)
    assert all(torch.isfinite(t).all() for t in out)
    assert out[0] == 0


@pytest.mark.parametrize('nu', [None, 1])
def test_edt_derivatives(nu):
    labels, _ = random_images(2, seed=1)
    labels = (labels > 0.7).to(dt)
    _, dist = random_images(2, seed=2)
    moving, fixed = dist, labels
    mask = torch.rand([1, *labels.shape[1:]], dtype=dt)
    _, g, h = edt(moving, fixed, dim=3, nu=nu, mask=mask)
    ga, ha = autograd_derivatives(edt, moving, fixed, dim=3,
                                  nu=nu, mask=mask)
    assert torch.allclose(g, ga)
    assert (h >= 0).all()
    if nu is None:
        assert torch.allclose(h, ha)    # quadratic: GN is exact


def test_edt_does_not_reward_shrinking():
    # dot: removing the warped labels decreases the loss to zero
    # edt: the sum runs over the static labels, so it does not
    shape = (12, 12, 1)
    fix = torch.zeros([1, *shape], dtype=dt)
    fix[:, 3, :] = 1
    mov = torch.zeros([1, *shape], dtype=dt)
    mov[:, 6, :] = 1
    empty = torch.zeros_like(mov)
    assert prod(empty, distance_map(fix, dim=3), dim=3,
                grad=False, hess=False) == 0
    ll = edt(distance_map(mov, dim=3), fix, dim=3, grad=False, hess=False)
    # half-normal NLL with lam = 1: d^2/2 + log(pi/2)/2
    ref = 0.5 * 3. ** 2 + 0.5 * math.log(math.pi / 2)
    assert torch.allclose(ll, torch.as_tensor(ref, dtype=dt))


@pytest.mark.parametrize('nu', [None, 1])
def test_edt_weight(nu):
    labels, _ = random_images(2, seed=1)
    labels = (labels > 0.7).to(dt)
    _, dist = random_images(2, seed=2)
    moving, fixed = dist, labels
    # gaussian, fixed weight: derivatives scale with lam
    if nu is None:
        out1 = edt(moving, fixed, dim=3)
        out3 = edt(moving, fixed, dim=3, lam=3)
        for a, b in zip(out1[1:], out3[1:]):
            assert torch.allclose(3 * a, b)
    # automatic weight: MAP precision per channel, held fixed in the
    # derivatives, plus the log-prior
    s0, nu0 = 0.1, 4
    ll, g, h = edt(moving, fixed, dim=3, nu=nu, lam=None,
                   prior_variance=s0, prior_dof=nu0)
    nvox = labels.sum([1, 2, 3])
    if nu is None:
        ssq = (labels * dist.square()).sum([1, 2, 3])
        lam = (nu0 + nvox) / (ssq + nu0 * s0)
    else:
        lam = None  # IRLS fixed point: see test_registration_map_objective
    if lam is not None:
        llf, gf, hf = edt(moving, fixed, dim=3, lam=lam)
        nlp = gamma_nlp(lam, 1, nu0, s0).sum() / nvox.sum()
        assert torch.allclose(ll, llf + nlp)
        assert torch.allclose(g, gf) and torch.allclose(h, hf)
    # perfect fit: finite precision (= prior)
    moving = 1 - labels
    ll = edt(moving, fixed, dim=3, lam=None, prior_variance=s0,
             grad=False, hess=False)
    assert torch.isfinite(ll)
    # EDTLoss: automatic by default
    assert EDTLoss().lam is None


def test_grid_variance():
    assert grid_variance([1, 1, 1]) == pytest.approx(0.25)
    assert grid_variance([2, 1, 1]) == pytest.approx(0.5)


def test_distance_map():
    labels = torch.zeros([1, 7, 6, 5])
    labels[0, 2, 3, 1] = 1
    labels[0, 5, 1, 4] = 0.8
    out = distance_map(labels, dim=3, vx=[1, 2, 1])
    assert out.shape == (1, 7, 6, 5)
    grid = torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=torch.float) for s in labels.shape[1:]],
        indexing='ij'), -1) * torch.as_tensor([1., 2., 1.])
    pts = grid[labels[0] > 0.5]
    ref = (grid[..., None, :] - pts).norm(dim=-1).min(-1).values
    assert torch.allclose(out[0], ref, atol=1e-4)


# ----------------------------------------------------------------------
#   edt in `nitorch register`
# ----------------------------------------------------------------------

nib = pytest.importorskip('nibabel')


def tubes(shape, shift=0):
    """A few straight tubes (as uint8 labels), translated by
    `(shift, -shift/2, shift/2)` voxels"""
    lab = np.zeros(shape, 'uint8')
    lab[4, 3:-3, 6] = 1
    lab[3:-3, 9, 9] = 1
    lab[11, 5, 3:-3] = 1
    return np.roll(lab, (shift, -(shift // 2), shift // 2), (0, 1, 2))


def write(path, dat):
    nib.save(nib.Nifti1Image(dat, np.eye(4)), str(path))
    return str(path)


def test_cli_edt_images_by_role(tmp_path):
    # forward: fixed labels vs moving distance map; backward: moving
    # labels vs fixed distance map. No stacking.
    from nitorch.cli.registration.register.parser import parser
    from nitorch.cli.registration.register.cli import build_losses
    from nitorch.tools.registration import losses as L
    from nitorch.tools.registration.pairwise_pyramid import pyramid_levels
    fix = write(tmp_path / 'fix.nii.gz', tubes([16] * 3))
    mov = write(tmp_path / 'mov.nii.gz', tubes([16] * 3, 1))
    options = parser.parse(['@loss', 'edt', '-s', '-r', '2', '-w', 'auto',
                            '@@fix', fix, '@@mov', mov,
                            '@affine', '@pyramid', '-l', '0'])
    levels = list(pyramid_levels([[1.] * 3] * 2, [[16] * 3] * 2,
                                 **options.pyramid))
    sims, _ = build_losses(options, [{'fix': levels[0], 'mov': levels[1]}],
                           torch.device('cpu'))
    fwd, bwd = sims[0]                          # symmetric
    assert not fwd.backward and bwd.backward
    loss = fwd.loss
    assert isinstance(loss, L.EDTLoss) and loss.nu == 1
    assert loss.lam is None                     # auto by default
    assert loss.prior_variance == pytest.approx(0.25)   # 1 mm voxels
    for sim, (labfile, distfile) in ((fwd, ('fix', 'mov')),
                                     (bwd, ('mov', 'fix'))):
        lab, dist = sim.fixed.dat, sim.moving.dat
        assert lab.shape == dist.shape == (1, 16, 16, 16)
        assert sim.fixed.modulation is None
        assert sim.moving.modulation == 'distance'
        # integer labels are binarized despite the dequantization noise
        ref = torch.as_tensor(tubes([16] * 3, labfile == 'mov'),
                              dtype=lab.dtype)
        assert torch.equal(lab[0], ref)
        ref = torch.as_tensor(tubes([16] * 3, distfile == 'mov'),
                              dtype=lab.dtype)
        assert (dist[0][ref > 0] == 0).all() and (dist[0][ref == 0] >= 1).all()


def test_cli_edt_recovers_translation(tmp_path):
    from nitorch.cli.registration.register.cli import _cli
    from nitorch import io
    fix = write(tmp_path / 'fix.nii.gz', tubes([16] * 3))
    mov = write(tmp_path / 'mov.nii.gz', tubes([16] * 3, 2))
    out = str(tmp_path / 'aff.lta')
    # full pyramid: at the coarsest level, the first step used to push
    # the labels out of the field of view (zero distance = perfect fit)
    _cli(['-v', '0', '@loss', 'edt', '-s', '@@fix', fix, '@@mov', mov,
          '@affine', 'translation', '-p', 'mov', '-o', out])
    aff = io.transforms.map(out).fdata().squeeze()
    trl = aff[:3, -1]
    ref = torch.as_tensor([2., -1., 1.], dtype=trl.dtype)
    assert torch.allclose(trl, ref, atol=0.1), aff


# ----------------------------------------------------------------------
#   @@fix/@@mov -e/--edt: precomputed distance maps
# ----------------------------------------------------------------------

def scipy_edt(lab, dtype='float32'):
    ndi = pytest.importorskip('scipy.ndimage')
    return ndi.distance_transform_edt(lab == 0).astype(dtype)


def built_edt_images(tmp_path, movfile, *movargs, symmetric=False):
    """Moving distance map (forward term) and, if symmetric, moving labels
    (backward term)"""
    from nitorch.cli.registration.register.parser import parser
    from nitorch.cli.registration.register.cli import build_losses
    from nitorch.tools.registration.pairwise_pyramid import pyramid_levels
    fix = write(tmp_path / 'fix.nii.gz', tubes([16] * 3))
    sym = ['-s'] if symmetric else []
    options = parser.parse(['@loss', 'edt', *sym, '@@fix', fix,
                            '@@mov', movfile, *movargs,
                            '@affine', '@pyramid', '-l', '0'])
    levels = list(pyramid_levels([[1.] * 3] * 2, [[16] * 3] * 2,
                                 **options.pyramid))
    sims, _ = build_losses(options, [{'fix': levels[0], 'mov': levels[1]}],
                           torch.device('cpu'))
    sims = list(sims[0]) if symmetric else [sims[0]]
    dist = sims[0].moving.dat
    lab = sims[1].fixed.dat if symmetric else None
    return dist, lab


@pytest.mark.parametrize('dtype', ['float32', 'uint8'])
def test_cli_edt_precomputed_matches_computed(tmp_path, dtype):
    lab = tubes([16] * 3, 1)
    dist = scipy_edt(lab)
    if dtype == 'uint8':   # loaded with dequantization noise in [x, x+1)
        dist = np.round(dist).astype(dtype)
    computed = built_edt_images(
        tmp_path, write(tmp_path / 'mov.nii.gz', lab), symmetric=True)
    given = built_edt_images(
        tmp_path, write(tmp_path / 'movd.nii.gz', dist), '-e', symmetric=True)
    # the moving image is a single distance map: no label channel
    assert given[0].shape == computed[0].shape == (1, 16, 16, 16)
    if dtype == 'float32':
        assert torch.allclose(given[0], computed[0], atol=1e-4)
    # labels (zeros of the distance map) only for the backward term
    assert torch.equal(given[1], computed[1])


def test_cli_edt_precomputed_used_as_is(tmp_path):
    # one-sided: the distance map is the moving image, unchanged, and
    # labels are not needed (so the map does not need zeros)
    dist = scipy_edt(tubes([16] * 3)) + 1
    given, lab = built_edt_images(
        tmp_path, write(tmp_path / 'movd.nii.gz', dist), '-e')
    assert lab is None
    assert torch.allclose(given[0], torch.as_tensor(dist).to(given))


def test_cli_edt_precomputed_needs_zeros(tmp_path):
    dist = scipy_edt(tubes([16] * 3)) + 1
    with pytest.raises(ValueError, match='zero on the structures'):
        built_edt_images(tmp_path, write(tmp_path / 'movd.nii.gz', dist),
                         '-e', symmetric=True)


@pytest.mark.parametrize('args, match', [
    (['@loss', 'mse', '@@fix', 'f.nii', '@@mov', 'm.nii', '-e'],
     'only valid with `@loss edt`'),
    (['@loss', 'edt', '@@fix', 'f.nii', '-e', '-l', '@@mov', 'm.nii'],
     'exclusive'),
])
def test_cli_edt_flag_validated(args, match):
    from nitorch.core.cli import ParseError
    from nitorch.cli.registration.register.parser import parser
    from nitorch.cli.registration.register.cli import check_options
    with pytest.raises(ParseError, match=match):
        check_options(parser.parse(args + ['@affine']))


def test_cli_edt_precomputed_recovers_translation(tmp_path):
    from nitorch.cli.registration.register.cli import _cli
    from nitorch import io
    fix = write(tmp_path / 'fix.nii.gz', tubes([16] * 3))
    mov = write(tmp_path / 'movd.nii.gz', scipy_edt(tubes([16] * 3, 2)))
    out = str(tmp_path / 'aff.lta')
    _cli(['-v', '0', '@loss', 'edt', '-s', '@@fix', fix, '@@mov', mov, '-e',
          '@affine', 'translation', '-p', 'mov', '-o', out])
    trl = io.transforms.map(out).fdata().squeeze()[:3, -1]
    ref = torch.as_tensor([2., -1., 1.], dtype=trl.dtype)
    assert torch.allclose(trl, ref, atol=0.1)
