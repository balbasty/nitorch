"""Point terms of `nitorch register`: warps and chain rules.

- `warp_points` followed by the opposite direction is the identity.
- Nonlinear chain rule (`propagate_point_grad`), against finite
  differences of the perturbation each model differentiates:
  displacement (smalldef, exact), right-composed perturbation (svf,
  shoot inverse), left-composed `Id - d` (shoot forward); end to end
  wrt the velocity (cosine); the `-dD` approximation of the smalldef
  inverse; the pushed Hessian is PSD and majorises Gauss-Newton.
- Affine chain rule (`points_to_affine`), against finite differences
  (gradient) and autograd Jacobians (Gauss-Newton Hessian), in both
  spaces and the three positions, with and without a displacement.
"""
import pytest
import torch
from nitorch import spatial
from nitorch.tools.registration import objects, losses
from nitorch.tools.registration.pairwise_points import (
    PointSet, PointSimilarity, warp_points, points_to_affine,
    push_point_derivatives, transform_points, _left_right)
from nitorch.tools.registration.pairwise_impl import (
    PairwiseRegisterStep, _backward_position)

SHAPE = [10, 11, 12]
DTYPE = torch.double


def _lattice():
    lat = spatial.affine_default(SHAPE, [2., 2., 2.]).to(DTYPE)
    rot = torch.tensor([[0.95, 0.1, 0.], [-0.1, 0.95, 0.05], [0., -0.05, 1.]],
                       dtype=DTYPE)
    lat[:3, :3] = lat[:3, :3].matmul(rot)
    return lat


def _smooth_field(amplitude, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn([1, 3, *SHAPE], generator=g, dtype=DTYPE)
    v = spatial.smooth(v, fwhm=4, dim=3)[0]
    v = v / v.abs().max() * amplitude
    return v.movedim(0, -1).contiguous()


def _points(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    vox = torch.rand([n, 3], generator=g, dtype=DTYPE)
    vox = vox * (torch.tensor(SHAPE, dtype=DTYPE) - 3) + 1
    return spatial.affine_matvec(_lattice(), vox)


def _model(name, v):
    model = objects.NonLinModel.subclass(name)(steps=8)
    model.set_dat(v.clone(), affine=_lattice())
    return model


def _affine(position, seed=0, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    aff = objects.AffineModel('affine', position=position)
    aff.set_dat(torch.randn([12], generator=g, dtype=DTYPE) * scale, dim=3)
    return aff


def _quadratic(x, target, weights):
    """Simple loss of the warped points, its gradient and Hessian"""
    r = x - target
    ll = 0.5 * (weights[:, None] * r.square()).sum()
    return ll, weights[:, None] * r, weights[:, None].expand_as(r)


# ----------------------------------------------------------------------
#   Round trips
# ----------------------------------------------------------------------


@pytest.mark.parametrize('position', ['m', 'f', 's'])
def test_roundtrip_affine(position):
    p = _points()
    aff = _affine(position, scale=0.2)
    x = transform_points(p, aff, None)
    y = transform_points(x, aff, None, inverse=True)
    assert torch.allclose(y, p, atol=1e-8)


@pytest.mark.parametrize('position', ['m', 'f', 's'])
@pytest.mark.parametrize('model,tol', [('svf', 0.02), ('shoot', 0.05),
                                       ('smalldef', 0.15)])
def test_roundtrip_nonlin(model, tol, position):
    """Up to the accuracy of the numerical inverse (mean error, in mm,
    on a lattice of 2 mm with a displacement of up to 1 voxel)"""
    p = _points()
    nonlin = _model(model, _smooth_field(1.))
    aff = _affine(position, scale=0.05)
    x = transform_points(p, aff, nonlin)
    assert (x - p).norm(dim=-1).mean() > 0.5       # it moved
    y = transform_points(x, aff, nonlin, inverse=True)
    err = (y - p).norm(dim=-1)
    assert err.mean() < tol
    assert err.max() < 10 * tol


def test_warp_points_matches_image_warp():
    """Same sampling as the image forward pass: zero boundary, linear"""
    lat = _lattice()
    phi = _smooth_field(1.5)
    p = _points()
    x, _ = warp_points(p, phi, None, None, lat)
    w = spatial.affine_matvec(torch.linalg.inv(lat), p)
    disp = spatial.grid_pull(phi.movedim(-1, 0)[None], w[None, :, None, None],
                             bound='zero', extrapolate=True)[0]
    disp = disp.movedim(0, -1).reshape(-1, 3)
    ref = spatial.affine_matvec(lat, w + disp)
    assert torch.allclose(x, ref, atol=1e-10)


# ----------------------------------------------------------------------
#   Nonlinear chain rule
# ----------------------------------------------------------------------


def _pull(field, grid):
    """Sample a (*shape, D) field at (N, 1, 1, D) lattice coordinates"""
    out = spatial.grid_pull(field.movedim(-1, 0), grid, bound='zero',
                            extrapolate=True)
    return out.movedim(0, -1).reshape(-1, 3)


def _composed_warp(kind, phi, delta, eps, p, left, right, lat):
    """Warp of the points with the perturbation differentiated by each
    model's `propagate_point_grad`"""
    y = p if right is None else spatial.affine_matvec(right, p)
    w = spatial.affine_matvec(torch.linalg.inv(lat), y)
    grid = w.reshape(-1, 1, 1, 3)
    if kind == 'disp':          # Id + D + eps d
        q = w + _pull(phi + eps * delta, grid)
    elif kind == 'right':       # (Id + D) o (Id + eps d)
        w2 = w + eps * _pull(delta, grid)
        q = w2 + _pull(phi, w2.reshape(-1, 1, 1, 3))
    elif kind == 'left':        # (Id - eps d) o (Id + D)
        q = w + _pull(phi, grid)
        q = q - eps * _pull(delta, q.reshape(-1, 1, 1, 3))
    x = spatial.affine_matvec(lat, q)
    if left is not None:
        x = spatial.affine_matvec(left, x)
    return x


# model, inverse -> perturbation, sign of eps
_PERTURBATION = {
    ('smalldef', False): ('disp', 1),
    ('smalldef', True): ('disp', -1),     # d(phi^-1) ~ -dD (convention)
    ('svf', False): ('right', 1),
    ('svf', True): ('right', -1),
    ('shoot', False): ('left', 1),
    ('shoot', True): ('right', 1),
}


@pytest.mark.parametrize('model', ['smalldef', 'svf', 'shoot'])
@pytest.mark.parametrize('inv', [False, True])
def test_point_grad_composed(model, inv):
    """Gradient wrt the perturbation each model differentiates: tight"""
    lat = _lattice()
    phi = _smooth_field(1.5)
    p = _points()
    target = p + 1.
    weights = torch.rand(len(p), dtype=DTYPE) + 0.5
    left = _affine('s').exp().to(DTYPE)
    right = _affine('s', seed=1).exp().to(DTYPE)
    x, cache = warp_points(p, phi, left, right, lat, jacobian=True)
    _, g, h = _quadratic(x, target, weights)
    L = left[:3, :3].matmul(lat[:3, :3])
    G, _ = _model(model, phi).propagate_point_grad(g, h, cache, L, inv=inv)

    kind, sign = _PERTURBATION[(model, inv)]
    delta = _smooth_field(1., seed=3)

    def f(eps):
        xe = _composed_warp(kind, phi, delta, sign * eps, p, left, right, lat)
        return _quadratic(xe, target, weights)[0]

    eps = 1e-5
    fd = (f(eps) - f(-eps)) / (2 * eps)
    an = (G * delta).sum()
    assert torch.allclose(an, fd, rtol=1e-6, atol=1e-8), (an, fd)


def _end_to_end(model, space, amplitude, nodes=60):
    """Analytic gradient of do_vel wrt the velocity, and central finite
    differences on random nodes"""
    p = _points(80)
    fix = PointSet(p)
    mov = PointSet(p + torch.randn(p.shape, dtype=DTYPE,
                                   generator=torch.Generator().manual_seed(2)))
    nonlin = _model(model, _smooth_field(amplitude))
    sim = PointSimilarity(losses.PointMSE(lam=1.), mov, fix, space=space)
    step = PairwiseRegisterStep(sim, _affine('s'), nonlin, verbose=0)
    v = nonlin.dat.dat.clone()
    _, g = step.do_vel(v, grad=True)
    gen = torch.Generator().manual_seed(4)
    idx = torch.randperm(v.numel(), generator=gen)[:nodes]
    eps = 1e-6
    fd = torch.zeros(nodes, dtype=DTYPE)
    for k, i in enumerate(idx):
        e = torch.zeros(v.numel(), dtype=DTYPE)
        e[i] = eps
        e = e.reshape(v.shape)
        fd[k] = (step.do_vel(v + e) - step.do_vel(v - e)) / (2 * eps)
    an = g.flatten()[idx]
    return torch.nn.functional.cosine_similarity(an, fd, dim=0)


def test_point_grad_disp_forward_end_to_end():
    """smalldef, moving space: exact wrt the parameters"""
    p = _points(80)
    fix, mov = PointSet(p), PointSet(p + 1.)
    nonlin = _model('smalldef', _smooth_field(1.))
    sim = PointSimilarity(losses.PointMSE(lam=1.), mov, fix, space='moving')
    step = PairwiseRegisterStep(sim, _affine('m'), nonlin, verbose=0)
    v = nonlin.dat.dat.clone()
    _, g = step.do_vel(v, grad=True)
    d = _smooth_field(1., seed=5)
    eps = 1e-5
    fd = (step.do_vel(v + eps * d) - step.do_vel(v - eps * d)) / (2 * eps)
    assert torch.allclose((g * d).sum(), fd, rtol=1e-6)


@pytest.mark.parametrize('model,amplitude', [('svf', 0.5), ('shoot', 0.1)])
@pytest.mark.parametrize('space', ['moving', 'fixed'])
def test_point_grad_velocity_end_to_end(model, amplitude, space):
    """svf: exp_backward; shoot: gradient wrt d used for v0 (as images)"""
    cos = _end_to_end(model, space, amplitude)
    assert cos > 0.99, cos


def test_point_grad_disp_inverse_approximation():
    """smalldef, fixed space: the derivative of the inverse is taken as
    -dD (the image convention): not the gradient of the (regularised)
    push inverse, only a descent direction (here, the directional
    derivative along it is ~0.3 |g|^2)"""
    p = _points(80)
    fix = PointSet(p)
    mov = PointSet(p + torch.randn(p.shape, dtype=DTYPE,
                                   generator=torch.Generator().manual_seed(2)))
    nonlin = _model('smalldef', _smooth_field(0.3))
    sim = PointSimilarity(losses.PointMSE(lam=1.), mov, fix, space='fixed')
    step = PairwiseRegisterStep(sim, _affine('s'), nonlin, verbose=0)
    v = nonlin.dat.dat.clone()
    ll, g = step.do_vel(v, grad=True)
    eps = 1e-4
    fd = (step.do_vel(v + eps * g) - step.do_vel(v - eps * g)) / (2 * eps)
    ratio = fd / g.square().sum()       # 1 for the exact gradient
    assert 0.1 < ratio < 1.5, ratio
    assert abs(ratio - 1) > 1e-4, ratio
    assert step.do_vel(v - 1e-2 * g / g.abs().max()) < ll


@pytest.mark.parametrize('model', ['smalldef', 'svf', 'shoot'])
@pytest.mark.parametrize('inv', [False, True])
def test_point_hessian_majorises(model, inv):
    """Pushed Hessian: PSD blocks, and d' H d >= d' H_GN d"""
    lat = _lattice()
    phi = _smooth_field(1.5)
    p = _points(40)
    left = _affine('s').exp().to(DTYPE)
    x, cache = warp_points(p, phi, left, None, lat, jacobian=True)
    h = torch.rand(x.shape, dtype=DTYPE) + 0.1
    g = torch.zeros_like(x)
    L = left[:3, :3].matmul(lat[:3, :3])
    _, H = _model(model, phi).propagate_point_grad(g, h, cache, L, inv=inv)
    full = torch.zeros([*SHAPE, 3, 3], dtype=DTYPE)
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                (1, 2)]):
        full[..., i, j] = H[..., k]
        full[..., j, i] = H[..., k]
    assert torch.linalg.eigvalsh(full).min() > -1e-10

    # Gauss-Newton: sum_n h_n (M_n P_n d)^2, P_n: linear sampling
    kind, _ = _PERTURBATION[(model, inv)]
    if model == 'shoot' and not inv:
        at = cache['p_lat']
    else:
        at = cache['grid']
    M = L[None] if kind in ('disp', 'left') else L.matmul(cache['J'])
    for seed in range(5):
        d = torch.randn([*SHAPE, 3], dtype=DTYPE,
                        generator=torch.Generator().manual_seed(seed))
        Md = torch.einsum('nij,nj->ni', M.expand(len(p), 3, 3), _pull(d, at))
        gn = (h * Md.square()).sum()
        pushed = torch.einsum('...i,...ij,...j->', d, full, d)
        assert pushed >= gn * (1 - 1e-10)


def test_push_is_adjoint_of_pull():
    lat = _lattice()
    p = _points(30)
    _, cache = warp_points(p, _smooth_field(1.), None, None, lat)
    g = torch.randn(p.shape, dtype=DTYPE)
    d = torch.randn([*SHAPE, 3], dtype=DTYPE)
    G, _ = push_point_derivatives(g, None, cache, torch.eye(3, dtype=DTYPE)[None])
    assert torch.allclose((G * d).sum(), (g * _pull(d, cache['grid'])).sum())


# ----------------------------------------------------------------------
#   Affine chain rule
# ----------------------------------------------------------------------


def _affine_step(space, position, amplitude, nonlin_name='svf'):
    p = _points(50)
    g = torch.Generator().manual_seed(7)
    fix = PointSet(p)
    mov = PointSet(p + torch.randn(p.shape, generator=g, dtype=DTYPE))
    aff = _affine(position, scale=0.1)
    nonlin = _model(nonlin_name, _smooth_field(amplitude)) if amplitude is not None else None
    sim = PointSimilarity(losses.PointMSE(lam=1.), mov, fix, space=space)
    step = PairwiseRegisterStep(sim, aff, nonlin, verbose=0)
    return step, aff, nonlin, sim


@pytest.mark.parametrize('space', ['moving', 'fixed'])
@pytest.mark.parametrize('position', ['m', 'f', 's'])
@pytest.mark.parametrize('amplitude', [0., 1.5])
def test_affine_grad_fd(space, position, amplitude):
    step, aff, _, _ = _affine_step(space, position, amplitude)
    q = aff.dat.dat.clone()
    _, g, h = step.do_affine(q, grad=True, hess=True)
    for seed in range(3):
        d = torch.randn(q.shape, dtype=DTYPE,
                        generator=torch.Generator().manual_seed(seed))
        eps = 1e-6
        fd = (step.do_affine(q + eps * d) - step.do_affine(q - eps * d)) / (2 * eps)
        assert torch.allclose((g * d).sum(), fd, rtol=1e-6, atol=1e-9)
    assert torch.linalg.eigvalsh(h).min() > -1e-8


@pytest.mark.parametrize('space', ['moving', 'fixed'])
def test_affine_only_grad_fd(space):
    step, aff, _, _ = _affine_step(space, 'm', None)
    aff.position = 'm'      # as in `PairwiseRegister.fit` without nonlin
    q = aff.dat.dat.clone()
    _, g, h = step.do_affine_only(q, grad=True, hess=True)
    d = torch.randn(q.shape, dtype=DTYPE)
    eps = 1e-6
    fd = (step.do_affine_only(q + eps * d) -
          step.do_affine_only(q - eps * d)) / (2 * eps)
    assert torch.allclose((g * d).sum(), fd, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize('space', ['moving', 'fixed'])
@pytest.mark.parametrize('position', ['m', 'f', 's'])
@pytest.mark.parametrize('amplitude', [0., 1.5])
def test_affine_hessian_is_gauss_newton(space, position, amplitude):
    """points_to_affine's Hessian = Jq' diag(h) Jq (autograd Jacobian)"""
    step, aff, nonlin, sim = _affine_step(space, position, amplitude)
    q0 = aff.dat.dat.clone()
    basis = aff.dat.basis.to(DTYPE)
    lat = nonlin.affine.to(DTYPE)
    inverse = sim.uses_inverse
    phi = nonlin.iexp() if inverse else nonlin.exp()
    pos = _backward_position(position) if inverse else position
    p = sim.warped_set.dat
    half = 0.5 if position == 's' else 1.

    def warp(q):
        A = torch.linalg.matrix_exp(torch.einsum(
            'k,kij->ij', (-q if inverse else q) * half, basis))
        left, right, _, _ = _left_right(pos, A)
        y = p if right is None else spatial.affine_matvec(right, p)
        w = spatial.affine_matvec(torch.linalg.inv(lat), y)
        disp = spatial.grid_pull(phi.movedim(-1, 0), w.reshape(-1, 1, 1, 3),
                                 bound='zero', extrapolate=True)
        x = spatial.affine_matvec(lat, w + disp.movedim(0, -1).reshape(-1, 3))
        return x if left is None else spatial.affine_matvec(left, x)

    x = warp(q0)
    assert torch.allclose(x, warp_points(p, phi, *_left_right(
        pos, (aff.iexp() if inverse else aff.exp()).to(DTYPE))[:2], lat)[0])
    Jq = torch.autograd.functional.jacobian(warp, q0)    # (N, D, K)
    h = torch.rand(x.shape, dtype=DTYPE) + 0.1
    g = torch.randn(x.shape, dtype=DTYPE)
    ref_h = torch.einsum('nik,ni,nil->kl', Jq, h, Jq)
    ref_g = torch.einsum('nik,ni->k', Jq, g)

    A, gA = (aff.iexp(grad=True) if inverse else aff.exp(grad=True))
    left, right, dleft, dright = _left_right(pos, A.to(DTYPE), gA.to(DTYPE))
    _, cache = warp_points(p, phi, left, right, lat, jacobian=True)
    gq, hq = points_to_affine(g, h, cache, dleft, dright)
    if inverse:
        gq = -gq
    assert torch.allclose(hq, ref_h, rtol=1e-6, atol=1e-8)
    assert torch.allclose(gq, ref_g, rtol=1e-6, atol=1e-8)
