"""Local-Jacobian distance modulation (`registration.modulation`).

When the transformation has a nonlinear component, the warped distance
map is modulated by `c(x) = |J(x)^{-1} n(x)|`, with `J(x)` the local
Jacobian of the full warp (`J = S[psi]`, finite differences on the fixed
lattice). With the normal `n` held fixed, the derivatives are exact:
`dW = c n' dpsi + D u' S[dpsi] v`, whose second term is pushed through the
transformation model as a vector field `S' T`.

- `S` and `S'` are adjoint (edges included) and `S` is exact for affines
- with a zero nonlinear component, the local factor is the affine one,
  and `do_vel` / `do_affine` match the affine-only modulation
- kernel: `S' T` matches autograd
- `do_vel` (smalldef, svf, backward terms) and `do_affine` (affine on
  the moving, fixed or both sides) gradients match finite differences /
  autograd
- the Gauss-Newton steps are descent directions
- by default (`LOCAL_DERIVATIVES = 'frozen'`), `c` is held fixed in the
  derivatives; the exact derivatives (`'exact'`, internal) are checked
  by setting the switch
- regression (Exp 5b): with an affine and a nonlinear component, the
  affine-only modulation lets the nonlinear field absorb the scale
"""
import math
import numpy as np
import pytest
import torch

from nitorch import spatial
from nitorch.core import linalg
from nitorch.tools.registration import modulation as M
from nitorch.tools.registration import objects
from nitorch.tools.registration import pairwise_impl as P
from nitorch.tools.registration import utils as regutils
from nitorch.tools.registration.losses import EDTLoss

dt = torch.double


@pytest.fixture(autouse=True)
def _restore_switches(monkeypatch):
    """Tests set `M.LOCAL_DERIVATIVES` directly: restore it afterwards"""
    monkeypatch.setattr(M, 'LOCAL_DERIVATIVES', M.LOCAL_DERIVATIVES)
    monkeypatch.setattr(M, 'LOCAL_JACOBIAN', M.LOCAL_JACOBIAN)


def exact():
    M.LOCAL_DERIVATIVES = 'exact'


def frozen():
    M.LOCAL_DERIVATIVES = 'frozen'


def identity(shape):
    return torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=dt) for s in shape], indexing='ij'), -1)


def smooth(x, n):
    """Box-smooth a (C, *spatial) tensor with circular boundaries"""
    for _ in range(n):
        for d in range(1, x.dim()):
            x = (x + x.roll(1, d) + x.roll(-1, d)) / 3
    return x


def rotation(angles):
    """3D rotation matrix (4x4) from Euler angles in degrees"""
    out = torch.eye(4, dtype=dt)
    for (i, j), a in zip([(0, 1), (1, 2), (0, 2)], angles):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        r = torch.eye(4, dtype=dt)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        out = r @ out
    return out


# ----------------------------------------------------------------------
#   1. finite-difference operator
# ----------------------------------------------------------------------

@pytest.mark.parametrize('shape', [(5, 2, 4), (2, 3, 6), (7, 6), (2, 5),
                                   (4, 1, 3), (2, 2, 2)])
def test_stencil_adjoint(shape):
    """<S[psi], T> = <psi, S' T> (axes of size 1 do not depend on psi)"""
    g = torch.Generator().manual_seed(0)
    dim = len(shape)
    psi = torch.randn([*shape, dim], dtype=dt, generator=g)
    t = torch.randn([*shape, dim, dim], dtype=dt, generator=g)
    jac = torch.randn([dim, dim], dtype=dt, generator=g)
    J = M.local_jacobian(psi, jac)
    flat = [j for j, n in enumerate(shape) if n == 1]
    for j in flat:
        assert torch.equal(J[..., j], jac[:, j].expand(psi.shape))
    keep = [j for j in range(dim) if j not in flat]
    lhs = (J[..., keep] * t[..., keep]).sum()
    rhs = (psi * M.local_jacobian_adjoint(t)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)
    # S is linear: S' is its transpose
    S = torch.autograd.functional.jacobian(
        lambda p: M.local_jacobian(p, jac)[..., keep].flatten(),
        psi).reshape([-1, psi.numel()])
    St = torch.autograd.functional.jacobian(
        lambda t: M.local_jacobian_adjoint(t).flatten(), t)
    St = St[..., keep].reshape([psi.numel(), -1])
    assert torch.allclose(St, S.T, atol=1e-14)


@pytest.mark.parametrize('shape', [(5, 2, 4), (3, 4), (2, 2, 2), (4, 1, 3)])
def test_stencil_exact_for_affine(shape):
    g = torch.Generator().manual_seed(1)
    dim = len(shape)
    A = torch.randn([dim, dim], dtype=dt, generator=g)
    b = torch.randn([dim], dtype=dt, generator=g)
    psi = identity(shape) @ A.T + b
    J = M.local_jacobian(psi, A)
    assert torch.allclose(J, A.expand_as(J), atol=1e-13)


# ----------------------------------------------------------------------
#   3. kernel-level gradient (analytic distance, normal held fixed)
# ----------------------------------------------------------------------

def world_matrices():
    mov = rotation([10, -5, 7])
    mov[:3, :3] = mov[:3, :3] @ torch.diag(torch.tensor([1.2, 0.9, 1.1],
                                                        dtype=dt))
    mov[:3, 3] = torch.tensor([0.3, -0.2, 0.1], dtype=dt)
    fix = torch.eye(4, dtype=dt)
    fix[:3, :3] = torch.diag(torch.tensor([1.0, 1.1, 0.9], dtype=dt))
    return mov, fix


def sphere_distance(y, mov, centre, radius):
    """Distance (world mm) to a sphere, at moving voxels `y`"""
    w = y @ mov[:3, :3].T + mov[:3, 3]
    return (w - centre).norm(dim=-1) - radius


@pytest.mark.parametrize('robust', [None, 2.])
def test_kernel_gradient_autograd(robust):
    g = torch.Generator().manual_seed(2)
    shape = (7, 6, 5)
    mov, fix = world_matrices()
    centre = torch.tensor([20., -15., 10.], dtype=dt)
    radius = 3.
    disp = smooth(torch.randn([3, *shape], dtype=dt, generator=g), 2)
    psi0 = identity(shape) + 0.3 * disp.movedim(0, -1)
    f = torch.rand([1, *shape], dtype=dt, generator=g)
    loss = EDTLoss(sigma=robust, lam=1.3, dim=3)

    # autograd: n detached
    psi = psi0.clone().requires_grad_()
    gv = torch.autograd.functional.jacobian(
        lambda y: sphere_distance(y, mov, centre, radius).sum(),
        psi0)                                       # voxel gradient
    gv = gv[None].detach()
    D = sphere_distance(psi, mov, centre, radius)[None]
    J = M.local_jacobian(psi)
    gw = linalg.matvec(mov[:3, :3].inverse().T, gv)
    q = linalg.matvec(fix[:3, :3] @ torch.linalg.inv(J) @
                      mov[:3, :3].inverse(), gw)
    c = ((q.square().sum(-1) + M.DISTANCE_EPS) /
         (gw.square().sum(-1) + M.DISTANCE_EPS)).sqrt()
    E = loss.loss(D * c, f)
    E.backward()

    # analytic
    with torch.no_grad():
        D = D.detach()
        mod = M.Modulation(['distance'], torch.eye(3, dtype=dt), mov, fix,
                           gv, local_jac=M.local_jacobian(psi0))
        cm = mod.factor(D.shape)
        assert torch.allclose(cm, c)
        _, gW = loss.loss_grad(D * cm, f)
        grad = ((gW * cm)[..., None] * gv).sum(0)
        grad += M.local_jacobian_adjoint(mod.jacobian_grad(gW, D))
    err = (grad - psi.grad).norm() / psi.grad.norm()
    assert err < 1e-12, err


# ----------------------------------------------------------------------
#   registration problems (planar-ramp distance map)
# ----------------------------------------------------------------------

SHAPE = (14, 14, 14)


def ramp_image(shape, affine, normal, offset, g):
    """Planar ramp (distance-like, in mm, positive): its gradient is
    constant, so that holding the normal fixed is exact."""
    w = identity(shape) @ affine[:3, :3].T + affine[:3, 3]
    return (w @ normal + offset)[None]


def label_image(shape, g, band=3):
    lab = torch.rand([1, *shape], dtype=dt, generator=g)
    window = torch.zeros(shape, dtype=dt)
    window[tuple(slice(band, -band) for _ in shape)] = 1
    return lab * window


def make_problem(model='smalldef', kind='fwd', pos='m', lattice='same',
                 scale=1., basis='similitude', seed=0, affine=True,
                 penalty=0., offset=20., near=None):
    """Planar-ramp distance maps, `w'y + offset` in world mm (moving) and
    `-w'x + offset` (fixed), and soft random labels. With `offset` 20,
    all residual distances are large (the modulation term dominates);
    with `near`, the labels are weighted by a Gaussian of width `near`
    (mm) around the planes, so that the residuals are small."""
    g = torch.Generator().manual_seed(seed)
    aff_fix = spatial.affine_default(SHAPE, [1., 1.1, 0.9], dtype=dt)
    aff_mov = rotation([4, -3, 2]) @ spatial.affine_default(SHAPE, 1.2,
                                                            dtype=dt)
    normal = torch.randn(3, dtype=dt, generator=g)
    normal /= normal.norm()
    lab_fix = label_image(SHAPE, g)
    lab_mov = label_image(SHAPE, g)
    img = dict(bound='replicate', extrapolate=True)
    dist_mov = ramp_image(SHAPE, aff_mov, normal, offset, g)
    dist_fix = ramp_image(SHAPE, aff_fix, -normal, offset, g)
    if near:
        lab_fix = lab_fix * (-0.5 * (dist_fix / near).square()).exp()
        lab_mov = lab_mov * (-0.5 * (dist_mov / near).square()).exp()
    dist_mov = objects.Image(dist_mov, affine=aff_mov, modulation='distance',
                             **img)
    dist_fix = objects.Image(dist_fix, affine=aff_fix, modulation='distance',
                             **img)
    lab_fix = objects.Image(lab_fix, affine=aff_fix, **img)
    lab_mov = objects.Image(lab_mov, affine=aff_mov, **img)
    fwd = objects.Similarity(EDTLoss(lam=0.7, dim=3),
                             dist_mov, lab_fix)
    bwd = objects.Similarity(EDTLoss(lam=0.7, dim=3),
                             dist_fix, lab_mov, backward=True)
    sim = dict(fwd=[fwd], bwd=[bwd], sym=[0.5 * fwd, 0.5 * bwd])[kind]
    sim = objects.SumSimilarity(sim)

    # nonlinear component
    if lattice == 'same':
        nl_shape, nl_aff = list(SHAPE), aff_fix
    else:   # coarse, shifted
        nl_shape = [s // 2 + 1 for s in SHAPE]
        nl_aff = spatial.affine_default(nl_shape, 2., dtype=dt)
        nl_aff[:3, -1] += 0.3
    vel = smooth(torch.randn([3, *nl_shape], dtype=dt, generator=g), 3)
    window = torch.zeros(nl_shape, dtype=dt)
    band = 2 if lattice == 'same' else 1
    window[tuple(slice(band, -band) for _ in nl_shape)] = 1
    vel = (vel * window * scale).movedim(0, -1)
    Model = objects.NonLinModel.subclass(model)
    nonlin = Model(steps=8, penalty=dict(
        absolute=0, membrane=penalty, bending=0, lame=(0, 0), factor=1))
    nonlin.set_dat(nl_shape, affine=nl_aff, dtype=dt)
    nonlin.dat.dat.copy_(vel)

    aff = None
    if affine:
        aff = objects.AffineModel(basis, position=pos)
        aff.set_dat(dim=3, dtype=dt)
        prm = torch.randn(aff.dat.dat.shape, dtype=dt, generator=g) * 0.02
        prm[:3] *= 10   # translations (mm)
        aff.dat.dat.copy_(prm)
    step = P.PairwiseRegisterStep(sim, aff, nonlin, verbose=0)
    return step, aff, nonlin


@pytest.fixture
def affine_only_modulation(monkeypatch):
    """Use the affine part of the transformation only (as in #291)"""
    def set(flag):
        monkeypatch.setattr(M, 'LOCAL_JACOBIAN', not flag)
    return set


def vel_eval(step, x, **kw):
    step.last_step = None
    return step.do_vel(x.clone(), in_line_search=True, **kw)


def affine_eval(step, x, **kw):
    step.last_step = None
    return step.do_affine(x.clone(), in_line_search=True, **kw)


# ----------------------------------------------------------------------
#   2. zero nonlinear component: same as the affine modulation
# ----------------------------------------------------------------------

def test_local_factor_is_affine_factor():
    """With an affine warp, the local factor is the affine factor"""
    step, aff, nonlin = make_problem(scale=0., pos='s')
    loss, = step.losses
    moving, fixed = loss.moving, loss.fixed
    A = aff.exp()
    left = linalg.lmdiv(moving.affine, A @ nonlin.affine)
    right = linalg.lmdiv(nonlin.affine, A @ fixed.affine)
    psi = spatial.affine_grid(left @ right, fixed.shape)
    jac = (left @ right)[:-1, :-1]
    loc, _ = P._modulation(moving, fixed, jac, psi, local=True)
    ref, _ = P._modulation(moving, fixed, jac, psi, local=False)
    assert loc.local and not ref.local
    c, c0 = loc.factor(moving.dat.shape), ref.factor(moving.dat.shape)
    assert (c - c0).abs().max() < 1e-12
    assert not torch.allclose(c0, torch.ones_like(c0))


@pytest.mark.parametrize('model', ['smalldef', 'svf'])
@pytest.mark.parametrize('kind', ['fwd', 'sym'])
@pytest.mark.parametrize('derivatives', ['frozen', 'exact'])
def test_zero_nonlin_vel_matches_affine_modulation(
        model, kind, derivatives, affine_only_modulation):
    """do_vel: same value and Hessian; same gradient with frozen
    derivatives (the default: the affine-only factor does not depend on
    the nonlinear parameters either)"""
    M.LOCAL_DERIVATIVES = derivatives
    is_frozen = derivatives == 'frozen'
    step, _, nonlin = make_problem(model, kind, 's', scale=0.)
    x = nonlin.dat.dat.clone()
    ll, g, h = vel_eval(step, x, grad=True, hess=True)
    affine_only_modulation(True)
    ll0, g0, h0 = vel_eval(step, x, grad=True, hess=True)
    assert torch.allclose(ll, ll0, rtol=1e-10, atol=0)
    assert torch.allclose(h, h0, rtol=1e-8, atol=1e-12 * h0.abs().max())
    if is_frozen:
        assert torch.allclose(g, g0, rtol=1e-8, atol=1e-12 * g0.abs().max())
    else:   # the local factor depends on the field
        assert (g - g0).norm() > 1e-3 * g0.norm()


@pytest.mark.parametrize('pos', ['m', 'f', 's'])
@pytest.mark.parametrize('kind', ['fwd', 'sym'])
def test_zero_nonlin_affine_matches_affine_modulation(
        pos, kind, affine_only_modulation):
    """do_affine, exact derivatives: same value, gradient and Hessian"""
    exact()
    step, aff, _ = make_problem('svf', kind, pos, scale=0., basis='affine')
    x = aff.dat.dat.clone()
    ll, g, h = affine_eval(step, x, grad=True, hess=True)
    affine_only_modulation(True)
    ll0, g0, h0 = affine_eval(step, x, grad=True, hess=True)
    assert torch.allclose(ll, ll0, rtol=1e-10, atol=0)
    assert torch.allclose(g, g0, rtol=1e-7, atol=1e-10 * g0.abs().max())
    assert torch.allclose(h, h0, rtol=1e-7, atol=1e-10 * h0.abs().max())


# ----------------------------------------------------------------------
#   4. do_vel gradient
# ----------------------------------------------------------------------

def directions(x, n=3, seed=3):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        d = smooth(torch.randn(x.movedim(-1, 0).shape, dtype=dt,
                               generator=gen), 2).movedim(0, -1)
        out.append(d / d.norm())
    return out


@pytest.mark.parametrize('pos', ['m', 's'])
@pytest.mark.parametrize('lattice', ['same', 'coarse'])
def test_vel_grad_smalldef(pos, lattice):
    """Small deformation: exact (directional finite differences).
    (Backward terms of small deformations are not exact: the inverse is
    approximated by `-D` in the gradient, see `test_register_svf_grad`.)
    """
    exact()
    step, _, nonlin = make_problem('smalldef', 'fwd', pos, lattice)
    x = nonlin.dat.dat.clone()
    _, g = vel_eval(step, x, grad=True)
    eps = 1e-6
    for d in [g / g.norm()] + directions(x):
        fd = (vel_eval(step, x + eps * d) - vel_eval(step, x - eps * d))
        fd = fd / (2 * eps)
        an = (g * d).sum()
        assert abs(fd - an) < 1e-6 * g.norm(), (fd.item(), an.item())


def ref_vel_loss(step, vel, frozen=False):
    """Autograd reference of `do_vel`: local modulation with the normal
    held fixed (and `c` too, if `frozen`)."""
    nonlin = step.nonlin
    total = 0
    pos = step.affine.position[0].lower() if step.affine else 'x'
    for loss in step.losses:
        moving, fixed = loss.moving, loss.fixed
        if loss.backward:
            phi = nonlin.iexp(vel, recompute=True)
            aff = step.affine.iexp() if step.affine else None
            p = P._backward_position(pos)
        else:
            phi = nonlin.exp(vel, recompute=True)
            aff = step.affine.exp() if step.affine else None
            p = pos
        left, right = nonlin.affine, fixed.affine
        if aff is not None and p in 'ms':
            left = aff @ left
        if aff is not None and p in 'fs':
            right = aff @ right
        left = linalg.lmdiv(moving.affine, left)
        right = linalg.lmdiv(nonlin.affine, right)
        right = spatial.affine_grid(right, fixed.shape)
        psi = regutils.smart_pull_grid(phi, right, bound='zero') + right
        psi = spatial.affine_matvec(left, psi)
        warped = moving.pull(psi)
        gv = moving.pull_grad(psi.detach())
        J = M.local_jacobian(psi)
        if frozen:
            J = J.detach()
        mm, mf = moving.affine[:3, :3], fixed.affine[:3, :3]
        gw = linalg.matvec(mm.inverse().T, gv)
        q = linalg.matvec(mf @ torch.linalg.inv(J) @ mm.inverse(), gw)
        c = ((q.square().sum(-1) + M.DISTANCE_EPS) /
             (gw.square().sum(-1) + M.DISTANCE_EPS)).sqrt()
        total = total + loss.factor * loss.loss.loss(warped * c, fixed.dat,
                                                     dim=3)
    return total


@pytest.mark.parametrize('derivatives', ['frozen', 'exact'])
def test_vel_grad_smalldef_autograd(derivatives):
    """The small-deformation gradient is the exact gradient of the
    discretized objective (with c frozen, by default)"""
    M.LOCAL_DERIVATIVES = derivatives
    is_frozen = derivatives == 'frozen'
    step, _, nonlin = make_problem('smalldef', 'fwd', 'm')
    x = nonlin.dat.dat.clone()
    ll, g = vel_eval(step, x, grad=True)
    x.requires_grad_()
    ll_ref = ref_vel_loss(step, x, frozen=is_frozen)
    ll_ref.backward()
    assert torch.allclose(ll, ll_ref, rtol=1e-10, atol=0)
    assert (g - x.grad).norm() < 1e-8 * x.grad.norm()


@pytest.mark.parametrize('kind', ['fwd', 'bwd'])
def test_vel_grad_svf_autograd(kind):
    """SVF (and backward term): autograd through `exp_forward`, up to
    the scaling-and-squaring approximation of `exp_backward`"""
    exact()
    step, _, nonlin = make_problem('svf', kind, 'm', scale=1.)
    x = nonlin.dat.dat.clone()
    ll, g = vel_eval(step, x, grad=True)
    x.requires_grad_()
    ll_ref = ref_vel_loss(step, x)
    ll_ref.backward()
    ref = x.grad
    assert torch.allclose(ll, ll_ref, rtol=1e-10, atol=0)
    cos = (g * ref).sum() / (g.norm() * ref.norm())
    err = (g - ref).norm() / ref.norm()
    assert cos > 0.99, cos
    assert err < 0.08, err
    # (the local term matters: without it, the gradient is further off)
    frozen()
    _, g_frozen = vel_eval(step, x.detach(), grad=True)
    assert (g_frozen - ref).norm() / ref.norm() > 2 * err


@pytest.mark.parametrize('model', ['svf', 'shoot'])
def test_vel_grad_backward_term_fd(model):
    """Symmetric loss (backward term warped by the inverse), coarse
    field: directional finite differences along the gradient"""
    # (shooting needs a regularisation, which defines its metric)
    exact()
    step, _, nonlin = make_problem(model, 'sym', 's', 'coarse', scale=1.,
                                   penalty=1. if model == 'shoot' else 0.)
    x = nonlin.dat.dat.clone()
    _, g = vel_eval(step, x, grad=True)
    d = g / g.norm()
    eps = 1e-5
    fd = (vel_eval(step, x + eps * d) - vel_eval(step, x - eps * d))
    fd = fd / (2 * eps)
    an = (g * d).sum()
    # (shooting: the gradient is wrt the initial velocity, approximately)
    tol = 0.08 if model == 'svf' else 0.3
    assert abs(fd - an) < tol * abs(fd), (fd.item(), an.item())


# ----------------------------------------------------------------------
#   5. do_affine gradient
# ----------------------------------------------------------------------

def fd_grad(fn, x, eps=1e-6):
    fd = torch.zeros_like(x).view(-1)
    for i in range(x.numel()):
        xp, xm = x.clone().view(-1), x.clone().view(-1)
        xp[i] += eps
        xm[i] -= eps
        fd[i] = (fn(xp.view_as(x)) - fn(xm.view_as(x))) / (2 * eps)
    return fd.view_as(x)


@pytest.mark.parametrize('pos', ['m', 'f', 's'])
@pytest.mark.parametrize('kind', ['fwd', 'sym'])
@pytest.mark.parametrize('lattice', ['same', 'coarse'])
def test_affine_grad_local(pos, kind, lattice):
    """Affine gradient vs central finite differences, with a nonzero
    nonlinear component (exact: the modulation term goes through the
    warp, `sum <S'T, dpsi>`)"""
    exact()
    step, aff, _ = make_problem('svf', kind, pos, lattice, scale=2.,
                                basis='affine')
    x = aff.dat.dat.clone()
    _, g = affine_eval(step, x, grad=True)
    fd = fd_grad(lambda y: affine_eval(step, y), x)
    err = (fd - g).norm() / fd.norm()
    # (the fixed-side Jacobian of the coarse field is ~1e-5 off, see
    # `test_register_affine_grad`)
    tol = 1e-4 if (lattice == 'coarse' and pos == 'f') else 1e-6
    assert err < tol, err


def test_affine_hess_local_one_side_exact():
    """Affine on the moving side: dJ = dL L^-1 J is exact, so that the
    Hessian is the exact Gauss-Newton Hessian of W = c m"""
    exact()
    step, aff, _ = make_problem('svf', 'fwd', 'm', scale=2., basis='affine')
    x = aff.dat.dat.clone()
    loss, = step.losses
    _, _, h = affine_eval(step, x, grad=True, hess=True)

    captured = {}
    orig = loss.loss.loss

    def spy(moving, fixed, **kw):
        captured['W'] = moving
        return orig(moving, fixed, **kw)

    loss.loss.loss = spy
    try:
        jac = []
        eps = 1e-6
        for i in range(x.numel()):
            xp, xm = x.clone(), x.clone()
            xp.view(-1)[i] += eps
            xm.view(-1)[i] -= eps
            affine_eval(step, xp)
            wp = captured['W']
            affine_eval(step, xm)
            jac.append((wp - captured['W']).flatten() / (2 * eps))
    finally:
        loss.loss.loss = orig
    jac = torch.stack(jac, -1)
    _, _, hw = loss.loss.loss_grad_hess(captured['W'], loss.fixed.dat, dim=3)
    ref = (jac * hw.flatten()[:, None]).T @ jac
    assert (h - ref).norm() / ref.norm() < 1e-5


# ----------------------------------------------------------------------
#   6. descent
# ----------------------------------------------------------------------

def vel_step(nonlin, g, h):
    prm = dict(nonlin.penalty)
    factor = prm.pop('factor')
    h = h.clone()
    h[..., :3] += 1e-6 * h[..., :3].abs().max()
    return -spatial.solve_grid_fmg(h, g, **prm,
                                   factor=factor / math.prod(nonlin.shape),
                                   voxel_size=nonlin.voxel_size)


def descent(model, modes, **kw):
    """Cosines between the exact gradient (nonlinear and affine) and the
    Gauss-Newton steps of each mode ('frozen' or 'exact')"""
    step, aff, nonlin = make_problem(model, 'fwd', 's', scale=2.,
                                     penalty=1e-3, **kw)
    x = nonlin.dat.dat.clone()
    q = aff.dat.dat.clone()
    exact()
    _, gv = vel_eval(step, x, grad=True)
    _, ga = affine_eval(step, q, grad=True)
    cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()))
    out = []
    for mode in modes:
        M.LOCAL_DERIVATIVES = mode
        _, gm, hm = vel_eval(step, x, grad=True, hess=True)
        dv = vel_step(nonlin, gm, hm)
        _, gm, hm = affine_eval(step, q, grad=True, hess=True)
        da = -torch.linalg.solve(hm, gm)
        out.append((cos(gv, dv), cos(ga, da)))
    return out


@pytest.mark.parametrize('model', ['smalldef', 'svf'])
@pytest.mark.parametrize('regime', ['far', 'near'])
def test_descent(model, regime):
    """<grad E, d> < 0 for the Gauss-Newton step (exact gradient, PSD
    Hessian), with large ('far') or small ('near') residuals"""
    kw = dict(offset=0., near=3.) if regime == 'near' else {}
    (cv, ca), = descent(model, ['exact'], **kw)
    assert cv < 0 and ca < 0, (cv, ca)


@pytest.mark.parametrize('model', ['smalldef', 'svf'])
def test_descent_frozen(model):
    """Frozen derivatives (default): with small residuals (structures
    close to each other), its steps are also descent directions of E.
    (Not in general: when all residuals are large, the frozen-c affine
    step can be an ascent direction of E, see PLAN_local_jacobian 2.4.)
    """
    (cv, ca), = descent(model, ['frozen'], offset=0., near=3.)
    assert cv < 0 and ca < 0, (cv, ca)


# ----------------------------------------------------------------------
#   7. frozen derivatives (default)
# ----------------------------------------------------------------------

def frozen_affine_grad(step, x, eps=1e-6):
    """Finite differences of the objective with the modulation factors
    frozen at `x`"""
    frozen = []
    orig = P._modulation

    def capture(*a, **k):
        out = orig(*a, **k)
        frozen.append(out[0])
        return out

    P._modulation = capture
    try:
        affine_eval(step, x)
    finally:
        P._modulation = orig
    it = []

    def replay(*a, **k):
        mod = frozen[len(it) % len(frozen)]
        it.append(0)
        return mod, None

    P._modulation = replay
    try:
        return fd_grad(lambda y: affine_eval(step, y), x, eps)
    finally:
        P._modulation = orig


@pytest.mark.parametrize('pos', ['m', 'f', 's'])
def test_frozen(pos):
    """Same value as with exact derivatives; the gradient omits the
    derivatives of c (it is the gradient with c frozen)"""
    step, aff, nonlin = make_problem('smalldef', 'sym', pos, scale=2.,
                                     basis='affine')
    x = nonlin.dat.dat.clone()
    q = aff.dat.dat.clone()
    exact()
    ll, g = vel_eval(step, x, grad=True)
    lla, ga, ha = affine_eval(step, q, grad=True, hess=True)
    frozen()
    llc, gc = vel_eval(step, x, grad=True)
    llac, gac, hac = affine_eval(step, q, grad=True, hess=True)
    assert torch.allclose(ll, llc, rtol=1e-12, atol=0)
    assert torch.allclose(lla, llac, rtol=1e-12, atol=0)
    assert (g - gc).norm() > 1e-3 * g.norm()
    # affine: gradient of the objective with c frozen
    ref = frozen_affine_grad(step, q)
    assert (gac - ref).norm() < 1e-6 * ref.norm()
    assert (ga - ref).norm() > 1e-3 * ref.norm()


# ----------------------------------------------------------------------
#   2D (axis of size 1)
# ----------------------------------------------------------------------

def test_2d_axis_of_size_one():
    """Fixed and moving images with a single slice: the Jacobian column
    of that axis is the affine one (exact derivatives)"""
    exact()
    g = torch.Generator().manual_seed(4)
    shape = (12, 12, 1)
    aff = spatial.affine_default(shape, 1., dtype=dt)
    normal = torch.tensor([0.6, 0.8, 0.], dtype=dt)
    dist = objects.Image(ramp_image(shape, aff, normal, 20., g), affine=aff,
                         modulation='distance', bound='replicate',
                         extrapolate=True)
    lab = torch.zeros([1, *shape], dtype=dt)
    lab[:, 3:-3, 3:-3] = torch.rand([1, 6, 6, 1], dtype=dt, generator=g)
    lab = objects.Image(lab, affine=aff, bound='replicate', extrapolate=True)
    sim = objects.SumSimilarity([objects.Similarity(EDTLoss(lam=1, dim=3),
                                                    dist, lab)])
    nonlin = objects.SmallDefModel(penalty=dict(
        absolute=0, membrane=0, bending=0, lame=(0, 0), factor=1))
    nonlin.set_dat(list(shape), affine=aff, dtype=dt)
    vel = smooth(torch.randn([3, *shape], dtype=dt, generator=g), 2)
    vel[-1] = 0
    nonlin.dat.dat.copy_(0.5 * vel.movedim(0, -1))
    affine = objects.AffineModel('similitude', position='s')
    affine.set_dat(dim=3, dtype=dt)
    affine.dat.dat.copy_(0.02 * torch.randn(affine.dat.dat.shape, dtype=dt,
                                            generator=g))
    step = P.PairwiseRegisterStep(sim, affine, nonlin, verbose=0)
    x = nonlin.dat.dat.clone()
    _, gv = vel_eval(step, x, grad=True)
    eps = 1e-6
    for d in directions(x):
        fd = (vel_eval(step, x + eps * d) - vel_eval(step, x - eps * d))
        assert abs(fd / (2 * eps) - (gv * d).sum()) < 1e-6 * gv.norm()
    q = affine.dat.dat.clone()
    _, ga = affine_eval(step, q, grad=True)
    fd = fd_grad(lambda y: affine_eval(step, y), q)
    assert (fd - ga).norm() < 1e-6 * fd.norm()


# ----------------------------------------------------------------------
#   9. command line
# ----------------------------------------------------------------------

def test_default_derivatives_are_frozen():
    """The local modulation is held fixed in the derivatives by default
    (no user option)"""
    from nitorch.cli.registration.register.parser import parser
    assert M.LOCAL_DERIVATIVES == 'frozen'
    assert not M.exact_local_derivatives()
    assert P._frozen_modulation()
    M.LOCAL_DERIVATIVES = 'exact'
    assert M.exact_local_derivatives() and not P._frozen_modulation()
    M.LOCAL_DERIVATIVES = 'foo'
    with pytest.raises(ValueError):
        M.exact_local_derivatives()
    images = ['@@fix', 'fix.nii', '@@mov', 'mov.nii']
    with pytest.raises(Exception):
        parser.parse(['@loss', 'edt', '--cheap'] + images)


# ----------------------------------------------------------------------
#   8. regression: scale absorbed by the nonlinear field (Exp 5b)
# ----------------------------------------------------------------------

nib = pytest.importorskip('nibabel')

SCALE = 1.1
VX = 1.5
N = 40          # 60 mm field of view
LEVELS = ['0', '1', '2']
VERBOSE = '0'
LOSS = ['-r', '1']


def segments(seed, n=24):
    """Random thin segments (world mm, centred) and the indices of the
    unmatched ones (fixed only, moving only)"""
    rng = np.random.default_rng(seed)
    segs = []
    while len(segs) < n:
        a = rng.uniform(-17, 17, 3)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        b = a + rng.uniform(8, 16) * d
        if np.abs(b).max() < 18:
            segs.append(np.linspace(a, b, int(np.linalg.norm(b - a) / 0.1)))
    idx = rng.permutation(n)
    k = int(0.3 * n) // 2
    return segs, set(idx[:k].tolist()), set(idx[k:2 * k].tolist())


class Truth:
    """Similarity (s = 1.1) + smooth bump (max |u| mm)"""

    def __init__(self, seed, u=4.):
        rng = np.random.default_rng(100 + seed)
        th = np.radians(5.)
        r = np.array([[np.cos(th), -np.sin(th), 0],
                      [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        self.lin = SCALE * r
        self.t = rng.uniform(-1, 1, 3)
        self.u = rng.normal(size=3)
        self.u *= u / np.linalg.norm(self.u)
        self.c = rng.uniform(-5, 5, 3)

    def __call__(self, x):
        y = x @ self.lin.T + self.t
        w = np.exp(-((x - self.c) ** 2).sum(-1) / (2 * 10. ** 2))
        return y + w[:, None] * self.u


def raster(points, affine):
    lab = np.zeros([N] * 3, np.uint8)
    vox = np.rint((points - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T)
    vox = vox.astype(int)
    ok = ((vox >= 0) & (vox < N)).all(-1)
    lab[tuple(vox[ok].T)] = 1
    return lab


def map_points(affine, nonlin, x):
    """Fitted transform, fixed world -> moving world"""
    x = torch.as_tensor(x, dtype=torch.float32)
    pos = affine.position[0].lower()
    A = affine.exp(recompute=True).to(x)
    N_ = nonlin.affine.to(x)
    if pos in 'fs':
        x = linalg.matvec(A[:3, :3], x) + A[:3, 3]
    v = linalg.matvec(N_.inverse()[:3, :3], x) + N_.inverse()[:3, 3]
    phi = nonlin.exp(recompute=True).to(x)
    v = v + regutils.smart_pull_grid(phi, v[:, None, None], bound='zero')[:, 0, 0]
    x = linalg.matvec(N_[:3, :3], v) + N_[:3, 3]
    if pos in 'ms':
        x = linalg.matvec(A[:3, :3], x) + A[:3, 3]
    return x.double().numpy()


def run_case(tmp_path, seed, mode, monkeypatch):
    from nitorch.cli.registration.register import cli as cli_mod
    segs, only_fix, only_mov = segments(seed)
    psi = Truth(seed)
    aff = np.eye(4)
    aff[:3, :3] *= VX
    aff[:3, 3] = -VX * (N - 1) / 2
    fpts = np.concatenate([s for i, s in enumerate(segs) if i not in only_mov])
    mpts = np.concatenate([psi(s) for i, s in enumerate(segs)
                           if i not in only_fix])
    shared = np.concatenate([s[::10] for i, s in enumerate(segs)
                             if i not in only_fix | only_mov])
    fix = str(tmp_path / f'fix{seed}.nii.gz')
    mov = str(tmp_path / f'mov{seed}.nii.gz')
    nib.save(nib.Nifti1Image(raster(fpts, aff), aff), fix)
    nib.save(nib.Nifti1Image(raster(mpts, aff), aff), mov)
    monkeypatch.setattr(M, 'LOCAL_JACOBIAN', mode != 'affine')
    captured = {}
    orig = cli_mod.run

    def spy(*a, **k):
        captured['out'] = orig(*a, **k)
        return captured['out']

    monkeypatch.setattr(cli_mod, 'run', spy)
    monkeypatch.setattr(M, 'LOCAL_DERIVATIVES',
                        'exact' if mode == 'exact' else 'frozen')
    args = ['-v', VERBOSE, '@loss', 'edt', *LOSS]
    args += ['@@fix', fix, '-b', 'replicate', '-o', 'false',
             '@@mov', mov, '-b', 'replicate', '-o', 'false',
             '@affine', 'similitude', '-o', 'false',
             '@nonlin', 'svf', '-v', str(2 * VX), 'mm', '-l', '0', '0', '-o', 'false',
             '@@optim', 'gn', '-g', '1',
             '@optim', 'interleaved', '-n', '3',
             '@pyramid', '-l', *LEVELS]
    # (results depend on the number of threads, through the order of
    # floating point reductions)
    nthreads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(0)
            cli_mod._cli(args)
    finally:
        torch.set_num_threads(nthreads)
    affine, nonlin = captured['out']
    A = affine.exp(recompute=True).double()
    if affine.position[0].lower() == 's':
        A = A @ A
    scale = float(A[:3, :3].det().abs() ** (1 / 3)) / SCALE
    tre = np.linalg.norm(map_points(affine, nonlin, shared) - psi(shared),
                         axis=-1).mean()
    tre0 = np.linalg.norm(shared - psi(shared), axis=-1).mean()
    return scale, tre, tre0


SEEDS = [0, 3]
_RESULTS = {}


@pytest.fixture(scope='module')
def regression(tmp_path_factory):
    """(scale / true scale, TRE, initial TRE) of a registration, cached
    per (seed, mode): 'affine' (affine-only modulation, as in #291),
    'local' (default: local modulation, frozen derivatives) or 'exact'
    (local modulation, exact derivatives)."""
    tmp = tmp_path_factory.mktemp('exp5b')

    def get(seed, mode):
        if (seed, mode) not in _RESULTS:
            mp = pytest.MonkeyPatch()
            try:
                _RESULTS[seed, mode] = run_case(tmp, seed, mode, mp)
            finally:
                mp.undo()
        return _RESULTS[seed, mode]
    return get


@pytest.mark.slow
@pytest.mark.parametrize('seed', SEEDS)
def test_regression_affine_only_fails(regression, seed):
    """Affine-only modulation: the nonlinear field absorbs the scale and
    the registration diverges (Exp 5b)"""
    scale, tre, tre0 = regression(seed, 'affine')
    assert tre > tre0, (scale, tre, tre0)


@pytest.mark.slow
@pytest.mark.parametrize('seed', SEEDS)
def test_regression_local(regression, seed):
    """Local modulation held fixed in the derivatives (default)"""
    scale, tre, tre0 = regression(seed, 'local')
    assert abs(scale - 1) < 0.07, scale
    assert tre < 0.7 * tre0, (tre, tre0)
    assert tre < 0.5 * regression(seed, 'affine')[1]


@pytest.mark.slow
@pytest.mark.parametrize('seed', SEEDS)
def test_regression_exact(regression, seed):
    """Local modulation, exact derivatives: the registration does not
    diverge"""
    scale, tre, tre0 = regression(seed, 'exact')
    assert tre < 0.85 * tre0, (tre, tre0)
    assert tre < 0.5 * regression(seed, 'affine')[1]


@pytest.mark.slow
@pytest.mark.xfail(strict=False, reason=(
    'exact derivatives of the local modulation are exploited: the warp '
    'stretches along the normal at label voxels (c ~ 0.3-0.6 instead of '
    '1/1.1), so the affine overestimates the scale by 10-15% '
    '(PLAN_local_jacobian 2.3); hence LOCAL_DERIVATIVES = "frozen". '
    'Not strict: whether a given seed overshoots depends on the grid '
    'backend (TS vs C) and the thread count'))
@pytest.mark.parametrize('seed', SEEDS)
def test_regression_exact_scale(regression, seed):
    scale, tre, tre0 = regression(seed, 'exact')
    assert abs(scale - 1) < 0.07, scale
