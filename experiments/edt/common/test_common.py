"""Checks of the experiment-only code (run: pytest experiments/edt/common).

- `PlaneModulation` derivatives match autograd (as the library test does
  for the point-to-point modulation)
- the tree generator's bifurcations are branch junctions
- grids share voxel centres across resolutions
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import estimators as E, shapes, raster  # noqa: E402
from nitorch.tools.registration import modulation as M  # noqa: E402

dt = torch.double


def test_plane_modulation_derivatives():
    g = torch.Generator().manual_seed(0)
    shape = (5, 4, 3)
    mov = torch.eye(4, dtype=dt)
    mov[:3, :3] = torch.tensor([[1.2, 0.1, 0], [0, 0.9, 0.2], [0.1, 0, 1.5]],
                               dtype=dt)
    fix = torch.eye(4, dtype=dt)
    fix[:3, :3] = torch.diag(torch.tensor([0.8, 1.1, 1.3], dtype=dt))
    aff = torch.eye(4, dtype=dt)
    aff[:3, :] += 0.1 * torch.randn([3, 4], dtype=dt, generator=g)
    basis = torch.zeros([12, 4, 4], dtype=dt)
    basis[:, :3, :].view(12, 12)[range(12), range(12)] = 1
    w = torch.randn([2, 3], dtype=dt, generator=g)
    fixed = torch.randn([2, *shape], dtype=dt, generator=g)
    x = torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=dt) for s in shape], indexing='ij'), -1)

    def modulated(aff):
        psi = x @ aff[:3, :3].T + aff[:3, 3]
        world = psi @ mov[:3, :3].T + mov[:3, 3]
        m = torch.einsum('ci,...i->c...', w, world)
        jw = mov[:3, :3] @ aff[:3, :3] @ fix[:3, :3].inverse()
        nw = w.square().sum(-1) + M.DISTANCE_EPS
        nr = (w @ jw).square().sum(-1) + M.DISTANCE_EPS
        c = (nw / nr).sqrt()[:, None, None, None]
        return m, c, psi

    theta = torch.zeros(12, dtype=dt, requires_grad=True)
    m, c, _ = modulated(aff + torch.einsum('k,kij->ij', theta, basis))
    ll = 0.5 * (m * c - fixed).square().sum()
    ga, = torch.autograd.grad(ll, theta)
    jac = torch.autograd.functional.jacobian(
        lambda t: (lambda m, c, _: (m * c).flatten())(
            *modulated(aff + torch.einsum('k,kij->ij', t, basis))),
        torch.zeros(12, dtype=dt))
    ha = jac.T @ jac
    with torch.no_grad():
        m, _, psi = modulated(aff)
        mugrad = (mov[:3, :3].T @ w.T).T
        mugrad = mugrad[:, None, None, None, :].expand([2, *shape, 3])
        mod = E.PlaneModulation(['distance'] * 2, aff[:3, :3], mov, fix,
                                mugrad)
        cm = mod.factor(m.shape)
        dc = mod.dfactor(basis[:, :3, :3], m.shape)
        gg, hh = M.affine_derivatives(m * cm - fixed, torch.ones_like(m),
                                      m, cm, dc, [(mugrad, basis, x)])
    assert torch.allclose(cm, c.expand_as(cm))
    assert torch.allclose(gg, ga)
    assert torch.allclose(hh, ha)


def test_patch_is_scoped():
    orig = M.Modulation
    with E.use_point_to_plane():
        assert M.Modulation is E.PlaneModulation
    assert M.Modulation is orig


def test_tree_bifurcations():
    t = shapes.random_tree(3, depth=3, seed=1)
    assert len(t) == 15
    pts, idx = t.bifurcations()
    assert len(pts) == 7
    for p, i in zip(pts, idx):
        for c in t.children[i]:
            assert np.allclose(t.branches[c][0], p)
    subs = shapes.delete_subtrees(t, 0.3, seed=0)
    flat = [i for s in subs for i in s]
    assert len(flat) == len(set(flat))
    kf, km = shapes.split_unmatched(t, subs, seed=0)
    assert not (set(range(len(t))) - kf) & (set(range(len(t))) - km)


def test_grid_alignment():
    hr = raster.Grid((256, 256), 0.25)
    lr = hr.subsample(4)
    assert np.allclose(hr.world()[::4, ::4], lr.world())


def _smooth_warp(x):
    """Analytic smooth warp (voxel units) of a (..., 3) grid"""
    A = torch.tensor([[1.1, 0.1, 0.], [-0.05, 0.9, 0.1], [0.02, 0., 1.2]],
                     dtype=x.dtype)
    u = torch.stack([2 * torch.sin(x[..., 1] / 6),
                     1.5 * torch.cos(x[..., 2] / 7) * torch.sin(x[..., 0] / 9),
                     torch.sin((x[..., 0] + x[..., 1]) / 8)], -1)
    return (x + u) @ A.T + torch.tensor([0.5, -1., 2.], dtype=x.dtype)


def _grid(shape):
    return torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=dt) for s in shape], indexing='ij'), -1)


def _autograd_jacobian(x, psi):
    """J[..., i, j] = d psi_i / d x_j (psi is pointwise in x)"""
    rows = [torch.autograd.grad(psi[..., i].sum(), x, retain_graph=True)[0]
            for i in range(psi.shape[-1])]
    return torch.stack(rows, -2)


def test_local_jacobian_matches_autograd():
    from common import local_jacobian as LJ
    x = _grid((20, 18, 16)).requires_grad_(True)
    psi = _smooth_warp(x)
    ja = _autograd_jacobian(x, psi)
    jl = LJ.local_jacobian(psi.detach())
    inner = (slice(1, -1),) * 3
    # central differences: O(h^2) error, small for this slowly varying warp
    assert (jl[inner] - ja[inner]).abs().max() < 2e-2
    # one-sided at the edges: O(h), still close
    assert (jl - ja).abs().max() < 0.2


def test_local_modulation_affine_equals_library():
    from common import local_jacobian as LJ
    g = torch.Generator().manual_seed(1)
    shape = (6, 5, 4)
    mov = torch.eye(4, dtype=dt)
    mov[:3, :3] = torch.diag(torch.tensor([1.2, 0.9, 1.5], dtype=dt))
    fix = torch.eye(4, dtype=dt)
    fix[:3, :3] = torch.diag(torch.tensor([0.8, 1.1, 1.3], dtype=dt))
    jac = torch.tensor([[1.3, 0.2, 0.], [0.1, 0.8, 0.3], [0., 0.1, 1.1]],
                       dtype=dt)
    psi = _grid(shape) @ jac.T + 1.
    mugrad = torch.randn([2, *shape, 3], dtype=dt, generator=g)
    lib = M.Modulation(['distance', 'none'], jac, mov, fix, mugrad)
    loc = LJ.LocalModulation(['distance', 'none'], LJ.local_jacobian(psi),
                             mov, fix, mugrad)
    assert torch.allclose(loc.factor([2, *shape]), lib.factor([2, *shape]))


def test_local_modulation_matches_autograd_formula():
    """c(x) = |J(x)^{-1} n| (identity voxel-to-world), with J(x) the
    autograd Jacobian of an analytic warp"""
    from common import local_jacobian as LJ
    g = torch.Generator().manual_seed(2)
    shape = (20, 18, 16)
    eye = torch.eye(4, dtype=dt)
    x = _grid(shape).requires_grad_(True)
    psi = _smooth_warp(x)
    ja = _autograd_jacobian(x, psi)
    gv = torch.randn([1, *shape, 3], dtype=dt, generator=g)
    loc = LJ.LocalModulation(['distance'], LJ.local_jacobian(psi.detach()),
                             eye, eye, gv)
    c = loc.factor([1, *shape])[0]
    n = gv[0] / gv[0].norm(dim=-1, keepdim=True)
    ref = torch.linalg.solve(ja, n.unsqueeze(-1)).squeeze(-1).norm(dim=-1)
    inner = (slice(1, -1),) * 3
    assert torch.allclose(c[inner], ref[inner], rtol=2e-2)


def test_local_jacobian_patch_is_scoped():
    from common import local_jacobian as LJ
    from nitorch.tools.registration import pairwise_impl as P
    orig = P._modulation, P.PairwiseRegisterStep.do_vel
    with LJ.use_local_jacobian():
        assert P._modulation is not orig[0]
    assert (P._modulation, P.PairwiseRegisterStep.do_vel) == orig
