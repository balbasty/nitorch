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
