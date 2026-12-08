"""Local-Jacobian distance modulation (experiment-only, Exp 5b).

The library's distance modulation uses the Jacobian of the *affine* part
of the transformation: `W(x) = D(psi(x)) |J_aff^{-1} n|`, and in nonlinear
steps the factor `c` is a constant. Here, in nonlinear steps only, `c` is
computed with the *full local* Jacobian of the warp at each voxel,
`J(x) = d psi / dx` (central finite differences of the voxel-to-voxel
warp `psi` on the fixed grid, one-sided at the edges):

    c(x) = sqrt((|Mf J(x)^{-1} Mm^{-1} gw|^2 + eps) / (|gw|^2 + eps))

with `gw` the world gradient of the moving distance map at `psi(x)` (the
library's formula, with `J_aff` replaced by `J(x)`; for an affine `psi`
both coincide).

Derivatives: as in the library's nonlinear steps, `c` is treated as a
constant in the Gauss-Newton gradient and Hessian (`g c`, `h c^2`). It is
recomputed at every evaluation of the objective (including line-search
evaluations), so that the objective is exact for this model, but the
derivative `dc/dv` (which goes through spatial derivatives of the
velocity, i.e., couples neighbouring voxels) is neglected: the step is a
fixed-point / lagged-c Gauss-Newton step, not an exact one. Affine steps
keep the library's affine modulation and its exact `dc/dJ`.

`use_local_jacobian()` patches `nitorch register` inside a `with` block.
"""
import contextlib
import torch
from nitorch.core import linalg
from nitorch.tools.registration import modulation as _modul


def local_jacobian(psi):
    """Jacobian `J[..., i, j] = d psi_i / d x_j` of a (*spatial, D) warp
    on its own voxel grid (central differences, one-sided at edges)."""
    dim = psi.shape[-1]
    cols = []
    for j in range(dim):
        cols.append(torch.gradient(psi, dim=j, edge_order=1)[0])
    return torch.stack(cols, -1)


class LocalModulation:
    """`Modulation`-like object (only `factor`) with a per-voxel Jacobian.

    kinds : list[str]
    jac : (*spatial, D, D) voxel-to-voxel Jacobian (fixed -> moving voxels)
    aff_mov, aff_fix : (D+1, D+1) voxel-to-world matrices
    mugrad : (C, *spatial, D) voxel gradients of the moving image at psi
    """

    def __init__(self, kinds, jac, aff_mov, aff_fix, mugrad=None):
        self.kinds = kinds
        dim = jac.shape[-1]
        ref = mugrad if mugrad is not None else jac
        self.backend = dict(dtype=ref.dtype, device=ref.device)
        jac = jac.to(torch.double)
        mov = aff_mov[:dim, :dim].to(jac)
        fix = aff_fix[:dim, :dim].to(jac)
        self.density = [k == 'density' for k in kinds]
        self.distance = [k == 'distance' for k in kinds]
        self.det = None
        if any(self.density):
            self.det = (mov @ jac @ fix.inverse()).det().abs()
        self._dist_idx = [i for i, d in enumerate(self.distance) if d]
        self._dist_c = None
        if self._dist_idx:
            if mugrad is None:
                raise ValueError('distance modulation requires the '
                                 'gradients of the moving image')
            gv = mugrad[self._dist_idx].to(torch.double)
            imov = mov.inverse()
            gw = linalg.matvec(imov.T, gv)
            ijac = torch.linalg.inv(jac)
            a = linalg.matvec(ijac @ imov, gw)
            q = linalg.matvec(fix, a)
            eps = _modul.DISTANCE_EPS
            nw = gw.square().sum(-1) + eps
            nq = q.square().sum(-1) + eps
            self._dist_c = (nq / nw).sqrt_()

    def factor(self, shape):
        c = torch.ones(shape, **self.backend)
        for i, d in enumerate(self.density):
            if d:
                c[i] = self.det.to(c)
        if self._dist_idx:
            c[self._dist_idx] = self._dist_c.to(c)
        return c

    def dfactor(self, *a, **k):
        raise NotImplementedError('local-Jacobian modulation is only used '
                                  'in nonlinear steps (c held constant)')


@contextlib.contextmanager
def use_local_jacobian(stats=None):
    """Inside the block, the nonlinear steps of `nitorch register` use
    the local-Jacobian modulation (`LocalModulation`). If `stats` is a
    list, the time spent computing the factor is appended to it."""
    import time
    from nitorch.tools.registration import pairwise_impl as P
    orig_mod = P._modulation
    orig_vel = P.PairwiseRegisterStep.do_vel
    state = {'vel': 0}

    def do_vel(self, *a, **k):
        state['vel'] += 1
        try:
            return orig_vel(self, *a, **k)
        finally:
            state['vel'] -= 1

    def _modulation(moving, fixed, jac, psi, mugrad=None, need_grad=False):
        if not state['vel']:
            return orig_mod(moving, fixed, jac, psi, mugrad, need_grad)
        kinds = _modul.kinds_per_channel(moving.modulation, len(moving.dat))
        if kinds is None:
            return None, mugrad
        t0 = time.perf_counter()
        if mugrad is None and (need_grad or _modul.needs_gradient(kinds)):
            mugrad = moving.pull_grad(psi, rotate=False)
        mod = LocalModulation(kinds, local_jacobian(psi), moving.affine,
                              fixed.affine, mugrad)
        if stats is not None:
            stats.append(time.perf_counter() - t0)
        return mod, mugrad

    P._modulation = _modulation
    P.PairwiseRegisterStep.do_vel = do_vel
    try:
        yield
    finally:
        P._modulation = orig_mod
        P.PairwiseRegisterStep.do_vel = orig_vel
