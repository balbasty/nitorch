"""Estimators of the distance to warped structures (experiment-only).

Given a moving distance map `D` (mm) and a warp `psi` (fixed -> moving)
with affine Jacobian `J` (world units), the warped map `W(x) = D(psi(x))`
is not the distance map of the warped structures. Estimators of the
fixed-space distance (`n` is the unit world gradient of `D` at `psi(x)`):

* none            `D(psi(x))`
* point-to-point  `D |J^{-1} n|`   (`nitorch` 'distance' modulation; ICP)
* point-to-plane  `D / |J^T n|`    (Sampson; experiment-only)
* finite diff.    `W / |grad W|`   (full local Jacobian, numerical)

`warp_distance` samples `D` and its gradient with nitorch, as
`nitorch register` does (linear interpolation, extrapolation with the
image's boundary condition). `library_point_to_point` evaluates the
library's `Modulation` factor.

`PlaneModulation` is a drop-in replacement of
`nitorch.tools.registration.modulation.Modulation` whose 'distance' kind
is the point-to-plane factor (with the derivatives wrt the affine
parameters needed by the affine Gauss-Newton steps); `use_point_to_plane`
patches the library with it, inside a `with` block, so that
`nitorch register` runs the point-to-plane variant unchanged otherwise.
"""
import contextlib
import numpy as np
import torch
from nitorch import spatial
from nitorch.core import linalg
from nitorch.tools.registration import modulation as _modul

DISTANCE_EPS = _modul.DISTANCE_EPS


def _t(x, dtype=torch.double):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype)


def world_to_voxel_grid(pts, grid):
    """World points (..., dim) -> voxel coordinates of `grid` (torch)."""
    return _t(grid.to_voxel(pts))


def warp_distance(D, grid_mov, psi_world, bound='replicate',
                  extrapolate=True):
    """Sample a moving distance map and its gradient at `psi(x)`.

    Parameters
    ----------
    D : (*shape_mov) array, mm
    grid_mov : raster.Grid
    psi_world : (*shape_fix, dim) array
        Warped coordinates, in moving world mm.

    Returns
    -------
    W : (*shape_fix) array
        `D(psi(x))`
    mugrad : (*shape_fix, dim) array
        Gradient of `D` wrt moving *voxels* at `psi(x)`
    gw : (*shape_fix, dim) array
        Gradient of `D` wrt moving world mm at `psi(x)`
    """
    vox = world_to_voxel_grid(psi_world, grid_mov)
    dat = _t(D)[None]
    W = spatial.grid_pull(dat, vox, bound=bound, extrapolate=extrapolate)[0]
    g = spatial.grid_grad(dat, vox, bound=bound, extrapolate=extrapolate)[0]
    g = g.numpy()
    return W.numpy(), g, g / grid_mov.vx


def library_point_to_point(W, mugrad, lin_world, grid_fix, grid_mov):
    """Point-to-point estimate with nitorch's `Modulation` ('distance').

    lin_world : (dim, dim) affine Jacobian of psi, in world units.
    """
    aff_f = _t(grid_fix.affine())
    aff_m = _t(grid_mov.affine())
    dim = grid_fix.dim
    # voxel-to-voxel linear part: Mm^{-1} J Mf
    jac = aff_m[:dim, :dim].inverse() @ _t(lin_world) @ aff_f[:dim, :dim]
    mg = _t(mugrad)[None]
    mod = _modul.Modulation(['distance'], jac, aff_m, aff_f, mg)
    c = mod.factor([1, *W.shape])[0].numpy()
    return W * c, c


def point_to_point(W, g, lin_world):
    """`D |J^{-1} n|`, with `n = g / |g|` (`g`: world gradient of `D`,
    (..., dim)) regularised as in the library:
    `sqrt((|J^{-1} g|^2 + eps) / (|g|^2 + eps))`."""
    q = g @ np.linalg.inv(lin_world).T
    c = np.sqrt(((q ** 2).sum(-1) + DISTANCE_EPS)
                / ((g ** 2).sum(-1) + DISTANCE_EPS))
    return W * c


def point_to_plane(W, g, lin_world):
    """`D / |J^T n|`, regularised as `PlaneModulation`:
    `sqrt((|g|^2 + eps) / (|J^T g|^2 + eps))`."""
    r = g @ lin_world
    c = np.sqrt(((g ** 2).sum(-1) + DISTANCE_EPS)
                / ((r ** 2).sum(-1) + DISTANCE_EPS))
    return W * c


def finite_difference(W, vx=1.):
    """`W / |grad W|` with central finite differences on the fixed grid
    (one-sided at the edges)."""
    g = np.stack(np.gradient(W, vx), -1)
    ng = np.linalg.norm(g, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ng > 1e-6, W / ng, W)


class PlaneModulation(_modul.Modulation):
    """`Modulation` whose 'distance' kind is point-to-plane:
    `c = sqrt((|gw|^2 + eps) / (|J_w^T gw|^2 + eps))`, `W = c D`.

    With `J_w = Mm J Mf^{-1}` and `gw = Mm^{-T} g` (`g`: voxel gradient),
    `r = J_w^T gw = Mf^{-T} J^T g`, and
    `dc/dJ : dJ = u' dJ v` with `u = -c g / (|r|^2 + eps)`, `v = Mf^{-1} r`.
    """

    def __init__(self, kinds, jac, aff_mov, aff_fix, mugrad=None):
        super().__init__(kinds, jac, aff_mov, aff_fix, mugrad)
        if not any(self.distance):
            return
        dim = jac.shape[-1]
        gv = mugrad[self._dist_idx]
        jac = jac.to(gv)
        imov = self.imov.to(gv)
        ifix = self.ifix.to(gv)
        gw = linalg.matvec(imov.T, gv)
        r = linalg.matvec(ifix.T @ jac.T, gv)
        nw = gw.square().sum(-1) + DISTANCE_EPS
        nr = r.square().sum(-1) + DISTANCE_EPS
        c = (nw / nr).sqrt()
        self._dist_c = c
        self._dist_u = gv * (-c / nr).unsqueeze(-1)
        self._dist_v = linalg.matvec(ifix, r)


@contextlib.contextmanager
def use_point_to_plane():
    """Inside the block, `nitorch register`'s 'distance' modulation is
    the point-to-plane factor (see `PlaneModulation`)."""
    orig = _modul.Modulation
    _modul.Modulation = PlaneModulation
    try:
        yield
    finally:
        _modul.Modulation = orig
