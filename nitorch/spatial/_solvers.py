"""
This file implements solvers for spatially regularized vector fields.

The regularization can be stationary -- and can therefore be represented
by a convolution -- or be further weighted by a non-stationary weight map.
This non-stationary weight map can arise in a reweighted least squares
context.

All functions are implemented in a "field" (for vector fields) or "grid"
(for displacement fields) flavor.

- solve_field_fmg(H, g) / solve_grid_fmg(H, g)
    Solve the linear system with a full multi-grid solver.
    By default, the underlying solver uses conjugate gradient descent
    with Jacobi preconditioning ('cg'). Alternatively, a checkerboard
    Gauss-Seidel scheme ('relax') can be used. In both cases, the spatial
    Hessian is implemented using finite differences in python. Alternatively,
    'relaks' is equivalent to 'relax' but uses sparse convolutions.

- solve_field(H, g) / solve_grid(H, g)
    Solve the linear system with a "classical" single-grid solver.
    By default, the underlying solver uses conjugate gradient descent
    with Jacobi preconditioning ('cg'). Alternatively, a checkerboard
    Gauss-Seidel scheme ('relax') can be used. In both cases, the spatial
    Hessian is implemented using finite differences in python.

- solve_field_kernel(H, g) / solve_grid_kernel(H, g)
    Solve the linear system with a "classical" single-grid solver.
    By default, the underlying solver uses conjugate gradient descent
    with Jacobi preconditioning ('cg'). Alternatively, a checkerboard
    Gauss-Seidel scheme ('relax') can be used. In both cases, the spatial
    Hessian is implemented using sparse convolutions.
    These functions do not support weight maps.

- solve_field_closedform(H, g) / solve_grid_closedform(H, g)
    Solve the linear system with closed-form matrix inversions.
    These functions can only be used is no spatial regularization is used.

"""

import torch
import math
import gc
from functools import partial
from nitorch import compiled_backend
from nitorch.core import utils, py, optim as optimizers
from nitorch.core.linalg import sym_matvec, sym_solve
from . import _metal_cg, _metal_pull, _metal_restrict, _metal_stencil
from ._grid import grid_pull, grid_push
from ._regularisers import (absolute, membrane, bending,
                            absolute_grid, membrane_grid, bending_grid,
                            lame_shear, lame_div,
                            absolute_diag, membrane_diag, bending_diag,
                            regulariser_grid_diag,
                            regulariser_grid_kernel, regulariser_kernel)
from ._spconv import spconv
if compiled_backend == 'C':
    import nitorch._C.solve as c_solvers
else:
    c_solvers = None

# Grid solver: apply the unweighted, periodic regulariser as a stencil
# (see `_periodic_stencil`). Tests switch it off to compare both paths.
_USE_PERIODIC_STENCIL = True
_STENCIL_RADIUS = 2   # farthest neighbour the grid energies reach (bending)
_STENCIL_PROBE = 9    # side of the probe grid; > 2 * (2 * radius) so that
                      # periodic copies of the impulse response do not overlap


class _PeriodicStencil:
    """A periodic convolution of a (..., *spatial, dim) displacement field:
    one 3**dim convolution (`inner`) plus taps at distance 2 along the
    axes (`taps`: (axis, shift, (dim, dim, 1, ...) weight)).

    This is how the grid energies (absolute, membrane, bending, linear
    elastic) look as a kernel. Few operations instead of the hundreds of
    finite differences, which matters on a GPU, where each operation has a
    fixed cost."""

    def __init__(self, inner, taps, dim):
        self.inner = inner
        self.taps = taps
        self.dim = dim

    def __call__(self, x):
        if _metal_stencil.can_use(self, x):
            return _metal_stencil.apply(self, x)
        dim = self.dim
        spatial = x.shape[-dim-1:-1]
        conv = torch.nn.functional.conv3d if dim == 3 else torch.nn.functional.conv2d
        v = x.reshape((-1, *spatial, dim)).movedim(-1, 1)
        padded = torch.nn.functional.pad(v, [1] * (2 * dim), mode='circular')
        y = conv(padded, self.inner)
        for axis, shift, weight in self.taps:
            # value at p + shift along `axis`, mixed across channels
            shifted = torch.roll(v, shifts=-shift, dims=2 + axis)
            y.add_(conv(shifted, weight))
        return y.movedim(1, -1).reshape(x.shape)


def _periodic_stencil(operator, dim, dtype, device):
    """Read the kernel of a periodic, shift-invariant grid operator off its
    impulse responses, as a `_PeriodicStencil` on (dtype, device).

    `operator` maps a (1, *spatial, dim) float64 CPU tensor to one of the
    same shape. Being read off the operator, the stencil is the same
    operator (up to rounding), whatever the energies and voxel size.
    Returns None for a kernel with weights the stencil has no place for
    (non-axis offsets at distance 2, or anything farther)."""
    if dim not in (2, 3):
        return None
    radius, probe = _STENCIL_RADIUS, _STENCIL_PROBE
    centre = probe // 2
    window = (slice(centre - radius, centre + radius + 1),) * dim
    width = 2 * radius + 1
    kernel = torch.zeros((dim, dim) + (width,) * dim, dtype=torch.double)
    for channel in range(dim):
        impulse = torch.zeros((1,) + (probe,) * dim + (dim,), dtype=torch.double)
        impulse[(0,) + (centre,) * dim + (channel,)] = 1
        response = operator(impulse)[0]
        # cross-correlation: y[p] = sum_k kernel[k] x[p + k], so the
        # response of an impulse at c, read at c + k, is kernel[-k];
        # the grid energies are symmetric, flip anyway to be exact
        response = response[window].flip(list(range(dim)))
        kernel[:, channel] = response.movedim(-1, 0)
    # everything outside the inner 3**dim block must be an axis tap
    rest = kernel.clone()
    rest[(Ellipsis,) + (slice(1, 4),) * dim] = 0
    taps = []
    for axis in range(dim):
        for shift in (-2, 2):
            index = [radius] * dim
            index[axis] = radius + shift
            weight = kernel[(Ellipsis, *index)]
            rest[(Ellipsis, *index)] = 0
            if weight.abs().max().item() != 0:
                weight = weight.reshape((dim, dim) + (1,) * dim)
                taps.append((axis, shift, weight.to(dtype=dtype, device=device)))
    if rest.abs().max().item() != 0:
        return None
    inner = kernel[(Ellipsis,) + (slice(1, 4),) * dim]
    inner = inner.to(dtype=dtype, device=device)
    return _PeriodicStencil(inner, taps, dim)


# Stencils already built, by everything the kernel depends on (see
# `_cached_periodic_stencil`). A registration solves many times with the
# same few (penalties, voxel size) pairs; building one costs about 10 ms.
_STENCIL_CACHE = {}
_STENCIL_CACHE_SIZE = 256   # entries; the cache is emptied when full


def _cached_periodic_stencil(key, operator, dim, dtype, device):
    """`_periodic_stencil`, built once per `key`, dtype and device.

    `key` must hold every parameter of `operator` (penalties, boundary,
    voxel size as Python floats): two operators with the same key must be
    the same operator. The spatial shape does not matter."""
    key = (key, dim, dtype, torch.device(device))
    if key not in _STENCIL_CACHE:
        if len(_STENCIL_CACHE) >= _STENCIL_CACHE_SIZE:
            _STENCIL_CACHE.clear()
        _STENCIL_CACHE[key] = _periodic_stencil(operator, dim, dtype, device)
    return _STENCIL_CACHE[key]


# Diagonals of the unweighted regulariser, by everything they depend on
# (see `_cached_grid_diag`). On mps one `regulariser_grid_diag` call costs
# 7-11 ms of small GPU jobs (under 1 ms on the CPU), once per level and solve.
_DIAG_CACHE = {}
_DIAG_CACHE_SIZE = 256      # entries; the cache is emptied when full


def _cached_grid_diag(dim, absolute, membrane, bending, lame, voxel_size,
                      bound, dtype, device):
    """`regulariser_grid_diag` without weights, computed once per argument set.

    `voxel_size` is a list of Python floats. The returned (dim,) tensor is
    shared between callers: never change it in place."""
    key = (dim, float(absolute), float(membrane), float(bending),
           tuple(float(x) for x in py.ensure_list(lame, 2)),
           tuple(float(x) for x in voxel_size),
           tuple(py.ensure_list(bound)), dtype, torch.device(device))
    if key not in _DIAG_CACHE:
        if len(_DIAG_CACHE) >= _DIAG_CACHE_SIZE:
            _DIAG_CACHE.clear()
        _DIAG_CACHE[key] = regulariser_grid_diag(
            dim, absolute=absolute, membrane=membrane, bending=bending,
            lame=lame, voxel_size=voxel_size, bound=bound,
            dtype=dtype, device=device)
    return _DIAG_CACHE[key]


def _c_supports(weights=None, bending=0, lame=0):
    """Whether the compiled solvers implement this problem: they do not
    implement per-penalty weight maps (dict), nor weighted (RLS)
    bending or linear-elastic energies (the TorchScript solvers do)."""
    if weights is None:
        return True
    if isinstance(weights, dict):
        return False
    return not (any(py.ensure_list(bending)) or any(py.ensure_list(lame)))

# TODO:
#   - implement separable prolong/restrict (with torchscript?)

# ======================================================================
#                           ESTATICS helpers
# ======================================================================
# these routines takes compact representation of sparse Hessians with a
# "ESTATICS" structure.
#
# The Hessian of the likelihood term is sparse with structure:
# [[D, b],
#  [b', r]]
# where D = diag(d) is diagonal.
# It is stored in a flattened form: [d0, d1, ..., dP, r, b0, b1, ...,  bP]
#
# Because of this specific structure, the Hessian is inverted in
# closed-form using the formula for the inverse of a 2x2 block matrix.
# See: https://en.wikipedia.org/wiki/Block_matrix#Block_matrix_inversion


def estatics_matvec(hess, grad):
    """Matrix-vector multiplication specialized to the ESTATICS sparse hessian.

    Parameters
    ----------
    hess : (..., 2*P+1) tensor
    grad : (..., P+1) tensor

    Returns
    -------
    mm : (..., P+1) tensor

    """
    mm = torch.zeros_like(grad)
    P = grad.shape[-1]
    diag = hess[..., :P - 1]
    slope = hess[..., P - 1:P]
    offdiag = hess[..., P:]
    mm[..., :-1] = diag * grad[..., :-1] + offdiag * grad[..., -1:]
    mm[..., -1:] = (offdiag * grad[..., :-1]).sum(-1, keepdim=True) + slope * grad[..., -1:]
    return mm


def estatics_solve(hess, grad):
    """Left matrix division specialized to the ESTATICS sparse hessian.

    Parameters
    ----------
    hess : (..., 2*P+1) tensor
    grad : (..., P+1) tensor

    Returns
    -------
    mm : (..., P+1) tensor

    """
    # H = [[diag, vec], [vec.T, scal]]
    P = grad.shape[-1]
    diag = hess[..., :P-1]
    vec = hess[..., P:]
    scal = hess[..., P-1:P]

    # precompute stuff
    vec_norm = vec / diag
    mini_inv = scal - (vec * vec_norm).sum(dim=-1, keepdim=True)
    result = torch.empty_like(grad)

    # top left corner
    result[..., :-1] = ((vec_norm * grad[..., :-1]).sum(dim=-1, keepdim=True) / mini_inv) * vec_norm
    result[..., :-1] += grad[..., :-1] / diag

    # top right corner:
    result[..., :-1] -= vec_norm * grad[..., -1:] / mini_inv

    # bottom left corner:
    result[..., -1:] = - (vec_norm * grad[..., :-1]).sum(dim=-1, keepdim=True) / mini_inv

    # bottom right corner:
    result[..., -1:] += grad[..., -1:] / mini_inv

    return result


# ======================================================================
#                           Multigrid solvers
# ======================================================================


def prolong(x, shape=None, bound='dct2', order=2, dim=None, grid=None):
    """Prolongation of a tensor to a finer grid.

    Uses the pulling operator (2nd order by default).
    Corresponds to mode "edges" in `spatial.resize`.

    Parameters
    ----------
    x : (..., *spatial, K) tensor
    shape : sequence of int, default=`2*spatial`
    bound : [sequence of] bound_type, default='dct2'
    order : [sequence of] int, default=1
    dim : int, default=`x.dim()-1`

    Returns
    -------
    y : (..., *out_spatial, K) tensor

    """
    if not x.dtype.is_floating_point:
        x = x.to(torch.get_default_dtype())
    dim = dim or (x.dim() - 1)
    if grid is None:
        backend = utils.backend(x)
        in_spatial = x.shape[-dim-1:-1]
        out_spatial = shape or [2*s for s in in_spatial]
        shifts = [0.5 * (inshp / outshp - 1)
                  for inshp, outshp in zip(in_spatial, out_spatial)]
        grid = [torch.arange(0., outshp, **backend).mul_(inshp/outshp).add_(shift)
                for inshp, outshp, shift in zip(in_spatial, out_spatial, shifts)]
        grid = torch.stack(utils.meshgrid_ij(*grid), dim=-1)
    x = utils.fast_movedim(x, -1, -dim-1)
    if _metal_pull.can_use(x, grid, bound, order, dim):
        # The Metal kernel takes one batch axis, so the leading axes are folded into it.
        lead_shape = x.shape[:-dim-1]
        x_flat = x.reshape(-1, *x.shape[-dim-1:])
        y = _metal_pull.pull_quadratic_dft(x_flat, grid)
        x = y.reshape(*lead_shape, *y.shape[1:])
    else:
        x = grid_pull(x, grid, bound=bound, interpolation=order, extrapolate=True)
    x = utils.fast_movedim(x, -dim-1, -1)
    return x


def restrict(x, shape=None, bound='dct2', order=1, dim=None, grid=None):
    """Restriction of a tensor to a coarser grid.

    Uses the pushing operator (1st order by default).
    Corresponds to mode "edges" in `spatial.resize`.

    Parameters
    ----------
    x : (..., *spatial, K) tensor
    shape : sequence of int, default=`ceil(spatial/2)`
    bound : [sequence of] bound_type, default='dct2'
    order : [sequence of] int, default=1
    dim : int, default=`x.dim()-1`

    Returns
    -------
    y : (..., *out_spatial, K) tensor

    """
    if not x.dtype.is_floating_point:
        x = x.to(torch.get_default_dtype())
    dim = dim or (x.dim() - 1)
    out_spatial = x.shape[-dim-1:-1]
    in_spatial = shape or [math.ceil(s/2) for s in out_spatial]
    if grid is None and order == 1:
        return _restrict_separable(x, in_spatial, bound, dim)
    if grid is None:
        backend = utils.backend(x)
        shifts = [0.5 * (inshp / outshp - 1)
                  for inshp, outshp in zip(in_spatial, out_spatial)]
        grid = [torch.arange(0., outshp, **backend).mul_(inshp/outshp).add_(shift)
                for inshp, outshp, shift in zip(in_spatial, out_spatial, shifts)]
        grid = torch.stack(utils.meshgrid_ij(*grid), dim=-1)
    x = utils.fast_movedim(x, -1, -dim-1)
    x = grid_push(x, grid, in_spatial, bound=bound, interpolation=order,
                  extrapolate=True)
    x = utils.fast_movedim(x, -dim-1, -1)

    # normalize by change or resolution
    x = x.mul_(py.prod(in_spatial)/py.prod(out_spatial))
    return x


_RESTRICT_MATRIX_CACHE = {}


_RESTRICT_BANDS_CACHE = {}


def _restrict_bands(fine, coarse, bound, device):
    """Nonzero taps of the 1D restriction matrix, one row per coarse voxel.

    Returns (index, weight) on device: index int32 and weight float32, both
    of shape (coarse, width), where width is the largest number of nonzero
    taps in a row. Shorter rows are padded with index 0 and weight 0.
    Built from the float64 matrix once per key and cached.
    """
    key = (fine, coarse, bound, torch.device(device))
    if key not in _RESTRICT_BANDS_CACHE:
        if len(_RESTRICT_BANDS_CACHE) >= _STENCIL_CACHE_SIZE:
            _RESTRICT_BANDS_CACHE.clear()
        matrix = _restrict_matrix(fine, coarse, bound, torch.float64, 'cpu')
        taps_per_row = [torch.nonzero(row).flatten().tolist() for row in matrix]
        width = max(len(taps) for taps in taps_per_row)
        index = torch.zeros((coarse, width), dtype=torch.int32)
        weight = torch.zeros((coarse, width), dtype=torch.float32)
        for row_number, taps in enumerate(taps_per_row):
            for slot, fine_index in enumerate(taps):
                index[row_number, slot] = fine_index
                weight[row_number, slot] = matrix[row_number, fine_index]
        _RESTRICT_BANDS_CACHE[key] = (index.to(device), weight.to(device))
    return _RESTRICT_BANDS_CACHE[key]


def _restrict_separable(x, coarse_shape, bound, dim):
    """Linear restriction on the regular grid, one 1D matrix product per axis.

    A linear push on a meshgrid is the tensor product of 1D pushes (weights
    and boundaries are per axis), and the normalisation factor is a product
    of per-axis factors. On mps this replaces many small grid_push kernels;
    for 3D float32 mps fields one Metal kernel does all three axes at once.
    x: (..., *spatial, K); returns (..., *coarse_shape, K).
    """
    bounds = py.ensure_list(bound, dim)
    fine_shape = x.shape[-dim-1:-1]
    if _metal_restrict.can_use(x, dim):
        bands = [_restrict_bands(fine_shape[axis], coarse_shape[axis],
                                 bounds[axis], x.device)
                 for axis in range(dim)]
        return _metal_restrict.apply(x, bands, coarse_shape)
    for axis in range(dim):
        matrix = _restrict_matrix(fine_shape[axis], coarse_shape[axis], bounds[axis],
                                  x.dtype, x.device)
        position = x.dim() - dim - 1 + axis
        x = torch.tensordot(matrix, x, dims=([1], [position]))
        x = torch.movedim(x, 0, position)
    return x.contiguous()


def _restrict_matrix(fine, coarse, bound, dtype, device):
    """(coarse, fine) matrix of the 1D linear restriction, cached per key.

    Built in float64 on the CPU from the impulse responses of the grid_push
    restriction, normalisation included.
    """
    key = (fine, coarse, bound, dtype, torch.device(device))
    if key not in _RESTRICT_MATRIX_CACHE:
        if len(_RESTRICT_MATRIX_CACHE) >= _STENCIL_CACHE_SIZE:
            _RESTRICT_MATRIX_CACHE.clear()
        impulses = torch.eye(fine, dtype=torch.float64)[:, :, None]   # (fine batch, fine, 1 channel)
        grid = make_grid([fine], [coarse], dtype=torch.float64)
        responses = restrict(impulses, [coarse], bound=bound, dim=1, grid=grid)
        matrix = responses[:, :, 0].T.contiguous()
        _RESTRICT_MATRIX_CACHE[key] = matrix.to(dtype=dtype, device=device)
    return _RESTRICT_MATRIX_CACHE[key]


def make_grid(highshape=None, lowshape=None, **backend):
    if highshape is None:
        highshape = [2 * s for s in lowshape]
    elif lowshape is None:
        lowshape = [math.ceil(s / 2) for s in highshape]
    shifts = [0.5 * (lowshp / highshp - 1)
              for lowshp, highshp in zip(lowshape, highshape)]
    grid = [
        torch.arange(0., highshp, **backend).mul_(lowshp / highshp).add_(shift)
        for lowshp, highshp, shift in zip(lowshape, highshape, shifts)]
    grid = torch.stack(utils.meshgrid_ij(*grid), dim=-1)
    return grid


class _FMG:
    """Base class for multi-grid solvers"""

    # On mps, no coarser level whose largest side is below this (voxels);
    # None: coarsen down to one voxel, as on the CPU.
    mps_min_coarse_side = None

    def __init__(self, bound='dct2', nb_cycles=2, nb_iter=2, max_levels=16,
                 pool=2, optim='cg', tolerance=0, stop='max_gain', verbose=False,
                 matvec=None, matsolve=None, matdiag=None):
        self.bound = bound
        self.nb_cycles = nb_cycles
        self.nb_iter = nb_iter
        self.max_levels = max_levels
        self.verbose = verbose
        self.optim = optim
        self.tolerance = tolerance
        self.stop = stop
        self.pool = pool

        # These function understand how sparse Hessians are stored.
        # By default, they suit sparse Hessian where the diagonal is
        # stored first, followed by the upper triangular part (row by row).
        # They can be overridden to handle other types of sparse Hessians
        # (e.g., Hessians with a single off-diagonal element per row, as
        #  is the case in multi-exponential fitting).
        self.matvec = matvec or sym_matvec
        self.matsolve = matsolve or partial(sym_solve, fallback=True)
        self.matdiag = matdiag or (lambda x, dim: x[..., :dim])

        self.hessian = self.gradient = self.weights = self.init = None
        self.pyrh = self.pyrg = self.pyrx = self.pyrw = []
        self.pyrn = self.pyrv = self.spatial = self.solvers = self.forward = []

    @property
    def dim(self):
        return len(self.spatial)

    @property
    def nb_levels(self):
        return len(self.pyrh)

    @property
    def pullopt(self):
        return dict(bound=self.bound, dim=self.dim)

    def prolong(self, x, grid, shape):
        return prolong(x, shape, bound=self.bound, dim=self.dim, grid=grid)

    def restrict(self, x, grid, shape):
        return restrict(x, shape, bound=self.bound, dim=self.dim, grid=None)  # regular grid: separable path

    prolong_h = prolong
    prolong_g = prolong
    prolong_w = prolong
    restrict_h = restrict
    restrict_g = restrict
    restrict_w = restrict

    def allocate(self):
        # allocate tensors at each pyramid level
        if self.dim == 0:
            raise RuntimeError("Cannot allocate before `set_data`")

        self.trace(f'(fmg) allocate [0]')
        init_zero = self.init is None
        if init_zero:
            self.init = torch.zeros_like(self.gradient)

        backend = utils.backend(self.gradient)
        pyrt = []                      # transformations for restrict/prolong
        pyrh = [self.hessian]          # hessians / matrix
        pyrg = [self.gradient]         # gradients / target
        pyrx = [self.init]             # solutions
        pyrw = [self.weights]          # voxel-wise weights
        pyrn = [self.spatial]          # shapes
        pyrv = [[1.]*self.dim]         # voxel size scaling
        for i in range(1, self.max_levels+1):
            self.trace(f'(fmg) - prolong [{i - 1} -> {i}]')

            spatial1 = [math.ceil(s/self.pool) for s in pyrn[-1]]
            if all(s == 1 for s in spatial1):
                break
            if (self.gradient.device.type == 'mps'
                    and self.mps_min_coarse_side is not None
                    and max(spatial1) < self.mps_min_coarse_side):
                break
            pyrt.append(make_grid(pyrn[-1], spatial1, **backend))
            pyrn.append(spatial1)
            pyrv.append([n0/n for n, n0 in zip(spatial1, pyrn[0])])
            pyrh.append(self.restrict_h(pyrh[-1], pyrt[-1], spatial1))
            pyrg.append(self.restrict_g(pyrg[-1], pyrt[-1], spatial1))
            if init_zero:
                pyrx.append(torch.zeros_like(pyrg[-1]))
            else:
                pyrx.append(self.restrict_g(pyrx[-1], pyrt[-1], spatial1))
            if isinstance(self.weights, dict):
                pyrw.append({key: self.restrict_w(val, pyrt[-1], spatial1)
                             if val is not None else None
                             for key, val in pyrw[-1].items()})
            elif self.weights is not None:
                pyrw.append(self.restrict_w(pyrw[-1], pyrt[-1], spatial1))
            else:
                pyrw.append(None)

        self.pyrh = pyrh
        self.pyrg = pyrg
        self.pyrx = pyrx
        self.pyrw = pyrw
        self.pyrn = pyrn
        self.pyrv = pyrv
        self.pyrt = pyrt

    def trace(self, *a, **k):
        if self.verbose:
            print(*a, **k)

    def solve(self):

        g = self.pyrg       # gradient (g + Lv)
        x = self.pyrx       # solution (input/output)
        d = self.pyrn       # shape
        h = self.forward    # full hessian (H + L)
        ih = self.solvers   # inverse of the hessian:  ih(g, x) <=> x = h\g
        t = self.pyrt       # restrict/prolong transforms

        # Initial solution at coarsest grid
        self.trace(f'(fmg) solve [{self.nb_levels - 1}]')
        x[-1] = ih[-1](g[-1], x[-1])

        # The full multigrid (FMG) solver performs lots of  "two-grid"
        # multigrid (2MG) steps, at different scales. There are therefore
        # `len(pyrh) - 1` scales at which to work.

        for n_base in reversed(range(self.nb_levels-1)):
            self.trace(f'(fmg) prolong to level [{n_base + 1} -> {n_base}]')
            x[n_base] = self.prolong_g(x[n_base+1], t[n_base], d[n_base])

            for n_cycle in range(self.nb_cycles):
                self.trace(f'(fmg) - V cycle {n_cycle}')
                for n in range(n_base, self.nb_levels-1):
                    self.trace(f'(fmg) -- solve residuals [{n}]')
                    x[n] = ih[n](g[n], x[n])
                    res = h[n](x[n]).neg_().add_(g[n])
                    self.trace(f'(fmg) -- restrict residuals [{n} -> {n + 1}]')
                    g[n+1] = self.restrict_g(res, t[n], d[n+1])
                    del res
                    x[n+1].zero_()

                self.trace(f'(fmg) -- solve [{self.nb_levels - 1}]')
                x[-1] = ih[-1](g[-1], x[-1])

                for n in reversed(range(n_base, self.nb_levels-1)):
                    self.trace(f'(fmg) -- prolong residuals [{n + 1} -> {n}]')
                    x[n] += self.prolong_g(x[n+1], t[n], d[n])
                    self.trace(f'(fmg) -- solve full [{n}]')
                    x[n] = ih[n](g[n], x[n])

        x = x[0]
        self.clear_data()
        return x

    def clear_data(self):
        self.pyrh = self.pyrg = self.pyrx = self.pyrw = []
        self.pyrn = self.pyrv = self.pyrt = []
        self.hessian = self.gradient = self.weights = self.init = None
        # The per-level solver closures refer back to self: dropping them
        # breaks that cycle, so the pyramid tensors are freed as soon as the
        # last reference to the solver goes, without a gc.collect().
        self.solvers = self.forward = []
        if hasattr(self, '_optim'):
            self.optim = self._optim
            del self._optim
        return self


class _FieldFMG(_FMG):
    """Specialized class for vector fields"""

    def __init__(self, absolute=0, membrane=0, bending=0, factor=1,
                 voxel_size=1, **kwargs):
        super().__init__(**kwargs)

        self.absolute = absolute
        self.membrane = membrane
        self.bending = bending
        self.factor = factor
        self.voxel_size = voxel_size

    def set_data(self, hessian, gradient, weights=None, init=None, dim=None):
        r"""

        Parameters
        ----------
        hessian : (..., K2, *spatial) tensor, with K2 in {1, K, K*(K+1)//2}
            Hessian // Matrix field to invert
        gradient : (..., K, *spatial) tensor
            Gradient // Target vector field
        weights : [dict of] (..., K|1, *spatial) tensor, optional
            Voxel-wise weights (for RLS).
            If a dictionary, energy-specific weights can be specified
            using fields `absolute`, `membrane`, `bending`.
        init : (..., K, *spatial) tensor, optional
            Initial solution of `H\g
        dim : int, default=`gradient.dim()-1`

        Returns
        -------
        self

        """
        dim = dim or (gradient.dim() - 1)

        if weights is not None and self.optim == 'relaks':
            self._optim = self.optim
            self.optim = 'relax'

        def prepare(weights):
            if weights is None:
                return None
            if weights.dim() < dim+1:
                weights = utils.unsqueeze(weights, 0, dim+1-weights.dim())
            return utils.fast_movedim(weights, -dim - 1, -1)

        self.spatial = gradient.shape[-dim:]
        self.hessian = prepare(hessian)
        self.gradient = prepare(gradient)
        if isinstance(weights, dict):
            self.weights = {key: prepare(weights.pop(key, None))
                            for key in ('absolute', 'membrane', 'bending')}
        else:
            self.weights = prepare(weights)
        self.init = prepare(init)

        self.allocate()
        self.make_solvers()
        return self

    def make_solvers(self):
        if self.optim == 'relaks':
            return self.make_solvers_kernel()

        # create solvers at each pyramid level

        nb_prm = self.gradient.shape[-1]
        vx0 = utils.make_vector(self.voxel_size, self.dim).tolist()
        factor = utils.make_vector(self.factor, **utils.backend(self.gradient))
        batch = self.gradient.shape[:-self.dim-1]
        is_diag = self.hessian.shape[-1] in (1, nb_prm)
        optim = getattr(optimizers, self.optim)

        def last2channel(x):
            if x is None:
                return None
            if not torch.is_tensor(x) or x.dim() == 0:
                return x
            return utils.fast_movedim(x, -1, -self.dim-1)

        def channel2last(x):
            if x is None:
                return None
            if not torch.is_tensor(x) or x.dim() <= 1:
                return x
            return utils.fast_movedim(x, -self.dim-1, -1)

        def make_solver(h, w, v):

            if isinstance(w, dict):
                wa = w['absolute']
                wm = w['membrane']
                wb = w['bending']
            else:
                wa = wb = wm = w
            has_weights = (wa is not None or wm is not None or wb is not None)

            vx = [v0*vs for v0, vs in zip(vx0, v)]
            opt = dict(bound=self.bound, voxel_size=vx, dim=self.dim)
            spatial = h.shape[-self.dim-1:-1]

            def regulariser(x):
                x = utils.fast_movedim(x, -1, -self.dim-1)
                y = torch.zeros_like(x)
                if self.absolute:
                    y.add_(absolute(x, weights=last2channel(wa)),
                           alpha=self.absolute)
                if self.membrane:
                    y.add_(membrane(x, weights=last2channel(wm), **opt),
                           alpha=self.membrane)
                if self.bending:
                    y.add_(bending(x, weights=last2channel(wb), **opt),
                           alpha=self.bending)
                y = utils.fast_movedim(y, -self.dim-1, -1)
                y = y.mul_(factor)
                return y

            # diagonal of the regulariser
            if has_weights:
                smo = h.new_zeros([*batch, *spatial, nb_prm])
            else:
                smo = h.new_zeros(nb_prm)
            if self.absolute:
                smo.add_(channel2last(absolute_diag(weights=last2channel(wa))),
                         alpha=self.absolute)
            if self.membrane:
                smo.add_(channel2last(membrane_diag(weights=last2channel(wm), **opt)),
                         alpha=self.membrane)
            if self.bending:
                smo.add_(channel2last(bending_diag(weights=last2channel(wb), **opt)),
                         alpha=self.bending)
            smo *= factor

            if is_diag:
                h_smo = h + smo
            else:
                h_smo = h.clone()
                self.matdiag(h_smo, nb_prm).add_(smo)

            def s2h(s):
                # do not slice if hessian_smo is constant across space
                if s is Ellipsis:
                    return s
                if all(sz == 1 for sz in h_smo.shape[-self.dim-1:-1]):
                    s = list(s)
                    s[-self.dim-1:-1] = [slice(None)] * self.dim
                    s = tuple(s)
                return s

            if is_diag:
                def forward(x):
                    return regulariser(x).addcmul_(x, h)
                def precond(x, s=Ellipsis):
                    return x[s] / h_smo[s2h(s)]
            else:
                def forward(x):
                    return regulariser(x).add_(self.matvec(h, x))
                def precond(x, s=Ellipsis):
                    return self.matsolve(h_smo[s2h(s)], x[s])

            prm = dict(max_iter=self.nb_iter, verbose=self.verbose > 1,
                       tolerance=self.tolerance, stop=self.stop,
                       inplace=True)
            if self.optim == 'relax':
                prm['scheme'] = (3 if bending else 'checkerboard')
                prm['dim'] = self.dim
            def solve(b, x0=None, it=None):
                pprm = prm
                if it is not None:
                    pprm = dict(pprm)
                    pprm['max_iter'] = it
                return optim(forward, b, x=x0, precond=precond, **pprm)

            return solve, forward

        solvers = []
        forward = []
        for h, w, v in zip(self.pyrh, self.pyrw, self.pyrv):
            solve, fwd = make_solver(h, w, v)
            solvers.append(solve)
            forward.append(fwd)
        self.solvers = solvers
        self.forward = forward

    def make_solvers_kernel(self):

        nb_prm = self.gradient.shape[-1]
        is_diag = self.hessian.shape[-1] in (1, nb_prm)
        vx0 = utils.make_vector(self.voxel_size, self.dim).tolist()
        optim = (optimizers.relax if self.optim == 'relaks' else
                 getattr(optimizers, self.optim))

        def make_solver(h, v):

            vx = [v0*vs for v0, vs in zip(vx0, v)]

            ker = regulariser_kernel(self.dim,
                                     absolute=self.absolute,
                                     membrane=self.membrane,
                                     bending=self.bending,
                                     factor=self.factor,
                                     voxel_size=vx, **utils.backend(h))

            def regulariser(x, s=Ellipsis):
                x = utils.fast_movedim(x, -1, -self.dim-1)
                if s and s is not Ellipsis:
                    if s[0] is Ellipsis:
                        s = s[1:]
                    start = [sl.start for sl in s[:self.dim]]
                    stop = [sl.stop for sl in s[:self.dim]]
                    step = [sl.step for sl in s[:self.dim]]
                else:
                    start = step = stop = None
                x = spconv(x, ker, start=start, stop=stop, step=step,
                           dim=self.dim, bound=self.bound)
                x = utils.fast_movedim(x, -self.dim-1, -1)
                return x

            # diagonal of the regulariser
            center = [s // 2 for s in ker.shape[-self.dim:]]
            smo = ker[(Ellipsis, *center)]

            if is_diag:
                hessian_smo = h + smo
            else:
                hessian_smo = h.clone()
                hessian_smo[..., :nb_prm].add_(smo)

            def s2h(s):
                # do not slice if hessian_smo is constant across space
                if s is Ellipsis:
                    return s
                if all(sz == 1 for sz in hessian_smo.shape[-self.dim-1:-1]):
                    return Ellipsis
                return s

            if is_diag:
                def forward(x, s=Ellipsis):
                    x = x[s] * h[s2h(s)] + regulariser(x, s)
                    return x
                def precond(x, s=Ellipsis):
                    x = x[s] / hessian_smo[s2h(s)]
                    return x
            else:
                def forward(x, s=Ellipsis):
                    x = sym_matvec(h[s2h(s)], x[s]) + regulariser(x, s)
                    return x
                def precond(x, s=Ellipsis):
                    x = sym_solve(hessian_smo[s2h(s)], x[s], fallback=True)
                    return x

            prm = dict(max_iter=self.nb_iter, verbose=self.verbose > 1,
                       tolerance=self.tolerance, stop=self.stop,
                       scheme=(3 if self.bending else
                               'checkerboard'),
                       inplace=True, dim=self.dim)

            def solve(b, x0=None, it=None):
                pprm = prm
                if it is not None:
                    pprm = dict(pprm)
                    pprm['max_iter'] = it
                return optim(forward, b, x=x0, precond=precond, **pprm)

            return solve, forward

        solvers = []
        forward = []
        for h, v in zip(self.pyrh, self.pyrv):
            solve, fwd = make_solver(h, v)
            solvers.append(solve)
            forward.append(fwd)
        self.solvers = solvers
        self.forward = forward

    def solve(self):
        dim = self.dim
        out = super().solve()
        out = utils.fast_movedim(out, -1, -dim-1)
        return out


class _GridFMG(_FMG):
    """Specialized class for displacement fields"""

    # Levels smaller than 4 voxels (2x3x2, 1x2x1, ...) cost about 10 ms of
    # fixed GPU overhead each per solve and changed register's captured
    # 3 mm solves by less than 2e-9 (relative, float64): see
    # tests/test_fmg_coarsest_mps.py.
    mps_min_coarse_side = 4

    def __init__(self, absolute=0, membrane=0, bending=0, lame=0, factor=1,
                 voxel_size=1, bound='dft', **kwargs):
        super().__init__(**kwargs, bound=bound)

        self.absolute = absolute
        self.membrane = membrane
        self.bending = bending
        self.lame = py.ensure_list(lame, 2)
        self.factor = factor
        self.voxel_size = voxel_size

    # The scales below stay Python floats: making a GPU tensor from them
    # waits until all queued GPU work is done.

    def prolong_g(self, x, grid, shape):
        shape0 = x.shape[-self.dim-1:-1]
        scale = [s/s0 for s0, s in zip(shape0, shape)]
        x = prolong(x, shape, bound=self.bound, dim=self.dim, grid=grid)
        return self._scale_gradient_(x, scale)

    def prolong_h(self, x, grid, shape):
        shape0 = x.shape[-self.dim-1:-1]
        scale = [s/s0 for s0, s in zip(shape0, shape)]
        x = prolong(x, shape, bound=self.bound, dim=self.dim, grid=grid)
        return self._scale_hessian_(x, scale)

    def restrict_g(self, x, grid, shape):
        shape0 = x.shape[-self.dim-1:-1]
        scale = [s0/s for s0, s in zip(shape0, shape)]
        x = restrict(x, shape, bound=self.bound, dim=self.dim, grid=None)  # regular grid: separable path
        return self._scale_gradient_(x, scale)

    def restrict_h(self, x, grid, shape):
        shape0 = x.shape[-self.dim-1:-1]
        scale = [s0/s for s0, s in zip(shape0, shape)]
        x = restrict(x, shape, bound=self.bound, dim=self.dim, grid=None)  # regular grid: separable path
        return self._scale_hessian_(x, scale)

    def _scale_gradient_(self, x, scale):
        """Multiply displacement channel i by scale[i] (floats), in place."""
        for i in range(self.dim):
            x[..., i].mul_(scale[i])
        return x

    def _scale_hessian_(self, x, scale):
        """Scale a (D*(D+1)//2)-channel Hessian in place: diagonal i by
        scale[i]**2, off-diagonal (i, j) by scale[i]*scale[j]."""
        for i in range(self.dim):
            x[..., i].mul_(scale[i] * scale[i])
        c = 0
        for i in range(self.dim):
            for j in range(i+1, self.dim):
                x[..., self.dim+c].mul_(scale[i]*scale[j])
                c = c + 1
        return x

    def set_data(self, hessian, gradient, weights=None, init=None):
        r"""

        Parameters
        ----------
        hessian : (..., *spatial, D*(D+1)//2) tensor
            Hessian // Matrix field to invert
        gradient : (..., *spatial, D) tensor
            Gradient // Target vector field
        weights : [dict of] (..., *spatial) tensor, optional
            Voxel-wise weights (for RLS).
        init : (..., *spatial, D) tensor, optional
            Initial solution of `H\g

        Returns
        -------
        self

        """
        dim = gradient.shape[-1]

        if weights is not None and self.optim == 'relaks':
            self._optim = self.optim
            self.optim = 'relax'

        self.spatial = gradient.shape[-dim-1:-1]
        self.hessian = hessian
        self.gradient = gradient
        if isinstance(weights, dict):
            weights = {key: weights.pop(key, None)
                       for key in ('absolute', 'membrane', 'bending')}
            self.weights = {k: v.unsqueeze(-1) if v is not None else v
                            for k, v in weights.items()}
        else:
            self.weights = weights.unsqueeze(-1) if weights is not None else None
        self.init = init

        self.allocate()
        self.make_solvers()
        return self

    def make_solvers(self):
        if self.optim == 'relaks':
            return self.make_solvers_kernel()

        # create solvers at each pyramid level

        vx0 = utils.make_vector(self.voxel_size, self.dim).tolist()
        # A single number stays a Python float: building a device tensor
        # from it waits, on mps, until all queued GPU work is done.
        if isinstance(self.factor, (int, float)):
            factor = float(self.factor)
        else:
            factor = utils.make_vector(self.factor, **utils.backend(self.gradient))
        batch = self.gradient.shape[:-self.dim-1]
        optim = getattr(optimizers, self.optim)

        def make_solver(h, w, v):

            if isinstance(w, dict):
                wa = w['absolute']
                wm = w['membrane']
                wb = w['bending']
                wl = w.get('lame', None)
            else:
                wa = wb = wm = wl = w
            wl = py.ensure_list(wl, 2)

            # weights are stored with a trailing singleton channel dimension
            # (for restriction/prolongation), but regularisers expect
            # (..., *spatial) weight maps
            def squeeze(w):
                return w[..., 0] if torch.is_tensor(w) else w
            wa, wm, wb = squeeze(wa), squeeze(wm), squeeze(wb)
            wl = [squeeze(w1) for w1 in wl]
            has_weights = (wa is not None or wm is not None or wb is not None
                           or any(w is not None for w in wl))

            vx = [v0*vs for v0, vs in zip(vx0, v)]
            opt = dict(bound=self.bound, voxel_size=vx)
            spatial = h.shape[-self.dim-1:-1]

            def energies(x):
                y = torch.zeros_like(x)
                if self.absolute:
                    y.add_(absolute_grid(x, weights=wa, voxel_size=vx),
                           alpha=self.absolute)
                if self.membrane:
                    y.add_(membrane_grid(x, weights=wm, **opt),
                           alpha=self.membrane)
                if self.bending:
                    y.add_(bending_grid(x, weights=wb, **opt),
                           alpha=self.bending)
                if self.lame[0]:
                    y.add_(lame_shear(x, weights=wl[0], **opt),
                           alpha=self.lame[0])
                if self.lame[1]:
                    y.add_(lame_div(x, weights=wl[1], **opt),
                           alpha=self.lame[1])
                return y

            # Without weights and with a periodic boundary, the energies
            # are a convolution: apply them as a stencil (same operator,
            # far fewer operations). Only for cg: relax works on slices.
            periodic = all(b.lower() == 'dft'
                           for b in py.ensure_list(self.bound))
            stencil = None
            if (_USE_PERIODIC_STENCIL and periodic and not has_weights
                    and self.optim == 'cg'):
                key = (float(self.absolute), float(self.membrane),
                       float(self.bending),
                       tuple(float(x) for x in py.ensure_list(self.lame, 2)),
                       tuple(float(x) for x in vx))
                stencil = _cached_periodic_stencil(key, energies, self.dim,
                                                   h.dtype, h.device)

            def regulariser(x):
                if stencil is not None:
                    y = stencil(x)
                else:
                    y = energies(x)
                y = y.mul_(factor)
                return y

            # diagonal of the regulariser (not scaled in place: the
            # unweighted one is shared through a cache)
            if has_weights:
                smo = regulariser_grid_diag(
                    self.dim, absolute=self.absolute, membrane=self.membrane,
                    bending=self.bending, lame=self.lame, voxel_size=vx,
                    bound=self.bound, **utils.backend(h),
                    weights=dict(absolute=wa, membrane=wm, bending=wb,
                                 lame=wl))
            else:
                smo = _cached_grid_diag(
                    self.dim, self.absolute, self.membrane, self.bending,
                    self.lame, vx, self.bound, h.dtype, h.device)
            smo = smo * factor

            h_smo = h.clone()
            self.matdiag(h_smo, self.dim).add_(smo)

            def s2h(s):
                # do not slice if hessian_smo is constant across space
                if s is Ellipsis:
                    return s
                if all(sz == 1 for sz in h_smo.shape[-self.dim-1:-1]):
                    s = list(s)
                    s[-self.dim-1:-1] = [slice(None)] * self.dim
                    s = tuple(s)
                return s

            # With the default matvec, H x is added inside the stencil
            # kernel on mps: one pass instead of three.
            fusable = stencil is not None and self.matvec is sym_matvec

            def forward(x):
                if fusable and _metal_stencil.can_use_fused(stencil, h, x, factor):
                    return _metal_stencil.apply_plus_symmatvec(stencil, h, x, factor)
                return regulariser(x).add_(self.matvec(h, x))

            def precond(x, s=Ellipsis):
                return self.matsolve(h_smo[s2h(s)], x[s])

            prm = dict(max_iter=self.nb_iter, verbose=self.verbose > 1,
                       tolerance=self.tolerance, stop=self.stop, inplace=True)
            if self.optim == 'relax':
                prm['scheme'] = (3 if self.bending else 'checkerboard')
                prm['dim'] = self.dim

            # cg with the fused kernels of _metal_cg: only for the plain
            # periodic problem with the default forward and preconditioner
            # and without early stopping (cg then runs max_iter steps).
            # matsolve defaults to partial(sym_solve, fallback=True): a
            # fresh object each time, so check its func/keywords, not `is`.
            default_matsolve = (isinstance(self.matsolve, partial)
                                 and self.matsolve.func is sym_solve
                                 and not self.matsolve.args
                                 and self.matsolve.keywords == {'fallback': True})
            fused_cg = (fusable and default_matsolve
                        and self.optim == 'cg' and not self.tolerance
                        and not prm['verbose'])

            def solve(b, x0=None):
                if fused_cg and _metal_cg.can_use(stencil, h, h_smo, factor,
                                                  b, x0, self.nb_iter):
                    return _metal_cg.cg_fused(stencil, h, h_smo, factor, b,
                                              x0, self.nb_iter)
                return optim(forward, b, x=x0, precond=precond, **prm)

            return solve, forward

        solvers = []
        forward = []
        for h, w, v in zip(self.pyrh, self.pyrw, self.pyrv):
            solve, fwd = make_solver(h, w, v)
            solvers.append(solve)
            forward.append(fwd)
        self.solvers = solvers
        self.forward = forward

    def make_solvers_kernel(self):

        vx0 = utils.make_vector(self.voxel_size, self.dim).tolist()
        factor = utils.make_vector(self.factor, **utils.backend(self.gradient))
        optim = (optimizers.relax if self.optim == 'relaks' else
                 getattr(optimizers, self.optim))

        def make_solver(h, v):

            vx = [v0*vs for v0, vs in zip(vx0, v)]
            opt = dict(bound=self.bound, voxel_size=vx)

            ker = regulariser_grid_kernel(self.dim,
                                          absolute=self.absolute,
                                          membrane=self.membrane,
                                          bending=self.bending,
                                          lame=self.lame,
                                          factor=self.factor,
                                          voxel_size=vx, **utils.backend(h))

            def regulariser(v, s=Ellipsis):
                if s and s is not Ellipsis:
                    if s[0] is Ellipsis:
                        s = s[1:]
                    start = [sl.start for sl in s[:self.dim]]
                    stop = [sl.stop for sl in s[:self.dim]]
                    step = [sl.step for sl in s[:self.dim]]
                else:
                    start = step = stop = None
                v = utils.fast_movedim(v, -1, -self.dim - 1)
                v = spconv(v, ker, start=start, stop=stop, step=step,
                           dim=self.dim, bound=self.bound)
                v = utils.fast_movedim(v, -self.dim - 1, -1)
                return v

            # diagonal of the regulariser
            smo = regulariser_grid_diag(
                self.dim, absolute=self.absolute, membrane=self.membrane,
                bending=self.bending, lame=self.lame, voxel_size=vx,
                bound=self.bound, **utils.backend(h))
            smo *= factor

            h_smo = h.clone()
            self.matdiag(h_smo, self.dim).add_(smo)

            def forward(x):
                return regulariser(x).add_(self.matvec(h, x))

            def precond(x, s=Ellipsis):
                return self.matsolve(h_smo[s], x[s])

            prm = dict(max_iter=self.nb_iter, verbose=self.verbose > 1,
                       tolerance=self.tolerance, stop=self.stop,
                       scheme=(3 if self.bending else
                               2 if any(self.lame) else
                               'checkerboard'),
                       inplace=True, dim=self.dim)

            def solve(b, x0=None):
                return optim(forward, b, x=x0, precond=precond, **prm)

            return solve, forward

        solvers = []
        forward = []
        for h, v in zip(self.pyrh, self.pyrv):
            solve, fwd = make_solver(h, v)
            solvers.append(solve)
            forward.append(fwd)
        self.solvers = solvers
        self.forward = forward


def solve_grid_fmg(hessian, gradient, absolute=0, membrane=0, bending=0,
                   lame=0, factor=1, voxel_size=1, bound='dft', weights=None,
                   optim='cg', nb_cycles=2, nb_iter=2):
    """Solve a positive-definite linear system of the form (H + L)v = g

    Notes
    -----
    .. This function is specialized for displacement fields
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) in a full multi-grid fashion.

    Inputs
    ------
    hessian : (..., *spatial, D*(D+1)//2) tensor
    gradient : (..., *spatial, D) tensor
    weights : [dict of] (..., *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending', 'lame'}
        Else: the same weight map is shared across penalties.

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    lame : (float, float), default=0
    factor : float, default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dft'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    nb_cycles : int, default=2
    nb_iter : int, default=2

    Returns
    -------
    solution : (..., *spatial, D) tensor

    """
    if not (membrane or bending or any(py.ensure_list(lame))):
        return solve_grid_closedform(hessian, gradient, weights=weights,
                                     absolute=absolute, factor=factor,
                                     voxel_size=voxel_size)

    if c_solvers and _c_supports(weights, bending, lame):
        if optim == 'relaks':  optim = 'relax'
        return c_solvers.c_fmg_grid(
            hessian, gradient, weights,
            absolute, membrane, bending, lame, factor,
            voxel_size=voxel_size, bound=bound,
            nb_cycles=nb_cycles, nb_iter=nb_iter, solver=optim)

    FMG = _GridFMG(absolute=absolute, membrane=membrane, bending=bending,
                   lame=lame, factor=factor, voxel_size=voxel_size,
                   bound=bound, optim=optim, nb_cycles=nb_cycles, nb_iter=nb_iter)
    FMG.set_data(hessian, gradient, weights=weights)
    # solve() ends with clear_data(), which breaks the reference cycles, so
    # no gc.collect() is needed here (a full collection cost 26-45 ms per
    # call, a third of a coarse-level solve).
    return FMG.solve()


def solve_field_fmg(hessian, gradient, weights=None, voxel_size=1, bound='dct2',
                    absolute=0, membrane=0, bending=0, factor=1, dim=None,
                    optim='cg', nb_cycles=2, nb_iter=2):
    """Solve a positive-definite linear system of the form (H + L)v = g

    Notes
    -----
    .. This function is specialized for multi-channel vector fields
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) in a full multi-grid fashion.

    Inputs
    ------
    hessian : (..., K2, *spatial) tensor, with K2 in {1, K, K*(K+1)//2}
    gradient : (..., K, *spatial) tensor
    weights : [dict of] (..., 1|K, *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending'}
        Else: the same weight map is shared across penalties.
    dim : int, default=gradient.dim()-1

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    factor : [sequence of] float, default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dct2'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    nb_cycles : int, default=2
    nb_iter : int, default=2

    Returns
    -------
    solution : (..., K, *spatial) tensor

    """
    if isinstance(membrane, (list, tuple)):
        has_membrane = any(membrane)
    else:
        has_membrane = bool(membrane)
    if isinstance(bending, (list, tuple)):
        has_bending = any(bending)
    else:
        has_bending = bool(bending)
    if not (has_membrane or has_bending):
        return solve_field_closedform(hessian, gradient, weights=weights, dim=dim,
                                      absolute=absolute, factor=factor)

    dim = dim or (gradient.dim() - 1)
    if c_solvers and _c_supports(weights, bending):
        if optim == 'relaks':  optim = 'relax'
        return c_solvers.c_fmg(
            hessian, gradient, weights, dim,
            absolute, membrane, bending, factor,
            voxel_size=voxel_size, bound=bound,
            nb_cycles=nb_cycles, nb_iter=nb_iter, solver=optim)

    C = gradient.shape[-dim-1]
    CC = hessian.shape[-dim-1]
    if CC == 2*C - 1:
        matvec = estatics_matvec
        matsolve = estatics_solve
    else:
        matvec = None
        matsolve = None

    FMG = _FieldFMG(absolute=absolute, membrane=membrane, bending=bending,
                    factor=factor, voxel_size=voxel_size,
                    bound=bound, optim=optim, nb_cycles=nb_cycles, nb_iter=nb_iter,
                    matvec=matvec, matsolve=matsolve)
    FMG.set_data(hessian, gradient, weights=weights, dim=dim)
    result = FMG.solve()
    # FMG allocates a lot of objects: better to force garbage collection
    del FMG, gradient, hessian, weights
    gc.collect()
    return result


# ======================================================================
#                       Single resolution solvers
# ======================================================================


_absolute = absolute
_membrane = membrane
_bending = bending


def solve_field(hessian, gradient, weights=None, dim=None,
                absolute=0, membrane=0, bending=0, factor=1,
                voxel_size=1, bound='dct2',
                optim='cg', max_iter=16, tolerance=1e-5, stop='max_gain',
                verbose=False):
    """Solve a positive-definite linear system of the form (H + L)x = g

    Notes
    -----
    .. This function is specialized for multi-channel vector fields
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) at a single resolution.

    Inputs
    ------
    hessian : (..., K2, *spatial) tensor, with K2 in {1, K, K*(K+1)//2}
    gradient : (..., K, *spatial) tensor
    weights : [dict of] (..., 1|K, *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending'}
        Else: the same weight map is shared across penalties.
    dim : int, default=gradient.dim()-1

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    factor : float or sequence[float], default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dct2'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    max_iter : int, default=16
    tolerance : float, default=1e-5
    stop : {'diff', 'gain', 'max_gain'}, default='max_gain'
    precond : callable, optional
    verbose : int, default=0

    Returns
    -------
    solution : (..., K, *spatial) tensor

    """
    if isinstance(membrane, (list, tuple)):
        has_membrane = any(membrane)
    else:
        has_membrane = bool(membrane)
    if isinstance(bending, (list, tuple)):
        has_bending = any(bending)
    else:
        has_bending = bool(bending)
    if not (has_membrane or has_bending):
        return solve_field_closedform(hessian, gradient, weights=weights, dim=dim,
                                      absolute=absolute, factor=factor)

    dim = dim or (gradient.dim() - 1)
    if c_solvers and _c_supports(weights, bending):
        if optim == 'relaks':  optim = 'relax'
        if optim == 'cg':
            return c_solvers.c_pcg(
                gradient, weights, hessian, dim,
                absolute, membrane, bending, factor,
                voxel_size=voxel_size, bound=bound,
                nb_iter=max_iter, tol=tolerance)
        elif optim == 'relax':
            return c_solvers.c_relax(
                gradient, weights, hessian, dim,
                absolute, membrane, bending, factor,
                voxel_size=voxel_size, bound=bound, nb_iter=max_iter)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = dim or gradient.dim() - 1
    nb_prm = gradient.shape[-dim-1]

    C = gradient.shape[-dim-1]
    CC = hessian.shape[-dim-1]
    if CC == 2*C - 1:
        matvec = estatics_matvec
        matsolve = estatics_solve
    else:
        matvec = sym_matvec
        matsolve = partial(sym_solve, fallback=True)
    matdiag = lambda x, d: x[..., :d]

    voxel_size = utils.make_vector(voxel_size, dim, **backend)
    is_diag = hessian.shape[-dim-1] in (1, gradient.shape[-dim-1])

    factor = utils.make_vector(factor, nb_prm, **backend)
    pad_spatial = (Ellipsis,) + (None,) * dim
    factor = factor[pad_spatial]
    no_reg = not (membrane or bending)

    # regulariser
    fdopt = dict(bound=bound, voxel_size=voxel_size, dim=dim)
    if isinstance(weights, dict):
        wa = weights.get('absolute', None)
        wm = weights.get('membrane', None)
        wb = weights.get('bending', None)
    else:
        wa = wm = wb = weights
    has_weights = (wa is not None or wm is not None or wb is not None)

    absolute = py.make_list(absolute, nb_prm) if absolute else []
    membrane = py.make_list(membrane, nb_prm) if membrane else []
    bending = py.make_list(bending, nb_prm) if bending else []

    wa = wa.expand(gradient.shape) if wa is not None else [None] * nb_prm
    wm = wm.expand(gradient.shape) if wm is not None else [None] * nb_prm
    wb = wb.expand(gradient.shape) if wb is not None else [None] * nb_prm

    def regulariser(x):
        y = torch.zeros_like(x)
        for x1, y1, w1, alpha in zip(x, y, wa, absolute):
            y1.add_(_absolute(x1, weights=w1), alpha=alpha)
        for x1, y1, w1, alpha in zip(x, y, wm, membrane):
            y1.add_(_membrane(x1, weights=w1, **fdopt), alpha=alpha)
        for x1, y1, w1, alpha in zip(x, y, wb, bending):
            y1.add_(_bending(x1, weights=w1, **fdopt), alpha=alpha)
        return y.mul_(factor)

    # diagonal of the regulariser
    if has_weights:
        smo = torch.zeros_like(gradient)
    else:
        smo = gradient.new_zeros([nb_prm] + [1]*dim)
    for smo1, w1, alpha in zip(smo, wa, absolute):
        if alpha:
            smo1.add_(absolute_diag(weights=w1), alpha=alpha)
    for smo1, w1, alpha in zip(smo, wm, membrane):
        if alpha:
            smo1.add_(membrane_diag(weights=w1, **fdopt), alpha=alpha)
    for smo1, w1, alpha in zip(smo, wb, bending):
        if alpha:
            smo1.add_(bending_diag(weights=w1, **fdopt), alpha=alpha)
    smo.mul_(factor)

    if is_diag:
        hessian_smo = hessian + smo
    else:
        hessian_smo = hessian.clone()
        hessian_diag = matdiag(hessian_smo.transpose(-dim-1, -1), nb_prm)
        hessian_diag.transpose(-dim-1, -1).add_(smo)

    def s2h(s):
        # do not slice if hessian_smo is constant across space
        if s is Ellipsis:
            return s
        if all(sz == 1 for sz in hessian_smo.shape[-dim:]):
            s = list(s)
            s[-dim:] = [slice(None)] * dim
            s = tuple(s)
        return s

    def _matvec(h, x):
        h = h.transpose(-dim-1, -1)
        x = x.transpose(-dim-1, -1)
        x = matvec(h, x)
        x = x.transpose(-dim-1, -1)
        return x

    def _solve(h, x):
        h = h.transpose(-dim-1, -1)
        x = x.transpose(-dim-1, -1)
        x = matsolve(h, x)
        x = x.transpose(-dim-1, -1)
        return x

    forward = ((lambda x: regulariser(x).addcmul_(x, hessian)) if is_diag else
               (lambda x: regulariser(x).add_(_matvec(hessian, x))))
    precond = ((lambda x, s=Ellipsis: x[s] / hessian_smo[s2h(s)]) if is_diag else
               (lambda x, s=Ellipsis: _solve(hessian_smo[s2h(s)], x[s])))

    if no_reg:
        result = precond(gradient)
    else:
        prm = dict(max_iter=max_iter, verbose=verbose, stop=stop,
                   tolerance=tolerance)
        if optim == 'relax':
            # `optimizers.relax` expects a channel-last layout
            # (..., *spatial, K) and colours the `dim` dimensions
            # before the last one. Our tensors are channel-first
            # (..., K, *spatial), so we move the channel dimension to
            # the end and wrap the operators accordingly. Without this,
            # the red-black checkerboard would be defined over
            # (..., K, *spatial[:-1]) instead of the spatial dimensions.
            prm['scheme'] = (3 if bending else 'checkerboard')
            prm['dim'] = dim
            forward_cf, precond_cf = forward, precond

            def to_last(x):
                return utils.fast_movedim(x, -dim-1, -1)

            def to_first(x):
                return utils.fast_movedim(x, -1, -dim-1)

            def forward(x):
                return to_last(forward_cf(to_first(x)))

            def precond(x, s=Ellipsis):
                if s is not Ellipsis:
                    s = tuple(s)
                    if s and s[0] is Ellipsis:
                        s = s[1:]
                    # channel-last slicer (*spatial, K) -> channel-first
                    s = (Ellipsis, s[-1], *s[-dim-1:-1])
                return to_last(precond_cf(to_first(x), s))

            result = optimizers.relax(forward, to_last(gradient),
                                      precond=precond, **prm)
            return to_first(result)
        optim = getattr(optimizers, optim)
        result = optim(forward, gradient, precond=precond, **prm)
    return result


def solve_grid(hessian, gradient, absolute=0, membrane=0, bending=0,
               lame=0, factor=1, voxel_size=1, bound='dft', weights=None,
               optim='cg', max_iter=16, tolerance=1e-5, stop='max_gain',
               verbose=False):
    """Solve a positive-definite linear system of the form (H + L)v = g

    Notes
    -----
    .. This function is specialized for displacement fields.
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) at a single resolution.

    Inputs
    ------
    hessian : (..., *spatial, D*(D+1)//2) tensor
    gradient : (..., *spatial, D) tensor
    weights : [dict of] (..., *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending', 'lame'}
        Else: the same weight map is shared across penalties.

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    lame : (float, float), default=0
    factor : float, default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dft'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    max_iter : int, default=16
    tolerance : float, default=1e-5
    verbose : int, default=0

    Returns
    -------
    solution : (..., *spatial, D) tensor

    """
    if not (membrane or bending or any(py.ensure_list(lame))):
        return solve_grid_closedform(hessian, gradient, weights=weights,
                                     absolute=absolute, factor=factor,
                                     voxel_size=voxel_size)

    if c_solvers and _c_supports(weights, bending, lame):
        if optim == 'relaks':  optim = 'relax'
        if optim == 'cg':
            return c_solvers.c_pcg_grid(
                gradient, weights, hessian,
                absolute, membrane, bending, lame, factor,
                voxel_size=voxel_size, bound=bound,
                nb_iter=max_iter, tol=tolerance)
        elif optim == 'relax':
            return c_solvers.c_relax_grid(
                gradient, weights, hessian,
                absolute, membrane, bending, lame, factor,
                voxel_size=voxel_size, bound=bound, nb_iter=max_iter)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = gradient.shape[-1]
    voxel_size = utils.make_vector(voxel_size, dim, **backend)

    absolute = absolute * factor
    membrane = membrane * factor
    bending = bending * factor
    lame = [l*factor for l in utils.make_vector(lame, 2, dtype=torch.double).tolist()]
    no_reg = not (membrane or bending or any(lame))

    # regulariser
    fdopt = dict(bound=bound, voxel_size=voxel_size)
    if isinstance(weights, dict):
        wa = weights.get('absolute', None)
        wm = weights.get('membrane', None)
        wb = weights.get('bending', None)
        wl = weights.get('lame', None)
    else:
        wa = wm = wb = wl = weights
    wl = py.ensure_list(wl, 2)
    has_weights = (wa is not None or wm is not None or wb is not None or
                   wl[0] is not None or wl[1] is not None)

    def regulariser(v):
        y = torch.zeros_like(v)
        if absolute:
            y.add_(absolute_grid(v, weights=wa, voxel_size=voxel_size), alpha=absolute)
        if membrane:
            y.add_(membrane_grid(v, weights=wm, **fdopt), alpha=membrane)
        if bending:
            y.add_(bending_grid(v, weights=wb, **fdopt), alpha=bending)
        if lame[0]:
            y.add_(lame_shear(v, weights=wl[0], **fdopt), alpha=lame[0])
        if lame[1]:
            y.add_(lame_div(v, weights=wl[1], **fdopt), alpha=lame[1])
        return y

    # diagonal of the regulariser
    smo = regulariser_grid_diag(dim, absolute=absolute, membrane=membrane,
                                bending=bending, lame=lame,
                                voxel_size=voxel_size, bound=bound,
                                weights=weights, **backend)

    if smo.shape[-1] > hessian.shape[-1]:
        hessian_smo = hessian + smo
    else:
        hessian_smo = hessian.clone()
        hessian_smo[..., :dim] += smo
    is_diag = hessian_smo.shape[-1] in (1, gradient.shape[-1])

    forward = ((lambda x: x * hessian + regulariser(x)) if is_diag else
               (lambda x: sym_matvec(hessian, x) + regulariser(x)))
    precond = ((lambda x, s=Ellipsis: x[s] / hessian_smo[s]) if is_diag else
               (lambda x, s=Ellipsis: sym_solve(hessian_smo[s], x[s], fallback=True)))

    if no_reg:
        # no spatial regularisation: we can use a closed-form
        result = precond(gradient)
    else:
        prm = dict(max_iter=max_iter, verbose=verbose, stop=stop,
                   tolerance=tolerance)
        if optim == 'relax':
            prm['scheme'] = (3 if bending else
                             2 if any(lame) else
                             'checkerboard')
            prm['dim'] = dim
        optim = getattr(optimizers, optim)
        result = optim(forward, gradient, precond=precond, **prm)
    return result


def solve_grid_kernel(hessian, gradient, absolute=0, membrane=0, bending=0,
                      lame=0, factor=1, voxel_size=1, bound='dft',
                      optim='relax', max_iter=16, tolerance=1e-5, stop='max_gain',
                      verbose=False):
    """Solve a positive-definite linear system of the form (H + L)v = g

    Notes
    -----
    .. This function is specialized for displacement fields.
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) at a single resolution.
    .. This function implements the regularizer using a sparse convolution.

    Inputs
    ------
    hessian : (..., *spatial, D*(D+1)//2) tensor
    gradient : (..., *spatial, D) tensor
    weights : [dict of] (..., *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending', 'lame'}
        Else: the same weight map is shared across penalties.

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    lame : (float, float), default=0
    factor : float, default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dft'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    max_iter : int, default=16
    tolerance : float, default=1e-5
    verbose : int, default=0

    Returns
    -------
    solution : (..., *spatial, D) tensor

    """
    if not (membrane or bending or any(py.ensure_list(lame))):
        return solve_grid_closedform(hessian, gradient,
                                     absolute=absolute, factor=factor,
                                     voxel_size=voxel_size)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = gradient.shape[-1]
    voxel_size = utils.make_vector(voxel_size, dim, **backend)
    is_diag = hessian.shape[-1] in (1, gradient.shape[-1])

    lame = py.ensure_list(lame)
    no_reg = not (membrane or bending or any(lame))
    if not no_reg:
        ker = regulariser_grid_kernel(dim, absolute=absolute, membrane=membrane,
                                      bending=bending, lame=lame, factor=factor,
                                      voxel_size=voxel_size, **backend)

    # pre-multiply by factor
    absolute = absolute * factor
    membrane = membrane * factor
    bending = bending * factor
    lame = [l*factor for l in utils.make_vector(lame, 2, **backend)]

    # regulariser
    fdopt = dict(bound=bound)
    def regulariser(v, s=Ellipsis):
        if s and s is not Ellipsis:
            if s[0] is Ellipsis:
                s = s[1:]
            start = [sl.start for sl in s[:dim]]
            stop = [sl.stop for sl in s[:dim]]
            step = [sl.step for sl in s[:dim]]
        else:
            start = step = stop = None
        if no_reg:
            v = absolute_grid(v[s], voxel_size=voxel_size)
        else:
            v = utils.fast_movedim(v, -1, -dim-1)
            v = spconv(v, ker, start=start, stop=stop, step=step, dim=dim, **fdopt)
            v = utils.fast_movedim(v, -dim-1, -1)
        return v

    # diagonal of the regulariser
    smo = regulariser_grid_diag(dim, absolute=absolute, membrane=membrane,
                                bending=bending, lame=lame,
                                voxel_size=voxel_size, bound=bound, **backend)
    hessian_smo = hessian.clone()
    hessian_smo[..., :dim] += smo

    forward = ((lambda x, s=Ellipsis: (x[s] * hessian[s]).add_(regulariser(x, s))) if is_diag else
               (lambda x, s=Ellipsis: sym_matvec(hessian[s], x[s]).add_(regulariser(x, s))))
    precond = ((lambda x, s=Ellipsis: x[s] / hessian_smo[s]) if is_diag else
               (lambda x, s=Ellipsis: sym_solve(hessian_smo[s], x[s], fallback=True)))

    if no_reg:
        # no spatial regularisation: we can use a closed-form
        result = precond(gradient)
    else:
        prm = dict(max_iter=max_iter, verbose=verbose, stop=stop,
                   tolerance=tolerance)
        if optim == 'relax':
            prm['scheme'] = (3 if bending else
                             2 if any(lame) else
                             'checkerboard')
            prm['dim'] = dim
            prm['mode'] = 2
        optim = getattr(optimizers, optim)
        prm['verbose'] = False
        result = optim(forward, gradient, precond=precond, **prm)
    return result


def solve_field_kernel(hessian, gradient, dim=None,
                       absolute=0, membrane=0, bending=0, factor=1,
                       voxel_size=1, bound='dct2',
                       optim='relax', max_iter=16, tolerance=1e-5, stop='max_gain',
                       verbose=False):
    """Solve a positive-definite linear system of the form (H + L)v = g

    Notes
    -----
    .. This function is specialized for multichannel displacement fields.
    .. This function uses preconditioned gradient descent
       (Conjugate Gradient or Gauss-Seidel) at a single resolution.
    .. This function implements the regularizer using a sparse convolution.

    Inputs
    ------
    hessian : (..., K2, *spatial) tensor, with K2 in {1, K, K*(K+1)//2}
    gradient : (..., K, *spatial) tensor
    dim : int, default=gradient.dim()-1

    Regularization
    --------------
    absolute : float, default=0
    membrane : float, default=0
    bending : float, default=0
    factor : [sequence of] float, default=1
    voxel_size : float or sequence[float], default=1
    bound : str, default='dct2'

    Optimization
    ------------
    optim : {'cg', 'relax'}, default='cg'
    max_iter : int, default=16
    tolerance : float, default=1e-5
    stop : {'diff', 'gain', 'max_gain'}, default='max_gain'
    verbose : int, default=0

    Returns
    -------
    solution : (..., K, *spatial) tensor

    """
    if not (membrane or bending):
        return solve_field_closedform(hessian, gradient,
                                      absolute=absolute, factor=factor)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = dim or (gradient.dim() - 1)
    voxel_size = utils.make_vector(voxel_size, dim, **backend)
    is_diag = hessian.shape[-1] in (1, gradient.shape[-1])

    nb_prm = gradient.shape[-dim-1]
    no_reg = not (membrane or bending)
    if not no_reg:
        ker = regulariser_kernel(dim, absolute=absolute, membrane=membrane,
                                 bending=bending, factor=factor,
                                 voxel_size=voxel_size, **backend)

    gradient = utils.fast_movedim(gradient, -dim - 1, -1)
    hessian = utils.fast_movedim(hessian, -dim-1, -1)

    # regulariser
    def regulariser(v, s=Ellipsis):
        if s and s is not Ellipsis:
            if s[0] is Ellipsis:
                s = s[1:]
            start = [sl.start for sl in s[:dim]]
            stop = [sl.stop for sl in s[:dim]]
            step = [sl.step for sl in s[:dim]]
        else:
            start = step = stop = None
        v = utils.fast_movedim(v, -1, -dim-1)
        if no_reg:
            v = _absolute(v[s])
        else:
            v = spconv(v, ker, start=start, stop=stop, step=step, dim=dim,
                       bound=bound)
        v = utils.fast_movedim(v, -dim-1, -1)
        return v

    # diagonal of the regulariser
    center = [s//2 for s in ker.shape[-dim:]]
    smo = ker[(Ellipsis, *center)]

    if is_diag:
        hessian_smo = hessian + smo
    else:
        hessian_smo = hessian.clone()
        hessian_smo[..., :nb_prm].add_(smo)

    def s2h(s):
        # do not slice if hessian_smo is constant across space
        if s is Ellipsis:
            return s
        if all(sz == 1 for sz in hessian_smo.shape[-dim-1:-1]):
            return Ellipsis
        return s

    if is_diag:
        def forward(x, s=Ellipsis):
            x = x[s] * hessian[s2h(s)] + regulariser(x, s)
            return x
        def precond(x, s=Ellipsis):
            x = x[s] / hessian_smo[s2h(s)]
            return x
    else:
        def forward(x, s=Ellipsis):
            x = sym_matvec(hessian[s2h(s)], x[s]) + regulariser(x, s)
            return x
        def precond(x, s=Ellipsis):
            x = sym_solve(hessian_smo[s2h(s)], x[s], fallback=True)
            return x
    if precond is False:
        precond = lambda x, s=Ellipsis: x

    if no_reg:
        # no spatial regularisation: we can use a closed-form
        result = precond(gradient)
    else:
        prm = dict(max_iter=max_iter, verbose=verbose, stop=stop,
                   tolerance=tolerance)
        if optim == 'relax':
            prm['scheme'] = (3 if bending else
                             'checkerboard')
            prm['mode'] = 2
            prm['dim'] = dim
        optim = getattr(optimizers, optim)
        prm['verbose'] = False
        result = optim(forward, gradient, precond=precond, **prm)

    result = utils.fast_movedim(result, -1, -dim-1)
    return result


# aliases for backward compatibility
solve_grid_sym = solve_grid
solve_field_sym = solve_field


# ======================================================================
#                       Closed form solvers
# ======================================================================
# These solvers can only be used if no spatial regularization (membrane,
# bending) is used.


def solve_field_closedform(hessian, gradient, weights=None, dim=None,
                           absolute=0, factor=1):
    """Solve a positive-definite linear system of the form (H + I)x = g

    Notes
    -----
    .. This function is specialized for multi-channel vector fields.
    .. This function only supports non-spatial regularization.
    .. This function solves the system in closed form.

    Inputs
    ------
    hessian : (..., K2, *spatial) tensor, with K2 in {1, K, K*(K+1)//2}
    gradient : (..., K, *spatial) tensor
    weights : [dict of] (..., 1|K, *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending'}
        Else: the same weight map is shared across penalties.
    dim : int, default=gradient.dim()-1

    Regularization
    --------------
    absolute : float, default=0
    factor : [sequence of] float, default=1

    Returns
    -------
    solution : (..., K, *spatial) tensor

    """

    dim = dim or (gradient.dim() - 1)
    if c_solvers and _c_supports(weights):
        return c_solvers.c_precond(
            gradient, weights, hessian, dim, absolute, factor=factor)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = dim or gradient.dim() - 1
    nb_prm = gradient.shape[-dim-1]
    is_diag = hessian.shape[-dim-1] in (1, gradient.shape[-dim-1])

    C = gradient.shape[-dim-1]
    CC = hessian.shape[-dim-1]
    if CC == 2*C - 1:
        matsolve = estatics_solve
    else:
        matsolve = partial(sym_solve, fallback=True)
    matdiag = lambda x, d: x[..., :d]

    factor = utils.make_vector(factor, nb_prm, **backend)
    pad_spatial = (Ellipsis,) + (None,) * dim
    factor = factor[pad_spatial]

    if isinstance(weights, dict):
        weights = weights.get('absolute', None)
    has_weights = weights is not None

    if absolute:
        hessian = hessian.clone()
        hessian_diag = matdiag(hessian.transpose(-dim-1, -1), nb_prm).transpose(-dim-1, -1)
        if has_weights:
            hessian_diag.addcmul_(weights, absolute*factor)
        else:
            hessian_diag.add_(absolute*factor)

    if is_diag:
        return gradient / hessian
    else:
        def solve(h, x):
            h = h.transpose(-dim-1, -1)
            x = x.transpose(-dim-1, -1)
            x = matsolve(h, x)
            x = x.transpose(-dim-1, -1)
            return x

        return solve(hessian, gradient)


def solve_grid_closedform(hessian, gradient, weights=None,
                          absolute=0, voxel_size=1, factor=1):
    """Solve a positive-definite linear system of the form (H + I)x = g

    Notes
    -----
    .. This function is specialized for multi-channel vector fields.
    .. This function only supports non-spatial regularization.
    .. This function solves the system in closed form.

    Inputs
    ------
    hessian : (..., *spatial, D*(D+1)//2) tensor
    gradient : (..., *spatial, D) tensor
    weights : [dict of] (..., *spatial) tensor, optional
        If a dict: keys must be in {'absolute', 'membrane', 'bending', 'lame'}
        Else: the same weight map is shared across penalties.

    Regularization
    --------------
    absolute : float, default=0
    factor : float, default=1

    Returns
    -------
    solution : (..., *spatial, D) tensor

    """
    if c_solvers and _c_supports(weights):
        return c_solvers.c_precond_grid(
            gradient, weights, hessian, absolute, factor=factor,
            voxel_size=voxel_size)

    backend = dict(dtype=hessian.dtype, device=hessian.device)
    dim = gradient.shape[-1]
    nb_prm = dim
    is_diag = hessian.shape[-1] in (1, gradient.shape[-1])

    voxel_size = utils.make_vector(voxel_size, nb_prm, **backend)
    factor = factor * voxel_size.square()

    if isinstance(weights, dict):
        weights = weights.get('absolute', None)
    has_weights = weights is not None

    if absolute:
        hessian = hessian.clone()
        hessian_diag = utils.slice_tensor(hessian, slice(nb_prm), -dim - 1)
        if has_weights:
            hessian_diag.addcmul_(weights.unsqueeze(-1), absolute*factor)
        else:
            hessian_diag.add_(absolute*factor)

    if is_diag:
        return gradient / hessian
    else:
        return sym_solve(hessian, gradient)
