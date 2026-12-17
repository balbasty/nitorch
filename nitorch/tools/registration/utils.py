"""Utility functions for registration algorithms.
Some (jg, jhj, affine_grid_backward) should maybe be moved to the `spatial`
module (?).
"""

from nitorch.core import py, utils, linalg
from nitorch import spatial
from nitorch.spatial import _metal_affine, _metal_affine_grad, _metal_jac, _metal_grid
from nitorch.spatial._affine import affine_del_homogeneous
import torch
from . import optim as optm


def wide_dtype(device):
    """Widest float type the device can hold: double, but single on a
    device that has no 64-bit floats (e.g. the Apple GPU, mps)."""
    return torch.double if utils.device_supports_dtype(device, torch.double) else torch.float32


def wide(x):
    """Cast a tensor to `wide_dtype` of its own device (replaces `.double()`)."""
    if not isinstance(x, torch.Tensor):     # a registration `Parameters`
        x = x.dat
    return x.to(wide_dtype(x.device))


def defaults_velocity(prm=None):
    if prm is None:
        prm = dict()
    # values from SPM shoot
    prm.setdefault('absolute', 1e-4)
    prm.setdefault('membrane', 1e-3)
    prm.setdefault('bending', 0.2)
    prm.setdefault('lame', (0.05, 0.2))
    prm.setdefault('voxel_size', 1.)
    return prm


def defaults_template(prm=None):
    if prm is None:
        prm = dict()
    # values from SPM shoot
    prm.setdefault('absolute', 1e-4)
    prm.setdefault('membrane', 0.08)
    prm.setdefault('bending', 0.8)
    prm.setdefault('voxel_size', 1.)
    return prm


def loadf(x):
    """Load data from disk if needed"""
    return x.fdata() if hasattr(x, 'fdata') else x


def savef(x, parent):
    """Save data to disk if needed"""
    if hasattr(parent, 'fdata'):
        parent[...] = x
    else:
        parent.copy_(x)


def smart_pull(image, grid, **kwargs):
    """spatial.grid_pull that accepts None grid"""
    if image is None or grid is None:
        return image
    return spatial.grid_pull(image, grid, **kwargs)


def smart_push(image, grid, **kwargs):
    """spatial.grid_push that accepts None grid"""
    if image is None or grid is None:
        return image
    return spatial.grid_push(image, grid, **kwargs)


def smart_exp(vel, **kwargs):
    """spatial.exp that accepts None vel"""
    if vel is not None:
        vel = spatial.exp(vel, **kwargs)
    return vel


def smart_pull_grid(vel, grid, type='disp', *args, **kwargs):
    """Interpolate a velocity/grid/displacement field.

    Notes
    -----
    Defaults differ from grid_pull:
    - bound -> dft
    - extrapolate -> True

    Parameters
    ----------
    vel : ([batch], *spatial, ndim) tensor
        Velocity
    grid : ([batch], *spatial, ndim) tensor
        Transformation field
    kwargs : dict
        Options to ``grid_pull``

    Returns
    -------
    pulled_vel : ([batch], *spatial, ndim) tensor
        Velocity

    """
    if grid is None or vel is None:
        return vel
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = vel.shape[-1]
    if type == 'grid':
        id = spatial.identity_grid(vel.shape[-dim-1:-1],  **utils.backend(vel))
        vel = vel - id
    vel = utils.movedim(vel, -1, -dim-1)
    vel_no_batch = vel.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if vel_no_batch:
        vel = vel[None]
    if grid_no_batch:
        grid = grid[None]
    vel = spatial.grid_pull(vel, grid, *args, **kwargs)
    vel = utils.movedim(vel, -dim-1, -1)
    if vel_no_batch:
        vel = vel[0]
    if type == 'grid':
        id = spatial.identity_grid(vel.shape[-dim-1:-1], **utils.backend(vel))
        vel += id
    return vel


def smart_pull_grid_composed(vel, grid, affine=None, **kwargs):
    """`smart_pull_grid(vel, grid) + grid`, followed by `affine_matvec(affine)`
    if an affine is given, in one Metal kernel on mps.

    This is the full warp of the registration: the displacement pulled at
    the right grid, plus that grid, then the left affine. The kernel reads
    and writes channels last and takes the same steps in the same order as
    the three calls, so the result is bit-identical; two copies of the field
    are saved.

    Returns None when the kernel does not apply (not mps, not float32, batch
    axes, not contiguous, not linear interpolation, ...): the caller then
    does the three calls itself.
    """
    if vel is None or grid is None:
        return None
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    kwargs.setdefault('interpolation', 1)
    if set(kwargs) - {'bound', 'extrapolate', 'interpolation'}:
        return None
    if not _metal_grid.can_use_field_composed(
            vel, grid, kwargs['interpolation'], kwargs['bound'],
            kwargs['extrapolate']):
        return None
    rows = None
    if affine is not None:
        rows = affine_del_homogeneous(affine).to(
            dtype=vel.dtype, device=vel.device)
        if (tuple(rows.shape) != (3, 4) or rows.dtype != torch.float32
                or (torch.is_grad_enabled() and rows.requires_grad)):
            return None
    return _metal_grid.pull_field_composed(
        vel, grid, kwargs['bound'], kwargs['extrapolate'], rows)


def smart_pull_jac(jac, grid, *args, **kwargs):
    """Interpolate a jacobian field.

    Notes
    -----
    Defaults differ from grid_pull:
    - bound -> dft
    - extrapolate -> True

    Parameters
    ----------
    jac : ([batch], *spatial_in, ndim, ndim) tensor
        Jacobian field
    grid : ([batch], *spatial_out, ndim) tensor
        Transformation field
    kwargs : dict
        Options to ``grid_pull``

    Returns
    -------
    pulled_jac : ([batch], *spatial_out, ndim) tensor
        Jacobian field

    """
    if grid is None or jac is None:
        return jac
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = jac.shape[-1]
    jac = jac.reshape([*jac.shape[:-2], dim*dim])  # collapse matrix
    jac = utils.movedim(jac, -1, -dim - 1)
    jac_no_batch = jac.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if jac_no_batch:
        jac = jac[None]
    if grid_no_batch:
        grid = grid[None]
    jac = spatial.grid_pull(jac, grid, *args, **kwargs)
    jac = utils.movedim(jac, -dim - 1, -1)
    jac = jac.reshape([*jac.shape[:-1], dim, dim])
    if jac_no_batch:
        jac = jac[0]
    return jac


def smart_push_grid(vel, grid, *args, **kwargs):
    """Push a velocity/grid/displacement field.

    Notes
    -----
    Defaults differ from grid_push:
    - bound -> dft
    - extrapolate -> True

    Parameters
    ----------
    vel : ([batch], *spatial, ndim) tensor
        Velocity
    grid : ([batch], *spatial, ndim) tensor
        Transformation field
    kwargs : dict
        Options to ``grid_pull``

    Returns
    -------
    pulled_vel : ([batch], *spatial, ndim) tensor
        Velocity

    """
    if grid is None or vel is None:
        return vel
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = vel.shape[-1]
    vel = utils.movedim(vel, -1, -dim-1)
    vel_no_batch = vel.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if vel_no_batch:
        vel = vel[None]
    if grid_no_batch:
        grid = grid[None]
    vel = spatial.grid_push(vel, grid, *args, **kwargs)
    vel = utils.movedim(vel, -dim-1, -1)
    if vel_no_batch and grid_no_batch:
        vel = vel[0]
    return vel


def make_optim_grid(optim, lr=None, sub_iter=None, kernel=None, **prm):
    """Prepare optimizer for displacement/velocity"""
    correct_keys = ('absolute', 'membrane', 'bending', 'lame',
                    'factor', 'voxel_size')
    prm = {k: prm[k] for k in prm if k in correct_keys}

    optim = (optm.GradientDescent() if optim == 'gd' else
             optm.Momentum() if optim == 'momentum' else
             optm.Nesterov() if optim == 'nesterov' else
             optm.OGM() if optim == 'ogm' else
             optm.GridCG(max_iter=sub_iter, **prm) if optim == 'cg' else
             optm.GridRelax(max_iter=sub_iter, **prm) if optim == 'relax' else
             optm.GridJacobi(max_iter=sub_iter, **prm) if optim == 'jacobi' else
             optm.GridNesterov(max_iter=sub_iter, **prm) if optim.startswith('gnnesterov') else
             optim)
    if lr:
        optim.lr = lr
    if kernel is not None and hasattr(optim, 'preconditioner'):
        optim.preconditioner = lambda x: spatial.greens_apply(x, kernel)
    return optim


def make_optim_field(optim, lr=None, sub_iter=None, kernel=None, **prm):
    """Prepare optimizer for vector field"""
    correct_keys = ('absolute', 'membrane', 'bending', 'factor', 'voxel_size')
    prm = {k: prm[k] for k in prm if k in correct_keys}

    optim = (optm.GradientDescent() if optim == 'gd' else
             optm.Momentum() if optim == 'momentum' else
             optm.Nesterov() if optim == 'nesterov' else
             optm.OGM() if optim == 'ogm' else
             optm.FieldCG(max_iter=sub_iter, **prm) if optim == 'cg' else
             optm.FieldRelax(max_iter=sub_iter, **prm) if optim == 'relax' else
             optim)
    if lr:
        optim.lr = lr
    if kernel is not None and hasattr(optim, 'preconditioner'):
        optim.preconditioner = lambda x: spatial.greens_apply(x, kernel)
    return optim


def make_iteroptim_grid(optim, lr=None, ls=None, max_iter=None, sub_iter=None,
                        kernel=None, **prm):
    """Prepare iterative optimizer for displacement/velocity"""
    if optim == 'lbfgs':
        optim = optm.LBFGS(max_iter=max_iter)
    else:
        optim = make_optim_grid(optim, lr=lr, sub_iter=sub_iter,
                                kernel=kernel, **prm)
    if not hasattr(optim, 'iter'):
        optim = optm.IterateOptim(optim, max_iter=max_iter, ls=ls)
    return optim


def make_optim_affine(optim, lr=None):
    """Prepare optimizer for affine matrices"""

    optim = (optm.GradientDescent() if optim == 'gd' else
             optm.Momentum() if optim == 'momentum' else
             optm.Nesterov() if optim == 'nesterov' else
             optm.OGM() if optim == 'ogm' else
             optm.GaussNewton() if optim == 'gn' else
             optim)
    if lr:
        optim.lr = lr
    return optim


def make_iteroptim_affine(optim, lr=None, ls=None, max_iter=None):
    """Prepare iterative optimizer for displacement/velocity"""
    if optim == 'lbfgs':
        optim = optm.LBFGS(max_iter=max_iter)
    else:
        optim = make_optim_affine(optim, lr=lr)
    if not hasattr(optim, 'iter'):
        optim = optm.IterateOptim(optim, max_iter=max_iter, ls=ls)
    return optim


#: Number of voxels processed at once by `affine_grid_backward`.
#: None: device-dependent default (see `_affine_grid_backward_chunk`).
AFFINE_GRID_BACKWARD_CHUNK = None


def _affine_grid_backward_chunk(device):
    """Default number of voxels per chunk in `affine_grid_backward`.

    - CPU: 2^18 was optimal with 1 to 4 threads on a 192^3 problem (2^14
      chunks pay the per-chunk overhead, 2^20 and more were 1.5-2x slower,
      likely because the chunk buffers no longer fit in cache). Each chunk
      is split across threads, so we keep ~2^16 voxels per thread, up to
      2^20 (not measured beyond 4 threads).
    - CUDA: 2^20 (not measured). A million voxels is enough to fill a
      GPU and keeps the chunk buffers to ~100 MB.
    """
    if AFFINE_GRID_BACKWARD_CHUNK:
        return int(AFFINE_GRID_BACKWARD_CHUNK)
    if torch.device(device).type == 'cuda':
        return 2 ** 20
    return min(max(2 ** 18, 2 ** 16 * torch.get_num_threads()), 2 ** 20)


def _identity_chunk(shape, start, stop, **backend):
    """Rows `start:stop` of the flattened identity grid of `shape`:
    (stop - start, dim) tensor of voxel coordinates."""
    idx = torch.arange(start, stop, device=backend.get('device'))
    coords = []
    for n in reversed(shape):
        coords.append(idx % n)
        idx = idx // n
    return torch.stack(coords[::-1], -1).to(**backend)


def _affine_grid_backward_chunked(grad, hess, grid, dim, shape, nvox, pairs):
    """The sums of `affine_grid_backward` by chunks of voxels, with torch ops:
    (g, hblocks) with g (B, dim, dim+1) and hblocks (B, len(pairs), dim+1,
    dim+1), None without `hess`."""
    backend = utils.backend(grad)
    grad = grad.reshape([-1, nvox, dim])
    if grid is not None:
        grid = grid.reshape([nvox, dim]).to(**backend)
    hblocks = None
    if hess is not None:
        hess = hess.reshape([-1, nvox, dim*(dim+1)//2])
        hblocks = grad.new_zeros([hess.shape[0], len(pairs), dim+1, dim+1])

    g = grad.new_zeros([grad.shape[0], dim, dim+1])
    chunk = _affine_grid_backward_chunk(grad.device)
    for start in range(0, nvox, chunk):
        stop = min(start + chunk, nvox)
        if grid is None:
            x = _identity_chunk(shape, start, stop, **backend)
        else:
            x = grid[start:stop]
        x = torch.cat([x, x.new_ones([len(x), 1])], -1)     # (n, dim+1)
        # (B, dim, n) @ (n, dim+1)
        g += grad[:, start:stop].transpose(-1, -2).matmul(x)
        if hess is not None:
            # (B, C, n, dim+1)^T @ (n, dim+1) -> (B, C, dim+1, dim+1)
            hx = hess[:, start:stop].transpose(-1, -2).unsqueeze(-1) * x
            hblocks += hx.transpose(-1, -2).matmul(x)
            del hx
    return g, hblocks


def affine_grid_backward(*grad_hess, grid=None):
    """Converts ∇ wrt dense displacement into ∇ wrt affine matrix

    g = affine_grid_backward(g, [grid=None])
    g, h = affine_grid_backward(g, h, [grid=None])

    Parameters
    ----------
    grad : (..., *spatial, dim) tensor
        Gradient with respect to a dense displacement.
    hess : (..., *spatial, dim*(dim+1)//2) tensor, optional
        Hessian with respect to a dense displacement.
    grid : (*spatial, dim) tensor, optional
        Coordinates the affine is applied to (default: identity grid)

    Returns
    -------
    grad : (..., dim, dim+1) tensor
        Gradient with respect to an affine matrix
    hess : (..., dim, dim+1, dim, dim+1) tensor, optional
        Hessian with respect to an affine matrix

    Notes
    -----
    With `X = [grid, 1]` (one row per voxel), the gradient is `grad^T X`
    and each block of the Hessian is `(X * hess[:, ik])^T X`, for the
    `dim*(dim+1)/2` unique components `ik` of the (symmetric) Hessian.
    Voxels are processed by chunks (see `_affine_grid_backward_chunk`), and
    the identity grid is built chunk by chunk, so that the extra memory
    is a few chunk-sized buffers.
    """
    has_hess = len(grad_hess) > 1
    grad, *hess = grad_hess
    hess = hess.pop(0) if hess else None
    del grad_hess

    dim = grad.shape[-1]
    shape = list(grad.shape[-dim-1:-1])
    batch = grad.shape[:-dim-1]
    nvox = py.prod(shape)
    # unique components of the symmetric Hessian, in storage order:
    # diagonal first, then the upper triangle, row by row
    pairs = [(i, i) for i in range(dim)]
    pairs += [(i, k) for i in range(dim) for k in range(i+1, dim)]
    if _metal_affine_grad.can_use(grad, hess, grid, dim):
        g, hblocks = _metal_affine_grad.apply(grad, hess, grid)
    else:
        g, hblocks = _affine_grid_backward_chunked(
            grad, hess, grid, dim, shape, nvox, pairs)

    g = g.reshape([*batch, dim, dim+1])
    if hess is None:
        return (g, None) if has_hess else g
    h = grad.new_empty([hblocks.shape[0], dim, dim+1, dim, dim+1])
    for c, (i, k) in enumerate(pairs):
        h[:, i, :, k, :] = hblocks[:, c]
        h[:, k, :, i, :] = hblocks[:, c].transpose(-1, -2)
    h = h.reshape([*batch, dim, dim+1, dim, dim+1])
    return g, h


def jacobian_chain(matrix, jac, vector):
    """`linalg.matvec(torch.matmul(matrix, jac).transpose(-1, -2), vector)`.

    matrix : (D, D) tensor, jac : (..., D, D) tensor, vector : (..., D)
    tensor. On mps (3D, float32) one kernel does it without the
    (..., D, D) intermediate.
    """
    # the gradient may carry leading axes of size 1 that `jac` lacks
    extra = vector.dim() - (jac.dim() - 1)
    if extra > 0 and all(size == 1 for size in vector.shape[:extra]):
        flat = vector.reshape(vector.shape[extra:])
        if _metal_affine.can_use_jacobian_chain(matrix, jac, flat):
            out = _metal_affine.jacobian_chain_metal(matrix, jac, flat)
            return out.reshape(vector.shape)
    if _metal_affine.can_use_jacobian_chain(matrix, jac, vector):
        return _metal_affine.jacobian_chain_metal(matrix, jac, vector)
    return linalg.matvec(torch.matmul(matrix, jac).transpose(-1, -2), vector)


def jg(jac, grad, dim=None):
    """Jacobian-gradient product: J*g

    Parameters
    ----------
    jac : (..., K, *spatial, D)
    grad : (..., K, *spatial)

    Returns
    -------
    new_grad : (..., *spatial, D)

    """
    if grad is None:
        return None
    dim = dim or (grad.dim() - 1)
    if _metal_jac.can_use(jac, grad, None, dim):
        return _metal_jac.apply(jac, grad, None, dim)[0]
    grad = utils.movedim(grad, -dim-1, -1)
    jac = utils.movedim(jac, -dim-2, -1)
    grad = linalg.matvec(jac, grad)
    return grad


def jg_jhj(jac, grad, hess, dim=None):
    """Both J*g and J*H*J' (see `jg` and `jhj`), in one pass on mps.

    Parameters
    ----------
    jac : (..., K, *spatial, D) tensor, or a `_metal_jac.DispJacobian`
        (the Jacobian of a displacement, computed inside the kernel on mps)
    grad : (..., K, *spatial) tensor or None
    hess : (..., 1|K|K*(K+1)//2, *spatial) tensor or None

    Returns
    -------
    new_grad : (..., *spatial, D) tensor or None
    new_hess : (..., *spatial, D*(D+1)//2) tensor or None

    """
    if grad is None and hess is None:
        return None, None
    if dim is None:
        dim = (grad if grad is not None else hess).dim() - 1
    if _metal_jac.can_use(jac, grad, hess, dim):
        return _metal_jac.apply(jac, grad, hess, dim)
    if isinstance(jac, _metal_jac.DispJacobian):
        jac = jac.dense()
    return jg(jac, grad, dim), jhj(jac, hess, dim)


def jhj(jac, hess, dim=0):
    """Jacobian-Hessian product: J*H*J', where H is symmetric and stored sparse

    The Hessian can be symmetric (K*(K+1)//2), diagonal (K) or
    a scaled identity (1).

    Parameters
    ----------
    jac : (..., K, *spatial, D)
    hess : (..., 1|K|K*(K+1)//2, *spatial)

    Returns
    -------
    new_hess : (..., *spatial, D*(D+1)//2)

    """
    if hess is None:
        return None
    dim = dim or (hess.dim() - 1)
    if _metal_jac.can_use(jac, None, hess, dim):
        return _metal_jac.apply(jac, None, hess, dim)[1]
    hess = utils.fast_movedim(hess, -dim-1, -1)
    jac = utils.fast_movedim(jac, -dim-2, -1)

    @torch.jit.script
    def _jhj(jac, hess):
        # type: (Tensor, Tensor) -> Tensor

        K = jac.shape[-1]
        D = jac.shape[-2]
        D2 = D*(D+1)//2

        if hess.shape[-1] == 1:
            hess = hess.expand(list(hess.shape[:-1]) + [K])
        is_diag = hess.shape[-1] == K
        out = hess.new_zeros(list(jac.shape[:-2]) + [D2])

        dacc = 0
        for d in range(D):
            doffset = (d+1)*D - dacc  # offdiagonal offset
            dacc += d+1
            # diagonal of output
            hacc = 0
            for k in range(K):
                hoffset = (k+1)*K - hacc
                hacc += k+1
                out[..., d] += hess[..., k] * jac[..., d, k].square()
                if not is_diag:
                    for i, l in enumerate(range(k+1, K)):
                        out[..., d] += 2 * hess[..., i+hoffset] * jac[..., d, k] * jac[..., d, l]
            # off diagonal of output
            for j, e in enumerate(range(d+1, D)):
                hacc = 0
                for k in range(K):
                    hoffset = (k+1)*K - hacc
                    hacc += k+1
                    out[..., j+doffset] += hess[..., k] * jac[..., d, k] * jac[..., e, k]
                    if not is_diag:
                        for i, l in enumerate(range(k+1, K)):
                            out[..., j+doffset] += hess[..., i+hoffset] * (jac[..., d, k] * jac[..., e, l] + jac[..., d, l] * jac[..., e, k])
        return out

    return _jhj(jac, hess)
