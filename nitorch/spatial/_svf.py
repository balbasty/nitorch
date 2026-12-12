"""Integrate stationary velocity fields."""

from ._grid import grid_pull, grid_push, identity_grid, grid_jacobian
from . import _metal_svf
from nitorch.core import utils, py, linalg
from nitorch.core.jit_policy import maybe_jit
import torch


__all__ = ['exp', 'exp_forward', 'exp_backward']


def exp(vel, inverse=False, steps=8, interpolation='linear', bound='dft',
        displacement=False, anagrad=False):
    """Exponentiate a stationary velocity field by scaling and squaring.

    Parameters
    ----------
    vel : ([batch], *spatial, dim) tensor
        Stationary velocity field.
    inverse : bool, default=False
        Generate the inverse transformation instead of the forward.
    steps : int, default=8
        Number of scaling and squaring steps
        (corresponding to 2**steps integration steps).
    interpolation : {0..7}, default=1
        Interpolation order
    bound : str, default='dft'
        Boundary conditions
    displacement : bool, default=False
        Return a displacement field rather than a transformation field
    anagrad : bool, default=False
        Use analytical gradients rather than autodiff gradients in
        the backward pass. Should be more memory efficient and (maybe)
        faster.

    Returns
    -------
    grid : ([batch], *spatial, dim) tensor
        Exponentiated tranformation

    """
    exp_fn = _Exp.apply if anagrad else exp_forward
    return exp_fn(vel, inverse, steps, interpolation, bound, displacement)


def exp_forward(vel, inverse=False, steps=8, interpolation='linear',
                bound='dft', displacement=False, jacobian=False,
                _anagrad=False):
    """Exponentiate a stationary velocity field by scaling and squaring.

    This function always uses autodiff in the backward pass.
    It can also compute Jacobian fields on the fly.

    Parameters
    ----------
    vel : ([batch], *spatial, dim) tensor
        Stationary velocity field.
    inverse : bool, default=False
        Generate the inverse transformation instead of the forward.
    steps : int, default=8
        Number of scaling and squaring steps
        (corresponding to 2**steps integration steps).
    interpolation : {0..7}, default=1
        Interpolation order
    bound : str, default='dft'
        Boundary conditions
    displacement : bool, default=False
        Return a displacement field rather than a transformation field

    Returns
    -------
    grid : ([batch], *spatial, dim) tensor
        Exponentiated tranformation

    """
    backend = utils.backend(vel)
    # one pass: negate or copy and divide by 2**steps at once (a power of two
    # divides exactly, so this equals the two-step version bit for bit)
    vel = (-vel if inverse else vel) / (2**steps)

    # Precompute identity + aliases
    dim = vel.shape[-1]
    spatial = vel.shape[-1-dim:-1]
    # the Metal squaring needs no identity and a displacement is returned as is
    metal_steps = (not jacobian
                   and _metal_svf.can_square(vel, bound, interpolation))
    id = (None if metal_steps and displacement
          else identity_grid(spatial, **backend))
    jac = torch.eye(dim, **backend).expand([*vel.shape[:-1], dim, dim])
    opt = {'interpolation': interpolation, 'bound': bound}

    if not _anagrad and vel.requires_grad:
        iadd = lambda x, y: x.add(y)
    else:
        iadd = lambda x, y: x.add_(y)

    # On mps, each squaring step is one fused Metal kernel (same operations)
    for i in range(steps if metal_steps else 0):
        vel = _metal_svf.square_step(vel)
    for i in range(0 if metal_steps else steps):
        if jacobian:
            jac = _composition_jac(jac, vel, type='displacement', identity=id)
        vel = iadd(vel, _pull_vel(vel, id + vel, **opt))

    if not displacement:
        vel += id
    return (vel, jac) if jacobian else vel


@maybe_jit
def _jhj1(jac, hess):
    # type: (Tensor, Tensor) -> Tensor
    # jac should be ordered as (D, B, *spatial)
    # hess should be ordered as (D, D, B, *spatial)
    return jac[0, 0] * jac[0, 0] * hess[0]


@maybe_jit
def _jhj2(jac, hess):
    # type: (Tensor, Tensor) -> Tensor
    # jac should be ordered as (D, B, *spatial)
    # hess should be ordered as (D, D, B, *spatial)
    out = torch.empty_like(hess)
    h00 = hess[0]
    h11 = hess[1]
    h01 = hess[2]
    j00 = jac[0, 0]
    j01 = jac[0, 1]
    j10 = jac[1, 0]
    j11 = jac[1, 1]
    out[0] = j00 * j00 * h00 + j01 * j01 * h11 + 2 * j00 * j01 * h01
    out[1] = j10 * j10 * h00 + j11 * j11 * h11 + 2 * j10 * j11 * h01
    out[2] = j00 * j10 * h00 + j01 * j11 * h11 + (j01 * j10 + j00 * j11) * h01
    return out


@maybe_jit
def _jhj3(jac, hess):
    # type: (Tensor, Tensor) -> Tensor
    # jac should be ordered as (D, B, *spatial)
    # hess should be ordered as (D, D, B, *spatial)
    out = torch.empty_like(hess)
    h00 = hess[0]
    h11 = hess[1]
    h22 = hess[2]
    h01 = hess[3]
    h02 = hess[4]
    h12 = hess[5]
    j00 = jac[0, 0]
    j01 = jac[0, 1]
    j02 = jac[0, 2]
    j10 = jac[1, 0]
    j11 = jac[1, 1]
    j12 = jac[1, 2]
    j20 = jac[2, 0]
    j21 = jac[2, 1]
    j22 = jac[2, 2]
    out[0] = h00 * j00 * j00 + 2 * h01 * j00 * j01 + 2 * h02 * j00 * j02 + h11 * j01 * j01 + 2 * h12 * j01 * j02 + h22 * j02 * j02
    out[1] = h00 * j10 * j10 + 2 * h01 * j10 * j11 + 2 * h02 * j10 * j12 + h11 * j11 * j11 + 2 * h12 * j11 * j12 + h22 * j12 * j12
    out[2] = h00 * j20 * j20 + 2 * h01 * j20 * j21 + 2 * h02 * j20 * j22 + h11 * j21 * j21 + 2 * h12 * j21 * j22 + h22 * j22 * j22
    out[3] = j10 * (h00 * j00 + h01 * j01 + h02 * j02) + j11 * (h01 * j00 + h11 * j01 + h12 * j02) + j12 * (h02 * j00 + h12 * j01 + h22 * j02)
    out[4] = j20 * (h00 * j00 + h01 * j01 + h02 * j02) + j21 * (h01 * j00 + h11 * j01 + h12 * j02) + j22 * (h02 * j00 + h12 * j01 + h22 * j02)
    out[5] = j20 * (h00 * j10 + h01 * j11 + h02 * j12) + j21 * (h01 * j10 + h11 * j11 + h12 * j12) + j22 * (h02 * j10 + h12 * j11 + h22 * j12)
    return out


def _jhj(jac, hess):
    """J*H*J', where H is symmetric and stored sparse"""

    # Matlab symbolic toolbox
    #
    # 2D:
    # out[00] = h00*j00^2 + h11*j01^2 + 2*h01*j00*j01
    # out[11] = h00*j10^2 + h11*j11^2 + 2*h01*j10*j11
    # out[01] = h00*j00*j10 + h11*j01*j11 + h01*(j01*j10 + j00*j11)
    #
    # 3D:
    # out[00] = h00*j00^2 + 2*h01*j00*j01 + 2*h02*j00*j02 + h11*j01^2 + 2*h12*j01*j02 + h22*j02^2
    # out[11] = h00*j10^2 + 2*h01*j10*j11 + 2*h02*j10*j12 + h11*j11^2 + 2*h12*j11*j12 + h22*j12^2
    # out[22] = h00*j20^2 + 2*h01*j20*j21 + 2*h02*j20*j22 + h11*j21^2 + 2*h12*j21*j22 + h22*j22^2
    # out[01] = j10*(h00*j00 + h01*j01 + h02*j02) + j11*(h01*j00 + h11*j01 + h12*j02) + j12*(h02*j00 + h12*j01 + h22*j02)
    # out[02] = j20*(h00*j00 + h01*j01 + h02*j02) + j21*(h01*j00 + h11*j01 + h12*j02) + j22*(h02*j00 + h12*j01 + h22*j02)
    # out[12] = j20*(h00*j10 + h01*j11 + h02*j12) + j21*(h01*j10 + h11*j11 + h12*j12) + j22*(h02*j10 + h12*j11 + h22*j12)

    dim = jac.shape[-1]
    hess = utils.movedim(hess, -1, 0)
    jac = utils.movedim(jac, [-2, -1], [0, 1])
    if dim == 1:
        out = _jhj1(jac, hess)
    elif dim == 2:
        out = _jhj2(jac, hess)
    elif dim == 3:
        out = _jhj3(jac, hess)
    out = utils.movedim(out, 0, -1)
    return out


def _disp_jacobian(disp, bound='dft', out=None):
    """Jacobian of the transformation `Id + disp` (central differences).

    Same as `grid_jacobian(disp, bound=bound, type='disp')`. With circular
    boundaries, it is computed axis by axis into `out` (allocated if not
    provided), which avoids the temporaries of the generic path.
    """
    if bound not in ('dft', 'circular', 'wrap'):
        return grid_jacobian(disp, bound=bound, type='disp')
    dim = disp.shape[-1]
    if out is None:
        out = disp.new_empty([*disp.shape, dim])
    for d in range(dim):
        axis = d - dim - 1
        torch.sub(disp.roll(-1, axis), disp.roll(1, axis), out=out[..., d])
        out[..., d].mul_(0.5)
    torch.diagonal(out, 0, -1, -2).add_(1)
    return out


def exp_backward(vel, *gradhess, inverse=False, steps=8,
                 interpolation='linear', bound='dft', rotate_grad=False):
    """Backward pass of SVF exponentiation.

    This should be much more memory-efficient than the autograd pass
    as we don't have to store intermediate grids.

    I am using DARTEL's derivatives (from the code, not the paper).
    From what I get, it corresponds to pushing forward the gradient
    (computed in observation space) recursively while squaring the
    (inverse) transform.
    Remember that the push forward of g by phi is
                    |iphi| iphi' * g(iphi)
    where iphi is the inverse of phi. We could also have implemented
    this operation as: inverse(phi)' * push(g, phi), since
    push(g, phi) \approx |iphi| g(iphi). It has the advantage of using
    push rather than pull, which might preserve better positive-definiteness
    of the Hessian, but requires the inversion of (potentially ill-behaved)
    Jacobian matrices.

    Note that gradients must first be rotated using the Jacobian of
    the exponentiated transform so that the denominator refers to the
    initial velocity (we want dL/dV0, not dL/dPsi).
    THIS IS NOT DONE INSIDE THIS FUNCTION YET (see _dartel).

    Parameters
    ----------
    vel : (..., *spatial, dim) tensor
        Velocity
    grad : (..., *spatial, dim) tensor
        Gradient with respect to the output grid
    hess : (..., *spatial, dim*(dim+1)//2) tensor, optional
        Symmetric hessian with respect to the output grid.
    inverse : bool, default=False
        Whether the grid is an inverse
    steps : int, default=8
        Number of scaling and squaring steps
    interpolation : str or int, default='linear'
    bound : str, default='dft'
    rotate_grad : bool, default=False
        If True, rotate the gradients using the Jacobian of exp(vel).

    Returns
    -------
    grad : (..., *spatial, dim) tensor
        Gradient with respect to the SVF
    hess : (..., *spatial, dim*(dim+1)//2) tensor, optional
        Approximate (block diagonal) Hessian with respect to the SVF

    """
    grad, *gradhess = gradhess
    has_hess = len(gradhess) > 0
    hess = gradhess[0] if has_hess else None

    opt = dict(bound=bound, interpolation=interpolation)
    dim = vel.shape[-1]
    shape = vel.shape[-dim-1:-1]

    if rotate_grad:
        # It forces us to perform a forward exponentiation, which
        # is a bit annoying...
        # Maybe save the Jacobian after the forward pass? But it take space
        _, jac = exp_forward(vel.clone(), jacobian=True, steps=steps,
                             displacement=True, **opt, _anagrad=True)
        jac = jac.transpose(-1, -2)
        grad = linalg.matvec(jac, grad)
        if hess is not None:
            hess = _jhj(jac, hess)
        del jac

    scale = 1 / ((-1 if not inverse else 1) * (2**steps))
    # On mps, the setup (scaling, Jacobian, rotation of the gradient) and
    # each step below are fused Metal kernels (same operations)
    metal_steps = _metal_svf.can_use(vel, grad, hess, bound, interpolation)
    if metal_steps and _metal_svf.SETUP_ENABLED:
        vel, grad = _metal_svf.backward_setup(vel, grad, scale)
    else:
        id = identity_grid(shape, **utils.backend(vel))
        vel = vel.clone()
        vel /= (-1 if not inverse else 1) * (2**steps)
        jacbuf = _disp_jacobian(vel, bound)
        jac = jacbuf

        # rotate gradient a bit so that when steps == 0, we get the same
        # gradients as the smalldef case
        ijac = 2 * torch.eye(dim, dtype=jac.dtype, device=jac.device) - jac
        grad = linalg.small_solve(ijac.transpose(-1, -2), grad)
        del ijac

    for step in range(steps if metal_steps else 0):
        vel, grad, hess = _metal_svf.backward_step(vel, grad, hess)

    for step in range(0 if metal_steps else steps):
        if step:
            # Jacobian of the squared displacement, by finite differences
            # (rather than composing the Jacobians, which requires pulling
            # all D*D components: same quantity, cheaper)
            jac = _disp_jacobian(vel, bound, out=jacbuf)
        # Volume change of the push forward: |det|. The Jacobian is that of
        # the squared field (finite differences), whose determinant is
        # negative where the field folds; a signed weight would make the
        # Hessian indefinite there.
        det = linalg.small_det(jac).abs_()
        jac = jac.transpose(-1, -2)
        grid = id + vel
        grad0 = grad
        grad = _pull_vel(grad, grid, **opt)      # \
        grad = linalg.small_matvec(jac, grad)          # | push forward
        grad *= det[..., None]                   # /
        grad += grad0                            # add all scales (SVF)
        if hess is not None:
            hess0 = hess
            hess = _pull_vel(hess, grid, **opt)
            hess = _jhj(jac, hess)
            hess *= det[..., None]
            hess += hess0
        del jac, det
        # squaring
        vel += _pull_vel(vel, grid, **opt)
        del grid

    if inverse:
        grad.neg_()

    grad /= (2**steps)
    if hess is not None:
        hess /= (2**steps)

    return (grad, hess) if has_hess else grad


class _Exp(torch.autograd.Function):

    @staticmethod
    def forward(ctx, vel, inverse, steps, interpolation, bound, displacement):
        if vel.requires_grad:
            ctx.save_for_backward(vel)
            ctx.args = {'steps': steps, 'inverse': inverse,
                        'interpolation': interpolation, 'bound': bound}
        return exp_forward(vel, inverse, steps, interpolation, bound,
                           displacement, _anagrad=True)

    @staticmethod
    def backward(ctx, grad):
        vel, = ctx.saved_tensors
        grad = exp_backward(vel, grad,
                            steps=ctx.args['steps'],
                            inverse=ctx.args['inverse'],
                            interpolation=ctx.args['interpolation'],
                            bound=ctx.args['bound'],
                            rotate_grad=True)
        return (grad,) + (None,)*5


def _pull_vel(vel, grid, *args, **kwargs):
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
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = grid.shape[-1]
    vel = utils.movedim(vel, -1, -dim-1)
    vel_no_batch = vel.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if vel_no_batch:
        vel = vel[None]
    if grid_no_batch:
        grid = grid[None]
    if _can_use_grid_sample(vel, grid, args, kwargs):
        vel = _pull_dft_linear_grid_sample(vel, grid)
    else:
        vel = grid_pull(vel, grid, *args, **kwargs)
    vel = utils.movedim(vel, -dim-1, -1)
    if vel_no_batch and grid_no_batch:
        vel = vel[0]
    return vel


def _can_use_grid_sample(vel, grid, args, kwargs):
    """True for a linear pull with the dft boundary on mps, in 2D or 3D.

    On mps the general grid_pull launches many small kernels; torch's
    grid_sample does the same interpolation in one (exp_backward at
    61x73x61: 167 -> 76 ms per call). On the CPU grid_pull is kept.
    """
    if vel.device.type != 'mps' or args:
        return False
    if set(kwargs) - {'bound', 'interpolation', 'extrapolate'}:
        return False
    is_linear = kwargs.get('interpolation', 'linear') in ('linear', 1)
    return (kwargs['bound'] == 'dft' and is_linear
            and kwargs['extrapolate'] is True and grid.shape[-1] in (2, 3))


def _pull_dft_linear_grid_sample(vel, grid):
    """Linear pull with circular (dft) boundary through grid_sample.

    vel: (batch, channels, *spatial); grid: (batch, *out, dim), voxel
    coordinates. Each coordinate is wrapped into [0, n) and the input is
    padded circularly by one voxel at the upper end, so the two neighbours
    are floor(x) mod n and floor(x) + 1 mod n, as in grid_pull.
    """
    dim = grid.shape[-1]
    if vel.shape[0] != grid.shape[0]:
        batch = max(vel.shape[0], grid.shape[0])
        vel = vel.expand(batch, *vel.shape[1:])
        grid = grid.expand(batch, *grid.shape[1:])
    size = vel.shape[-dim:]
    padded = torch.nn.functional.pad(vel, (0, 1) * dim, mode='circular')
    normalised = []
    for d in range(dim):
        # with align_corners=True, -1 and 1 are the centres of voxels 0 and n
        normalised.append(torch.remainder(grid[..., d], size[d]) * (2.0 / size[d]) - 1)
    normalised = torch.stack(normalised[::-1], -1)   # grid_sample wants (x, y, z) reversed
    return torch.nn.functional.grid_sample(padded, normalised, mode='bilinear',
                                           padding_mode='border', align_corners=True)


def _push_vel(vel, grid, *args, **kwargs):
    """Push a velocity/grid/displacement field.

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
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = grid.shape[-1]
    vel = utils.movedim(vel, -1, -dim-1)
    vel_no_batch = vel.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if vel_no_batch:
        vel = vel[None]
    if grid_no_batch:
        grid = grid[None]
    vel = grid_push(vel, grid, *args, **kwargs)
    vel = utils.movedim(vel, -dim-1, -1)
    if vel_no_batch and grid_no_batch:
        vel = vel[0]
    return vel


def _pull_jac(jac, grid, **kwargs):
    """Interpolate a Jacobian field.

    Notes
    -----
    Defaults differ from grid_pull:
    - bound -> dft
    - extrapolate -> True

    Parameters
    ----------
    jac : ([batch], *spatial, ndim, ndim) tensor
        Jacobian matrix
    grid : ([batch], *spatial, ndim) tensor
        Transformation field
    kwargs : dict
        Options to ``grid_pull``

    Returns
    -------
    pulled_jac : ([batch], *spatial, ndim, ndim) tensor
        Velocity

    """
    kwargs.setdefault('bound', 'dft')
    kwargs.setdefault('extrapolate', True)
    dim = grid.shape[-1]

    jac = jac.reshape([*jac.shape[:-2], -1])
    jac = utils.movedim(jac, -1, -dim-1)
    jac_no_batch = jac.dim() == dim + 1
    grid_no_batch = grid.dim() == dim + 1
    if jac_no_batch:
        jac = jac[None]
    if grid_no_batch:
        grid = grid[None]
    jac = grid_pull(jac, grid, **kwargs)
    jac = utils.movedim(jac, -dim-1, -1)
    jac = jac.reshape([*jac.shape[:-1], dim, dim])
    if jac_no_batch and grid_no_batch:
        jac = jac[0]
    return jac


def _composition_jac(jac, rhs, lhs=None, type='grid', identity=None, **kwargs):
    """Jacobian of the composition `(lhs)o(rhs)`

    Parameters
    ----------
    jac : ([batch], *spatial, ndim, ndim) tensor
        Jacobian of input RHS transformation
    rhs : ([batch], *spatial, ndim) tensor
        RHS transformation
    lhs : ([batch], *spatial, ndim) tensor, default=`rhs`
        LHS small displacement
    kwargs : dict
        Options to ``grid_pull``

    Returns
    -------
    composed_jac : ([batch], *spatial, ndim, ndim) tensor
        Jacobian of composition

    """
    if lhs is None:
        lhs = rhs
    dim = rhs.shape[-1]
    backend = utils.backend(rhs)
    typer, typel = py.make_list(type, 2)
    jac_left = grid_jacobian(lhs, type=typel)
    if typer != 'grid':
        if identity is None:
            identity = identity_grid(rhs.shape[-dim-1:-1], **backend)
        rhs = rhs + identity
    jac_left = _pull_jac(jac_left, rhs)
    jac = torch.matmul(jac_left, jac)
    return jac
