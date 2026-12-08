"""Jacobian modulation of warped images.

Some images are not invariant to a change of coordinates, and their
values must be transformed when they are warped:

* 'density': the image is a density (e.g., signal that is conserved
  when the image is deformed, like topup's EPI signal or tissue
  concentration in VBM): `W(x) = m(psi(x)) * |det J|`.
* 'distance': the image is a (Euclidean) distance map, in mm. Warping
  does not change the values but changes the geometry, so that the warped
  map is not the distance map of the warped structures: an affine with
  scale `s` divides all true (fixed space) distances by `s`, and
  registration can shrink the residual distances of the structures that
  have no counterpart for free. The distances are instead measured in
  fixed space, between `x` and the preimage of its closest moving point
  `p = psi(x) - D n` (with `n` the unit gradient of the distance map):
  `W(x) = D(psi(x)) * |J^{-1} n|` (in world units).
  This is the ICP (point-to-point) residual. It is an upper bound of the
  distance between `x` and the warped structures, so that it cannot be
  made small by a degenerate transformation without the true distance
  being small as well. (The point-to-plane distance `D / |J' n|`, which
  makes the warped map's gradient unit, is a lower bound: for curvilinear
  structures, strongly anisotropic transformations make it vanish.)
  Note that distance maps are extrapolated out of their field of view with
  the image's boundary condition: bounded extrapolations (replicated,
  mirrored) underestimate the true distances there, which the modulation
  does not compensate.

`J` is the Jacobian of the transformation from fixed to moving space, in
world units. Only the affine part of the transformation is used: the
nonlinear component is assumed close to the identity (and is regularised).
Therefore:

* in affine steps, the modulation depends on the parameters and its
  derivatives are included in the gradient and (Gauss-Newton) Hessian
  (see `affine_derivatives`);
* in nonlinear steps, the modulation is a constant factor `c` and the
  derivatives wrt the warped image are multiplied by `c` and `c**2`.

In both cases, the derivative of `grad m` (i.e., the curvature of the
moving image) is neglected, as in Gauss-Newton.

Evaluation space (`nitorch register @loss --space`): the modulation
belongs to the image that is warped. In fixed space (the default), the
moving image is warped by the forward transform, so that its
modulation (`@@mov --modulate`) is used. In moving space, the fixed
image is warped by the inverse transform (the term is the backward
half of a symmetric loss, with the images swapped), so that the fixed
image's modulation (`@@fix --modulate`) is used, with the Jacobian of
the inverse affine; the other image's modulation is unused. Point terms
(`@points`) have no modulation.
"""
import torch
from nitorch.core import py, linalg

KINDS = ('none', 'density', 'distance')

#: Regulariser of the gradient norms in the distance modulation
#: (squared world units of the gradient: 1 for a distance map). Far from
#: any structure (or on medial axes), the gradient vanishes and the
#: modulation tends to 1.
DISTANCE_EPS = 1e-6


def kinds_per_channel(modulation, nb_channels):
    """List of modulation kinds (one per channel), or None if no channel
    is modulated."""
    if not modulation:
        return None
    kinds = [(k or 'none').lower() for k in py.make_list(modulation)]
    if len(kinds) == 1:
        kinds = kinds * nb_channels
    if len(kinds) != nb_channels:
        raise ValueError(f'Expected one modulation kind per channel '
                         f'({nb_channels}), got {len(kinds)}')
    for k in kinds:
        if k not in KINDS:
            raise ValueError(f'Unknown modulation {k!r}: expected one of '
                             f'{KINDS}')
    if all(k == 'none' for k in kinds):
        return None
    return kinds


def needs_gradient(kinds):
    """Whether the modulation uses the moving image's spatial gradients"""
    return kinds is not None and 'distance' in kinds


class Modulation:
    """Modulation of one warped image, for a given affine Jacobian.

    Parameters
    ----------
    kinds : list[str]
        Kind of modulation, per channel
    jac : (D, D) tensor
        Linear part of the voxel-to-voxel transformation
        (fixed voxels -> moving voxels).
    aff_mov, aff_fix : (D+1, D+1) tensor
        Voxel-to-world matrices of the moving and fixed images.
    mugrad : (C, *spatial, D) tensor, optional
        Spatial gradients (in moving voxels) of the moving image at the
        warped locations (required by 'distance').
    """

    def __init__(self, kinds, jac, aff_mov, aff_fix, mugrad=None):
        self.kinds = kinds
        dim = jac.shape[-1]
        jac = jac.to(torch.double)
        mov = aff_mov[:dim, :dim].to(jac)
        fix = aff_fix[:dim, :dim].to(jac)
        self.jac = jac
        self.ifix = fix.inverse()
        self.imov = mov.inverse()
        # world Jacobian (fixed mm -> moving mm)
        jac_world = mov @ jac @ self.ifix
        self.det = jac_world.det().abs()
        self.ijac = jac.inverse()

        ref = mugrad if mugrad is not None else aff_fix
        self.backend = dict(dtype=ref.dtype, device=ref.device)

        # density: constant factor
        self.density = [k == 'density' for k in kinds]
        self.distance = [k == 'distance' for k in kinds]
        if any(self.distance):
            if mugrad is None:
                raise ValueError('distance modulation requires the '
                                 'gradients of the moving image')
            idx = [i for i, d in enumerate(self.distance) if d]
            gv = mugrad[idx]                            # voxel gradients
            imov = self.imov.to(gv)
            fix = fix.to(gv)
            # world gradient of the moving image: Mm^{-T} g
            gw = linalg.matvec(imov.T, gv)
            # fixed (voxel) displacement to the closest point, per mm:
            # a = J^{-1} Mm^{-1} gw, and its length in mm: q = Mf a
            a = linalg.matvec(self.ijac.to(gv) @ imov, gw)
            q = linalg.matvec(fix, a)
            nw = gw.square().sum(-1) + DISTANCE_EPS
            nq = q.square().sum(-1) + DISTANCE_EPS
            cdist = (nq / nw).sqrt_()
            self._dist_idx = idx
            self._dist_c = cdist
            # dc/dJ : M = u' M v, with
            # u = -J^{-T} Mf' q / (c |gw|^2) and v = a
            u = linalg.matvec(self.ijac.to(gv).T @ fix.T, q)
            self._dist_u = u.mul_((-1 / (cdist * nw)).unsqueeze(-1))
            self._dist_v = a

    def factor(self, shape):
        """Modulation factor `c`, as a (C, *spatial) tensor"""
        c = torch.ones(shape, **self.backend)
        for i, d in enumerate(self.density):
            if d:
                c[i] = self.det.to(c)
        if any(self.distance):
            c[self._dist_idx] = self._dist_c.to(c)
        return c

    def dfactor(self, djac, shape):
        """Derivatives of the modulation factor `dc/dJ : dJ_k`.

        Parameters
        ----------
        djac : (K, D, D) tensor
            Derivatives of the (voxel) Jacobian wrt K parameters

        Returns
        -------
        dc : (C, *spatial, K) tensor
        """
        K = djac.shape[0]
        dc = torch.zeros([*shape, K], **self.backend)
        djac = djac.to(**self.backend)
        if any(self.density):
            # d|det J| = |det J| tr(J^{-1} dJ)
            ijac = self.ijac.to(djac)
            tr = (ijac[None] * djac.transpose(-1, -2)).sum([-1, -2])
            tr = tr * self.det.to(djac)
            for i, d in enumerate(self.density):
                if d:
                    dc[i] = tr
        if any(self.distance):
            u, v = self._dist_u, self._dist_v
            dc[self._dist_idx] = torch.einsum('...i,kij,...j->...k',
                                              u, djac, v)
        return dc


def affine_derivatives(g, h, warped, c, dc, terms, chunk=2**16):
    """Gradient and Gauss-Newton Hessian wrt affine parameters of a loss
    evaluated on a modulated warped image `W = c * m(psi)`.

    The derivative of `W` (in channel `i`, at voxel `x`) wrt parameter
    `k` is

        a[i, x, k] = c[i, x] * sum_t <gmu_t[i, x], A_t[k] @ [y_t(x); 1]>
                     + m[i, x] * dc[i, x, k]

    where each term `t` is a (gradient, matrix, coordinates) triplet:
    `psi` depends on the parameters through `A_t[k] @ [y_t; 1]`
    and `gmu_t` is the (possibly rotated) gradient of the moving image.
    The returned derivatives are

        grad = sum_{i,x} g[i, x] * a[i, x, :]
        hess = sum_{i,x} h[i, x] * a[i, x, :] a[i, x, :]'

    Parameters
    ----------
    g : (C, *spatial) tensor
        Gradient of the loss wrt the (modulated) warped image
    h : (C, *spatial) tensor or None
        Diagonal Hessian of the loss wrt the warped image
    warped : (C, *spatial) tensor
        Warped image, *not* modulated
    c : (C, *spatial) tensor
        Modulation factor
    dc : (C, *spatial, K) tensor
        Derivatives of the modulation factor
    terms : list of (gmu, A, y)
        gmu : (C, *spatial, D) tensor
        A : (K, D+1, D+1) tensor
        y : (*spatial, D) tensor, or None for the identity grid

    Returns
    -------
    grad : (K,) tensor
    hess : (K, K) tensor, if `h` is not None
    """
    from nitorch import spatial
    nc = warped.shape[0]
    shape = warped.shape[1:]
    dim = len(shape)
    K = dc.shape[-1]
    nvox = py.prod(shape)
    dtype, device = warped.dtype, warped.device

    def flat(x, last=0):
        x = x.expand([nc, *shape, *x.shape[x.dim()-last:]])
        return x.reshape([nc, nvox, *x.shape[x.dim()-last:]])

    g = flat(g)
    h = flat(h) if h is not None else None
    m = flat(warped)
    c = flat(c)
    dc = flat(dc, 1)
    flat_terms = []
    for gmu, A, y in terms:
        if y is None:
            y = spatial.identity_grid(shape, dtype=dtype, device=device)
        y = y.reshape([nvox, dim])
        A = A[:, :dim, :].to(dtype=dtype, device=device)
        flat_terms.append((flat(gmu, 1), A, y))

    grad = torch.zeros([K], dtype=torch.double, device=device)
    hess = (torch.zeros([K, K], dtype=torch.double, device=device)
            if h is not None else None)
    for start in range(0, nvox, chunk):
        sl = slice(start, start + chunk)
        a = 0
        for gmu, A, y in flat_terms:
            # dpsi[x, k, :] = A[k] @ [y(x); 1]
            yk = y[sl]
            dpsi = torch.einsum('kij,xj->xki', A[:, :, :dim], yk)
            dpsi += A[:, :, dim]
            a = a + torch.einsum('cxi,xki->cxk', gmu[:, sl], dpsi)
        a = a * c[:, sl, None] + m[:, sl, None] * dc[:, sl]
        grad += torch.einsum('cx,cxk->k', g[:, sl], a).double()
        if h is not None:
            hess += torch.einsum('cx,cxk,cxl->kl', h[:, sl], a, a).double()
    grad = grad.to(dtype)
    if hess is not None:
        return grad, hess.to(dtype)
    return grad
