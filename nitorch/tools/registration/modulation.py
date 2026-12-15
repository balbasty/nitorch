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
world units:

* affine-only registration: `J` is the (constant) linear part of the
  affine. The modulation depends on the affine parameters and its
  derivatives are included in the gradient and (Gauss-Newton) Hessian
  (see `affine_derivatives`).
* when the transformation has a nonlinear component, `J(x)` is the local
  Jacobian of the *full* transformation (affine and nonlinear) at each
  fixed voxel, computed by finite differences of the warp on the fixed
  lattice (`local_jacobian`: central differences, one-sided at the
  edges, so that it is exact for an affine warp). Otherwise, the
  nonlinear component can absorb a scaling that the affine factor does
  not see. With the normal `n` held fixed (lagged), the derivatives of
  `W = c D` are exact:
  `dW(x) = c(x) n(x)' dpsi(x) + D(x) u(x)' dJ(x) v(x)` (`dJ = S[dpsi]`,
  with `S` the finite-difference operator, whose adjoint is
  `local_jacobian_adjoint`). By default (`LOCAL_DERIVATIVES = 'frozen'`),
  `c(x)` is recomputed at every evaluation but held fixed in the
  derivatives (`g c`, `h c^2`; no `dc` in affine steps). With
  `LOCAL_DERIVATIVES = 'exact'` (internal), the second term is included
  in the gradient (the Gauss-Newton Hessian keeps the first term only).

In all cases, the derivative of `grad m` (i.e., the curvature of the
moving image, or the change of the normal `n`) is neglected, as in
Gauss-Newton.

Evaluation space (`nitorch register @loss --space`): the modulation
belongs to the image that is warped. In fixed space (the default), the
moving image is warped by the forward transform, so that its
modulation (`@@mov --modulate`) is used. In moving space, the fixed
image is warped by the inverse transform (the term is the backward
half of a symmetric loss, with the images swapped), so that the fixed
image's modulation (`@@fix --modulate`) is used, with the Jacobian of
the inverse transform; the other image's modulation is unused. Point
terms (`@points`) have no modulation.
"""
import torch
from nitorch.core import py, linalg

KINDS = ('none', 'density', 'distance')

#: Regulariser of the gradient norms in the distance modulation
#: (squared world units of the gradient: 1 for a distance map). Far from
#: any structure (or on medial axes), the gradient vanishes and the
#: modulation tends to 1.
DISTANCE_EPS = 1e-6

#: Use the local Jacobian of the full transformation in the distance
#: modulation when the transformation has a nonlinear component (if
#: False, only its affine part is used, as in affine-only registration).
#: Internal switch, for validation.
LOCAL_JACOBIAN = True

#: Derivatives of the local distance modulation (read at call time):
#:
#: * 'frozen' (default): `c(x)` (local Jacobian) is used in the value but
#:   held fixed in the derivatives: the gradient and Hessian wrt the warp
#:   are `g c n` and `h c^2 n n'`, and affine steps drop `dc`.
#: * 'exact': exact derivatives with the normal `n` lagged, i.e., the
#:   gradient also contains `S' T` (`T = g D u v'`), pushed through the
#:   transformation model, and affine steps include `dc`.
#:
#: 'frozen' is the default because exact derivatives are exploited: the
#: warp lowers `c` by stretching along `n` at the label voxels (local
#: linearisation of the distance), so that, in Exp 5b (vessel tree,
#: similarity + smooth field, `@affine similitude @nonlin svf`), the
#: affine scale overshoots by 10-14% and the mean TRE is 1.74 mm vs
#: 1.33 mm with 'frozen'.
LOCAL_DERIVATIVES = 'frozen'


def exact_local_derivatives():
    """Whether the derivatives of the local modulation are included
    (`LOCAL_DERIVATIVES`, read at call time)"""
    mode = str(LOCAL_DERIVATIVES).lower()
    if mode not in ('frozen', 'exact'):
        raise ValueError(f'Unknown LOCAL_DERIVATIVES {LOCAL_DERIVATIVES!r}: '
                         f"expected 'frozen' or 'exact'")
    return mode == 'exact'


def _diff_axis(x, axis):
    """Central differences of `x` along `axis`, one-sided at the edges
    (the axis must have at least two voxels)."""
    n = x.shape[axis]
    parts = [x.narrow(axis, 1, 1) - x.narrow(axis, 0, 1)]
    if n > 2:
        parts.append((x.narrow(axis, 2, n - 2) -
                      x.narrow(axis, 0, n - 2)).div_(2))
    parts.append(x.narrow(axis, n - 1, 1) - x.narrow(axis, n - 2, 1))
    return torch.cat(parts, axis)


def _diff_axis_adjoint(t, axis):
    """Exact adjoint of `_diff_axis` (edge rows included)."""
    n = t.shape[axis]
    out = torch.zeros_like(t)
    if n > 2:
        mid = t.narrow(axis, 1, n - 2) / 2
        out.narrow(axis, 2, n - 2).add_(mid)
        out.narrow(axis, 0, n - 2).sub_(mid)
        del mid
    first, last = t.narrow(axis, 0, 1), t.narrow(axis, n - 1, 1)
    out.narrow(axis, 0, 1).sub_(first)
    out.narrow(axis, 1, 1).add_(first)
    out.narrow(axis, n - 1, 1).add_(last)
    out.narrow(axis, n - 2, 1).sub_(last)
    return out


def local_jacobian(psi, jac=None):
    """Local Jacobian of a warp on its own lattice: `J = S[psi]`.

    `J[..., i, j] = d psi_i / d x_j`, by central differences, one-sided
    at the edges (exact for an affine `psi`, edges included).

    Parameters
    ----------
    psi : (*spatial, D) tensor
        Warp, in (output) voxels, on its own (input) voxel lattice
    jac : (D, D) tensor, optional
        Linear part of the affine component of the warp: its columns are
        used along axes of size 1, where `psi` cannot be differentiated
        (default: identity). They do not depend on `psi`.

    Returns
    -------
    J : (*spatial, D, D) tensor
    """
    dim = psi.shape[-1]
    shape = psi.shape[:-1]
    cols = []
    for j in range(dim):
        if shape[j] > 1:
            cols.append(_diff_axis(psi, j))
        else:
            col = (jac[:, j] if jac is not None else
                   torch.eye(dim, dtype=psi.dtype, device=psi.device)[:, j])
            cols.append(col.to(psi).expand(psi.shape))
    return torch.stack(cols, -1)


def local_jacobian_adjoint(t):
    """Exact adjoint of `local_jacobian` (wrt `psi`): `S' T`.

    Parameters
    ----------
    t : (*spatial, D, D) tensor
        Gradient wrt the local Jacobian

    Returns
    -------
    g : (*spatial, D) tensor
        Gradient wrt the warp `psi`. Axes of size 1 (whose Jacobian
        columns do not depend on `psi`) do not contribute.
    """
    dim = t.shape[-1]
    shape = t.shape[:-2]
    out = None
    for j in range(dim):
        if shape[j] == 1:
            continue
        gj = _diff_axis_adjoint(t[..., j], j)
        out = gj if out is None else out.add_(gj)
    if out is None:
        out = t.new_zeros(t.shape[:-1])
    return out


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
    """Modulation of one warped image, for a given Jacobian.

    Parameters
    ----------
    kinds : list[str]
        Kind of modulation, per channel
    jac : (D, D) tensor
        Linear part of the (affine) voxel-to-voxel transformation
        (fixed voxels -> moving voxels).
    aff_mov, aff_fix : (D+1, D+1) tensor
        Voxel-to-world matrices of the moving and fixed images.
    mugrad : (C, *spatial, D) tensor, optional
        Spatial gradients (in moving voxels) of the moving image at the
        warped locations (required by 'distance').
    local_jac : (*spatial, D, D) tensor, optional
        Local voxel-to-voxel Jacobian of the full transformation (see
        `local_jacobian`). If given, it replaces `jac` in the 'distance'
        modulation ('density' always uses `jac`).
    """

    def __init__(self, kinds, jac, aff_mov, aff_fix, mugrad=None,
                 local_jac=None):
        self.kinds = kinds
        self.local = local_jac is not None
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
            nw = gw.square().sum(-1) + DISTANCE_EPS
            # fixed (voxel) displacement to the closest point, per mm:
            # a = J^{-1} Mm^{-1} gw, and its length in mm: q = Mf a
            # dc/dJ : M = u' M v, with
            # u = -J^{-T} Mf' q / (c |gw|^2) and v = a
            if self.local:
                # (no safeguard against folds: J is assumed invertible)
                ijac = torch.linalg.inv_ex(local_jac.to(gv))[0]
                jv = linalg.matvec(imov, gw)            # J v = Mm^{-1} gw
                a = linalg.matvec(ijac, jv)
                q = linalg.matvec(fix, a)
                nq = q.square().sum(-1) + DISTANCE_EPS
                cdist = (nq / nw).sqrt_()
                jtu = linalg.matvec(fix.T, q)           # J' u
                jtu = jtu.mul_((-1 / (cdist * nw)).unsqueeze(-1))
                u = linalg.matvec(ijac.transpose(-1, -2), jtu)
                # J-free J v and J' u, for derivatives `dJ = L J + J R`
                self._dist_jv, self._dist_jtu = jv, jtu
            else:
                ijac = self.ijac.to(gv)
                a = linalg.matvec(ijac @ imov, gw)
                q = linalg.matvec(fix, a)
                nq = q.square().sum(-1) + DISTANCE_EPS
                cdist = (nq / nw).sqrt_()
                u = linalg.matvec(ijac.T @ fix.T, q)
                u = u.mul_((-1 / (cdist * nw)).unsqueeze(-1))
                self._dist_jv = self._dist_jtu = None
            self._dist_idx = idx
            self._dist_c = cdist
            self._dist_u = u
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

    def dfactor(self, djac, shape, ljac=None, rjac=None):
        """Derivatives of the modulation factor `dc/dJ : dJ_k`.

        Parameters
        ----------
        djac : (K, D, D) tensor or None
            Derivatives of the (voxel) Jacobian wrt K parameters
        ljac, rjac : (K, D, D) tensor, optional
            Derivatives of the Jacobian of the form
            `dJ_k = ljac_k @ J + J @ rjac_k` (added to `djac`), e.g., a
            change of the left (`ljac = dL L^{-1}`) or right
            (`rjac = R^{-1} dR`) affine of `J = L J0 R`. They are exact
            for a local Jacobian if `J0` does not depend on the change.

        Returns
        -------
        dc : (C, *spatial, K) tensor
        """
        ref = next(x for x in (djac, ljac, rjac) if x is not None)
        K = ref.shape[0]
        dc = torch.zeros([*shape, K], **self.backend)
        cast = lambda x: x.to(**self.backend) if x is not None else None
        djac, ljac, rjac = cast(djac), cast(ljac), cast(rjac)
        if any(self.density):
            # d|det J| = |det J| tr(J^{-1} dJ)
            tr = 0
            if djac is not None:
                ijac = self.ijac.to(djac)
                tr = (ijac[None] * djac.transpose(-1, -2)).sum([-1, -2])
            # tr(J^{-1} (L J + J R)) = tr(L) + tr(R)
            for x in (ljac, rjac):
                if x is not None:
                    tr = tr + x.diagonal(0, -1, -2).sum(-1)
            tr = tr * self.det.to(ref)
            for i, d in enumerate(self.density):
                if d:
                    dc[i] = tr
        if any(self.distance):
            u, v = self._dist_u, self._dist_v
            jv, jtu = self._dist_jv, self._dist_jtu
            if jv is None:  # constant Jacobian
                jac = self.jac.to(v)
                jv = linalg.matvec(jac, v)
                jtu = linalg.matvec(jac.T, u)
            dcd = 0
            if djac is not None:
                dcd = torch.einsum('...i,kij,...j->...k', u, djac, v)
            if ljac is not None:
                dcd = dcd + torch.einsum('...i,kij,...j->...k',
                                         u, ljac, jv)
            if rjac is not None:
                dcd = dcd + torch.einsum('...i,kij,...j->...k',
                                         jtu, rjac, v)
            dc[self._dist_idx] = dcd
        return dc

    def jacobian_grad(self, g, warped):
        """Gradient wrt the local Jacobian of a loss evaluated on the
        modulated image (`dc/dJ` only, the normal being held fixed).

        Parameters
        ----------
        g : (C, *spatial) tensor
            Gradient of the loss wrt the (modulated) warped image
        warped : (C, *spatial) tensor
            Warped image, *not* modulated

        Returns
        -------
        t : (*spatial, D, D) tensor
            `T = sum_c g_c m_c u_c v_c'`, so that `dL = sum_x T : dJ`
            and the gradient wrt the warp is `local_jacobian_adjoint(T)`.
        """
        idx = self._dist_idx
        u, v = self._dist_u, self._dist_v
        gm = g.expand(warped.shape)[idx] * warped[idx]
        return torch.einsum('c...,c...i,c...j->...ij', gm.to(u), u, v)


def affine_derivatives(g, h, warped, c, dc, terms, gwarp=None, chunk=2**16):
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

    If `gwarp` is given (one vector field per term: the gradient of the
    loss wrt `psi` through the modulation, e.g., `S' T` for a local
    Jacobian), the modulation term of the gradient is
    `sum_{t,x} <gwarp_t[x], A_t[k] @ [y_t(x); 1]>` instead of
    `sum_{i,x} g[i, x] m[i, x] dc[i, x, k]` (which is still used in the
    Hessian).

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
    dc : (C, *spatial, K) tensor or None
        Derivatives of the modulation factor (None: constant factor)
    terms : list of (gmu, A, y)
        gmu : (C, *spatial, D) tensor
        A : (K, D+1, D+1) tensor
        y : (*spatial, D) tensor, or None for the identity grid
    gwarp : list of [(*spatial, D) tensor or None], optional
        Gradient wrt `psi` of the modulation term, one per term

    Returns
    -------
    grad : (K,) tensor
    hess : (K, K) tensor, if `h` is not None
    """
    from nitorch import spatial
    nc = warped.shape[0]
    shape = warped.shape[1:]
    dim = len(shape)
    K = terms[0][1].shape[0]
    nvox = py.prod(shape)
    dtype, device = warped.dtype, warped.device

    def flat(x, last=0):
        x = x.expand([nc, *shape, *x.shape[x.dim()-last:]])
        return x.reshape([nc, nvox, *x.shape[x.dim()-last:]])

    g = flat(g)
    h = flat(h) if h is not None else None
    m = flat(warped)
    c = flat(c)
    dc = flat(dc, 1) if dc is not None else None
    if gwarp is not None:
        gwarp = [x.reshape([nvox, dim]) if x is not None else None
                 for x in gwarp]
    else:
        gwarp = [None] * len(terms)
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
        for (gmu, A, y), gw in zip(flat_terms, gwarp):
            # dpsi[x, k, :] = A[k] @ [y(x); 1]
            yk = y[sl]
            dpsi = torch.einsum('kij,xj->xki', A[:, :, :dim], yk)
            dpsi += A[:, :, dim]
            a = a + torch.einsum('cxi,xki->cxk', gmu[:, sl], dpsi)
            if gw is not None:
                grad += torch.einsum('xi,xki->k', gw[sl].to(dpsi),
                                     dpsi).double()
        a = a * c[:, sl, None]
        if dc is not None and not any(gw is not None for gw in gwarp):
            a += m[:, sl, None] * dc[:, sl]
            grad += torch.einsum('cx,cxk->k', g[:, sl], a).double()
        else:
            grad += torch.einsum('cx,cxk->k', g[:, sl], a).double()
            if dc is not None:
                a += m[:, sl, None] * dc[:, sl]
        if h is not None:
            hess += torch.einsum('cx,cxk,cxl->kl', h[:, sl], a, a).double()
    grad = grad.to(dtype)
    if hess is not None:
        return grad, hess.to(dtype)
    return grad
