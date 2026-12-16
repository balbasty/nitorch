"""Point-cloud terms of pairwise registration.

Points live in world (RAS, mm) space. As for images, the forward
transform `T` maps fixed world to moving world:

    T(p) = B_L N (w + phi(w)),   w = N^-1 B_R p

where `N` is the voxel-to-world matrix of the nonlinear lattice, `phi`
the (exponentiated) displacement, in lattice voxels, and `B_L`, `B_R`
world-to-world affines (the affine `A` on the moving side, the fixed
side, or `A^1/2` on both, see `AffineModel.position`).

A `PointSimilarity` is evaluated in one space (`space`):

* 'moving': the fixed points are warped by `T` and compared with the
  (static) moving points.
* 'fixed' (default): the moving points are warped by `T^-1` and
  compared with the (static) fixed points. `T^-1` has the same form,
  with `phi^-1`, `B_L = B_R^-1` and `B_R = B_L^-1` (this is the
  backward half of a symmetric image loss).

The warped cloud is always the first argument of the point loss, and
the static cloud its second.

Derivatives
-----------
* Nonlinear: the gradient `g_n` and (diagonal) Hessian `h_n` with
  respect to the warped points are mapped to a lattice displacement by
  `M_n = lin(B_L) lin(N) [J_n]` and pushed onto the lattice with the
  (linear) weights used to sample `phi` (see each model's
  `propagate_point_grad`). The Hessian blocks `M_n' diag(h_n) M_n` are
  pushed with the same weights, which drops the cross-node terms and
  majorises the Gauss-Newton Hessian (the weights sum to one).
* Affine: exact Gauss-Newton through the Lie parameters
  (`points_to_affine`).
"""
import copy
import math
import warnings
import torch
from nitorch import spatial
from nitorch.core import utils, py
from . import utils as regutils
from .losses import points as plosses
from .objects import BaseSimilarity, Space

__all__ = ['PointSet', 'PointSimilarity', 'warp_points', 'points_to_affine',
           'push_point_derivatives', 'mean_space', 'transform_points']


# ----------------------------------------------------------------------
#   Point sets
# ----------------------------------------------------------------------


class PointSet:
    """A cloud of points, in world (RAS, mm) coordinates

    Attributes
    ----------
    dat : (N, D) tensor
        Coordinates
    weights : (N,) tensor or None
        Non-negative weights (multiplicities)
    labels : (N,) long tensor or None
        Integer labels
    name : str, optional
        Name (to select the cloud in `@nonlin --fov`)
    spacing : float, optional
        Spacing used to build a mean space (default: `point_spacing`)
    """

    def __init__(self, dat, weights=None, labels=None, name=None,
                 spacing=None):
        dat = torch.as_tensor(dat)
        if not dat.dtype.is_floating_point:
            dat = dat.to(torch.get_default_dtype())
        if dat.dim() != 2:
            raise ValueError(f'Points must have shape (N, D), got '
                             f'{list(dat.shape)}')
        self.dat = dat
        n = len(dat)
        if weights is not None:
            weights = torch.as_tensor(weights, dtype=dat.dtype,
                                      device=dat.device).reshape(-1)
            if len(weights) != n:
                raise ValueError(f'Expected {n} weights, got {len(weights)}')
            if (weights < 0).any():
                raise ValueError('Point weights must be non-negative')
        if labels is not None:
            labels = torch.as_tensor(labels, device=dat.device)
            labels = labels.reshape(-1).round().long()
            if len(labels) != n:
                raise ValueError(f'Expected {n} labels, got {len(labels)}')
        self.weights = weights
        self.labels = labels
        self.name = name
        self.spacing = spacing

    dim = property(lambda self: self.dat.shape[-1])
    dtype = property(lambda self: self.dat.dtype)
    device = property(lambda self: self.dat.device)

    def __len__(self):
        return len(self.dat)

    def to_(self, device=None, dtype=None):
        self.dat = self.dat.to(device=device, dtype=dtype)
        if self.weights is not None:
            self.weights = self.weights.to(device=device, dtype=dtype)
        if self.labels is not None:
            self.labels = self.labels.to(device=device)
        return self

    def to(self, device=None, dtype=None):
        return copy.copy(self).to_(device, dtype)

    def subset(self, index):
        """Points `index` (long tensor), as a new PointSet"""
        if index is None:
            return self
        sub = copy.copy(self)
        sub.dat = self.dat[index]
        sub.weights = None if self.weights is None else self.weights[index]
        sub.labels = None if self.labels is None else self.labels[index]
        sub.spacing = None
        return sub

    def transform(self, affine):
        """Points mapped by a world-to-world affine, as a new PointSet"""
        new = copy.copy(self)
        new.dat = spatial.affine_matvec(affine.to(self.dat), self.dat)
        return new

    def get_center(self):
        """Centre of the bounding box"""
        return 0.5 * (self.dat.min(0).values + self.dat.max(0).values)

    def get_center_of_mass(self, masked=True):
        """(Weighted) mean of the points"""
        if self.weights is None or not masked:
            return self.dat.mean(0)
        w = self.weights / self.weights.sum()
        return (w[:, None] * self.dat).sum(0)

    def __repr__(self):
        s = [f'n={len(self)}', f'dim={self.dim}']
        if self.weights is not None:
            s += ['weighted']
        if self.labels is not None:
            s += [f'labels={len(self.labels.unique())}']
        if self.name:
            s += [f'name={self.name}']
        return f'PointSet({", ".join(s)})'


# ----------------------------------------------------------------------
#   Similarity
# ----------------------------------------------------------------------

_PAIRED = (plosses.PointMSE, plosses.PointRobust)
_SIDES = ('forward', 'reverse', 'symmetric')


class _PointLosses:
    """The loss objects of a PointSimilarity (one per label), seen as a
    single (possibly stateful) loss by the registration code"""

    def __init__(self, losses):
        self.losses = list(losses)

    @property
    def order(self):
        return min(loss.order for loss in self.losses)

    def get_state(self):
        states = [loss.get_state() for loss in self.losses]
        return None if all(s is None for s in states) else states

    def set_state(self, state):
        if state is None:
            return
        for loss, s in zip(self.losses, state):
            if s is not None:
                loss.set_state(s)

    def clear_state(self):
        for loss in self.losses:
            loss.clear_state()

    def __iter__(self):
        return iter(self.losses)


class _Term:
    """One label of a PointSimilarity"""
    def __init__(self, loss, label=None, widx=None, sidx=None,
                 shared_labels=False):
        self.loss = loss
        self.label = label
        self.widx = widx                 # indices into the warped cloud
        self.sidx = sidx                 # indices into the static cloud
        self.shared_labels = shared_labels


class PointSimilarity(BaseSimilarity):
    """Similarity term between two point clouds

    `sim = PointSimilarity(PointChamfer(side='reverse'), mov, fix)`,
    where `mov` and `fix` are `PointSet`s, in world space.
    """

    def __init__(self, loss, moving, fixed, factor=1, space='fixed',
                 shared_noise=False, spacing='nn'):
        """

        Parameters
        ----------
        loss : PointLoss
            Point loss (`losses.points`). Unpaired losses whose
            `prior_variance` is None get it from the point spacing
            (`spacing_variance`). Their `side` is relative to the warped
            cloud (first argument): 'reverse' sums over the static
            points, 'forward' over the warped points.
        moving, fixed : PointSet
            Moving and fixed points (world coordinates).
        factor : float, default=1
            Weight of the term.
        space : {'fixed', 'moving'}, default='fixed'
            Space in which the term is evaluated. 'fixed': the moving
            points are warped by the inverse transform. 'moving': the
            fixed points are warped by the forward transform.
        shared_noise : bool, default=False
            If the clouds are labelled: one noise model (precision,
            outlier fraction) shared by all labels, instead of one per
            label. Points are always matched within their label.
        spacing : {'nn', 'bbox'}, default='nn'
            How the point spacing is estimated (see `point_spacing`).
        """
        if space not in ('fixed', 'moving'):
            raise ValueError(f'Unknown space {space}')
        if not isinstance(moving, PointSet):
            moving = PointSet(moving)
        if not isinstance(fixed, PointSet):
            fixed = PointSet(fixed)
        if moving.dim != fixed.dim:
            raise ValueError('Moving and fixed points have different '
                             'dimensions')
        self.moving = moving
        self.fixed = fixed
        self.factor = factor
        self.space = space
        self.shared_noise = shared_noise
        self.spacing = spacing
        self._proto = loss
        self._terms = self._build_terms(loss)
        self.loss = _PointLosses(term.loss for term in self._terms)

    # --- properties ---------------------------------------------------

    @property
    def uses_inverse(self):
        """Whether the term is evaluated with the inverse transform"""
        return self.space == 'fixed'

    backward = uses_inverse

    @property
    def warped_set(self):
        """The cloud that is warped (first argument of the loss)"""
        return self.moving if self.space == 'fixed' else self.fixed

    @property
    def static_set(self):
        """The cloud that is static (second argument of the loss)"""
        return self.fixed if self.space == 'fixed' else self.moving

    @property
    def paired(self):
        return isinstance(self._proto, _PAIRED)

    dim = property(lambda self: self.moving.dim)

    # --- construction -------------------------------------------------

    def _build_terms(self, proto):
        warped, static = self.warped_set, self.static_set
        lw, ls = warped.labels, static.labels
        paired = isinstance(proto, _PAIRED)
        unpaired_labels = isinstance(proto, (plosses.PointChamfer,
                                             plosses.PointGMM))
        if paired:
            if len(warped) != len(static):
                raise ValueError(f'Paired point losses need as many moving '
                                 f'({len(self.moving)}) as fixed '
                                 f'({len(self.fixed)}) points')
            if lw is not None and ls is not None and not torch.equal(lw, ls):
                raise ValueError('Paired point losses need the same labels '
                                 'in both clouds')
            lw = ls = (lw if lw is not None else ls)
        elif (lw is None) != (ls is None):
            raise ValueError('Labels must be given for both point clouds, '
                             'or for none')

        terms = []
        if lw is None:
            terms.append(_Term(copy.deepcopy(proto)))
        else:
            labels_w = set(lw.unique().tolist())
            labels_s = set(ls.unique().tolist())
            common = sorted(labels_w & labels_s)
            if labels_w ^ labels_s:
                warnings.warn(f'Point labels {sorted(labels_w ^ labels_s)} '
                              f'are not present in both clouds: they are '
                              f'ignored.')
            if not common:
                raise ValueError('The point clouds have no label in common')

            def where(lab, keep):
                mask = torch.zeros_like(lab, dtype=torch.bool)
                for k in keep:
                    mask |= (lab == k)
                return mask.nonzero().squeeze(-1)

            shared = self.shared_noise and (paired or unpaired_labels)
            if self.shared_noise and not shared:
                warnings.warn(f'{type(proto).__name__} has no noise model: '
                              f'labels are fitted separately.')
            if shared:
                widx = where(lw, common)
                sidx = widx if paired else where(ls, common)
                if len(widx) == len(lw) and len(sidx) == len(ls):
                    widx = sidx = None
                terms.append(_Term(copy.deepcopy(proto), None, widx, sidx,
                                   shared_labels=not paired))
            else:
                for k in common:
                    widx = where(lw, [k])
                    sidx = widx if paired else where(ls, [k])
                    terms.append(_Term(copy.deepcopy(proto), k, widx, sidx))

        for term in terms:
            if getattr(term.loss, 'prior_variance', 1.) is None:
                term.loss.prior_variance = self._prior_variance(term)
        return terms

    def _prior_variance(self, term):
        """Prior variance of the residuals of a term: from the spacing of
        the cloud that the nearest neighbours (or the mixture components)
        belong to (paired losses: 1 mm^2)."""
        if self.paired:
            return 1.
        side = getattr(term.loss, 'side', 'reverse')
        warped = self.warped_set.subset(term.widx)
        static = self.static_set.subset(term.sidx)

        def spacing(cloud):
            if term.shared_labels and cloud.labels is not None:
                # matched within labels: count-weighted mean of h^2
                num = den = 0
                for k in cloud.labels.unique():
                    sub = cloud.dat[cloud.labels == k]
                    h = plosses.point_spacing(sub, self.spacing)
                    num, den = num + len(sub) * h * h, den + len(sub)
                return math.sqrt(num / den)
            return plosses.point_spacing(cloud.dat, self.spacing)

        if side == 'reverse':        # static -> nearest warped
            h = spacing(warped)
        elif side == 'forward':      # warped -> nearest static
            h = spacing(static)
        else:
            h = 0.5 * (spacing(warped) + spacing(static))
        s0 = plosses.spacing_variance(h, self.dim)
        return s0 if s0 > 0 else 1.

    # --- BaseSimilarity API -------------------------------------------

    def images(self):
        return iter(())

    def losses(self):
        for term in self._terms:
            yield term.loss

    def to_(self, device=None, dtype=None):
        self.moving.to_(device, dtype)
        if self.fixed is not self.moving:
            self.fixed.to_(device, dtype)
        for term in self._terms:
            for key in ('widx', 'sidx'):
                idx = getattr(term, key)
                if idx is not None:
                    setattr(term, key, idx.to(self.moving.device))
        return self

    def reverse(self):
        """The same term evaluated in the other space"""
        return type(self)(copy.deepcopy(self._proto), self.moving,
                          self.fixed, self.factor,
                          'moving' if self.space == 'fixed' else 'fixed',
                          self.shared_noise, self.spacing)

    def symmetrize(self):
        """Mean of the term evaluated in both spaces"""
        from .objects import SumSimilarity
        return SumSimilarity([self, self.reverse()]) * 0.5

    def copy_level(self):
        """A copy with its own (deep-copied) loss objects, that shares the
        point sets (used for the levels of a pyramid)"""
        new = copy.copy(self)
        new._terms = [copy.copy(term) for term in self._terms]
        for term in new._terms:
            term.loss = copy.deepcopy(term.loss)
        new.loss = _PointLosses(term.loss for term in new._terms)
        return new

    def __deepcopy__(self, memo):
        # deep copies (e.g., of a pyramid level) share the point sets
        return self.copy_level()

    def get_state(self):
        return self.loss.get_state()

    def set_state(self, state):
        self.loss.set_state(state)

    # --- evaluation ---------------------------------------------------

    def evaluate(self, warped, grad=False, hess=False, update=True):
        """Evaluate the loss of the warped cloud

        Parameters
        ----------
        warped : (N, D) tensor
            Coordinates of the warped cloud (`warped_set`), after warping.
        grad, hess : bool
        update : bool
            If False, losses whose parameters are updated by EM along
            the registration (`PointGMM`) are evaluated at their current
            parameters, even with `grad` (e.g., in a line search, which
            must see the function of the evaluation that started it).

        Returns
        -------
        ll : () tensor
        g : (N, D) tensor, if `grad`
        h : (N, D) tensor, if `hess` (diagonal of the per-point blocks)
        """
        frozen = []
        if not update:
            for term in self._terms:
                if getattr(term.loss, 'em_iter', 0):
                    frozen.append((term.loss, term.loss.em_iter))
                    term.loss.em_iter = 0
        try:
            return self._evaluate(warped, grad, hess)
        finally:
            for loss, em_iter in frozen:
                loss.em_iter = em_iter

    def _evaluate(self, warped, grad, hess):
        static = self.static_set
        wset = self.warped_set
        ydat = static.dat.to(warped)
        ll = 0
        g = torch.zeros_like(warped) if grad else None
        h = torch.zeros_like(warped) if hess else None
        for term in self._terms:
            sel = (lambda t, i: t if (i is None or t is None) else t[i])
            x = sel(warped, term.widx)
            y = sel(ydat, term.sidx)
            a = sel(wset.weights, term.widx)
            b = sel(static.weights, term.sidx)
            kwargs = {}
            if self.paired:
                if a is not None and b is not None:
                    a = a * b
                elif a is None:
                    a = b
                kwargs['weights'] = a
            else:
                kwargs['weights'] = a
                kwargs['fixed_weights'] = b
            if term.shared_labels:
                kwargs['labels'] = sel(wset.labels, term.widx)
                kwargs['fixed_labels'] = sel(static.labels, term.sidx)
            if hess:
                lli, gi, hi = term.loss.loss_grad_hess(x, y, **kwargs)
            elif grad:
                (lli, gi), hi = term.loss.loss_grad(x, y, **kwargs), None
            else:
                lli, gi, hi = term.loss.loss(x, y, **kwargs), None, None
            ll = ll + lli.to(warped)
            if grad:
                if term.widx is None:
                    g += gi.to(g)
                else:
                    g.index_add_(0, term.widx, gi.to(g))
            if hess:
                if term.widx is None:
                    h += hi.to(h)
                else:
                    h.index_add_(0, term.widx, hi.to(h))
        if not torch.is_tensor(ll):
            ll = warped.new_zeros([])
        out = [ll]
        if grad:
            out.append(g)
        if hess:
            out.append(h)
        return tuple(out) if len(out) > 1 else out[0]

    # --- printing -----------------------------------------------------

    def _prm_as_str(self):
        s = [f'space={self.space}']
        side = getattr(self._proto, 'side', None)
        if side and not self.paired:
            match = {'reverse': 'static', 'forward': 'warped',
                     'symmetric': 'both'}.get(side, side)
            s += [f'match={match}']
        if len(self._terms) > 1:
            s += [f'labels={len(self._terms)}']
        s += [f'moving={self.moving}', f'fixed={self.fixed}']
        return s

    def __repr__(self):
        s = ', '.join(self._prm_as_str())
        s = f'{type(self._proto).__name__}({s})'
        if self.factor != 1:
            s = f'{self.factor:.1g} * {s}'
        return s

    __str__ = __repr__


# ----------------------------------------------------------------------
#   Warping and chain rules
# ----------------------------------------------------------------------


def _lin(aff, dim):
    return None if aff is None else aff[:dim, :dim]


def _grid_layout(points):
    """(N, D) -> (N, 1, ..., 1, D), the layout of a (sampled) image"""
    n, dim = points.shape
    return points.reshape([n] + [1] * (dim - 1) + [dim])


def warp_points(points, phi=None, left=None, right=None, lattice=None,
                jacobian=False):
    """Map points through `left o N (Id + phi) N^-1 o right`

    Parameters
    ----------
    points : (N, D) tensor
        World coordinates.
    phi : (*shape, D) tensor, optional
        Displacement field, in voxels of the nonlinear lattice. It is
        sampled with linear interpolation and zero boundary
        (extrapolated), as in the image forward pass: points outside
        the lattice only see the affine part.
    left, right : (D+1, D+1) tensor, optional
        World-to-world affines (B_L, B_R).
    lattice : (D+1, D+1) tensor
        Voxel-to-world matrix N of the lattice (required with `phi`).
    jacobian : bool
        Also compute `J = I + grad(phi)` at the points.

    Returns
    -------
    x : (N, D) tensor
        Warped points (world).
    cache : dict
        points : input points
        c : points before the left affine, `N (w + phi(w))`
        grid : lattice coordinates `w`, as (N, 1, ..., 1, D)
        p_lat : `w + phi(w)`, as (N, 1, ..., 1, D)
        J : (N, D, D) Jacobian of `Id + phi` at `w`, if `jacobian`
        left, lattice, shape
    """
    dim = points.shape[-1]
    if phi is not None:
        points = points.to(phi)
    cache = dict(points=points, left=left, lattice=lattice, J=None,
                 grid=None, p_lat=None, shape=None)
    y = points if right is None else spatial.affine_matvec(right.to(points),
                                                           points)
    if phi is not None:
        if lattice is None:
            raise ValueError('The lattice of the displacement is required')
        lattice = lattice.to(points)
        w = spatial.affine_matvec(torch.linalg.inv(lattice), y)
        grid = _grid_layout(w)
        p_lat = regutils.smart_pull_grid(phi, grid, bound='zero',
                                         extrapolate=True)
        p_lat += grid
        y = spatial.affine_matvec(lattice, p_lat.reshape([-1, dim]))
        cache.update(grid=grid, p_lat=p_lat, shape=phi.shape[:-1],
                     lattice=lattice)
        if jacobian:
            jac = spatial.grid_jacobian(phi, grid, type='disp', bound='zero',
                                        extrapolate=True)
            cache['J'] = jac.reshape([-1, dim, dim])
    cache['c'] = y
    x = y if left is None else spatial.affine_matvec(left.to(y), y)
    return x, cache


def _sym_pack(H):
    """(N, D, D) symmetric -> (N, D*(D+1)//2): diagonal, then the upper
    triangle row by row (the layout of `regutils.jhj`)"""
    dim = H.shape[-1]
    out = [H[:, d, d] for d in range(dim)]
    out += [H[:, d, e] for d in range(dim) for e in range(d + 1, dim)]
    return torch.stack(out, -1)


def _push(values, grid, shape):
    """Splat per-point values (N, C) on a lattice -> (*shape, C)"""
    C = values.shape[-1]
    values = values.T.reshape([C, *grid.shape[:-1]])
    out = regutils.smart_push(values, grid, shape=shape, bound='zero',
                              extrapolate=True)
    return utils.fast_movedim(out, 0, -1)


def push_point_derivatives(g, h, cache, M, sign=1, at='w'):
    """Push point derivatives onto the nonlinear lattice

    Parameters
    ----------
    g : (N, D) tensor
        Gradient wrt the warped points.
    h : (N, D) tensor or None
        Diagonal Hessian wrt the warped points.
    cache : dict
        Output of `warp_points` (with the lattice).
    M : (N|1, D, D) tensor
        Jacobian of the warped points wrt a lattice displacement.
    sign : {1, -1}
    at : {'w', 'p_lat'}
        Lattice coordinates at which the displacement is perturbed.

    Returns
    -------
    g : (*shape, D) tensor
        `push(sign * M' g)`
    h : (*shape, D*(D+1)//2) tensor or None
        `push(M' diag(h) M)`
    """
    grid = cache['grid'] if at == 'w' else cache['p_lat']
    shape = cache['shape']
    M = M.to(g)
    G = torch.einsum('nij,ni->nj', M.expand(len(g), *M.shape[-2:]), g)
    if sign < 0:
        G = G.neg_()
    G = _push(G, grid, shape)
    H = None
    if h is not None:
        Me = M.expand(len(h), *M.shape[-2:])
        H = torch.einsum('nik,ni,nil->nkl', Me, h, Me)
        H = _push(_sym_pack(H), grid, shape)
    return G, H


def _hom(x):
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


def points_to_affine(g, h, cache, dleft=None, dright=None, chunk=65536):
    """Chain rule from point derivatives to Lie parameters (exact GN)

    For each point, the Jacobian of the warped point wrt the parameters
    is
        Jq_n[:, k] = dB_L,k [c_n; 1]
                   + lin(B_L) lin(N) J_n lin(N)^-1 dB_R,k [p_n; 1]
    with `c_n = N (w_n + phi(w_n))` and `p_n` the input point.

    Parameters
    ----------
    g : (N, D) tensor
        Gradient wrt the warped points.
    h : (N, D) tensor or None
        Diagonal Hessian wrt the warped points.
    cache : dict
        Output of `warp_points`.
    dleft, dright : (K, D+1, D+1) tensor, optional
        Derivatives of the left and right affines wrt the parameters.

    Returns
    -------
    g : (K,) tensor
    h : (K, K) tensor or None
    """
    dim = g.shape[-1]
    ref = dleft if dleft is not None else dright
    K = ref.shape[0]
    backend = dict(dtype=ref.dtype, device=ref.device)
    gq = torch.zeros([K], **backend)
    hq = torch.zeros([K, K], **backend) if h is not None else None
    points, c = cache['points'], cache['c']
    if dright is not None:
        lin = torch.eye(dim, **backend)
        if cache['left'] is not None:
            lin = cache['left'][:dim, :dim].to(**backend)
        if cache['lattice'] is not None:
            lat = cache['lattice'][:dim, :dim].to(**backend)
            lin = lin.matmul(lat)
            ilat = torch.linalg.inv(lat)
    for i in range(0, len(g), chunk):
        sl = slice(i, i + chunk)
        Jq = 0
        if dleft is not None:
            Jq = torch.einsum('kij,nj->nik', dleft[:, :dim, :],
                              _hom(c[sl].to(**backend)))
        if dright is not None:
            R = torch.einsum('kij,nj->nik', dright[:, :dim, :],
                             _hom(points[sl].to(**backend)))
            if cache['J'] is not None:
                R = ilat.matmul(R)
                R = cache['J'][sl].to(**backend).matmul(R)
            Jq = Jq + lin.matmul(R)
        gq += torch.einsum('nik,ni->k', Jq, g[sl].to(**backend))
        if h is not None:
            hq += torch.einsum('nik,ni,nil->kl', Jq, h[sl].to(**backend), Jq)
    return gq, hq


def _left_right(pos, aff, gaff=None):
    """Left and right world affines (and their derivatives) of a
    position ('m', 'f', 's' or 'x' for no affine)"""
    left = right = dleft = dright = None
    if pos in ('m', 's'):
        left, dleft = aff, gaff
    if pos in ('f', 's'):
        right, dright = aff, gaff
    return left, right, dleft, dright


# ----------------------------------------------------------------------
#   Mean space, final transform
# ----------------------------------------------------------------------


def point_space(points, h):
    """RAS-aligned space of voxel size `h` that covers a cloud"""
    dat = points.dat if isinstance(points, PointSet) else points
    dat = dat.double()
    dim = dat.shape[-1]
    mn, mx = dat.min(0).values, dat.max(0).values
    shape = ((mx - mn) / h).ceil().long() + 1
    affine = torch.eye(dim + 1, dtype=torch.double)
    affine[:dim, :dim] *= h
    affine[:dim, -1] = mn.cpu()
    return affine, shape.tolist()


def mean_space(images=(), pointsets=(), voxel_size=None, vx_unit='mm',
               pad=0, pad_unit='%', spacing='nn'):
    """Mean space of images and point clouds.

    Each cloud is seen as a RAS-aligned image whose voxel size is its
    spacing (`PointSet.spacing`, or `point_spacing`) and whose field of
    view is its bounding box. With images only, this is `MeanSpace`.
    """
    mats, shapes = [], []
    for image in images:
        mats.append(image.affine.double().cpu())
        shapes.append(list(image.shape))
    for ps in pointsets:
        h = ps.spacing
        if h is None:
            h = plosses.point_spacing(ps.dat, spacing)
        if not h or h <= 0:
            h = 1.
        mat, shape = point_space(ps, h)
        mats.append(mat)
        shapes.append(shape)
    if not mats:
        raise ValueError('Cannot compute a mean space without images or '
                         'points')
    dim = mats[0].shape[-1] - 1
    shapes = [list(s) + [1] * (dim - len(s)) for s in shapes]
    if voxel_size is not None:
        voxel_size = py.make_list(voxel_size, dim)
    mat, shape = spatial.mean_space(torch.stack(mats), shapes,
                                    voxel_size=voxel_size, vx_unit=vx_unit,
                                    pad=pad, pad_unit=pad_unit)
    return Space([int(s) for s in shape], mat)


def transform_points(points, affine=None, nonlin=None, inverse=False):
    """Map points with a fitted transform

    Parameters
    ----------
    points : (N, D) tensor
        World coordinates.
    affine : AffineModel, optional
    nonlin : NonLinModel, optional
    inverse : bool
        If False, map fixed points to moving space (the forward
        transform). If True, map moving points to fixed space.

    Returns
    -------
    points : (N, D) tensor
    """
    phi = lattice = None
    if nonlin:
        nonlin.clear_cache()
        phi = nonlin.iexp() if inverse else nonlin.exp()
        lattice = nonlin.affine
        points = points.to(phi)
    left = right = None
    if affine:
        affine.clear_cache()
        if nonlin:
            pos = affine.position[0].lower()
            aff = affine.iexp() if inverse else affine.exp()
            if inverse:
                pos = {'m': 'f', 'f': 'm'}.get(pos, pos)
            left, right, _, _ = _left_right(pos, aff.to(points))
        else:
            aff = affine.iexp() if inverse else affine.exp()
            if affine.position[0].lower() == 's':
                aff = aff.matmul(aff)
            left = aff.to(points)
    x, _ = warp_points(points, phi, left, right, lattice)
    return x
