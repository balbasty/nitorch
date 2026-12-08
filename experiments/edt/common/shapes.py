"""Synthetic structures with exactly known geometry (2D and 3D, in mm).

Every structure is centred on the origin and is described by dense samples
(points on the ideal, infinitely thin structure), so that it can be
transformed exactly and rasterised at any resolution (see `raster`).

Analytic shapes
---------------
`landmarks`, `helix`, `spiral` (2D curve), `sphere` (a circle in 2D),
`ellipsoid` (an ellipse in 2D). Each returns a `Shape` with its samples and
codimension (`dim` minus the dimension of the manifold).

Random branching trees
----------------------
`random_tree` grows a binary tree of smooth (bowed) branches. Branch `i`
starts where its parent ends, so the bifurcations are known exactly
(`Tree.bifurcations`). `delete_subtrees` removes random subtrees (a branch
and all its descendants), as unmatched branches, and `split_unmatched`
assigns the removed subtrees to one image or the other.
"""
import math
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Shape:
    """Dense samples of a thin structure.

    name : str
    dim : int
        Spatial dimension (2 or 3)
    codim : int
        Codimension (dim - dimension of the manifold): 1 for surfaces (and
        curves in 2D), 2 for curves in 3D (and points in 2D), 3 for points
        in 3D.
    points : (N, dim) array
        Samples on the structure, in mm.
    """
    name: str
    dim: int
    codim: int
    points: np.ndarray


# ----------------------------------------------------------------------
#   analytic shapes
# ----------------------------------------------------------------------

def landmarks(dim=3, n=12, radius=10., min_sep=4., seed=0):
    """`n` random points in a ball, at least `min_sep` mm apart."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-radius, radius, dim)
        if np.linalg.norm(p) > radius:
            continue
        if all(np.linalg.norm(p - q) >= min_sep for q in pts):
            pts.append(p)
    return Shape('points', dim, dim, np.asarray(pts))


def helix(radius=6., pitch=6., turns=3., spacing=0.05):
    """3D helix along z, centred on the origin."""
    length_per_turn = math.hypot(2 * math.pi * radius, pitch)
    n = int(math.ceil(turns * length_per_turn / spacing)) + 1
    t = np.linspace(0, turns * 2 * math.pi, n)
    z = pitch * t / (2 * math.pi) - pitch * turns / 2
    pts = np.stack([radius * np.cos(t), radius * np.sin(t), z], -1)
    return Shape('helix', 3, 2, pts)


def spiral(r0=2., r1=10., turns=2.5, spacing=0.05):
    """2D Archimedean spiral (the 2D counterpart of the helix)."""
    tt = np.linspace(0, 1, 200001)
    th = 2 * math.pi * turns * tt
    r = r0 + (r1 - r0) * tt
    pts = np.stack([r * np.cos(th), r * np.sin(th)], -1)
    return Shape('spiral', 2, 1, _resample(pts, spacing))


def sphere(dim=3, radius=9., spacing=0.05):
    """Sphere (3D, codim 1) or circle (2D, codim 1)."""
    return ellipsoid(dim, [radius] * dim, spacing, name='sphere')


def ellipsoid(dim=3, axes=(11., 7., 5.), spacing=0.05, name='ellipsoid'):
    """Axis-aligned ellipsoid (3D) or ellipse (2D), sampled densely
    enough that neighbouring samples are less than `spacing` apart."""
    axes = np.asarray(axes[:dim], dtype=float)
    if dim == 2:
        n = int(math.ceil(2 * math.pi * axes.max() / spacing))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        pts = np.stack([np.cos(t), np.sin(t)], -1) * axes
    else:
        # Fibonacci sphere, stretched; density set by the largest axis
        n = int(math.ceil(4 * math.pi * axes.max() ** 2 / spacing ** 2))
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        r = np.sqrt(1 - z * z)
        phi = math.pi * (3 - math.sqrt(5)) * i
        pts = np.stack([r * np.cos(phi), r * np.sin(phi), z], -1) * axes
    return Shape(name, dim, 1, pts)


def _resample(poly, spacing):
    """Resample a polyline at (at most) `spacing` mm."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=-1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(math.ceil(s[-1] / spacing)) + 1, 2)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, d])
                     for d in range(poly.shape[1])], -1)


# ----------------------------------------------------------------------
#   random branching trees
# ----------------------------------------------------------------------

@dataclass
class Tree:
    """Binary tree of smooth branches.

    branches : list of (n_i, dim) arrays
        Centreline of each branch (polyline sampled every `spacing` mm),
        from its start (the parent's end) to its end.
    parent : list of int
        Index of the parent branch (-1 for the root).
    depth : list of int
        Generation of each branch (0 for the root).
    radius : list of float
        Vessel radius of each branch, in mm (used by `raster.tubes`).
    """
    dim: int
    branches: list
    parent: list
    depth: list
    radius: list
    children: list = field(default_factory=list)

    def __post_init__(self):
        self.children = [[] for _ in self.branches]
        for i, p in enumerate(self.parent):
            if p >= 0:
                self.children[p].append(i)

    def __len__(self):
        return len(self.branches)

    def subtree(self, i):
        """Indices of branch `i` and all its descendants."""
        out, todo = [], [i]
        while todo:
            j = todo.pop()
            out.append(j)
            todo.extend(self.children[j])
        return out

    def bifurcations(self, keep=None):
        """Exact bifurcation points: ends of the branches that have
        children. With `keep` (set of branch indices), only bifurcations
        whose parent and at least one child are kept (i.e., visible
        junctions or bends of the kept structure).

        Returns
        -------
        points : (B, dim) array
        index : (B,) array of the parent branch index
        """
        idx = []
        for i, ch in enumerate(self.children):
            if not ch:
                continue
            if keep is not None:
                if i not in keep or not any(c in keep for c in ch):
                    continue
            idx.append(i)
        pts = np.asarray([self.branches[i][-1] for i in idx]).reshape(
            [-1, self.dim])
        return pts, np.asarray(idx, dtype=int)

    def points(self, keep=None, with_index=False):
        """Centreline samples of the kept branches."""
        keep = range(len(self)) if keep is None else sorted(keep)
        pts = [self.branches[i] for i in keep]
        out = np.concatenate(pts, 0)
        if with_index:
            ids = np.concatenate([np.full(len(self.branches[i]), i)
                                  for i in keep])
            return out, ids
        return out

    def length(self, keep=None):
        keep = range(len(self)) if keep is None else keep
        return float(sum(np.linalg.norm(np.diff(self.branches[i], axis=0),
                                        axis=-1).sum() for i in keep))

    def as_shape(self, keep=None, name='tree'):
        return Shape(name, self.dim, self.dim - 1, self.points(keep))


def _unit(v):
    return v / np.linalg.norm(v)


def _perpendicular(d, rng):
    """Random unit vector perpendicular to `d`."""
    if len(d) == 2:
        return np.array([-d[1], d[0]]) * rng.choice([-1, 1])
    while True:
        u = rng.normal(size=3)
        u = u - u.dot(d) * d
        if np.linalg.norm(u) > 1e-3:
            return _unit(u)


def random_tree(dim=3, depth=4, root_length=12., length_ratio=0.75,
                angle=(25., 50.), bow=0.12, root_radius=1.5,
                radius_ratio=0.75, min_radius=0.5, start=None,
                direction=None, max_radius=None, spacing=0.05, seed=0):
    """Random binary tree of bowed branches.

    Parameters
    ----------
    dim : {2, 3}
    depth : int
        Number of generations after the root (2**(depth+1) - 1 branches).
    root_length : float
        Length of the root branch (mm). Children are shorter by
        `length_ratio` (with +-15% jitter).
    angle : (float, float)
        Range of the angle (deg) between a child and its parent's end
        tangent; the two children go to opposite sides.
    bow : float
        Maximum lateral deviation of a branch from its chord, as a
        fraction of its length (smooth sin bow).
    root_radius, radius_ratio, min_radius : float
        Vessel radius (mm) per generation.
    start, direction : array, optional
        Start point and direction of the root (default: from the
        origin minus half the root length, along x).
    max_radius : float, optional
        Branches are shortened so that they stay inside this ball.
    spacing : float
        Sampling of the centrelines (mm).
    seed : int
    """
    rng = np.random.default_rng(seed)
    d0 = _unit(np.asarray(direction if direction is not None else
                          [1.] + [0.] * (dim - 1), dtype=float))
    p0 = (np.asarray(start, dtype=float) if start is not None
          else -0.5 * root_length * d0)
    branches, parent, depths, radii = [], [], [], []
    # (start, direction, length, parent, depth)
    todo = [(p0, d0, root_length, -1, 0)]
    while todo:
        p, d, L, par, g = todo.pop(0)
        if max_radius is not None:
            # turn towards the centre, then shorten, so that the chord
            # (and the bow, roughly) ends inside the ball
            for _ in range(10):
                if np.linalg.norm(p + L * d) <= max_radius - bow * L:
                    break
                d = _unit(d - 0.3 * _unit(p))
            for _ in range(50):
                if np.linalg.norm(p + L * d) <= max_radius or L < 2:
                    break
                L *= 0.85
        u = _perpendicular(d, rng)
        b = bow * L * rng.uniform(-1, 1)
        t = np.linspace(0, 1, max(int(math.ceil(1.3 * L / spacing)), 8))
        poly = p + t[:, None] * L * d + (b * np.sin(math.pi * t))[:, None] * u
        poly = _resample(poly, spacing)
        branches.append(poly)
        parent.append(par)
        depths.append(g)
        radii.append(max(root_radius * radius_ratio ** g, min_radius))
        me = len(branches) - 1
        if g >= depth:
            continue
        tangent = _unit(poly[-1] - poly[-2])
        v = _perpendicular(tangent, rng)
        for sign in (1, -1):
            a = math.radians(rng.uniform(*angle))
            dc = _unit(math.cos(a) * tangent + sign * math.sin(a) * v)
            Lc = L * length_ratio * rng.uniform(0.85, 1.15)
            todo.append((poly[-1], dc, Lc, me, g + 1))
    return Tree(dim, branches, parent, depths, radii)


def delete_subtrees(tree, fraction, seed=0, protect_depth=1):
    """Choose random subtrees whose branches make up (about) `fraction`
    of all branches.

    Subtrees are rooted at branches of depth > `protect_depth`, so that
    the trunk is always shared. Candidates larger than the remaining
    budget are skipped, so the count overshoots by at most one subtree.

    Returns
    -------
    subtrees : list of list of int
        Branch indices of each deleted subtree (disjoint).
    """
    rng = np.random.default_rng(seed)
    n = len(tree)
    target = int(round(fraction * n))
    deleted, subtrees = set(), []
    order = rng.permutation(n)
    for i in order:
        if len(deleted) >= target:
            break
        if tree.depth[i] <= protect_depth or i in deleted:
            continue
        # skip if an ancestor is deleted
        j, anc = tree.parent[i], False
        while j >= 0:
            if j in deleted:
                anc = True
                break
            j = tree.parent[j]
        if anc:
            continue
        sub = tree.subtree(i)
        if deleted.intersection(sub):
            continue
        if len(deleted) + len(sub) > target + max(1, target // 4):
            continue
        subtrees.append(sub)
        deleted.update(sub)
    return subtrees


def split_unmatched(tree, subtrees, seed=0):
    """Assign each deleted subtree to one image: it is removed from the
    fixed image or from the moving image (alternately, after a random
    shuffle), so that unmatched branches exist in only one image.

    Returns
    -------
    keep_fix, keep_mov : set of int
        Branches present in each image.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subtrees))
    keep_fix, keep_mov = set(range(len(tree))), set(range(len(tree)))
    for k, i in enumerate(order):
        (keep_fix if k % 2 else keep_mov).difference_update(subtrees[i])
    return keep_fix, keep_mov
