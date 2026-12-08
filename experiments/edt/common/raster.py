"""Lattices, rasterisation and reference distances.

A `Grid` is a regular lattice centred on the origin, with isotropic voxels:
voxel `i` (along each axis) has world coordinate `(i - n//2) * vx`, so that
a 1 mm grid of `n` voxels and a 0.25 mm grid of `4 n` voxels share their
voxel centres (`hr.subsample(4)` takes the coarse centres exactly).

Rasterisation marks the voxel whose centre is closest to each sample
(`points`: 1-voxel thick structures), or every voxel within a radius of a
centreline (`tubes`). Reference distances: `edt` (scipy EDT of a label
map, in mm) and `nearest` (exact distance to the closest sample, with a
k-d tree, and the unit direction from it).
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class Grid:
    shape: tuple
    vx: float = 1.

    @property
    def dim(self):
        return len(self.shape)

    @property
    def offset(self):
        return np.asarray([n // 2 for n in self.shape], dtype=float)

    def affine(self):
        """Voxel-to-world matrix ((dim+1, dim+1) numpy array)."""
        a = np.eye(self.dim + 1)
        a[:self.dim, :self.dim] *= self.vx
        a[:self.dim, -1] = -self.offset * self.vx
        return a

    def world(self):
        """World coordinates of all voxel centres, (*shape, dim)."""
        axes = [(np.arange(n) - n // 2) * self.vx for n in self.shape]
        return np.stack(np.meshgrid(*axes, indexing='ij'), -1)

    def to_voxel(self, pts):
        return np.asarray(pts) / self.vx + self.offset

    def inside(self, pts, margin=0.):
        v = self.to_voxel(pts)
        hi = np.asarray(self.shape) - 1
        return np.all((v >= margin) & (v <= hi - margin), -1)

    def subsample(self, factor):
        """Coarse grid whose voxel centres are a subset of this one's
        (requires shapes divisible by `factor`)."""
        return Grid(tuple(n // factor for n in self.shape), self.vx * factor)


def points(pts, grid, dtype=bool):
    """Label map with the voxels closest to the samples set to 1.
    Samples out of the field of view are dropped."""
    lab = np.zeros(grid.shape, dtype)
    v = np.round(grid.to_voxel(pts)).astype(int)
    ok = np.all((v >= 0) & (v < np.asarray(grid.shape)), -1)
    lab[tuple(v[ok].T)] = 1
    return lab


def tubes(centrelines, radii, grid):
    """Label map of tubes of the given radii around centrelines (at least
    1 voxel thick: the voxel closest to each sample is always set).

    centrelines : list of (n_i, dim) arrays
    radii : list of float (mm)
    """
    lab = np.zeros(grid.shape, bool)
    for poly, r in zip(centrelines, radii):
        lab |= points(poly, grid)
        lo = np.floor(grid.to_voxel(poly.min(0) - r)).astype(int)
        hi = np.ceil(grid.to_voxel(poly.max(0) + r)).astype(int) + 1
        lo = np.clip(lo, 0, None)
        hi = np.minimum(hi, grid.shape)
        if np.any(hi <= lo):
            continue
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        axes = [(np.arange(a, b) - n // 2) * grid.vx
                for a, b, n in zip(lo, hi, grid.shape)]
        xyz = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
        d, _ = cKDTree(poly).query(xyz.reshape(-1, grid.dim))
        lab[sl] |= (d <= r).reshape(xyz.shape[:-1])
    return lab


def edt(labels, vx=1.):
    """Distance (mm) of each voxel centre to the closest label voxel."""
    return ndimage.distance_transform_edt(~labels.astype(bool),
                                          sampling=vx).astype(np.float32)


def nearest(query, samples, chunk=2 ** 18):
    """Exact distance to (and unit direction from) the closest sample.

    Returns
    -------
    dist : (N,) array
    direction : (N, dim) array
        `(query - closest) / dist` (zero where dist == 0)
    """
    tree = cKDTree(samples)
    query = np.asarray(query, dtype=float)
    dist = np.empty(len(query))
    direc = np.zeros_like(query)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]
        d, i = tree.query(q)
        dist[s:s + chunk] = d
        with np.errstate(invalid='ignore', divide='ignore'):
            n = (q - samples[i]) / d[:, None]
        n[d == 0] = 0
        direc[s:s + chunk] = n
    return dist, direc
