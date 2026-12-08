"""Shared code for the EDT-loss experiments (see ../HANDOFF.md).

Import from an experiment's `run.py` with::

    sys.path.insert(0, <path to experiments/edt>)
    from common import shapes, raster, transforms, estimators

Modules
-------
shapes
    Analytic shapes (landmarks, helix/spiral, sphere/circle,
    ellipsoid/ellipse) as dense samples, and a random binary branching
    tree generator with exactly known bifurcations, subtree deletion and
    assignment of unmatched branches to one image.
raster
    Centred lattices whose voxel centres nest across resolutions,
    rasterisation (thin, or tubes), scipy EDT and exact k-d tree distances.
transforms
    Known warps `psi` (fixed -> moving): rigid, similarity, anisotropic,
    shear, generic affine, and affine + smooth Gaussian-bump field (with
    its exact Jacobian and a fixed-point inverse).
estimators
    Estimators of the warped distance (none, point-to-point via the
    library, point-to-plane, finite differences) and a point-to-plane
    `Modulation` that can be patched into `nitorch register`
    (`use_point_to_plane`). Point-to-plane is experiment-only.
local_jacobian
    Distance modulation by the full local Jacobian of the warp in the
    nonlinear steps (`use_local_jacobian`; experiment-only, Exp 5b).
register
    In-process `nitorch register` driver returning the fitted objects,
    mapping of world points with the fitted transform, a `Recorder` of
    the objective terms / EDT precision per pyramid level, and patches
    for the EDT prior dof and `DISTANCE_EPS`.

Checks: `pytest experiments/edt/common`.
"""
import os
import sys

# the nitorch under test is the one of this checkout
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# experiments are CPU-only and single-threaded (shared machine)
os.environ.setdefault('OMP_NUM_THREADS', '1')
