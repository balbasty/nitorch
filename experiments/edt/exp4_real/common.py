"""Shared helpers for Exp 4 (real data): I/O, registration wrapper, metrics.

Conventions
-----------
* World coordinates are NIfTI RAS, in mm.
* `A` (4x4) is the forward affine of nitorch register: it maps *fixed*
  world coordinates to *moving* world coordinates (the moved image is
  `mov(A x)`). Fixed landmarks are mapped with `A` and compared with the
  moving landmarks; moving structures are brought into fixed space with
  `inv(A)` (checked on a known transform in `run.py --check`).
"""
import io as _io
import contextlib
import os
import resource
import sys
import time

# use the nitorch of this checkout
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------
#   I/O
# ----------------------------------------------------------------------

def load(path, dtype=np.float32):
    img = nib.load(path)
    return np.asarray(img.dataobj).astype(dtype), img.affine.astype(np.float64)


def save(path, dat, affine):
    nib.save(nib.Nifti1Image(dat, affine), path)


def vox2world(ijk, affine):
    ijk = np.asarray(ijk, dtype=np.float64)
    return ijk @ affine[:3, :3].T + affine[:3, 3]


def world2vox(xyz, affine):
    inv = np.linalg.inv(affine)
    return np.asarray(xyz) @ inv[:3, :3].T + inv[:3, 3]


def apply_affine(A, xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz @ A[:3, :3].T + A[:3, 3]


def write_points(path, xyz, labels=None):
    xyz = np.asarray(xyz, dtype=np.float64)
    with open(path, 'w') as f:
        f.write('x,y,z' + (',label' if labels is not None else '') + '\n')
        if labels is None:
            np.savetxt(f, xyz, delimiter=',', fmt='%.5f')
        else:
            arr = np.concatenate([xyz, np.asarray(labels)[:, None]], 1)
            np.savetxt(f, arr, delimiter=',',
                       fmt=['%.5f', '%.5f', '%.5f', '%d'])


def read_points(path):
    arr = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return arr


def save_lta(path, A):
    import torch
    from nitorch import io as nio
    nio.transforms.savef(torch.as_tensor(A, dtype=torch.double), path,
                         type=1)


def voxel_size(affine):
    return np.sqrt((affine[:3, :3] ** 2).sum(0))


# ----------------------------------------------------------------------
#   Geometry
# ----------------------------------------------------------------------

def rigid_matrix(rot_deg_axis, angle_deg, t, center):
    """Rigid transform x -> R (x - c) + c + t (rotation about `center`)"""
    axis = np.asarray(rot_deg_axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    a = np.deg2rad(angle_deg)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = center - R @ center + np.asarray(t)
    return M


def random_rigid(rng, trans_mm, rot_deg, center):
    """Random direction / axis, fixed magnitudes"""
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    ax = rng.normal(size=3)
    return rigid_matrix(ax, rot_deg, trans_mm * d, center)


def skeleton_points(mask, affine, labels=None):
    from skimage.morphology import skeletonize
    sk = skeletonize(mask.astype(bool))
    ijk = np.argwhere(sk)
    xyz = vox2world(ijk, affine)
    if labels is not None:
        return xyz, labels[tuple(ijk.T)]
    return xyz


def junction_landmarks(lab, affine, min_vox=1):
    """Pseudo-landmarks at the junctions of adjacent labelled segments.

    For each pair (a, b) of touching classes (26-connectivity), the
    landmark is the world centroid of the voxels of `a` touching `b` and
    of `b` touching `a`. Returns {"a-b": [x, y, z]}.
    """
    classes = [int(c) for c in np.unique(lab) if c]
    st = np.ones([3, 3, 3], bool)
    dil = {c: ndimage.binary_dilation(lab == c, st) for c in classes}
    out = {}
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            m = ((lab == a) & dil[b]) | ((lab == b) & dil[a])
            n = int(m.sum())
            if n >= min_vox:
                out[f'{a}-{b}'] = vox2world(np.argwhere(m).mean(0),
                                            affine).tolist()
    return out


# ----------------------------------------------------------------------
#   Metrics
# ----------------------------------------------------------------------

def tre(A, lm_fix, lm_mov):
    """TRE (mm) of paired landmarks: |A x_fix - x_mov|"""
    return np.linalg.norm(apply_affine(A, lm_fix) - lm_mov, axis=-1)


def nn_dist(a, b):
    """Distance from each point of a to the closest point of b"""
    if len(a) == 0 or len(b) == 0:
        return np.full(len(a), np.nan)
    return cKDTree(b).query(a, workers=2)[0]


def centreline_metrics(skel_fix, skel_mov_in_fix):
    d_fm = nn_dist(skel_fix, skel_mov_in_fix)
    d_mf = nn_dist(skel_mov_in_fix, skel_fix)
    return dict(
        cl_mean=0.5 * (d_fm.mean() + d_mf.mean()),
        cl_hd95=max(np.percentile(d_fm, 95), np.percentile(d_mf, 95)),
        recall_1mm=float((d_fm <= 1).mean()),
        recall_2mm=float((d_fm <= 2).mean()),
    )


def segment_centreline(skel_fix, lab_fix, skel_mov_in_fix, lab_mov):
    """Mean over shared classes of the per-segment symmetric centreline
    distance"""
    vals = []
    for c in np.intersect1d(np.unique(lab_fix), np.unique(lab_mov)):
        if c == 0:
            continue
        a, b = skel_fix[lab_fix == c], skel_mov_in_fix[lab_mov == c]
        if len(a) < 2 or len(b) < 2:
            continue
        vals.append(0.5 * (nn_dist(a, b).mean() + nn_dist(b, a).mean()))
    return float(np.mean(vals)) if vals else np.nan


def hd95_points(a, b):
    return max(np.percentile(nn_dist(a, b), 95),
               np.percentile(nn_dist(b, a), 95))


def warp_mask(mov_mask, mov_aff, fix_shape, fix_aff, A=None, phi=None):
    """Warp a moving mask into the fixed grid (linear, 0.5 threshold).

    `A`: fixed->moving world affine; or `phi`: (X, Y, Z, 3) fixed->moving
    world coordinates of each fixed voxel.
    """
    if phi is None:
        ijk = np.stack(np.meshgrid(*[np.arange(s) for s in fix_shape],
                                   indexing='ij'), -1).reshape(-1, 3)
        xyz = apply_affine(A @ fix_aff, ijk)
    else:
        xyz = phi.reshape(-1, 3)
    vox = world2vox(xyz, mov_aff)
    w = ndimage.map_coordinates(mov_mask.astype(np.float32), vox.T,
                                order=1, mode='constant', cval=0)
    return (w.reshape(fix_shape) >= 0.5)


def cldice(v_fix, v_mov):
    from skimage.morphology import skeletonize
    s_fix = skeletonize(v_fix)
    s_mov = skeletonize(v_mov)
    tprec = (s_mov & v_fix).sum() / max(s_mov.sum(), 1)
    tsens = (s_fix & v_mov).sum() / max(s_fix.sum(), 1)
    if tprec + tsens == 0:
        return 0.
    return float(2 * tprec * tsens / (tprec + tsens))


def affine_stats(A):
    s = np.linalg.svd(A[:3, :3], compute_uv=False)
    return dict(det=float(np.linalg.det(A[:3, :3])), sv_max=float(s[0]),
                sv_min=float(s[-1]))


# ----------------------------------------------------------------------
#   Registration (nitorch register CLI, in process)
# ----------------------------------------------------------------------

def full_affine(affine):
    aff = affine.exp(recompute=True).double()
    if affine.position[0] == 's':
        aff = aff.matmul(aff)
    return aff.detach().cpu().numpy()


LAST = {}     # objects of the last `register` call (affine, nonlin)


def register(args, quiet=True):
    """Run `nitorch register ARGS` in process.

    Returns (A, nonlin, seconds). A maps fixed to moving world.
    """
    import warnings
    from nitorch.cli.registration.register import cli as cli_mod
    captured = {}
    orig = cli_mod.run

    def spy(*a, **k):
        out = orig(*a, **k)
        captured['affine'], captured['nonlin'] = out
        return out

    cli_mod.run = spy
    buf = _io.StringIO()
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if quiet:
                with contextlib.redirect_stdout(buf):
                    cli_mod._cli([str(a) for a in args])
            else:
                cli_mod._cli([str(a) for a in args])
    finally:
        cli_mod.run = orig
    sec = time.perf_counter() - t0
    LAST.clear()
    LAST.update(captured)
    aff = captured.get('affine')
    A = full_affine(aff) if aff is not None else np.eye(4)
    return A, captured.get('nonlin'), sec


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def setup_threads(n=2):
    os.environ.setdefault('OMP_NUM_THREADS', str(n))
    os.environ.setdefault('MKL_NUM_THREADS', str(n))
    import torch
    torch.set_num_threads(n)
    torch.manual_seed(0)
    np.random.seed(0)
