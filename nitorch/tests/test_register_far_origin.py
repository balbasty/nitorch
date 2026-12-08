"""`nitorch register` rigid fits should not depend on where the world origin is.

Found in Exp 4 (experiments/edt/exp4_real, TopCoW case 138): an image whose
voxels sit ~1.2 m from the world origin (CTA, z = 1185 mm), registered to an
image in an oblique frame near the origin (MRA), from a translation-only
initialisation. Every image loss diverged (EDT, MI, Dice: 35-57 mm
pseudo-landmark error), while the point losses (same geometry) converged,
and re-centring both world frames on the region of interest fixed all the
image losses. Here the same geometry, with the same synthetic content in
both images, diverges with `mse` (NaN) and `edt` (~40 mm), but is recovered
exactly once both frames are translated so that the content is at the
origin (which changes nothing but the parameterisation). A likely cause:
rotations are parameterised about the world origin, so that with a lever arm
of ~1.2 m the rotation and translation parameters are strongly coupled and
the Gauss-Newton steps overshoot.
"""
import numpy as np
import pytest
import torch

nib = pytest.importorskip('nibabel')

from nitorch.cli.registration.register import cli as cli_mod  # noqa: E402
from nitorch import io as nio  # noqa: E402

CENTRE = np.array([24., 24., 16.])
# voxel-to-world matrices of TopCoW case 138 (cropped), before re-centring
AFF_FIX = np.array([[-0.738, 0, 0, 36.75], [0, -0.738, 0, 213.3],
                    [0, 0, 0.70, 1184.6], [0, 0, 0, 1.]])
AFF_MOV = np.array([[-0.5908, 0.0155, -0.0574, 30.68],
                    [-0.0157, -0.5935, 0.0015, 29.32],
                    [-0.0568, 0.0030, 0.5972, -50.34], [0, 0, 0, 1.]])


def tubes(shape=(48, 48, 32)):
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing='ij'),
                 -1).astype(float)
    m = np.zeros(shape, np.float32)
    for p0, d in [((24, 24, 16), (1, .2, .1)), ((24, 24, 16), (.1, 1, .3)),
                  ((10, 30, 10), (.3, .2, 1))]:
        d = np.array(d) / np.linalg.norm(d)
        v = g - np.array(p0)
        r = v - (v @ d)[..., None] * d
        m[np.linalg.norm(r, axis=-1) < 1.5] = 1
    return m


def centre_of(aff):
    return aff[:3, :3] @ CENTRE + aff[:3, 3]


def setup(tmp_path, recentre):
    affF, affM = AFF_FIX.copy(), AFF_MOV.copy()
    if recentre:
        affF[:3, 3] -= centre_of(affF)
        affM[:3, 3] -= centre_of(affM)
    cF, cM = centre_of(affF), centre_of(affM)
    # rigid part of the frame change + a small known rigid offset
    U, _, Vt = np.linalg.svd(affM[:3, :3] @ np.linalg.inv(affF[:3, :3]))
    Rg = U @ Vt
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = Rg, cM - Rg @ cF
    a = np.deg2rad(4.)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0],
                  [0, 0, 1]])
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = R, cF - R @ cF + [2., -1., 1.]
    T = G @ P                       # true fixed-to-moving world transform
    m = tubes()
    nib.save(nib.Nifti1Image(m, affF), str(tmp_path / 'fix.nii.gz'))
    nib.save(nib.Nifti1Image(m, T @ affF), str(tmp_path / 'mov.nii.gz'))
    init = np.eye(4)
    init[:3, 3] = cM - cF          # translation-only (centre) initialisation
    nio.transforms.savef(torch.as_tensor(init), str(tmp_path / 'init.lta'),
                         type=1)
    pts = (affF[:3, :3] @ np.argwhere(m).T).T + affF[:3, 3]
    return T, pts


def register(tmp_path, loss, monkeypatch):
    out = {}
    orig = cli_mod.run

    def spy(*a, **k):
        res = orig(*a, **k)
        out['affine'] = res[0]
        return res
    monkeypatch.setattr(cli_mod, 'run', spy)
    cli_mod._cli(['-v', '0', '@loss', loss,
                  '@@fix', str(tmp_path / 'fix.nii.gz'), '-o', 'false',
                  '@@mov', str(tmp_path / 'mov.nii.gz'), '-o', 'false',
                  '@affine', 'rigid', '-i', str(tmp_path / 'init.lta'),
                  '-o', 'false'])
    A = out['affine'].exp(recompute=True).double()
    if out['affine'].position[0] == 's':
        A = A.matmul(A)
    return A.numpy()


def max_error(A, T, pts):
    d = pts @ (A[:3, :3] - T[:3, :3]).T + (A[:3, 3] - T[:3, 3])
    err = np.linalg.norm(d, axis=-1).max()
    return np.inf if not np.isfinite(err) else err


@pytest.mark.parametrize('loss', ['mse', 'edt'])
def test_rigid_recovered_near_origin(tmp_path, monkeypatch, loss):
    T, pts = setup(tmp_path, recentre=True)
    assert max_error(register(tmp_path, loss, monkeypatch), T, pts) < 0.5


@pytest.mark.xfail(strict=True, reason='rigid image registration diverges '
                   'when the images are ~1.2 m from the world origin '
                   '(rotation about the origin); found in EDT Exp 4')
@pytest.mark.parametrize('loss', ['mse', 'edt'])
def test_rigid_recovered_far_from_origin(tmp_path, monkeypatch, loss):
    T, pts = setup(tmp_path, recentre=False)
    assert max_error(register(tmp_path, loss, monkeypatch), T, pts) < 0.5
