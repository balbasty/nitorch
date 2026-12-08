"""Lung250M-4B preprocessing (point clouds only: the CT images and the
vessel segmentations are not on zenodo; the images are distributed from
GitHub, which this session cannot reach).

Per case (fixed = case_XXX_1, moving = case_XXX_2; checked: the first
three corrfield columns lie on the vessels of cloud _1, the last three on
those of cloud _2, in the same mm frame):
  * points: the three clouds of the release, [0] 8192 points, [1] ~40k
    skeleton points, [2] ~1.3M vessel points (0.5 mm lattice). Written as
    {fix,mov}_p8k.csv, {fix,mov}_skel.csv, {fix,mov}_vox.csv (the voxel
    cloud subsampled to N_VOX points, seeded).
  * rasterisation (for EDT and Dice): the ~1.3M vessel points are
    rasterised on a common RAS grid of VX mm covering both clouds + MARGIN
    mm: a voxel is vessel if it contains a point ({fix,mov}_ves.nii.gz).
    This thickens vessels thinner than VX (documented in SUMMARY.md).
  * keypoints: corrfieldTr/case_XXX.csv (automatic CorrField
    correspondences, ~5k per case; not manual landmarks): kp_fix, kp_mov.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DATA = '/home/user/data'
SRC = f'{DATA}/lung250m4b'
DST = f'{DATA}/lung_prep'
VX = 2.0
MARGIN = 10.
N_VOX = 100_000
N_CASES = 12        # 2 tuning + 10 test, seeded subset of the 97 cases
SEED = 0


def load_cloud(case, side):
    import torch
    out = []
    for kind in ('coordinates', 'distance', 'artery_vein'):
        out.append([t.numpy() for t in torch.load(
            f'{SRC}/cloudsTr/{kind}/case_{case}_{side}.pth',
            weights_only=True)])
    return out


def split():
    cases = sorted(f[5:8] for f in os.listdir(f'{SRC}/corrfieldTr')
                   if f.endswith('.csv'))
    rng = random.Random(SEED)
    chosen = rng.sample(cases, N_CASES)
    return dict(tune=chosen[:2], test=chosen[2:], all=cases)


def rasterise(xyz, aff, shape):
    ijk = np.round(C.world2vox(xyz, aff)).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(shape)), 1)
    out = np.zeros(shape, np.float32)
    out[tuple(ijk[ok].T)] = 1
    return out


def prep_lung(cases=None):
    os.makedirs(DST, exist_ok=True)
    sp = split()
    with open(f'{DST}/split.json', 'w') as f:
        json.dump(sp, f, indent=1)
    cases = cases or sp['tune'] + sp['test']
    rng = np.random.default_rng(SEED)
    for case in cases:
        d = f'{DST}/{case}'
        if os.path.exists(f'{d}/meta.json'):
            continue
        os.makedirs(d, exist_ok=True)
        fx, mv = load_cloud(case, 1), load_cloud(case, 2)
        allp = np.concatenate([fx[0][2], mv[0][2]])
        lo = allp.min(0) - MARGIN
        hi = allp.max(0) + MARGIN
        shape = tuple(int(v) for v in np.ceil((hi - lo) / VX) + 1)
        aff = np.eye(4)
        aff[:3, :3] *= VX
        aff[:3, 3] = lo
        meta = dict(vx=VX, shape=list(shape))
        for name, cl in (('fix', fx), ('mov', mv)):
            coords = cl[0]
            ves = rasterise(coords[2], aff, shape)
            C.save(f'{d}/{name}_ves.nii.gz', ves, aff)
            C.write_points(f'{d}/{name}_p8k.csv', coords[0])
            C.write_points(f'{d}/{name}_skel.csv', coords[1])
            idx = rng.choice(len(coords[2]), min(N_VOX, len(coords[2])),
                             replace=False)
            C.write_points(f'{d}/{name}_vox.csv', coords[2][idx])
            meta[name] = dict(n8k=len(coords[0]), nskel=len(coords[1]),
                              nvox=len(coords[2]), nras=int(ves.sum()),
                              com=coords[2].mean(0).tolist())
        kp = np.loadtxt(f'{SRC}/corrfieldTr/case_{case}.csv', delimiter=',')
        np.save(f'{d}/kp_fix.npy', kp[:, :3])
        np.save(f'{d}/kp_mov.npy', kp[:, 3:])
        meta['nkp'] = len(kp)
        meta['init_tre'] = float(np.linalg.norm(kp[:, 3:] - kp[:, :3], axis=1).mean())
        with open(f'{d}/meta.json', 'w') as f:
            json.dump(meta, f, indent=1)
        print(case, json.dumps(meta), flush=True)


if __name__ == '__main__':
    prep_lung(sys.argv[1:] or None)
