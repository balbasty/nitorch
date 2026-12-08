"""Exp 4 preprocessing (TopCoW and Lung250M-4B).

TopCoW (per patient, per modality ct/mr):
  1. Crop to the CoW ROI bounding box (roi_loc_labelsTr) + MARGIN mm.
  2. Spacing: native, except that axes finer than 0.45 mm (the MRA
     in-plane 0.3 mm) are block-pooled by round(0.6/vx) -> ~0.6 mm, for CPU
     time. Pooling is exact (no interpolation): intensity = block mean;
     vessel = vessel fraction >= 0.5; class = most frequent vessel class.
     CTA (0.4-0.55 x 0.4-0.55 x 0.5-0.75 mm) stays native.
  3. Outputs (under /home/user/data/topcow_prep/<id>/):
       {mod}_img.nii.gz  float32 intensity crop
       {mod}_lab.nii.gz  uint8 CoW class labels (TopCoW codes)
       {mod}_ves.nii.gz  float32 binary "all vessels" mask (registration)
       {mod}_vox.csv     vessel voxel centres (world RAS mm)
       {mod}_skel.csv    3D skeleton points (skimage), with class label
       {mod}_lmk.json    junction pseudo-landmarks, computed on the
                         *native* (unpooled) labels
       meta.json

Lung250M-4B: see `prep_lung`.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DATA = '/home/user/data'
MARGIN = 10.          # mm around the CoW ROI (10 rather than 20: CPU time)
RECENTRE = True       # world origin at the ROI centre
FINE = 0.45           # axes finer than this are pooled to ~0.6 mm


def read_roi(path):
    txt = open(path).read()
    size = [int(v) for v in re.search(r'Size.*?:\s*([\d ]+)', txt).group(1).split()]
    loc = [int(v) for v in re.search(r'Location.*?:\s*([\d ]+)', txt).group(1).split()]
    return np.array(loc), np.array(size)


def crop_box(shape, affine, loc, size, margin):
    vx = C.voxel_size(affine)
    m = np.ceil(margin / vx).astype(int)
    lo = np.maximum(loc - m, 0)
    hi = np.minimum(loc + size + m, shape)
    return lo, hi


def pool(arr, f, how):
    """Block pooling by integer factors f (crop to a multiple first)."""
    sh = [s // k * k for s, k in zip(arr.shape, f)]
    arr = arr[:sh[0], :sh[1], :sh[2]]
    r = arr.reshape(sh[0] // f[0], f[0], sh[1] // f[1], f[1],
                    sh[2] // f[2], f[2])
    r = r.transpose(0, 2, 4, 1, 3, 5).reshape(*[s // k for s, k in zip(sh, f)], -1)
    if how == 'mean':
        return r.mean(-1)
    if how == 'label':
        ves = (r > 0).mean(-1) >= 0.5
        out = np.zeros(ves.shape, np.uint8)
        # most frequent nonzero class in the block
        cls = np.unique(r)
        cls = cls[cls > 0]
        counts = np.stack([(r == c).sum(-1) for c in cls], -1)
        out[ves] = cls[counts[ves].argmax(-1)]
        return out
    raise ValueError(how)


def prep_topcow_one(cid, src, dst):
    os.makedirs(dst, exist_ok=True)
    meta = {}
    for mod in ('ct', 'mr'):
        img, aff = C.load(f'{src}/imagesTr/topcow_{mod}_{cid}_0000.nii.gz')
        lab, aff_l = C.load(f'{src}/cow_seg_labelsTr/topcow_{mod}_{cid}.nii.gz',
                            np.uint8)
        assert np.allclose(aff, aff_l, atol=1e-4) and img.shape == lab.shape
        loc, size = read_roi(f'{src}/roi_loc_labelsTr/topcow_{mod}_{cid}.txt')
        lo, hi = crop_box(img.shape, aff, loc, size, MARGIN)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        img, lab = img[sl], lab[sl]
        aff_c = aff.copy()
        aff_c[:3, 3] = C.vox2world(lo, aff)
        # Re-centre the world frame on the ROI centre (each scan has its
        # own frame anyway: the CTA and MRA frames are unrelated). Some
        # scans sit > 1 m from the origin (e.g. z = 1200 mm), where the
        # image-based affine fits diverge (see SUMMARY / the xfail test).
        centre = C.vox2world(loc + (size - 1) / 2, aff) if RECENTRE else 0 * loc
        aff_c[:3, 3] -= centre
        # landmarks on native labels
        lmk = C.junction_landmarks(lab, aff_c)
        vx = C.voxel_size(aff_c)
        f = [max(1, int(round(0.6 / v))) if v < FINE else 1 for v in vx]
        if any(k > 1 for k in f):
            img = pool(img, f, 'mean').astype(np.float32)
            lab = pool(lab, f, 'label')
            aff_p = aff_c.copy()
            aff_p[:3, :3] = aff_c[:3, :3] * np.array(f)[None, :]
            # voxel centre of block (0,0,0) is at native (f-1)/2
            aff_p[:3, 3] = C.vox2world((np.array(f) - 1) / 2, aff_c)
            aff_c = aff_p
        ves = (lab > 0).astype(np.float32)
        C.save(f'{dst}/{mod}_img.nii.gz', img.astype(np.float32), aff_c)
        C.save(f'{dst}/{mod}_lab.nii.gz', lab.astype(np.uint8), aff_c)
        C.save(f'{dst}/{mod}_ves.nii.gz', ves, aff_c)
        vox = C.vox2world(np.argwhere(lab > 0), aff_c)
        C.write_points(f'{dst}/{mod}_vox.csv', vox)
        sk, skl = C.skeleton_points(lab > 0, aff_c, labels=lab)
        C.write_points(f'{dst}/{mod}_skel.csv', sk, skl)
        with open(f'{dst}/{mod}_lmk.json', 'w') as fobj:
            json.dump(lmk, fobj, indent=1)
        meta[mod] = dict(shape=list(img.shape), vx=C.voxel_size(aff_c).tolist(),
                         pool=f, n_vox=int(len(vox)), n_skel=int(len(sk)),
                         n_lmk=len(lmk), classes=[int(c) for c in np.unique(lab) if c],
                         com=vox.mean(0).tolist(),
                         world_shift=np.asarray(centre).tolist())
    with open(f'{dst}/meta.json', 'w') as fobj:
        json.dump(meta, fobj, indent=1)
    return meta


def prep_topcow(cases=None):
    src = f'{DATA}/topcow'
    if not cases:
        split = json.load(open(f'{src}/split.json'))
        cases = split['tune'] + split['test']
    for cid in cases:
        dst = f'{DATA}/topcow_prep/{cid}'
        if os.path.exists(f'{dst}/meta.json'):
            continue
        if not os.path.exists(f'{src}/imagesTr/topcow_mr_{cid}_0000.nii.gz'):
            print('not downloaded yet:', cid)
            continue
        m = prep_topcow_one(cid, src, dst)
        print(cid, json.dumps(m))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['topcow', 'lung'])
    p.add_argument('--cases', nargs='*')
    a = p.parse_args()
    if a.dataset == 'topcow':
        prep_topcow(a.cases)
    else:
        from preprocess_lung import prep_lung
        prep_lung(a.cases)
