"""Exp 4, Lung250M-4B: vessel-cloud registration, affine + SVF.

    python run_lung.py TASK [--cases ...] [--methods ...] [--shard I N]
        TASK: affine (affine only, all methods, 10 cases)
              main   (affine + SVF on an 8 mm lattice; stopped after one
                      run: ~20 min per run on 1 CPU thread)
              tune   (regularisation sweep; not run: CPU time)

Fixed = case_XXX_1, moving = case_XXX_2 (see preprocess_lung.py).
TRE is measured on the CorrField keypoints (automatic correspondences
from the CT images, not manual landmarks): all keypoints, and the subset
within 2 mm of a fixed vessel point ("vessel keypoints").
No intensity baseline: the CT images are not downloadable here.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from run import Writer  # noqa: E402

DATA = '/home/user/data'
PREP = f'{DATA}/lung_prep'
RES = f'{HERE}/results'

CFG = dict(
    nonlin_vx=8.,          # SVF lattice (mm), same for all methods (CPU time)
    n_test=3,              # affine+SVF: first N test cases (~5-10 min per run)
    n_test_affine=10,      # affine only: all 10 test cases
    nonlin_factor=1.,      # global regularisation factor (tuned per family)
    n_vox=20000,           # voxel-cloud subsample for chamfer (CPU)
)
# regularisation factors per method: nitorch defaults (1). The 2 tuning
# cases were NOT used: no CPU time was left for a tuning sweep.
FACTOR = dict(edt=1., edt_sym=1., edt_c=1., dice=1., cham_vox=1.,
              cham_skel=1., cpd=1.)
METHODS = ['edt', 'edt_sym', 'edt_c', 'dice', 'cham_skel', 'cpd']   # cham_vox: CPU


def files(cid, side):
    d = f'{PREP}/{cid}'
    vox = f'{d}/{side}_vox{CFG["n_vox"] // 1000}k.csv'
    if not os.path.exists(vox):
        with open(f'{d}/{side}_vox.csv') as f, open(vox, 'w') as g:
            for i, line in enumerate(f):
                if i > CFG['n_vox']:
                    break
                g.write(line)      # rows are already in random order
    return dict(ves=f'{d}/{side}_ves.nii.gz', skel=f'{d}/{side}_skel.csv',
                p8k=f'{d}/{side}_p8k.csv', vox=vox)


def method_args(meth, fix, mov):
    no = ['-o', 'false']
    edt = lambda *o: ['@loss', 'edt', *o, '@@fix', fix['ves'], *no,
                      '@@mov', mov['ves'], *no]
    if meth == 'edt':
        return edt()
    if meth == 'edt_sym':
        return edt('-s')
    if meth == 'edt_c':
        return edt('-r', '1')
    if meth == 'dice':
        return ['@loss', 'dice', '@@fix', fix['ves'], *no, '@@mov', mov['ves'], *no]
    if meth == 'cham_vox':
        return ['@points', 'chamfer', '-s', '@@fix', fix['vox'], '@@mov', mov['vox']]
    if meth == 'cham_skel':
        return ['@points', 'chamfer', '-s', '@@fix', fix['skel'], '@@mov', mov['skel']]
    if meth == 'cpd':
        return ['@points', 'gmm', '@@fix', fix['p8k'], '@@mov', mov['p8k']]
    raise ValueError(meth)


def transform(points, affine, nonlin):
    import torch
    from nitorch.tools.registration.pairwise_points import transform_points
    p = torch.as_tensor(points, dtype=torch.double)
    if nonlin is not None:
        p = p.to(nonlin.dat.dat.dtype)
    with torch.no_grad():
        return transform_points(p, affine, nonlin).double().cpu().numpy()


def jacobian_stats(affine, nonlin, roi_pts, step=4.):
    """det J of the full fixed->moving map on a `step` mm grid covering
    the fixed vessels (within 10 mm of a fixed vessel point)."""
    from scipy.spatial import cKDTree
    lo, hi = roi_pts.min(0) - 10, roi_pts.max(0) + 10
    axes = [np.arange(a, b, step) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    y = transform(g.reshape(-1, 3), affine, nonlin).reshape(g.shape)
    J = np.stack([np.stack(np.gradient(y[..., i], step), -1)
                  for i in range(3)], -2)           # (..., 3 out, 3 in)
    det = np.linalg.det(J)
    near = cKDTree(roi_pts).query(g.reshape(-1, 3), workers=2)[0] <= 10
    det = det.reshape(-1)[near]
    pos = det[det > 0]
    return dict(pct_negJ=100 * float((det <= 0).mean()),
                sdlogj=float(np.log(pos).std()) if len(pos) else np.nan)


def evaluate(cid, affine, nonlin):
    d = f'{PREP}/{cid}'
    kf, km = np.load(f'{d}/kp_fix.npy'), np.load(f'{d}/kp_mov.npy')
    from scipy.spatial import cKDTree
    vox_f = C.read_points(f'{d}/fix_vox.csv')[:, :3]
    vessel = cKDTree(vox_f).query(kf, workers=2)[0] <= 2
    w = transform(kf, affine, nonlin)
    t = np.linalg.norm(w - km, axis=1)
    out = dict(tre_mean=t.mean(), tre_median=np.median(t),
               tre_p95=np.percentile(t, 95), tre_ves=t[vessel].mean(),
               n_kp=len(t), n_kp_ves=int(vessel.sum()))
    # centreline: skeletons (fixed vs moving mapped by the forward map:
    # the fixed skeleton is warped to moving space)
    sf = C.read_points(f'{d}/fix_skel.csv')[:, :3]
    sm = C.read_points(f'{d}/mov_skel.csv')[:, :3]
    sf_w = transform(sf, affine, nonlin)
    out.update(C.centreline_metrics(sf_w, sm))   # fixed->moving recall
    p8 = C.read_points(f'{d}/fix_p8k.csv')[:, :3]
    out.update(jacobian_stats(affine, nonlin, p8))
    if affine is not None:
        out.update(C.affine_stats(C.full_affine(affine)))
    return out


def run(task, methods, cases, shard, factors=None, reverse=False):
    sp = json.load(open(f'{PREP}/split.json'))
    ids = cases.split(',') if cases else (
        sp['tune'] if task == 'tune' else
        sp['test'][:CFG['n_test_affine' if task == 'affine' else 'n_test']])
    sfx = f'_{shard[0]}of{shard[1]}' if shard[1] > 1 else ''
    out = Writer(f'{RES}/lung_{task}{sfx}.csv')
    # rows done by any shard (re-sharding after a restart)
    import glob
    import csv

    def refresh():
        for f in glob.glob(f'{RES}/lung_{task}_*of*.csv'):
            with open(f) as fh:
                out.done |= {r['key'] for r in csv.DictReader(fh)}
    jobs = []
    for cid in ids:
        for m in methods:
            if task == 'tune':
                for f in factors or [0.1, 1., 10.]:
                    jobs.append((cid, m, f))
            else:
                jobs.append((cid, m, FACTOR[m]))
    jobs = [j for i, j in enumerate(jobs) if i % shard[1] == shard[0]]
    if reverse:          # helper process: same shard, from the end
        jobs = jobs[::-1]
    t0 = time.time()
    for cid, meth, fac in jobs:
        key = f'{cid}|{meth}|{fac}'
        refresh()
        if key in out.done:
            continue
        meta = json.load(open(f'{PREP}/{cid}/meta.json'))
        fix, mov = files(cid, 'fix'), files(cid, 'mov')
        args = ['-v', '0'] + method_args(meth, fix, mov) + [
            '@affine', 'affine', '-o', 'false']
        if task != 'affine':
            args += ['@nonlin', 'svf', fac, '-v', CFG['nonlin_vx'], 'mm',
                     '-o', 'false']
        try:
            A, nonlin, sec = C.register(args)
            err = ''
        except Exception as e:
            nonlin, sec, err = None, np.nan, repr(e)[:200]
        aff_obj = C.LAST.get('affine') if err == '' else None
        row = dict(key=key, case=cid, method=meth, factor=fac, task=task,
                   init_tre=meta['init_tre'])
        if err:
            row.update(error=err)
        else:
            row.update(evaluate(cid, aff_obj, nonlin if task != 'affine' else None))
            row.update(sec=sec, rss_mb=C.maxrss_mb(), error='')
        out.write(row)
        print(f'[{time.time() - t0:7.0f}s] {key}: TRE {row.get("tre_mean", np.nan):.2f} '
              f'(init {meta["init_tre"]:.1f}) ves {row.get("tre_ves", np.nan):.2f} '
              f'negJ {row.get("pct_negJ", np.nan):.2f} {row.get("sec", np.nan):.0f}s {err}',
              flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['tune', 'main', 'affine'])
    p.add_argument('--cases')
    p.add_argument('--methods', nargs='*', default=METHODS)
    p.add_argument('--factors', nargs='*', type=float)
    p.add_argument('--shard', nargs=2, type=int, default=[0, 1])
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--reverse', action='store_true')
    a = p.parse_args()
    C.setup_threads(a.threads)
    run(a.task, a.methods, a.cases, a.shard, a.factors, a.reverse)
