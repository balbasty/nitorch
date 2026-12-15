"""Exp 7, Lung250M-4B: affine + SVF EDT registration of vessel clouds,
validation of the local-Jacobian distance modulation.

    python run.py tune [--shard I N]      # tuning grid, tuning cases only
    python run.py main [--shard I N]      # all methods, 10 test cases
    python run.py analyze                 # tables, paired stats, plots

Data: Exp 4's preprocessed clouds (`/home/user/data/lung_prep`): fixed =
case_XXX_1, moving = case_XXX_2, vessels rasterised on a 2 mm grid; TRE
on the CorrField keypoints (as in Exp 4). Logs and det J samples go to
`/home/user/data/exp7`.

Registration: `@affine affine` + `@nonlin svf` (interleaved, the CLI
default), started from the identity (both clouds are in the same scanner
frame, as in Exp 4's affine run).

Modes of the EDT distance modulation (internal switches of
`nitorch.tools.registration.modulation`, set in process):
    aff    LOCAL_JACOBIAN = False  (affine-only factor of #291)
    frozen LOCAL_JACOBIAN = True, LOCAL_DERIVATIVES = 'frozen' (default)
    exact  LOCAL_JACOBIAN = True, LOCAL_DERIVATIVES = 'exact'
"""
import argparse
import contextlib
import csv
import gc
import glob
import importlib.util
import json
import os
import resource
import sys
import time

os.environ.setdefault('NI_COMPILED_BACKEND', 'C')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, REPO)
RES = f'{HERE}/results'
PREP = '/home/user/data/lung_prep'
OUT = '/home/user/data/exp7'

# Exp 4 helpers (registration wrapper, metrics), loaded by path: the name
# `common` is also the package `experiments/edt/common`
_spec = importlib.util.spec_from_file_location(
    'exp4_common', os.path.join(HERE, '..', 'exp4_real', 'common.py'))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

SEED = 0
# tuning grid (edt_c, frozen): lattice (mm) x regularisation preset.
# Presets scale the CLI defaults (absolute 1e-4, membrane 1e-3, bending
# 0.2, linear-elastic 0.05/0.2) by a global factor, with/without the
# linear-elastic term.
# (pilot on case 051, edt_c frozen: 8 mm/f1 TRE 6.9 mm, 4 mm/f10 TRE 3.6 mm,
# both with median det J ~0.15-0.25 at the label voxels: too weak.)
TUNE_VX = [4., 8.]
TUNE_REG = {
    'f1': [],                                     # CLI defaults
    'f10': ['FACTOR', 10],
    'f100': ['FACTOR', 100],
    'f1000': ['FACTOR', 1000],
}
TUNE_GRID = ['f10', 'f100', 'f1000']
# chosen after the tuning run (see results/tune.csv and the report)
CHOSEN = dict(vx=None, reg=None)
CHOSEN_PATH = f'{RES}/chosen.json'

# Run (CPU time): all 9 methods on case 006 (cpd killed after ~10 min,
# not finished); then `./run_main.sh --only 'edt_c|' 'edt|'` (the six
# one-sided EDT methods) and `./run_main.sh --only 'edt_sym|'` on all 10
# test cases. Point baselines: case 006 only (chamfer; cpd unfinished).
METHODS = ['edt_c|frozen', 'edt_c|aff', 'edt_c|exact',
           'edt|frozen', 'edt|aff', 'edt|exact',
           'edt_sym|frozen', 'cham_skel', 'cpd']


# ----------------------------------------------------------------------
#   registration
# ----------------------------------------------------------------------

@contextlib.contextmanager
def mode_switch(mode):
    from nitorch.tools.registration import modulation as MOD
    old = MOD.LOCAL_JACOBIAN, MOD.LOCAL_DERIVATIVES
    if mode == 'aff':
        MOD.LOCAL_JACOBIAN = False
    elif mode in ('frozen', 'exact'):
        MOD.LOCAL_JACOBIAN, MOD.LOCAL_DERIVATIVES = True, mode
    try:
        yield
    finally:
        MOD.LOCAL_JACOBIAN, MOD.LOCAL_DERIVATIVES = old


class Counter:
    """Count objective evaluations (all calls, incl. line search) and
    iterations (gradient calls outside line search) per step."""

    def __enter__(self):
        from nitorch.tools.registration import pairwise_impl as P
        self.P = P
        self.n = dict(eval=0, it_aff=0, it_vel=0)
        self.orig = {}
        cnt = self
        for name in ('do_vel', 'do_affine', 'do_affine_only'):
            f = getattr(P.PairwiseRegisterStep, name)
            self.orig[name] = f

            def wrap(self_, x, grad=False, hess=False, in_line_search=False,
                     _f=f, _name=name):
                cnt.n['eval'] += 1
                if grad and not in_line_search:
                    cnt.n['it_vel' if _name == 'do_vel' else 'it_aff'] += 1
                return _f(self_, x, grad, hess, in_line_search)
            setattr(P.PairwiseRegisterStep, name, wrap)
        return self

    def __exit__(self, *exc):
        for name, f in self.orig.items():
            setattr(self.P.PairwiseRegisterStep, name, f)


def files(cid, side):
    d = f'{PREP}/{cid}'
    return dict(ves=f'{d}/{side}_ves.nii.gz', skel=f'{d}/{side}_skel.csv',
                p8k=f'{d}/{side}_p8k.csv')


def method_args(meth, fix, mov):
    no = ['-o', 'false']
    edt = lambda *o: ['@loss', 'edt', *o, '@@fix', fix['ves'], *no,
                      '@@mov', mov['ves'], *no]
    base = meth.split('|')[0]
    if base == 'edt':
        return edt()
    if base == 'edt_sym':
        return edt('-s')
    if base == 'edt_c':
        return edt('-r', '1')
    if base == 'cham_skel':
        return ['@points', 'chamfer', '-s', '@@fix', fix['skel'],
                '@@mov', mov['skel']]
    if base == 'cpd':
        return ['@points', 'gmm', '@@fix', fix['p8k'], '@@mov', mov['p8k']]
    raise ValueError(meth)


def nonlin_args(vx, reg):
    if reg == 'affine':          # affine only (reference)
        return []
    preset = list(TUNE_REG[reg])
    fac = 1
    if preset and preset[0] == 'FACTOR':
        fac, preset = preset[1], preset[2:]
    return (['@nonlin', 'svf', fac, '-v', vx, 'mm', '-o', 'false'] + preset)


# ----------------------------------------------------------------------
#   metrics
# ----------------------------------------------------------------------

def label_points(cid):
    import nibabel as nib
    img = nib.load(files(cid, 'fix')['ves'])
    ijk = np.argwhere(np.asarray(img.dataobj) > 0.5)
    return C.vox2world(ijk, img.affine)


def detj_points(affine, nonlin, pts, h=1.):
    """det of the Jacobian of the full fixed->moving map at `pts`
    (central differences, step h mm, in chunks)."""
    out = []
    for i in range(0, len(pts), 20000):
        p = pts[i:i + 20000]
        cols = []
        for d in range(3):
            e = np.zeros(3)
            e[d] = h
            yp = transform(p + e, affine, nonlin)
            ym = transform(p - e, affine, nonlin)
            cols.append((yp - ym) / (2 * h))
        J = np.stack(cols, -1)                 # (N, 3 out, 3 in)
        out.append(np.linalg.det(J))
    return np.concatenate(out)


def transform(points, affine, nonlin):
    import torch
    from nitorch.tools.registration.pairwise_points import transform_points
    p = torch.as_tensor(np.asarray(points), dtype=torch.double)
    if nonlin is not None:
        p = p.to(nonlin.dat.dat.dtype)
    with torch.no_grad():
        return transform_points(p, affine, nonlin).double().cpu().numpy()


def evaluate(cid, affine, nonlin, tag):
    d = f'{PREP}/{cid}'
    kf, km = np.load(f'{d}/kp_fix.npy'), np.load(f'{d}/kp_mov.npy')
    t = np.linalg.norm(transform(kf, affine, nonlin) - km, axis=1)
    out = dict(tre_mean=t.mean(), tre_median=np.median(t),
               tre_p95=np.percentile(t, 95))
    lab = label_points(cid)
    dj = detj_points(affine, nonlin, lab)
    os.makedirs(f'{OUT}/detj', exist_ok=True)
    np.save(f'{OUT}/detj/{tag}.npy', dj.astype(np.float32))
    out.update(negj_lab=100 * float((dj <= 0).mean()), detj_min=float(dj.min()),
               detj_med=float(np.median(dj)),
               detj_p01=float(np.percentile(dj, 1)),
               detj_p99=float(np.percentile(dj, 99)))
    # Exp 4's ROI statistic (4 mm grid within 10 mm of the vessels)
    p8 = C.read_points(f'{d}/fix_p8k.csv')[:, :3]
    roi = jacobian_roi(affine, nonlin, p8)
    out.update(negj_roi=roi['pct_negJ'], sdlogj_roi=roi['sdlogj'])
    A = C.full_affine(affine) if affine is not None else np.eye(4)
    s = np.linalg.svd(A[:3, :3], compute_uv=False)
    out.update(aff_det=float(np.linalg.det(A[:3, :3])),
               aff_scale=float(abs(np.linalg.det(A[:3, :3])) ** (1 / 3)),
               sv1=s[0], sv2=s[1], sv3=s[2])
    return out


def jacobian_roi(affine, nonlin, roi_pts, step=4.):
    from scipy.spatial import cKDTree
    lo, hi = roi_pts.min(0) - 10, roi_pts.max(0) + 10
    axes = [np.arange(a, b, step) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    y = transform(g.reshape(-1, 3), affine, nonlin).reshape(g.shape)
    J = np.stack([np.stack(np.gradient(y[..., i], step), -1)
                  for i in range(3)], -2)
    det = np.linalg.det(J)
    near = cKDTree(roi_pts).query(g.reshape(-1, 3), workers=2)[0] <= 10
    det = det.reshape(-1)[near]
    pos = det[det > 0]
    return dict(pct_negJ=100 * float((det <= 0).mean()),
                sdlogj=float(np.log(pos).std()) if len(pos) else np.nan)


# ----------------------------------------------------------------------
#   driver
# ----------------------------------------------------------------------

class Writer:
    def __init__(self, path):
        self.path = path
        self.done = set()

    def refresh(self, pattern):
        for f in glob.glob(pattern):
            with open(f) as fh:
                self.done |= {r['key'] for r in csv.DictReader(fh)}

    def write(self, row):
        import pandas as pd
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        pd.DataFrame([row]).to_csv(self.path, mode='a', index=False,
                                   header=not os.path.exists(self.path),
                                   float_format='%.6g')
        self.done.add(row['key'])


def run_one(cid, meth, vx, reg):
    mode = meth.split('|')[1] if '|' in meth else 'none'
    fix, mov = files(cid, 'fix'), files(cid, 'mov')
    args = ['-v', '0'] + method_args(meth, fix, mov) + [
        '@affine', 'affine', '-o', 'false'] + nonlin_args(vx, reg)
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    err = ''
    with mode_switch(mode), Counter() as cnt:
        try:
            _, nonlin, sec = C.register(args)
        except Exception as e:      # noqa: BLE001
            nonlin, sec, err = None, np.nan, repr(e)[:200]
    row = dict(case=cid, method=meth.split('|')[0], mode=mode, vx=vx, reg=reg,
               sec=sec, n_eval=cnt.n['eval'], it_aff=cnt.n['it_aff'],
               it_vel=cnt.n['it_vel'], error=err)
    n_it = cnt.n['it_aff'] + cnt.n['it_vel']
    row['sec_per_it'] = sec / max(n_it, 1)
    if not err:
        tag = f'{cid}_{meth.replace("|", "_")}_v{vx:g}_{reg}'
        row.update(evaluate(cid, C.LAST.get('affine'), nonlin, tag))
    row['rss_mb'] = C.maxrss_mb()
    del nonlin
    C.LAST.clear()
    gc.collect()
    return row


def jobs_for(task):
    sp = json.load(open(f'{PREP}/split.json'))
    if task == 'tune':
        return ([(cid, 'edt_c|frozen', 0., 'affine') for cid in sp['tune']] +
                [(cid, 'edt_c|frozen', vx, reg) for reg in TUNE_GRID
                 for vx in TUNE_VX for cid in sp['tune']])
    ch = json.load(open(CHOSEN_PATH))
    # case-major order: if the time budget runs out, the finished cases
    # have every method (paired comparisons)
    return [(cid, m, ch['vx'], ch['reg']) for cid in sp['test']
            for m in METHODS]


def run(task, shard, threads, only=None, max_jobs=0, reverse=False, tag=''):
    import nitorch._C.grid as G
    assert G.COMPILED_BACKEND == 'C', G.COMPILED_BACKEND
    sfx = f'_{shard[0]}of{shard[1]}' if shard[1] > 1 else ''
    sfx += tag
    out = Writer(f'{RES}/{task}{sfx}.csv')
    jobs = jobs_for(task)
    if only:
        jobs = [j for j in jobs if any(o in j[1] for o in only)]
    jobs = [j for i, j in enumerate(jobs) if i % shard[1] == shard[0]]
    if reverse:          # helper process on the same shard, from the end
        jobs = jobs[::-1]
    print(f'backend {G.COMPILED_BACKEND}, threads {threads}, '
          f'{len(jobs)} jobs', flush=True)
    t0 = time.time()
    n_run = 0
    for cid, meth, vx, reg in jobs:
        if max_jobs and n_run >= max_jobs:
            # memory grows by ~250 MB per run (not investigated): the
            # driver restarts the process (see run_main.sh)
            sys.exit(3)
        key = f'{cid}|{meth}|{vx:g}|{reg}'
        out.refresh(f'{RES}/{task}*.csv')
        if key in out.done:
            continue
        row = dict(key=key, **run_one(cid, meth, vx, reg))
        n_run += 1
        out.write(row)
        print(f'[{time.time() - t0:6.0f}s] {key}: TRE {row.get("tre_mean", np.nan):.2f}'
              f' / med {row.get("tre_median", np.nan):.2f}'
              f' negJ(lab) {row.get("negj_lab", np.nan):.3f}%'
              f' min {row.get("detj_min", np.nan):.2f}'
              f' scale {row.get("aff_scale", np.nan):.3f}'
              f' {row["sec"]:.0f}s it {row["it_aff"]}+{row["it_vel"]}'
              f' ev {row["n_eval"]} rss {row["rss_mb"]:.0f}MB {row["error"]}',
              flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['tune', 'main', 'analyze'])
    p.add_argument('--shard', nargs=2, type=int, default=[0, 1])
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--only', nargs='*')
    p.add_argument('--max-jobs', type=int, default=0)
    p.add_argument('--reverse', action='store_true')
    p.add_argument('--tag', default='')
    a = p.parse_args()
    if a.task == 'analyze':
        import analyze
        analyze.main()
    else:
        C.setup_threads(a.threads)
        run(a.task, a.shard, a.threads, a.only, a.max_jobs, a.reverse, a.tag)
