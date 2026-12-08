"""Exp 4: accuracy and robustness on real vessel data.

    python run.py check                      # direction convention
    python run.py topcow TASK [--cases ...] [--methods ...] [--shard I N]
        TASK: tune | main | affine | capture | branch | noise
    python run.py lung TASK                  # see run_lung.py

Rows are appended to results/<dataset>_<task>[_shard].csv as they are
produced; finished keys are skipped on restart.

TopCoW task (a): intra-patient MRA (moving) -> CTA (fixed), rigid (main)
or affine (`affine`: the true transform is rigid, so the recovered
singular values measure the scale bias). All methods start from the same
initialisation: translation between the vessel-voxel centres of mass.
Registration uses the single-channel "all vessels" masks (or their points,
or the intensities for MI); the pseudo-landmarks (junctions of the 13 CoW
classes) use the class labels, which none of the methods sees.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

DATA = '/home/user/data'
PREP = f'{DATA}/topcow_prep'
WORK = f'{DATA}/exp4_work'
RES = f'{HERE}/results'

# ----------------------------------------------------------------------
#   Configuration (tuned on the 3 tuning cases: see results/topcow_tune.csv)
# ----------------------------------------------------------------------
CFG = dict(
    seed=0,
    edt_mi_factor=1.0,       # weight of MI in EDT + MI (tuned)
    capture_levels=[(10, 7.5), (20, 15.), (30, 22.5), (40, 30.)],
    capture_draws=5,         # handoff: 20 per level; reduced for CPU time
    capture_cases=3,         # first N test cases
    branch_levels=[0.1, 0.2, 0.3, 0.4, 0.5],
    branch_draws=1,
    noise_levels=[(0.25, 0.1), (0.5, 0.2), (1.0, 0.3)],  # (FP volume, boundary flips)
    stress_cases=6,          # first N test cases for branch / noise
)

IMAGE_METHODS = ['edt', 'edt_sym', 'edt_c', 'dice', 'mi', 'edt_mi']
POINT_METHODS = ['cham_vox', 'cham_skel', 'cpd']
ALL_METHODS = IMAGE_METHODS + POINT_METHODS


def method_args(meth, fix, mov, cfg=CFG):
    """CLI arguments of a method. fix/mov: dict of file paths."""
    no = ['-o', 'false']
    edt = lambda *o: ['@loss', 'edt', *o, '@@fix', fix['ves'], *no,
                      '@@mov', mov['ves'], *no]
    mi = lambda f=1: ['@loss', 'mi', f, '@@fix', fix['img'], *no,
                      '@@mov', mov['img'], *no]
    if meth == 'edt':
        return edt()
    if meth == 'edt_sym':
        return edt('-s')
    if meth == 'edt_c':          # nu=1 (half-Cauchy); -r value is ignored
        return edt('-r', '1')
    if meth == 'edt_nomod':      # no distance modulation (scale bias test)
        return ['@loss', 'edt', '@@fix', fix['ves'], *no, '@@mov',
                mov['ves'], *no, '--modulate', 'none']
    if meth == 'dice':
        return ['@loss', 'dice', '@@fix', fix['ves'], *no,
                '@@mov', mov['ves'], *no]
    if meth == 'mi':
        return mi()
    if meth == 'edt_mi':
        return edt() + mi(cfg['edt_mi_factor'])
    if meth == 'cham_vox':
        return ['@points', 'chamfer', '-s', '@@fix', fix['vox'],
                '@@mov', mov['vox']]
    if meth == 'cham_skel':
        return ['@points', 'chamfer', '-s', '@@fix', fix['skel'],
                '@@mov', mov['skel']]
    if meth == 'cpd':
        return ['@points', 'gmm', '@@fix', fix['skel'], '@@mov', mov['skel']]
    raise ValueError(meth)


# ----------------------------------------------------------------------
#   Case data
# ----------------------------------------------------------------------

class Case:
    def __init__(self, cid):
        self.cid = cid
        d = f'{PREP}/{cid}'
        self.dir = d
        self.meta = json.load(open(f'{d}/meta.json'))
        self.files = {m: dict(img=f'{d}/{m}_img.nii.gz', ves=f'{d}/{m}_ves.nii.gz',
                              vox=f'{d}/{m}_vox.csv', skel=f'{d}/{m}_skel.csv')
                      for m in ('ct', 'mr')}
        self.fix_ves, self.fix_aff = C.load(f'{d}/ct_ves.nii.gz')
        self.fix_ves = self.fix_ves > 0.5
        self.mov_ves, self.mov_aff = C.load(f'{d}/mr_ves.nii.gz')
        self.mov_ves = self.mov_ves > 0.5
        self.mov_lab, _ = C.load(f'{d}/mr_lab.nii.gz', np.uint8)
        sk = C.read_points(f'{d}/ct_skel.csv')
        self.fix_skel, self.fix_skel_lab = sk[:, :3], sk[:, 3].astype(int)
        sk = C.read_points(f'{d}/mr_skel.csv')
        self.mov_skel, self.mov_skel_lab = sk[:, :3], sk[:, 3].astype(int)
        self.fix_vox = C.read_points(f'{d}/ct_vox.csv')
        self.mov_vox = C.read_points(f'{d}/mr_vox.csv')
        lf = json.load(open(f'{d}/ct_lmk.json'))
        lm = json.load(open(f'{d}/mr_lmk.json'))
        self.lmk_keys = sorted(set(lf) & set(lm))
        self.lmk_fix = np.array([lf[k] for k in self.lmk_keys])
        self.lmk_mov = np.array([lm[k] for k in self.lmk_keys])
        self.com_fix = np.array(self.meta['ct']['com'])
        A0 = np.eye(4)
        A0[:3, 3] = np.array(self.meta['mr']['com']) - self.com_fix
        self.A0 = A0

    def evaluate(self, A):
        Ainv = np.linalg.inv(A)
        out = {}
        t = C.tre(A, self.lmk_fix, self.lmk_mov)
        out.update(n_lmk=len(t), tre_mean=t.mean(), tre_median=np.median(t),
                   tre_p95=np.percentile(t, 95), tre_max=t.max())
        sk_m = C.apply_affine(Ainv, self.mov_skel)
        out.update(C.centreline_metrics(self.fix_skel, sk_m))
        out['cl_seg'] = C.segment_centreline(self.fix_skel, self.fix_skel_lab,
                                             sk_m, self.mov_skel_lab)
        out['hd95'] = C.hd95_points(self.fix_vox,
                                    C.apply_affine(Ainv, self.mov_vox))
        w = C.warp_mask(self.mov_ves, self.mov_aff, self.fix_ves.shape,
                        self.fix_aff, A=A)
        out['cldice'] = C.cldice(self.fix_ves, w)
        out['dice'] = 2 * (w & self.fix_ves).sum() / (w.sum() + self.fix_ves.sum())
        out.update(C.affine_stats(A))
        # affine: % det J <= 0 is 0 or 100, SDlogJ is 0 (constant J)
        out['pct_negJ'] = 100. * float(out['det'] <= 0)
        out['sdlogj'] = 0.
        return out

    def rms_diff(self, A, B):
        """RMS distance (mm) between two transforms over the fixed skeleton"""
        d = C.apply_affine(A, self.fix_skel) - C.apply_affine(B, self.fix_skel)
        return float(np.sqrt((d ** 2).sum(-1).mean()))


# ----------------------------------------------------------------------
#   Stress-test label edits (moving image)
# ----------------------------------------------------------------------

def remove_branches(lab, frac, rng, ntry=500):
    """Remove whole CoW segments (classes) whose voxel fraction is the
    closest to `frac` (random subsets)."""
    cls, cnt = np.unique(lab[lab > 0], return_counts=True)
    tot = cnt.sum()
    best, best_err = None, np.inf
    for _ in range(ntry):
        order = rng.permutation(len(cls))
        cum = np.cumsum(cnt[order]) / tot
        k = int(np.argmin(np.abs(cum - frac)))
        if cum[k] > 0.8:
            continue
        err = abs(cum[k] - frac)
        if err < best_err:
            best, best_err = cls[order[:k + 1]], err
    out = lab.copy()
    out[np.isin(out, best)] = 0
    removed = 1 - (out > 0).sum() / tot
    return out, [int(c) for c in best], float(removed)


def add_noise(ves, aff, fp_frac, flip_frac, rng):
    """False-positive blobs (volume = fp_frac x vessel volume, radius
    0.6-1.5 mm, uniform in the field of view) + random flips of a fraction
    `flip_frac` of the boundary voxels (half removed, half added)."""
    from scipy import ndimage
    vx = C.voxel_size(aff)
    out = ves.copy()
    target = fp_frac * ves.sum()
    added = 0
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in ves.shape],
                                indexing='ij'), -1)
    while added < target:
        c = rng.uniform(0, 1, 3) * (np.array(ves.shape) - 1)
        r = rng.uniform(0.6, 1.5)
        lo = np.maximum(np.floor(c - r / vx - 1).astype(int), 0)
        hi = np.minimum(np.ceil(c + r / vx + 2).astype(int), ves.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        d2 = (((grid[sl] - c) * vx) ** 2).sum(-1)
        blob = (d2 <= r * r) & ~out[sl]
        out[sl] |= blob
        added += blob.sum()
    st = ndimage.generate_binary_structure(3, 1)
    inner = ves & ~ndimage.binary_erosion(ves, st)
    outer = ndimage.binary_dilation(ves, st) & ~ves
    ii, oo = np.argwhere(inner), np.argwhere(outer)
    n = int(flip_frac * len(ii))
    rem = ii[rng.choice(len(ii), n // 2, replace=False)]
    add = oo[rng.choice(len(oo), min(n - n // 2, len(oo)), replace=False)]
    out[tuple(rem.T)] = False
    out[tuple(add.T)] = True
    return out


def write_moving(case, ves, tag):
    """Write edited moving files (vessel mask, voxel & skeleton points)"""
    d = f'{WORK}/{case.cid}/{tag}'
    os.makedirs(d, exist_ok=True)
    C.save(f'{d}/mr_ves.nii.gz', ves.astype(np.float32), case.mov_aff)
    C.write_points(f'{d}/mr_vox.csv', C.vox2world(np.argwhere(ves), case.mov_aff))
    C.write_points(f'{d}/mr_skel.csv', C.skeleton_points(ves, case.mov_aff))
    return dict(img=case.files['mr']['img'], ves=f'{d}/mr_ves.nii.gz',
                vox=f'{d}/mr_vox.csv', skel=f'{d}/mr_skel.csv')


# ----------------------------------------------------------------------
#   Runner
# ----------------------------------------------------------------------

class Writer:
    def __init__(self, path):
        self.path = path
        self.done = set()
        if os.path.exists(path):
            with open(path) as f:
                for row in csv.DictReader(f):
                    self.done.add(row['key'])
        self.fields = None

    def write(self, row):
        exists = os.path.exists(self.path) and os.path.getsize(self.path) > 0
        if exists and self.fields is None:
            with open(self.path) as f:
                self.fields = next(csv.reader(f))
        if self.fields is None:
            self.fields = list(row)
        with open(self.path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction='ignore')
            if not exists:
                w.writeheader()
            w.writerow(row)
        self.done.add(row['key'])


def run_one(case, meth, mov_files, init, aff_type='rigid', cfg=CFG):
    os.makedirs(f'{WORK}/{case.cid}', exist_ok=True)
    finit = f'{WORK}/{case.cid}/init_{os.getpid()}.lta'
    C.save_lta(finit, init)
    args = ['-v', '0'] + method_args(meth, case.files['ct'], mov_files, cfg) + \
        ['@affine', aff_type, '-i', finit, '-o', 'false']
    try:
        A, _, sec = C.register(args)
        err = ''
    except Exception as e:      # report, do not stop the batch
        A, sec, err = init, np.nan, repr(e)[:200]
    row = case.evaluate(A)
    row.update(sec=sec, rss_mb=C.maxrss_mb(), error=err,
               A=json.dumps(np.round(A, 6).tolist()))
    return row, A


def cases_of(split, which, n=None):
    ids = split[which] if which in ('tune', 'test') else which.split(',')
    ids = [c for c in ids if os.path.exists(f'{PREP}/{c}/meta.json')]
    return ids[:n] if n else ids


def topcow(task, methods, cases, shard):
    split = json.load(open(f'{DATA}/topcow/split.json'))
    rng_master = np.random.default_rng(CFG['seed'])
    sfx = f'_{shard[0]}of{shard[1]}' if shard[1] > 1 else ''
    out = Writer(f'{RES}/topcow_{task}{sfx}.csv')
    if task == 'tune':
        ids = cases_of(split, cases or 'tune')
    elif task in ('main', 'affine'):
        ids = cases_of(split, cases or 'test')
    elif task == 'capture':
        ids = cases_of(split, cases or 'test', CFG['capture_cases'])
    else:
        ids = cases_of(split, cases or 'test', CFG['stress_cases'])
    jobs = []
    for cid in ids:
        if task in ('main', 'affine'):
            for m in methods:
                jobs.append((cid, m, 'ref', None))
        elif task == 'tune':
            for w in [0.1, 0.3, 1., 3., 10.]:
                jobs.append((cid, 'edt_mi', f'w{w}', w))
            for m in methods:
                jobs.append((cid, m, 'ref', None))
        elif task == 'capture':
            for li, (t, r) in enumerate(CFG['capture_levels']):
                for k in range(CFG['capture_draws']):
                    for m in methods:
                        jobs.append((cid, m, f'L{li}_d{k}', (t, r, li, k)))
        elif task == 'branch':
            for p in CFG['branch_levels']:
                for k in range(CFG['branch_draws']):
                    for m in methods:
                        if m != 'mi':
                            jobs.append((cid, m, f'p{p}_d{k}', (p, k)))
        elif task == 'noise':
            for li, lv in enumerate(CFG['noise_levels']):
                for m in methods:
                    if m != 'mi':
                        jobs.append((cid, m, f'n{li}', (li, lv)))
    jobs = [j for i, j in enumerate(jobs) if i % shard[1] == shard[0]]
    cache = {}
    t_start = time.time()
    for cid, meth, tag, prm in jobs:
        key = f'{cid}|{meth}|{tag}'
        if key in out.done:
            continue
        if cid not in cache:
            cache.clear()
            cache[cid] = Case(cid)
        case = cache[cid]
        mov = case.files['mr']
        init = case.A0
        info = {}
        aff_type = 'affine' if task == 'affine' else 'rigid'
        cfg = dict(CFG)
        if task == 'tune' and meth == 'edt_mi' and prm is not None:
            cfg['edt_mi_factor'] = prm
        if task == 'capture':
            t, r, li, k = prm
            # seeded per (case, level, draw): same perturbation for all methods
            rng = np.random.default_rng([CFG['seed'], int(cid), li, k])
            P = C.random_rigid(rng, t, r, case.com_fix)
            init = case.A0 @ P
            info = dict(level=li, trans_mm=t, rot_deg=r, draw=k)
        elif task == 'branch':
            p, k = prm
            rng = np.random.default_rng([CFG['seed'], int(cid), int(p * 100), k])
            lab, removed_cls, removed = remove_branches(case.mov_lab, p, rng)
            mov = write_moving(case, lab > 0, f'branch_p{p}_d{k}')
            info = dict(frac=p, removed=removed, removed_cls=str(removed_cls))
        elif task == 'noise':
            li, (fp, fl) = prm
            rng = np.random.default_rng([CFG['seed'], int(cid), li])
            ves = add_noise(case.mov_ves, case.mov_aff, fp, fl, rng)
            mov = write_moving(case, ves, f'noise_{li}')
            info = dict(level=li, fp_frac=fp, flip_frac=fl)
        row, A = run_one(case, meth, mov, init, aff_type, cfg)
        init_tre = C.tre(init, case.lmk_fix, case.lmk_mov).mean()
        row = dict(key=key, case=cid, method=meth, tag=tag, task=task,
                   init_tre=init_tre, **info, **row)
        out.write(row)
        print(f'[{time.time() - t_start:7.0f}s] {key}: TRE {row["tre_mean"]:.2f} '
              f'(init {init_tre:.1f}) cl {row["cl_mean"]:.2f} '
              f'{row["sec"]:.1f}s {row["error"]}', flush=True)


# ----------------------------------------------------------------------
#   Direction check on a known transform
# ----------------------------------------------------------------------

def check():
    """Register the CTA mask to a copy of itself whose header is moved by
    a known rigid T (x_mov = T x_fix for the same anatomy)."""
    split = json.load(open(f'{DATA}/topcow/split.json'))
    cid = cases_of(split, 'tune')[0]
    d = f'{PREP}/{cid}'
    ves, aff = C.load(f'{d}/ct_ves.nii.gz')
    rng = np.random.default_rng(0)
    com = np.array(json.load(open(f'{d}/meta.json'))['ct']['com'])
    T = C.random_rigid(rng, 5., 5., com)
    os.makedirs(f'{WORK}/check', exist_ok=True)
    C.save(f'{WORK}/check/mov.nii.gz', ves, T @ aff)
    A, _, sec = C.register(['-v', '0', '@loss', 'edt', '@@fix', f'{d}/ct_ves.nii.gz',
                            '-o', 'false', '@@mov', f'{WORK}/check/mov.nii.gz',
                            '-o', 'false', '@affine', 'rigid', '-o', 'false'])
    err = np.abs(A - T).max()
    print('known T:\n', np.round(T, 3), '\nrecovered A:\n', np.round(A, 3),
          '\nmax |A - T| =', err, f'({sec:.1f}s)')
    with open(f'{RES}/direction_check.json', 'w') as f:
        json.dump(dict(case=cid, T=T.tolist(), A=A.tolist(), max_abs_err=err,
                       convention='A maps fixed world to moving world'), f,
                  indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['check', 'topcow'])
    p.add_argument('task', nargs='?')
    p.add_argument('--cases')
    p.add_argument('--methods', nargs='*', default=ALL_METHODS)
    p.add_argument('--shard', nargs=2, type=int, default=[0, 1])
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    C.setup_threads(a.threads)
    os.makedirs(RES, exist_ok=True)
    if a.dataset == 'check':
        check()
    else:
        topcow(a.task, a.methods, a.cases, a.shard)
