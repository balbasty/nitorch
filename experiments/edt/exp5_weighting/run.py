"""Exp 5: weighting, nonlinear approximation, field of view, medial axes.

Synthetic tree of Exp 2 (63 branches, ~300 mm of centreline in a 24 mm
ball, 72^3 at 1 mm, 1-voxel 'thin' centrelines), f = 0.3 of the branches
unmatched (split between the images), registered with `nitorch register`
(in-process CLI, `@loss edt`, `-b replicate` unless stated).

Parts (each writes results/<part>.csv; resumable):

a  lambda: fixed 0.1 / 1 / 10 mm^-2 vs auto, quadratic and nu=1,
   one-sided; truth: similarity (s=1.1) + smooth field (max |u| 4 mm);
   registration: `@affine similitude` + `@nonlin svf`. Logs the
   precision, misfit and regulariser at the end of each pyramid level
   (results/a_levels.csv). Auto precision vs voxel size (0.5/1/2 mm,
   affine only, and 2 mm nonlinear). Sweep of the prior dof of the auto
   precision (0.1 ... 1000, nonlinear).
b  nonlinear: modulation none / constant c (library: affine Jacobian) /
   full local Jacobian (`common.local_jacobian`, c held constant in the
   derivatives), max |u| in {4, 8} mm, nu=1, one-sided. TRE, time per
   nonlinear evaluation.
c  field of view: crop of the fixed and/or moving field of view (the tree
   crosses the edge), `-b replicate` vs `-b dct2` (mirror), one-sided vs
   symmetric, quadratic vs nu=1; truth: similarity, `@affine similitude`
   (plus a small nonlinear subset).
d  medial axis: DISTANCE_EPS in {1e-8, 1e-6, 1e-4, 1e-2} (monkeypatched)
   on thick solid tubes and hollow tubes (walls), whose distance maps
   have medial ridges (grad D -> 0) inside the structures; truth:
   anisotropic affine (singular values 1.3/1.0/0.8), `@affine affine`.

Nonlinear settings (reduced for CPU time, the same for every method):
`@nonlin svf -v 2 mm -l 0 0` (2 mm lattice, membrane + bending, no
linear-elastic term), `@@optim gn -g 1`, `@optim interleaved -n 3`.

Commands:
    python run.py a|b|c|d [--max-runs N]
    python run.py plot
Data: /home/user/data/exp56/exp5 (not in git).
"""
import os
import sys
import json
import time
import argparse
import resource
import gc
import contextlib

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import shapes, raster, transforms as T  # noqa: E402
from common import register as R  # noqa: E402
from nitorch.tools.registration import modulation as MOD  # noqa: E402
from scipy import ndimage  # noqa: E402

RESULTS = os.path.join(HERE, 'results')
DATA = '/home/user/data/exp56/exp5'
FOV_MM = 72.
TREE = dict(depth=5, root_length=12., length_ratio=0.78, angle=(25., 50.),
            bow=0.12, root_radius=1.2, radius_ratio=0.75, min_radius=0.5,
            start=(-14., 0., 0.), max_radius=24.)
THICK = dict(TREE, depth=4, root_radius=3., radius_ratio=0.85,
             min_radius=2., root_length=14.)
FRACTION = 0.3
SCALE = 1.1
AFF_SV = (1.3, 1.0, 0.8)
NONLIN = ['@nonlin', 'svf', '-v', '2', 'mm', '-l', '0', '0', '-o', 'false',
          '@@optim', 'gn', '-g', '1']
OPTIM = ['@optim', 'interleaved', '-n', '3']
CFG = dict(
    a=dict(seeds=[0], lams=['0.1', '1', '10', 'auto'],
           penalties=['quadratic', 'cauchy'], magnitude=4.,
           local_lams=['1', 'auto'],
           vx=[0.5, 1., 2.], dofs=[0.1, 1., 10., 100., 1000., 10000.]),
    b=dict(seeds=[0, 1], magnitudes=[4., 8.],
           modulations=['affine', 'local', 'cheap']),
    c=dict(seeds=[0, 1], crops=['none', 'fix', 'mov', 'both'],
           bounds=['replicate', 'dct2'], sides=['one-sided', 'symmetric'],
           penalties=['quadratic', 'cauchy'], fix_xmin=-8., mov_xmax=10.,
           nonlin_seeds=[0], nonlin_crops=['fix', 'mov']),
    d=dict(seeds=[0, 1], eps=[1e-8, 1e-6, 1e-4, 1e-2],
           structures=['solid', 'hollow'], penalties=['quadratic', 'cauchy']),
)


# ----------------------------------------------------------------------
#   cases
# ----------------------------------------------------------------------

def similarity(seed, magnitude=0., probe=None):
    rng = np.random.default_rng(1000 + seed)
    lin = SCALE * T.random_rotation(3, 8., rng)
    t = rng.uniform(-2, 2, 3)
    field = (T.GaussianBumps(3, magnitude, 10., extent=24., seed=seed,
                             probe=probe) if magnitude else None)
    return T.Transform(lin, t, field, name=f'sim+{magnitude:g}mm')


def anisotropic(seed):
    rng = np.random.default_rng(2000 + seed)
    R1 = T.random_rotation(3, 8., rng)
    R2 = T.random_rotation(3, 30., rng)
    return T.Transform(R1 @ R2 @ np.diag(AFF_SV) @ R2.T,
                       rng.uniform(-2, 2, 3), name='affine')


def tree_case(seed, fraction=FRACTION, params=TREE):
    tree = shapes.random_tree(3, seed=seed, **params)
    subs = shapes.delete_subtrees(tree, fraction, seed=seed)
    keep_fix, keep_mov = shapes.split_unmatched(tree, subs, seed=seed)
    return tree, keep_fix, keep_mov


def thin_labels(tree, keep, grid, psi=None):
    pts = [tree.branches[i] for i in sorted(keep)]
    if psi is not None:
        pts = [psi(p) for p in pts]
    return raster.points(np.concatenate(pts), grid)


def tube_labels(tree, keep, grid, psi=None, hollow=False):
    pts = [tree.branches[i] for i in sorted(keep)]
    rad = [tree.radius[i] for i in sorted(keep)]
    if psi is not None:
        s = abs(np.linalg.det(psi.lin)) ** (1 / 3)
        pts = [psi(p) for p in pts]
        rad = [r * s for r in rad]
    lab = raster.tubes(pts, rad, grid)
    if hollow:
        lab = lab & ~ndimage.binary_erosion(lab)
    return lab


def save(tag, name, lab, grid, crop=None):
    """Save a label map; crop = (axis, lo, hi) world mm range kept."""
    aff = grid.affine()
    if crop is not None:
        ax, lo, hi = crop
        x = (np.arange(grid.shape[ax]) - grid.shape[ax] // 2) * grid.vx
        keep = np.nonzero((x >= lo) & (x <= hi))[0]
        sl = [slice(None)] * 3
        sl[ax] = slice(keep[0], keep[-1] + 1)
        lab = lab[tuple(sl)]
        shift = np.eye(4)
        shift[ax, 3] = keep[0]
        aff = aff @ shift
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f'{tag}_{name}.nii.gz')
    import nibabel as nib
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), aff), path)
    return path


def shared_points(tree, keep_fix, keep_mov, step=1.):
    both = keep_fix & keep_mov
    bif, _ = tree.bifurcations(keep=both)
    cl = tree.points(both)
    cl = cl[::max(int(round(step / 0.05)), 1)]
    return bif, cl


def edt_args(fix, mov, penalty='quadratic', side='one-sided', lam='auto',
             bound='replicate', modulate=None, cheap=False):
    args = ['@loss', 'edt'] + (['--cheap'] if cheap else [])
    if side == 'symmetric':
        args += ['-s']
    if penalty == 'cauchy':
        args += ['-r', '1']
    if lam != 'auto':
        args += ['-w', lam]
    mod = [] if modulate is None else ['--modulate', modulate]
    return args + ['@@fix', fix, '-b', bound, '-o', 'false', *mod,
                   '@@mov', mov, '-b', bound, '-o', 'false', *mod]


def run_one(args, bif, cl, psi, ctx=None):
    vel_mod = []
    with R.Recorder() as rec:
        if ctx is not None:
            with ctx:
                aff, nl, sec = R.register(['-v', '0'] + args)
        else:
            aff, nl, sec = R.register(['-v', '0'] + args)
    out = dict(time_s=sec)
    for name, pts in (('bif', bif), ('cl', cl)):
        y = R.map_points(aff, nl, pts)
        e = np.linalg.norm(y - psi(pts), axis=-1)
        out[f'tre_{name}'] = float(e.mean())
        out[f'tre_{name}_p95'] = float(np.percentile(e, 95))
        e0 = np.linalg.norm(pts - psi(pts), axis=-1)
        out[f'tre0_{name}'] = float(e0.mean())
    A = R.affine_matrix(aff)
    out['scale_ratio'] = (abs(np.linalg.det(A[:3, :3])) /
                          abs(np.linalg.det(psi.lin))) ** (1 / 3)
    vt = [v['sec'] for v in rec.vel_times]
    out['n_vel'] = len(vt)
    out['sec_per_vel'] = float(np.mean(vt)) if vt else np.nan
    vt0 = [v['sec'] for v in rec.vel_times
           if v['level'] == rec.vel_times[-1]['level']] if vt else []
    out['sec_per_vel_l0'] = float(np.mean(vt0)) if vt0 else np.nan
    out['sec_mod_l0'] = (float(np.mean(vel_mod[-len(vt0):]))
                         if vel_mod and vt0 else np.nan)
    out['n_eval'] = len(rec.rows)
    levels = []
    for step in ('affine_only', 'affine', 'nonlin'):
        for r in rec.last_per_level(step):
            levels.append(dict(r))
    last = rec.rows[-1] if rec.rows else {}
    out['ll_final'] = last.get('llx', np.nan)
    out['llv_final'] = last.get('llv', np.nan)
    out['lam_final'] = last.get('lam', np.nan)
    del aff, nl
    gc.collect()
    return out, levels


class Writer:
    def __init__(self, name):
        import pandas as pd
        self.path = os.path.join(RESULTS, f'{name}.csv')
        self.lpath = os.path.join(RESULTS, f'{name}_levels.csv')
        self.done = set()
        if os.path.exists(self.path):
            self.done = set(pd.read_csv(self.path)['key'])

    def write(self, row, levels=()):
        import pandas as pd
        os.makedirs(RESULTS, exist_ok=True)
        pd.DataFrame([row]).to_csv(self.path, mode='a', index=False,
                                   header=not os.path.exists(self.path),
                                   float_format='%.6g')
        if levels:
            lv = pd.DataFrame([dict(key=row['key'], **lev) for lev in levels])
            lv.to_csv(self.lpath, mode='a', index=False,
                      header=not os.path.exists(self.lpath),
                      float_format='%.6g')
        self.done.add(row['key'])
        print(row['key'], ' '.join(f'{k}={row[k]:.4g}' for k in
                                   ('tre_bif', 'tre_cl', 'time_s')
                                   if k in row),
              f'rss={rss():.0f}MB', flush=True)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ----------------------------------------------------------------------
#   parts
# ----------------------------------------------------------------------

def tree_files(seed, magnitude, vx=1., tag=None):
    tree, kf, km = tree_case(seed)
    psi = similarity(seed, magnitude, probe=tree.points()[::10])
    n = int(round(FOV_MM / vx))
    grid = raster.Grid((n,) * 3, vx)
    allpts = np.concatenate([psi(b) for b in tree.branches])
    assert grid.inside(allpts).all()
    tag = tag or f'tree_s{seed}_u{magnitude:g}_vx{vx:g}'
    f = save(tag, 'fix', thin_labels(tree, kf, grid), grid)
    m = save(tag, 'mov', thin_labels(tree, km, grid, psi), grid)
    bif, cl = shared_points(tree, kf, km)
    return f, m, psi, bif, cl


def part_a(cfg, wr, budget):
    # (sweep, seed, penalty, lam, vx, nonlin, dof, side, local)
    jobs = []
    for seed in cfg['seeds']:
        for pen in cfg['penalties']:
            for lam in cfg['lams']:
                jobs.append(('lambda', seed, pen, lam, 1., True, None,
                             'symmetric', False))
    for seed in cfg['seeds']:
        for lam in cfg['local_lams']:
            jobs.append(('lambda', seed, 'cauchy', lam, 1., True, None,
                         'one-sided', True))
    for pen in cfg['penalties']:
        for vx in cfg['vx']:
            jobs.append(('voxel', 0, pen, 'auto', vx, False, None,
                         'one-sided', False))
        for dof in cfg['dofs']:
            jobs.append(('dof', 0, pen, 'auto', 1., False, dof,
                         'one-sided', False))
    for sweep, seed, pen, lam, vx, nonlin, dof, side, local in jobs:
        key = (f'{sweep}|s{seed}|{pen}|w{lam}|vx{vx:g}|'
               f'{"nl" if nonlin else "aff"}|dof{dof}|{side}'
               f'{"|local" if local else ""}')
        if key in wr.done:
            continue
        if budget[0] <= 0:
            return
        budget[0] -= 1
        f, m, psi, bif, cl = tree_files(seed, cfg['magnitude'], vx)
        args = edt_args(f, m, pen, side, lam=lam) + ['@affine', 'similitude',
                                                     '-o', 'false']
        if nonlin:
            args += NONLIN + OPTIM
        # (local: library local modulation with --cheap, the variant of
        # the former monkeypatch; otherwise the affine-only modulation)
        if local:
            args = args[:2] + ['--cheap'] + args[2:]
        ctx = (R.edt_prior_dof(dof) if dof is not None else
               local_switch(local))
        res, levels = run_one(args, bif, cl, psi, ctx)
        row = dict(key=key, sweep=sweep, seed=seed, penalty=pen, lam=lam,
                   vx=vx, nonlin=nonlin, prior_dof=dof, side=side,
                   local=local, **res)
        wr.write(row, levels)


@contextlib.contextmanager
def local_switch(flag):
    orig = MOD.LOCAL_JACOBIAN
    MOD.LOCAL_JACOBIAN = flag
    try:
        yield
    finally:
        MOD.LOCAL_JACOBIAN = orig


def part_b(cfg, wr, budget):
    for mag in cfg['magnitudes']:
        for seed in cfg['seeds']:
            for mod in cfg['modulations']:
                key = f'u{mag:g}|s{seed}|{mod}'
                if key in wr.done:
                    continue
                if budget[0] <= 0:
                    return
                budget[0] -= 1
                f, m, psi, bif, cl = tree_files(
                    seed, mag, tag=f'b_tree_s{seed}_u{mag:g}')
                # det of the true Jacobian on the structure (folding check)
                detj = np.linalg.det(psi.jacobian(cl))
                # library option: local Jacobian with exact derivatives
                # (default), held fixed in the derivatives (--cheap), or
                # the affine-only modulation of #291 (internal switch)
                args = edt_args(f, m, 'cauchy', cheap=(mod == 'cheap'))
                args += ['@affine', 'similitude', '-o', 'false'] + NONLIN \
                    + OPTIM
                ctx = local_switch(mod != 'affine')
                res, levels = run_one(args, bif, cl, psi, ctx)
                row = dict(key=key, magnitude=mag, seed=seed, modulation=mod,
                           true_detj_min=float(detj.min()),
                           true_detj_max=float(detj.max()), **res)
                wr.write(row, levels)


def part_c(cfg, wr, budget):
    jobs = []
    for seed in cfg['seeds']:
        for crop in cfg['crops']:
            for bound in cfg['bounds']:
                for side in cfg['sides']:
                    for pen in cfg['penalties']:
                        jobs.append((seed, crop, bound, side, pen, False))
    for seed in cfg['nonlin_seeds']:
        for crop in cfg['nonlin_crops']:
            for bound in cfg['bounds']:
                jobs.append((seed, crop, bound, 'symmetric', 'cauchy', True))
    for seed, crop, bound, side, pen, nonlin in jobs:
        key = f's{seed}|{crop}|{bound}|{side}|{pen}|{"nl" if nonlin else "aff"}'
        if key in wr.done:
            continue
        if budget[0] <= 0:
            return
        budget[0] -= 1
        mag = 4. if nonlin else 0.
        tree, kf, km = tree_case(seed)
        psi = similarity(seed, mag, probe=tree.points()[::10])
        grid = raster.Grid((int(FOV_MM),) * 3, 1.)
        tag = f'fov_s{seed}_u{mag:g}_{crop}'
        cf = (0, cfg['fix_xmin'], 1e9) if crop in ('fix', 'both') else None
        cm = (0, -1e9, cfg['mov_xmax']) if crop in ('mov', 'both') else None
        f = save(tag, 'fix', thin_labels(tree, kf, grid), grid, cf)
        m = save(tag, 'mov', thin_labels(tree, km, grid, psi), grid, cm)
        bif, cl = shared_points(tree, kf, km)
        # fraction of the shared structure visible in both images
        vis = np.ones(len(cl), bool)
        if cf:
            vis &= cl[:, 0] >= cf[1]
        if cm:
            vis &= psi(cl)[:, 0] <= cm[2]
        args = edt_args(f, m, pen, side, bound=bound)
        args += ['@affine', 'similitude', '-o', 'false']
        if nonlin:
            args += NONLIN + OPTIM
        res, levels = run_one(args, bif, cl, psi)
        row = dict(key=key, seed=seed, crop=crop, bound=bound, side=side,
                   penalty=pen, nonlin=nonlin, frac_visible=float(vis.mean()),
                   **res)
        wr.write(row, levels)


def medial_fraction(lab_mov, psi, fix_pts, grid, thr=0.1):
    """Fraction of fixed label points that the true warp maps where the
    moving EDT gradient is small (|grad D| < thr), excluding D = 0."""
    D = raster.edt(lab_mov, grid.vx)
    g = np.stack(np.gradient(D, grid.vx), 0)
    v = grid.to_voxel(psi(fix_pts)).T
    gs = np.stack([ndimage.map_coordinates(gi, v, order=1, mode='nearest')
                   for gi in g], -1)
    ds = ndimage.map_coordinates(D, v, order=1, mode='nearest')
    ng = np.linalg.norm(gs, axis=-1)
    return float(((ng < thr) & (ds > 0.5)).mean())


def part_d(cfg, wr, budget):
    for seed in cfg['seeds']:
        for struct in cfg['structures']:
            tree, kf, km = tree_case(seed, params=THICK)
            psi = anisotropic(seed)
            grid = raster.Grid((int(FOV_MM),) * 3, 1.)
            tag = f'medial_s{seed}_{struct}'
            hollow = struct == 'hollow'
            lf = tube_labels(tree, kf, grid, hollow=hollow)
            lm = tube_labels(tree, km, grid, psi, hollow=hollow)
            f = save(tag, 'fix', lf, grid)
            m = save(tag, 'mov', lm, grid)
            bif, cl = shared_points(tree, kf, km)
            fpts = R.label_points(lf, grid)
            frac = medial_fraction(lm, psi, fpts, grid)
            for pen in cfg['penalties']:
                for eps in cfg['eps']:
                    key = f's{seed}|{struct}|{pen}|eps{eps:g}'
                    if key in wr.done:
                        continue
                    if budget[0] <= 0:
                        return
                    budget[0] -= 1
                    args = edt_args(f, m, pen) + ['@affine', 'affine', '-o',
                                                  'false']
                    res, levels = run_one(args, bif, cl, psi,
                                          R.distance_eps(eps))
                    row = dict(key=key, seed=seed, structure=struct,
                               penalty=pen, eps=eps,
                               frac_small_grad=frac, **res)
                    wr.write(row, levels)


# ----------------------------------------------------------------------
#   plots
# ----------------------------------------------------------------------

def plots():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = lambda n: os.path.join(RESULTS, n)  # noqa: E731
    if os.path.exists(P('a.csv')):
        a = pd.read_csv(P('a.csv'))
        lv = pd.read_csv(P('a_levels.csv'))
        lam = a[(a.sweep == 'lambda') & (a.side == 'symmetric')]
        loc = a[(a.sweep == 'lambda') & (a.side == 'one-sided')]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        order = ['0.1', '1', '10', 'auto']
        for pen, mk in (('quadratic', 'o'), ('cauchy', 's')):
            q = lam[lam.penalty == pen].copy()
            q['lam'] = q['lam'].astype(str)
            g = q.groupby('lam')
            axes[0].errorbar(range(4), [g.tre_bif.mean().get(o, np.nan)
                                        for o in order],
                             yerr=[g.tre_bif.std().get(o, np.nan)
                                   for o in order], marker=mk, label=pen,
                             capsize=3)
        q = loc.copy()
        q['lam'] = q['lam'].astype(str)
        g = q.groupby('lam')
        axes[0].plot(range(4), [g.tre_bif.mean().get(o, np.nan)
                                for o in order], marker='*', ls='',
                     ms=10, label='cauchy one-sided, local-J')
        axes[0].set_xticks(range(4), order)
        axes[0].set_xlabel('lambda (mm^-2)')
        axes[0].set_ylabel('TRE at shared bifurcations (mm)')
        axes[0].legend()
        axes[0].set_title('final TRE (affine + SVF, symmetric)')
        # ratio fit / llv per level (nonlin rows)
        m = lv.merge(a[['key', 'sweep', 'penalty', 'lam', 'vx', 'nonlin',
                        'prior_dof']], on='key', suffixes=('', '_cfg'))
        nl = m[(m.step == 'nonlin') & (m.sweep == 'lambda')
               & (m.key.str.contains('symmetric'))].copy()
        nl['ratio'] = nl['fit'] / nl['llv']
        nl['lev'] = nl.level.map(lambda s: eval(s)[0])
        for (pen, w), q in nl.groupby(['penalty', 'lam_cfg']):
            g = q.groupby('lev').ratio.mean()
            axes[1].plot(g.index, g.values, marker='o' if pen == 'quadratic'
                         else 's', ls='-' if pen == 'quadratic' else '--',
                         label=f'{pen} w={w}')
        axes[1].set_xscale('log', base=2)
        axes[1].set_yscale('log')
        axes[1].set_xlabel('level size (voxels per side)')
        axes[1].set_ylabel('misfit / regulariser (end of level)')
        axes[1].legend(fontsize=6)
        vxs = m[(m.sweep == 'voxel') & m.step.isin(['affine_only'])].copy()
        vxs['lev'] = vxs.level.map(lambda s: eval(s)[0])
        for (pen, vx), q in vxs.groupby(['penalty', 'vx']):
            axes[2].plot(FOV_MM / q.lev, q['lam'], marker='o', ls='-' if pen ==
                         'quadratic' else '--', label=f'{pen} vx={vx:g}')
        axes[2].set_xlabel('voxel size of the pyramid level (mm)')
        axes[2].set_xscale('log', base=2)
        axes[2].set_ylabel('auto lambda at end of level (mm^-2)')
        axes[2].set_yscale('log')
        axes[2].legend(fontsize=6)
        axes[2].set_title('auto lambda vs level and voxel size (affine)')
        fig.tight_layout()
        fig.savefig(P('a_lambda.png'), dpi=110)
        plt.close(fig)
        d = a[a.sweep == 'dof']
        if len(d):
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
            for pen, q in d.groupby('penalty'):
                q = q.sort_values('prior_dof')
                ax[0].plot(q.prior_dof, q.tre_bif, marker='o', label=pen)
                ax[1].plot(q.prior_dof, q.lam_final, marker='o', label=pen)
            for x in ax:
                x.set_xscale('log')
                x.set_xlabel('prior dof (pseudo-voxels)')
                x.legend()
            ax[0].set_ylabel('TRE bif (mm)')
            ax[1].set_ylabel('final auto lambda (mm^-2)')
            ax[1].set_yscale('log')
            fig.tight_layout()
            fig.savefig(P('a_prior_dof.png'), dpi=110)
            plt.close(fig)
    if os.path.exists(P('b.csv')):
        b = pd.read_csv(P('b.csv'))
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        mods = ['none', 'const', 'local']
        for i, (mag, q) in enumerate(b.groupby('magnitude')):
            g = q.groupby('modulation')
            x = np.arange(3) + 0.15 * i
            ax[0].errorbar(x, [g.tre_cl.mean().get(k, np.nan) for k in mods],
                           yerr=[g.tre_cl.std().get(k, np.nan) for k in mods],
                           marker='o', ls='', capsize=3,
                           label=f'max|u|={mag:g} mm')
            ax[1].bar(x, [g.sec_per_vel_l0.mean().get(k, np.nan)
                          for k in mods], width=0.15,
                      label=f'max|u|={mag:g} mm')
        for x in ax:
            x.set_xticks(range(3), mods)
            x.legend(fontsize=7)
        ax[0].set_ylabel('TRE on shared centrelines (mm)')
        ax[1].set_ylabel('s per nonlin evaluation (finest level)')
        fig.tight_layout()
        fig.savefig(P('b_nonlinear.png'), dpi=110)
        plt.close(fig)
    if os.path.exists(P('c.csv')):
        c = pd.read_csv(P('c.csv'))
        c = c[c.nonlin == False]  # noqa: E712
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        crops = ['none', 'fix', 'mov', 'both']
        for j, side in enumerate(['one-sided', 'symmetric']):
            ax = axes[j]
            k = 0
            for bound in ['replicate', 'dct2']:
                for pen in ['quadratic', 'cauchy']:
                    q = c[(c.side == side) & (c.bound == bound)
                          & (c.penalty == pen)].groupby('crop').tre_bif
                    ax.errorbar(np.arange(4) + 0.08 * k,
                                [q.mean().get(x, np.nan) for x in crops],
                                yerr=[q.std().get(x, np.nan) for x in crops],
                                marker='o' if bound == 'replicate' else 's',
                                ls='-' if pen == 'quadratic' else '--',
                                capsize=2, label=f'{bound}/{pen}')
                    k += 1
            ax.set_xticks(range(4), crops)
            ax.set_xlabel('cropped field of view')
            ax.set_title(side)
            ax.set_yscale('log')
        axes[0].set_ylabel('TRE at shared bifurcations (mm)')
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(P('c_fov.png'), dpi=110)
        plt.close(fig)
    if os.path.exists(P('d.csv')):
        d = pd.read_csv(P('d.csv'))
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for (st, pen), q in d.groupby(['structure', 'penalty']):
            g = q.groupby('eps')
            ax[0].errorbar(g.tre_bif.mean().index, g.tre_bif.mean().values,
                           yerr=g.tre_bif.std().values, marker='o',
                           capsize=2, label=f'{st}/{pen}')
            ax[1].plot(g.n_eval.mean().index, g.n_eval.mean().values,
                       marker='o', label=f'{st}/{pen}')
        for x in ax:
            x.set_xscale('log')
            x.set_xlabel('DISTANCE_EPS')
            x.legend(fontsize=7)
        ax[0].set_ylabel('TRE at shared bifurcations (mm)')
        ax[1].set_ylabel('objective evaluations (all levels)')
        fig.tight_layout()
        fig.savefig(P('d_medial.png'), dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['a', 'b', 'c', 'd', 'plot'])
    ap.add_argument('--max-runs', type=int, default=10 ** 6)
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.part == 'plot':
        return plots()
    os.makedirs(RESULTS, exist_ok=True)
    # (part b: library modes, kept apart from the monkeypatch results)
    wr = Writer('b_lib' if args.part == 'b' else args.part)
    budget = [args.max_runs]
    tic = time.time()
    dict(a=part_a, b=part_b, c=part_c, d=part_d)[args.part](
        CFG[args.part], wr, budget)
    print(f'part {args.part}: {time.time() - tic:.0f}s, '
          f'peak rss {rss():.0f} MB, threads {args.threads}')


if __name__ == '__main__':
    main()
