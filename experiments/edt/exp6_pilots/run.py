"""Exp 6 pilots (synthetic only): other feature types for the EDT loss.

Pilots (each writes results/<pilot>.csv; resumable):

beads      Fiducial beads: 120 random points (balls of radius 1 mm, at
           least 4 mm apart, in a 21 mm ball; 64^3 at 1 mm), a fraction
           m in {0, 1, 5, 10}% missing independently in each image, under
           an anisotropic affine (singular values 1.3/1.0/0.8).
           `@affine affine`. TRE at all beads.
sparse     Sparse annotations: the fixed labels keep only 5 or 3 axial
           slices of (i) the Exp 2 tree as tubes (radius 1.2 -> 0.5 mm),
           or (ii) the contours (surface voxels) of three ellipsoids;
           the moving labels are dense. One-sided EDT (fixed labels
           sparse, moving distance map dense) vs dense fixed labels.
           Anisotropic affine, `@affine affine`. TRE at the bifurcations
           (tree) or on the ellipsoid surfaces.
filaments  Neuron proxy: a deeper random tree (127 thin branches, 1-voxel
           centrelines, 10% of branches unmatched), similarity (s=1.1)
           + smooth field (max |u| 4 mm), `@affine similitude` +
           `@nonlin svf` (settings of Exp 5). TRE at shared branch points.
surface    Partially covered surface: an ellipsoid surface (axes
           17/11/8 mm, surface voxels), the fixed or the moving image
           cropped at x = +5 mm (about a third of the surface removed),
           anisotropic affine, `@affine affine`. TRE on the full surface.

Methods (CLI terms; points are voxel centres of the labels, or bead
centroids, in mm):
    edt        @loss edt (one-sided, quadratic, distance modulation)
    edt_c      @loss edt -r 1 (one-sided, half-Cauchy)
    edt_sym    @loss edt -s (symmetric, quadratic)
    edt_csym   @loss edt -s -r 1
    edt_nomod  @loss edt, --modulate none (one-sided, quadratic)
    dice       @loss dice (label maps)
    cat        @loss cat (label maps)
    cham       @points chamfer (from each fixed point to the warped cloud)
    cham_sym   @points chamfer -s
    *_local    nonlinear steps with the local-Jacobian modulation
               (common.local_jacobian; filaments only)
    cham_trunc @points chamfer --truncate (uniform outliers)
    robust     @points robust (paired by bead identity: oracle; beads only)

Commands:
    python run.py beads|sparse|filaments|surface [--max-runs N]
    python run.py plot
Data: /home/user/data/exp56/exp6/<pid> (not in git).
"""
import os
import sys
import time
import argparse
import resource
import gc

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import shapes, raster, transforms as T  # noqa: E402
from common import register as R, local_jacobian as LJ  # noqa: E402
from scipy import ndimage  # noqa: E402

RESULTS = os.path.join(HERE, 'results')
# one directory per process: two workers may build the same case
DATA = f'/home/user/data/exp56/exp6/{os.getpid()}'
AFF_SV = (1.3, 1.0, 0.8)
NONLIN = ['@nonlin', 'svf', '-v', '2', 'mm', '-l', '0', '0', '-o', 'false',
          '@@optim', 'gn', '-g', '1']
OPTIM = ['@optim', 'interleaved', '-n', '3']
TREE = dict(depth=5, root_length=12., length_ratio=0.78, angle=(25., 50.),
            bow=0.12, root_radius=1.2, radius_ratio=0.75, min_radius=0.5,
            start=(-14., 0., 0.), max_radius=24.)
NEURON = dict(TREE, depth=6, root_length=11., length_ratio=0.8,
              max_radius=26.)
CFG = dict(
    beads=dict(seeds=[0, 1], n=120, radius=1.0, ball=21., missing=[0., 0.01, 0.05,
                                                         0.10],
               methods=['edt', 'edt_c', 'edt_sym', 'edt_nomod', 'dice',
                        'cat', 'cham', 'cham_sym', 'robust']),
    sparse=dict(seeds=[0, 1], shapes=['tree', 'ellipsoids'],
                annotations=['dense', 'slices5', 'slices3'],
                methods=['edt', 'edt_c', 'dice', 'cham', 'cham_trunc']),
    filaments=dict(seeds=[0, 1], fraction=0.1, magnitude=4.,
                   methods=['edt_c_local', 'edt_c', 'edt_csym', 'dice',
                            'cham',
                            'cham_sym']),
    surface=dict(seeds=[0, 1], crops=['none', 'fix', 'mov'], xmax=5.,
                 axes=(17., 11., 8.),
                 methods=['edt', 'edt_c', 'edt_sym', 'edt_csym', 'dice',
                          'cham', 'cham_sym', 'cham_trunc']),
)


def anisotropic(seed):
    rng = np.random.default_rng(2000 + seed)
    R1 = T.random_rotation(3, 8., rng)
    R2 = T.random_rotation(3, 30., rng)
    return T.Transform(R1 @ R2 @ np.diag(AFF_SV) @ R2.T,
                       rng.uniform(-2, 2, 3), name='affine')


def similarity(seed, magnitude, probe):
    rng = np.random.default_rng(1000 + seed)
    lin = 1.1 * T.random_rotation(3, 8., rng)
    field = T.GaussianBumps(3, magnitude, 10., extent=24., seed=seed,
                            probe=probe)
    return T.Transform(lin, rng.uniform(-2, 2, 3), field)


def save_lab(tag, name, lab, grid, crop_xmax=None):
    import nibabel as nib
    aff = grid.affine()
    if crop_xmax is not None:
        x = (np.arange(grid.shape[0]) - grid.shape[0] // 2) * grid.vx
        hi = np.nonzero(x <= crop_xmax)[0][-1] + 1
        lab = lab[:hi]
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f'{tag}_{name}.nii.gz')
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), aff), path)
    return path, lab


def save_pts(tag, name, pts):
    path = os.path.join(DATA, f'{tag}_{name}.csv')
    R.write_points(path, pts)
    return path


def method_args(meth, f):
    """f: dict with fix/mov label files and fixpts/movpts (and paired)"""
    no = ['-o', 'false']
    rep = ['-b', 'replicate']
    if meth.startswith('edt'):
        a = ['@loss', 'edt']
        if meth in ('edt_sym', 'edt_csym'):
            a += ['-s']
        if meth in ('edt_c', 'edt_csym'):
            a += ['-r', '1']
        mod = ['--modulate', 'none'] if meth == 'edt_nomod' else []
        return a + ['@@fix', f['fix'], *rep, *no, *mod,
                    '@@mov', f['mov'], *rep, *no, *mod]
    if meth in ('dice', 'cat'):
        return ['@loss', meth, '@@fix', f['fix'], *no, '@@mov', f['mov'],
                *no]
    if meth.startswith('cham'):
        a = ['@points', 'chamfer']
        if meth == 'cham_sym':
            a += ['-s']
        if meth == 'cham_trunc':
            a += ['--truncate']
        return a + ['@@fix', f['fixpts'], '@@mov', f['movpts']]
    if meth == 'robust':
        return ['@points', 'robust', '@@fix', f['fixpair'], '@@mov',
                f['movpair']]
    raise ValueError(meth)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Writer:
    def __init__(self, name):
        import pandas as pd
        self.path = os.path.join(RESULTS, f'{name}.csv')
        self.done = set()
        if os.path.exists(self.path):
            self.done = set(pd.read_csv(self.path)['key'])

    def write(self, row):
        import pandas as pd
        os.makedirs(RESULTS, exist_ok=True)
        pd.DataFrame([row]).to_csv(self.path, mode='a', index=False,
                                   header=not os.path.exists(self.path),
                                   float_format='%.6g')
        self.done.add(row['key'])
        print(row['key'], f"tre={row['tre']:.4g}",
              f"t={row['time_s']:.1f}s", row.get('error', ''),
              f'rss={rss():.0f}MB', flush=True)


def evaluate(aff, nl, psi, pts, prefix=''):
    y = R.map_points(aff, nl, pts)
    e = np.linalg.norm(y - psi(pts), axis=-1)
    e0 = np.linalg.norm(pts - psi(pts), axis=-1)
    return {f'{prefix}tre': float(e.mean()),
            f'{prefix}tre_median': float(np.median(e)),
            f'{prefix}tre_p95': float(np.percentile(e, 95)),
            f'{prefix}tre_max': float(e.max()),
            f'{prefix}frac_gt2': float((e > 2).mean()),
            f'{prefix}tre0': float(e0.mean())}


def run_jobs(name, cases, methods, wr, budget, model, nonlin=False):
    """cases: list of (case_key, builder) with builder() ->
    (files, psi, eval_pts dict, info)"""
    for ckey, build in cases:
        todo = [m for m in methods if f'{ckey}|{m}' not in wr.done]
        if not todo:
            continue
        files, psi, evals, info = build()
        for meth in todo:
            if meth == 'robust' and 'fixpair' not in files:
                continue
            if budget[0] <= 0:
                return
            budget[0] -= 1
            local = meth.endswith('_local')
            args = ['-v', '0'] + method_args(meth.replace('_local', ''),
                                             files) + \
                ['@affine', model, '-o', 'false']
            if nonlin:
                args += NONLIN + OPTIM
            row = dict(key=f'{ckey}|{meth}', method=meth, **info)
            t0 = time.time()
            try:
                if local:
                    with LJ.use_local_jacobian():
                        aff, nl, sec = R.register(args)
                else:
                    aff, nl, sec = R.register(args)
                row['time_s'] = sec
                for i, (en, pts) in enumerate(evals.items()):
                    row.update(evaluate(aff, nl, psi, pts,
                                        '' if i == 0 else f'{en}_'))
                A = R.affine_matrix(aff)
                row['scale_ratio'] = (abs(np.linalg.det(A[:3, :3])) /
                                      abs(np.linalg.det(psi.lin))) ** (1 / 3)
                row['error'] = ''
                del aff, nl
            except Exception as e:   # report, do not stop the batch
                row.update(time_s=time.time() - t0, tre=np.nan,
                           error=repr(e)[:150].replace(',', ';'))
            gc.collect()
            wr.write(row)


# ----------------------------------------------------------------------
#   pilots
# ----------------------------------------------------------------------

def beads_cases(cfg):
    out = []
    for seed in cfg['seeds']:
        for miss in cfg['missing']:
            def build(seed=seed, miss=miss):
                grid = raster.Grid((64,) * 3, 1.)
                beads = shapes.landmarks(3, cfg['n'], cfg['ball'], 4., seed=seed)
                beads = beads.points
                psi = anisotropic(seed)
                rng = np.random.default_rng(300 + seed)
                k = int(round(miss * len(beads)))
                miss_f = set(rng.choice(len(beads), k, replace=False))
                miss_m = set(rng.choice(len(beads), k, replace=False))
                kf = [i for i in range(len(beads)) if i not in miss_f]
                km = [i for i in range(len(beads)) if i not in miss_m]
                assert grid.inside(psi(beads), margin=2).all()

                def raster_beads(pts):
                    lab = np.zeros(grid.shape, bool)
                    for p in pts:
                        lab |= raster.tubes([p[None]], [cfg['radius']], grid)
                    return lab

                tag = f'beads_s{seed}_m{miss:g}'
                f, lf = save_lab(tag, 'fix', raster_beads(beads[kf]), grid)
                m, lm = save_lab(tag, 'mov', raster_beads(psi(beads[km])),
                                 grid)

                def centroids(lab, ids, true_pts):
                    cc, n = ndimage.label(lab)
                    c = np.asarray(ndimage.center_of_mass(lab, cc,
                                                          range(1, n + 1)))
                    c = (c - grid.offset) * grid.vx
                    # bead identity: closest true bead (oracle pairing)
                    d = np.linalg.norm(c[:, None] - true_pts[None], axis=-1)
                    return c, np.asarray(ids)[d.argmin(1)]

                cf, idf = centroids(lf, kf, beads[kf])
                cm, idm = centroids(lm, km, psi(beads[km]))
                both = sorted(set(idf) & set(idm))
                pf = np.stack([cf[list(idf).index(i)] for i in both])
                pm = np.stack([cm[list(idm).index(i)] for i in both])
                files = dict(fix=f, mov=m,
                             fixpts=save_pts(tag, 'fixpts', cf),
                             movpts=save_pts(tag, 'movpts', cm),
                             fixpair=save_pts(tag, 'fixpair', pf),
                             movpair=save_pts(tag, 'movpair', pm))
                info = dict(seed=seed, missing=miss, n_fix=len(cf),
                            n_mov=len(cm), n_paired=len(both))
                return files, psi, {'beads': beads}, info
            out.append((f'beads|s{seed}|m{miss:g}', build))
    return out


def slice_mask(lab, n):
    """Keep `n` axial (z) slices evenly spaced over the label's extent."""
    z = np.nonzero(lab.any((0, 1)))[0]
    pos = np.linspace(z.min(), z.max(), n + 2)[1:-1].round().astype(int)
    keep = np.zeros(lab.shape[2], bool)
    keep[pos] = True
    return lab & keep[None, None, :]


def ellipsoids():
    """Three ellipsoid surfaces (dense samples) and their centres."""
    specs = [((-9., -4., 0.), (9., 6., 5.)), ((8., 5., 2.), (7., 5., 8.)),
             ((2., -10., -6.), (6., 4., 4.))]
    pts = []
    for c, ax in specs:
        pts.append(shapes.ellipsoid(3, ax, spacing=0.2).points + c)
    return pts


def sparse_cases(cfg):
    out = []
    for seed in cfg['seeds']:
        for shp in cfg['shapes']:
            for ann in cfg['annotations']:
                def build(seed=seed, shp=shp, ann=ann):
                    grid = raster.Grid((72,) * 3, 1.)
                    psi = anisotropic(seed)
                    if shp == 'tree':
                        tree = shapes.random_tree(3, seed=seed, **TREE)
                        lf = raster.tubes(tree.branches, tree.radius, grid)
                        s = abs(np.linalg.det(psi.lin)) ** (1 / 3)
                        lm = raster.tubes([psi(b) for b in tree.branches],
                                          [r * s for r in tree.radius], grid)
                        bif, _ = tree.bifurcations()
                        cl = tree.points()[::20]
                        evals = {'bif': bif, 'cl': cl}
                    else:
                        surf = ellipsoids()
                        allp = np.concatenate(surf)
                        lf = raster.points(allp, grid)
                        lm = raster.points(psi(allp), grid)
                        evals = {'surf': allp[::25]}
                    if ann != 'dense':
                        lf = slice_mask(lf, int(ann[-1]))
                    tag = f'sparse_s{seed}_{shp}_{ann}'
                    f, lf = save_lab(tag, 'fix', lf, grid)
                    m, lm = save_lab(tag, 'mov', lm, grid)
                    files = dict(
                        fix=f, mov=m,
                        fixpts=save_pts(tag, 'fixpts', R.label_points(lf,
                                                                      grid)),
                        movpts=save_pts(tag, 'movpts', R.label_points(lm,
                                                                      grid)))
                    info = dict(seed=seed, shape=shp, annotation=ann,
                                vox_fix=int(lf.sum()), vox_mov=int(lm.sum()))
                    return files, psi, evals, info
                out.append((f'sparse|s{seed}|{shp}|{ann}', build))
    return out


def filament_cases(cfg):
    out = []
    for seed in cfg['seeds']:
        def build(seed=seed):
            grid = raster.Grid((72,) * 3, 1.)
            tree = shapes.random_tree(3, seed=seed, **NEURON)
            subs = shapes.delete_subtrees(tree, cfg['fraction'], seed=seed)
            kf, km = shapes.split_unmatched(tree, subs, seed=seed)
            psi = similarity(seed, cfg['magnitude'], tree.points()[::10])
            assert grid.inside(psi(tree.points())).all()
            lf = raster.points(tree.points(kf), grid)
            lm = raster.points(psi(tree.points(km)), grid)
            tag = f'filaments_s{seed}'
            f, lf = save_lab(tag, 'fix', lf, grid)
            m, lm = save_lab(tag, 'mov', lm, grid)
            bif, _ = tree.bifurcations(keep=kf & km)
            files = dict(fix=f, mov=m,
                         fixpts=save_pts(tag, 'fixpts',
                                         R.label_points(lf, grid)),
                         movpts=save_pts(tag, 'movpts',
                                         R.label_points(lm, grid)))
            cl = tree.points(kf & km)[::20]
            info = dict(seed=seed, n_branches=len(tree), n_bif=len(bif),
                        vox_fix=int(lf.sum()))
            return files, psi, {'bif': bif, 'cl': cl}, info
        out.append((f'filaments|s{seed}', build))
    return out


def surface_cases(cfg):
    out = []
    for seed in cfg['seeds']:
        for crop in cfg['crops']:
            def build(seed=seed, crop=crop):
                grid = raster.Grid((64,) * 3, 1.)
                psi = anisotropic(seed)
                surf = shapes.ellipsoid(3, cfg['axes'], spacing=0.2).points
                lf = raster.points(surf, grid)
                lm = raster.points(psi(surf), grid)
                tag = f'surface_s{seed}_{crop}'
                xf = cfg['xmax'] if crop == 'fix' else None
                xm = cfg['xmax'] if crop == 'mov' else None
                f, lf = save_lab(tag, 'fix', lf, grid, xf)
                m, lm = save_lab(tag, 'mov', lm, grid, xm)
                gf = raster.Grid(grid.shape, 1.)
                files = dict(fix=f, mov=m,
                             fixpts=save_pts(tag, 'fixpts',
                                             R.label_points(lf, gf)),
                             movpts=save_pts(tag, 'movpts',
                                             R.label_points(lm, gf)))
                vis = np.ones(len(surf), bool)
                if xf is not None:
                    vis &= surf[:, 0] <= xf
                if xm is not None:
                    vis &= psi(surf)[:, 0] <= xm
                info = dict(seed=seed, crop=crop,
                            frac_covered=float(vis.mean()))
                return files, psi, {'surf': surf[::50]}, info
            out.append((f'surface|s{seed}|{crop}', build))
    return out


# ----------------------------------------------------------------------
#   plots
# ----------------------------------------------------------------------

def plots():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = lambda n: os.path.join(RESULTS, n)  # noqa: E731

    def bars(ax, df, group, methods, title, ylabel='mean TRE (mm)'):
        groups = list(dict.fromkeys(df[group]))
        w = 0.8 / max(len(methods), 1)
        for i, m in enumerate(methods):
            q = df[df.method == m].groupby(group).tre
            ax.bar(np.arange(len(groups)) + i * w,
                   [q.mean().get(g, np.nan) for g in groups], width=w,
                   yerr=[q.std().get(g, 0) for g in groups], capsize=1,
                   label=m)
        ax.set_xticks(np.arange(len(groups)) + 0.4 - w / 2,
                      [str(g) for g in groups])
        ax.set_yscale('log')
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=6, ncol=2)

    if os.path.exists(P('beads.csv')):
        d = pd.read_csv(P('beads.csv')).drop_duplicates('key')
        fig, ax = plt.subplots(figsize=(9, 3.8))
        bars(ax, d, 'missing', CFG['beads']['methods'],
             'beads: TRE vs fraction missing in each image')
        fig.tight_layout()
        fig.savefig(P('beads.png'), dpi=110)
        plt.close(fig)
    if os.path.exists(P('sparse.csv')):
        d = pd.read_csv(P('sparse.csv')).drop_duplicates('key')
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, shp in zip(axes, ['tree', 'ellipsoids']):
            bars(ax, d[d['shape'] == shp], 'annotation',
                 CFG['sparse']['methods'], f'sparse annotations: {shp}')
        fig.tight_layout()
        fig.savefig(P('sparse.png'), dpi=110)
        plt.close(fig)
    if os.path.exists(P('filaments.csv')):
        d = pd.read_csv(P('filaments.csv')).drop_duplicates('key')
        d['all'] = 'filaments'
        fig, ax = plt.subplots(figsize=(6, 3.8))
        bars(ax, d, 'all', CFG['filaments']['methods'],
             'filaments: TRE at shared branch points',)
        fig.tight_layout()
        fig.savefig(P('filaments.png'), dpi=110)
        plt.close(fig)
    if os.path.exists(P('surface.csv')):
        d = pd.read_csv(P('surface.csv')).drop_duplicates('key')
        fig, ax = plt.subplots(figsize=(9, 3.8))
        bars(ax, d, 'crop', CFG['surface']['methods'],
             'partially covered ellipsoid surface: TRE on the full surface')
        fig.tight_layout()
        fig.savefig(P('surface.png'), dpi=110)
        plt.close(fig)
    # summary: mean over seeds per pilot / condition / method
    conds = dict(beads=['missing'], sparse=['shape', 'annotation'],
                 filaments=[], surface=['crop'])
    rows = []
    for pilot, keys in conds.items():
        if not os.path.exists(P(f'{pilot}.csv')):
            continue
        d = pd.read_csv(P(f'{pilot}.csv')).drop_duplicates('key')
        d['n_fail'] = d['tre'].isna().astype(int)
        g = d.groupby(keys + ['method']).agg(
            n=('key', 'size'), n_fail=('n_fail', 'sum'),
            tre=('tre', 'mean'), tre_sd=('tre', 'std'),
            tre_max=('tre_max', 'max'), tre0=('tre0', 'mean'),
            frac_gt2=('frac_gt2', 'mean'), time_s=('time_s', 'mean'))
        g = g.reset_index()
        g.insert(0, 'pilot', pilot)
        rows.append(g)
    if rows:
        pd.concat(rows).to_csv(P('summary.csv'), index=False,
                               float_format='%.4g')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot', choices=['beads', 'sparse', 'filaments',
                                      'surface', 'plot'])
    ap.add_argument('--max-runs', type=int, default=10 ** 6)
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.pilot == 'plot':
        return plots()
    os.makedirs(RESULTS, exist_ok=True)
    cfg = CFG[args.pilot]
    wr = Writer(args.pilot)
    budget = [args.max_runs]
    tic = time.time()
    if args.pilot == 'beads':
        run_jobs('beads', beads_cases(cfg), cfg['methods'], wr, budget,
                 'affine')
    elif args.pilot == 'sparse':
        run_jobs('sparse', sparse_cases(cfg), cfg['methods'], wr, budget,
                 'affine')
    elif args.pilot == 'filaments':
        run_jobs('filaments', filament_cases(cfg), cfg['methods'], wr,
                 budget, 'similitude', nonlin=True)
    elif args.pilot == 'surface':
        run_jobs('surface', surface_cases(cfg), cfg['methods'], wr, budget,
                 'affine')
    print(f'{args.pilot}: {time.time() - tic:.0f}s, peak rss {rss():.0f} '
          f'MB, threads {args.threads}')


if __name__ == '__main__':
    main()
