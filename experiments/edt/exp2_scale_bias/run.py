"""Exp 2: scale bias and degeneracy of the distance modulation.

A random vessel-like tree (3D, 63 branches, ~300 mm of centreline,
within a 24 mm ball) is rasterised at 1 mm (72^3 voxels) in the fixed image
as 1-voxel centrelines ('thin', main run) or tubes of radius 1.2 -> 0.5 mm
('tubes', secondary run); the moving image is the same
tree mapped by a known `psi` (fixed -> moving). A fraction f of the
branches (random subtrees, `common.shapes.delete_subtrees`) exists in only
one image: each deleted subtree is removed from the fixed or the moving
image (alternately). The affine is then recovered with `nitorch register`
(in-process CLI, `@loss edt`), under:

* modulation: none | distance (point-to-point, library) |
  plane (point-to-plane, `common.estimators.use_point_to_plane`);
* penalty: quadratic (half-normal) | nu=1 (half-Cauchy, `-r 1`);
* one-sided | symmetric (`-s`);

for a similarity (`@affine similitude`, true scale 1.15) and an
anisotropic affine (`@affine affine`, true singular values 1.3/1.0/0.8),
f in {0, 0.1, 0.3, 0.5} and 5 seeds (tree, deletion, rotation and
translation). Lambda: auto (default). Boundaries: replicate (as in the
library test; dct2 mirrors structures into the extrapolated region).

Metrics: recovered scale (det^(1/3)) / true scale, singular values of the
recovered linear part `A` and of the error `A psi^{-1}`, TRE at the
bifurcations shared by both images, |A b - psi(b)| in moving mm.

Commands (all seeds fixed):
    python run.py                                   # thin, full grid
    python run.py --labels tubes --transforms similarity \
        --fractions 0 0.5 --seeds 0 1 2 --modulations none distance
    python run.py --plot-only

Outputs (results/): runs.csv (one row per registration), summary.csv,
PNG plots. Images are written to /home/user/data/edt_exp12 (not in git).
"""
import os
import sys
import json
import time
import argparse
import resource
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import shapes, raster, transforms as T, estimators as E  # noqa
import nibabel as nib  # noqa: E402

RESULTS = os.path.join(HERE, 'results')
DATA = '/home/user/data/edt_exp12/exp2'
SEEDS = [0, 1, 2, 3, 4]
FRACTIONS = [0.0, 0.1, 0.3, 0.5]
TRANSFORMS = ['similarity', 'affine']
MODULATIONS = ['none', 'distance', 'plane']
PENALTIES = ['quadratic', 'cauchy']
SIDES = ['one-sided', 'symmetric']
LABELS = ['thin']
SHAPE = (72, 72, 72)
TREE = dict(depth=5, root_length=12., length_ratio=0.78, angle=(25., 50.),
            bow=0.12, root_radius=1.2, radius_ratio=0.75, min_radius=0.5,
            start=(-14., 0., 0.), max_radius=24.)
SCALE = 1.15
AFF_SV = (1.3, 1.0, 0.8)


def true_transform(kind, seed):
    rng = np.random.default_rng(1000 + seed)
    R1 = T.random_rotation(3, 8., rng)
    t = rng.uniform(-2, 2, 3)
    if kind == 'similarity':
        lin = SCALE * R1
    else:
        R2 = T.random_rotation(3, 30., rng)
        lin = R1 @ R2 @ np.diag(AFF_SV) @ R2.T
    return T.Transform(lin, t, name=kind)


def make_case(kind, fraction, seed, labels='thin'):
    """Write the fixed/moving label images and return the ground truth.

    labels: 'thin' (1-voxel centrelines) or 'tubes' (radius 1.2 -> 0.5 mm,
    scaled by the transform's det^(1/3) in the moving image).
    """
    tree = shapes.random_tree(3, seed=seed, **TREE)
    if labels == 'thin':
        tree.radius = [0.] * len(tree)
    subs = shapes.delete_subtrees(tree, fraction, seed=seed)
    keep_fix, keep_mov = shapes.split_unmatched(tree, subs, seed=seed)
    psi = true_transform(kind, seed)
    grid = raster.Grid(SHAPE, 1.)
    scale = abs(np.linalg.det(psi.lin)) ** (1 / 3)
    lab_fix = raster.tubes([tree.branches[i] for i in sorted(keep_fix)],
                           [tree.radius[i] for i in sorted(keep_fix)], grid)
    lab_mov = raster.tubes([psi(tree.branches[i]) for i in sorted(keep_mov)],
                           [tree.radius[i] * scale for i in sorted(keep_mov)],
                           grid)
    assert grid.inside(np.concatenate([psi(b) for b in tree.branches])).all()
    assert grid.inside(np.concatenate(tree.branches)).all()
    os.makedirs(DATA, exist_ok=True)
    tag = f'{labels}_{kind}_f{fraction:g}_s{seed}'
    files = []
    for name, lab in (('fix', lab_fix), ('mov', lab_mov)):
        path = os.path.join(DATA, f'{tag}_{name}.nii.gz')
        nib.save(nib.Nifti1Image(lab.astype(np.uint8), grid.affine()), path)
        files.append(path)
    both = keep_fix & keep_mov
    union = keep_fix | keep_mov
    bif, _ = tree.bifurcations(keep=both)
    info = dict(n_branches=len(tree), n_unmatched=len(union - both),
                frac_unmatched=len(union - both) / len(union),
                len_unmatched=1 - tree.length(both) / tree.length(union),
                n_fix_only=len(keep_fix - keep_mov),
                n_mov_only=len(keep_mov - keep_fix), n_bif=len(bif),
                vox_fix=int(lab_fix.sum()), vox_mov=int(lab_mov.sum()))
    return files, psi, bif, info


def register(fix, mov, model, modulation, penalty, side, out):
    from nitorch.cli.registration.register.cli import _cli
    mod = 'none' if modulation == 'none' else 'distance'
    args = ['-v', '0', '@loss', 'edt']
    if side == 'symmetric':
        args += ['-s']
    if penalty == 'cauchy':
        args += ['-r', '1']
    args += ['@@fix', fix, '-b', 'replicate', '--modulate', mod, '-o', 'false',
             '@@mov', mov, '-b', 'replicate', '--modulate', mod, '-o', 'false',
             '@affine', model, '-o', out]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if modulation == 'plane':
            with E.use_point_to_plane():
                _cli(args)
        else:
            _cli(args)
    from nitorch import io
    return io.transforms.map(out).fdata().squeeze().numpy()


def metrics(A, psi, bif):
    lin = A[:3, :3]
    sv = np.linalg.svd(lin, compute_uv=False)
    err = lin @ np.linalg.inv(psi.lin)
    sv_err = np.linalg.svd(err, compute_uv=False)
    scale = abs(np.linalg.det(lin)) ** (1 / 3)
    true_scale = abs(np.linalg.det(psi.lin)) ** (1 / 3)
    tre = np.linalg.norm(bif @ lin.T + A[:3, 3] - psi(bif), axis=-1)
    return dict(scale=scale, scale_ratio=scale / true_scale,
                sv1=sv[0], sv2=sv[1], sv3=sv[2],
                sv_err1=sv_err[0], sv_err2=sv_err[1], sv_err3=sv_err[2],
                tre_mean=float(tre.mean()), tre_median=float(np.median(tre)),
                tre_max=float(tre.max()),
                A=np.round(A[:3], 5).tolist())


# ----------------------------------------------------------------------
#   summary and plots
# ----------------------------------------------------------------------
COLORS = dict(none='#7f7f7f', distance='#1f77b4', plane='#d62728')


def summarise(df):
    keys = ['labels', 'transform', 'fraction', 'modulation', 'penalty',
            'side']
    ok = df[df.status == 'ok']
    agg = ok.groupby(keys).agg(
        n_ok=('seed', 'size'),
        scale_ratio_mean=('scale_ratio', 'mean'),
        scale_ratio_sd=('scale_ratio', 'std'),
        scale_ratio_min=('scale_ratio', 'min'),
        tre_mean=('tre_mean', 'mean'), tre_median=('tre_median', 'median'),
        tre_max=('tre_max', 'max'),
        sv_err1=('sv_err1', 'mean'), sv_err3=('sv_err3', 'mean'),
        sv_err3_min=('sv_err3', 'min'),
        frac_unmatched=('frac_unmatched', 'mean'),
        time_s=('time_s', 'mean'))
    fails = df.groupby(keys).apply(lambda t: int((t.status != 'ok').sum()),
                                   include_groups=False).rename('n_fail')
    return agg.join(fails, how='outer').reset_index()


def plot_metric(summ, df, labels, metric, ylabel, path, ref=None,
                log=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = df[(df.labels == labels) & (df.status == 'ok')]
    kinds = [k for k in TRANSFORMS if k in set(d['transform'])]
    fig, axes = plt.subplots(len(kinds), 2, figsize=(10, 3.6 * len(kinds)),
                             squeeze=False, sharey='row')
    for i, kind in enumerate(kinds):
        for j, side in enumerate(SIDES):
            ax = axes[i, j]
            for mod in MODULATIONS:
                for pen, ls, mk in (('quadratic', '-', 'o'),
                                    ('cauchy', '--', 's')):
                    q = d[(d['transform'] == kind) & (d.side == side)
                          & (d.modulation == mod) & (d.penalty == pen)]
                    if not len(q):
                        continue
                    g = q.groupby('fraction')[metric]
                    off = (MODULATIONS.index(mod) - 1) * 0.008 + \
                        (0.003 if pen == 'cauchy' else 0)
                    ax.errorbar(g.mean().index + off, g.mean().values,
                                yerr=g.std().values, ls=ls, marker=mk,
                                ms=4, capsize=2, color=COLORS[mod],
                                label=f'{mod} / {pen}')
                    # failed runs (singular GN solve)
                    nf = df[(df.labels == labels) & (df['transform'] == kind)
                            & (df.side == side) & (df.modulation == mod)
                            & (df.penalty == pen) & (df.status != 'ok')]
                    for f, c in nf.groupby('fraction').size().items():
                        ax.annotate(f'{c} fail', (f, ax.get_ylim()[0]),
                                    color=COLORS[mod], fontsize=6)
            if ref is not None:
                ax.axhline(ref, color='k', lw=0.6)
            if log:
                ax.set_yscale('log')
            ax.set_title(f'{labels} labels | {kind} | {side}', fontsize=9)
            ax.set_xlabel('fraction of branches deleted (split between '
                          'images)')
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_plots():
    import pandas as pd
    df = pd.read_csv(os.path.join(RESULTS, 'runs.csv'))
    summ = summarise(df)
    summ.to_csv(os.path.join(RESULTS, 'summary.csv'), index=False,
                float_format='%.5g')
    for labels in sorted(df.labels.unique()):
        plot_metric(summ, df, labels, 'scale_ratio',
                    'recovered / true scale (det^1/3)',
                    os.path.join(RESULTS, f'scale_{labels}.png'), ref=1)
        plot_metric(summ, df, labels, 'tre_mean',
                    'mean TRE at shared bifurcations (mm)',
                    os.path.join(RESULTS, f'tre_{labels}.png'), log=True)
        plot_metric(summ, df, labels, 'sv_err3',
                    'smallest singular value of A psi^-1',
                    os.path.join(RESULTS, f'sv_min_{labels}.png'), ref=1)
        plot_metric(summ, df, labels, 'sv_err1',
                    'largest singular value of A psi^-1',
                    os.path.join(RESULTS, f'sv_max_{labels}.png'), ref=1)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--fractions', type=float, nargs='+', default=FRACTIONS)
    ap.add_argument('--transforms', nargs='+', default=TRANSFORMS)
    ap.add_argument('--modulations', nargs='+', default=MODULATIONS)
    ap.add_argument('--penalties', nargs='+', default=PENALTIES)
    ap.add_argument('--sides', nargs='+', default=SIDES)
    ap.add_argument('--labels', nargs='+', default=LABELS)
    ap.add_argument('--out', default=os.path.join(RESULTS, 'runs.csv'))
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    if args.plot_only:
        return make_plots()
    os.makedirs(RESULTS, exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.labels, prev['transform'], prev.fraction,
                       prev.seed, prev.modulation, prev.penalty, prev.side))
    tic = time.time()
    for labels, kind in [(lab, k) for lab in args.labels
                         for k in args.transforms]:
        model = 'similitude' if kind == 'similarity' else 'affine'
        for fraction in args.fractions:
            for seed in args.seeds:
                files, psi, bif, info = make_case(kind, fraction, seed,
                                                  labels)
                init = metrics(np.eye(4), psi, bif)
                for modulation in args.modulations:
                    for penalty in args.penalties:
                        for side in args.sides:
                            key = (labels, kind, fraction, seed,
                                   modulation, penalty, side)
                            if key in done:
                                continue
                            out = os.path.join(DATA, 'aff.lta')
                            t0 = time.time()
                            # the GN solve raises on an all-zero Hessian
                            # (nitorch/tests/test_register_edt_zero_hessian)
                            status = 'ok'
                            try:
                                A = register(*files, model, modulation,
                                             penalty, side, out)
                                res = metrics(A, psi, bif)
                            except Exception as e:
                                status = type(e).__name__
                                res = {k: np.nan for k in init}
                                res['A'] = None
                            row = dict(labels=labels, status=status,
                                       transform=kind, fraction=fraction,
                                       seed=seed, modulation=modulation,
                                       penalty=penalty, side=side,
                                       time_s=time.time() - t0,
                                       tre_init=init['tre_mean'], **info,
                                       **res)
                            row['A'] = json.dumps(row['A'])
                            pd.DataFrame([row]).to_csv(
                                args.out, mode='a', index=False,
                                header=not os.path.exists(args.out),
                                float_format='%.5g')
                            print(f'{labels} {kind:10s} f={fraction:.1f} '
                                  f's={seed} {status} '
                                  f'{modulation:8s} {penalty:9s} {side:9s} '
                                  f'scale={row["scale_ratio"]:.4f} '
                                  f'tre={row["tre_mean"]:.3f} '
                                  f'({row["time_s"]:.1f}s)', flush=True)
    print(f'total {time.time() - tic:.0f}s, peak rss '
          f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}'
          ' MB')


if __name__ == '__main__':
    main()
