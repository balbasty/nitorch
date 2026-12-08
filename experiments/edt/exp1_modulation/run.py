"""Exp 1: validate the distance modulation against the true warped EDT.

For each shape (2D/3D; codimension 1-3) and known warp `psi`
(fixed -> moving), the moving structure `S` is rasterised at 1 mm and its
distance map `D` computed with `nitorch`'s `distance_map`. The fixed-space
distance to the warped structure `psi^{-1}(S)` is estimated at the 1 mm
fixed voxels by

    none   D(psi(x))
    p2p    D |J^{-1} n|        (library `Modulation`, 'distance')
    plane  D / |J^T n|         (experiment-only)
    fd     W / |grad W|        (finite differences of W = D(psi(x)))

where `J` is the *affine* Jacobian of `psi` and `n` the unit gradient of D.

Two sources of `D` (and `n`):

* `pipeline`: 1 mm EDT of the 1 mm moving labels, sampled with linear
  interpolation (as `nitorch register` does). Truth: EDT at 0.25 mm of
  the warped structure, rasterised at 0.25 mm, taken at the 1 mm centres.
  (The handoff's ground truth.) Includes the 1 mm discretisation.
* `exact`: exact distance to (and direction from) the closest point of `S`
  (k-d tree on samples 0.05 mm apart). Truth: exact distance to the
  warped samples. Isolates the estimator's own (modelling) error.

Fields of view: fixed 64 mm (1 mm; 0.25 mm truth = 256^3 voxels), moving
96 mm (1 mm) so that `psi(x)` stays inside for the transforms used;
voxels whose `psi(x)` falls out of the moving field of view are excluded.

Outputs (results/): bands.csv (per band), profile.csv (1 mm distance
bins), summary.json, and PNG plots (see `plots`).
"""
import os
import sys
import json
import time
import argparse
import resource

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import shapes, raster, transforms as T, estimators as E  # noqa
from nitorch.tools.registration.losses.edt import distance_map  # noqa

RESULTS = os.path.join(HERE, 'results')
SEED = 1234
FOV_FIX = 64        # mm (1 mm voxels)
FOV_MOV = 96        # mm (1 mm voxels)
HR = 4              # truth upsampling (0.25 mm)
BANDS = [('near', 0, 3), ('mid', 3, 10), ('far', 10, np.inf)]
ESTIMATORS = ['none', 'p2p', 'plane', 'fd']
TOL = {'pipeline': 0.5, 'exact': 0.02}   # mm, for ordering checks


def make_shapes(dim):
    if dim == 3:
        tree = shapes.random_tree(3, depth=4, root_length=10.,
                                  max_radius=11., seed=SEED)
        return [shapes.landmarks(3, 12, 10., seed=SEED),
                shapes.helix(),
                tree.as_shape(),
                # 0.1 mm sampling (0.05 elsewhere): the k-d tree queries
                # of points near the centre of closed surfaces are slow
                shapes.sphere(3, spacing=0.1),
                shapes.ellipsoid(3, spacing=0.1)]
    tree = shapes.random_tree(2, depth=4, root_length=10.,
                              max_radius=11., seed=SEED)
    return [shapes.landmarks(2, 8, 10., seed=SEED),
            shapes.spiral(),
            tree.as_shape(),
            shapes.sphere(2),
            shapes.ellipsoid(2, (11., 6.))]


def make_transforms(dim):
    rng = np.random.default_rng(SEED + dim)
    out = [('rigid', 0, T.rigid(dim, rng))]
    for s in (0.5, 0.8, 1.25, 2.):
        out.append(('similarity', s, T.similarity(dim, s, rng)))
    for r in (1.5, 2., 3.):
        out.append(('anisotropic', r, T.anisotropic(dim, r, rng)))
    for k in (0.1, 0.3, 0.6):
        out.append(('shear', k, T.shear(dim, k, rng)))
    for m in (0., 1., 2., 4.):
        out.append(('nonlinear', m, T.affine_nonlinear(
            dim, m, np.random.default_rng(SEED + 10 * dim), seed=SEED)))
    return out


def estimates(source, W, g, lin, grid_fix, grid_mov, mugrad=None):
    est = {'none': W}
    if mugrad is not None:     # library implementation
        est['p2p'], _ = E.library_point_to_point(W, mugrad, lin,
                                                 grid_fix, grid_mov)
        est['p2p_check'] = E.point_to_point(W, g, lin)
    else:
        est['p2p'] = E.point_to_point(W, g, lin)
    est['plane'] = E.point_to_plane(W, g, lin)
    est['fd'] = E.finite_difference(W, grid_fix.vx)
    return est


def band_stats(est, truth, valid, tol):
    rows = []
    for name, lo, hi in BANDS:
        m = valid & (truth >= lo) & (truth < hi)
        n = int(m.sum())
        t = truth[m]
        for k in ESTIMATORS:
            if n == 0:
                continue
            e = est[k][m] - t
            pos = t > 0.5
            rel = e[pos] / t[pos] if pos.any() else np.array([np.nan])
            rows.append(dict(
                band=name, estimator=k, n=n,
                mean_err=float(e.mean()), mae=float(np.abs(e).mean()),
                rmse=float(np.sqrt((e ** 2).mean())),
                p95_abs=float(np.quantile(np.abs(e), 0.95)),
                mean_rel=float(np.mean(rel)), med_rel=float(np.median(rel)),
                frac_below=float((e < -tol).mean()),
                frac_above=float((e > tol).mean())))
    return rows


def profile_stats(est, truth, valid, maxd=30):
    rows = []
    edges = np.arange(0, maxd + 1, 1.)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = valid & (truth >= lo) & (truth < hi)
        if m.sum() < 20:
            continue
        t = truth[m]
        for k in ESTIMATORS:
            e = est[k][m] - t
            pos = t > 0.5
            rows.append(dict(bin_lo=lo, bin_hi=hi, estimator=k,
                             n=int(m.sum()), mean_err=float(e.mean()),
                             mean_rel=float(np.mean(e[pos] / t[pos]))
                             if pos.any() else np.nan,
                             mae=float(np.abs(e).mean())))
    return rows


def run_case(dim, shape, group, param, psi, timings):
    grid_fix = raster.Grid((FOV_FIX,) * dim, 1.)
    grid_mov = raster.Grid((FOV_MOV,) * dim, 1.)
    grid_hr = raster.Grid((FOV_FIX * HR,) * dim, 1. / HR)
    assert np.allclose(grid_hr.world()[(slice(None, None, HR),) * dim],
                       grid_fix.world())

    x = grid_fix.world()                              # (*shape, dim)
    y = psi(x.reshape(-1, dim)).reshape(x.shape)      # psi(x), moving mm
    valid = grid_mov.inside(y, margin=1)
    lin = psi.lin

    # warped structure (fixed space) and the truths
    t0 = time.time()
    warped = psi.inverse(shape.points)
    lab_hr = raster.points(warped, grid_hr)
    n_out = int((~grid_hr.inside(warped)).sum())
    truth_hr = raster.edt(lab_hr, grid_hr.vx)[(slice(None, None, HR),) * dim]
    del lab_hr
    truth_kd, _ = raster.nearest(x.reshape(-1, dim), warped)
    truth_kd = truth_kd.reshape(x.shape[:-1])
    timings['truth'] += time.time() - t0

    out = []
    # --- pipeline: 1 mm labels, nitorch distance map + interpolation
    t0 = time.time()
    lab = raster.points(shape.points, grid_mov)
    D = distance_map(torch.as_tensor(lab, dtype=torch.float32)[None],
                     dim=dim, vx=1.)[0].double().numpy()
    W, mugrad, gw = E.warp_distance(D, grid_mov, y)
    est = estimates('pipeline', W, gw, lin, grid_fix, grid_mov, mugrad)
    p2p_lib_vs_check = float(np.abs(est['p2p'] - est.pop('p2p_check'))
                             [valid].max())
    for truth_name, truth in (('hr', truth_hr), ('kd', truth_kd)):
        for r in band_stats(est, truth, valid, TOL['pipeline']):
            out.append(dict(source='pipeline', truth=truth_name, **r))
    prof = [dict(source='pipeline', **r)
            for r in profile_stats(est, truth_hr, valid)]
    timings['pipeline'] += time.time() - t0

    # --- exact distance to the moving structure
    t0 = time.time()
    Dx, nx = raster.nearest(y.reshape(-1, dim), shape.points)
    Dx = Dx.reshape(x.shape[:-1])
    nx = nx.reshape(x.shape)
    est = estimates('exact', Dx, nx, lin, grid_fix, grid_mov)
    for r in band_stats(est, truth_kd, valid, TOL['exact']):
        out.append(dict(source='exact', truth='kd', **r))
    prof += [dict(source='exact', **r)
             for r in profile_stats(est, truth_kd, valid)]
    timings['exact'] += time.time() - t0

    meta = dict(dim=dim, shape=shape.name, codim=shape.codim, group=group,
                param=param, transform=psi.name,
                sv=np.linalg.svd(lin, compute_uv=False).round(4).tolist(),
                n_valid=int(valid.sum()), n_warped_out=n_out,
                truth_hr_vs_kd_mae=float(np.abs(truth_hr - truth_kd)
                                         [valid].mean()),
                truth_hr_vs_kd_max=float(np.abs(truth_hr - truth_kd)
                                         [valid].max()),
                p2p_library_vs_formula_max=p2p_lib_vs_check)
    for r in out:
        r.update({k: meta[k] for k in ('dim', 'shape', 'codim', 'group',
                                       'param', 'transform')})
    for r in prof:
        r.update({k: meta[k] for k in ('dim', 'shape', 'codim', 'group',
                                       'param', 'transform')})
    return out, prof, meta


# ----------------------------------------------------------------------
#   plots
# ----------------------------------------------------------------------
COLORS = dict(none='#7f7f7f', p2p='#1f77b4', plane='#d62728', fd='#2ca02c')
LABELS = dict(none='none: D(psi)', p2p='point-to-point D|J^-1 n| (library)',
              plane='point-to-plane D/|J^T n|', fd='finite diff. W/|grad W|')
CASES = [('similarity', 2.0), ('similarity', 0.5), ('anisotropic', 3.0),
         ('shear', 0.6), ('nonlinear', 4.0)]


def plot_profiles(prof, dim, source, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = prof[(prof.dim == dim) & (prof.source == source)]
    codims = sorted(p.codim.unique(), reverse=True)
    fig, axes = plt.subplots(len(CASES), len(codims),
                             figsize=(4 * len(codims), 2.6 * len(CASES)),
                             sharex=True, squeeze=False)
    for i, (group, param) in enumerate(CASES):
        for j, cd in enumerate(codims):
            ax = axes[i, j]
            q = p[(p.group == group) & (p.param == param) & (p.codim == cd)]
            for k in ESTIMATORS:
                r = q[q.estimator == k]
                # pool shapes of the same codimension (weighted by count)
                g = r.groupby('bin_lo').apply(
                    lambda t: np.average(t.mean_rel, weights=t.n),
                    include_groups=False)
                ax.plot(g.index + 0.5, 100 * g.values, color=COLORS[k],
                        label=LABELS[k])
            ax.axhline(0, color='k', lw=0.5)
            ax.set_ylim(-60, 60)
            names = ', '.join(sorted(q['shape'].unique()))
            ax.set_title(f'{q['transform'].iloc[0] if len(q) else group} | '
                         f'codim {cd} ({names})', fontsize=8)
            if j == 0:
                ax.set_ylabel('mean rel. error (%)')
            if i == len(CASES) - 1:
                ax.set_xlabel('true distance (mm = fixed voxels)')
    axes[0, 0].legend(fontsize=7, loc='lower right')
    truth = 'EDT of 0.25 mm warped labels' if source == 'pipeline' else \
        'exact distance to warped samples'
    fig.suptitle(f'Exp 1 ({dim}D, {source} D; truth: {truth})')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_bands(bands, dim, source, truth, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    b = bands[(bands.dim == dim) & (bands.source == source)
              & (bands.truth == truth)]
    b = b.assign(case=b['transform'])
    order = list(dict.fromkeys(b.case))
    codims = sorted(b.codim.unique(), reverse=True)
    fig, axes = plt.subplots(len(BANDS), len(codims),
                             figsize=(5 * len(codims), 3.2 * len(BANDS)),
                             squeeze=False, sharey='row')
    x = np.arange(len(order))
    for i, (band, _, _) in enumerate(BANDS):
        for j, cd in enumerate(codims):
            ax = axes[i, j]
            q = b[(b.band == band) & (b.codim == cd)]
            for kk, k in enumerate(ESTIMATORS):
                r = q[q.estimator == k].groupby('case').apply(
                    lambda t: np.average(t.mean_err, weights=t.n),
                    include_groups=False).reindex(order)
                ax.bar(x + (kk - 1.5) * 0.2, r.values, 0.2, color=COLORS[k],
                       label=LABELS[k])
            ax.axhline(0, color='k', lw=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(order, rotation=90, fontsize=6)
            ax.set_title(f'{band} band | codim {cd}', fontsize=9)
            ax.set_yscale('symlog', linthresh=0.1)
            if j == 0:
                ax.set_ylabel('mean signed error (mm)')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f'Exp 1 ({dim}D, {source} D, truth={truth}): '
                 f'mean signed error per band')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_nonlinear(bands, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    b = bands[(bands.group == 'nonlinear') & (bands.source == 'exact')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, dim in zip(axes, (2, 3)):
        q = b[b.dim == dim]
        for k in ESTIMATORS:
            for cd, ls in zip(sorted(q.codim.unique()), ['-', '--', ':']):
                r = q[(q.estimator == k) & (q.codim == cd)].groupby(
                    'param').apply(lambda t: np.average(t.mae, weights=t.n),
                                   include_groups=False)
                ax.plot(r.index, r.values, ls, color=COLORS[k], marker='o',
                        label=f'{k} codim {cd}')
        ax.set_yscale('log')
        ax.set_xlabel('max |u| of the nonlinear field (mm)')
        ax.set_ylabel('MAE over all bands (mm)')
        ax.set_title(f'{dim}D, exact D, affine + nonlinear')
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_plots():
    import pandas as pd
    bands = pd.read_csv(os.path.join(RESULTS, 'bands.csv'))
    prof = pd.read_csv(os.path.join(RESULTS, 'profile.csv'))
    for dim in sorted(bands.dim.unique()):
        for source in ('exact', 'pipeline'):
            plot_profiles(prof, dim, source, os.path.join(
                RESULTS, f'error_vs_distance_{dim}d_{source}.png'))
        plot_bands(bands, dim, 'exact', 'kd', os.path.join(
            RESULTS, f'bands_{dim}d_exact.png'))
        plot_bands(bands, dim, 'pipeline', 'hr', os.path.join(
            RESULTS, f'bands_{dim}d_pipeline.png'))
    plot_nonlinear(bands, os.path.join(RESULTS, 'nonlinear_magnitude.png'))


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    if args.plot_only:
        return make_plots()
    os.makedirs(RESULTS, exist_ok=True)
    timings = dict(truth=0., pipeline=0., exact=0.)
    rows, profs, metas = [], [], []
    tic = time.time()
    for dim in args.dims:
        shp = make_shapes(dim)
        trf = make_transforms(dim)
        if args.quick:
            shp, trf = shp[:2], trf[:3]
        for shape in shp:
            for group, param, psi in trf:
                t0 = time.time()
                r, p, m = run_case(dim, shape, group, param, psi, timings)
                rows += r
                profs += p
                metas.append(m)
                print(f'{dim}D {shape.name:9s} {psi.name:22s} '
                      f'{time.time() - t0:5.1f}s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'bands.csv'), index=False,
              float_format='%.5g')
    pd.DataFrame(profs).to_csv(os.path.join(RESULTS, 'profile.csv'),
                               index=False, float_format='%.5g')
    with open(os.path.join(RESULTS, 'cases.json'), 'w') as f:
        json.dump(dict(seed=SEED, fov_fix_mm=FOV_FIX, fov_mov_mm=FOV_MOV,
                       truth_vx_mm=1 / HR, threads=torch.get_num_threads(),
                       timings_s=timings, total_s=time.time() - tic,
                       peak_rss_mb=resource.getrusage(
                           resource.RUSAGE_SELF).ru_maxrss / 1024,
                       cases=metas), f, indent=1)
    print(f'total {time.time() - tic:.0f}s', timings)
    make_plots()


if __name__ == '__main__':
    main()
