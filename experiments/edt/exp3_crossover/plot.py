"""Plots and crossover table for Exp 3 (called by `python run.py plot`).

Extrapolation (marked `extrap` in crossover.csv / dashed in plots):
- point methods that time out: t(N) = t(N0) * (N/N0)^p, with p = 2
  for brute force (chamfer, CPD: O(N*M)) and p = 1 for the k-d tree;
- dense EDT skipped for memory: t(V) = t(V0) * V^3/V0^3 (linear in voxels).
Schedule total: `levels` pyramid levels (V, V/2, V/4 per side) x `iters`.
- dense EDT  : precompute(V) + iters * sum_l t_dense(V/2^l)
  (the coarser distance maps are taken as downsampled, cost ignored)
- sparse EDT : precompute(V) + levels * iters * t_sparse(V, N)
- kdtree     : build + levels * iters * t_query(N)
- chamfer/CPD: levels * iters * t(N)
"""
import os
import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(res):
    rows = list(csv.DictReader(open(os.path.join(res, 'raw.csv'))))
    T = {}
    M = {}
    for r in rows:
        k = (r['task'], int(r['V']), int(r['N']), int(r['K']))
        if r['status'] in ('ok', 'over cap') and r['time_s']:
            T[k] = float(r['time_s'])
            M[k] = float(r['peak_rss_mb'])
    return rows, T, M


def get(T, task, V, N, K):
    """Return (time, extrapolated?)."""
    if task in ('chamfer', 'cpd', 'kdtree'):
        V = 256
    if (task, V, N, K) in T:
        return T[(task, V, N, K)], False
    if task in ('chamfer', 'cpd', 'kdtree', 'edt_sparse'):
        p = 2 if task in ('chamfer', 'cpd') else 1
        done = sorted(n for (t, v, n, k) in T if t == task and v == V
                      and k == K)
        if not done:
            return math.nan, True
        n0 = done[-1]
        return T[(task, V, n0, K)] * (N / n0) ** p, True
    if task in ('edt_dense', 'edt_pre'):
        done = sorted(v for (t, v, n, k) in T if t == task and k == K)
        if not done:
            return math.nan, True
        v0 = done[-1]
        n0 = [n for (t, v, n, k) in T if t == task and v == v0 and k == K][0]
        return T[(task, v0, n0, K)] * (V / v0) ** 3, True
    return math.nan, True


def per_iter(T, task, V, N, K):
    if task == 'edt_dense':
        return get(T, 'edt_dense', V, 0, K)
    return get(T, task, V, N, K)


def total(T, task, V, N, K, levels, iters):
    pre, ep = get(T, 'edt_pre', V, 100000, K)
    if task == 'edt_dense':
        ts = [get(T, 'edt_dense', V // 2 ** l, 0, K) for l in range(levels)]
        return pre + iters * sum(t for t, _ in ts), ep or any(e for _, e in ts)
    t, e = get(T, task, V, N, K)
    if task == 'edt_sparse':
        return pre + levels * iters * t, e or ep
    if task == 'kdtree':
        b = T.get(('kdtree_build', 256, N, K), 0.)
        return b + levels * iters * t, e
    return levels * iters * t, e


def crossover(Ns, edt, pts):
    """Smallest N (log-interpolated) where the point method is slower."""
    Ns = np.log10(np.asarray(Ns, float))
    d = np.log10(np.asarray(pts)) - np.log10(np.asarray(edt))
    if np.all(np.isnan(d)):
        return math.nan
    if d[0] > 0:
        return '<%g' % 10 ** Ns[0]
    for i in range(len(d) - 1):
        if d[i] <= 0 < d[i + 1]:
            f = -d[i] / (d[i + 1] - d[i])
            return '%.2g' % 10 ** (Ns[i] + f * (Ns[i + 1] - Ns[i]))
    return '>%g' % 10 ** Ns[-1]


def plot(res, C):
    rows, T, M = load(res)
    for r in rows:   # k-d tree build times
        if r['task'] == 'kdtree' and r['status'] == 'ok':
            T[('kdtree_build', 256, int(r['N']), int(r['K']))] = \
                float(r['build_s'])
    L, I = C['schedule']['levels'], C['schedule']['iters']
    Ns = C['N']
    edts = ['edt_dense', 'edt_sparse']
    pts = ['kdtree', 'chamfer', 'cpd']
    out = []
    for kind in ('iter', 'total'):
        fig, axes = plt.subplots(len(C['K']), len(C['V']),
                                 figsize=(4 * len(C['V']), 3.5 * len(C['K'])),
                                 squeeze=False)
        for a, K in enumerate(C['K']):
            for b, V in enumerate(C['V']):
                ax = axes[a, b]
                curves = {}
                for task in edts + pts:
                    vals = [per_iter(T, task, V, N, K) if kind == 'iter'
                            else total(T, task, V, N, K, L, I) for N in Ns]
                    t = np.array([v for v, _ in vals])
                    e = np.array([x for _, x in vals])
                    curves[task] = t
                    l, = ax.loglog(Ns, np.where(e, np.nan, t), 'o-',
                                   label=task)
                    ax.loglog(Ns, t, '--', color=l.get_color(), alpha=.6)
                for et in edts:
                    for pt in pts:
                        out.append(dict(kind=kind, V=V, K=K, edt=et,
                                        point=pt, crossover_N=crossover(
                                            Ns, curves[et], curves[pt])))
                ax.set_title(f'V={V}^3, K={K}')
                ax.set_xlabel('N = M')
                ax.set_ylabel('s / iteration' if kind == 'iter'
                              else f's total ({L} lv x {I} it)')
                ax.grid(True, which='both', alpha=.3)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle('dashed = extrapolated (timeout or memory skip), '
                     '1 thread CPU')
        fig.tight_layout()
        fig.savefig(os.path.join(res, f'time_{kind}.png'), dpi=100)
        plt.close(fig)

    # memory
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for K in C['K']:
        vs = sorted({v for (t, v, n, k) in M if t == 'edt_dense' and k == K})
        axes[0].loglog([v ** 3 for v in vs],
                       [M[('edt_dense', v, 0, K)] for v in vs], 'o-',
                       label=f'edt_dense K={K}')
        vs = sorted({v for (t, v, n, k) in M if t == 'edt_pre' and k == K})
        axes[0].loglog([v ** 3 for v in vs],
                       [M[('edt_pre', v, 100000, K)] for v in vs], 's-',
                       label=f'edt_pre K={K}')
        for task in ['edt_sparse'] + pts:
            V = 512 if task == 'edt_sparse' else 256
            ns = sorted(n for (t, v, n, k) in M if t == task and k == K
                        and v == V)
            axes[1].loglog(ns, [M[(task, V, n, K)] for n in ns], 'o-',
                           label=f'{task} K={K}' + (' V=512'
                                                    if V == 512 else ''))
    axes[0].axhline(5000, color='k', ls=':', label='5 GB budget')
    axes[1].axhline(5000, color='k', ls=':')
    axes[0].set_xlabel('voxels V')
    axes[1].set_xlabel('N = M')
    for ax in axes:
        ax.set_ylabel('peak RSS (MB, incl. ~0.6 GB imports)')
        ax.legend(fontsize=7)
        ax.grid(True, which='both', alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(res, 'memory.png'), dpi=100)
    plt.close(fig)

    with open(os.path.join(res, 'crossover.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
