"""Exp 4: tables, statistics and plots from results/*.csv.

Statistics: per-case paired differences (method - reference), Wilcoxon
signed-rank, bootstrap 95% CI of the mean difference (10k resamples,
seed 0), Holm correction across the methods compared with a reference,
separately for each metric.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f'{HERE}/results'


def load(pattern):
    files = sorted(f for f in glob.glob(f'{RES}/{pattern}')
                   if not any(k in f for k in ('_stats', '_success', 'norecentre')))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates('key', keep='last')


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.)
    return adj


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def paired(df, metric, ref, methods, key='case'):
    piv = df.pivot_table(index=key, columns='method', values=metric)
    rows = []
    for m in methods:
        if m == ref or m not in piv or ref not in piv:
            continue
        sub = piv[[ref, m]].dropna()
        d = (sub[m] - sub[ref]).values
        if len(d) < 2:
            continue
        try:
            p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.
        except ValueError:
            p = 1.
        lo, hi = boot_ci(d)
        rows.append(dict(metric=metric, ref=ref, method=m, n=len(d),
                         mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p=p))
    out = pd.DataFrame(rows)
    if len(out):
        out['p_holm'] = holm(out['p'].values)
    return out


def fmt_table(df, cols, methods, fmt='{:.2f}'):
    lines = ['| method | ' + ' | '.join(cols) + ' |',
             '|---|' + '---|' * len(cols)]
    for m in methods:
        sub = df[df.method == m]
        if not len(sub):
            continue
        cells = []
        for c in cols:
            v = sub[c].astype(float)
            cells.append(fmt.format(v.median()) + ' (' + fmt.format(v.mean()) + ')')
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def boxplot(df, metric, methods, path, title, ylabel, log=False):
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(methods), 4))
    data = [df[df.method == m][metric].dropna().values for m in methods]
    ax.boxplot(data, showfliers=False)
    cases = sorted(df.case.unique())
    piv = df.pivot_table(index='case', columns='method', values=metric)
    for c in cases:     # per-case lines
        if c in piv.index:
            ax.plot(range(1, len(methods) + 1),
                    [piv.loc[c].get(m, np.nan) for m in methods],
                    color='0.6', lw=0.5, alpha=0.6, marker='.', ms=3)
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=40, ha='right')
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale('log')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def topcow_main(md):
    df = load('topcow_main*.csv')
    if df is None:
        return
    methods = [m for m in ['edt', 'edt_sym', 'edt_c', 'dice', 'mi', 'edt_mi',
                           'cham_vox', 'cham_skel', 'cpd'] if m in set(df.method)]
    cols = ['init_tre', 'tre_mean', 'tre_p95', 'cl_mean', 'cl_seg', 'cl_hd95',
            'hd95', 'cldice', 'recall_1mm', 'recall_2mm', 'sec']
    md.append(f'### TopCoW (a) MRA->CTA rigid, {df.case.nunique()} test cases\n')
    md.append('median (mean) per method; TRE on junction pseudo-landmarks (mm)\n')
    md.append(fmt_table(df, cols, methods))
    st = pd.concat([paired(df, m, 'edt', methods) for m in
                    ['tre_mean', 'cl_mean', 'cl_seg', 'hd95', 'cldice']])
    st.to_csv(f'{RES}/topcow_main_stats.csv', index=False)
    md.append('\nPaired vs `edt` (method - edt): mean diff [95% bootstrap CI], Holm p\n')
    md.append(stats_table(st))
    boxplot(df, 'tre_mean', methods, f'{RES}/topcow_main_tre.png',
            'TopCoW MRA->CTA rigid: pseudo-landmark TRE', 'mean TRE per case (mm)')
    boxplot(df, 'cl_mean', methods, f'{RES}/topcow_main_cl.png',
            'TopCoW MRA->CTA rigid: centreline distance', 'centreline mean distance (mm)')
    return df


def stats_table(st):
    lines = ['| metric | method | n | mean diff [CI] | p (Holm) |', '|---|---|---|---|---|']
    for _, r in st.iterrows():
        lines.append(f"| {r.metric} | {r.method} | {r.n} | {r.mean_diff:+.3f} "
                     f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_holm:.3g} |")
    return '\n'.join(lines)


def topcow_affine(md):
    df = load('topcow_affine*.csv')
    if df is None:
        return
    methods = [m for m in ['edt', 'edt_nomod', 'edt_sym', 'edt_c', 'dice', 'mi',
                           'edt_mi', 'cham_vox', 'cham_skel', 'cpd']
               if m in set(df.method)]
    df = df.copy()
    df['scale'] = df['det'] ** (1 / 3)
    df['aniso'] = df['sv_max'] / df['sv_min']
    md.append(f'\n### TopCoW (a) affine (true transform rigid), {df.case.nunique()} cases\n')
    md.append(fmt_table(df, ['tre_mean', 'cl_mean', 'scale', 'sv_min', 'sv_max', 'aniso'],
                        methods, '{:.3f}'))


def topcow_capture(md, main):
    df = load('topcow_capture*.csv')
    if df is None:
        return
    methods = [m for m in ['edt', 'edt_sym', 'edt_c', 'dice', 'mi', 'edt_mi',
                           'cham_vox', 'cham_skel', 'cpd'] if m in set(df.method)]
    df = df.copy()
    df['succ_tre'] = df['tre_mean'] < 2
    # consistency with the unperturbed result of the same method
    if main is not None:
        from run import Case
        ref = {(r.case, r.method): np.array(json.loads(r.A))
               for r in main.itertuples()}
        cases = {}
        cons = []
        for r in df.itertuples():
            k = (str(r.case).zfill(3), r.method)
            kk = (r.case, r.method)
            R = ref.get(kk, ref.get(k))
            if R is None:
                cons.append(np.nan)
                continue
            c = str(r.case).zfill(3)
            if c not in cases:
                cases[c] = Case(c)
            cons.append(cases[c].rms_diff(np.array(json.loads(r.A)), R))
        df['rms_to_ref'] = cons
        df['succ_cons'] = df['rms_to_ref'] < 1
    lv = sorted(df.level.unique())
    labels = [f'{int(df[df.level == l].trans_mm.iloc[0])}mm/'
              f'{df[df.level == l].rot_deg.iloc[0]:g}deg' for l in lv]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, ttl in zip(axes, ['succ_tre', 'succ_cons'],
                            ['TRE < 2 mm', 'within 1 mm RMS of unperturbed result']):
        if col not in df:
            continue
        for m in methods:
            s = df[df.method == m].groupby('level')[col].mean()
            ax.plot(range(len(lv)), [s.get(l, np.nan) for l in lv], marker='o',
                    label=m, ls='--' if m in ('cham_vox', 'cham_skel', 'cpd') else '-')
        ax.set_xticks(range(len(lv)))
        ax.set_xticklabels(labels)
        ax.set_title(f'success: {ttl}')
        ax.set_xlabel('initial perturbation (translation / rotation)')
    axes[0].set_ylabel('success rate')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{RES}/topcow_capture.png', dpi=120)
    plt.close(fig)
    md.append(f'\n### TopCoW capture range ({df.case.nunique()} cases x '
              f'{df.draw.nunique()} draws per level)\n')
    md.append('success rate TRE<2mm / consistency<1mm per level\n')
    lines = ['| method | ' + ' | '.join(labels) + ' |', '|---|' + '---|' * len(lv)]
    for m in methods:
        cells = []
        for l in lv:
            s = df[(df.method == m) & (df.level == l)]
            c2 = s['succ_cons'].mean() if 'succ_cons' in s else np.nan
            cells.append(f"{s['succ_tre'].mean():.2f} / {c2:.2f}")
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    md.append('\n'.join(lines))
    df.to_csv(f'{RES}/topcow_capture_success.csv', index=False)


def topcow_stress(md, task, xcol, xlabel):
    df = load(f'topcow_{task}*.csv')
    if df is None:
        return
    methods = [m for m in ['edt', 'edt_sym', 'edt_c', 'dice', 'edt_mi',
                           'cham_vox', 'cham_skel', 'cpd'] if m in set(df.method)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ['tre_mean', 'cl_mean']):
        for m in methods:
            s = df[df.method == m].groupby(xcol)[metric].median()
            ax.plot(s.index, s.values, marker='o', label=m,
                    ls='--' if m in ('cham_vox', 'cham_skel', 'cpd') else '-')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f'median {metric} (mm)')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{RES}/topcow_{task}.png', dpi=120)
    plt.close(fig)
    md.append(f'\n### TopCoW {task} ({df.case.nunique()} cases): median TRE (mm) by {xlabel}\n')
    xs = sorted(df[xcol].unique())
    lines = ['| method | ' + ' | '.join(f'{x:g}' for x in xs) + ' |',
             '|---|' + '---|' * len(xs)]
    for m in methods:
        s = df[df.method == m].groupby(xcol)['tre_mean'].median()
        lines.append(f'| {m} | ' + ' | '.join(f'{s.get(x, np.nan):.2f}' for x in xs) + ' |')
    md.append('\n'.join(lines))


def lung(md, task='main', label='affine + SVF (8 mm lattice)'):
    df = load(f'lung_{task}*.csv')
    if df is None:
        return
    methods = [m for m in ['edt', 'edt_sym', 'edt_c', 'dice', 'cham_vox',
                           'cham_skel', 'cpd'] if m in set(df.method)]
    md.append(f'\n### Lung250M-4B {label}, {df.case.nunique()} cases '
              f'(TRE on CorrField keypoints)\n')
    md.append(fmt_table(df, ['init_tre', 'tre_mean', 'tre_ves', 'tre_p95', 'cl_mean',
                             'recall_2mm', 'pct_negJ', 'sdlogj', 'sec'], methods))
    st = pd.concat([paired(df, m, 'edt', methods) for m in ['tre_mean', 'tre_ves', 'cl_mean']])
    st.to_csv(f'{RES}/lung_{task}_stats.csv', index=False)
    md.append('\nPaired vs `edt`\n')
    md.append(stats_table(st))
    boxplot(df, 'tre_mean', methods, f'{RES}/lung_{task}_tre.png',
            f'Lung250M-4B: keypoint TRE ({label})', 'mean TRE per case (mm)')
    boxplot(df, 'cl_mean', methods, f'{RES}/lung_{task}_cl.png',
            f'Lung250M-4B: centreline distance ({label})', 'centreline mean distance (mm)')


if __name__ == '__main__':
    import sys
    sys.path.insert(0, HERE)
    md = []
    main = topcow_main(md)
    topcow_affine(md)
    topcow_capture(md, main)
    topcow_stress(md, 'branch', 'frac', 'fraction of branches removed (target)')
    topcow_stress(md, 'noise', 'level', 'noise level')
    lung(md, 'affine', 'affine only')
    lung(md, 'main')
    with open(f'{RES}/tables.md', 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
