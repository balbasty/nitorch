"""Exp 7 analysis: tuning table, main table, paired stats, plots.

    python analyze.py      (or: python run.py analyze)
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f'{HERE}/results'
OUT = '/home/user/data/exp7'
EXP4 = f'{HERE}/../exp4_real/results'
REF = 'edt_c|frozen'
ORDER = ['edt_c|frozen', 'edt_c|aff', 'edt_c|exact',
         'edt|frozen', 'edt|aff', 'edt|exact', 'edt_sym|frozen',
         'cham_skel|none', 'cpd|none']


def load(pattern):
    fs = sorted(glob.glob(f'{RES}/{pattern}'))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df = df.drop_duplicates('key', keep='last')
    df['case'] = df['case'].astype(str).str.zfill(3)
    df['m'] = df['method'] + '|' + df['mode'].astype(str)
    return df


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.
    for k, i in enumerate(order):
        run = max(run, min(1., (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def paired(df, metric, ref=REF, methods=None):
    piv = df.pivot_table(index='case', columns='m', values=metric)
    rows = []
    for m in methods or ORDER:
        if m == ref or m not in piv or ref not in piv:
            continue
        sub = piv[[ref, m]].dropna()
        d = (sub[m] - sub[ref]).values
        if len(d) < 2:
            continue
        try:
            pw = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.
        except ValueError:
            pw = 1.
        pt = stats.ttest_rel(sub[m], sub[ref]).pvalue if np.any(d != 0) else 1.
        rows.append(dict(metric=metric, ref=ref, method=m, n=len(d),
                         mean_diff=d.mean(), median_diff=np.median(d),
                         n_neg=int((d < 0).sum()), p_wilcoxon=pw,
                         p_ttest=pt))
    out = pd.DataFrame(rows)
    if len(out):
        out['p_wilcoxon_holm'] = holm(out['p_wilcoxon'])
        out['p_ttest_holm'] = holm(out['p_ttest'])
    return out


def tune():
    df = load('tune_*of*.csv')
    if not len(df):
        return
    cols = ['tre_mean', 'tre_median', 'tre_p95', 'negj_lab', 'detj_min',
            'negj_roi', 'aff_scale', 'sec', 'it_aff', 'it_vel', 'n_eval']
    g = df.groupby(['vx', 'reg'])[cols].mean().reset_index()
    g['n'] = df.groupby(['vx', 'reg']).size().values
    g.to_csv(f'{RES}/summary_tune.csv', index=False, float_format='%.4g')
    print('## tuning (mean over tuning cases)')
    print(g.to_string(index=False, float_format=lambda x: f'{x:.3g}'))


def kp_local_det(cid, k=40):
    """Reference local volume change from the CorrField keypoints: det of
    the affine fitted to the k nearest keypoint pairs of each keypoint,
    median over the keypoints within 2 mm of a fixed vessel voxel."""
    import nibabel as nib
    from scipy.spatial import cKDTree
    d = f'/home/user/data/lung_prep/{cid}'
    kf, km = np.load(f'{d}/kp_fix.npy'), np.load(f'{d}/kp_mov.npy')
    img = nib.load(f'{d}/fix_ves.nii.gz')
    ijk = np.argwhere(np.asarray(img.dataobj) > 0.5)
    lab = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
    near = cKDTree(lab).query(kf)[0] <= 2
    _, nn = cKDTree(kf).query(kf, k)
    X = np.concatenate([kf[nn], np.ones(nn.shape + (1,))], -1)
    dets = []
    for i in range(len(kf)):
        M, *_ = np.linalg.lstsq(X[i], km[nn[i]], rcond=None)
        dets.append(np.linalg.det(M[:3]))
    dets = np.asarray(dets)
    X = np.concatenate([kf, np.ones((len(kf), 1))], 1)
    M, *_ = np.linalg.lstsq(X, km, rcond=None)
    return dict(case=cid, kp_det_global=np.linalg.det(M[:3]),
                kp_det_local_med_ves=np.median(dets[near]),
                kp_det_local_med_all=np.median(dets))


def exp4_affine():
    fs = glob.glob(f'{EXP4}/lung_affine_*of*.csv')
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs])
    df['case'] = df['case'].astype(str).str.zfill(3)
    return df


def main_table():
    df = load('main_*of*.csv')
    if not len(df):
        return
    ok = df[df.error.isna() | (df.error == '')]
    # per-case TRE summaries, then summarised over cases
    cols = dict(tre_mean=('median', 'mean'), tre_median=('mean',),
                tre_p95=('mean',), negj_lab=('mean', 'max'),
                detj_min=('min',), detj_med=('median',), negj_roi=('max',),
                aff_scale=('median',), sec=('mean',), sec_per_it=('mean',),
                n_eval=('mean',), it_aff=('mean',), it_vel=('mean',))
    rows = []
    for m in ORDER:
        s = ok[ok.m == m]
        if not len(s):
            continue
        r = dict(method=m, n=len(s), cases=','.join(sorted(s.case)),
                 n_fail=int((df.m == m).sum() - len(s)))
        for c, hows in cols.items():
            for how in hows:
                r[f'{c}_{how}'] = getattr(s[c], how)()
        rows.append(r)
    # Exp 4 affine-only reference (no re-run): all 10 cases, and the cases
    # of the edt_c|frozen runs here
    e4 = exp4_affine()
    sub = set(ok[ok.m == REF].case)
    for m in ['edt', 'edt_sym', 'edt_c', 'cham_skel', 'cpd']:
        for tag, s in (('all', e4[e4.method == m] if len(e4) else []),
                       ('same', e4[(e4.method == m) & e4.case.isin(sub)]
                        if len(e4) else [])):
            if tag == 'same' and len(s) == (e4.method == m).sum():
                continue
            if len(s):
                rows.append(dict(method=f'{m} [Exp4 affine, {tag}]',
                                 n=len(s), cases=','.join(sorted(s.case)),
                                 tre_mean_median=s.tre_mean.median(),
                                 tre_mean_mean=s.tre_mean.mean(),
                                 tre_median_mean=s.tre_median.mean(),
                                 tre_p95_mean=s.tre_p95.mean(),
                                 aff_scale_median=(s.det.abs() ** (1 / 3)).median(),
                                 sec_mean=s.sec.mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{RES}/summary_main.csv', index=False, float_format='%.4g')
    print('## main')
    print(tab.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    # vs the default (edt_c, local frozen), all methods; and, within the
    # quadratic family, vs edt|frozen (Holm within each metric x ref)
    mets = ('tre_mean', 'tre_median', 'tre_p95', 'detj_med', 'negj_lab',
            'aff_scale', 'sec')
    st = pd.concat([paired(ok, m) for m in mets] +
                   [paired(ok, m, 'edt|frozen', ['edt|aff', 'edt|exact',
                                                 'edt_sym|frozen'])
                    for m in mets], ignore_index=True)
    st.to_csv(f'{RES}/stats_main.csv', index=False, float_format='%.4g')
    print('## paired vs', REF)
    print(st.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    # per-case pivots (mean TRE; median det J at the label voxels, with
    # the CorrField reference)
    piv = ok.pivot_table(index='case', columns='m', values='tre_mean')
    piv = piv[[m for m in ORDER if m in piv]]
    if len(e4):
        piv['edt_c [Exp4 affine]'] = e4[e4.method == 'edt_c'].set_index(
            'case').tre_mean
    piv.to_csv(f'{RES}/per_case_tre_mean.csv', float_format='%.3f')
    print('## per-case mean TRE')
    print(piv.to_string(float_format=lambda x: f'{x:.2f}'))
    pj = ok.pivot_table(index='case', columns='m', values='detj_med')
    pj = pj[[m for m in ORDER if m in pj]]
    ref = f'{RES}/kp_reference_det.csv'
    if os.path.exists(ref):
        r = pd.read_csv(ref, dtype={'case': str}).set_index('case')
        pj['CorrField_local_ves'] = r.kp_det_local_med_ves
        pj['CorrField_global'] = r.kp_det_global
    pj.to_csv(f'{RES}/per_case_detj_med.csv', float_format='%.3f')
    print('## per-case median det J at the label voxels')
    print(pj.to_string(float_format=lambda x: f'{x:.3f}'))
    plots(ok, e4)


def plots(ok, e4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ms = [m for m in ORDER if m in set(ok.m)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    data = [ok[ok.m == m].tre_mean.values for m in ms]
    labels = list(ms)
    if len(e4):
        data.append(e4[e4.method == 'edt_c'].tre_mean.values)
        labels.append('edt_c [Exp4 affine]')
    ax.boxplot(data, showmeans=True)
    piv = ok.pivot_table(index='case', columns='m', values='tre_mean')
    for cid, r in piv.iterrows():
        ax.plot(range(1, len(ms) + 1), [r.get(m, np.nan) for m in ms],
                color='0.7', lw=0.6, zorder=0)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('mean TRE per case (mm)')
    ax.set_title('Lung250M-4B, affine + SVF (CorrField keypoints)')
    fig.tight_layout()
    fig.savefig(f'{RES}/tre_per_method.png', dpi=120)
    plt.close(fig)

    # det J at the fixed label voxels, pooled over cases, per mode
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, base in zip(axs, ('edt_c', 'edt')):
        for mode, col in (('aff', 'C3'), ('frozen', 'C0'), ('exact', 'C2')):
            vals = []
            for f in glob.glob(f'{OUT}/detj/*_{base}_{mode}_v*.npy'):
                cid = os.path.basename(f).split('_')[0]
                if cid in set(ok.case):
                    vals.append(np.load(f))
            if not vals:
                continue
            v = np.concatenate(vals)
            ax.hist(np.clip(v, -0.5, 3), bins=140, range=(-0.5, 3),
                    histtype='step', color=col, density=True,
                    label=f'{mode} (≤0: {100 * (v <= 0).mean():.2f}%)')
        ax.axvline(0, color='k', lw=0.5)
        ax.set_title(f'{base}: det J at fixed label voxels')
        ax.set_xlabel('det J (clipped to [-0.5, 3])')
        ax.set_yscale('log')
        ax.legend()
    fig.tight_layout()
    fig.savefig(f'{RES}/detj_hist.png', dpi=120)
    plt.close(fig)


def reference_det(cases):
    ref = pd.DataFrame([kp_local_det(c) for c in sorted(cases)])
    ref.to_csv(f'{RES}/kp_reference_det.csv', index=False,
               float_format='%.4g')
    print('## CorrField reference det J')
    print(ref.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    return ref


def main():
    pd.set_option('display.width', 250)
    import json
    sp = json.load(open('/home/user/data/lung_prep/split.json'))
    reference_det(sp['tune'] + sp['test'])
    tune()
    main_table()


if __name__ == '__main__':
    main()
