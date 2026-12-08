"""Compare the TorchScript (results/ts) and compiled C++ (results/c) runs.

Writes results/ts_vs_c_time.csv (per-measurement time, C/TS ratio) and
results/ts_vs_c_crossover.csv (crossover N for both backends).
"""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
key = ('task', 'V', 'N', 'K')


def rows(b, f):
    return list(csv.DictReader(open(os.path.join(R, b, f))))


ts = {tuple(r[k] for k in key): r for r in rows('ts', 'raw.csv')}
c = {tuple(r[k] for k in key): r for r in rows('c', 'raw.csv')}
with open(os.path.join(R, 'ts_vs_c_time.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(list(key) + ['ts_status', 'c_status', 'ts_time_s', 'c_time_s',
                            'c_over_ts'])
    for k in ts:
        a, b = ts[k], c.get(k, {})
        ta, tb = a.get('time_s') or '', b.get('time_s') or ''
        ratio = f'{float(tb) / float(ta):.3f}' if ta and tb else ''
        w.writerow(list(k) + [a['status'], b.get('status', ''), ta, tb, ratio])
ck = ('kind', 'V', 'K', 'edt', 'point')
xc = {tuple(r[k] for k in ck): r['crossover_N'] for r in rows('c', 'crossover.csv')}
with open(os.path.join(R, 'ts_vs_c_crossover.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(list(ck) + ['ts_crossover_N', 'c_crossover_N'])
    for r in rows('ts', 'crossover.csv'):
        k = tuple(r[x] for x in ck)
        w.writerow(list(k) + [r['crossover_N'], xc.get(k, '')])
