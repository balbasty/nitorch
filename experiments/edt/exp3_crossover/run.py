"""Exp 3: compute / memory crossover, EDT loss vs point-cloud losses (CPU).

Usage:
    NI_COMPILED_BACKEND=TS python run.py        # full grid -> results/ts/raw.csv
    NI_COMPILED_BACKEND=C  python run.py        # full grid -> results/c/raw.csv
    NI_COMPILED_BACKEND=C  python run.py plot   # results/c/*.png + crossover.csv

The nitorch grid backend (TorchScript "TS" or compiled C++ "C") is read
from NI_COMPILED_BACKEND (default TS); every worker checks that this backend
was actually loaded. Set EXP3_NOTE to describe machine load in machine.json.
    python run.py worker '<json>'   # one measurement (internal)

Each measurement runs in its own subprocess (clean peak RSS via
resource.getrusage(RUSAGE_SELF).ru_maxrss), pinned to ONE thread.
"""
import os
os.environ.setdefault('NI_COMPILED_BACKEND', 'TS')
BACKEND = os.environ['NI_COMPILED_BACKEND'].upper()
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, resource, subprocess, platform, csv
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results', BACKEND.lower())
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

CONFIG = dict(
    seed=1234,
    V=[128, 256, 512],                  # side of the cubic field of view
    N=[1000, 10000, 100000, 1000000],   # N = M points per side
    K=[1, 4],
    reps=3,                             # median of reps
    call_cap_s=60.,                     # cap on one call
    mem_budget_gb=5.,
    schedule=dict(levels=3, iters=20),  # pyramid: V, V/2, V/4 per side
    lam=1.,                             # fixed precision (no inner EM)
    cpd_sigma=2., cpd_w=0.1,            # fixed CPD params (no inner EM)
    edt_pre_npoints=100000,             # points rasterised for the EDT
)


# ----------------------------------------------------------------------
#   synthetic data: points sampled on a random branching tree of curves
# ----------------------------------------------------------------------
def make_tree(V, n, seed, nbranch=8):
    import numpy as np
    rng = np.random.default_rng(seed)
    segs = []
    for b in range(nbranch):
        if b == 0:
            p = np.full(3, V / 2.)
        else:
            p = segs[rng.integers(len(segs))][rng.integers(64)]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        pts = [p]
        for _ in range(63):
            d = d + 0.3 * rng.normal(size=3)
            d /= np.linalg.norm(d)
            pts.append(np.clip(pts[-1] + d * V / 128., 2, V - 3))
        segs.append(np.stack(pts))
    segs = np.stack(segs)                        # (B, 64, 3)
    bi = rng.integers(nbranch, size=n)
    t = rng.uniform(0, 63, size=n)
    i0 = np.floor(t).astype(int)
    f = (t - i0)[:, None]
    i1 = np.minimum(i0 + 1, 63)
    x = (1 - f) * segs[bi, i0] + f * segs[bi, i1]
    x += rng.normal(scale=0.5, size=x.shape)
    return np.clip(x, 0, V - 1).astype('float32')


def make_pair(V, n, K, seed):
    """Fixed and moving: independent samples of the same tree, shifted."""
    import numpy as np
    y = make_tree(V, n, seed)
    x = make_tree(V, n, seed + 0)
    rng = np.random.default_rng(seed + 1)
    x = (x[rng.permutation(n)] + rng.normal(scale=0.5, size=x.shape)
         + 1.).clip(0, V - 1).astype('float32')
    lab_y = rng.integers(K, size=n)
    lab_x = rng.integers(K, size=n)
    lab_y[:K] = np.arange(K)
    lab_x[:K] = np.arange(K)
    return x, y, lab_x, lab_y


# ----------------------------------------------------------------------
#   memory estimates (bytes), used to skip configurations
# ----------------------------------------------------------------------
def est_mem(task, V, N, K):
    v = V ** 3 * 4
    if task == 'edt_pre':      # label + dist + bool bg + ~2 float temps
        return K * v * 4.5
    if task == 'edt_dense':    # grid 3, dist K, warped K, grad 3K, lab K,
        return v * (12 + 8 * K)  # g,h 2K, G 3, H 6 (simultaneous peak)
    if task == 'edt_sparse':
        return K * v + 64 * N
    if task in ('chamfer', 'cpd'):
        return 64 * N + 1024 * N * 4 * 2
    if task == 'kdtree':
        return 200 * N
    return 0


# ----------------------------------------------------------------------
#   worker
# ----------------------------------------------------------------------
def worker(cfg):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from nitorch._C.grid import COMPILED_BACKEND
    if COMPILED_BACKEND != BACKEND:
        raise RuntimeError(f'requested backend {BACKEND}, '
                           f'loaded {COMPILED_BACKEND}')
    from nitorch import spatial
    from nitorch.tools.registration.losses.edt import distance_map, edt
    from nitorch.tools.registration.losses.points import chamfer, gmm
    torch.manual_seed(CONFIG['seed'])
    task, V, N, K = cfg['task'], cfg['V'], cfg['N'], cfg['K']
    lam = CONFIG['lam']
    cap = CONFIG['call_cap_s']
    npts = N if N else 1000
    x, y, lx, ly = make_pair(V, npts, K, CONFIG['seed'])
    X, Y = torch.from_numpy(x), torch.from_numpy(y)
    LX, LY = torch.from_numpy(lx), torch.from_numpy(ly)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    extra = {}

    if task == 'edt_pre':
        lab = torch.zeros(K, V, V, V)
        idx = Y.round().long().clamp(0, V - 1)
        lab[LY, idx[:, 0], idx[:, 1], idx[:, 2]] = 1

        def step():
            return distance_map(lab, dim=3)
    elif task == 'edt_dense':
        # the timing does not depend on the values: random distances
        dist = torch.rand(1, K, V, V, V) * 10
        lab = (torch.rand(1, K, V, V, V) < 0.01).float()
        grid = spatial.identity_grid([V] * 3) + 0.5 * torch.randn(3)
        grid = grid[None]

        def step():
            w = spatial.grid_pull(dist, grid, bound='dct2', extrapolate=True)
            gw = spatial.grid_grad(dist, grid, bound='dct2', extrapolate=True)
            ll, g, h = edt(w, lab, dim=3, lam=lam)
            del w
            G = (g[..., None] * gw).sum(1)               # (1,V,V,V,3)
            H = (h[..., None] * gw.square()).sum(1)      # diagonal
            H2 = (h[..., None] * gw[..., [0, 0, 1]]      # off-diagonal
                  * gw[..., [1, 2, 2]]).sum(1)
            return ll, G, H, H2
    elif task == 'edt_sparse':
        dist = torch.rand(1, K, V, V, V) * 10
        pts = [X[LX == k] for k in range(K)]

        def step():
            ll = 0
            Gs, Hs = [], []
            for k in range(K):
                p = pts[k][None, :, None, None, :]       # (1,n,1,1,3)
                d = spatial.grid_pull(dist[:, k:k+1], p, bound='dct2',
                                      extrapolate=True)
                gd = spatial.grid_grad(dist[:, k:k+1], p, bound='dct2',
                                       extrapolate=True)
                d = d.reshape(-1)
                gd = gd.reshape(-1, 3)
                ll = ll + 0.5 * lam * d.square().sum() / N
                Gs.append((lam / N) * d[:, None] * gd)
                Hs.append((lam / N) * gd[:, :, None] * gd[:, None, :])
            return ll, Gs, Hs
    elif task == 'chamfer':
        lab_args = dict(labels=LX, fixed_labels=LY) if K > 1 else {}

        def step():
            return chamfer(X[None], Y[None], lam=lam, grad=True, hess=True,
                           **lab_args)
    elif task == 'cpd':
        lab_args = dict(labels=LX, fixed_labels=LY) if K > 1 else {}

        def step():
            return gmm(X[None], Y[None], sigma=CONFIG['cpd_sigma'],
                       w=CONFIG['cpd_w'], grad=True, hess=True, **lab_args)
    elif task == 'kdtree':
        from scipy.spatial import cKDTree
        t0 = time.perf_counter()
        trees = [cKDTree(y[ly == k]) for k in range(K)]
        extra['build_s'] = time.perf_counter() - t0
        ys = [y[ly == k] for k in range(K)]
        xs = [x[lx == k] for k in range(K)]

        def step():
            ll = 0
            G = []
            for k in range(K):
                d, i = trees[k].query(xs[k], workers=1)
                r = xs[k] - ys[k][i]
                ll += 0.5 * lam * (d ** 2).sum() / N
                G.append(lam / N * r)                    # H = lam/N * I
            return ll, G
    else:
        raise ValueError(task)

    times = []
    for _ in range(CONFIG['reps']):
        t0 = time.perf_counter()
        out = step()
        times.append(time.perf_counter() - t0)
        del out
        if times[-1] > cap / 2:      # too slow to repeat within the cap
            break
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res = dict(cfg, time_s=float(np.median(times)), nrep=len(times),
               peak_rss_mb=rss1 / 1024, setup_rss_mb=rss0 / 1024, **extra)
    print('RESULT ' + json.dumps(res), flush=True)


def run_one(cfg):
    est = est_mem(cfg['task'], cfg['V'], cfg['N'], cfg['K'])
    base = dict(cfg, est_mem_gb=round(est / 1e9, 2))
    if est > CONFIG['mem_budget_gb'] * 1e9:
        return dict(base, status='skipped (memory)')
    cap = CONFIG['call_cap_s']
    try:
        p = subprocess.run([sys.executable, __file__, 'worker',
                            json.dumps(cfg)], capture_output=True, text=True,
                           timeout=cap + 60)   # +60 s for data/setup
    except subprocess.TimeoutExpired:
        return dict(base, status='timeout')
    for line in p.stdout.splitlines():
        if line.startswith('RESULT '):
            r = json.loads(line[7:])
            st = 'ok' if r['time_s'] <= cap else 'over cap'
            r.update(base)
            r['status'] = st
            return r
    err = p.stderr.strip().splitlines()
    return dict(base, status='error: ' + (err[-1] if err else '?'))


def configs():
    C = CONFIG
    out = []
    for K in C['K']:
        for V in C['V']:
            out.append(dict(task='edt_pre', V=V, N=C['edt_pre_npoints'], K=K))
        for V in sorted({v // f for v in C['V'] for f in (1, 2, 4)}):
            out.append(dict(task='edt_dense', V=V, N=0, K=K))
        for V in C['V']:
            for N in C['N']:
                out.append(dict(task='edt_sparse', V=V, N=N, K=K))
        for task in ('kdtree', 'chamfer', 'cpd'):
            for N in C['N']:      # point losses do not depend on V
                out.append(dict(task=task, V=256, N=N, K=K))
    return out


def main():
    import torch
    import scipy
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    keys = ['task', 'V', 'N', 'K', 'status', 'time_s', 'nrep', 'build_s',
            'peak_rss_mb', 'setup_rss_mb', 'est_mem_gb']
    timed_out = set()
    with open(os.path.join(RES, 'raw.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore')
        w.writeheader()
        for cfg in configs():
            key = (cfg['task'], cfg['K'], cfg['V'])
            if key in timed_out:
                r = dict(cfg, status='timeout (not run: smaller N timed out)')
            else:
                r = run_one(cfg)
                if r['status'] in ('timeout', 'over cap'):
                    timed_out.add(key)
            print(json.dumps(r), flush=True)
            w.writerow(r)
            f.flush()
    info = dict(machine=platform.platform(), cpu=platform.processor(),
                ncpu=os.cpu_count(), threads=1, torch=torch.__version__,
                scipy=scipy.__version__, python=platform.python_version(),
                config=CONFIG, wall_s=time.time() - t0,
                backend=BACKEND,
                note=os.environ.get('EXP3_NOTE', ''))
    with open(os.path.join(RES, 'machine.json'), 'w') as f:
        json.dump(info, f, indent=1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(json.loads(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == 'plot':
        sys.path.insert(0, HERE)
        from plot import plot
        plot(RES, CONFIG)
    else:
        main()
