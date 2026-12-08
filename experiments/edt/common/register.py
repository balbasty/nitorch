"""In-process `nitorch register` driver with instrumentation.

`register(args)` runs the CLI in this process and returns the fitted
affine and nonlinear objects, so that any world point can be mapped with
the fitted transform (`map_points`, fixed -> moving world, the same
convention as `transforms.Transform`).

`Recorder` (a context manager) logs, for every non-line-search evaluation
of the objective, the pyramid level (shape of the static image of the
first image term), the step (affine/nonlin), the data term, the
regularisers, the EDT precision `lam` estimated in that evaluation (MAP,
per channel) and the wall time of each `do_vel` call (cost per nonlinear
iteration).

`edt_prior_dof(nu0)` (context manager) sets the prior degrees of freedom
of the automatic EDT precision, which the CLI does not expose
(`losses.mse.PRIOR_DOF`, bound as a default argument of `EDTLoss`).

`write_points` / `label_points` write point clouds for `@points`.
"""
import contextlib
import importlib
import io as _io
import time
import warnings
import numpy as np
import torch


def register(args, quiet=True):
    """Run `nitorch register ARGS` in process.

    Returns
    -------
    affine : AffineModel or None
    nonlin : NonLinModel or None
    seconds : float
    """
    from nitorch.cli.registration.register import cli as cli_mod
    captured = {}
    orig = cli_mod.run

    def spy(*a, **k):
        out = orig(*a, **k)
        captured['affine'], captured['nonlin'] = out
        return out

    cli_mod.run = spy
    buf = _io.StringIO()
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if quiet:
                with contextlib.redirect_stdout(buf):
                    cli_mod._cli([str(a) for a in args])
            else:
                cli_mod._cli([str(a) for a in args])
    finally:
        cli_mod.run = orig
    sec = time.perf_counter() - t0
    return captured.get('affine'), captured.get('nonlin'), sec


def map_points(affine, nonlin, pts):
    """Fixed world points (N, D) -> moving world, with the fitted
    transform (as `nitorch register` warps point clouds)."""
    from nitorch.tools.registration.pairwise_points import transform_points
    x = torch.as_tensor(np.asarray(pts, dtype=np.float64))
    with torch.no_grad():
        y = transform_points(x, affine, nonlin)
    return y.double().cpu().numpy()


def affine_matrix(affine):
    """Fitted affine (fixed -> moving world, 4x4 numpy), as written by
    the CLI (`exp`, squared if the position is symmetric)."""
    if affine is None:
        return np.eye(4)
    aff = affine.exp(cache_result=False, recompute=True)
    if affine.position[0].lower() == 's':
        aff = aff.matmul(aff)
    return aff.double().cpu().numpy()


class Recorder:
    """Log objective terms, EDT precisions and nonlin step times."""

    def __init__(self):
        self.rows = []
        self.vel_times = []
        self._terms = []
        self._patches = []

    def __enter__(self):
        from nitorch.tools.registration import pairwise_impl as P
        E = importlib.import_module('nitorch.tools.registration.losses.edt')
        rec = self
        orig_print = P.PairwiseRegisterStep.print
        orig_vel = P.PairwiseRegisterStep.do_vel
        orig_edt = E.edt

        def level_of(step):
            for loss in step.losses:
                fixed = getattr(loss, 'fixed', None)
                if fixed is not None and hasattr(fixed, 'shape'):
                    return tuple(int(s) for s in fixed.shape)
            return None

        def print_(self, step, ll, lla=None, llv=None, in_line_search=False,
                   param=None):
            llx = float(ll)
            out = orig_print(self, step, ll, lla, llv, in_line_search, param)
            if not in_line_search:
                rec.rows.append(dict(
                    level=str(level_of(self)), step=step, n_iter=self.n_iter,
                    llx=llx, llv=float(self.llv), lla=float(self.lla),
                    **_merge_terms(rec._terms)))
            rec._terms = []
            return out

        def do_vel(self, vel, grad=False, hess=False, in_line_search=False):
            t0 = time.perf_counter()
            out = orig_vel(self, vel, grad, hess, in_line_search)
            if grad and not in_line_search:
                rec.vel_times.append(dict(level=str(level_of(self)),
                                          sec=time.perf_counter() - t0))
            return out

        def edt(moving, fixed, *a, **k):
            out = orig_edt(moving, fixed, *a, **k)
            try:
                rec._terms.append(_edt_stats(moving, fixed, k))
            except Exception:       # instrumentation must not break runs
                pass
            return out

        P.PairwiseRegisterStep.print = print_
        P.PairwiseRegisterStep.do_vel = do_vel
        E.edt = edt
        self._patches = [(P.PairwiseRegisterStep, 'print', orig_print),
                         (P.PairwiseRegisterStep, 'do_vel', orig_vel),
                         (E, 'edt', orig_edt)]
        return self

    def __exit__(self, *exc):
        for obj, name, orig in self._patches:
            setattr(obj, name, orig)
        self._patches = []

    def last_per_level(self, step=None):
        """Last logged row of each level (in order of appearance)."""
        out = {}
        for r in self.rows:
            if step is None or r['step'] == step:
                out[r['level']] = r
        return list(out.values())


def _edt_stats(moving, fixed, k):
    """Precision `lam` (MAP if estimated, as in `losses.edt`), mean
    squared distance `msd` and misfit term `fit` (NLL without the
    normalising constants and log-prior: `lam msd / 2`, or
    `(nu+1)/2 mean log(1 + lam d^2 / nu)`) of one EDT evaluation,
    averaged over channels (weighted by their number of labels)."""
    from nitorch.tools.registration.losses.mse import map_precision, PRIOR_DOF
    nu = float(k.get('nu') or 0)
    nu0 = k.get('prior_dof', PRIOR_DOF) or 0
    s0 = k.get('prior_variance', 1)
    dim = k.get('dim') or (fixed.dim() - 1)
    sp = list(range(-dim, 0))
    with torch.no_grad():
        lab = fixed.clamp(0, 1)
        if k.get('mask') is not None:
            lab = lab * k['mask'].to(lab)
        d2 = moving.square()
        labd2 = lab * d2
        nvox = lab.sum(sp, keepdim=True)
        lam = k.get('lam', 1)
        if lam is None:
            lam = map_precision(labd2.sum(sp, keepdim=True), nvox, 1, nu0, s0)
            if nu:
                for _ in range(256):
                    prev = lam
                    w = (nu + 1) / (nu + lam * d2)
                    lam = map_precision((labd2 * w).sum(sp, keepdim=True),
                                        nvox, 1, nu0, s0)
                    if (lam / prev).log().abs().max() < 1e-6:
                        break
        lam = torch.as_tensor(lam, dtype=d2.dtype).reshape(-1)
        lam = lam.reshape([-1] + [1] * dim)
        if nu:
            fit = 0.5 * (nu + 1) * (lab * (lam * d2 / nu).log1p()).sum(sp)
        else:
            fit = 0.5 * (lab * lam * d2).sum(sp)
        n = nvox.reshape(-1).clamp_min(1e-3)
        lam = lam.reshape(-1).expand_as(n)
        msd = labd2.sum(sp).reshape(-1) / n
        fit = fit.reshape(-1)
        w = n / n.sum()
        return dict(lam=float((lam * w).sum()), msd=float((msd * w).sum()),
                    fit=float(fit.sum() / n.sum()), nlab=float(n.sum()))


def _merge_terms(terms):
    """Average the stats of the EDT terms of one evaluation (forward and
    backward, for a symmetric loss)."""
    if not terms:
        return dict(lam=None, msd=None, fit=None)
    keys = ('lam', 'msd', 'fit')
    return {key: float(np.mean([t[key] for t in terms])) for key in keys}


@contextlib.contextmanager
def edt_prior_dof(nu0):
    """Prior degrees of freedom of the automatic EDT precision."""
    E = importlib.import_module('nitorch.tools.registration.losses.edt')
    orig = E.EDTLoss.__init__
    defaults = orig.__defaults__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.prior_dof = nu0

    E.EDTLoss.__init__ = init
    try:
        yield
    finally:
        E.EDTLoss.__init__ = orig
        assert orig.__defaults__ == defaults


@contextlib.contextmanager
def distance_eps(eps):
    """Monkeypatch `modulation.DISTANCE_EPS` (read at run time)."""
    from nitorch.tools.registration import modulation as M
    orig = M.DISTANCE_EPS
    M.DISTANCE_EPS = eps
    try:
        yield
    finally:
        M.DISTANCE_EPS = orig


def write_points(path, xyz, labels=None):
    """CSV point cloud (x,y,z[,label]) for `@points`."""
    xyz = np.asarray(xyz, dtype=np.float64)
    with open(path, 'w') as f:
        f.write('x,y,z' + (',label' if labels is not None else '') + '\n')
        if labels is None:
            np.savetxt(f, xyz, delimiter=',', fmt='%.5f')
        else:
            arr = np.concatenate([xyz, np.asarray(labels)[:, None]], 1)
            np.savetxt(f, arr, delimiter=',',
                       fmt=['%.5f', '%.5f', '%.5f', '%d'])


def label_points(lab, grid):
    """World coordinates (mm) of the voxel centres of a binary label."""
    ijk = np.argwhere(np.asarray(lab) > 0)
    return (ijk - grid.offset) * grid.vx


def save_nii(path, dat, grid, dtype=np.uint8):
    import nibabel as nib
    nib.save(nib.Nifti1Image(np.asarray(dat).astype(dtype), grid.affine()),
             path)
    return path
