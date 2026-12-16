"""Step-size memory of the strong Wolfe line search.

Each search starts from the step size accepted by the previous one
(times a factor slightly below 1, within [2**-16, 2**16]), so that a
search direction that is consistently too short or too long (e.g., a
poorly scaled Gauss-Newton Hessian) is corrected once rather than at
every iteration. The memory is cleared by `reset_state` (each pyramid
level).
"""
import torch
from nitorch.tools.registration.optim.newton import GaussNewton
from nitorch.tools.registration.optim.base import OptimIterator
from nitorch.tools.registration.optim.wolfe import (
    StrongWolfeLineSearch, STEP_BOUNDS)
from nitorch.tools.registration.pairwise_makeobj import (
    make_affine_optim, make_nonlin_optim, STEP_MEMORY)

dt = torch.double


def _quadratic(scale, trials):
    """f(x) = 1/2 x'Ax, with a Hessian `scale` times too large"""
    A = torch.as_tensor([[2., .5], [.5, 1.]], dtype=dt)

    def closure(x, grad=False, hess=False, in_line_search=False):
        if in_line_search:
            trials.append(x.clone())
        f = 0.5 * x @ A @ x
        out = [f]
        if grad:
            out.append(A @ x)
        if hess:
            out.append(scale * A)
        return tuple(out) if len(out) > 1 else f
    return closure


def _gn(store_value, max_iter):
    gn = GaussNewton(lr=1, marquardt=False)
    gn.search = StrongWolfeLineSearch(store_value=store_value)
    gn.iter = OptimIterator(max_iter=max_iter, tol=0, disp_tol=0)
    return gn


def test_memory_learns_hessian_scale():
    # The Gauss-Newton step is 100x too short. Without memory, every
    # search starts from 1 and stops as soon as the (loose, c2=0.9)
    # curvature condition holds, i.e., ~10x. With memory, the searches
    # start where the previous one stopped and reach the right scale.
    starts = [torch.as_tensor(x, dtype=dt) for x in
              ([1., -2.], [.3, .7], [-1., .4], [.8, .8], [-.5, -1.])]

    def run(store_value):
        gn = _gn(store_value, max_iter=1)
        lrs, ntrials, gains = [], [], []
        for x in starts:
            trials = []
            f = _quadratic(100., trials)
            f0 = float(f(x))
            out = gn.iter(x.clone(), f)
            x1 = out[0] if isinstance(out, (list, tuple)) else out
            gains.append(float(f(x1)) / f0)
            lrs.append(gn.search.wolfe.lr)
            ntrials.append(len(trials))
        return lrs, ntrials, gains

    lrs, ntrials, gains = run(0.9)
    assert lrs[0] < lrs[1] < lrs[-1] * 1.5 and lrs[-1] > 30, lrs
    _, ntrials0, gains0 = run(False)
    # later steps decrease the loss more than without memory
    assert sum(gains[2:]) < sum(gains0[2:]), (gains, gains0)
    assert sum(ntrials[2:]) <= sum(ntrials0[2:]), (ntrials, ntrials0)


def test_no_memory_restarts_from_one():
    trials = []
    gn = _gn(False, max_iter=2)
    gn.iter(torch.as_tensor([1., -2.], dtype=dt), _quadratic(100., trials))
    assert gn.search.wolfe.lr == 1


def test_memory_is_bounded_and_kept_on_failure():
    ls = StrongWolfeLineSearch(store_value=0.9)
    ls._store(1e9)
    assert ls.wolfe.lr == STEP_BOUNDS[1]
    ls._store(1e-9)
    assert ls.wolfe.lr == STEP_BOUNDS[0]
    ls._store(4.)
    assert ls.wolfe.lr == 0.9 * 4
    ls._store(0.)                     # failed search: keep the memory
    assert ls.wolfe.lr == 0.9 * 4
    ls = StrongWolfeLineSearch(store_value=True)
    ls._store(4.)
    assert ls.wolfe.lr == 4.


def test_reset_state_clears_memory():
    # optimizers reset their line search (e.g., at each pyramid level),
    # and a line search does not reset its optimizer back (no recursion)
    gn = _gn(0.9, max_iter=1)
    gn.search._store(50.)
    gn.reset_state()
    assert gn.search.wolfe.lr == 1
    gn.search._store(50.)
    gn.iter.reset_state()             # through the iterator wrapper
    assert gn.search.wolfe.lr == 1
    gn.search.reset_state()           # the line search alone


def test_factories_enable_memory():
    optim = make_affine_optim('gn')
    assert optim.search.store_value == STEP_MEMORY == 0.9
    optim = make_affine_optim('gn', step_memory=0)
    assert optim.search.store_value is False
    optim = make_affine_optim('gn', step_memory=0.5)
    assert optim.search.store_value == 0.5
    optim = make_nonlin_optim('gd')
    assert optim.search.store_value == STEP_MEMORY
    optim = make_affine_optim('gn', line_search=3)     # backtracking: untouched
    assert not isinstance(optim.search, StrongWolfeLineSearch)


def test_register_parse_step_memory():
    from nitorch.cli.registration.register.parser import parser
    images = ['@loss', 'mse', '@@fix', 'f.nii', '@@mov', 'm.nii']
    opt = parser.parse(images + ['@affine', 'rigid', '@@optim', 'gn', '-k', '0.5'])
    assert opt.affine.optim.step_memory == 0.5
    opt = parser.parse(images + ['@affine', 'rigid'])
    assert opt.affine.optim.step_memory is None        # factory default
