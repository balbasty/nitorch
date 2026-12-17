"""Tests for the speed-ups in `nitorch.core.optim.cg`.

The speed-ups are: skip the unused work of the last iteration, fuse the
direction update into one op, and use `torch.dot` for the inner products
on mps. `cg_reference` below is a verbatim copy of `cg` and `_dot` as they
were before these changes. On cpu the new `cg` must give bitwise the same
result as `cg_reference`. On mps the result must be close to it.
"""
import pytest
import torch
from nitorch.core import optim
from nitorch.core.optim import cg, get_gain
from nitorch.spatial import _metal_cg


MPS = pytest.mark.skipif(not torch.backends.mps.is_available(),
                         reason='needs the mps device')


def make_spd_matrix(n, seed):
    """Return a well-conditioned symmetric positive-definite (n, n) float64 matrix."""
    generator = torch.Generator().manual_seed(seed)
    m = torch.randn(n, n, generator=generator, dtype=torch.float64)
    return m @ m.T / n + torch.eye(n, dtype=torch.float64)


def make_problem(n, rhs_columns, seed, dtype, device):
    """Return (matrix, rhs, diagonal) for one SPD system.

    `rhs_columns` is None for a vector right-hand side of shape (n,), or the
    number of columns k for a shape (n, k) right-hand side.
    """
    generator = torch.Generator().manual_seed(seed + 1)
    matrix = make_spd_matrix(n, seed).to(dtype=dtype, device=device)
    shape = (n,) if rhs_columns is None else (n, rhs_columns)
    rhs = torch.randn(shape, generator=generator, dtype=torch.float64)
    rhs = rhs.to(dtype=dtype, device=device)
    diagonal = 1 + torch.rand(n, generator=generator, dtype=torch.float64)
    diagonal = diagonal.to(dtype=dtype, device=device)
    return matrix, rhs, diagonal


def make_operator(matrix):
    """Return the callable A(v) = matrix @ v, for v of shape (n,) or (n, k)."""
    def operator(vector):
        return matrix @ vector
    return operator


def make_diagonal_precond(diagonal):
    """Return a preconditioner that scales the rows of its input by `diagonal`."""
    def precond(vector):
        return vector * diagonal.reshape((-1,) + (1,) * (vector.dim() - 1))
    return precond


# ---- Reference: verbatim copy of cg and _dot from HEAD, before the speed-ups ----
@torch.jit.script
def _dot(x, y):
    return (x*y).sum()


def cg_reference(A, b, x=None, precond=None, max_iter=None, tolerance=1e-5,
       verbose=False, inplace=True, stop='diff'):
    """ Solve A*x = b by the conjugate gradient method.

        The method of conjugate gradients solves linear systems of
        the form A*x = b, where A is positive-definite.

    Parameters
    ----------
    A : tensor or callable
        Linear operator.
        If a function: should take a tensor with the same shape as `b` and
        return a tensor with the same shape as `b`.
    b : tensor
        Right hand side 'vector'.
    x : tensor, optional, default=0
        Initial guess.
    precond : callable, default=identity
        Preconditioner.
    max_iter : int, default=len(b)*10
        Maximum number of iteration.
    tolerance : float, default=1e-5
        Tolerance for early-stopping.
    verbose : bool, default = False
        Write something at each iteration.
    inplace : bool, default=True
        Perform computations inplace (saves performance but overrides
        `x` and may break the computational graph).
    stop : {'max_gain', 'gain', 'diff'}, default='max_gain'
        Criterion for early stopping

    Returns
    -------
    x : tensor
        Solution of the linear system.

    Note
    ----
    In practice, if A is provided as a function, b and x do not need
    to be vector-shaped.

    Example
    -------
    ```python
    # Let's solve Ax = b using both regular inversion and CG
    import torch
    from nitorch.core.optim import cg
    from timeit import default_timer as timer
    # Simulate A and b
    N = 100
    A = torch.randn(N, N)
    b = torch.randn(N, 1)
    # Make A symmetric and pos. def.
    U, S, _ = torch.svd(A)
    A = U.matmul((S + S.max()).diag().matmul(U.t()))
    # Solve by inversion
    t0 = timer()
    x1 = lmdiv(A, b)
    print('A.inv*b | elapsed time: {:0.4f} seconds'.format(timer() - t0))
    # Solve by CG
    t0 = timer()
    x2 = cg(A,b,verbose=True)
    print('cg(A, b) | elapsed time: {:0.4f} seconds'.format(timer() - t0))
    # Inspect errors
    e1 = torch.sqrt(torch.sum((x1 - x2) ** 2))
    print(e1)
    e2 = torch.sqrt(torch.sum((b - A.matmul(x2)) ** 2))
    print(e2)
    ```

    """
    # Format arguments
    max_iter = max_iter or len(b) * 10
    if x is None:
        x = torch.zeros_like(b)
    elif not inplace:
        x = x.clone()

    # Create functor if A is a tensor
    if torch.is_tensor(A):
        A_tensor = A
        def A_function(x):
            return A_tensor.mm(x)
        A = A_function

    precond = precond or (lambda y: y)

    # Initialisation
    Ax = A(x)
    r = b - Ax                  # Residual: b - A*x
    z = precond(r)              # Preconditioned residual
    rz = _dot(r, z)              # Inner product of r and z
    p = z.clone()               # Initial conjugate directions p

    if tolerance or verbose:
        # Ax = Ax.sub_(b, alpha=2)  # Ax now stores `A(x) - 2*b`
        # obj0 = 0.5 * _dot(Ax, x)
        if verbose:
            space = str(len(str(max_iter + 1)))
            # s = '{:' + space + '} | a = {:12.6g}'
            # print(s.format(0, obj0))
        obj = x.new_zeros(max_iter+1)
        obj[0] = float('inf')

    # Run algorithm
    for n_iter in range(1, max_iter+1):
        # Find the step size of the conj. gradient descent
        Ap = A(p)
        pAp = _dot(p, Ap)
        alpha = pAp.clamp_min(1e-12).reciprocal_().mul_(rz)
        # Perform conj. gradient descent, obtaining updated X and R, using the
        # calculated P and alpha
        # (addcmul_ with the tensor alpha: add_(..., alpha=tensor) reads
        # alpha back to the host, which waits for all queued GPU work)
        x.addcmul_(p, alpha)
        r.addcmul_(Ap, alpha, value=-1)
        # Update preconditioned residual
        z = precond(r)
        # Finds the step size for updating P
        rz0 = rz
        rz = _dot(r, z)
        beta = rz / rz0.clamp_min_(1e-12)

        # Check convergence
        if tolerance or verbose:
            obj[n_iter] = alpha * (alpha * pAp + 2 * rz)
            gain = get_gain(obj[:n_iter + 1], monotonicity='<', type=stop)
            if verbose:
                s = '{:' + space + '} | a = {:12.6g} | gain = {:12.6g}'
                print(s.format(n_iter, obj[n_iter], gain / tolerance))
            if abs(gain) < tolerance:
                break

        # Calculate conjugate directions P (descent direction)
        p.mul_(beta).add_(z)

    return x




@pytest.mark.parametrize('n', [50, 300])
@pytest.mark.parametrize('rhs_columns', [None, 3])
@pytest.mark.parametrize('use_precond', [False, True])
@pytest.mark.parametrize('max_iter', [1, 2, 5])
def test_cpu_bitwise_equal_without_tolerance(n, rhs_columns, use_precond, max_iter):
    """On cpu, with tolerance=0, the result must be bitwise the old result."""
    matrix, rhs, diagonal = make_problem(n, rhs_columns, seed=n,
                                         dtype=torch.float32, device='cpu')
    operator = make_operator(matrix)
    precond = make_diagonal_precond(diagonal) if use_precond else None
    new = cg(operator, rhs, precond=precond, max_iter=max_iter,
             tolerance=0, verbose=False)
    old = cg_reference(operator, rhs, precond=precond, max_iter=max_iter,
                       tolerance=0, verbose=False)
    assert torch.equal(new, old)


@pytest.mark.parametrize('n', [50, 300])
@pytest.mark.parametrize('rhs_columns', [None, 3])
@pytest.mark.parametrize('use_precond', [False, True])
def test_cpu_bitwise_equal_with_early_stop(n, rhs_columns, use_precond):
    """On cpu, with tolerance>0 (the early-stop branch), the result must be bitwise the old result."""
    matrix, rhs, diagonal = make_problem(n, rhs_columns, seed=n,
                                         dtype=torch.float32, device='cpu')
    operator = make_operator(matrix)
    precond = make_diagonal_precond(diagonal) if use_precond else None
    new = cg(operator, rhs, precond=precond, max_iter=20, tolerance=1e-5)
    old = cg_reference(operator, rhs, precond=precond, max_iter=20,
                       tolerance=1e-5)
    assert torch.equal(new, old)


@MPS
@pytest.mark.parametrize('n', [50, 300])
@pytest.mark.parametrize('rhs_columns', [None, 3])
@pytest.mark.parametrize('use_precond', [False, True])
@pytest.mark.parametrize('max_iter', [1, 2, 5])
def test_mps_close_to_reference(n, rhs_columns, use_precond, max_iter):
    """On mps, the result must be close to the old result (float32)."""
    matrix, rhs, diagonal = make_problem(n, rhs_columns, seed=n,
                                         dtype=torch.float32, device='mps')
    operator = make_operator(matrix)
    precond = make_diagonal_precond(diagonal) if use_precond else None
    new = cg(operator, rhs, precond=precond, max_iter=max_iter, tolerance=0)
    old = cg_reference(operator, rhs, precond=precond, max_iter=max_iter,
                       tolerance=0)
    scale = old.abs().max().item()
    torch.testing.assert_close(new.cpu(), old.cpu(),
                               rtol=1e-6, atol=1e-6 * scale)


@MPS
def test_mps_solve_grid_fmg_matches_reference(monkeypatch):
    """The full multigrid solver on mps, with cg swapped for the old code, gives the same field."""
    shape = (16, 19, 16)
    generator = torch.Generator().manual_seed(0)
    hessian = torch.empty(*shape, 6, device='mps')
    hessian[..., :3] = (torch.rand(*shape, 3, generator=generator) * 9 + 1).to('mps')
    hessian[..., 3:] = ((torch.rand(*shape, 3, generator=generator) - 0.5) * 0.2).to('mps')
    gradient = torch.randn(*shape, 3, generator=generator).to('mps')
    from nitorch.spatial import solve_grid_fmg

    new = solve_grid_fmg(hessian, gradient, absolute=1e-4, membrane=1e-3,
                         optim='cg', nb_cycles=2, nb_iter=2)
    assert new is not None

    calls = []

    def cg_old(*args, **kwargs):
        calls.append(1)
        return cg_reference(*args, **kwargs)

    monkeypatch.setattr(optim, 'cg', cg_old)
    # the fused cg of _metal_cg would bypass optim.cg
    monkeypatch.setattr(_metal_cg, 'ENABLED', False)
    old = solve_grid_fmg(hessian, gradient, absolute=1e-4, membrane=1e-3,
                         optim='cg', nb_cycles=2, nb_iter=2)
    assert old is not None
    assert len(calls) > 0, 'the solver did not call optim.cg'
    scale = old.abs().max().item()
    torch.testing.assert_close(new.cpu(), old.cpu(),
                               rtol=1e-4, atol=1e-5 * scale)


@pytest.mark.parametrize('max_iter', [1, 2, 5])
def test_last_iteration_skips_preconditioner(max_iter):
    """With tolerance=0 the last iteration does not call precond: max_iter calls in all (1 at start, 1 per iteration before the last)."""
    matrix, rhs, _ = make_problem(50, None, seed=50,
                                  dtype=torch.float32, device='cpu')
    calls = []

    def precond(vector):
        calls.append(1)
        return vector.clone()

    cg(make_operator(matrix), rhs, precond=precond, max_iter=max_iter,
       tolerance=0)
    assert len(calls) == max_iter


def test_tolerance_keeps_every_iteration():
    """With a tolerance set, no iteration is skipped: max_iter + 1 calls. Catches a skip that ignores tolerance."""
    matrix, rhs, _ = make_problem(50, None, seed=50,
                                  dtype=torch.float32, device='cpu')
    calls = []

    def precond(vector):
        calls.append(1)
        return vector.clone()

    cg(make_operator(matrix), rhs, precond=precond, max_iter=2,
       tolerance=1e-30)
    assert len(calls) == 3
