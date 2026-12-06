from nitorch import spatial
from nitorch.core import py, utils

from . import optim as optm
from .losses import make_loss

BND = 'dct2'


def _deform_1d(img, disp, grad=False):
    img = utils.movedim(img, 0, -2)
    disp = disp.unsqueeze(-1)
    disp = spatial.add_identity_grid(disp)
    wrp = spatial.grid_pull(img, disp, bound=BND, extrapolate=True)
    wrp = utils.movedim(wrp, -2, 0)
    if not grad:
        return wrp, None
    grd = spatial.grid_grad(img, disp, bound=BND, extrapolate=True)
    grd = utils.movedim(grd.squeeze(-1), -2, 0)
    return wrp, grd


def _diff_1d(disp):
    return spatial.diff1d(disp, dim=-1, bound=BND, side='c')


def _div_1d(disp):
    return spatial.div1d(disp, dim=-1, bound=BND, side='c')


def _exp_1d(vel, model='smalldef'):
    if model == 'svf':
        phi, jac = spatial.exp1d_forward(vel, bound=BND, jacobian=True)
        iphi, ijac = spatial.exp1d_forward(-vel, bound=BND, jacobian=True)
    else:
        phi, iphi = vel, -vel
        jac = _diff_1d(vel)
        ijac = 1 - jac
        jac += 1
    return phi, iphi, jac, ijac


def _absdiv_1d(x):
    """`|D|^T x`, with `D` the central finite difference (`_diff_1d`).

    `|D|` is `D` with its weights replaced by their absolute values, so
    that `|D|^T x = (x[i-1] + x[i+1]) / 2` (with the same boundary
    condition as `D`). Written with forward and backward differences:
    `x + (diff_f(x) - diff_b(x)) / 2`.
    """
    xf = spatial.diff1d(x, dim=-1, bound=BND, side='f')
    xb = spatial.diff1d(x, dim=-1, bound=BND, side='b')
    return xf.sub_(xb).mul_(0.5).add_(x)


def _linearize(wrp, grd, jac, model, modulation):
    """Linearize a (modulated) warped image wrt the 1D transformation.

    A perturbation `dv` of the transformation changes the warped image
    `W` by `a * dv + b * D(dv)`, where `D` is the central finite
    difference (`_diff_1d`) and `b = 0` without modulation.

    * 'smalldef': additive perturbation of the displacement,
      `W(v) = w(x + v) * (1 + Dv)`, with `w` the image, so
      `a = w'(x + v) * J` and `b = w(x + v)`.
    * 'svf': right-composed perturbation, `phi <- phi o (x + dv)`
      (the convention of `exp1d_backward`, as in DARTEL), so that
      `W <- W(x + dv) * (1 + D(dv))`: `a = dW/dx` and `b = W`, where
      `dW/dx = w'(phi) * J^2 + w(phi) * DJ` (and `w'(phi) * J` without
      modulation, i.e., the "rotated" image gradient).

    Parameters
    ----------
    wrp : (C, *spatial) tensor
        Warped image (not modulated). Modulated in-place if `modulation`.
    grd : (C, *spatial) tensor or None
        Warped gradients (along the transformation direction).
    jac : (*spatial) tensor
        Jacobian of the transformation.

    Returns
    -------
    wrp : (C, *spatial) tensor
        Warped (modulated) image
    a : (C, *spatial) tensor or None
    b : (C, *spatial) tensor or None
    """
    if grd is None:
        if modulation:
            wrp = wrp.mul_(jac)
        return wrp, None, None
    if not modulation:
        a = grd.mul_(jac) if model == 'svf' else grd
        return wrp, a, None
    if model == 'svf':
        a = grd.mul_(jac.square())
        a.addcmul_(wrp, _diff_1d(jac))
        wrp = wrp.mul_(jac)
        b = wrp.clone()
    else:
        a = grd.mul_(jac)
        b = wrp.clone()
        wrp = wrp.mul_(jac)
    return wrp, a, b


def _chain(g, h, a, b):
    """Gradient and diagonal Hessian wrt the transformation.

    Pulls the gradient `g` and (diagonal) Hessian `h` of the loss wrt the
    warped image `W` back to the transformation, where
    `dW = M(dv) = a * dv + b * D(dv)` (see `_linearize`).

    The gradient is `M^T g = sum_c a * g + D^T(b * g)`.
    The Gauss-Newton Hessian `M^T H M` is not diagonal when `b != 0`:
    it is replaced by the diagonal majorizer `diag(|M|^T H |M| 1)`
    (Jacobi-type bound: `|M|^T H |M| 1 - M^T H M` is positive
    semi-definite), i.e.,
    `|a| * w + |D|^T(|b| * w)`, with `w = h * (|a| + |b|)`.
    Without modulation (`b = 0`), this is the usual `a^2 * h`.
    """
    gv = (g * a).sum(0)
    if b is not None:
        gv += _div_1d((g * b).sum(0))
    if h is None:
        return gv, None
    if b is None:
        return gv, (h * a.square()).sum(0)
    a, b = a.abs(), b.abs()
    w = h * (a + b)
    hv = (w * a).sum(0)
    hv += _absdiv_1d((w * b).sum(0))
    return gv, hv


class TopUpFlexiStep:
    """One step of TopUpFlexi

    Assumes:
    - `pos` and `neg` have a channel dimension
    - the distortion direction is the last dimension
    """

    def __init__(self, pos, neg, loss, reg, verbose=False, model='smalldef',
                 modulation=True, mask=None):
        self.pos = pos
        self.neg = neg
        self.mask = mask
        self.loss = loss
        self.reg = reg
        self.model = model
        self.modulation = modulation

        self.verbose = verbose
        self.n_iter = 0
        self.ll = float('inf')

    def __call__(self, vel, grad=False, hess=False, in_line_search=False):

        vel = vel[0]

        phi, iphi, jac, ijac = _exp_1d(vel, model=self.model)

        pos, grad_pos = _deform_1d(self.pos, phi, grad=grad)
        neg, grad_neg = _deform_1d(self.neg, iphi, grad=grad)
        del phi, iphi
        pos, apos, bpos = _linearize(pos, grad_pos, jac, self.model,
                                     self.modulation)
        neg, aneg, bneg = _linearize(neg, grad_neg, ijac, self.model,
                                     self.modulation)
        del grad_pos, grad_neg, jac, ijac

        g = ig = h = ih = None
        state = self.loss.get_state()
        if grad and hess:
            ll, g, h = self.loss.loss_grad_hess(pos, neg, mask=self.mask)
            ill, ig, ih = self.loss.loss_grad_hess(neg, pos, mask=self.mask)
        elif grad:
            ll, g = self.loss.loss_grad(pos, neg, mask=self.mask)
            ill, ig = self.loss.loss_grad(neg, pos, mask=self.mask)
        else:
            ll = self.loss.loss(pos, neg, mask=self.mask)
            ill = self.loss.loss(neg, pos, mask=self.mask)
        if in_line_search:
            self.loss.set_state(state)

        # Symmetric objective: ll = (L(pos, neg) + L(neg, pos)) / 2.
        # Each call only differentiates wrt its first argument; the
        # derivative wrt its second argument is taken from the other
        # call (exact if L is symmetric, e.g. mse), so that the gradient
        # of `ll` is `g - ig` (not `(g - ig) / 2`).
        ll += ill
        ll /= 2
        if grad:
            g, h = _chain(g, h, apos, bpos)
            ig, ih = _chain(ig, ih, aneg, bneg)
            del apos, bpos, aneg, bneg

            if self.model == 'svf':
                g, h = spatial.exp1d_backward(vel, g, h, bound=BND)
                ig, ih = spatial.exp1d_backward(-vel, ig, ih, bound=BND)

            # the negative image is warped by the inverse transformation
            g = g.sub_(ig)
            g = g[None]
            if hess:
                h = h.add_(ih)
                h = h[None]

        del ig, ih
        vel = vel[None]

        # add regularization term
        vgrad = self.reg(vel)
        llv = 0.5 * vel.flatten().dot(vgrad.flatten())
        if grad:
            g += vgrad
        del vgrad

        # print objective
        if self.verbose and (self.verbose > 1 or not in_line_search):
            ll_prev = self.ll
            if in_line_search:
                line = '(search) | '
            else:
                line = '(topup)  | '
            line += f'{self.n_iter:03d} | {ll.item():12.6g} + {llv.item():12.6g} = {ll.item() + llv.item():12.6g}'
            if not in_line_search:
                self.ll = ll.item() + llv.item()
                self.n_iter += 1
                gain = (ll_prev - self.ll)
                line += f' | {gain:12.6g}'
            print(line, end='\r')

        ll += llv
        out = [ll]
        if grad:
            out.append(g)
        if hess:
            out.append(h)
        return tuple(out) if len(out) > 1 else out[0]


def topup_apply(pos, neg, vel, dim=-1, model='smalldef', modulation=True):
    """Apply a topup correction

    Parameters
    ----------
    pos : ([C], *spatial) tensor
        Images with positive readout polarity
    neg : ([C], *spatial) tensor
        Images with negative readout polarity
    vel : (*spatial) tensor
        1D displacement or velocity field
    dim : int, default=-1
        Readout dimension
    model : {'smalldef', 'svf'}, default='smalldef'
        Deformation model

    Returns
    -------
    pos : ([C], *spatial) tensor
        Images with positive polarity, unwarped
    neg : ([C], *spatial) tensor
        Images with negative polarity, unwarped

    """
    ndim = vel.dim()
    dim = (dim - ndim) if dim >= 0 else dim

    no_batch_pos = pos.dim() == ndim
    if no_batch_pos:
        pos = pos[None]
    pos = utils.movedim(pos, dim, -1)
    no_batch_neg = neg.dim() == ndim
    if no_batch_neg:
        neg = neg[None]
    neg = utils.movedim(neg, dim, -1)
    vel = utils.movedim(vel, dim, -1)

    phi, iphi, jac, ijac = _exp_1d(vel, model=model)
    pos, _ = _deform_1d(pos, phi)
    neg, _ = _deform_1d(neg, iphi)
    if modulation:
        pos *= jac
        neg *= ijac
    del phi, iphi, jac, ijac

    pos = utils.movedim(pos, -1, dim)
    neg = utils.movedim(neg, -1, dim)
    if no_batch_pos:
        pos = pos[0]
    if no_batch_neg:
        neg = neg[0]

    return pos, neg


def topup_fit(pos, neg, dim=-1, loss='mse', lam=1, vx=1, ndim=3, mask=None,
              model='smalldef', penalty='bending', modulation=True,
              max_iter=50, tolerance=1e-4, verbose=True, vel=None):
    """TOPUP correction with flexible objective function

    Parameters
    ----------
    pos : ([C], *spatial) tensor
        Images with positive readout polarity
    neg : ([C], *spatial) tensor
        Images with negative readout polarity
    dim : int, default=-1
        Readout dimension
    loss : {'mse', 'mad', 'cc'} or RegistrationLoss, default='mse'
        Loss function
    lam : float, default=1
        Regularisation factor
    ndim : int, default=3
        Number of spatial dimensions
    model : {'smalldef', 'svf'}, default='smalldef'
        Deformation model
    penalty : {'membrane', 'bending'}, default='bending'
        Type of regularization
    modulation : bool, default=True
        Include Jacobian modulation
    verbose : bool, default=True
        Print progress
    vel : (*spatial) tensor, otpional
        Initial guess

    Returns
    -------
    vel : (*spatial) tensor
        1D displacement (if 'smalldef') or velocity (if 'svf') field

    """
    dim = (dim - ndim) if dim >= 0 else dim

    vx = utils.make_vector(vx, ndim, dtype=pos.dtype).tolist()
    vx = py.move_elem(vx, dim, -1)
    no_batch_pos = pos.dim() == ndim
    if no_batch_pos:
        pos = pos[None]
    pos = utils.movedim(pos, dim, -1)
    no_batch_neg = neg.dim() == ndim
    if no_batch_neg:
        neg = neg[None]
    neg = utils.movedim(neg, dim, -1)
    if mask is not None:
        mask = utils.movedim(mask, dim, -1)
    if isinstance(loss, str):
        loss = make_loss(loss)

    lam = lam / pos.shape[-ndim:].numel()

    def regulariser(v):
        return spatial.regulariser(v, dim=ndim, **{penalty: 1},
                                   factor=lam, voxel_size=vx, bound=BND)

    step = TopUpFlexiStep(pos, neg, loss, regulariser, verbose,
                          model=model, modulation=modulation, mask=mask)
    optim = optm.FieldCG(factor=lam, voxel_size=vx, **{penalty: 1},
                         bound=BND, max_iter=4, dim=ndim)
    optim.search = 'wolfe'
    optim.iter = optm.OptimIterator(max_iter=max_iter, tol=tolerance,
                                    stop='diff')

    if vel is None:
        vel = pos.new_zeros(pos.shape[-ndim:])
    else:
        vel = utils.movedim(vel, dim, -1)

    optim.iter(vel[None], step)
    if verbose:
        print('')

    vel = utils.movedim(vel, -1, dim)
    return vel
