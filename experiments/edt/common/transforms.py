"""Known transformations, in world (mm) coordinates.

Convention (as in `nitorch register`): `psi` maps *fixed* coordinates to
*moving* coordinates, and the moving image warped to fixed space is
`m(psi(x))`. The structures of the warped image are the preimage
`psi^{-1}(S_moving)`.

`Transform` is `psi(x) = A (x + u(x))` with `A` affine (`lin`, `trl`) and
`u` an optional smooth displacement (sum of Gaussian bumps). Its affine
Jacobian (what `nitorch register`'s modulation uses) is `lin`; the full
Jacobian is `lin (I + grad u)`.
"""
import math
import numpy as np


def rotation(dim, angles_deg):
    """Rotation matrix: one angle in 2D, three (xyz Euler) in 3D."""
    a = np.radians(np.atleast_1d(angles_deg).astype(float))
    if dim == 2:
        c, s = math.cos(a[0]), math.sin(a[0])
        return np.array([[c, -s], [s, c]])
    R = np.eye(3)
    for k, t in enumerate(a[:3]):
        c, s = math.cos(t), math.sin(t)
        i, j = [(1, 2), (0, 2), (0, 1)][k]
        Rk = np.eye(3)
        Rk[i, i] = Rk[j, j] = c
        Rk[i, j], Rk[j, i] = -s, s
        R = Rk @ R
    return R


def random_rotation(dim, max_deg, rng):
    n = 1 if dim == 2 else 3
    return rotation(dim, rng.uniform(-max_deg, max_deg, n))


class GaussianBumps:
    """Smooth displacement `u(x) = sum_k a_k exp(-|x - c_k|^2 / (2 w^2))`,
    rescaled so that `max |u|` over a set of probe points is `magnitude`.
    """

    def __init__(self, dim, magnitude, width=10., n=12, extent=24.,
                 seed=0, probe=None):
        rng = np.random.default_rng(seed)
        self.centres = rng.uniform(-extent, extent, (n, dim))
        self.amp = rng.normal(size=(n, dim))
        self.width = width
        if probe is None:
            probe = rng.uniform(-extent, extent, (20000, dim))
        m = np.linalg.norm(self._raw(probe), axis=-1).max()
        self.amp *= magnitude / max(m, 1e-12)
        self.magnitude = magnitude

    def _raw(self, x):
        d2 = ((x[..., None, :] - self.centres) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * self.width ** 2))
        return w @ self.amp

    def __call__(self, x):
        return self._raw(x)

    def jacobian(self, x):
        """(..., dim, dim): du_i/dx_j"""
        diff = x[..., None, :] - self.centres            # (..., n, dim)
        w = np.exp(-(diff ** 2).sum(-1) / (2 * self.width ** 2))
        # du_i/dx_j = sum_k a_ki w_k (-(x_j - c_kj) / width^2)
        return -np.einsum('...k,ki,...kj->...ij', w, self.amp,
                          diff) / self.width ** 2


class Transform:
    """`psi(x) = lin @ (x + u(x)) + trl` (fixed -> moving, mm)."""

    def __init__(self, lin, trl=None, field=None, name=''):
        self.lin = np.asarray(lin, dtype=float)
        dim = self.lin.shape[0]
        self.trl = np.zeros(dim) if trl is None else np.asarray(trl, float)
        self.field = field
        self.name = name

    @property
    def dim(self):
        return self.lin.shape[0]

    def matrix(self):
        """Affine part as a (dim+1, dim+1) matrix."""
        a = np.eye(self.dim + 1)
        a[:-1, :-1], a[:-1, -1] = self.lin, self.trl
        return a

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if self.field is not None:
            x = x + self.field(x)
        return x @ self.lin.T + self.trl

    def jacobian(self, x):
        """Full Jacobian (..., dim, dim)."""
        if self.field is None:
            return np.broadcast_to(self.lin, (*x.shape[:-1], *self.lin.shape))
        return self.lin @ (np.eye(self.dim) + self.field.jacobian(x))

    def inverse(self, y, n_iter=50):
        """Preimage `psi^{-1}(y)` (fixed-point iterations for `u`)."""
        y = np.asarray(y, dtype=float)
        z = (y - self.trl) @ np.linalg.inv(self.lin).T
        if self.field is None:
            return z
        x = z.copy()
        for _ in range(n_iter):
            x = z - self.field(x)
        return x


def similarity(dim, s, rng, max_rot=20., max_trl=2.):
    R = random_rotation(dim, max_rot, rng)
    t = rng.uniform(-max_trl, max_trl, dim)
    return Transform(s * R, t, name=f'similarity s={s:g}')


def rigid(dim, rng, max_rot=20., max_trl=2.):
    T = similarity(dim, 1., rng, max_rot, max_trl)
    T.name = 'rigid'
    return T


def anisotropic(dim, ratio, rng, max_rot=20., max_trl=2.):
    """Singular values with max/min = `ratio` and unit geometric mean
    (3D: sqrt(r), 1, 1/sqrt(r); 2D: sqrt(r), 1/sqrt(r)), between two
    random rotations."""
    sv = ([math.sqrt(ratio), 1, 1 / math.sqrt(ratio)] if dim == 3 else
          [math.sqrt(ratio), 1 / math.sqrt(ratio)])
    R1 = random_rotation(dim, max_rot, rng)
    R2 = random_rotation(dim, max_rot, rng)
    t = rng.uniform(-max_trl, max_trl, dim)
    return Transform(R1 @ np.diag(sv) @ R2, t, name=f'anisotropic r={ratio:g}')


def shear(dim, k, rng, max_rot=20., max_trl=2.):
    """Shear `x0 += k x1` (and `x1 += k x2` in 3D), then a rotation."""
    S = np.eye(dim)
    S[0, 1] = k
    if dim == 3:
        S[1, 2] = k
    R = random_rotation(dim, max_rot, rng)
    t = rng.uniform(-max_trl, max_trl, dim)
    return Transform(R @ S, t, name=f'shear k={k:g}')


def base_affine(dim, rng):
    """A generic affine (scale 1.1, anisotropy 1.5, shear 0.15)."""
    sv = ([1.1 * math.sqrt(1.5), 1.1, 1.1 / math.sqrt(1.5)] if dim == 3
          else [1.1 * 1.5 ** 0.5, 1.1 / 1.5 ** 0.5])
    S = np.eye(dim)
    S[0, 1] = 0.15
    R1 = random_rotation(dim, 20., rng)
    R2 = random_rotation(dim, 20., rng)
    return R1 @ np.diag(sv) @ R2 @ S, rng.uniform(-2, 2, dim)


def affine_nonlinear(dim, magnitude, rng, width=10., extent=24., seed=0):
    lin, t = base_affine(dim, rng)
    field = (GaussianBumps(dim, magnitude, width, extent=extent, seed=seed)
             if magnitude > 0 else None)
    return Transform(lin, t, field, name=f'affine+nonlin {magnitude:g}mm')
