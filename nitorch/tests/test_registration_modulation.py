"""Jacobian modulation of warped images (`registration.modulation`)

- the derivatives of the modulated image wrt affine parameters match
  autograd (on a linear image, whose curvature -- neglected by
  Gauss-Newton -- is zero)
- the distance modulation makes `edt` invariant to the scaling that
  shrinks or expands structures without counterpart
"""
import numpy as np
import pytest
import torch

from nitorch.tools.registration import modulation as M

dt = torch.double


def affine_problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (5, 4, 3)
    # voxel-to-world matrices (anisotropic, oblique)
    mov = torch.eye(4, dtype=dt)
    mov[:3, :3] = torch.tensor([[1.2, 0.1, 0], [0, 0.9, 0.2], [0.1, 0, 1.5]],
                               dtype=dt)
    fix = torch.eye(4, dtype=dt)
    fix[:3, :3] = torch.diag(torch.tensor([0.8, 1.1, 1.3], dtype=dt))
    # voxel-to-voxel affine and its derivatives (one per entry)
    aff = torch.eye(4, dtype=dt)
    aff[:3, :] += 0.1 * torch.randn([3, 4], dtype=dt, generator=g)
    basis = torch.zeros([12, 4, 4], dtype=dt)
    basis[:, :3, :].view(12, 12)[range(12), range(12)] = 1
    # linear moving image (two channels), in world units
    w = torch.randn([2, 3], dtype=dt, generator=g)
    fixed = torch.randn([2, *shape], dtype=dt, generator=g)
    return shape, mov, fix, aff, basis, w, fixed


def identity(shape):
    return torch.stack(torch.meshgrid(
        *[torch.arange(s, dtype=dt) for s in shape], indexing='ij'), -1)


@pytest.mark.parametrize('kind', ['density', 'distance'])
def test_affine_derivatives_match_autograd(kind):
    shape, mov, fix, aff, basis, w, fixed = affine_problem()
    x = identity(shape)

    def modulated(aff):
        psi = x @ aff[:3, :3].T + aff[:3, 3]
        world = psi @ mov[:3, :3].T + mov[:3, 3]
        m = torch.einsum('ci,...i->c...', w, world)
        jw = mov[:3, :3] @ aff[:3, :3] @ fix[:3, :3].inverse()
        if kind == 'density':
            c = jw.det().abs()
        else:  # constant gradient w (world): c = |J^{-1} w| / |w|
            nw = w.square().sum(-1) + M.DISTANCE_EPS
            nq = (w @ jw.inverse().T).square().sum(-1) + M.DISTANCE_EPS
            c = (nq / nw).sqrt()[:, None, None, None]
        return m, c, psi

    # autograd
    theta = torch.zeros(12, dtype=dt, requires_grad=True)
    m, c, _ = modulated(aff + torch.einsum('k,kij->ij', theta, basis))
    ll = 0.5 * (m * c - fixed).square().sum()
    ga, = torch.autograd.grad(ll, theta, create_graph=True)
    jac = torch.autograd.functional.jacobian(
        lambda t: (lambda m, c, _: (m * c).flatten())(
            *modulated(aff + torch.einsum('k,kij->ij', t, basis))),
        torch.zeros(12, dtype=dt))
    ha = jac.T @ jac   # Gauss-Newton

    # modulation module
    with torch.no_grad():
        m, _, psi = modulated(aff)
        mugrad = (mov[:3, :3].T @ w.T).T           # voxel gradient
        mugrad = mugrad[:, None, None, None, :].expand([2, *shape, 3])
        mod = M.Modulation([kind] * 2, aff[:3, :3], mov, fix, mugrad)
        cm = mod.factor(m.shape)
        dc = mod.dfactor(basis[:, :3, :3], m.shape)
        g, h = M.affine_derivatives(m * cm - fixed, torch.ones_like(m),
                                    m, cm, dc, [(mugrad, basis, x)],
                                    chunk=7)
    assert torch.allclose(cm, c.expand_as(cm))
    assert torch.allclose(g, ga)
    assert torch.allclose(h, ha)


def test_kinds_per_channel():
    assert M.kinds_per_channel(None, 2) is None
    assert M.kinds_per_channel('none', 2) is None
    assert M.kinds_per_channel('density', 2) == ['density'] * 2
    assert M.kinds_per_channel(['none', 'distance'], 2) == ['none', 'distance']
    with pytest.raises(ValueError):
        M.kinds_per_channel(['density'] * 3, 2)
    with pytest.raises(ValueError):
        M.kinds_per_channel('foo', 1)


nib = pytest.importorskip('nibabel')


def branches(shape, shift=0, extra=False):
    """Straight vessels (uint8 labels), translated by
    `(shift, -shift/2, shift/2)` voxels; `extra` adds a short branch
    that the other image does not have."""
    lab = np.zeros(shape, 'uint8')
    lab[8, 6:-6, 12] = 1
    lab[6:-6, 18, 18] = 1
    lab[22, 10, 6:-6] = 1
    lab[12:20, 26, 6] = 1
    if extra:
        lab[26, 20:30, 26] = 1
    return np.roll(lab, (shift, -(shift // 2), shift // 2), (0, 1, 2))


@pytest.mark.parametrize('side', ['fix', 'mov'])
def test_edt_affine_with_unmatched_branch(tmp_path, side):
    # without modulation, the scale of the affine changes the units of
    # the distances, and the unmatched branch biases the scale
    from nitorch.cli.registration.register.cli import _cli
    from nitorch import io

    def write(path, dat):
        nib.save(nib.Nifti1Image(dat, np.eye(4)), str(path))
        return str(path)

    fix = write(tmp_path / 'fix.nii.gz', branches([32] * 3, extra=side == 'fix'))
    mov = write(tmp_path / 'mov.nii.gz', branches([32] * 3, 2, extra=side == 'mov'))
    out = str(tmp_path / 'aff.lta')
    # (mirrored boundaries -- dct2 -- create copies of the structures
    # out of the field of view, which the modulation exploits)
    _cli(['-v', '0', '@loss', 'edt', '-s',
          '@@fix', fix, '-b', 'replicate', '@@mov', mov, '-b', 'replicate',
          '@affine', 'affine', '-o', out, '@pyramid', '-l', '0'])
    aff = io.transforms.map(out).fdata().squeeze()
    assert abs(float(aff[:3, :3].det()) - 1) < 0.01, aff
    ref = torch.as_tensor([2., -1., 1.], dtype=aff.dtype)
    assert torch.allclose(aff[:3, -1], ref, atol=0.1), aff
