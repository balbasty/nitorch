"""Gauss-Newton on an exactly stationary affine problem (all-zero Hessian).

Found by the EDT experiments (experiments/edt/exp2_scale_bias): when every
static label voxel lies in the zero plateau of the moving distance map
(inside a thick moving structure, e.g. after the unmodulated one-sided
loss has shrunk the transform), the gradient and Gauss-Newton Hessian wrt
the affine parameters are exactly zero. `GaussNewton._add_marquardt` adds a
*relative* damping (`tiny * max|diag H|`), which is zero too, and
`linalg.lmdiv` raises `torch.linalg.LinAlgError` (singular matrix) instead
of returning a zero step (the point is stationary). Whether the case is
reached also depends on float summation order (thread count).
"""
import numpy as np
import pytest
import torch

REASON = ('GaussNewton.search_direction raises LinAlgError on an all-zero '
          'Hessian (relative Marquardt damping is zero) instead of '
          'returning a zero step at a stationary point')


@pytest.mark.xfail(strict=True, reason=REASON)
def test_gauss_newton_zero_hessian_gives_zero_step():
    from nitorch.tools.registration.optim.newton import GaussNewton
    step = GaussNewton().search_direction(torch.zeros(6),
                                          torch.zeros(6, 6))
    assert torch.isfinite(step).all() and (step == 0).all()


nib = pytest.importorskip('nibabel')


@pytest.mark.xfail(strict=True, reason=REASON)
@pytest.mark.parametrize('modulate', ['none', 'distance'])
def test_cli_edt_static_labels_inside_moving_structure(tmp_path, modulate):
    # the static segment lies inside a moving block: D = 0 (and grad D = 0)
    # at every static label, so the identity is a (global) minimum
    from nitorch.cli.registration.register.cli import _cli
    from nitorch import io
    fix = np.zeros([16] * 3, 'uint8')
    fix[6:10, 8, 8] = 1
    mov = np.zeros([16] * 3, 'uint8')
    mov[3:13, 3:13, 3:13] = 1
    paths = []
    for name, dat in (('fix', fix), ('mov', mov)):
        paths.append(str(tmp_path / f'{name}.nii.gz'))
        nib.save(nib.Nifti1Image(dat, np.eye(4)), paths[-1])
    out = str(tmp_path / 'aff.lta')
    _cli(['-v', '0', '@loss', 'edt',
          '@@fix', paths[0], '--modulate', modulate,
          '@@mov', paths[1], '--modulate', modulate,
          '@affine', 'rigid', '-o', out, '@pyramid', '-l', '0'])
    aff = io.transforms.map(out).fdata().squeeze()
    assert torch.allclose(aff, torch.eye(4, dtype=aff.dtype), atol=1e-6)
