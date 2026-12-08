"""`nitorch register @loss dice` when the masks do not overlap.

Found in EDT Exp 4 (experiments/edt/exp4_real, TopCoW capture range): with
a large initial misalignment (20-40 mm), the thin vessel masks have no
overlap, the Dice gradient and Hessian are zero, and the rigid Gauss-Newton
step raises `torch.linalg.solve: ... the input matrix is singular` instead
of returning the (unchanged) initial transform.
"""
import numpy as np
import pytest

nib = pytest.importorskip('nibabel')

from nitorch.cli.registration.register import cli as cli_mod  # noqa: E402


def tube(shape, centre):
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing='ij'),
                 -1).astype(float)
    r = g[..., :2] - np.array(centre[:2])
    return (np.linalg.norm(r, axis=-1) < 1.5).astype(np.float32)


@pytest.mark.xfail(strict=True, reason='dice: singular Gauss-Newton system '
                   'when the masks do not overlap (found in EDT Exp 4)')
def test_dice_no_overlap_does_not_raise(tmp_path):
    shape = (40, 40, 20)
    fix = tube(shape, (10, 10))
    mov = tube(shape, (30, 30))      # 28 voxels away: no overlap
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(fix, aff), str(tmp_path / 'fix.nii.gz'))
    nib.save(nib.Nifti1Image(mov, aff), str(tmp_path / 'mov.nii.gz'))
    cli_mod._cli(['-v', '0', '@loss', 'dice',
                  '@@fix', str(tmp_path / 'fix.nii.gz'), '-o', 'false',
                  '@@mov', str(tmp_path / 'mov.nii.gz'), '-o', 'false',
                  '@affine', 'rigid', '-o', 'false', '@pyramid', '-l', '0'])
