"""Code paths that `--gpu` sends to the Apple GPU (mps) must not ask for float64.

The mps backend has no float64. Each test runs one such path on mps and
compares it with the same call on the CPU.
"""
import nibabel as nib
import numpy as np
import pytest
import torch

from nitorch import spatial
from nitorch.cli import cli
from nitorch.core import utils
from nitorch.tools.registration.losses.utils_gmm2 import make_features, m_step
from nitorch.tools.registration.pairwise_preproc import load_image

mps_backend = getattr(torch.backends, 'mps', None)
pytestmark = pytest.mark.skipif(
    mps_backend is None or not mps_backend.is_available(),
    reason='needs the Apple GPU (mps)')


@pytest.fixture
def uint8_labels(tmp_path):
    """A small 3D label image stored as uint8, labels 0..3."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=(12, 10, 8)).astype(np.uint8)
    path = tmp_path / 'labels_uint8.nii.gz'
    nib.save(nib.Nifti1Image(labels, np.eye(4)), str(path))
    return path, labels


def test_greens_on_mps_matches_cpu():
    """`register @nonlin shoot` builds this kernel on the device."""
    on_cpu = spatial.greens([8, 8, 8], lame=(0.05, 0.2), device='cpu')
    on_mps = spatial.greens([8, 8, 8], lame=(0.05, 0.2), device='mps')
    assert on_mps.device.type == 'mps'
    torch.testing.assert_close(on_mps.cpu(), on_cpu)


def test_gmm_m_step_on_mps_matches_cpu():
    """`register @loss gmm` and `lgmm` compute class statistics with this.

    20**3 voxels: one full chunk of 4096 voxels plus a remainder, so both
    sums inside `sum_outer` run.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.rand(20, 20, 20, 1, generator=g)
    y = torch.rand(20, 20, 20, 1, generator=g)
    z = torch.rand(20, 20, 20, 3, generator=g).softmax(-1)
    on_cpu = m_step(make_features(x, y, 3), z, 3)
    x, y, z = x.to('mps'), y.to('mps'), z.to('mps')
    # the caller decides host_accumulate; sum_outer can't probe its own
    # device (it's torch.jit.script'd, see device_supports_dtype's docstring)
    host_accumulate = not utils.device_supports_dtype(x.device, torch.double)
    on_mps = m_step(make_features(x, y, 3), z, 3, host_accumulate=host_accumulate)
    for stat_mps, stat_cpu in zip(on_mps, on_cpu):
        assert stat_mps.device.type == 'mps'
        assert stat_mps.dtype == torch.float32
        torch.testing.assert_close(stat_mps.cpu(), stat_cpu)


def test_load_image_uint8_labels_on_mps(uint8_labels):
    """`register ... -l` loads a label image stored as whole numbers."""
    path, labels = uint8_labels
    dat, _, _ = load_image(str(path), dim=3, device='mps', label=True)
    assert dat.device.type == 'mps'
    expected = np.stack([labels == k for k in (1, 2, 3)])
    np.testing.assert_array_equal(dat.cpu().numpy(), expected)


@pytest.mark.parametrize('chunk', [[], ['-vx', '2', '-k', '4']],
                         ids=['one-shot', 'chunked'])
def test_reslice_uint8_labels_gpu_matches_cpu(uint8_labels, tmp_path, chunk):
    """`reslice -i l -gpu` on a label image stored as whole numbers."""
    path, _ = uint8_labels
    outputs = {}
    for device in ('cpu', 'gpu'):
        out = tmp_path / f'out_{device}.nii.gz'
        assert cli(['reslice', str(path), '-i', 'l', *chunk,
                    '-o', str(out), f'-{device}']) in (None, 0)
        outputs[device] = np.asarray(nib.load(str(out)).dataobj)
    np.testing.assert_array_equal(outputs['gpu'], outputs['cpu'])


@pytest.fixture
def image_pair(tmp_path):
    """Two smooth 16**3 float32 images, the second shifted by one voxel."""
    grid = np.stack(np.meshgrid(*[np.arange(16)] * 3, indexing='ij'))
    fixed = np.exp(-((grid - 7.5) ** 2).sum(0) / 20).astype(np.float32)
    moving = np.roll(fixed, 1, axis=0)
    paths = []
    for name, image in (('fixed', fixed), ('moving', moving)):
        path = tmp_path / f'{name}.nii.gz'
        nib.save(nib.Nifti1Image(image, np.eye(4)), str(path))
        paths.append(str(path))
    return paths


@pytest.mark.parametrize('model', [
    ['@affine', 'rigid', '-2d'],
    # one integration step, one Gauss-Newton pass without multigrid: the
    # default solver takes over a minute on mps for this check
    ['@nonlin', 'svf', '-2d', '-s', '1',
     '@@optim', 'gn', '-n', '1', '-g', '0', '-j', '1'],
], ids=['affine-2d', 'nonlin-2d'])
def test_register_2d_model_on_gpu(image_pair, tmp_path, model):
    """`register --gpu ... -2d` builds an in-plane rotation of the reference
    affine, and uses it at every iteration."""
    fixed, moving = image_pair
    status = cli(['register', '--gpu', '-o', str(tmp_path),
                  '@loss', 'mse', '@@fix', fixed, '@@mov', moving,
                  *model, '@optim', '-n', '1', '@pyramid', '-l', '1'])
    assert status in (None, 0)


def test_register_uint8_labels_on_gpu(uint8_labels, tmp_path):
    """`register --gpu ... -l` with label files stored as whole numbers:
    loading them and writing both moved label images at the end."""
    path, labels = uint8_labels
    moving = tmp_path / 'moving_uint8.nii.gz'
    nib.save(nib.Nifti1Image(np.roll(labels, 1, axis=0), np.eye(4)), str(moving))
    status = cli(['register', '--gpu', '-o', str(tmp_path),
                  '@loss', 'dice', '@@fix', str(path), '-l',
                  '@@mov', str(moving), '-l', '@affine', 'rigid',
                  '@optim', '-n', '1', '@pyramid', '-l', '1'])
    assert status in (None, 0)
    for name in ('labels_uint8.moved.nii.gz', 'moving_uint8.moved.nii.gz'):
        assert (tmp_path / name).exists()
