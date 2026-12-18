"""Registration of multiscale (OME-Zarr 0.6) inputs: native levels with
non-standard downsampling, lazy reading, `--level`, and output level."""
import os

import numpy as np
import pytest
import torch

# optional dependencies (zarr>=3 for the `create_array` API)
zarr = pytest.importorskip('zarr', minversion='3')
pytest.importorskip('dask')
nib = pytest.importorskip('nibabel')
from scipy.ndimage import gaussian_filter, zoom

import nitorch.io as nio
from nitorch import io
from nitorch.io.volumes.zarr.array import NiftiZarrArray
from nitorch.tools.registration.objects import ImagePyramid
from nitorch.tools.registration.pairwise_pyramid import pyramid_levels
from nitorch.tools.registration.pairwise_preproc import native_levels
from nitorch.tools.registration.pairwise_makeobj import make_multiscale_image

N = 32
FACTORS = [1, 3, 4]  # non-standard pyramid
ORIGIN = -16.0


def _write_store(path):
    """Plain OME-Zarr 0.6 store with a non-standard pyramid and a general
    (intrinsic -> world) translation. Returns the level-0 data (x, y, z)."""
    rs = np.random.RandomState(0)
    x = gaussian_filter(rs.rand(N, N, N), 2).astype('float32')
    x = (x - x.min()) / (x.max() - x.min())
    root = zarr.open_group(store=str(path), mode='w')
    datasets = []
    for i, f in enumerate(FACTORS):
        lvl = zoom(x, 1 / f, order=1).astype('float32') if f > 1 else x
        arr = root.create_array(f's{i}', shape=lvl.shape[::-1],
                                dtype='float32', chunks=lvl.shape[::-1])
        arr[:] = lvl.transpose(2, 1, 0)
        scale = [N / s for s in lvl.shape[::-1]]
        shift = [(s - 1) / 2 for s in scale]
        datasets.append({'path': f's{i}', 'coordinateTransformations': [{
            'type': 'sequence', 'input': {'path': f's{i}'},
            'output': {'name': 'intrinsic'},
            'transformations': [{'type': 'scale', 'scale': scale},
                                {'type': 'translation', 'translation': shift}],
        }]})
    axes = [{'name': n, 'type': 'space', 'unit': 'millimeter'} for n in 'zyx']
    root.attrs['ome'] = {'version': '0.6', 'multiscales': [{
        'name': 'image',
        'coordinateSystems': [{'name': 'intrinsic', 'axes': axes},
                              {'name': 'world', 'axes': axes}],
        'datasets': datasets,
        'coordinateTransformations': [{
            'type': 'translation', 'translation': [ORIGIN] * 3,
            'input': {'name': 'intrinsic'}, 'output': {'name': 'world'}}],
    }]}
    return x


@pytest.fixture
def store(tmp_path):
    path = tmp_path / 'fix.ome.zarr'
    data = _write_store(path)
    return str(path), data


@pytest.fixture
def read_levels(monkeypatch):
    """Record which native levels are actually read from disk."""
    read = []
    raw_data = NiftiZarrArray.raw_data

    def spy(self):
        read.append(self._level_index)
        return raw_data(self)

    monkeypatch.setattr(NiftiZarrArray, 'raw_data', spy)
    return read


def test_native_levels_metadata_only(store, read_levels):
    path, _ = store
    native = native_levels(path)
    assert [shape for _, shape in native] == [[32] * 3, [11] * 3, [8] * 3]
    assert np.allclose([vx[0] for vx, _ in native], [1, 32 / 11, 4])
    assert read_levels == []


def test_pyramid_uses_native_affines(store):
    path, _ = store
    vol = nio.map(path)
    pyramid = ImagePyramid(path, levels=[1, 2, 3])
    for i, level in enumerate([1, 2]):
        assert torch.allclose(pyramid[i].affine, vol.level(level).affine)
    # level 3 is computed by binning the coarsest native level (2)
    coarsest = vol.level(2)
    expected = ImagePyramid(coarsest.fdata()[None], levels=[1],
                            affine=coarsest.affine)[0].affine
    assert torch.allclose(pyramid[2].affine, expected.to(pyramid[2].affine))


def test_pyramid_levels_match_actual_voxel_sizes(store):
    path, _ = store
    native = native_levels(path)
    # second image: 2 mm voxels, standard pyramid
    vxs = [native[0][0], [2., 2., 2.]]
    shapes = [native[0][1], [16, 16, 16]]
    levels = pyramid_levels(vxs, shapes, slice(None), native=[native, None])
    # global levels target 1, 2, 4 mm: native 0 (1 mm), native 1 (2.9 mm,
    # closest to 2 mm, rather than assuming level 1 = 2 mm), native 2 (4 mm)
    # (further global levels use levels computed beyond the native ones)
    assert levels[0][:3] == [0, 1, 2]
    assert levels[1][:3] == [0, 0, 1]


def test_make_multiscale_image_reads_only_needed_levels(store, read_levels):
    path, data = store
    image = make_multiscale_image(path, pyramid=[1, 2, 3], rescale=0)
    assert sorted(read_levels) == [1, 2]
    vol = nio.map(path)
    for i, level in enumerate([1, 2]):
        assert torch.allclose(image[i].affine.double(),
                              vol.level(level).affine, atol=1e-5)
        assert image[i].shape == tuple(vol.level(level).shape)
    assert image[2].shape == (4, 4, 4)


def test_make_multiscale_image_shares_rescaling(store):
    path, _ = store
    image = make_multiscale_image(path, pyramid=[1, 2], rescale=(0, 95))
    raw1 = nio.map(path).level(1).fdata()
    raw2 = nio.map(path).level(2).fdata()
    # both levels are mapped with the same (level-1) intensity range
    scale1 = (image[0].dat[0] / raw1).median()
    scale2 = (image[1].dat[0] / raw2).median()
    assert abs(scale1 - scale2) < 0.05 * abs(scale1)


def test_make_multiscale_image_world_override(store):
    path, _ = store
    world = torch.eye(4, dtype=torch.double)
    world[:3, :3] *= 0.5
    image = make_multiscale_image(path, pyramid=[1], world=world, rescale=0)
    vol = nio.map(path)
    expected = world @ torch.linalg.solve(vol.affine, vol.level(1).affine)
    assert torch.allclose(image[0].affine.double(), expected, atol=1e-5)


def _register(tmp_path, *args):
    from nitorch.cli.registration.register.cli import _cli
    odir = str(tmp_path / 'out')
    os.makedirs(odir, exist_ok=True)
    _cli(['-o', odir, *args])
    aff = io.transforms.map(os.path.join(odir, 'translation.lta')).fdata()
    return odir, aff.squeeze()[:3, -1]


@pytest.fixture
def moving(tmp_path, store):
    # same voxels as level 0 (plus a little noise), with a known shift in
    # the header. Without noise the residual can reach exactly zero, and
    # the Wolfe line search of the optimizer does not return in that case.
    _, data = store
    data = data + 0.01 * np.random.RandomState(1).randn(*data.shape)
    data = data.astype('float32')
    affine = np.eye(4)
    affine[:3, -1] = ORIGIN + np.array([2., -1., 1.5])
    path = str(tmp_path / 'mov.nii.gz')
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


@pytest.mark.parametrize('fix_opt,pyr,read,out_shape', [
    # native pyramid, coarse levels only: level 0 never read, outputs
    # written at the finest level used (native 1)
    ([], '1:3', [1, 2, 1], (11, 11, 11)),
    # --level 1: pyramid built by binning native level 1
    (['--level', '1'], '0:2', [1, 1], (11, 11, 11)),
])
def test_register_cli_multiscale(tmp_path, store, moving, read_levels,
                                 fix_opt, pyr, read, out_shape):
    path, _ = store
    odir, shift = _register(
        tmp_path, '@loss', 'mse', '@@fix', path, *fix_opt,
        '@@mov', moving, '@affine', 'translation', '@@optim', 'gn',
        '-n', '50', '@pyramid', pyr)
    assert read_levels == read
    fix_out = nib.load(os.path.join(odir, 'fix.moved.nii.gz'))
    assert fix_out.shape == out_shape
    # coarse levels only: sub-voxel (voxel = 2.9 mm) accuracy
    assert np.allclose(np.abs(shift.numpy()), [2, 1, 1.5], atol=0.5)


def test_register_cli_multiscale_full_resolution(tmp_path, store, moving):
    path, _ = store
    _, shift = _register(
        tmp_path, '@loss', 'mse', '@@fix', path, '@@mov', moving,
        '@affine', 'translation', '@@optim', 'gn', '-n', '50',
        '@pyramid', '0:3')
    assert np.allclose(np.abs(shift.numpy()), [2, 1, 1.5], atol=0.05)


def test_level_option_world_override(store):
    # with --level, a user-provided `world` (finest level) is propagated
    # to the level that is read
    from nitorch.tools.registration.pairwise_preproc import preproc_image
    path, _ = store
    world = torch.eye(4, dtype=torch.double)
    world[:3, :3] *= 0.5
    _, _, aff = preproc_image(path, world=world, level=2, rescale=0)
    vol = nio.map(path)
    expected = world @ torch.linalg.solve(vol.affine, vol.level(2).affine)
    assert torch.allclose(aff.double(), expected, atol=1e-5)
