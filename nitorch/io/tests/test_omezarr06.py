"""OME-Zarr 0.6 coordinate transformations, and per-level voxel-to-world
matrices of non-standard pyramids (any factors, any offsets)."""
import warnings

import numpy as np
import pytest
import torch

# optional dependencies (zarr>=3 for the `create_array` API)
zarr = pytest.importorskip('zarr', minversion='3')
pytest.importorskip('dask')
pytest.importorskip('nibabel')
from nibabel.nifti1 import Nifti1Header  # noqa: E402

import nitorch.io as nio
from nitorch.io.volumes.zarr import ome_header

# reverses (z, y, x) <-> (x, y, z) in homogeneous coordinates
P = np.eye(4)[[2, 1, 0, 3]]

# level 0: 0.5 mm isotropic; level 1: non-standard factors (3, 2, 1.5)
# along (z, y, x) with a centered-binning offset; level 2: an arbitrary
# (non-centered) offset
SHAPES = [(12, 10, 8), (4, 5, 6), (3, 4, 4)]
SCALES = [[0.5, 0.5, 0.5], [1.5, 1.0, 0.75], [2.0, 1.25, 1.0]]
SHIFTS = [None, [0.5, 0.25, 0.125], [0.3, -0.2, 0.1]]

# general transform intrinsic -> "world", in (z, y, x) order, in mm
_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
GENERAL = np.eye(4)
GENERAL[:3, :3] = _rot
GENERAL[:3, -1] = [5.0, -3.0, 12.0]


def _dataset(i, path):
    scale = {'type': 'scale', 'scale': SCALES[i]}
    if SHIFTS[i] is None:
        transform = dict(scale, input={'path': path},
                         output={'name': 'intrinsic'})
    else:
        transform = {
            'type': 'sequence',
            'input': {'path': path}, 'output': {'name': 'intrinsic'},
            'transformations': [
                scale, {'type': 'translation', 'translation': SHIFTS[i]}],
        }
    return {'path': path, 'coordinateTransformations': [transform]}


def _axes(unit='millimeter'):
    return [{'name': n, 'type': 'space', 'unit': unit} for n in 'zyx']


def _dataset_matrix(i):
    """Array (z, y, x) -> intrinsic (z, y, x)"""
    mat = np.diag([*SCALES[i], 1.0])
    if SHIFTS[i] is not None:
        mat[:3, -1] = SHIFTS[i]
    return mat


def _write_store(path, general=None, inverse=False, header=None,
                 unit='millimeter'):
    root = zarr.open_group(store=str(path), mode='w')
    rs = np.random.RandomState(0)
    arrays = []
    for i, shape in enumerate(SHAPES):
        data = rs.rand(*shape).astype('float32')
        arr = root.create_array(f's{i}', shape=shape, dtype='float32',
                                chunks=shape)
        arr[:] = data
        arrays.append(data.transpose(2, 1, 0))  # (x, y, z)
    systems = [{'name': 'intrinsic', 'axes': _axes(unit)}]
    multiscale = {
        'name': 'image',
        'coordinateSystems': systems,
        'datasets': [_dataset(i, f's{i}') for i in range(len(SHAPES))],
    }
    if general is not None:
        systems.append({'name': 'world', 'axes': _axes()})
        if inverse:
            transform = {'type': 'affine',
                         'affine': np.linalg.inv(general)[:3].tolist(),
                         'input': {'name': 'world'},
                         'output': {'name': 'intrinsic'}}
        else:
            transform = {'type': 'affine', 'affine': general[:3].tolist(),
                         'input': {'name': 'intrinsic'},
                         'output': {'name': 'world'}}
        multiscale['coordinateTransformations'] = [transform]
    if header is not None:
        hdr = root.create_array('nifti', shape=(len(header),), dtype='uint8')
        hdr[:] = np.frombuffer(header, dtype='uint8')
    root.attrs['ome'] = {'version': '0.6', 'multiscales': [multiscale]}
    return str(path), arrays


def test_v06_axes_shape_and_data(tmp_path):
    path, arrays = _write_store(tmp_path / 'a.ome.zarr')
    vol = nio.map(path)
    assert vol.nb_levels == 3
    for i in range(3):
        lvl = vol.level(i)
        assert tuple(lvl.shape) == arrays[i].shape
        assert np.allclose(lvl.fdata(numpy=True), arrays[i])


def test_v06_per_level_affines_without_general_transform(tmp_path):
    path, _ = _write_store(tmp_path / 'a.ome.zarr')
    vol = nio.map(path)
    for i in range(3):
        expected = P @ _dataset_matrix(i) @ P
        got = vol.level(i).affine.numpy()
        assert np.allclose(got, expected), (i, got, expected)


@pytest.mark.parametrize('inverse', [False, True])
def test_v06_general_transform_is_vox2world(tmp_path, inverse):
    # a plain OME-Zarr 0.6 store (no NIfTI header): the multiscale-level
    # transformation to another coordinate system defines vox2world
    path, _ = _write_store(tmp_path / 'a.ome.zarr', general=GENERAL,
                           inverse=inverse)
    vol = nio.map(path)
    for i in range(3):
        expected = P @ GENERAL @ _dataset_matrix(i) @ P
        got = vol.level(i).affine.numpy()
        assert np.allclose(got, expected), (i, got, expected)


def test_v06_units_converted_to_mm(tmp_path):
    path, _ = _write_store(tmp_path / 'a.ome.zarr', unit='micrometer')
    vol = nio.map(path)
    expected = P @ _dataset_matrix(1) @ P
    expected[:3] *= 1e-3
    assert np.allclose(vol.level(1).affine.numpy(), expected)


def test_niftizarr_header_is_global_transform(tmp_path):
    # nifti-zarr: the header holds level 0's vox2world (the global
    # transform); per-level transforms only relate levels to each other
    header_affine = np.array([[0.0, 0.0, -0.5, 30.0],
                              [0.5, 0.0, 0.0, -20.0],
                              [0.0, 0.5, 0.0, 10.0],
                              [0.0, 0.0, 0.0, 1.0]])
    hdr = Nifti1Header()
    hdr.set_data_shape(SHAPES[0][::-1])
    hdr.set_data_dtype('float32')
    hdr.set_qform(header_affine)
    hdr.set_sform(header_affine)
    # the general transform must be ignored when a header is present,
    # with a warning since they differ
    path, _ = _write_store(tmp_path / 'a.nii.zarr', general=GENERAL,
                           header=hdr.binaryblock)
    with pytest.warns(UserWarning, match='using the NIfTI header'):
        vol = nio.map(path)
    assert np.allclose(vol.affine.numpy(), header_affine)
    for i in range(3):
        lvl2lvl0 = np.linalg.solve(_dataset_matrix(0), _dataset_matrix(i))
        expected = header_affine @ P @ lvl2lvl0 @ P
        got = vol.level(i).affine.numpy()
        assert np.allclose(got, expected), (i, got, expected)


def test_v04_layout_still_supported(tmp_path):
    # 0.4 layout (axes at the multiscale level, no input/output)
    root = zarr.open_group(store=str(tmp_path / 'b.ome.zarr'), mode='w')
    for i, shape in enumerate(SHAPES[:2]):
        root.create_array(f's{i}', shape=shape, dtype='float32', chunks=shape)
    root.attrs['multiscales'] = [{
        'version': '0.4',
        'axes': _axes(),
        'datasets': [
            {'path': f's{i}', 'coordinateTransformations': [
                {'type': 'scale', 'scale': SCALES[i]},
                *([{'type': 'translation', 'translation': SHIFTS[i]}]
                  if SHIFTS[i] else [])]}
            for i in range(2)],
    }]
    vol = nio.map(str(tmp_path / 'b.ome.zarr'))
    for i in range(2):
        expected = P @ _dataset_matrix(i) @ P
        assert np.allclose(vol.level(i).affine.numpy(), expected)


def test_transform_matrix_types():
    tm = ome_header.transform_matrix
    # mapAxis: output i <- input mapAxis[i]
    mat = tm({'type': 'mapAxis', 'mapAxis': [1, 0]}, 2)
    assert np.allclose(mat @ [3, 4, 1], [4, 3, 1])
    # sequence: applied in order
    seq = {'type': 'sequence', 'transformations': [
        {'type': 'translation', 'translation': [0.1]},
        {'type': 'scale', 'scale': [2]}]}
    assert np.allclose(tm(seq, 1) @ [1, 1], [2.2, 1])
    # byDimension
    bydim = {'type': 'byDimension', 'transformations': [
        {'inputAxes': [0], 'outputAxes': [1],
         'transformation': {'type': 'scale', 'scale': [3]}},
        {'inputAxes': [1], 'outputAxes': [0],
         'transformation': {'type': 'translation', 'translation': [5]}}]}
    assert np.allclose(tm(bydim, 2) @ [1, 2, 1], [7, 3, 1])
    # rotation, bijection
    rot = {'type': 'rotation', 'rotation': [[0, -1], [1, 0]]}
    assert np.allclose(tm(rot, 2) @ [1, 0, 1], [0, 1, 1])
    bij = {'type': 'bijection', 'forward': rot, 'inverse': rot}
    assert np.allclose(tm(bij, 2), tm(rot, 2))
    # affine with different input/output dimensionality (2D -> 3D)
    aff = {'type': 'affine', 'affine': [[0, 0, 1], [1, 0, 0], [0, 1, 0]]}
    assert np.allclose(tm(aff, 2) @ [3, 4, 1], [1, 3, 4, 1])
    # non-linear types are refused
    with pytest.raises(NotImplementedError):
        tm({'type': 'displacements', 'path': 'x'}, 2)


# ----------------------------------------------------------------------
#   Preferred world space: the last coordinate system
# ----------------------------------------------------------------------

SCANNER = np.eye(4)
SCANNER[:3, -1] = [-1.0, 2.0, -3.0]


def _set_systems(path, names, transforms):
    """Replace the coordinate systems and multiscale-level transformations
    of a store written by `_write_store`."""
    root = zarr.open_group(store=str(path), mode='r+')
    ome = dict(root.attrs['ome'])
    ms = dict(ome['multiscales'][0])
    ms['coordinateSystems'] = [{'name': n, 'axes': _axes()} for n in names]
    ms['coordinateTransformations'] = transforms
    ome['multiscales'] = [ms]
    root.attrs['ome'] = ome


def _affine_link(mat, inp, out):
    return {'type': 'affine', 'affine': mat[:3].tolist(),
            'input': {'name': inp}, 'output': {'name': out}}


def test_v06_last_coordinate_system_is_world(tmp_path):
    path, _ = _write_store(tmp_path / 'a.ome.zarr')
    _set_systems(path, ['intrinsic', 'scanner', 'world'], [
        _affine_link(SCANNER, 'intrinsic', 'scanner'),
        _affine_link(GENERAL, 'intrinsic', 'world'),
    ])
    vol = nio.map(path)
    for i in range(3):
        expected = P @ GENERAL @ _dataset_matrix(i) @ P
        assert np.allclose(vol.level(i).affine.numpy(), expected)


def test_v06_intrinsic_last_is_world(tmp_path):
    path, _ = _write_store(tmp_path / 'a.ome.zarr')
    _set_systems(path, ['world', 'intrinsic'], [
        _affine_link(GENERAL, 'intrinsic', 'world'),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        vol = nio.map(path)
    assert np.allclose(vol.affine.numpy(), P @ _dataset_matrix(0) @ P)


@pytest.mark.parametrize('transforms', [
    [],                                               # not linked
    [_affine_link(GENERAL, 'intrinsic', 'other')],    # linked elsewhere
    [{'type': 'displacements', 'path': 'field',       # not linear
      'input': {'name': 'intrinsic'}, 'output': {'name': 'world'}}],
])
def test_v06_unusable_world_falls_back_to_intrinsic(tmp_path, transforms):
    path, _ = _write_store(tmp_path / 'a.ome.zarr')
    names = ['intrinsic', 'other', 'world']
    _set_systems(path, names, transforms)
    with pytest.warns(UserWarning, match="using 'intrinsic'"):
        vol = nio.map(path)
    assert np.allclose(vol.affine.numpy(), P @ _dataset_matrix(0) @ P)


def test_niftizarr_header_matching_ome_does_not_warn(tmp_path):
    affine = P @ GENERAL @ _dataset_matrix(0) @ P
    hdr = Nifti1Header()
    hdr.set_data_shape(SHAPES[0][::-1])
    hdr.set_data_dtype('float32')
    hdr.set_qform(affine)
    hdr.set_sform(affine)
    path, _ = _write_store(tmp_path / 'a.nii.zarr', general=GENERAL,
                           header=hdr.binaryblock)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        vol = nio.map(path)
    assert np.allclose(vol.affine.numpy(), affine, atol=1e-5)


def test_v06_time_step_and_offset(tmp_path):
    # (t, z, y, x) store, time in milliseconds
    root = zarr.open_group(store=str(tmp_path / 't.ome.zarr'), mode='w')
    root.create_array('s0', shape=(5, 4, 3, 2), dtype='float32')
    axes = [{'name': 't', 'type': 'time', 'unit': 'millisecond'}, *_axes()]
    root.attrs['ome'] = {'version': '0.6', 'multiscales': [{
        'coordinateSystems': [{'name': 'intrinsic', 'axes': axes}],
        'datasets': [{'path': 's0', 'coordinateTransformations': [{
            'type': 'sequence',
            'input': {'path': 's0'}, 'output': {'name': 'intrinsic'},
            'transformations': [
                {'type': 'scale', 'scale': [250., 1., 1., 1.]},
                {'type': 'translation', 'translation': [1500., 0., 0., 0.]},
            ]}]}],
    }]}
    vol = nio.map(str(tmp_path / 't.ome.zarr'))
    assert tuple(vol.shape) == (2, 3, 4, 5)
    hdr = vol._header
    assert np.isclose(hdr.get_zooms()[3], 0.25)
    assert np.isclose(float(hdr['toffset']), 1.5)


def test_transform_matrix_project_axis():
    # (c, y, x) -> (z, y, x): drop c, create z
    mat = ome_header.transform_matrix(
        {'type': 'projectAxis', 'droppedInputs': [0], 'createdOutputs': [0]},
        3)
    assert np.allclose(mat @ [7, 2, 3, 1], [0, 2, 3, 1])
