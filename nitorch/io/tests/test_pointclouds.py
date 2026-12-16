import os
import numpy as np
import pytest
import torch
import nibabel as nib
from nibabel import gifti
from nitorch import io
from nitorch.io.pointclouds import (
    MappedPointCloud, TextPointCloud, NiftiPointCloud, GiftiPointCloud)


@pytest.fixture
def points():
    return np.random.RandomState(0).randn(10, 3) * 50


def _affine():
    aff = np.eye(4)
    aff[:3, :3] = [[0, -2, 0], [1, 0, 0], [0, 0, 3]]
    aff[:3, 3] = [10, -20, 5]
    return aff


# ----------------------------------------------------------------------
#   Round trips
# ----------------------------------------------------------------------

@pytest.mark.parametrize('ext', ['.nii', '.nii.gz', '.gii', '.txt',
                                 '.csv', '.tsv', '.xyz'])
def test_roundtrip(tmp_path, points, ext):
    fname = str(tmp_path / ('points' + ext))
    io.pointclouds.savef(points, fname)
    pc = io.pointclouds.map(fname)
    assert isinstance(pc, MappedPointCloud)
    assert pc.shape == (10, 3)
    assert torch.allclose(pc.fdata(dtype=torch.double),
                          torch.as_tensor(points), atol=1e-4)
    np.testing.assert_allclose(io.pointclouds.load(fname, numpy=True),
                               points, atol=1e-4)
    # re-save the mapped object
    fname2 = str(tmp_path / ('points2' + ext))
    pc.save(fname2)
    np.testing.assert_allclose(io.pointclouds.loadf(fname2, numpy=True),
                               points, atol=1e-4)


def test_cross_format(tmp_path, points):
    io.pointclouds.savef(points, str(tmp_path / 'a.gii'),
                         affine=_affine(), scalars={'v': np.arange(10.)})
    pc = io.pointclouds.map(str(tmp_path / 'a.gii'))
    io.pointclouds.save(pc, str(tmp_path / 'b.csv'))
    pc2 = io.pointclouds.map(str(tmp_path / 'b.csv'))
    np.testing.assert_allclose(pc2.fdata(numpy=True, dtype='float64'),
                               points, atol=1e-3)
    np.testing.assert_allclose(pc2.scalars(keys='v', numpy=True),
                               np.arange(10.))


# ----------------------------------------------------------------------
#   NIfTI intent detection
# ----------------------------------------------------------------------

def test_nifti_layout(tmp_path, points):
    fname = str(tmp_path / 'p.nii.gz')
    io.pointclouds.savef(points, fname, intent_name='EEG')
    img = nib.load(fname)
    assert img.shape == (10, 1, 1, 1, 3)
    assert int(img.header['intent_code']) == 1008
    pc = io.pointclouds.map(fname)
    assert isinstance(pc, NiftiPointCloud)
    assert pc.metadata()['intent_name'] == 'EEG'
    assert torch.equal(pc.affine, torch.eye(4, dtype=torch.double))


def test_nifti_squeezed(tmp_path, points):
    fname = str(tmp_path / 'p.nii')
    img = nib.Nifti1Image(points.astype(np.float32), np.eye(4))
    img.header.set_intent('pointset')
    nib.save(img, fname)
    pc = io.pointclouds.map(fname)
    np.testing.assert_allclose(pc.data(numpy=True), points, rtol=1e-6)


def test_nifti_volume_refused(tmp_path):
    fname = str(tmp_path / 'vol.nii.gz')
    nib.save(nib.Nifti1Image(np.zeros([4, 5, 6], np.float32), np.eye(4)),
             fname)
    with pytest.raises(NiftiPointCloud.FailedReadError):
        NiftiPointCloud(fname)
    with pytest.raises(ValueError):
        io.pointclouds.map(fname)
    vol = io.map(fname)
    assert isinstance(vol, io.MappedArray)
    assert tuple(vol.shape) == (4, 5, 6)


def test_nifti_wrong_shape_refused(tmp_path):
    fname = str(tmp_path / 'bad.nii')
    img = nib.Nifti1Image(np.zeros([4, 2, 1, 1, 3], np.float32), np.eye(4))
    img.header.set_intent('pointset')
    nib.save(img, fname)
    with pytest.raises(ValueError):
        io.pointclouds.map(fname)


# ----------------------------------------------------------------------
#   GIFTI
# ----------------------------------------------------------------------

def test_gifti_xform(tmp_path, points):
    fname = str(tmp_path / 'p.gii')
    aff = _affine()
    coordsys = gifti.GiftiCoordSystem(0, 3, aff)  # unknown -> talairach
    darrays = [
        gifti.GiftiDataArray(points.astype(np.float32),
                             intent='NIFTI_INTENT_POINTSET',
                             datatype='NIFTI_TYPE_FLOAT32',
                             coordsys=coordsys),
        gifti.GiftiDataArray(np.arange(10, dtype=np.int32),
                             intent='NIFTI_INTENT_LABEL',
                             datatype='NIFTI_TYPE_INT32',
                             meta=gifti.GiftiMetaData(Name='label')),
    ]
    nib.save(gifti.GiftiImage(darrays=darrays), fname)

    pc = io.pointclouds.map(fname)
    assert isinstance(pc, GiftiPointCloud)
    expected = points @ aff[:3, :3].T + aff[:3, 3]
    np.testing.assert_allclose(pc.data(numpy=True), points, rtol=1e-5)
    np.testing.assert_allclose(pc.fdata(numpy=True, dtype='float64'),
                               expected, atol=1e-3)
    assert pc.metadata()['xformspace'] == 'talairach'
    assert list(pc.scalars().keys()) == ['label']
    assert pc.scalars(keys='label').dtype == torch.int32

    # same space -> xform not applied
    coordsys = gifti.GiftiCoordSystem(3, 3, aff)
    darrays[0].coordsys = coordsys
    nib.save(gifti.GiftiImage(darrays=darrays), fname)
    pc = io.pointclouds.map(fname)
    np.testing.assert_allclose(pc.fdata(numpy=True), points, rtol=1e-5)


def test_gifti_save_affine(tmp_path, points):
    fname = str(tmp_path / 'p.gii')
    aff = _affine()
    io.pointclouds.savef(points, fname, affine=aff)
    pc = io.pointclouds.map(fname)
    raw = np.linalg.solve(aff, np.c_[points, np.ones(10)].T).T[:, :3]
    np.testing.assert_allclose(pc.data(numpy=True), raw, atol=1e-4)
    np.testing.assert_allclose(pc.fdata(numpy=True), points, atol=1e-3)
    # `save` takes stored coordinates
    io.pointclouds.save(raw, fname, affine=aff)
    np.testing.assert_allclose(io.pointclouds.loadf(fname, numpy=True),
                               points, atol=1e-3)


def test_gifti_no_pointset_refused(tmp_path):
    fname = str(tmp_path / 'shape.gii')
    darray = gifti.GiftiDataArray(np.zeros(10, np.float32),
                                  intent='NIFTI_INTENT_SHAPE',
                                  datatype='NIFTI_TYPE_FLOAT32')
    nib.save(gifti.GiftiImage(darrays=[darray]), fname)
    with pytest.raises(ValueError):
        io.pointclouds.map(fname)


# ----------------------------------------------------------------------
#   Text
# ----------------------------------------------------------------------

def test_text_header_scalars(tmp_path):
    fname = str(tmp_path / 'p.csv')
    with open(fname, 'w') as f:
        f.write('# my points\n'
                'R,A,S,label,weight\n'
                '1,2,3,4,0.5  # first\n'
                '\n'
                '5,6,7,8,1.5\n')
    pc = io.pointclouds.map(fname)
    assert isinstance(pc, TextPointCloud)
    np.testing.assert_allclose(pc.fdata(numpy=True), [[1, 2, 3], [5, 6, 7]])
    sc = pc.scalars(numpy=True)
    assert list(sc.keys()) == ['label', 'weight']
    np.testing.assert_allclose(sc['weight'], [0.5, 1.5])
    pc.save(str(tmp_path / 'q.tsv'))
    with open(str(tmp_path / 'q.tsv')) as f:
        assert f.readline().strip().split('\t') == \
            ['R', 'A', 'S', 'label', 'weight']
    pc2 = io.pointclouds.map(str(tmp_path / 'q.tsv'))
    np.testing.assert_allclose(pc2.scalars(keys='label', numpy=True), [4, 8])


def test_text_no_header(tmp_path):
    fname = str(tmp_path / 'p.xyz')
    with open(fname, 'w') as f:
        f.write('1 2 3 9\n4  5\t6 10\n')
    pc = io.pointclouds.map(fname)
    np.testing.assert_allclose(pc.data(numpy=True), [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(pc.scalars(keys='col3', numpy=True), [9, 10])
    assert pc.metadata()['header'] is None


def test_text_writer_header(tmp_path, points):
    fname = str(tmp_path / 'p.txt')
    io.pointclouds.savef(points, fname,
                         scalars={'lab': np.arange(10), 'vec': np.ones([10, 2])})
    with open(fname) as f:
        assert f.readline().split() == ['x', 'y', 'z', 'lab', 'vec_0', 'vec_1']
    pc = io.pointclouds.map(fname)
    assert set(pc.scalars().keys()) == {'lab', 'vec_0', 'vec_1'}


def test_text_binary_refused(tmp_path):
    fname = str(tmp_path / 'vol.nii')
    nib.save(nib.Nifti1Image(np.zeros([4, 5, 6], np.float32), np.eye(4)),
             fname)
    with pytest.raises(TextPointCloud.FailedReadError):
        TextPointCloud(fname)


# ----------------------------------------------------------------------
#   In-memory API
# ----------------------------------------------------------------------

def test_setters(tmp_path, points):
    fname = str(tmp_path / 'p.gii')
    io.pointclouds.savef(points, fname, affine=_affine())
    pc = io.pointclouds.map(fname, permission='r+')
    new = points + 1
    pc.set_fdata(torch.as_tensor(new))
    pc.set_scalars(val=np.arange(10.))
    with pytest.raises(ValueError):
        pc.set_scalars(bad=np.arange(3.))
    pc.save()
    pc = io.pointclouds.map(fname)
    np.testing.assert_allclose(pc.fdata(numpy=True), new, atol=1e-3)
    np.testing.assert_allclose(pc.scalars(keys='val', numpy=True),
                               np.arange(10.))
    assert pc.fdata().dtype == torch.get_default_dtype()
    assert pc.data(dtype=torch.float64).dtype == torch.float64
    assert pc.data(numpy=True).dtype == np.float32
