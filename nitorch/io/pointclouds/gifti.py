"""Point clouds stored in GIFTI files.

The first data array with intent `NIFTI_INTENT_POINTSET` holds the
(N, 3) coordinates. Other data arrays with N rows (shape, label, ...)
are exposed as scalars, named after their `Name` metadata (or their
intent and index). Triangles (`NIFTI_INTENT_TRIANGLE`), if present,
are exposed as `metadata()['triangles']` but are otherwise ignored.

Coordinate space
----------------
`data()` returns the stored coordinates. The point set's coordinate
system (`coordsys`) holds a `dataspace`, a `xformspace` and a `xform`
that maps the former to the latter. `fdata()` applies `xform` when
`dataspace != xformspace` and `xformspace` is not UNKNOWN; otherwise
the stored coordinates are already in world space. Any known
xformspace (scanner, aligned, talairach, MNI) is treated as RAS mm.

When saving, the coordinate system is written as
`dataspace=UNKNOWN, xformspace=SCANNER_ANAT, xform=affine` if a
non-identity affine is provided (stored = inv(affine) @ world), and
as `dataspace=xformspace=SCANNER_ANAT, xform=identity` otherwise.
"""
import numpy as np
import nibabel as nib
from nibabel import gifti
from nibabel.nifti1 import intent_codes, xform_codes
from .mapping import MappedPointCloud, _apply_affine
from .readers import reader_classes
from .writers import writer_classes

POINTSET = intent_codes.code['pointset']
TRIANGLE = intent_codes.code['triangle']
UNKNOWN = xform_codes.code['unknown']
SCANNER = xform_codes.code['scanner']


def _darray_name(darray, index):
    name = dict(darray.meta or {}).get('Name', None)
    if not name:
        name = f'{intent_codes.label[darray.intent]}{index}'
    return name


class GiftiPointCloud(MappedPointCloud):
    """Point cloud stored in a GIFTI file (intent POINTSET)."""

    @classmethod
    def possible_extensions(cls):
        return ('.gii',)

    def _load(self, file_like):
        try:
            img = nib.load(file_like)
        except Exception as e:
            raise self.FailedReadError(str(e)) from e
        if not isinstance(img, gifti.GiftiImage):
            raise self.FailedReadError('Not a GIFTI file')
        pointsets = img.get_arrays_from_intent(POINTSET)
        if not pointsets:
            raise self.FailedReadError('No NIFTI_INTENT_POINTSET array')
        pointset = pointsets[0]
        points = np.asarray(pointset.data)
        if points.ndim != 2 or points.shape[1] != 3:
            raise self.FailedReadError(f'Expected (N, 3) point set, got '
                                       f'{points.shape}')
        self._points = points
        n = len(points)

        affine = np.eye(4)
        coordsys = pointset.coordsys
        meta = {'dataspace': None, 'xformspace': None}
        if coordsys is not None:
            meta['dataspace'] = xform_codes.label[coordsys.dataspace]
            meta['xformspace'] = xform_codes.label[coordsys.xformspace]
            if coordsys.dataspace != coordsys.xformspace and \
                    coordsys.xformspace != UNKNOWN and \
                    coordsys.xform is not None:
                affine = np.asarray(coordsys.xform, dtype=np.float64)
        self._affine = affine

        scalars = {}
        for i, darray in enumerate(img.darrays):
            if darray is pointset:
                continue
            if darray.intent == TRIANGLE:
                meta.setdefault('triangles', np.asarray(darray.data))
                continue
            dat = np.asarray(darray.data)
            if dat.ndim >= 1 and dat.shape[0] == n:
                name = _darray_name(darray, i)
                scalars[name] = dat
        self._scalars = scalars
        self._metadata = meta

    @classmethod
    def _write(cls, file_like, world, affine, scalars, metadata):
        # GIFTI only supports uint8, int32 and float32
        dtype = np.float32
        if np.array_equal(affine, np.eye(4)):
            points = world
            dataspace = xformspace = SCANNER
        else:
            points = _apply_affine(np.linalg.inv(affine), world)
            dataspace, xformspace = UNKNOWN, SCANNER
        coordsys = gifti.GiftiCoordSystem(dataspace, xformspace,
                                          np.asarray(affine, np.float64))
        darrays = [gifti.GiftiDataArray(
            np.asarray(points, dtype=dtype), intent='NIFTI_INTENT_POINTSET',
            datatype=np.dtype(dtype), coordsys=coordsys)]
        for key, val in scalars.items():
            val = np.asarray(val)
            if np.issubdtype(val.dtype, np.integer):
                intent, val = 'NIFTI_INTENT_LABEL', val.astype(np.int32)
            else:
                intent, val = 'NIFTI_INTENT_SHAPE', val.astype(np.float32)
            darrays.append(gifti.GiftiDataArray(
                val, intent=intent, datatype=val.dtype,
                meta=gifti.GiftiMetaData(Name=key)))
        triangles = metadata.get('triangles', None)
        if triangles is not None:
            darrays.append(gifti.GiftiDataArray(
                np.asarray(triangles, dtype=np.int32),
                intent='NIFTI_INTENT_TRIANGLE', datatype=np.int32))
        img = gifti.GiftiImage(darrays=darrays)
        nib.save(img, file_like)


reader_classes.append(GiftiPointCloud)
writer_classes.append(GiftiPointCloud)
