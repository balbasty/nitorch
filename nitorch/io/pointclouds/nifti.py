"""Point clouds stored in NIfTI files with intent NIFTI_INTENT_POINTSET.

Layout (nifti1.h)
-----------------
* `intent_code = NIFTI_INTENT_POINTSET (1008)`
* `dim[0] = 5`, `dim[1] = N` (number of points), `dim[2:5] = 1`,
  `dim[5] = 3` (dimensionality of space), i.e. shape `(N, 1, 1, 1, 3)`.
* `intent_name` may describe the object the points come from.

On read, any shape `(N, 1, ..., 1, 3)` (including the squeezed
`(N, 3)`) is accepted. Files with any other intent are refused.

Coordinate space
----------------
The NIfTI header affine (qform/sform) maps *array indices* (here,
point indices) to world space and is meaningless for point values.
The stored values are therefore taken to already be world (RAS, mm)
coordinates: `data()` returns the stored values (with `scl_slope` and
`scl_inter` applied, if any) and `fdata()` returns the same values;
`affine` is the identity. When saving with a non-identity `affine`,
world coordinates are written.
"""
import numpy as np
import nibabel as nib
from .mapping import MappedPointCloud
from .readers import reader_classes
from .writers import writer_classes

NIFTI_INTENT_POINTSET = 1008


class NiftiPointCloud(MappedPointCloud):
    """Point cloud stored in a NIfTI file (intent POINTSET)."""

    @classmethod
    def possible_extensions(cls):
        return ('.nii',)

    def _load(self, file_like):
        try:
            img = nib.load(file_like)
        except Exception as e:
            raise self.FailedReadError(str(e)) from e
        if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
            raise self.FailedReadError('Not a NIfTI file')
        code = int(img.header['intent_code'])
        if code != NIFTI_INTENT_POINTSET:
            raise self.FailedReadError(
                f'NIfTI intent is {code}, not NIFTI_INTENT_POINTSET '
                f'({NIFTI_INTENT_POINTSET}): not a point cloud')
        shape = img.shape
        if len(shape) < 2 or shape[-1] != 3 or \
                any(s != 1 for s in shape[1:-1]):
            raise self.FailedReadError(
                f'Expected a NIfTI point set with shape (N, 1, 1, 1, 3) '
                f'but got {shape}')
        dat = np.asanyarray(img.dataobj)
        self._points = np.asarray(dat).reshape([shape[0], 3])
        intent_name = img.header.get_intent()[2]
        self._metadata = {'intent_name': intent_name or None}

    @classmethod
    def _write(cls, file_like, world, affine, scalars, metadata):
        if scalars:
            import warnings
            warnings.warn('NIfTI point sets cannot store scalars: '
                          'they are discarded.', RuntimeWarning)
        dtype = metadata['dtype']
        dat = np.asarray(world, dtype=dtype).reshape([-1, 1, 1, 1, 3])
        img = nib.Nifti1Image(dat, np.eye(4))
        img.header.set_intent('pointset', (),
                              name=metadata.get('intent_name') or '')
        nib.save(img, file_like)


reader_classes.append(NiftiPointCloud)
writer_classes.append(NiftiPointCloud)
