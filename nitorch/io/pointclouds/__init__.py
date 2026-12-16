"""Point clouds (sets of 3D points, with optional per-point scalars).

Supported formats
-----------------
- NIfTI (`.nii`, `.nii.gz`), only with intent `NIFTI_INTENT_POINTSET`
  (requires nibabel). Other intents are refused, so that volumes are
  never mistaken for point clouds by `io.pointclouds.map`.
  Note that the generic `io.map` tries volume readers first, so it
  returns a `MappedArray` for any NIfTI file, point sets included.
- GIFTI (`.gii`), data arrays with intent `NIFTI_INTENT_POINTSET`
  (requires nibabel).
- Delimited text (`.txt`, `.csv`, `.tsv`, `.xyz`), no dependency.

Conventions
-----------
- `data()` returns the coordinates exactly as stored on disk.
- `fdata()` returns world (RAS, mm) coordinates.
- `affine` maps stored coordinates to world coordinates.
- `scalars()` returns per-point values (labels, extra columns, ...).
"""
from . import loadsave
from . import mapping
from . import readers
from . import writers

from .mapping import MappedPointCloud
from .loadsave import map, load, loadf, save, savef

# Import implementations

from .text import TextPointCloud

from .. import optionals

if optionals.nibabel:
    from .nifti import NiftiPointCloud
    from .gifti import GiftiPointCloud
