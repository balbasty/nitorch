"""Derive NIfTI-equivalent header metadata from plain OME-Zarr metadata.

Used when a Zarr store has no embedded NIfTI header (a plain OME-Zarr store,
version 0.4, 0.5 or 0.6). Mirrors the reference `nifti-zarr-py` implementation's
`default_nifti_header()`/`_ome2affine()` (see
`specs/003-nifti-zarr-support/research.md` §3) so that the derived affine and
voxel size match what that implementation itself would produce (SC-006).
"""

import warnings

import numpy as np
from nibabel.nifti1 import Nifti1Header
from nibabel.nifti2 import Nifti2Header

#: Per-unit scale factor to convert a spatial unit to millimeters.
_SPACE_TO_MM = {
    'angstrom': 1e-7, 'nanometer': 1e-6, 'nm': 1e-6,
    'micrometer': 1e-3, 'um': 1e-3, 'micron': 1e-3,
    'millimeter': 1.0, 'mm': 1.0,
    'centimeter': 1e1, 'cm': 1e1,
    'meter': 1e3, 'm': 1e3,
}

#: Per-unit scale factor to convert a temporal unit to seconds.
_TIME_TO_S = {
    'attosecond': 1e-18, 'femtosecond': 1e-15, 'picosecond': 1e-12,
    'nanosecond': 1e-9, 'microsecond': 1e-6, 'millisecond': 1e-3, 'ms': 1e-3,
    'second': 1.0, 's': 1.0, 'sec': 1.0,
    'minute': 60.0, 'hour': 3600.0, 'day': 86400.0,
}


def _convert_unit(value, unit):
    """Convert an OME-Zarr axis value to millimeters (space) or seconds
    (time). Returns `value` unchanged if `unit` is not recognized.
    """
    unit = (unit or '').lower()
    if unit in _SPACE_TO_MM:
        return value * _SPACE_TO_MM[unit]
    if unit in _TIME_TO_S:
        return value * _TIME_TO_S[unit]
    return value


# ----------------------------------------------------------------------
#   OME-Zarr coordinate transformations (0.4 / 0.5 / 0.6)
# ----------------------------------------------------------------------
#
# All matrices below are (M+1, N+1) homogeneous matrices that map points
# in an input coordinate system (N axes, in the store's own axis order)
# to an output coordinate system (M axes). They are only ever built for
# the *linear* transformation types (identity, scale, translation,
# affine, rotation, mapAxis and sequences/byDimension/bijections of
# them); non-linear types (coordinates, displacements) raise
# `NotImplementedError`, so that callers can fall back or warn.


def _axis_names(axes):
    # OME-Zarr 0.3 stored axes as plain strings
    return [a if isinstance(a, str) else a['name'] for a in axes]


def _axis_units(axes):
    return [None if isinstance(a, str) else a.get('unit') for a in axes]


def _axis_types(axes):
    return [None if isinstance(a, str) else a.get('type') for a in axes]


def _param(transform, key, root):
    """Read a transformation parameter, stored in JSON or in a Zarr array"""
    if key in transform:
        return np.asarray(transform[key], dtype='float64')
    path = transform.get('path')
    if path is not None and root is not None:
        return np.asarray(root[path], dtype='float64')
    raise ValueError(f'Transformation {transform.get("type")!r} has no '
                     f'{key!r} parameter.')


def transform_matrix(transform, ndim, root=None):
    """Homogeneous matrix of a (linear) OME-Zarr coordinate transformation.

    Parameters
    ----------
    transform : dict
        A transformation object (or a list of them, applied in order).
    ndim : int
        Dimensionality of the input coordinate system (used by types whose
        parameters do not define it, e.g. `identity` or `mapAxis`).
    root : zarr.Group, optional
        Group against which `path`-stored parameters are resolved.

    Returns
    -------
    matrix : (M+1, N+1) np.ndarray

    """
    if isinstance(transform, (list, tuple)):
        return transform_matrix({'type': 'sequence',
                                 'transformations': list(transform)},
                                ndim, root)
    kind = transform['type']
    if kind == 'identity':
        return np.eye(ndim + 1)
    if kind == 'scale':
        scale = _param(transform, 'scale', root).reshape([-1])
        return np.diag([*scale, 1.])
    if kind == 'translation':
        shift = _param(transform, 'translation', root).reshape([-1])
        mat = np.eye(len(shift) + 1)
        mat[:-1, -1] = shift
        return mat
    if kind == 'affine':
        aff = _param(transform, 'affine', root)  # (M, N+1)
        mat = np.zeros([aff.shape[0] + 1, aff.shape[1]])
        mat[:-1] = aff
        mat[-1, -1] = 1
        return mat
    if kind == 'rotation':
        rot = _param(transform, 'rotation', root)
        mat = np.eye(len(rot) + 1)
        mat[:-1, :-1] = rot
        return mat
    if kind == 'mapAxis':
        perm = list(transform['mapAxis'])
        mat = np.zeros([len(perm) + 1] * 2)
        for i, j in enumerate(perm):
            mat[i, j] = 1
        mat[-1, -1] = 1
        return mat
    if kind == 'projectAxis':
        dropped = set(transform.get('droppedInputs', []) or [])
        created = set(transform.get('createdOutputs', []) or [])
        kept = [i for i in range(ndim) if i not in dropped]
        nout = len(kept) + len(created)
        rows = [i for i in range(nout) if i not in created]
        mat = np.zeros([nout + 1, ndim + 1])
        mat[rows, kept] = 1
        mat[-1, -1] = 1
        return mat
    if kind == 'sequence':
        mat = None
        for sub in transform['transformations']:
            sub = transform_matrix(sub, ndim if mat is None else mat.shape[0] - 1, root)
            mat = sub if mat is None else sub @ mat
        return np.eye(ndim + 1) if mat is None else mat
    if kind == 'byDimension':
        subs = transform['transformations']
        nout = 1 + max(max(sub['outputAxes']) for sub in subs)
        mat = np.zeros([nout + 1, ndim + 1])
        mat[-1, -1] = 1
        for sub in subs:
            inp, out = list(sub['inputAxes']), list(sub['outputAxes'])
            submat = transform_matrix(sub['transformation'], len(inp), root)
            mat[np.ix_(out, inp)] = submat[:-1, :-1]
            mat[out, -1] = submat[:-1, -1]
        return mat
    if kind == 'bijection':
        return transform_matrix(transform['forward'], ndim, root)
    raise NotImplementedError(
        f'OME-Zarr transformation {kind!r} is not linear and cannot be '
        f'represented by an affine matrix.')


def normalize_multiscales(multiscales, version=None):
    """Bring `multiscales` metadata of any version to a common layout.

    OME-Zarr 0.6 moved `axes` into named `coordinateSystems`; the axes of
    the "intrinsic" coordinate system (the `output` of every dataset's
    transformation) are copied to `ms["axes"]`, so that code written
    against 0.4/0.5 keeps working. The version and the name of the
    intrinsic coordinate system are recorded under `_version` and
    `_intrinsic`. Entries are copied, never modified in place.
    """
    out = []
    for ms in multiscales:
        ms = dict(ms)
        ms['_version'] = str(version or ms.get('version') or '')
        if 'coordinateSystems' in ms:
            systems = {cs['name']: cs for cs in ms['coordinateSystems']}
            intrinsic = None
            for dataset in ms.get('datasets', []):
                for transform in dataset.get('coordinateTransformations', []):
                    name = (transform.get('output') or {}).get('name')
                    if name in systems:
                        intrinsic = name
                        break
                if intrinsic:
                    break
            if intrinsic is None and ms['coordinateSystems']:
                intrinsic = ms['coordinateSystems'][0]['name']
            ms['_intrinsic'] = intrinsic
            if intrinsic is not None:
                ms['axes'] = systems[intrinsic]['axes']
            if not ms['_version']:
                ms['_version'] = '0.6'
        out.append(ms)
    return out


def is_v06(ome):
    return bool(ome) and 'coordinateSystems' in ome[0]


def dataset_matrix(ome, level=0, root=None):
    """(N+1, N+1) matrix mapping array coordinates of `level` to the
    intrinsic coordinate system, in the store's own axis order."""
    ndim = len(ome[0]['axes'])
    transforms = ome[0]['datasets'][level].get('coordinateTransformations', [])
    return transform_matrix(list(transforms), ndim, root)


def general_transform(ome, root=None):
    """The multiscale-level transformation from the intrinsic coordinate
    system to the preferred "world" coordinate system (OME-Zarr 0.6 only).

    By convention, the preferred world coordinate system is the *last*
    entry of `coordinateSystems`. If it is the intrinsic coordinate
    system itself, there is no general transformation. Otherwise, the
    transformation (listed under `multiscales > coordinateTransformations`)
    that links it to the intrinsic coordinate system is used, in either
    direction. It must be reducible to a matrix (and be invertible if it
    is stored in the world -> intrinsic direction); otherwise, a warning
    is raised and the intrinsic coordinate system is used.

    Returns
    -------
    matrix : (M+1, N+1) np.ndarray or None
    axes : list[dict] or None
        Axes of the output coordinate system

    """
    if not is_v06(ome):
        return None, None
    ms = ome[0]
    intrinsic = ms.get('_intrinsic')
    systems = ms['coordinateSystems']
    if not systems:
        return None, None
    world = systems[-1]['name']
    if world == intrinsic:
        return None, None
    axes = systems[-1]['axes']
    ndim = len(ms['axes'])

    def fallback(reason):
        warnings.warn(f'Cannot map OME-Zarr coordinate system {intrinsic!r} '
                      f'to {world!r} ({reason}); using {intrinsic!r} as '
                      f'world space.')
        return None, None

    if sum(t == 'space' for t in _axis_types(axes)) < 2:
        return fallback('it has fewer than two spatial axes')

    transform = inverse = None
    for candidate in ms.get('coordinateTransformations', []) or []:
        inp = candidate.get('input') or {}
        out = candidate.get('output') or {}
        if inp.get('path') or out.get('path'):
            # links to a child (labels) group: not a world space
            continue
        if (inp.get('name'), out.get('name')) == (intrinsic, world):
            transform, inverse = candidate, False
            break
        if (inp.get('name'), out.get('name')) == (world, intrinsic):
            transform, inverse = candidate, True
            break
    if transform is None:
        return fallback('no transformation links them')
    try:
        if inverse:
            mat = transform_matrix(transform, len(axes), root)
            if mat.shape[0] != mat.shape[1]:
                raise ValueError('non-square matrix cannot be inverted')
            mat = np.linalg.inv(mat)
        else:
            mat = transform_matrix(transform, ndim, root)
    except (NotImplementedError, ValueError, np.linalg.LinAlgError) as e:
        return fallback(str(e))
    return mat, axes


def vox2world_matrix(ome, level=0, root=None):
    """N-D matrix mapping array coordinates of `level` to world coordinates.

    Returns
    -------
    matrix : (M+1, N+1) np.ndarray
        Composition of the dataset (array -> intrinsic) and general
        (intrinsic -> world) transformations, in the store's own axis order.
    out_axes : list[dict]
        Axes of the world coordinate system.
    """
    mat = dataset_matrix(ome, level, root)
    out_axes = ome[0]['axes']
    general, general_axes = general_transform(ome, root)
    if general is not None:
        mat = general @ mat
        out_axes = general_axes
    return mat, out_axes


def _time_index(axes):
    names, types = _axis_names(axes), _axis_types(axes)
    for i, (n, t) in enumerate(zip(names, types)):
        if t == 'time':
            return i
    return names.index('t') if 't' in names else None


def ome_time(ome, level=0, root=None):
    """Time step and offset (in seconds) of an OME-Zarr image.

    Read from the time row of the array -> world transformation.
    Returns `(None, None)` if there is no time axis.
    """
    mat, out_axes = vox2world_matrix(ome, level, root)
    i, o = _time_index(ome[0]['axes']), _time_index(out_axes)
    if i is None or o is None:
        return None, None
    unit = _axis_units(out_axes)[o]
    step = _convert_unit(float(mat[o, i]), unit)
    offset = _convert_unit(float(mat[o, -1]), unit)
    return step, offset


def _spatial_rows_cols(names, types=None):
    """Indices of the x, y, z axes (in that order) among `names`."""
    idx = [names.index(n) for n in 'xyz' if n in names]
    if len(idx) < 2 and types is not None:
        # unconventional names: use spatial axes, in reversed (zyx->xyz)
        # order, as OME-Zarr stores them slowest-first
        idx = [i for i, t in enumerate(types) if t == 'space'][::-1]
    return idx


def _extract_xyz(mat, out_axes, in_axes):
    """4x4 (x, y, z) sub-matrix of an N-D homogeneous matrix."""
    rows = _spatial_rows_cols(_axis_names(out_axes), _axis_types(out_axes))
    cols = _spatial_rows_cols(_axis_names(in_axes), _axis_types(in_axes))
    affine = np.eye(4)
    nr, nc = len(rows), len(cols)
    affine[:nr, :nc] = mat[np.ix_(rows, cols)]
    affine[:nr, -1] = mat[rows, -1]
    return affine


def level_to_level0(ome, level, root=None):
    """4x4 matrix mapping (x, y, z) voxels of `level` to voxels of level 0.

    Derived from each level's own transformation to the intrinsic
    coordinate system, so it is correct for any downsampling scheme
    (non-power-of-two factors, anisotropic factors, any offsets), not only
    for standard 2x binning.
    """
    if level == 0:
        return np.eye(4)
    mat = np.linalg.solve(dataset_matrix(ome, 0, root),
                          dataset_matrix(ome, level, root))
    axes = ome[0]['axes']
    return _extract_xyz(mat, axes, axes)


def _ome2affine(ome, level=0, root=None):
    """Build a 4x4 voxel-to-world affine from OME-Zarr axes/transformations.

    For 0.4/0.5, mirrors `nifti-zarr-py`'s `_ome2affine`: only the
    `x`/`y`/`z` axes contribute to the affine (channel/time axes are
    ignored here, matching the reference implementation).

    For 0.6, the dataset's own transformation (array -> intrinsic) is
    composed with the transformation from the intrinsic coordinate system
    to the preferred world coordinate system (the last one, see
    `general_transform`). Only the spatial part of the result is kept.
    """
    axes = ome[0]['axes']
    mat, out_axes = vox2world_matrix(ome, level, root)
    affine = _extract_xyz(mat, out_axes, axes)
    # convert to mm, row by row (= per output axis)
    rows = _spatial_rows_cols(_axis_names(out_axes), _axis_types(out_axes))
    units = _axis_units(out_axes)
    for i, r in enumerate(rows):
        affine[i] = _convert_unit(affine[i], units[r])
    affine[-1] = [0, 0, 0, 1]
    return affine


def axis_order(raw_ndim, ome):
    """Return the raw on-disk axis names, in the store's own order.

    Mirrors `nifti-zarr-py`'s `_zarr2nii.py` axis-order defaulting: when no
    OME axes metadata is present (a nifti-zarr store with an embedded
    header but no multiscale metadata), the nifti-zarr spec's storage
    convention is assumed -- axes in the reverse of standard NIfTI order.
    """
    if ome:
        return _axis_names(ome[0]['axes'])
    return list(('x', 'y', 'z', 'c', 't')[:raw_ndim][::-1])


def ome_permutation(names):
    """Permutation mapping the raw on-disk axis order (`names`) onto
    standard NIfTI x/y/z/t/c order.

    Mirrors `nifti-zarr-py`'s own axis-permutation logic in `_zarr2nii.py`
    exactly (`perm[i] = names.index(name)` for each NIfTI axis name in
    turn). Correct whenever every axis in `names` is one of x/y/z/t/c and
    every declared axis has a corresponding raw dimension -- true for the
    common case where OME axes metadata (or the nifti-zarr fallback order)
    covers exactly the store's own raw dimensions (see `ome_shape`, which
    can add synthetic size-1 t/c axes with no raw counterpart -- callers
    should verify the returned permutation's length against the raw and
    declared dimensionality before using it).
    """
    return tuple(names.index(name) for name in 'xyztc' if name in names)


def ome_shape(array_shape, ome):
    """Map an OME-Zarr array's raw shape onto standard x/y/z/t/c ordering."""
    names = _axis_names(ome[0]['axes'])
    shape_by_name = {name: array_shape[i] for i, name in enumerate(names)}
    shape = [shape_by_name.get(name, 1) for name in 'xyztc']
    # trim trailing singleton axes the store doesn't actually have, from
    # the least-significant (c, then t, then z, ...) end, matching the
    # reference implementation
    for name in reversed('xyztc'):
        if name not in names and len(shape) > 3:
            shape = shape[:-1]
        else:
            break
    return shape


def derive_header(array, ome, level=0, root=None):
    """Derive a NIfTI-equivalent header from an OME-Zarr array's own metadata.

    Parameters
    ----------
    array : zarr.Array
        The (finest, by convention) OME-Zarr array.
    ome : list or None
        OME-Zarr `multiscales` metadata (`ome[0]["axes"]`/`["datasets"]`), or
        `None` if the store carries no OME metadata at all.
    level : int, default=0
        Which dataset entry's `coordinateTransformations` to use.
    root : zarr.Group, optional
        Store root, to resolve transformation parameters stored as arrays.

    Returns
    -------
    header : nibabel.nifti1.Nifti1Header or nibabel.nifti2.Nifti2Header

    """
    NiftiHeader = Nifti2Header if any(d > 2 ** 15 for d in array.shape) else Nifti1Header
    header = NiftiHeader()

    if ome:
        affine = _ome2affine(ome, level, root)
        shape = ome_shape(array.shape, ome)
    else:
        affine = np.eye(4)
        shape = list(array.shape)

    header.set_data_shape(shape)
    header.set_data_dtype(array.dtype)
    header.set_qform(affine)
    header.set_sform(affine)
    header.set_xyzt_units('mm', 'sec')
    if ome:
        step, offset = ome_time(ome, level, root)
        if step is not None:
            zooms = list(header.get_zooms())
            if len(zooms) > 3:
                zooms[3] = abs(step)
                header.set_zooms(zooms)
            header['toffset'] = offset
    return header
