import os
import numpy as np
import torch
from ..mapping import MappedFile, AccessType


class PointCloudReadError(RuntimeError):
    """Raised when a file cannot be read as a point cloud"""
    pass


class PointCloudWriteError(RuntimeError):
    """Raised when a point cloud cannot be written in a format"""
    pass


def _to_numpy(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _numpy_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return torch.empty([], dtype=dtype).numpy().dtype
    return np.dtype(dtype)


def _torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    return torch.from_numpy(np.empty([0], dtype=np.dtype(dtype))).dtype


def _cast(x, dtype=None, device=None, numpy=False):
    """Cast a numpy array to the requested (numpy or torch) type."""
    x = np.asarray(x)
    if numpy:
        return np.asarray(x, dtype=_numpy_dtype(dtype or x.dtype))
    dtype = _torch_dtype(dtype or x.dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)


def _apply_affine(affine, points):
    """Apply a (4, 4) numpy affine to (N, 3) numpy points (in float64)."""
    affine = np.asarray(affine, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if np.array_equal(affine, np.eye(4)):
        return points
    return points @ affine[:3, :3].T + affine[:3, 3]


def _as_points(points):
    """Convert input points to a (N, 3) numpy array."""
    points = _to_numpy(points)
    if points.ndim == 0 or points.shape[-1] != 3:
        raise ValueError(f'Expected points with shape (N, 3) but got '
                         f'{tuple(points.shape)}')
    return points.reshape([-1, 3])


class MappedPointCloud(MappedFile):
    """A set of 3D points (with optional per-point scalars) stored on disk.

    Conventions
    -----------
    * `data()` returns the coordinates as they are stored on disk.
    * `fdata()` returns world (RAS, mm) coordinates.
    * `affine` maps stored coordinates to world coordinates, i.e.
      `fdata() == affine[:3, :3] @ data() + affine[:3, 3]`.
    * `scalars()` returns per-point values, as `(N, [K])` arrays.

    Point clouds are small, so implementations load everything in
    memory at map time. The in-memory representation is:
    * `_points`   : (N, 3) np.ndarray, stored coordinates
    * `_affine`   : (4, 4) np.ndarray, stored-to-world transform
    * `_scalars`  : dict[str, (N, [K]) np.ndarray]
    * `_metadata` : dict, format-specific metadata
    Implementations must define `_load(file_like)` (which fills these
    attributes) and `_write(file_like, world, affine, scalars, metadata)`.
    """

    readable: AccessType = AccessType.Full
    writable: AccessType = AccessType.Full
    FailedReadError = PointCloudReadError
    FailedWriteError = PointCloudWriteError

    @classmethod
    def possible_extensions(cls):
        """List all possible extensions"""
        return tuple()

    @classmethod
    def sniff(cls, file_like):
        if isinstance(file_like, (str, os.PathLike)):
            base, ext = os.path.splitext(str(file_like))
            if ext.lower() == '.gz':
                base, ext = os.path.splitext(base)
            return ext.lower() in cls.possible_extensions()
        return True

    def __init__(self, file_like=None, mode='r', keep_open=False):
        """

        Parameters
        ----------
        file_like : str or file object or MappedPointCloud
            File to map
        mode : {'r', 'r+'}, default='r'
            Only used to decide whether `save()` (without a filename)
            is allowed to overwrite the file.
        keep_open : bool, default=False
            Does nothing (point clouds are fully loaded in memory).
        """
        self.mode = mode
        self.keep_open = False
        self.filename = None
        self._points = np.zeros([0, 3])
        self._affine = np.eye(4)
        self._scalars = {}
        self._metadata = {}
        if isinstance(file_like, MappedPointCloud):
            self._points = file_like._points.copy()
            self._affine = file_like._affine.copy()
            self._scalars = {k: v.copy() for k, v in file_like._scalars.items()}
            self._metadata = dict(file_like._metadata)
        elif file_like is not None:
            self.filename = file_like
            try:
                self._load(file_like)
            except self.FailedReadError:
                raise
            except Exception as e:
                raise self.FailedReadError(
                    f'Could not read {file_like} as a {type(self).__name__}: '
                    f'{type(e).__name__}: {e}') from e

    def _load(self, file_like):
        raise NotImplementedError

    @classmethod
    def _write(cls, file_like, world, affine, scalars, metadata):
        raise NotImplementedError

    def __len__(self):
        return len(self._points)

    def __str__(self):
        return '{}(n={}, scalars={})'.format(
            type(self).__name__, len(self), list(self._scalars.keys()))

    __repr__ = __str__

    @property
    def shape(self):
        return torch.Size([len(self), 3])

    @property
    def dtype(self):
        """Data type of the stored coordinates"""
        return self._points.dtype

    @property
    def affine(self):
        """Stored-to-world (RAS, mm) transformation matrix, (4, 4) tensor"""
        return torch.as_tensor(self._affine, dtype=torch.double)

    def fdata(self, dtype=None, device=None, numpy=False):
        """Load world (RAS, mm) coordinates.

        Parameters
        ----------
        dtype : torch.dtype or np.dtype, default=torch.get_default_dtype()
        device : torch.device, optional
        numpy : bool, default=False

        Returns
        -------
        points : (N, 3) tensor or array
        """
        dtype = dtype or torch.get_default_dtype()
        world = _apply_affine(self._affine, self._points)
        return _cast(world, dtype, device, numpy)

    def data(self, dtype=None, device=None, numpy=False):
        """Load coordinates as stored on disk.

        Parameters
        ----------
        dtype : torch.dtype or np.dtype, default=on-disk type
        device : torch.device, optional
        numpy : bool, default=False

        Returns
        -------
        points : (N, 3) tensor or array
        """
        return _cast(self._points, dtype, device, numpy)

    def scalars(self, dtype=None, device=None, numpy=False, keys=None):
        """Load the scalars associated with each point.

        Parameters
        ----------
        dtype : torch.dtype or np.dtype, default=on-disk type
        device : torch.device, optional
        numpy : bool, default=False
        keys : [list of] str, optional
            Keys to load. Default: all.

        Returns
        -------
        scalars : [dict of] (N, [K]) tensor or array
            If `keys` is a string, return the scalars directly.
            Else, return a dictionary mapping keys to scalars.
        """
        keys = keys or list(self._scalars.keys())
        if isinstance(keys, str):
            return _cast(self._scalars[keys], dtype, device, numpy)
        return {key: _cast(self._scalars[key], dtype, device, numpy)
                for key in keys}

    def metadata(self, keys=None):
        """Read additional (format-specific) metadata.

        Parameters
        ----------
        keys : sequence of str, optional
            List of metadata keys to read. Default: all.

        Returns
        -------
        dict
        """
        meta = dict(self._metadata)
        meta['affine'] = self.affine
        meta['format'] = type(self).__name__
        if keys is not None:
            if isinstance(keys, str):
                keys = [keys]
            meta = {key: meta.get(key, None) for key in keys}
        return meta

    def set_fdata(self, points):
        """Set world (RAS, mm) coordinates (in memory only).

        Coordinates are converted to the stored space using `affine`.
        """
        points = _as_points(points)
        if not np.array_equal(self._affine, np.eye(4)):
            points = _apply_affine(np.linalg.inv(self._affine), points)
        self._points = points
        return self

    def set_data(self, points):
        """Set stored coordinates (in memory only)."""
        self._points = _as_points(points)
        return self

    def set_scalars(self, scalars=None, **kwargs):
        """Set (or add) per-point scalars (in memory only).

        Parameters
        ----------
        scalars : dict[str, (N, [K]) tensor or array], optional
        **kwargs : (N, [K]) tensor or array
        """
        scalars = dict(scalars or {})
        scalars.update(kwargs)
        for key, val in scalars.items():
            val = _to_numpy(val)
            if len(val) != len(self):
                raise ValueError(f'Scalar "{key}" has {len(val)} elements '
                                 f'but there are {len(self)} points')
            self._scalars[key] = val
        return self

    def set_metadata(self, **meta):
        """Set metadata (in memory only). `affine` and `scalars` are
        handled specially; other keys are format-specific."""
        if 'affine' in meta:
            self._affine = _to_numpy(meta.pop('affine')).astype(np.float64)
        if 'scalars' in meta:
            self.set_scalars(meta.pop('scalars'))
        self._metadata.update(meta)
        return self

    def save(self, file_like=None, **meta):
        """Save the point cloud to disk.

        Parameters
        ----------
        file_like : str or file object, default=self.filename
        **meta : dict
            Additional metadata to set before saving.

        Returns
        -------
        self
        """
        if file_like is None:
            if self.filename is None:
                raise ValueError('No filename provided')
            if 'r+' not in self.mode and 'w' not in self.mode:
                raise PermissionError('File mapped in read-only mode')
            file_like = self.filename
        self.set_metadata(**meta)
        type(self).savef_new(self, file_like)
        return self

    def savef(self, *args, **kwargs):
        """Alias for `save`."""
        return self.save(*args, **kwargs)

    @classmethod
    def _prepare(cls, points, like=None, meta=None, is_world=True):
        """Gather world points, affine, scalars and metadata to write."""
        metadata = {}
        affine = np.eye(4)
        scalars = {}
        dtype = None
        if isinstance(like, MappedPointCloud):
            metadata.update(like.metadata())
        if isinstance(points, MappedPointCloud):
            metadata.update(points.metadata())
            scalars.update(points._scalars)
            dtype = points.dtype
            points = points.fdata(dtype=np.float64, numpy=True)
            is_world = True
        else:
            points = _as_points(points)
            dtype = points.dtype
        metadata.update(meta or {})
        metadata.pop('format', None)
        affine = metadata.pop('affine', affine)
        affine = np.eye(4) if affine is None else _to_numpy(affine)
        affine = affine.astype(np.float64)
        scalars.update(metadata.pop('scalars', None) or {})
        scalars = {k: _to_numpy(v) for k, v in scalars.items()}
        for key, val in scalars.items():
            if len(val) != len(points):
                raise ValueError(f'Scalar "{key}" has {len(val)} elements '
                                 f'but there are {len(points)} points')
        if metadata.get('dtype', None) is None:
            if dtype is None or not np.issubdtype(dtype, np.floating):
                dtype = np.float32
            metadata['dtype'] = dtype
        metadata['dtype'] = _numpy_dtype(metadata['dtype'])
        if not is_world:
            points = _apply_affine(affine, points)
        return points, affine, scalars, metadata

    @classmethod
    def save_new(cls, points, file_like, like=None, casting='unsafe', **meta):
        """Save a new point cloud to disk in the `cls` format.

        Parameters
        ----------
        points : MappedPointCloud or (N, 3) tensor or array
            Points to write, in stored space (i.e., `affine` is applied
            to obtain world coordinates). If a `MappedPointCloud`,
            its world coordinates, affine, scalars and metadata are used.
        file_like : str or file object
            Target file
        like : MappedPointCloud, optional
            Template. Its metadata fields are copied unless they are
            overwritten by `meta`.
        casting : str
            Unused (kept for API compatibility with `io.save`).
        **meta : dict
            Metadata: `affine` (stored-to-world), `scalars` (dict),
            `dtype`, and format-specific keys.
        """
        world, affine, scalars, metadata = cls._prepare(
            points, like, meta, is_world=False)
        cls._write(file_like, world, affine, scalars, metadata)

    @classmethod
    def savef_new(cls, points, file_like, like=None, **meta):
        """Save a new point cloud to disk in the `cls` format.

        Same as `save_new`, except that input points are world
        (RAS, mm) coordinates. If an `affine` is provided, the
        coordinates are stored in the space that it maps from
        (for formats that support it).
        """
        world, affine, scalars, metadata = cls._prepare(
            points, like, meta, is_world=True)
        cls._write(file_like, world, affine, scalars, metadata)
