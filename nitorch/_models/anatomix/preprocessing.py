"""Input/output conventions of the reference anatomix feature pipeline.

anatomix networks were trained on intensities min-max scaled to [0, 1], and
the reference pipeline (``anatomix.registration...features``) additionally
extracts features on an isotropic grid and L2-normalizes them per voxel.
"""
from torch.nn import functional as F

__all__ = ['minmax_normalize', 'isotropic_shape', 'normalize_features',
           'run_isotropic']

#: Default intensity percentiles clipped at before min-max scaling.
DEFAULT_CLIP = (0.05, 99.5)


def _percentile(x, q):
    x = x.reshape(-1)
    k = int(round(float(q) / 100 * (x.numel() - 1))) + 1
    return x.kthvalue(k).values


def minmax_normalize(x, clip=DEFAULT_CLIP):
    """Clip intensities at two percentiles, then scale them to [0, 1].

    Parameters
    ----------
    x : tensor
        Intensities. All voxels are used to compute the percentiles.
    clip : (float, float) or None
        Lower and upper percentiles, in [0, 100]. None uses the minimum
        and maximum.

    Returns
    -------
    tensor
        Intensities in [0, 1].

    """
    x = x.float()
    if clip is None:
        lo, hi = x.min(), x.max()
    else:
        lo, hi = (_percentile(x, q) for q in clip)
    if not hi > lo:
        raise ValueError(
            f"Cannot min-max normalize: intensity range is empty after "
            f"clipping at percentiles {clip} ({float(lo)} -> {float(hi)})."
        )
    return (x.clamp(lo, hi) - lo) / (hi - lo)


def isotropic_shape(shape, voxel_size):
    """Shape on the finest-spacing grid, keeping voxel-centre endpoints."""
    voxel_size = [float(v) for v in voxel_size]
    target = min(voxel_size)
    return tuple(int(round((n - 1) * v / target)) + 1
                 for n, v in zip(shape, voxel_size))


def run_isotropic(fn, volume, voxel_size=None):
    """Apply `fn` on an isotropic resampling of `volume`, then resample back.

    Parameters
    ----------
    fn : callable
        Maps a `(1, 1, *spatial)` tensor to a `(1, C, *spatial)` tensor.
    volume : (1, 1, *spatial) tensor
    voxel_size : sequence of float, optional
        Voxel size of `volume`. If None, `fn` is applied directly.

    Returns
    -------
    (1, C, *spatial) tensor

    """
    shape = tuple(volume.shape[2:])
    if voxel_size is None:
        return fn(volume)
    iso_shape = isotropic_shape(shape, voxel_size)
    if iso_shape == shape:
        return fn(volume)
    volume = F.interpolate(volume, size=iso_shape, mode='trilinear',
                           align_corners=True)
    feats = fn(volume)
    return F.interpolate(feats, size=shape, mode='trilinear',
                         align_corners=True)


def normalize_features(feats, method='l2'):
    """Normalize each voxel's feature vector across channels.

    Parameters
    ----------
    feats : (B, C, *spatial) tensor
    method : {'l2', 'none'} or None

    """
    if method == 'l2':
        return F.normalize(feats, p=2, dim=1, eps=1e-12)
    if method in ('none', None):
        return feats
    raise ValueError(
        f"feature_normalization must be 'l2' or 'none', got {method!r}.")
