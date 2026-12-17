"""Sliding-window inference for fixed-input-size models.

Reproduces MONAI's `sliding_window_inference` as used by the reference
anatomix feature pipeline (gaussian blending), without depending on MONAI:
axes shorter than the window are zero-padded symmetrically, windows are
placed every `int(window * (1 - overlap))` voxels with a last window flush
with the far edge, and overlapping outputs are averaged with gaussian
weights.
"""
import math

import torch
from torch.nn import functional as F

__all__ = ['SlidingWindowRunner']


def _gaussian_1d(n, sigma, device, dtype):
    # sampled gaussian centred on the window centre, as in MONAI
    x = torch.arange(n, device=device, dtype=dtype) - (n - 1) / 2
    return torch.exp(-x ** 2 / (2 * sigma ** 2))


def _starts(size, window, stride):
    if size <= window:
        return [0]
    starts = list(range(0, size - window + 1, stride))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts


class SlidingWindowRunner:
    """Wrap a fixed-input-size model to accept any spatial shape.

    Parameters
    ----------
    model : callable
        Maps a `(B, C_in, window, window, window)` tensor to a
        `(B, C_out, window, window, window)` tensor.
    window : int
        The model's required spatial size, per axis.
    overlap : float, default=0.8
        Fraction of the window shared by adjacent windows.
    sw_batch : int, default=4
        Number of windows per forward pass.
    sigma : float or None, default=0.25
        Standard deviation of the gaussian blending weights, as a fraction
        of the window size. None blends with constant weights.

    """

    def __init__(self, model, window, overlap=0.8, sw_batch=4, sigma=0.25):
        self.model = model
        self.window = window
        self.overlap = overlap
        self.sw_batch = sw_batch
        self.sigma = sigma

    def _weight(self, device, dtype):
        if self.sigma is None:
            return torch.ones([self.window] * 3, device=device, dtype=dtype)
        w = _gaussian_1d(self.window, self.sigma * self.window, device, dtype)
        w = w[:, None, None] * w[None, :, None] * w[None, None, :]
        return w.clamp_min(max(float(w.min()), 1e-3))

    def __call__(self, x):
        """
        Parameters
        ----------
        x : (1, C_in, *spatial) tensor

        Returns
        -------
        (1, C_out, *spatial) tensor

        """
        window = self.window
        spatial = list(x.shape[2:])
        before = [max(window - s, 0) // 2 for s in spatial]
        after = [max(window - s, 0) - b for s, b in zip(spatial, before)]
        crop = [slice(b, b + s) for b, s in zip(before, spatial)]
        pad = [p for b, a in zip(reversed(before), reversed(after))
               for p in (b, a)]
        if any(pad):
            x = F.pad(x, pad)
        padded = list(x.shape[2:])

        stride = [window if s == window else
                  max(1, int(window * (1 - self.overlap))) for s in padded]
        starts = [_starts(s, window, st) for s, st in zip(padded, stride)]
        corners = [(i, j, k) for i in starts[0] for j in starts[1]
                   for k in starts[2]]

        weight = self._weight(x.device, x.dtype)
        out = norm = None
        for b in range(0, len(corners), self.sw_batch):
            batch = corners[b:b + self.sw_batch]
            tiles = torch.cat([
                x[..., i:i + window, j:j + window, k:k + window]
                for i, j, k in batch
            ])
            y = self.model(tiles)
            if out is None:
                out = x.new_zeros([1, y.shape[1], *padded])
                norm = x.new_zeros([1, 1, *padded])
            for (i, j, k), yy in zip(batch, y):
                sl = (Ellipsis, slice(i, i + window), slice(j, j + window),
                      slice(k, k + window))
                out[sl] += yy * weight
                norm[sl] += weight
        out /= norm
        return out[(Ellipsis, *crop)]
