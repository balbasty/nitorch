"""Smoothing, convolution and padding (batches of volumes on CPU,
channel layout of `spatial.conv`, cropping, DST bounds).

`spatial.smooth` on a batch of volumes used to be several times slower per
volume than on each volume separately: torch's batched convolution with a
single-channel kernel is slow on CPU, and `pad` gathered through a full
N-D index grid. The results must be the same as volume by volume.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nitorch import spatial
from nitorch.core import utils, bounds


@pytest.fixture(params=[1, 4])
def threads(request):
    old = torch.get_num_threads()
    torch.set_num_threads(request.param)
    yield request.param
    torch.set_num_threads(old)


@pytest.mark.parametrize('bound', ['dct2', 'dct1', 'dft', 'replicate', 'zero'])
@pytest.mark.parametrize('shape, dim', [((5, 40, 40, 40), 3),
                                        ((3, 2, 9, 10, 11), 3),
                                        ((7, 50, 60), 2), ((4, 100), 1)])
def test_smooth_batch_equals_volume_by_volume(threads, bound, shape, dim):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0),
                    dtype=torch.double)
    for fwhm in (1., 2.5):
        out = spatial.smooth(x, fwhm=[fwhm] * dim, dim=dim, bound=bound)
        flat = x.reshape([-1, *shape[-dim:]])
        ref = torch.stack([spatial.smooth(v, fwhm=[fwhm] * dim, dim=dim,
                                          bound=bound) for v in flat])
        assert out.shape == x.shape
        assert torch.allclose(out, ref.reshape(shape), rtol=0, atol=1e-12)


def test_smooth_batch_stride():
    x = torch.randn(4, 20, 21, 22, dtype=torch.double)
    out = spatial.smooth(x, fwhm=2, dim=3, stride=2)
    ref = torch.stack([spatial.smooth(v, fwhm=2, dim=3, stride=2) for v in x])
    assert torch.allclose(out, ref, atol=1e-12)


def test_conv_single_channel_batch(threads):
    x = torch.randn(6, 30, 31, 32, dtype=torch.double)
    k = torch.randn(5, 1, 3, dtype=torch.double)
    for bound in ('zero', 'dct2'):
        out = spatial.conv(3, x, k, padding='same', bound=bound)
        ref = torch.stack([spatial.conv(3, v, k, padding='same', bound=bound)
                           for v in x])
        assert torch.allclose(out, ref, atol=1e-12)
    # multi-channel kernels keep the batched path
    x = torch.randn(3, 2, 10, 10, 10, dtype=torch.double)
    k = torch.randn(2, 2, 3, 3, 3, dtype=torch.double)
    out = spatial.conv(3, x, k, padding='same')
    ref = F.conv3d(x, k.transpose(0, 1), padding=1)
    assert torch.allclose(out, ref, atol=1e-12)


def test_conv_channel_layout():
    # kernel layout: (channel_in [// groups], channel_out, *kernel_size)
    x = torch.randn(3, 2, 10, 11, dtype=torch.double)
    k = torch.randn(2, 5, 3, 3, dtype=torch.double)        # 2 in -> 5 out
    b = torch.randn(5, dtype=torch.double)
    out = spatial.conv(2, x, k, bias=b, padding='same')
    assert out.shape == (3, 5, 10, 11)
    ref = F.conv2d(x, k.transpose(0, 1), b, padding=1)
    assert torch.allclose(out, ref, atol=1e-12)
    # output channel `o` only depends on the kernels k[:, o]
    ref0 = sum(spatial.conv(2, x[:, i], k[i, 0], padding='same')
               for i in range(2)) + b[0]
    assert torch.allclose(out[:, 0], ref0, atol=1e-12)
    # groups: 4 input channels, 2 groups -> kernel (2, 6), 3 outputs/group
    x = torch.randn(2, 4, 9, 9, dtype=torch.double)
    k = torch.randn(2, 6, 3, 3, dtype=torch.double)
    out = spatial.conv(2, x, k, padding='same', groups=2)
    ref = F.conv2d(x, k.transpose(0, 1), padding=1, groups=2)
    assert out.shape == (2, 6, 9, 9) and torch.allclose(out, ref, atol=1e-12)
    with pytest.raises(ValueError):
        spatial.conv(2, x, torch.randn(2, 5, 3, 3), groups=2)   # 5 % 2
    with pytest.raises(ValueError):
        spatial.conv(2, x, torch.randn(3, 6, 3, 3), groups=2)   # 3*2 != 4


NUMPY_MODES = {'dct2': 'symmetric', 'dct1': 'reflect', 'replicate': 'edge',
               'dft': 'wrap', 'zero': 'constant'}


@pytest.mark.parametrize('bound', list(NUMPY_MODES))
def test_pad_matches_numpy(bound):
    x = torch.randn(2, 5, 6, 7, dtype=torch.double)
    for pre, post in [((0, 2, 3, 1), (0, 1, 0, 4)), ((0, 0, 0, 0), (0, 0, 0, 3)),
                      ((0, 4, 0, 0), (0, 0, 0, 0))]:
        pads = [q for pair in zip(pre, post) for q in pair]
        out = utils.pad(x, pads, bound)
        ref = np.pad(x.numpy(), list(zip(pre, post)), mode=NUMPY_MODES[bound])
        assert torch.equal(out, torch.as_tensor(ref)), (bound, pre, post)
    # cropping (negative padding), possibly with padding elsewhere
    out = utils.pad(x, [0, 0, -1, -2, 1, 0], bound)
    ref = np.pad(x.numpy()[:, :, 1:-2], [(0, 0)] * 3 + [(1, 0)],
                 mode=NUMPY_MODES[bound])
    assert torch.equal(out, torch.as_tensor(ref))
    out = utils.pad(x, [-1, 2, 3], bound, side='both')
    ref = np.pad(x.numpy()[:, 1:-1], [(0, 0), (0, 0), (2, 2), (3, 3)],
                 mode=NUMPY_MODES[bound])
    assert torch.equal(out, torch.as_tensor(ref))
    # no padding: a copy
    out = utils.pad(x, [0, 0], bound)
    assert torch.equal(out, x) and out.data_ptr() != x.data_ptr()


def test_pad_mixed_bounds():
    x = torch.randn(4, 5, 6, dtype=torch.double)
    out = utils.pad(x, [1, 2, 3], ['zero', 'dct2', 'dst2'], side='both')
    assert out.shape == (6, 9, 12)
    assert torch.equal(out[1:-1, 2:-2, 3:-3], x)
    assert (out[0] == 0).all()                           # zero
    assert torch.equal(out[1:-1, 1, 3:-3], x[:, 0])      # dct2 (symmetric)
    assert torch.equal(out[1:-1, 2:-2, 2], -x[:, :, 0])  # dst2 (antisymmetric)


@pytest.mark.parametrize('n', [1, 2, 5, 6])
@pytest.mark.parametrize('name', ['dst1', 'dst2'])
def test_dst_bounds(name, n):
    # sine transforms: antisymmetric extensions (in-range sign is 1)
    x = torch.randn(n, dtype=torch.double)

    def ref(i):
        if name == 'dst1':
            period = 2 * (n + 1)
            j = i % period
            return x[j] if j < n else 0. if j in (n, period - 1) else -x[2 * n - j]
        if n == 1:
            return x[0]
        j = i % (2 * n)
        return x[j] if j < n else -x[2 * n - 1 - j]
    index = torch.arange(-3 * n - 4, 4 * n + 5)
    expected = torch.stack([torch.as_tensor(ref(int(i)), dtype=x.dtype)
                            for i in index])
    for fn in (getattr(bounds, name), getattr(bounds, name + '_')):
        i, s = fn(index.clone(), n)
        assert torch.equal(x[i] * s, expected), fn.__name__
    for i in index.tolist():
        j, s = getattr(bounds, name)(i, n)
        assert float(x[j]) * s == float(ref(i))
