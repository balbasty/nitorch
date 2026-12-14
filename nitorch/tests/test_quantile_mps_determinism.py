"""`utils.quantile(bins=...)` built its histogram with a linear push using
float atomics on mps. The order of the additions changed from call to call,
so the upper quantile used by `rescale_image` changed in the last bits, and
a registration of the same two images gave different results (fields up to
15 voxels apart).
"""
import pytest
import torch

from nitorch.core import utils

mps_backend = getattr(torch.backends, 'mps', None)
pytestmark = pytest.mark.skipif(
    mps_backend is None or not mps_backend.is_available(),
    reason='needs the Apple GPU (mps)')


def test_quantile_with_bins_is_repeatable_on_mps_and_equals_the_host():
    generator = torch.Generator().manual_seed(7)
    image = (1000 * torch.rand(1, 120, 150, 130, generator=generator)).float()
    expected = utils.quantile(image, (0.0, 0.95), dim=range(-3, 0), keepdim=True, bins=1024)
    on_mps = image.to('mps')
    for _ in range(5):
        actual = utils.quantile(on_mps, (0.0, 0.95), dim=range(-3, 0), keepdim=True, bins=1024)
        assert torch.equal(actual.cpu(), expected)
