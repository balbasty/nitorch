"""utils.quantile with bins= must give the same bits on mps every time."""
import pytest
import torch

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())


@pytest.mark.skipif(not has_mps, reason='needs mps')
def test_quantile_with_bins_is_repeatable_on_mps_and_equals_the_host():
    """The histogram of `quantile` was a float-atomics push on mps: the upper
    quantile of a 7-million-voxel image changed in the last bits from call to
    call, and with it a whole registration."""
    from nitorch.core import utils
    generator = torch.Generator().manual_seed(7)
    image = (1000 * torch.rand(1, 120, 150, 130, generator=generator)).float()
    expected = utils.quantile(image, (0.0, 0.95), dim=range(-3, 0), keepdim=True, bins=1024)
    on_mps = image.to('mps')
    for _ in range(5):
        actual = utils.quantile(on_mps, (0.0, 0.95), dim=range(-3, 0), keepdim=True, bins=1024)
        assert torch.equal(actual.cpu(), expected)
