"""The Marquardt term of the Gauss-Newton optimisers on mps
(`_metal_marquardt`): one Metal kernel for
`hess[..., :3] += tiny * max(|hess[..., :3]|)`, bit-identical to the torch
code, with NaN kept as `max` keeps it."""
import pytest
import torch

from nitorch.spatial import _metal_marquardt
from nitorch.tools.registration.optim.newton import GridCG

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')


def torch_way(hess, tiny, dim=3):
    maj = hess[..., :dim].abs().max(-1, True).values
    hess[..., :dim].add_(maj, alpha=tiny)
    return hess


def random_hessian(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    scale = 10.0 ** torch.randint(-6, 6, shape, generator=generator).float()
    return (torch.randn(*shape, generator=generator) * scale).to('mps')


@pytest.mark.parametrize('shape', [(5, 6, 7, 6), (16, 19, 16, 6), (4, 4, 4, 3),
                                   (31, 3, 2, 6), (1, 1, 1, 6), (2, 4, 3, 2, 6)])
@pytest.mark.parametrize('tiny', [1e-5, 0.3])
def test_kernel_is_bit_identical_to_the_torch_code(shape, tiny):
    hess = random_hessian(shape)
    expected = torch_way(hess.clone(), tiny)
    actual = _metal_marquardt.add_marquardt_(hess.clone(), tiny)
    assert torch.equal(actual, expected)


def test_nan_in_the_diagonal_spreads_over_the_diagonal_like_max():
    hess = random_hessian((4, 4, 4, 6))
    hess[1, 2, 3, 1] = float('nan')
    expected = torch_way(hess.clone(), 1e-5)
    actual = _metal_marquardt.add_marquardt_(hess.clone(), 1e-5)
    assert torch.equal(actual.isnan(), expected.isnan())
    assert torch.equal(torch.nan_to_num(actual, nan=7.0), torch.nan_to_num(expected, nan=7.0))


def test_the_off_diagonal_is_left_alone():
    hess = random_hessian((4, 5, 6, 6))
    actual = _metal_marquardt.add_marquardt_(hess.clone(), 1e-5)
    assert torch.equal(actual[..., 3:], hess[..., 3:])


def test_can_use_refuses_other_cases():
    hess = random_hessian((4, 5, 6, 6))
    assert _metal_marquardt.can_use(hess, 3)
    assert not _metal_marquardt.can_use(hess, 2)
    assert not _metal_marquardt.can_use(hess.cpu(), 3)
    assert not _metal_marquardt.can_use(hess.cpu().double(), 3)
    offset_view = hess[1:]
    assert offset_view.is_contiguous() and offset_view.storage_offset() != 0
    assert not _metal_marquardt.can_use(offset_view, 3)
    assert not _metal_marquardt.can_use(hess.transpose(0, 1), 3)
    assert not _metal_marquardt.can_use(hess[..., :2], 3)


def test_optimiser_uses_the_kernel_and_the_torch_path_gives_the_same(monkeypatch):
    hess = random_hessian((6, 5, 4, 6))
    grad = torch.randn(6, 5, 4, 3, device='mps')
    optimiser = GridCG(marquardt=True)
    calls = []
    original = _metal_marquardt.add_marquardt_
    monkeypatch.setattr(_metal_marquardt, 'add_marquardt_',
                        lambda *args: calls.append(1) or original(*args))
    _, with_kernel = optimiser._add_marquardt(grad, hess.clone(), 1e-5)
    monkeypatch.setattr(_metal_marquardt, 'ENABLED', False)
    _, without = optimiser._add_marquardt(grad, hess.clone(), 1e-5)
    assert calls == [1]
    assert torch.equal(with_kernel, without)
