"""`_rotate_grad` with a left affine and no dense field, on mps: the
per-voxel product `A' g` of a 3x3 matrix with the spatial gradient runs in
the affine Metal kernel (zero translation) instead of a torch matmul.

It must equal the torch code (`linalg.matvec(A.T, g)`) up to float32 rounding.
"""
import pytest
import torch

from nitorch.core import linalg
from nitorch.spatial import _metal_affine
from nitorch.tools.registration import objects

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

RELATIVE_TOLERANCE = 1e-5
SHAPES = [(5, 6, 7), (1, 5, 6, 7), (1, 1, 1), (9, 1, 3), (31, 3, 2)]


def random_inputs(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    affine = torch.eye(4)
    affine[:3, :3] += 0.3 * torch.randn(3, 3, generator=generator)
    affine[:3, 3] = torch.randn(3, generator=generator)
    grad = torch.randn(*shape, 3, generator=generator)
    return affine.to('mps'), grad.to('mps')


def reference(affine, grad):
    affine, grad = affine.cpu().double(), grad.cpu().double()
    return torch.einsum('ij,...i->...j', affine[:3, :3], grad)


def relative_difference(actual, expected):
    expected = expected.cpu().double()
    return ((actual.cpu().double() - expected).abs().max()
            / expected.abs().max()).item()


@pytest.mark.parametrize('shape', SHAPES)
def test_kernel_equals_reference_and_torch_code(shape):
    affine, grad = random_inputs(shape)
    out = objects._rotate_grad(grad, affine)
    assert out.shape == grad.shape and out.dtype == torch.float32
    assert relative_difference(out, reference(affine, grad)) < RELATIVE_TOLERANCE
    torch_out = linalg.matvec(affine[:3, :3].transpose(-1, -2), grad)
    assert relative_difference(out, torch_out) < RELATIVE_TOLERANCE


def test_the_kernel_is_used(monkeypatch):
    calls = []
    original = _metal_affine.affine_matvec_metal
    monkeypatch.setattr(_metal_affine, 'affine_matvec_metal',
                        lambda *args: calls.append(1) or original(*args))
    affine, grad = random_inputs((4, 5, 6))
    objects._rotate_grad(grad, affine)
    assert calls == [1]


def test_cpu_path_unchanged():
    affine, grad = random_inputs((4, 5, 6))
    out = objects._rotate_grad(grad.cpu(), affine.cpu())
    expected = linalg.matvec(affine.cpu()[:3, :3].transpose(-1, -2), grad.cpu())
    assert torch.equal(out, expected)


def test_dense_field_path_unchanged():
    affine, grad = random_inputs((6, 6, 6))
    dense = 0.1 * torch.randn(6, 6, 6, 3, device='mps')
    out = objects._rotate_grad(grad, affine, dense)
    assert out.shape == grad.shape
    assert torch.isfinite(out).all()
