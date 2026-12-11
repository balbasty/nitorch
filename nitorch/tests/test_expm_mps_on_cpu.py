"""On mps, the small matrix exponential runs on the CPU.

The Taylor loop of `_expm` tests a tensor value after every term; on mps each
test waits for all queued GPU work (about 14 waits per call, 6 ms per call).
"""
import pytest
import torch

from nitorch.core import _linalg_expm
from nitorch.spatial import affine_basis

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs mps')


def _rigid_problem(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rigid parameters (6,) and the 3D rigid basis (6, 4, 4) on device."""
    params = torch.tensor([0.02, -0.01, 0.03, 0.5, -0.3, 0.2], device=device)
    basis = affine_basis('rigid', 3, device=device)
    return params, basis


@needs_mps
def test_mps_expm_does_no_matmul_on_mps(monkeypatch) -> None:
    """Every matmul inside _expm runs on the CPU when the input is on mps."""
    devices = []
    original = torch.matmul

    def recording(a, b, *args, **kwargs):
        devices.append(a.device.type)
        return original(a, b, *args, **kwargs)

    monkeypatch.setattr(_linalg_expm.torch, 'matmul', recording)
    params, basis = _rigid_problem('mps')
    _linalg_expm._expm(params, basis, grad_X=True)
    assert devices != []
    assert set(devices) == {'cpu'}


@needs_mps
def test_mps_expm_returns_mps_tensors_equal_to_cpu() -> None:
    """Outputs come back on mps with the dtype of the input, equal to the CPU result."""
    params, basis = _rigid_problem('mps')
    affine, grad = _linalg_expm._expm(params, basis, grad_X=True)
    params_cpu, basis_cpu = _rigid_problem('cpu')
    affine_cpu, grad_cpu = _linalg_expm._expm(params_cpu, basis_cpu, grad_X=True)
    assert affine.device.type == 'mps' and grad.device.type == 'mps'
    assert affine.dtype == params.dtype
    assert torch.equal(affine.cpu(), affine_cpu)
    assert torch.equal(grad.cpu(), grad_cpu)


def test_cpu_expm_matches_rotation_by_hand() -> None:
    """A rotation in the x-y plane gives a cos/sin block (checked by hand)."""
    basis = affine_basis('rigid', 3).to(torch.float64)
    params = torch.zeros(6, dtype=torch.float64)
    xy_rotation_index = 3       # rigid basis: 3 translations, then rotations xy, xz, yz
    params[xy_rotation_index] = 0.3
    affine = _linalg_expm._expm(params, basis)
    angle = 0.3 / 2 ** 0.5      # the basis matrices are scaled by 1/sqrt(2)
    c = torch.cos(torch.tensor(angle, dtype=torch.float64))
    s = torch.sin(torch.tensor(angle, dtype=torch.float64))
    expected = torch.tensor([[c, s], [-s, c]], dtype=torch.float64)
    assert torch.allclose(affine[:2, :2], expected, atol=1e-12)
