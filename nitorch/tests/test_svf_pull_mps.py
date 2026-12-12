"""On mps, the svf pull (linear, dft boundary) goes through torch grid_sample.

The general grid_pull launches many small kernels on mps; grid_sample does the
same trilinear interpolation in one kernel (exp_backward at 61x73x61: 167 ms
against 76 ms per call).
"""
import pytest
import torch

from nitorch import spatial
from nitorch.spatial import _svf

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs mps')
SHAPE = (6, 7, 5)


def _field(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Return a random (*shape, 3) float32 field on the CPU."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, 3, generator=generator)


@needs_mps
def test_mps_pull_does_not_call_grid_pull(monkeypatch) -> None:
    """The mps path for linear + dft never reaches the general grid_pull."""
    calls = []
    original = _svf.grid_pull

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_svf, 'grid_pull', counting)
    vel = _field(SHAPE, 0).to('mps')
    grid = spatial.identity_grid(SHAPE, device='mps') + vel
    _svf._pull_vel(vel, grid, bound='dft', interpolation='linear')
    assert calls == []


@needs_mps
def test_mps_pull_integer_shift_is_a_circular_roll() -> None:
    """Shifting every sample by +1 voxel along x (with wrap) equals roll by -1."""
    vel = _field(SHAPE, 1).to('mps')
    grid = spatial.identity_grid(SHAPE, device='mps')
    grid[..., 0] += 1
    out = _svf._pull_vel(vel, grid, bound='dft', interpolation='linear')
    expected = torch.roll(vel, shifts=-1, dims=0)
    assert torch.allclose(out, expected, atol=1e-5)


@needs_mps
def test_mps_pull_half_shift_wraps_at_upper_edge() -> None:
    """At x = n - 0.5 the value is the mean of the last and the first slice."""
    vel = _field(SHAPE, 2).to('mps')
    grid = spatial.identity_grid(SHAPE, device='mps')
    grid[..., 2] += 0.5
    out = _svf._pull_vel(vel, grid, bound='dft', interpolation='linear')
    last = SHAPE[2] - 1
    expected = 0.5 * (vel[:, :, last] + vel[:, :, 0])
    assert torch.allclose(out[:, :, last], expected, atol=1e-5)


@needs_mps
@pytest.mark.parametrize('scale', [0.5, 3.0, 20.0])
def test_mps_pull_matches_cpu_pull(scale: float) -> None:
    """Random large displacements (several periods) give the CPU result."""
    vel = _field(SHAPE, 3)
    grid = spatial.identity_grid(SHAPE) + scale * _field(SHAPE, 4)
    reference = _svf._pull_vel(vel, grid, bound='dft', interpolation='linear')
    out = _svf._pull_vel(vel.to('mps'), grid.to('mps'),
                         bound='dft', interpolation='linear')
    assert torch.allclose(out.cpu(), reference, atol=2e-5)


@needs_mps
def test_mps_pull_broadcasts_batch() -> None:
    """A batched grid with an unbatched field pulls the same field each time."""
    vel = _field(SHAPE, 5)
    grid = spatial.identity_grid(SHAPE)[None] + torch.stack([_field(SHAPE, 6), _field(SHAPE, 7)])
    reference = _svf._pull_vel(vel, grid, bound='dft', interpolation='linear')
    out = _svf._pull_vel(vel.to('mps'), grid.to('mps'),
                         bound='dft', interpolation='linear')
    assert out.shape == reference.shape
    assert torch.allclose(out.cpu(), reference, atol=2e-5)


@needs_mps
def test_mps_exp_backward_matches_cpu() -> None:
    """exp_backward with gradient and Hessian on mps matches the CPU."""
    vel = 2 * _field(SHAPE, 8)
    grad = _field(SHAPE, 9)
    hess = torch.rand(*SHAPE, 6, generator=torch.Generator().manual_seed(10))
    hess[..., :3] += 1
    ref_grad, ref_hess = spatial.exp_backward(vel, grad, hess, steps=8)
    out_grad, out_hess = spatial.exp_backward(vel.to('mps'), grad.to('mps'),
                                              hess.to('mps'), steps=8)
    assert torch.allclose(out_grad.cpu(), ref_grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(out_hess.cpu(), ref_hess, rtol=1e-4, atol=1e-4)
