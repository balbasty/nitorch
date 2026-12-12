"""The dot product of long vectors on mps.

`torch.dot` on mps sometimes returns a wrong value (off by hundreds, on sums
of about 4000) for vectors of more than about 4 million numbers. The solvers
use it for the step sizes of the conjugate gradients, so a wrong value
changed the solution from run to run. `optim.mps_dot` sums long vectors in
pieces, and must be right in every call.
"""
import pytest
import torch

from nitorch.core import optim

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps')

# float32 rounding on 16 million numbers is below 0.1; a wrong value is
# off by more than 100
ATOL = 2.0


def random_pair(n, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=generator)
    y = torch.randn(n, generator=generator)
    reference = (x.double() * y.double()).sum().item()
    return x.to('mps'), y.to('mps'), reference


def test_long_vector_is_right_in_every_call():
    # the bug showed in about 1 call of 70 at this length
    x, y, reference = random_pair(1 << 24)
    wrong = [value for value in
             (optim.mps_dot(x, y).item() for _ in range(300))
             if abs(value - reference) > ATOL]
    assert wrong == []


def test_long_vector_gives_the_same_bits_every_call():
    x, y, _ = random_pair(1 << 24, seed=1)
    values = {optim.mps_dot(x, y).item() for _ in range(100)}
    assert len(values) == 1


@pytest.mark.parametrize('n', [1, 1000, optim.MPS_DOT_CHUNK,
                               optim.MPS_DOT_CHUNK + 1,
                               3 * optim.MPS_DOT_CHUNK + 12345])
def test_lengths_around_the_piece_size(n):
    x, y, reference = random_pair(n, seed=2)
    assert optim.mps_dot(x, y).item() == pytest.approx(reference, abs=ATOL)


def test_shapes_are_flattened():
    x, y, reference = random_pair(3 * 700_000, seed=3)
    result = optim.mps_dot(x.reshape(-1, 3), y.reshape(-1, 3))
    assert result.shape == ()
    assert result.item() == pytest.approx(reference, abs=ATOL)


def test_non_contiguous_input():
    x, y, _ = random_pair(2 * optim.MPS_DOT_CHUNK + 4, seed=4)
    x2 = x.reshape(-1, 2)[:, 0]
    y2 = y.reshape(-1, 2)[:, 1]
    reference = (x2.cpu().double() * y2.cpu().double()).sum().item()
    assert optim.mps_dot(x2, y2).item() == pytest.approx(reference, abs=ATOL)


def test_inner_uses_the_safe_sum_on_mps():
    x, y, reference = random_pair(1 << 24, seed=5)
    wrong = [value for value in
             (optim._inner(x, y).item() for _ in range(300))
             if abs(value - reference) > ATOL]
    assert wrong == []


def test_registration_penalty_never_sends_a_long_vector_to_torch_dot(monkeypatch):
    # `_nonlin_penalty` of the registration used plain `torch.dot` on the
    # whole velocity field, so the penalty was sometimes wrong on mps and the
    # optimiser took different steps from run to run
    from nitorch.tools.registration.pairwise_impl import PairwiseRegisterStep

    class Model:
        @staticmethod
        def regulariser(vel):
            return 2 * vel

    class Step:
        nonlin = Model()

    real_dot = torch.dot
    sizes = []

    def checked_dot(x, y):
        sizes.append(x.numel())
        return real_dot(x, y)

    monkeypatch.setattr(torch, 'dot', checked_dot)
    monkeypatch.setattr(torch.Tensor, 'dot',
                        lambda x, y: checked_dot(x, y))
    n = 3 * optim.MPS_DOT_CHUNK + 5
    vel = torch.randn(n)
    reference = (vel.double() ** 2).sum().item()
    value = PairwiseRegisterStep._nonlin_penalty(Step(), vel.to('mps'))
    assert max(sizes) <= optim.MPS_DOT_CHUNK
    assert value.item() == pytest.approx(reference, rel=1e-4)


def test_line_search_slope_never_sends_a_long_vector_to_torch_dot(monkeypatch):
    # the Wolfe line search took its slope with plain `torch.dot`, so a wrong
    # value changed the step size and the next field from run to run on mps
    from nitorch.tools.registration.optim import wolfe

    real_dot = torch.dot
    sizes = []

    def checked_dot(x, y):
        sizes.append(x.numel())
        return real_dot(x, y)

    monkeypatch.setattr(torch, 'dot', checked_dot)
    monkeypatch.setattr(torch.Tensor, 'dot', lambda x, y: checked_dot(x, y))
    n = 3 * optim.MPS_DOT_CHUNK + 5
    x = torch.randn(n)
    y = torch.randn(n)
    reference = (x.double() * y.double()).sum().item()
    value = wolfe._dot(x.to('mps'), y.to('mps').reshape(1, -1))
    assert max(sizes) <= optim.MPS_DOT_CHUNK
    assert value.item() == pytest.approx(reference, abs=ATOL)

