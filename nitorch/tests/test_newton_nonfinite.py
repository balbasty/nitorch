"""Non-finite search directions are zeroed with a warning, not silently."""
import warnings

import pytest
import torch

from nitorch.tools.registration.optim.newton import _zero_nonfinite


def test_nonfinite_values_are_zeroed_with_a_warning():
    """Two bad entries out of four: both become 0 and the warning names the count."""
    step = torch.tensor([1.0, float('nan'), float('inf'), -2.0])
    with pytest.warns(RuntimeWarning, match='2 non-finite values out of 4'):
        _zero_nonfinite(step)
    assert step.tolist() == [1.0, 0.0, 0.0, -2.0]


def test_finite_step_is_left_alone_without_warning():
    """A finite step is unchanged and raises no warning."""
    step = torch.tensor([1.0, -2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        _zero_nonfinite(step)
    assert step.tolist() == [1.0, -2.0, 3.0]
