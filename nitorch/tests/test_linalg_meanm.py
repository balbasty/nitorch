import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from nitorch.core.linalg import meanm, logm, expm, lmdiv


def _random_affines(n=4, seed=0):
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(n):
        A = np.eye(4)
        A[:3, :3] = (Rotation.random(random_state=rng).as_matrix()
                     @ np.diag(rng.uniform(0.9, 1.1, 3)))
        A[:3, 3] = rng.normal(size=3)
        mats.append(A)
    return torch.as_tensor(np.stack(mats), dtype=torch.float64)


def _meanm_in_double(mats, max_iter=1024, tol=1e-20):
    """Reference: the original algorithm, all in float64, cast back at the end."""
    dtype = mats.dtype
    mats = mats.double()
    mean_mat = torch.eye(mats.shape[-1], dtype=torch.double)
    for _ in range(max_iter):
        mean_log_mat = logm(lmdiv(mean_mat, mats)).mean(dim=0)
        sos = mean_log_mat.square().sum()
        mean_mat = mean_mat @ expm(mean_log_mat)
        if sos <= tol:
            break
    return mean_mat.to(dtype)


def test_meanm_float32_cpu_same_as_double_computation():
    mats = _random_affines().float()
    out = meanm(mats)
    assert out.dtype == torch.float32
    assert out.device.type == 'cpu'
    assert torch.allclose(out, _meanm_in_double(mats), atol=1e-7)


def test_meanm_float64_cpu_matches_reference():
    mats = _random_affines()
    assert torch.allclose(meanm(mats), _meanm_in_double(mats), atol=1e-12)


@pytest.mark.skipif(not torch.backends.mps.is_available(),
                    reason='needs the Apple GPU (mps)')
def test_meanm_mps_returns_mps_tensor_close_to_cpu():
    mats = _random_affines().float()
    out = meanm(mats.to('mps'))
    assert out.device.type == 'mps'
    assert out.dtype == torch.float32
    assert torch.allclose(out.cpu(), meanm(mats), atol=1e-6)
