"""`jacobian_chain` on mps: out = (A J)' m for a per-voxel 3x3 Jacobian J, one
fixed 3x3 matrix A and a per-voxel vector m, in one Metal kernel.

It must equal the torch code it replaces (a matmul that builds an
(..., 3, 3) intermediate, then a matvec) up to float32 rounding.
"""
import pytest
import torch

from nitorch.core import linalg
from nitorch.spatial import _metal_affine
from nitorch.tools.registration import utils as regutils

has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available()
           and hasattr(torch.mps, 'compile_shader'))
pytestmark = pytest.mark.skipif(not has_mps, reason='needs mps and compile_shader')

RELATIVE_TOLERANCE = 1e-5
SHAPES = [(5, 6, 7), (16, 19, 16), (1, 1, 1), (1, 9, 1), (31, 3, 2)]


def random_inputs(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.eye(3) + 0.3 * torch.randn(3, 3, generator=generator)
    jac = torch.randn(*shape, 3, 3, generator=generator)
    vector = torch.randn(*shape, 3, generator=generator)
    return matrix.to('mps'), jac.to('mps'), vector.to('mps')


def reference(matrix, jac, vector):
    """float64 on the cpu, written as the plain sum over the indices."""
    matrix, jac, vector = (t.cpu().double() for t in (matrix, jac, vector))
    return torch.einsum('ic,...cj,...i->...j', matrix, jac, vector)


def torch_version(matrix, jac, vector):
    return linalg.matvec(torch.matmul(matrix, jac).transpose(-1, -2), vector)


def relative_difference(actual, expected):
    expected = expected.cpu().double()
    return ((actual.cpu().double() - expected).abs().max()
            / expected.abs().max()).item()


@pytest.mark.parametrize('shape', SHAPES)
def test_kernel_equals_reference_and_torch_code(shape):
    matrix, jac, vector = random_inputs(shape)
    out = regutils.jacobian_chain(matrix, jac, vector)
    assert out.shape == vector.shape and out.dtype == torch.float32
    assert relative_difference(out, reference(matrix, jac, vector)) < RELATIVE_TOLERANCE
    assert relative_difference(out, torch_version(matrix, jac, vector)) < RELATIVE_TOLERANCE


def test_the_kernel_is_used(monkeypatch):
    calls = []
    original = _metal_affine.jacobian_chain_metal
    monkeypatch.setattr(_metal_affine, 'jacobian_chain_metal',
                        lambda *args: calls.append(1) or original(*args))
    regutils.jacobian_chain(*random_inputs((4, 5, 6)))
    assert calls == [1]


def test_matrix_is_applied_transposed_to_the_vector():
    # A moves the first axis of m into the second: v = A' m = (0, m0, 0);
    # J = identity then gives out = v
    matrix = torch.tensor([[0., 1., 0.], [0., 0., 0.], [0., 0., 0.]], device='mps')
    jac = torch.eye(3, device='mps').expand(2, 3, 3).contiguous()
    vector = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device='mps')
    out = regutils.jacobian_chain(matrix, jac, vector)
    assert out.tolist() == [[0., 1., 0.], [0., 4., 0.]]


def test_jacobian_axes_are_not_swapped():
    # A = identity, m = (1, 0, 0): out[j] = jac[0, j]
    matrix = torch.eye(3, device='mps')
    jac = torch.arange(9, dtype=torch.float32, device='mps').reshape(1, 3, 3)
    vector = torch.tensor([[1., 0., 0.]], device='mps')
    assert regutils.jacobian_chain(matrix, jac, vector).tolist() == [[0., 1., 2.]]


def test_non_contiguous_inputs():
    matrix, jac, vector = random_inputs((9, 8, 7))
    vector_nc = vector.movedim(-1, 0).contiguous().movedim(0, -1)
    matrix_nc = torch.nn.functional.pad(matrix, (0, 1, 0, 1))[:-1, :-1]
    assert not vector_nc.is_contiguous()
    out = regutils.jacobian_chain(matrix_nc, jac, vector_nc)
    assert relative_difference(out, reference(matrix, jac, vector)) < RELATIVE_TOLERANCE


@pytest.mark.parametrize('layout', ['rows_first', 'columns_first', 'sliced'])
def test_jacobian_memory_layouts(layout):
    """`grid_jacobian` returns the Jacobian with the row axis outermost in
    memory: the kernel reads it as it is; any other layout is copied first."""
    matrix, jac, vector = random_inputs((9, 8, 7))
    if layout == 'rows_first':
        jac_layout = jac.movedim(-2, 0).contiguous().movedim(0, -1 - 1)
        assert jac_layout.stride(-2) > jac_layout.stride(0)
    elif layout == 'columns_first':
        jac_layout = jac.movedim(-1, 0).contiguous().movedim(0, -1)
    else:
        jac_layout = torch.cat([jac, jac])[:9]
    assert not jac_layout.is_contiguous() or layout == 'sliced'
    assert torch.equal(jac_layout, jac) or layout == 'sliced'
    out = regutils.jacobian_chain(matrix, jac_layout, vector)
    expected = reference(matrix, jac_layout, vector)
    assert relative_difference(out, expected) < RELATIVE_TOLERANCE


def test_inputs_are_not_modified():
    inputs = random_inputs((9, 8, 7))
    copies = [t.clone() for t in inputs]
    regutils.jacobian_chain(*inputs)
    for t, copy in zip(inputs, copies):
        assert torch.equal(t, copy)


def test_same_bits_in_every_call():
    inputs = random_inputs((32, 33, 34), seed=2)
    first = regutils.jacobian_chain(*inputs)
    for _ in range(10):
        assert torch.equal(regutils.jacobian_chain(*inputs), first)


def test_not_used_where_it_would_differ_and_the_torch_code_runs_there():
    matrix, jac, vector = random_inputs((4, 5, 6))
    can_use = _metal_affine.can_use_jacobian_chain
    assert can_use(matrix, jac, vector)
    assert not can_use(matrix.cpu(), jac.cpu(), vector.cpu())        # cpu
    assert not can_use(matrix, jac, vector[..., :2])                 # 2 components
    assert not can_use(matrix[:2, :2], jac[..., :2, :2], vector[..., :2])
    assert not can_use(matrix, jac[:-1], vector)                     # shapes differ
    assert not can_use(matrix.requires_grad_(), jac, vector)         # autograd
    # on the cpu, in float64, the old code gives the answer
    matrix, jac, vector = (t.detach().cpu().double() for t in (matrix, jac, vector))
    out = regutils.jacobian_chain(matrix, jac, vector)
    assert relative_difference(out, reference(matrix, jac, vector)) < 1e-12


def test_the_kernel_is_used_when_the_vector_has_a_leading_axis_of_size_one(monkeypatch):
    # the registration passes the gradient as (1, X, Y, Z, 3) and the
    # Jacobian as (X, Y, Z, 3, 3); the kernel did not run for that layout
    matrix, jac, vector = random_inputs((5, 6, 7))
    vector = vector[None]
    calls = []
    real = _metal_affine.jacobian_chain_metal

    def counting(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(_metal_affine, 'jacobian_chain_metal', counting)
    out = regutils.jacobian_chain(matrix, jac, vector)
    assert len(calls) == 1
    assert out.shape == vector.shape
    expected = torch_version(matrix, jac, vector)
    assert expected.shape == out.shape
    assert relative_difference(out, expected) < RELATIVE_TOLERANCE

