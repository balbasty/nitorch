import pytest
import torch

from nitorch.spatial import grid_pull


@pytest.mark.parametrize('order', [2, 3, 5])
def test_grid_pull_1d_spline(order):
    # a (non-prefiltered) spline reproduces linear functions in the interior
    x = torch.arange(1., 11., dtype=torch.double)[None, None]
    coords = torch.tensor([3., 4.25, 5.5, 6.75], dtype=torch.double)
    out = grid_pull(x, coords[None, :, None], interpolation=order,
                    bound='dct2', extrapolate=True)
    assert torch.allclose(out[0, 0], coords + 1)


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_grid_pull_edge_tolerance(dim):
    # points (very slightly) outside of the field of view are kept, as in
    # the compiled backend
    x = torch.ones([1, 1] + [5] * dim, dtype=torch.double)
    grid = torch.full([1, 1, dim], 2., dtype=torch.double)
    grid[..., 0] = -0.01
    out = grid_pull(x, grid, interpolation=1, bound='dct2', extrapolate=False)
    assert out.item() == 1
    grid[..., 0] = -0.1
    out = grid_pull(x, grid, interpolation=1, bound='dct2', extrapolate=False)
    assert out.item() == 0


@pytest.mark.parametrize('order', [1, 3])
def test_grid_pull_labels_prefilter(order):
    # label maps: each label is (optionally) prefiltered separately and the
    # most likely label is kept, so an identity resampling returns the input
    g = torch.Generator().manual_seed(0)
    lab = torch.randint(0, 4, [1, 1, 8, 8], generator=g)
    grid = torch.stack(torch.meshgrid(torch.arange(8.), torch.arange(8.),
                                      indexing='ij'), -1)[None].double()
    out = grid_pull(lab, grid, interpolation=order, bound='dct2',
                    extrapolate=True, prefilter=True)
    assert out.dtype == lab.dtype
    assert torch.equal(out, lab)


has_mps = (getattr(torch.backends, 'mps', None) is not None
           and torch.backends.mps.is_available())


@pytest.mark.skipif(not has_mps, reason='needs the Apple GPU (mps)')
@pytest.mark.parametrize('batch_inp, batch_idx', [(1, 1), (3, 1), (2, 2)])
def test_gather_corner_mps_same_as_gather(batch_inp, batch_idx):
    # the mps shortcut (index_select) reads the same values as
    # expand + gather, which the CPU and a batched grid use
    from nitorch._C._ts.iso1 import gather_corner
    g = torch.Generator().manual_seed(0)
    inp = torch.randn((batch_inp, 4, 50), generator=g).to('mps')
    idx = torch.randint(0, 50, (batch_idx, 1, 30), generator=g).to('mps')
    batch = max(batch_inp, batch_idx)
    expected = inp.gather(-1, idx.expand([batch, 4, 30]))
    assert torch.equal(gather_corner(inp, idx, batch, 4), expected)
