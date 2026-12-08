# Exp 3: compute and memory crossover, EDT vs point-cloud losses (CPU)

**Setup.**
- CPU only, 1 thread per method; the 4 cores were shared with 2 other experiments, so expect noise of about ±20%.
- Each timing is the median of 3 calls, one subprocess per configuration, seed 1234. Peak RSS includes about 0.6 GB of imports.
- nitorch used its **TorchScript (TS)** grid backend, not the compiled C++ one, which slows the EDT side (`grid_pull`/`grid_grad`/`grid_push`) but not chamfer, CPD or the k-d tree. A re-run with the compiled backend goes to `results/c/` (see "TS vs C" below, once available).
- The schedule is 3 pyramid levels (V, V/2, V/4 per side) × 20 iterations. The whole grid ran in 16.5 min.
- Methods:
  - **dense EDT**: `EDTLoss` on the full grid;
  - **sparse EDT**: `grid_pull` of the moving distance map at the N fixed label voxels;
  - **chamfer** (exact chunked brute force) and **CPD**, both from `losses/points.py`;
  - **k-d tree**: a static scipy `cKDTree` on the fixed points, queried at the warped moving points.
- No GPU was available, so the handoff's GPU (KeOps / pytorch3d) comparison is still unmeasured.

Full table: `results/ts/crossover.csv` (extrapolated values are dashed in the plots). Plots: `results/ts/time_iter.png`, `results/ts/time_total.png`, `results/ts/memory.png`.

## Crossover N = M (EDT is faster above this N)
| | V | dense vs chamfer | dense vs CPD | sparse vs chamfer | sparse vs k-d tree |
|---|---|---|---|---|---|
| per iteration, K=1 | 128³ / 256³ / 512³ | 2.2e4 / 7.1e4 / 2e5* | 6.6e3 / 2.1e4 / 6.1e4 | ~5e3 ‡ | ~7.5e4 ‡ |
| per iteration, K=4 | 128³ / 256³ / 512³ | 2.1e4 / 6.7e4 / 1.9e5* | 9e3 / 3e4 / 8.4e4 | <1e3–1.1e3 | 1.8e4–3e4 |
| full schedule, K=1 | 128³ / 256³ / 512³ | 1.4e4 / 4.4e4 / 1.2e5 | 4.3e3 / 1.3e4 / 3.8e4 | 6.4e3 / 9.7e3 / 2.4e4 | 8.7e4 / 1.9e5 / 7.2e5 |
| full schedule, K=4 | 128³ / 256³ / 512³ | 1.4e4 / 4.4e4 / 1.2e5 | 5.9e3 / 1.9e4 / 5.6e4 | 4.5e3 / 1.7e4 / 4.6e4 | 1.5e5 / 8.9e5 / >1e6 |

\* extrapolated (dense EDT at 512³ exceeds the memory budget).
‡ inflated by a constant ~0.1 s per-call floor in single-channel `grid_pull`/`grid_grad`. This looks like overhead worth profiling, not intrinsic cost.

Dense EDT never beats the static k-d tree up to 1e6 points, except 5.4e5 at 128³ with K=1.

## Measured costs (1 thread)
| | 128³ | 256³ | 512³ |
|---|---|---|---|
| EDT precompute, K=1 / K=4 | 1.3 s / 6.5 s | 14.5 s / 107 s | >120 s (timeout) / skipped (memory, ~10 GB) |
| Dense EDT iteration, K=1 / K=4 | 1.8 s / 2.8 s | 18.6 s / 31 s | skipped (est. 10.7 GB / 23.6 GB) |

At N=1e5 and K=1, per call:

| chamfer (brute force) | CPD | k-d tree | sparse EDT |
|---|---|---|---|
| 37 s | timed out (~400 s extrapolated) | 0.21 s | ~0.14 s |

Brute-force cost grows as N² (×100 per decade of N). The k-d tree grows about as N^1.25.

Peak memory:
- dense EDT at 256³, K=4: 5.3 GB;
- sparse EDT at 512³, K=4: 4.7 GB;
- point methods: under 0.8 GB.

## Expected vs observed
- **"EDT wins once N·M ≳ V"**: the *trend* holds (the crossover grows about ×3 per doubling of the side, i.e. N ∝ √V), but the *constant* is refuted for dense EDT on CPU. A dense voxel iteration costs about 1.4 µs per voxel, against about 0.4 ns per point pair, so the crossover sits at N·M ≈ 40–300·V. For example, it is about 7e4 points per side at 256³, not 4e3.
- **Sparse EDT** roughly confirms the hypothesis over a full schedule: about 1e4 points at 256³ and 2–5e4 at 512³. Evaluating only at label voxels is the variant that makes the EDT approach competitive.
- **Against a static k-d tree** (fixed points indexed once, warped moving points queried), neither EDT variant wins in practice; the EDT precompute dominates. The EDT's remaining advantages are a smooth, closed-form gradient and Hessian, and evaluation that does not depend on N and M once precomputed.
- **"Memory is the limiting factor"**: confirmed. Dense EDT at 512³ needs 10.7 GB (K=1) to 23.6 GB (K=4) with gradient and Hessian buffers. Point methods stay under 0.8 GB.

## Caveats and follow-ups
- These are CPU single-thread numbers; GPU crossovers will differ (brute-force chamfer scales very well on GPU).
- Re-run alone on an idle machine before quoting numbers in a paper.
- Profile the ~0.1 s floor of single-channel `grid_pull`/`grid_grad`.
- A k-d-tree chamfer (static fixed tree) is the strongest point baseline and should be the reference in Exp 4.
- Configurations that timed out or were skipped for memory are marked in `results/ts/raw.csv`. The skip of chamfer at N=1e6, K=1 came from an over-conservative memory estimate, not a real out-of-memory failure.
