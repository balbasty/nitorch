# Exp 3: compute and memory crossover, EDT vs point-cloud losses (CPU)

**Setup.**
- CPU only, 1 thread per method, on an **idle** 4-core machine (nothing else running). Each timing is the median of 3 calls, one subprocess per configuration, seed 1234. Peak RSS includes about 0.6 GB of imports.
- The schedule is 3 pyramid levels (V, V/2, V/4 per side) × 20 iterations.
- Methods:
  - **dense EDT**: `EDTLoss` on the full grid;
  - **sparse EDT**: `grid_pull` of the moving distance map at the N fixed label voxels;
  - **chamfer** (exact chunked brute force) and **CPD**, both from `losses/points.py`;
  - **k-d tree**: a static scipy `cKDTree` on the fixed points, queried at the warped moving points.
- **Two nitorch grid backends**, selected with `NI_COMPILED_BACKEND`. Each worker checks which backend it actually loaded.
  - **TS** (TorchScript, through `torch-interpol`): the default when the C++ extension is not built. Results in `results/ts/`, whole grid in 17.1 min.
  - **C** (the compiled C++ extension, built CPU-only with `NI_COMPILED_BACKEND=C NI_USE_CUDA=0 python setup.py build_ext --inplace`). Results in `results/c/`, 15.1 min.
  - The two backends agree to machine precision on pull, grad and push (orders 1 and 3). The registration tests pass on C.
  - The backend only affects the EDT side (`grid_pull`/`grid_grad`/`grid_push`); chamfer, CPD and the k-d tree do not use it.
- No GPU was available, so the handoff's GPU comparison (KeOps, pytorch3d) is still unmeasured.

Each `results/{ts,c}/` holds `raw.csv`, `crossover.csv` and `machine.json`, plus the plots `time_iter.png`, `time_total.png` and `memory.png` (extrapolated values are dashed). The side-by-side comparison is in `results/ts_vs_c_time.csv` and `results/ts_vs_c_crossover.csv`, both written by `compare.py`.

## Crossover N = M, TS → C (EDT is faster above this N)
Columns are V = 128³ / 256³ / 512³.

| | dense vs chamfer | dense vs CPD | sparse vs chamfer | sparse vs k-d tree |
|---|---|---|---|---|
| per iteration, K=1, TS | 2.4e4 / 8.2e4 / 2.3e5* | 6.7e3 / 2.4e4 / 6.7e4* | 5.7e3 / 5.6e3 / 6.1e3 ‡ | 9.3e4 / 1.3e5 / 1.3e5 ‡ |
| per iteration, K=1, **C** | **1e4 / 3e4 / 8.5e4*** | **3.2e3 / 9.3e3 / 2.6e4*** | **<1e3** | **1e3 / <1e3 / 1.1e3** |
| per iteration, K=4, TS | 1.8e4 / 6.5e4 / 1.8e5* | 8.1e3 / 2.9e4 / 8.2e4* | <1e3 | 2.3e4 / 2.3e4 / 3.4e4 |
| per iteration, K=4, **C** | **1.4e4 / 3.7e4 / 1e5*** | **6e3 / 1.7e4 / 4.7e4*** | **<1e3** | **2.6e3 / 3.7e3 / 5.7e3** |
| full schedule, K=1, TS | 1.6e4 / 5.1e4 / 1.5e5 | 4.4e3 / 1.4e4 / 4.2e4 | 6.3e3 / 1.1e4 / 2.7e4 | 1.1e5 / 3e5 / 9e5 |
| full schedule, K=1, **C** | **6.7e3 / 2e4 / 5.8e4** | **2.2e3 / 6.3e3 / 1.8e4** | **2.4e3 / 8.2e3 / 2.3e4** | **2.9e4 / 1.8e5 / 6.7e5** |
| full schedule, K=4, TS | 1.2e4 / 4.2e4 / 1.2e5 | 5.4e3 / 1.9e4 / 5.4e4 | 4.1e3 / 1.5e4 / 4.3e4 | 2.3e5 / >1e6 / >1e6 |
| full schedule, K=4, **C** | **9.2e3 / 2.8e4 / 7.8e4** | **4e3 / 1.3e4 / 3.5e4** | **3.9e3 / 1.6e4 / 4.5e4** | **1.3e5 / 8.6e5 / >1e6** |

\* extrapolated: dense EDT at 512³ exceeds the memory budget.
‡ the TS single-channel floor (see below).

Dense EDT does not beat the static k-d tree per iteration up to 1e6 points, except at 128³: 2.2e5 (C) vs 6.5e5 (TS) for K=1.

## Measured costs, TS → C (1 thread)
| | 128³ | 256³ | 512³ |
|---|---|---|---|
| EDT precompute, K=1 | 1.39 → 1.44 s | 16.1 → 16.2 s | timeout (>60 s), both |
| EDT precompute, K=4 | 6.1 → 5.0 s | 98.5 → 97.3 s | skipped (memory) |
| Dense EDT iteration, K=1 | 1.77 → **0.42 s** (×4.2) | 22.5 → **3.58 s** (×6.3) | skipped (est. 10.7 GB) |
| Dense EDT iteration, K=4 | 2.38 → **1.14 s** (×2.1) | 30.8 → **8.5 s** (×3.6) | skipped (est. 23.6 GB) |

Sparse EDT per call at V=256³, TS → C:

| | N=1e3 | N=1e4 | N=1e5 | N=1e6 |
|---|---|---|---|---|
| K=1 | 103 → **0.26 ms** | 104 → **1.8 ms** | 186 → **15 ms** | 678 → **164 ms** |
| K=4 | 2.9 → 0.68 ms | 5.8 → 2.5 ms | 39 → 17 ms | 375 → 142 ms |

Point methods do not depend on the backend; the C/TS time ratio is 0.84–1.3, which is noise. At N=1e5 and K=1: chamfer 33–39 s, k-d tree 0.13–0.15 s, CPD timed out (>60 s).

Peak memory is unchanged by the backend: dense EDT at 256³, K=4, 5.3 GB; point methods under 0.8 GB.

## Expected vs observed
- **"EDT wins once N·M ≳ V."** The trend holds for both backends: the crossover grows about ×3 per doubling of the side, i.e. N ∝ √V.
  - **The constant depends strongly on the backend.** A dense voxel iteration costs about 1.3 µs per voxel with TS and **about 0.21 µs with C**. The crossover against brute-force chamfer therefore sits at N·M ≈ 300–400·V with TS and **about 50·V with C**: for example, 3e4 points per side at 256³ with C, against 8e4 with TS.
  - The hypothesised constant of about 1 is still not reached on CPU.
- **Sparse EDT** is where the backend matters most.
  - **The ~0.1 s per-call floor flagged in the first run is a TorchScript artefact.** On TS, single-channel `grid_pull` costs about 0.1 s even for 1000 points; on C it costs 0.26 ms, ×400 faster.
  - With C, sparse EDT beats chamfer and CPD *per iteration* at every N tested (<1e3), and beats even the static k-d tree from about 1e3–6e3 points.
  - Over a full schedule the EDT precompute dominates. It does not use the grid backend, so the C gain shrinks: sparse vs chamfer 2.4e3 / 8.2e3 / 2.3e4 (C) vs 6.3e3 / 1.1e4 / 2.7e4 (TS).
- **Against a static k-d tree**, the per-iteration cost now favours sparse EDT with C. Over a schedule the precompute still makes the k-d tree win up to 1.8e5 (256³) and 6.7e5 (512³) points. **A faster or cached EDT precompute is now the bottleneck**, not the evaluation.
- **"Memory is the limiting factor."** Confirmed, and independent of the backend. Dense EDT at 512³ needs 10.7 GB (K=1) to 23.6 GB (K=4) with its gradient and Hessian buffers, while point methods stay under 0.8 GB.

## Consistency with the first run
The first TS run (TS, 4 cores shared with two other experiments) gave per-iteration dense-vs-chamfer crossovers of 2.2e4 / 7.1e4 / 2e5. The idle TS re-run gives 2.4e4 / 8.2e4 / 2.3e5, within the ±20% noise stated then. The first run's files are in the git history of `results/ts/` (commit 7745c05).

## Caveats and follow-ups
- **CPU only, single thread.** GPU crossovers will differ: brute-force chamfer scales very well on GPU.
- **Building the C extension is worth it for EDT registration on CPU.** Dense EDT iterations are 2–6× faster and sparse ones up to 400× faster. Every other experiment (Exp 1, 2, 4, 5, 6) ran on TS; their accuracy is unaffected, but their EDT runtimes are pessimistic.
- **The EDT precompute (`distance_map`, about 16 s at 256³ for K=1, 98 s for K=4) now dominates the schedule.** It is the next thing to profile or cache across pyramid levels.
- **A k-d-tree chamfer** (static fixed tree) remains the strongest point baseline.
- **Timeouts, memory skips and over-cap results** are marked in each `raw.csv`. The chamfer skip at N=1e6, K=1 comes from an over-conservative memory estimate, not a real out-of-memory failure.
