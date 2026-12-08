# Exp 6 pilots (synthetic): other feature types

**Setup.**
- **Methods:**
  - EDT: one-sided quadratic (`edt`), Cauchy (`edt_c`), symmetric (`edt_sym`, `edt_csym`), and no modulation (`edt_nomod`).
  - Label losses: `dice` and `cat`.
  - Point losses on voxel centres or bead centroids: `@points chamfer` (from the fixed points), `chamfer -s`, `chamfer --truncate`, and paired `@points robust` (beads only, oracle pairing by bead identity).
- **Pilots**, 2 seeds each:
  - **Beads:** 120 balls of radius 1 mm, 0/1/5/10% missing in each image, anisotropic affine.
  - **Sparse:** 3 or 5 axial slices of tree tubes, or ellipsoid contours, in the fixed image only; affine.
  - **Filaments:** a 127-branch thin tree with 10% unmatched, similarity + 4 mm SVF, affine+SVF with the Exp 5 settings, plus `edt_c_local` (local-Jacobian c).
  - **Surface:** an ellipsoid surface (17/11/8 mm) with the fixed or moving field of view cut at x = 5 mm (about 35–43% removed); affine.

Plots in `results/`: `beads.png`, `sparse.png`, `filaments.png`, `surface.png`; all numbers are in `summary.csv`.

## Expected vs observed
| Expected | Observed |
|---|---|
| **Beads:** point-to-point modulation is exact for points under an affine | **Near exact.** TRE at 0% missing: edt 0.067, edt_sym 0.063, chamfer 0.051, paired robust 0.050 mm (initial 4.15). Quadratic EDT and chamfer degrade with missing beads: 0.41 / 0.34 mm at 10%. **edt_c is flat at 0.10–0.12 mm**, and paired robust stays at 0.05–0.06. Without modulation the scale is slightly biased (0.986 at 10%); TRE equals edt. |
| **Beads:** Dice and cat are weaker | **Dice stalls** at 4.1 mm, essentially the initial TRE: small balls that don't overlap give no gradient. **`cat` fails every run** with `LinAlgError`, because it expects log-probabilities for the moving image. That is a misuse, not a library bug. |
| **Sparse:** one-sided EDT still registers | **Yes, and it beats chamfer.** Mean TRE for dense / 5 slices / 3 slices. **Tree** (initial 6.3 mm): edt 0.14 / 0.43 / 1.41; chamfer 0.17 / 2.32 / 2.09; Dice 6.0 / 9.3 / 8.0. **Ellipsoid contours** (initial 3.4 mm): edt 0.16 / 0.28 / 0.23; chamfer 0.28 / 0.59 / 0.82; Dice 1.5 / 16.5 / 4.7. Three tube cross-sections (28 voxels) under-constrain the affine (max error 2.9 mm). |
| **Filaments:** EDT converges under affine+SVF and branch points are recovered | **Only with local-Jacobian c or the symmetric loss.** TRE at shared branch points (initial 4.05 mm): one-sided edt_c with constant c 8.6 mm (the Exp 5b degeneration, scale 1.2–1.4); **edt_c_local 0.90**; edt_csym 1.23; chamfer 0.79; chamfer -s 0.77; Dice 1.59. Chamfer is 4–6× faster on CPU here (25–31 s vs 117–187 s, TorchScript backend). |
| **Surface:** partial coverage biases the one-sided EDT | **Yes.** **Moving crop:** edt quadratic one-sided 7.9 mm (scale 1.19); chamfer 9.8 / 9.7 (truncated); edt_c 2.4 (one seed 0.95); **edt_sym 0.85**; Dice 4.6. **Fixed crop:** edt 1.46, edt_sym 1.29, chamfer 2.6. **Uncropped:** a single ellipsoid does not determine the affine, because an ellipsoid maps onto an ellipsoid with 3 free rotation parameters. Results scatter: edt 2.2 ± 1.8, edt_sym 0.95, chamfer 0.69 (initial 3.7). |
| **Failure modes** | Observed: sliding along tubes (symmetric nonlinear TRE ≈ 1.5 mm despite msd ≈ 0.2 mm²); scale escaping into the SVF with constant c; extrapolation artefacts (Exp 5c); symmetry of a single closed surface; under-constrained sparse slices. |

## Conclusions
- **Where EDT is clearly better than Dice and chamfer:**
  - sparse annotations, the clearest case for the EDT loss;
  - small, non-overlapping features, where Dice fails;
  - missing beads, where Cauchy EDT is the most robust.
- **For nonlinear registration of filaments,** one-sided EDT needs local-Jacobian c (see Exp 5). On CPU, at this size, chamfer is competitive in both accuracy and time.

## Deviations from the handoff
- 2 seeds per pilot (filaments: 2 seeds × 6 methods).
- Point clouds are the labels' voxel centres, not skeletons.
- `@points robust` applies only to beads (oracle pairing).
- `@points` runs have no pyramid.
- The bead ball radius was reduced from 24 to 21 mm so that seed 1 fits in the moving field of view.
- Some cases ran twice in parallel; duplicates were dropped by key.
- Real-data pilots (ATM'22, PARSE, TractSeg, OASIS, ANHIR, Mindboggle, BigNeuron) were not run: their hosts are not reachable from this environment.

## Runtime
About 45 min of compute (filaments about 25 min, each affine pilot 4–8 min), 1 thread per process, peak RSS 1.5 GB.
