# Exp 5: weighting, nonlinear approximation, field of view, medial axis

**Setup.**
- Data: the Exp 2 tree (63 branches, thin 1-voxel centrelines, 72³ at 1 mm), with f=0.3 unmatched branches split between the images. `-b replicate` unless stated.
- (a, b) Truth: a similarity (s=1.1) plus a smooth Gaussian-bump field with max |u| = 4 mm (also 8 mm in b). Registration: `@affine similitude` + `@nonlin svf`.
- Nonlinear settings, reduced for CPU and the same for every method: `-v 2 mm -l 0 0` (2 mm lattice, no linear-elastic term), `@@optim gn -g 1`, `@optim interleaved -n 3`.
- (c) Similarity, `@affine similitude`. The fixed field of view is cut at x ≥ −8 mm and/or the moving one at x ≤ +10 mm.
- (d) Anisotropic affine (singular values 1.3/1.0/0.8), `@affine affine`, on thick solid tubes (radius 3→2 mm) and hollow tubes (1-voxel walls).
- TRE is measured at the shared bifurcations and on shared centreline points, using the fitted affine+SVF.
- **Local-Jacobian modulation** is experiment-only code (`common/local_jacobian.py`). It recomputes c(x) = |J(x)⁻¹n| at every evaluation and holds it constant in the derivatives. Its checks against autograd are in `common/test_common.py`.

Plots in `results/`: `a_lambda.png`, `a_prior_dof.png`, `b_nonlinear.png`, `c_fov.png`, `d_medial.png`.

## Expected vs observed
| Expected | Observed |
|---|---|
| (b) Constant c is adequate for moderate nonlinear deformations | **It fails.** One-sided registration with the library's constant c gives a mean TRE of 8.3 mm (u=4) and 7.2 mm (u=8), from an initial 2.0–6.7 mm. Without modulation it is 10.6 and 12.3 mm. With constant c the affine scale inflates to 1.21–1.92× the truth; without modulation it collapses (down to 0.002). The SVF absorbs a scale change that an affine-only c cannot see: this is the Exp 2 one-sided collapse, moved into the nonlinear part. It also happens with f=0 (scratch check). **Local-Jacobian c gives 0.85 mm (u=4) and 1.30 mm (u=8)**, with scale 0.94–1.14. |
| (b) The local Jacobian costs more per iteration | **The extra cost is small.** Per nonlinear evaluation at the finest level: none 0.87 s, constant 1.00 s, local 0.95 s, of which computing the factor takes about 0.22 s. Timings are noisy because the machine was oversubscribed. Total time is *lower* with local c (108–116 s vs 178–217 s) because it does not drift. **Worth it.** |
| (a) λ sets the balance with the regulariser | **One-sided constant c degenerates at every λ.** Pilot runs: quadratic λ=0.1 and λ=1 give TRE 7.2 and 7.8 mm, scale 1.25–1.34 (`a_onesided_const_pilot.csv`). The sweep was therefore run with the symmetric loss. TRE at bifurcations is 1.53–2.11 mm (initial 2.02), with no consistent trend in λ. Best: quadratic 0.1/1/auto ≈ 1.54 and Cauchy λ=0.1 = 1.53. For reference, one-sided local-Jacobian Cauchy gives 0.59 (λ=1) and 0.69 (auto). The symmetric loss fits the distances (msd 0.17–0.24 mm²) but slides along branches. |
| (a) The misfit/regulariser ratio is sensible at every level | Misfit/llv at the end of each level (symmetric, nonlinear) falls from 10²–10⁸ (18³) to 2–29 (72³). It is largest for fixed λ=10 and for Cauchy. With auto λ the misfit term stays ≈ 0.5 at every level (self-normalising), so the balance is set by the level's residuals. |
| (a) The auto scale is stable across levels and voxel sizes | **Not stable across pyramid levels; roughly stable across voxel sizes at the finest level.** Symmetric nonlinear, auto λ per level (18³→72³): quadratic 0.18 → 0.47 → 5.7; Cauchy 0.48 → 0.61 → 27. λ tracks each level's quantisation, while the prior variance stays at the full-resolution value. Affine one-sided, final auto λ at 0.5/1/2 mm: quadratic 0.18/0.19/0.15 (dominated by the unmatched branches); Cauchy 1.6/1.2/0.66 (tracks the voxel size). |
| (a) Prior dof matters only when ν₀ is comparable to N | **Confirmed.** Affine one-sided, about 250 label voxels: dof 0.1–10 leaves λ unchanged (0.187–0.192 quadratic). λ moves at 100 (0.23), 1000 (0.58) and 10⁴ (2.24, towards the prior mode of 4). TRE changes by ≤ 0.03 mm, both quadratic and Cauchy. |
| (c) Structures crossing the edge bias the result; mirror and replicate differ | **The moving-image crop is what matters.** Removing about 3% of the shared structure from the fixed image changes nothing (≤ 0.02 mm). Cropping the moving image (35–49% of the shared structure visible), one-sided Cauchy, seeds 0/1: replicate 1.03 / 32.1 mm vs dct2 3.03 / 5.57 mm. Replicate extrudes the structures crossing the edge into infinite rods, and the translation slides out along them. Dct2 mirrors them into false structures, so its scale shrinks to 0.74. **Symmetric Cauchy is robust to both: 0.19–0.49 mm.** With the nonlinear part (symmetric Cauchy, moving crop, seed 0): replicate 5.5 and dct2 6.0 mm vs 2.0 initial, because the SVF over-fits the extrapolated region. |
| (d) DISTANCE_EPS matters where grad D → 0 | **Insensitive.** Over ε from 1e-8 to 1e-2, TRE varies by ≤ 0.02 mm (solid tubes; hollow quadratic) and 0.24 → 0.22 mm (hollow Cauchy). Evaluation counts stay at 20–42 with no trend, and nothing failed. Only 0.6% of hollow-tube fixed labels land where \|grad D\| < 0.1 (solid tubes: 0%, since D=0 inside). Solid tubes keep the Exp 2 zero plateau: quadratic 2.2 mm vs Cauchy 0.64 mm (initial 6.6). |

## Conclusions
- **One-sided EDT with constant c is not safe for nonlinear registration:** the scale escapes into the SVF. Use local-Jacobian c, or the symmetric loss (which slides along tubes).
- **Recommendation:** add local-Jacobian modulation as a library option, and make it the default for nonlinear EDT once it has exact derivatives.
  - The variant here holds c constant in the derivatives.
  - The exact dc/dv needs, as a Fable plan: dc/dJ per voxel; dJ/dv through the finite-difference stencil and the SVF `exp_backward`; a non-diagonal Gauss-Newton term (gradient-only, or a diagonal majoriser); handling near folds; and an autograd check plus a descent-direction test.
- **Auto λ** is self-normalising but changes by 1–2 orders of magnitude across pyramid levels. Consider scaling the prior variance with the level's voxel size.
- **Partial moving-image coverage** is the main field-of-view risk. Both boundary conditions fail one-sided, so prefer the symmetric loss there.

## Deviations from the handoff
- **Reduced nonlinear regularisation** (no Lamé term, 2 mm lattice, 1 FMG cycle); the default settings took more than 4 min per run.
- **(a) Fixed-λ sweep:** 1 seed, symmetric loss only, since one-sided was degenerate.
- **(a) Voxel-size and prior-dof sweeps:** affine only, 1 seed.
- **(c)** Affine with 2 seeds, plus 4 nonlinear runs on 1 seed.
- **(d)** Affine only, 2 seeds.
- **`PRIOR_DOF`** has no CLI flag, so it was patched through `EDTLoss.__init__`.

## Runtime
About 95 min of compute over 2 single-threaded workers, on an oversubscribed 4-core machine (Exp 4 and a C++ build ran at the same time). Peak RSS was 3.3 GB per process (b, 8 in-process runs); most runs stayed under 2 GB. Data and logs are in `/home/user/data/exp56`, not in git.

## Library validation of local modulation (branch `claude/feat/edt-local-jacobian`)
A reduced Exp 5b re-run with the library implementation instead of the experiment monkeypatch. Settings:
- compiled C backend, 2 threads;
- seeds 0 and 1, u ∈ {4, 8} mm;
- Cauchy loss, `@affine similitude`, `@nonlin svf -v 2 mm`.

Files are in `results/lib_validation/` (`b_lib.csv`, plus `b_lib_levels.csv` per pyramid level). In the `modulation` column:
- `affine`: the #291 affine-only factor;
- `local`: the local factor with **exact** derivatives (now the internal `LOCAL_DERIVATIVES='exact'`);
- `cheap`: the local factor held fixed in the derivatives (now the **default**, `'frozen'`).

| u | seed | TRE0 | TRE affine-only | TRE exact | TRE frozen (default) | scale/true (aff / exact / frozen) |
|---|---|---|---|---|---|---|
| 4 | 0 | 1.94 | 7.38 | 1.00 | 1.06 | 1.05 / 0.99 / 0.92 |
| 4 | 1 | 5.20 | 10.33 | 1.55 | 1.04 | 1.28 / 1.24 / 1.03 |
| 8 | 0 | 4.09 | 8.16 | 2.15 | 1.74 | 1.60 / 1.09 / 0.90 |
| 8 | 1 | 6.16 | 9.72 | 2.26 | 1.50 | 1.66 / 1.27 / 1.04 |
| **mean** | | | **8.90** | **1.74** | **1.33** | 1.40 / 1.14 / 0.97 |

TRE is the mean centreline error in mm.

- Exact derivatives let the warp stretch along the normal at label voxels: det J has median 3.5 there and reaches 31, and the scale overshoots by 10–14%. Frozen derivatives give the best TRE and scale.
- Time per iteration (level-0 `do_vel` with gradient): 0.33 s affine-only, 0.44 s for both local modes.
