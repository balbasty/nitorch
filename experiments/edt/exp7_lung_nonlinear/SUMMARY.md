# Exp 7: lung affine + SVF, local-Jacobian modulation modes on real data

**Setup.**
- **Data:** Lung250M-4B with the Exp 4 preprocessing: fixed = `_1`, moving = `_2`, vessel labels on a 2 mm grid. The same 10 test cases as Exp 4. TRE is measured on the CorrField keypoints.
- **Model:** `@affine affine` + `@nonlin svf`, interleaved (CLI default), starting from identity. C backend; 2 processes × 2 threads; seed 0.
- **Modulation modes,** set through the library switches in `nitorch/tools/registration/modulation.py`:
  - `aff`: `LOCAL_JACOBIAN=False`, the #291 affine-only factor;
  - `frozen`: local c(x), held constant in the derivatives (the current default);
  - `exact`: local c(x) with exact derivatives (`LOCAL_DERIVATIVES='exact'`).
- **det J:** of the full fixed→moving map, by central differences (h = 1 mm) at every fixed label voxel.
- **Volume-change reference:** an affine fitted to the 40 nearest CorrField keypoint pairs around each keypoint, then the median det near the vessels. Over the test cases its median is 0.85, and the global scale is 0.95. The brief did not ask for this reference.
- **Library:** the code is from `claude/feat/edt-local-jacobian` (c769d59), merged with the integration branch (795c6cd). No library code was changed.

Code: `run.py`, `analyze.py`, `run_main.sh`.
Results (`results/`):
- per-run CSVs: `main_*of2.csv`, `tune_*.csv`;
- summaries: `summary_main.csv`, `stats_main.csv`, `per_case_tre_mean.csv`, `per_case_detj_med.csv`, `kp_reference_det.csv`;
- plots: `tre_per_method.png`, `detj_hist.png`.

## Tuning (edt_c, frozen; cases 051 and 058)
Grid:
- lattice of 4 or 8 mm;
- a global factor of 10, 100 or 1000 on the CLI default regularisation (absolute 1e-4, membrane 1e-3, bending 0.2, linear-elastic 0.05/0.2).

The defaults are far too weak. On 051 with an 8 mm lattice they give a TRE of 6.9 mm and a median det J at the labels of 0.15.

| setting | 051 TRE (mm) | 058 TRE (mm) | det J ≤ 0 at labels |
|---|---|---|---|
| affine only | 2.26 | 9.52 | – |
| 8 mm, ×10 | 3.38 | 8.70 | > 0 |
| **8 mm, ×100 (chosen)** | **1.59** | **6.52** | 0 |
| 8 mm, ×1000 | 1.68 | 9.34 | 0 |
| 4 mm, ×100 | 1.75 | 7.26 | 0 |

## Main results (10 test cases)
TRE statistics are over the per-case mean TRE.

| method | TRE median (mean) | p95, mean | median det J at labels | affine scale | time, s |
|---|---|---|---|---|---|
| edt_c, frozen (default) | 3.23 (4.66) | 12.5 | 0.63 | 0.912 | 177 |
| edt_c, aff (#291) | 3.03 (4.40) | 11.9 | 0.63 | 0.921 | 172 |
| edt_c, exact | **3.02 (4.31)** | **11.7** | 0.68 | 0.919 | 251 |
| edt, frozen | 4.00 (6.54) | 16.2 | 0.60 | 0.880 | 121 |
| edt, aff | 3.70 (6.14) | 15.9 | 0.60 | 0.891 | 145 |
| edt, exact | 3.54 (6.00) | 15.4 | 0.64 | 0.889 | 229 |
| edt_sym, frozen | **2.95** (5.01) | 12.6 | **0.83** | 0.939 | 264 |
| chamfer, skeletons, `@points` (case 006 only) | 2.06 | 5.3 | 0.93 | 0.983 | 432 |
| Exp 4 affine only: edt_c / edt / edt_sym / chamfer / CPD | 4.94 / 5.26 / 5.01 / 5.08 / 5.29 | 13.4–15.4 | – | 0.89–0.96 | – |

**No folding.** No run has det J ≤ 0, at the labels or in the region of interest. The smallest det J is 0.04–0.2.

**Case 029 fails for the quadratic losses.** Every quadratic one-sided and symmetric run ends at about 20 mm, against 16.4 mm affine-only. edt_c stays at 10–10.7 mm.

**Paired tests** (Wilcoxon and paired t, Holm within each metric, n = 10):
- **edt_c, against frozen:**
  - aff: −0.25 mm mean TRE, better on 10/10 cases (p = 0.010 / 0.001).
  - exact: −0.35 mm, better on 10/10 (p = 0.010 / 0.0008). Its median det J is +0.04 and its time +74 s.
- **edt, against frozen:**
  - aff: −0.39 mm (10/10).
  - exact: −0.53 mm (10/10).
  - edt_sym: −1.53 mm (10/10).
- **edt_sym vs edt_c frozen:**
  - +0.35 mm mean TRE (not significant), pulled up by case 029;
  - better on 8/10 cases;
  - median det J +0.18 (p = 0.012).

## Expected vs observed
| Expected | Observed |
|---|---|
| Nonlinear beats affine | **Yes.** The edt_c median TRE goes from 4.94 to about 3.0 mm. Every variant beats its Exp 4 affine counterpart. |
| The affine-only factor drifts or degrades under SVF, as in Exp 5b | **Not observed.** With regularisation strong enough to prevent folding, aff does not drift, and it beats frozen on every case. |
| Local c beats affine-only | **Contradicted.** Frozen is the worst of the three modes. Exact beats aff by only about 0.1 mm. |
| Frozen ≥ exact (exact was exploited in Exp 5b) | **Contradicted.** Exact is the best one-sided mode in both loss families, at about 1.4× the time. In Exp 5b the true deformation was an expansion, and exact overshot it. Here it is a contraction, and the extra term in the exact derivative resists contraction. |

## Main finding: one-sided EDT over-contracts at the vessels
- Median det J at the labels is 0.60–0.68 for every one-sided mode, against a keypoint reference of 0.85.
- The symmetric loss gets 0.83, and chamfer gets 0.93 on case 006 (reference 0.94).
- **Hypothesis (not tested):** inside the moving vessels D = 0 and ∇D = 0, so the modulation is inactive there. Squeezing fixed vessel voxels into moving vessels then costs nothing in the data term. No choice of c can stop this; only the symmetric term or the regulariser does.
- This ties in with Exp 2/5 (one-sided collapse) and the zero plateau of solid tubes in Exp 5d.

## Conclusions
- **On real lung data, the case for local c is not supported.**
  - The current default (frozen) is the worst mode.
  - Exact is the best, but only marginally ahead of the #291 affine-only factor, and it costs 40% more time.
- **The dominant error is local over-contraction at the labels,** which the modulation does not address.
  - The symmetric loss and the point losses largely avoid it.
  - Prefer symmetric EDT for nonlinear registration of solid structures.
- **The CLI default regularisation is about 100× too weak** for EDT + SVF at an 8 mm lattice on this data.

## Deviations and caveats
- Only 2 tuning cases (051 and 058). The grid has no 6 mm lattice and no per-penalty sweep. 058 at 4 mm/×1000 was not finished.
- Chamfer on skeletons ran on case 006 only. CPD on case 006 was stopped after about 10 min without finishing.
- Wall time was about 2 h 45 min: tuning about 35 min, main run about 1 h 50 min (71 runs).
- Memory grows by about 250 MB per run within a process, so `run_main.sh` restarts each worker every 5 jobs. The cause was not investigated, and it is not clearly a library bug.
- The det J reference comes from local affine fits to the keypoints, so it is a smoothed estimate of the volume change.
