# Exp 4: accuracy and robustness on real vessel data

## Data (all from zenodo; checksums in `results/checksums_*.json`)
- **TopCoW** (record 15692630, training release). Licence: "Open use. Must provide the source. Commercial use requires the data owner's permission."
  - The zip is stored uncompressed, so `download.py` reads only the needed members with HTTP range requests. Each member's CRC-32 is checked on read, and each extracted file's sha256 is recorded. The full-zip md5 is not checked, since that needs all 10.5 GB.
  - 20 MRA+CTA patients, seeded split: 3 for tuning, 17 for test.
- **Lung250M-4B** (record 10046885, CC-BY-4.0). zenodo hosts only the vessel point clouds and the CorrField keypoints for the training cases: no CT images, segmentations or manual landmarks. So:
  - TRE is measured on the automatic CorrField correspondences (about 5k per case);
  - the EDT runs on the point clouds rasterised to a 2 mm grid;
  - there is no intensity baseline.
- **FIRE: blocked.** projects.ics.forth.gr only redirects to www.ics.forth.gr (not allowed by the network policy), and every `/cvrl/fire` path returns 404.

## Setup (TopCoW (a): MRA moving → CTA fixed, rigid)
- Every method starts from the same translation, which aligns the vessels' centres of mass.
- Registration sees only the binary "all vessels" mask, its points, or the intensities (MI).
- TRE uses pseudo-landmarks at junctions between the 13 CoW classes (7–14 per case). They rely on class information that no method sees.
- The direction convention was checked on a known transform (0.1 mm).
- The EDT+MI weight was tuned on the 3 tuning cases. TRE is insensitive to it, so it stays at 1.
- **Workaround:** every scan's world frame is re-centred on its CoW ROI before registration. This avoids the far-origin bug below.

## TopCoW (a): main results (17 cases, initial TRE 5.5 mm)
| method | TRE median (mean), mm | centreline mean, mm | clDice | time, s |
|---|---|---|---|---|
| edt (one-sided) | 0.68 (0.89) | 1.34 | 0.85 | 8.6 |
| edt_sym | 0.68 (0.96) | 1.33 | 0.85 | 14.8 |
| edt_c (ν=1) | **0.61 (0.76)** | **1.28** | 0.86 | 31 |
| edt+MI | 0.68 (0.89) | 1.34 | 0.85 | 20 |
| MI | 0.84 (1.43) | 1.36 | 0.82 | 11 |
| Dice | 2.03 (2.99) | 1.51 | 0.76 | 4.8 |
| chamfer, voxels | 0.79 (1.05) | 1.33 | 0.85 | 39 |
| chamfer, skeleton | 0.63 (0.87) | 1.32 | 0.85 | 0.1 |
| CPD, skeleton | 0.62 (0.79) | **1.28** | 0.85 | 0.3 |

- **Paired against edt:** some confidence intervals exclude zero, but no TRE difference survives Holm correction. On centreline distance, edt_c is −0.05 mm (Holm p=0.009) and CPD −0.05 mm (p<0.001).
- **Cases 6 and 154** sit at about 2 mm for every method, which looks like a floor of the pseudo-landmarks.
- **Case 34:** quadratic EDT 1.9 mm, edt_sym and chamfer-voxels 3.3 mm, edt_c and CPD 0.9 mm. Robust losses win where segments are unmatched.
- **HD95** is about 9.5 mm for every method, because the CTA and MRA ROIs differ in extent.

## Expected vs observed
| Expected | Observed |
|---|---|
| Cross-modality: EDT beats intensity-based registration | **Confirmed for robustness; only partly for median accuracy.** MI fails in 2/17 cases, EDT in none (edt+MI matches EDT). Medians: 0.84 (MI) vs 0.68 mm (EDT). Dice fails in 8/17 (no overlap on thin vessels). |
| EDT is more accurate than point losses | **Not observed.** Chamfer on skeletons and CPD are as good or better, and 30–300× faster here: 300–500 skeleton points against a dense grid. |
| Symmetric EDT is better | **Not observed** (+0.07 mm, not significant). |
| Robust EDT (ν=1) | **Best EDT variant** on accuracy, unmatched segments, branch removal and noise. |
| Affine, no scale bias with modulation (Exp 2 on real data; truth is rigid, so scale should be 1) | **Contradicted.** Median recovered scale: edt 0.954, edt_nomod 0.950, edt_c 0.963, edt_sym 0.983, MI 1.006, chamfer-skeleton 1.000, CPD 0.993. One-sided EDT shrinks by about 5%, and modulation barely helps. The likely cause is unmatched extents between the two ROIs (cf. Exp 5c: cropping the moving image is what biases one-sided EDT). |
| EDT has a wide capture range | **Narrower than the point methods** (table below). The EDT basin is about 20 mm / 15°. A likely contributor is the mirror extrapolation of the distance maps on a small field of view. |
| Large clouds: EDT is cheaper than point losses (Exp 3) | **Confirmed on lung:** 3–10× cheaper with 15–57k points per cloud. Chamfer on skeletons is still 0.86 mm more accurate (Holm p=0.02). |

### Capture range
Success rate on 3 cases × 4 levels × 4 draws. Each cell shows two criteria: TRE < 2 mm / within 1 mm RMS of the unperturbed result. The TRE criterion is capped at about 0.67 because case 154 sits at the ~2 mm floor; CPD scores lower on it because it lands just above 2 mm on a second case.

| method | 10 mm / 7.5° | 20 mm / 15° | 30 mm / 22.5° | 40 mm / 30° |
|---|---|---|---|---|
| edt | 0.67/1.00 | 0.67/1.00 | 0.08/0.08 | 0/0 |
| edt_sym | 0.67/1.00 | 0.58/0.92 | 0.08/0.17 | 0/0.08 |
| edt_c | 0.58/0.92 | 0.58/0.92 | 0.08/0.08 | 0/0 |
| chamfer, skeleton | 0.67/1.00 | 0.67/1.00 | 0.67/0.92 | 0.50/0.75 |
| CPD | 0.33/1.00 | 0.33/1.00 | 0.25/0.92 | 0.33/0.83 |
| MI | 0.17/0.17 | 0.17/0.17 | 0/0 | 0/0 |
| Dice | 0/0 | 0/0 | 0/0 | 0/0 |

### Branch removal and noise (5 cases)
- **Branch removal** (whole CoW segments removed from the MRA, 10–50%), median TRE: edt 3.1–7.1, edt_sym 3.5–6.6, chamfer-skeleton 2.4–4.5, Dice 2.1–6.8 mm.
  - **edt_c 0.9–2.4 and CPD 0.9–2.2 mm stay robust.** This confirms on real data that quadratic EDT is biased by unmatched branches, and that a robust ρ fixes it.
- **Noise** (false-positive blobs of 25–100% of the vessel volume, plus 10–30% boundary flips), median TRE across levels: CPD 0.91, edt_c 0.9–1.8, edt 1.3–1.9, chamfer-skeleton 1.2–2.1, Dice 2.0 mm.

## Lung250M-4B (affine only, 10 cases, initial TRE 13.7 mm mean)
| method | TRE median (mean), mm | time, s |
|---|---|---|
| edt | 5.26 (7.42) | 45 |
| edt_sym | 5.01 (6.93) | 98 |
| edt_c | 4.94 (6.54) | 84 |
| Dice | 9.51 (10.75) | 14 |
| chamfer, skeleton | 5.08 (6.55) | 258 |
| CPD | 5.29 (6.10) | 438 |

One affine+SVF EDT run (8 mm lattice, default regularisation) diverged: TRE 30.8 mm, 3.4% of voxels with det J ≤ 0, 20 min. Lung SVF was not evaluated.

## Library bugs (tests `xfail(strict=True)`; library unchanged)
1. **`nitorch/tests/test_register_far_origin.py`.** Rigid image registration diverges when the images lie about 1.2 m from the world origin: MSE gives NaN and EDT about 40 mm error, while the same geometry re-centred is recovered exactly.
   - In the first tuning run, case 138 failed this way for every image loss (EDT, MI, Dice: 35–57 mm), while the point losses worked.
   - Re-centring also made MI and Dice converge on case 149.
   - The likely cause, according to the test's docstring and not yet confirmed: rotations are parametrised about the world origin, so with a ~1.2 m lever arm the rotation and translation parameters are strongly coupled and the Gauss-Newton steps overshoot. The fix belongs in the registration core (the base of #291), not in the EDT loss; for example, rotate about the centre of the field of view.
2. **`nitorch/tests/test_register_dice_no_overlap.py`.** A Dice rigid fit whose masks do not overlap raises a singular `linalg.solve` error, seen in the capture-range runs. It is the same family as the Exp 2 zero-Hessian crash (`test_register_edt_zero_hessian.py`): Gauss-Newton with an all-zero Hessian.

## Deviations (CPU time)
- ROI margin of 10 mm.
- MRA pooled in-plane to about 0.6 mm; CTA axes finer than 0.45 mm pooled likewise by round(0.6/vx), otherwise CTA kept native.
- Capture range: 3 cases × 4 levels × 4 draws.
- Branch removal and noise: 5 cases. `cham_vox` and EDT+MI left out of these stress tests.
- Lung: affine only, 10 cases, default regularisation, no tuning.
- **Not done:** TopCoW (b) (inter-subject), lung SVF, soft vs hard labels, thin vs thick labels, multi-channel EDT.
- The `sec` values in the capture and branch CSVs are inflated where processes were paused; only the main-table runtimes are clean.

## Files
- Scripts: `download.py`, `preprocess.py`, `preprocess_lung.py`, `run.py` (TopCoW, configs in `CFG`), `run_lung.py`, `run_all.sh`, `analyze.py`, `common.py`.
- `results/`:
  - per-shard CSVs and `tables.md`;
  - paired statistics: `topcow_main_stats.csv` and `lung_affine_stats.csv`;
  - plots: `topcow_{main_tre,main_cl,capture,branch,noise}.png` and `lung_affine_{tre,cl}.png`.
- Total about 4 h 45 min wall time on 2 threads, TorchScript backend. Data stays in `/home/user/data`, not in git.
