# Exp 1: distance modulation vs the true warped EDT

**Setup.**
- Shapes in 2D and 3D: points (12 in 3D, 8 in 2D), helix or spiral, a random tree (31 branches), sphere or circle, ellipsoid or ellipse.
- Warps (15): rigid; similarity s ∈ {0.5, 0.8, 1.25, 2}; anisotropic ratio ∈ {1.5, 2, 3}; shear k ∈ {0.1, 0.3, 0.6}; a fixed affine plus a smooth field with max |u| ∈ {0, 1, 2, 4} mm.
- Estimators:
  - **none**;
  - **point-to-point**: the library's `Modulation`;
  - **point-to-plane**: experiment-only code in `common/estimators.py`;
  - **finite differences**.
- Two sources of D:
  - **pipeline:** a 1 mm EDT from `distance_map`, linearly interpolated, compared with the handoff's truth (EDT of the warped structure rasterised at 0.25 mm).
  - **exact:** the exact distance and direction to the moving samples, compared with the exact distance to the warped samples. This isolates the estimator's own error.
- Bands: near 0–3, mid 3–10 and far >10 voxels.
- Shared code: `experiments/edt/common/`, with checks in `test_common.py`.

**Deviations from the handoff:**
- The fixed field of view is 64 mm at 1 mm, so the 0.25 mm truth is 256³.
- 3D surfaces are sampled every 0.1 mm instead of 0.05 mm, because k-d tree queries near the centre of closed surfaces were slow.

Plots in `results/`: `error_vs_distance_{2d,3d}_{exact,pipeline}.png`, `bands_{2d,3d}_{exact,pipeline}.png` and `nonlinear_magnitude.png`.

## Expected vs observed
| Expected | Observed |
|---|---|
| Rigid and similarity: every modulated estimator is exact | **Confirmed.** With exact D, point-to-point and point-to-plane errors are ≤ 3e-5 mm (relative 1.5e-6, the size of `DISTANCE_EPS`). **None** is off by exactly a factor s (s=2: +100%; s=0.5: −50%). **Finite differences** are exact far from the structure but off by +5–57% in the near band. |
| (pipeline D, same warps) | Rigid MAE is 0.22–0.38 mm, the floor set by the 1 mm discretisation. Under similarity, point-to-point MAE is 0.10–0.78 mm, against 3.0–18.8 mm with none. |
| Point-to-point ≥ truth (upper bound) | **Holds exactly.** 0.0% of voxels fall below the truth (tolerance 0.02 mm) over all affine cases, 2D and 3D. |
| Truth ≥ point-to-plane (lower bound) | **Holds on average, not strictly.** Point-to-plane exceeds the truth in 0.2–4.9% of voxels overall, and in up to 29% (2D curves) or 22% (3D surfaces) of near-band voxels. It measures the distance to the tangent plane, which overshoots on the concave side. The "strict lower bound" claim in the `modulation.py` docstring should be softened. |
| Plane is tight for surfaces, point-to-point for points, curves in between | **Confirmed.** Near-band mean relative error, 3D, anisotropic r=3: surfaces plane −0.5% vs point-to-point +25.9%; points point-to-point +3.7% vs plane −14.1%; curves point-to-point +11.1% vs plane −10.0%. With shear 0.6: surfaces plane −0.4% vs point-to-point +15.5%; points point-to-point +1.0% vs plane −9.9%. |
| Error grows with the nonlinear magnitude | **Confirmed.** 3D, exact D, MAE over all bands, as the field grows from 0 to 4 mm: point-to-point 0.16→0.97 mm (points), 0.17→0.89 mm (curves), 0.18→0.83 mm (surfaces); point-to-plane 0.58→1.29 mm. None stays at 2.9–3.5 mm, dominated by the affine part. |

## Notes
- The library's modulation factor matches the closed-form formula to 3e-14.
- The two truths (0.25 mm EDT vs k-d tree) differ by at most 0.15 mm MAE.
- Far from the structure (r=3), point-to-point is +4.7 to +6.8% and point-to-plane is −11.8 to −13.3%.
- Finite differences match point-to-plane far away, since it is the same formula with the full Jacobian. Near the structure, central differences taken across it inflate the estimate by 20–60%.

## Runtime
19.5 min single-threaded on a shared 4-core machine, with a peak of 1.6 GB.
