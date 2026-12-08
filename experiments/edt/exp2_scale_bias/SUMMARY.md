# Exp 2: scale bias and degeneracy with unmatched branches

**Setup.**
- A synthetic 3D tree of 63 branches (about 300 mm of centreline) in a 72³ volume at 1 mm.
- Unmatched fraction f ∈ {0, 0.1, 0.3, 0.5}. Deleted subtrees are split between the two images; the achieved fractions are 0.105, 0.305 and 0.508 of branches.
- 5 seeds. The truth is a similarity (s=1.15, registered with `@affine similitude`) or an anisotropic affine (singular values 1.3/1.0/0.8, registered with `@affine affine`).
- 12 conditions: modulation (none / distance / plane) × penalty (quadratic or ν=1) × side (one-sided or symmetric).
- Settings: `-b replicate`, λ auto, the default 3-level pyramid.
- Runs: 480 with thin (1-voxel centreline) labels and 48 with tube labels; 0 failures. The tube runs cover similarity only, f ∈ {0, 0.5}, 3 seeds, none/distance.

**Deviation from the handoff:** one similarity and one affine truth, not a sweep over scales.

Plots in `results/`: `scale_`, `tre_`, `sv_min_` and `sv_max_` plots, each for `{thin,tubes}`.

## Expected vs observed
| Expected | Observed |
|---|---|
| Without modulation, the scale is biased towards shrinking | **Much worse: the scale collapses.** One-sided quadratic similarity gives a mean scale ratio of 0.68 at f=0.3 and 0.76 at f=0.5, with a minimum of 0.0008: 2 of 10 runs collapsed to scale ≈ 0, with TRE up to 29 mm. One-sided affine gives rank-deficient solutions (smallest singular value of A·ψ⁻¹ → 0) in 11/20 quadratic and 9/20 ν=1 runs, including 2 of 5 at f=0. Mean TRE is 5–8 mm. |
| Point-to-point modulation is unbiased and cannot be gamed | **It never collapses:** the smallest singular value stays ≥ 0.80 (quadratic) and ≥ 0.95 (ν=1). **With ν=1 it is close to unbiased:** scale 0.989–0.999, TRE 0.11–0.23 mm. **With the quadratic penalty a bias remains:** scale 0.955–0.988, smallest singular value about 0.88, TRE about 1 mm at f ≥ 0.3. This is the least-squares compromise towards the unmatched branches, not a units effect. One-sided similarity at f=0.5: quadratic 0.980 vs 0.760 without modulation; ν=1 0.995 vs 0.989. |
| Point-to-plane collapses into anisotropic solutions on curvilinear data | **Partly confirmed.** One one-sided ν=1 run collapsed at f=0.5 (smallest singular value 0.000, largest up to 4.55). With the quadratic penalty the spread is wider than point-to-point (smallest singular value 0.55 vs 0.80 at f=0.5). Under similarity it is identical to point-to-point, as the maths requires. |
| Symmetric loss | **Removes the scale bias whether or not the image is modulated.** None and distance agree within 0.001, with scale 0.985–1.002 and no collapse. The quadratic penalty still gives a TRE of about 0.65–0.9 mm at f ≥ 0.3; ν=1 gives 0.11–0.22 mm. |
| Control (f=0) | Thin labels: scale 0.997–1.002 and TRE about 0.1 mm, except for one-sided affine without modulation (collapse). Tube labels behave the same way; for example, similarity at f=0.5, one-sided quadratic gives 0.931 (none) vs 0.974 (distance). |

## Classification
- **Modelling limitations, not bugs:**
  - One-sided registration without modulation collapses, even with no unmatched branches.
  - A quadratic penalty is biased by unmatched branches, even with modulation. Use ν=1 or the symmetric loss.
  - With thick labels, a one-sided EDT still has a zero plateau inside them. Mapping everything into a thick moving vessel is therefore a global minimum, which modulation cannot penalise.
- **Library bug:** `GaussNewton.search_direction` raises `LinAlgError` when the Hessian is all zeros. The Marquardt damping is relative, so it is zero too; the step should instead be zero at a stationary point. This happens when every static label falls in the zero plateau of the moving distance map, with or without modulation. It appeared during prototyping and depended on the thread count; it did not occur in the final 528 runs. The test is `nitorch/tests/test_register_edt_zero_hessian.py`: a unit test plus a CLI test with and without modulation, all `xfail(strict=True)`. The fix belongs in the optimiser, in #291's base.

## Runtime
About 85 min single-threaded on a shared machine (80 min of registrations). Peak memory was 4.3 GB, because memory builds up over about 480 in-process CLI runs; a single run takes about 0.85 GB.
