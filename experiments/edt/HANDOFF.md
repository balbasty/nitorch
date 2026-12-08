# EDT loss (nitorch PR #291): experiment handoff

## Context
PR #291 (balbasty/nitorch, commit 0e41a92) adds:
- **EDT loss**: the fixed image is a label map (K channels) and the moving image a distance map (K channels, mm). The loss is the mean over fixed label voxels of rho(D_mov(psi(x))). It can be quadratic or robust Cauchy (sigma). The symmetric term (`-s`) adds moving labels vs the fixed distance map, warped by the inverse.
- **Distance modulation** (`registration/modulation.py`): W(x) = D(psi(x)) * |J^-1 n|.
  - J is the world Jacobian of the affine part only; n is the unit gradient of D at psi(x).
  - This is the point-to-point (ICP) residual. It is an upper bound on the true distance, and exact as a bound for an affine.
  - The point-to-plane (Sampson) residual D / |J^T n| is a lower bound and can be collapsed by an anisotropic affine.
  - Affine steps include dc/dJ in the Gauss–Newton update; nonlinear steps treat c as constant.
- **Weighting**: `-w VAL|auto`. lambda is a precision in 1/mm^2; auto is a per-channel MAP estimate with prior variance sum(vx^2)/12.
- **CLI**: `@loss edt`, `@@fix/@@mov --modulate none|density|distance` (distance maps default to `distance`).
- **Code**: `tools/registration/modulation.py`, `losses/edt.py`, `pairwise_impl.py`. Tests: `tests/test_registration_modulation.py`, `tests/test_register_label_losses.py`.

Open questions: Is the modulation correct and unbiased in practice? When is the EDT loss cheaper than point-cloud losses? Is it more accurate or robust than them? Which features does it work for?

---

## Exp 1: validate the modulation against the true warped EDT
**Goal:** measure how close each estimate is to the EDT recomputed on the warped labels.
- **Shapes (2D and 3D, synthetic):** points (landmarks), curves (helix, branching tree), surfaces (sphere, ellipsoid).
- **Transforms:** rigid; similarity with s in {0.5, 0.8, 1.25, 2}; anisotropic scaling (ratios up to 3); shear k in {0.1, 0.3, 0.6}; affine + smooth nonlinear field at increasing magnitude.
- **Estimators:** none, D(psi); point-to-point, D|J^-1 n|; point-to-plane, D/|J^T n|; finite-difference W/|grad W|.
- **Ground truth:** EDT of the warped labels, computed at high resolution (to rule out discretisation).
- **Metrics:** error vs distance from the structure (narrow band of 0–3 voxels, mid, far), split by codimension (point, curve, surface).
- **Expected:**
  - Rigid and similarity: all modulated estimators are exact.
  - Point-to-point >= truth >= point-to-plane.
  - Point-to-plane is tight for surfaces; point-to-point is tight for points; curves fall in between.
  - Error grows with the nonlinear magnitude (only the affine Jacobian is used).

## Exp 2: scale bias and degeneracy
**Goal:** confirm the modulation removes the scale bias and that point-to-point cannot be gamed.
- **Setup:** a vessel-like tree in which the fixed and moving images share most branches, and 10–50% of branches exist in only one image. Apply a known similarity or affine.
- **Conditions:** modulate none / distance (point-to-point) / point-to-plane variant (implement for comparison); quadratic vs Cauchy sigma; one-sided vs symmetric.
- **Metrics:** recovered scale / affine vs truth; landmark error at bifurcations; whether point-to-plane collapses under anisotropic affine (singular values of the recovered J).
- **Expected:**
  - Without modulation: scale biased towards shrinking the residuals of unmatched branches.
  - Point-to-point: unbiased.
  - Point-to-plane: degenerate anisotropic solutions on curvilinear data.

## Exp 3: compute and memory crossover vs point clouds
**Goal:** find the N, M, V at which the EDT loss beats point-cloud losses, per iteration and in total.
- **Methods:**
  - EDT: dense evaluation, and sparse / sampled-voxel evaluation.
  - Chamfer, brute force on GPU (KeOps or pytorch3d knn).
  - Chamfer with a static k-d tree (scipy cKDTree, fixed points queried through psi).
  - CPD, and Sinkhorn optimal transport (optional).
- **Grid:** V in {128^3, 256^3, 512^3}; N = M in {1e3, 1e4, 1e5, 1e6}; K labels in {1, 4}.
- **Measure:**
  - EDT precompute time.
  - Time per iteration (forward + gradient + Hessian).
  - Total time for a typical schedule (pyramid levels x iterations).
  - Peak GPU and CPU memory.
- **Report:** crossover curves.
- **Hypothesis to test:** the EDT wins once N*M exceeds about V (around 4e3 points per side at 256^3, 1e4 at 512^3). Memory is the limiting factor for large fields of view or many labels (512^3 float32 = 512 MB per channel).

## Exp 4: accuracy and robustness on real vessel data
**Goal:** compare registration quality with point-cloud losses and Dice.
- **Data:** a vessel segmentation dataset with paired scans and ground-truth landmarks or bifurcations (to be chosen; e.g. lung CT pairs with landmarks, cerebral angiography, retinal fundus/OCTA in 2D).
- **Losses:**
  - EDT: one-sided, symmetric, Cauchy sigma.
  - Chamfer on voxels; chamfer on skeleton points; CPD.
  - Soft Dice; intensity loss (e.g. LCC) as baseline.
  - EDT + intensity combined.
- **Stress tests:**
  - Initial misalignment of 0–40 mm translation and 0–30 deg rotation (capture range).
  - Removal of 10–50% of branches in one image.
  - Noise and false positives in the segmentation.
  - Soft vs hard labels.
  - Thin (1-voxel) vs thick vessels.
- **Metrics:** TRE on landmarks, centreline mean/Hausdorff distance, capture-range success rate, runtime, Jacobian determinant statistics (folding).

## Exp 5: weighting, nonlinear approximation, field-of-view extrapolation
- **Lambda:** fixed (0.1, 1, 10 mm^-2) vs auto. Check that the loss scale is stable across pyramid levels and voxel sizes, and that the balance against the regulariser is sensible. Sweep prior_dof.
- **Nonlinear:** constant c (current) vs modulation by the full local Jacobian, at large nonlinear deformations. Is the extra cost worth it?
- **Field of view:** structures near or crossing the edge of the field of view, comparing replicate vs mirror extrapolation, and their effect on the final alignment.
- **Medial axis:** sensitivity to DISTANCE_EPS where grad D -> 0.

## Exp 6: other feature types (smaller pilots)
- Airway trees (lung CT).
- Nerve / white-matter bundle masks or streamline density maps.
- Neuron morphologies / filaments (microscopy).
- Sulcal fundi or gyral crest lines.
- Cortical or organ surfaces with partial coverage.
- Landmarks / fiducial beads (CLEM).
- Edge maps for cross-modality registration (US–CT, histology–MRI).
- Sparse annotations (contours on a few slices).

For each: does the EDT loss converge, how does it compare with Dice / chamfer, and what are the failure modes (sliding along straight segments, repetitive structures, local minima)?

---

## Priorities
1. Exp 1 + Exp 2: correctness of the PR and the main claim of the modulation. Needed before merge.
2. Exp 3: crossover numbers for the paper/docs.
3. Exp 4: main results.
4. Exp 5, then Exp 6.

## Deliverables
- A script per experiment, with fixed seeds and configs.
- Plots: error vs distance (Exp 1), recovered scale (Exp 2), crossover curves (Exp 3), TRE / capture range (Exp 4).
- A short summary per experiment: expected vs observed.
- New unit tests in `tests/` for anything that reveals a bug.

## Open decisions
- Real vessel dataset(s) to use.
- Whether to add point-to-plane, or a local-Jacobian modulation, as options in the codebase or keep them as experiment-only code.
- GPU used for benchmarks, so that results are reproducible.

## Datasets, preprocessing and evaluation

> Compiled from memory, without web access: verify availability, licence,
> and the exact case/landmark counts (marked ~) before use.

### Common preprocessing (all datasets)
1. **Geometry.** Keep native voxel spacing and orientation; never resample labels before computing the EDT. Pass `vx` from the affine to `distance_map` so distances are in mm. Crop to a region of interest (lung mask, head, field of view of the vessels) with a 10–20 mm margin.
2. **Labels.**
   - Use provided labels where they exist.
   - Otherwise segment both images with the *same* method (pretrained model, or Frangi vesselness + threshold), so that segmentation bias is shared by both images.
   - Remove connected components < 50 voxels (tune per dataset).
   - Keep soft probabilities as a separate condition (EDT loss accepts f in [0,1]).
3. **Label channels.** Single channel (all vessels) vs multi-channel (per vessel class or segment, where labels allow).
4. **Distance maps.** Unsigned EDT per channel, float32, computed once at full resolution and then downsampled with the pyramid (check against an EDT recomputed at each level). Extrapolate out of the field of view (`extrapolate=True`).
5. **Point clouds for baselines.**
   - (a) Voxel centres of the labels, in mm.
   - (b) 3D skeleton (skimage `skeletonize`) points, in mm.
   - (c) Random subsamples of (a) and (b) at N in {1e3, 1e4, 1e5}.
   - Use the same points for all point-cloud methods.
6. **Initialisation.** Identity (data already in the same scanner space) or centre-of-mass alignment. For capture-range tests, apply known random rigid perturbations on top.
7. **Tuning split.** No training is involved, but sigma, lambda / prior_dof and regularisation weights are tuned on 2–3 held-out cases per dataset. Report results on the rest only.

### Common evaluation
- **Landmarks / keypoints.** Map fixed landmarks through psi (fixed -> moving) and compare with the moving landmarks (check the direction convention once on a known transform). Report TRE in mm (mean, SD, median, 95th percentile) per case and pooled, plus initial TRE.
- **Structure distances (no landmarks).**
  - Warp the moving labels with nearest-neighbour or linear interpolation and a 0.5 threshold.
  - Centreline mean distance: symmetric chamfer distance between skeletons, in mm.
  - 95% Hausdorff distance.
  - clDice.
  - Branch recall: fraction of fixed skeleton points within 1 mm and 2 mm of the warped moving skeleton.
- **Transformation quality.** % voxels with det J <= 0; SD of log det J (SDlogJ) inside the region of interest; for affine runs, the recovered scale / singular values.
- **Cost.** Wall time per iteration and in total; peak GPU and CPU memory; EDT precompute time reported separately.
- **Capture range.** Success = final TRE < 2 mm (landmark datasets), or centreline distance < 1 voxel. Report success rate against perturbation magnitude (translations 0–40 mm, rotations 0–30 deg; 20 random draws per level).
- **Statistics.** Per-case paired comparisons (Wilcoxon signed-rank) with bootstrap 95% CIs on the mean difference; show per-case plots, not only averages. Correct for multiple comparisons (Holm) across methods.

---

### Synthetic (Exp 1, Exp 2, Exp 3)
- **Source.** Analytic shapes (points, helix, sphere/ellipsoid) and synthetic vascular trees from VascuSynth (or a home-made random branching tree generator, so N can be controlled exactly).
- **Preprocessing.**
  - Rasterise at 0.25 mm for the ground truth and at 1 mm for the experiment.
  - Ground-truth warped EDT = EDT of the warped high-resolution labels, downsampled.
  - For Exp 2, delete 10–50% of branches in one image (random subtrees, 5 seeds).
- **Evaluation.**
  - Exp 1: error between each modulation estimator and the ground-truth EDT, binned by distance to the structure.
  - Exp 2: error in recovered affine parameters and scale, landmark TRE at bifurcations (known exactly), singular values of J.
  - Exp 3: timings and memory over the (V, N, M) grid.

### Lung CT: DIR-Lab 4DCT and DIR-Lab COPDgene (Exp 4, main landmark benchmark)
- **Content.** 10 + 10 cases of inhale/exhale CT with ~300 expert landmarks per pair, many at vessel bifurcations. COPDgene cases have large deformations.
- **Preprocessing.**
  - Images come as raw files with header information in the documentation; check spacing and the slice-order convention per case.
  - Lung masks: threshold + connected components, or an existing lung segmentation model.
  - Vessels: pretrained lung-vessel model or Frangi within the lung mask; same method for inhale and exhale.
  - Optional airway channel as a second label (see the airways entry under Exp 6).
- **Evaluation.**
  - TRE on the ~300 landmarks; compare with published values (initial TRE per case is in the dataset documentation).
  - Folding and SDlogJ inside the lung mask.
  - Conditions: EDT (1 channel vs vessels + airways), chamfer (voxels and skeleton), CPD on skeleton subsample, intensity (e.g. NCC/LCC), EDT + intensity.

### Lung CT: Learn2Reg NLST (2022/2023 task) (Exp 4, larger scale)
- **Content.** Low-dose CT baseline/follow-up pairs (~200+ cases), lung masks and keypoints provided; manual landmarks on the test set (evaluation via the challenge, if still open).
- **Preprocessing.** Use the challenge's preprocessed, aligned images and masks as distributed; vessel segmentation as for DIR-Lab.
- **Evaluation.** Official Learn2Reg evaluation script (TRE on keypoints / landmarks, SDlogJ), so results compare directly with the leaderboard.

### Cerebral vessels: TopCoW (Circle of Willis; MRA and CTA) (Exp 4, multi-label and cross-modality)
- **Content.** Multi-class Circle of Willis segment labels (~13 classes) on TOF-MRA and CTA, with both modalities available for the same patients (~90+ patients in the training release).
- **Preprocessing.**
  - Labels provided; also run a single-channel "all vessels" variant.
  - Crop to the Circle of Willis region of interest (the bounding boxes provided, or the labels dilated by 20 mm).
  - Multi-channel EDT: one channel per segment, or merged groups (ICA, MCA, ACA, PCA, communicating arteries).
- **Tasks.**
  - (a) Intra-patient MRA -> CTA: rigid/affine. Cross-modality is where intensity losses struggle and EDT should shine.
  - (b) Inter-subject MRA -> MRA: affine + nonlinear.
- **Evaluation.**
  - No landmarks. Use per-segment centreline distance, clDice, branch recall, and bifurcation points derived from the label junctions as pseudo-landmarks (TRE).
  - For (a), compare against a rigid MI baseline and manual QC on a subset.
  - Report missing-segment robustness: the Circle of Willis has natural anatomical variants, i.e. real unmatched branches, which tests Exp 2 on real data.

### Retina (2D): FIRE (Exp 4, cheap 2D benchmark; Exp 3 timing in 2D)
- **Content.** ~134 fundus image pairs, ~10 ground-truth correspondences per pair, split into categories S (large overlap), P (small overlap) and A (anatomical change).
- **Preprocessing.**
  - Green channel, field-of-view mask.
  - Vessel segmentation with a model trained on DRIVE / STARE / HRF, or Frangi.
  - Optic disc masked out or kept as a separate channel.
  - Note: a fundus image is a projection of a curved surface, so a pure affine is approximate. Use affine + mild nonlinear, or a quadratic model if available.
- **Evaluation.** FIRE protocol: success rate against the correspondence-error threshold (0–25 px), its AUC, per category; also centreline distance.

### Exp 6 pilots (other features)
- **Airways.** ATM'22 (~500 CTs with airway labels) or EXACT'09 (~40 CTs). These are not registration pairs, so use them for synthetic-deformation tests (known affine + SVF) and evaluate by TRE on ground-truth displacement at airway points. For real pairs, segment airways on DIR-Lab and add them as a channel.
- **Pulmonary arteries.** PARSE 2022 (~100 CTs with pulmonary artery labels): synthetic deformation tests, thin vs thick vessel behaviour.
- **White-matter bundles.** TractSeg reference bundles on HCP (~105 subjects, ~72 bundles). Inter-subject registration with bundle masks as labels (multi-channel); evaluate by bundle Dice and streamline-to-streamline mean closest distance after warping. Compare with FA- or T1-driven registration.
- **Cortical / organ surfaces.** Learn2Reg OASIS (brain MRI with FreeSurfer labels) and Learn2Reg AbdomenCTCT (organ labels). Use label boundaries as surfaces, and test partial coverage by cropping one image. Evaluate with official Dice / HD95 / SDlogJ, and compare with Dice-loss registration.
- **Sulcal fundi.** Mindboggle-101 (labelled cortical surfaces; fundi derived with the Mindboggle software). Curves on surfaces; evaluate by fundus-to-fundus distance.
- **Histology / cross-modality edges.** ANHIR (2D histology pairs with landmarks): Canny or segmentation edge maps as labels; evaluate with landmark relative TRE (the ANHIR metric).
- **Neurons / filaments.** BigNeuron or DIADEM reconstructions (SWC), rasterised: synthetic deformations, evaluate TRE at branch points.
- **Fiducials / CLEM.** Synthetic bead fields (random 3D points, 1–10% missing in each image) under affine: point-feature case, where point-to-point modulation should be exact.
- **Sparse annotations.** Take TopCoW or OASIS labels and keep only 3–5 slices, or only contours, in the fixed image. One-sided EDT should still register; compare with dense labels.

### Datasets: priority and effort
| Dataset | Experiments | Ground truth | Effort | Priority |
|---|---|---|---|---|
| Synthetic (VascuSynth / analytic) | 1, 2, 3 | exact | low | 1 |
| DIR-Lab 4DCT + COPDgene | 4 | ~300 landmarks / pair | medium (vessel segmentation) | 1 |
| TopCoW | 2 (real unmatched branches), 4 | labels, pseudo-landmarks | low (labels given) | 1 |
| FIRE | 3 (2D), 4 | ~10 correspondences / pair | low–medium | 2 |
| Learn2Reg NLST | 4 | keypoints / landmarks | medium | 2 |
| ATM'22 / PARSE / TractSeg / OASIS / ANHIR / Mindboggle / BigNeuron | 6 | varies | medium | 3 |
