# Plan: local-Jacobian distance modulation with exact derivatives (EDT loss, PR #291)

> Design plan produced by a Fable planning agent (plan only, no code) from the Exp 5/6 findings. It is the basis for an Opus implementation. Status: **not implemented**.

## Adopted design (supersedes the rest of this document and `PLAN_local_distance.md`)
The maintainer judged the one-voxel local-stretch exploit unlikely in practice. The adopted scope is the simple fix for the observed failure (Exp 5b: with affine + nonlinear warps, the SVF absorbs scale that the affine-only factor cannot see).

- **Value.** W_i = c_i D_i, with c_i = ||J(x_i)^{-1} n_i|| and J the Jacobian of the **full** transform (affine composed with nonlinear) at each fixed voxel. J is computed by central differences of the warp on the fixed lattice, one-sided at the edges, so it is exact for an affine warp. Affine-only registration is unchanged (identical to #291). The normal n is lagged; there is no curvature term and no fold handling.
- **Derivatives (default, "B").** Exact derivatives of W = c D with n lagged: delta W_i = c_i n_i^T delta phi(x_i) + D_i u_i^T delta J(x_i) v_i, where u and v are the existing per-voxel modulation vectors. The extra gradient term is S^T T, with T_i = g_i D_i u_i v_i^T and S the finite-difference Jacobian operator; it is pushed through the existing model chain like the image term. The Hessian is the existing Gauss-Newton term h c^2 n n^T (PSD; descent is guaranteed by the line search). The interleaved affine step uses the same local c (delta J = delta A J_nonlin).
- **Cheap option ("A", `--cheap` on `@loss edt`).** The same local c in the value, but c is held fixed in the derivatives (the Exp 5 experimental variant).
- **Mode selection.** Local c is used automatically whenever the transform has a nonlinear component; there is no other user-facing option.

## Maintainer decisions (section 8)
1. **Curvature term:** not now. Keep the normal n fixed (lagged-normal objective), consistent with the current affine derivatives.
2. **Default and option:** once tested, **no user-facing option**. The mode follows the transformation model: affine-only uses the constant affine c, and any nonlinear model uses the local c. This replaces the `--jacobian` CLI of section 5. `frozen` and the Hessian choice stay internal (module constants), only for validation.
3. **Jacobian scale:** no heuristics (smoothing, velocity-lattice tricks). The formulation must have a simple mathematical foundation, such as a linearisation of the true distance or a bound on it. **See [`PLAN_local_distance.md`](PLAN_local_distance.md)**: it recommends the exact corresponding-point distance through a Newton inverse at label voxels. If accepted, that document supersedes sections 1–4 and 6 below.
4. **Folds:** no safeguard, clamp or saturation. Folding is a risk users accept when they choose a non-diffeomorphic model. Drop `C_MAX`/`DET_MIN` and test 8.
5. **Inverse-warp distance, local density modulation:** not for now.

## Summary of the design

- **Objective.** W(x) = D(ψ(x)) · c(x), with c(x) computed from the local Jacobian J(x) of the full warp ψ on the static lattice of each loss term. The loss (`edt.py`) is unchanged: it still receives W and returns g, h wrt W.
- **Derivatives.** All new maths reduces to one extra vector field, "gradient wrt ψ on the static lattice": G = Σ g c ∇D + Sᵀ[γ u vᵀ] (S = finite-difference stencil). It is then pushed through the existing model chain rule unchanged.
- **Interface.** No change to the loss↔model interface and no change to `SVFModel`/`ShootModel`/`SmallDefModel`. A coordinate pseudo-image lets `propagate_grad` carry a vector gradient.
- **Hessian.** Block-diagonal Jensen majoriser of the full Gauss-Newton term (recommended), with frozen-c Hessian kept as a switch.
- **Main caveat.** "Exact" here means exact for the objective with the normal n(x) = ∇D/|∇D| held fixed, as the library already does in affine steps. The dependence of c on ψ through n needs the curvature of D and is not small for anisotropic J (Issues found, item 1; Open question 1).

---

## 1. Maths

### 1.1 Notation (matches `modulation.py`)
For one loss term (forward or backward), on its static lattice:
- ψ: static voxels → warped-image voxels; J(x) = ∂ψ/∂x (voxel-to-voxel, D×D).
- Mf, Mm: linear parts of the static and warped images' voxel-to-world matrices.
- gv = ∇m(ψ(x)) (voxel gradient, `mugrad`); gw = Mm⁻ᵀ gv.
- a = J⁻¹ Mm⁻¹ gw; q = Mf a.
- nw = |gw|² + ε, nq = |q|² + ε, with ε = `DISTANCE_EPS`.

### 1.2 The factor c(x)
- **Point-to-point:** c(x) = sqrt(nq / nw) = |J_w(x)⁻¹ n|, with J_w = Mm J Mf⁻¹. This is the library formula with the constant J replaced by J(x).
- **Point-to-plane (brief):** c = sqrt((|gw|²+ε) / (|r|²+ε)), r = Mf⁻ᵀ Jᵀ gv. The same per-voxel substitution works, with u = −c gv/(|r|²+ε), v = Mf⁻¹ r (as in `PlaneModulation`). It stays experiment-only; the design below takes any `u′ dJ v` factor, so it comes for free.
- **Discrete J:** J = S[ψ], central differences of ψ on the static grid, one-sided at the edges (as `experiments/edt/common/local_jacobian.py`). It is exact for an affine ψ, including at edges, so c(x) equals the affine factor exactly when the nonlinear part is zero.

### 1.3 Spaces
- **Fixed space (default, forward term).** ψ = L∘(Id+φ)∘R on the fixed lattice; warped image = moving distance map.
- **`--space moving` (backward term).** Roles swap: ψ_b is built from `iphi0`, `iaff0` on the moving lattice; warped image = fixed distance map; J_b = S[ψ_b]. No formula changes: `do_vel`/`do_affine` already hand over (phi00, aff00, vel00) per term, and the existing `inv=loss.backward` sign handling applies.
- **Symmetric.** ½(forward + backward), each half with its own J from its own ψ. J_b(y) ≈ J(ψ_b(y))⁻¹ is never needed.

### 1.4 dc/dJ (closed form)
Same as the library, now per voxel: dc = uᵀ dJ v, with
- u = −J⁻ᵀ Mfᵀ q / (c · nw)
- v = a

Two J-free identities are useful later: J v = Mm⁻¹ gw, and Jᵀ u = −Mfᵀ q / (c · nw).

### 1.5 dJ/dψ and its adjoint
Let w be a perturbation of ψ on the static lattice. Then dJ(x) = S[w](x), i.e. dJ_ij(x) = Σ_y s_j(x,y) w_i(y).

With γ_k(x) = g_k(x) · m_k(x) (g = ∂E/∂W from the loss, m = unmodulated warped D) and T(x) = Σ_k γ_k u_k v_kᵀ (a D×D field):
- dE_J = Σ_x T(x) : S[w](x)
- **G_J = Sᵀ T**, i.e. G_J,i(y) = Σ_j (S_jᵀ T_ij)(y). In the interior this is −Σ_j [T_ij(y+e_j) − T_ij(y−e_j)]/2: a negative row-wise divergence.

Total gradient wrt ψ: **G(x) = Σ_k g_k c_k gv_k + G_J(x)**.

Sᵀ must be the exact transpose of the stencil used, including the one-sided edge rows. `spatial.div` does not implement side='c', so write the adjoint by hand in `modulation.py` and check it with a dot-product test.

### 1.6 From ψ to the parameters
The map from the model perturbation δ to w is the one the image term already uses:

| Model | w(x) | Then |
|---|---|---|
| smalldef | L·δ(Rx) (sign flipped if `inv`) | nothing |
| svf | L·DΨ(Rx)·δ(Rx) | `exp_backward(vel00, …)` in `_add_vel` |
| shoot, forward | −L·δ(Ψ(Rx)) | nothing (as now) |
| shoot, backward | L·(I+∇D)(Rx)·δ(Rx) | nothing (as now) |

So G_δ = (existing model adjoint)(G). No new per-model code is needed:
- Call `self.nonlin.propagate_grad(G, H, CoordinateImage, phi00, aff_left, right, inv, psi)`.
- G goes in as D "channels", H as D(D+1)/2 symmetric channels.
- `CoordinateImage` is a pseudo-image whose `pull_grad`/`grad` return the identity (channel i has gradient e_i). It needs `.shape`, `.pull_grad(grid, rotate=False)` and `.grad()`.
- The existing `jg`/`jhj`/push/rotation then compute Lᵀ, DΨᵀ, push_R (or push_{Ψ∘R}) and signs for every model, including `Nonlin2dModel`.
- With equal lattices this is algebraically identical to the current image-term path. With different lattices it is what `_push_grad_fixed` already does.

Note: `exp_backward` is DARTEL's approximation, not the exact adjoint of `exp_forward` (`test_svf_backward.py` allows 8%). "Exact" for SVF therefore means exact up to that existing approximation.

### 1.7 Affine part (interleaved)
Both block steps must evaluate the same objective. So in `do_affine` (affine with a nonlinear component), c must also be the local c(x). `do_affine_only` is unchanged (constant J; identical).

- **Gradient, exact, by the adjoint route.** ∂E/∂q_k = Σ_x G(x)ᵀ dψ_k(x), with the same dψ_k the image term uses:
  - 'm' part: dL_k·[φ_right(x); 1]
  - 'f' part: jac(x)·dR_k·[x; 1], with jac = L·DΨ(Rx)

  This includes the term in which a right-affine change moves the sampling point of the nonlinear field (it involves ∇²φ times the lever arm |x|, and is not negligible). No second derivative is formed explicitly.
- **Gauss-Newton Hessian, pointwise.** dc_k(x) = uᵀ dJ_k(x) v, with dJ_k(x) = dL_k L⁻¹ J(x) + J(x) R⁻¹ dR_k (linear parts). Using the identities of 1.4:
  dc_k = uᵀ dL_k L⁻¹ (Mm⁻¹ gw) + (Jᵀu)ᵀ R⁻¹ dR_k a.
  - The 'm' part is exact (the stencil commutes with a constant linear map).
  - The 'f' part drops the ∇²φ term. That is acceptable in the Hessian, which stays an outer product and so PSD.
  - With φ = 0 this reduces to the current `djac = dL·R + L·dR`.
- **Change to `affine_derivatives`.** Add optional per-term vector fields `gwarp` (G_J for the 'm' term; jacᵀ G_J for the 'f' term) contracted with dψ_k for the gradient. When given, exclude `m·dc` from the gradient but keep it in `a` for the Hessian.
- No affine/velocity cross-Hessian is needed in interleaved mode.

---

## 2. Objective and probabilistic interpretation

### 2.1 Is it a well-defined −log-likelihood? Yes.
- W(x; θ) is a deterministic function of θ, so E(θ) = Σ f ρ_λ(W) + normaliser(λ) is a function of θ alone.
- Generative reading: the data are the fixed label voxels x, in fixed space. Each lies at distance r from the warped structure ψ⁻¹(S_m), with r half-normal (or half-t) with precision λ in fixed mm. W = c·D is the first-order estimate of r: |x − ψ⁻¹(p)| ≈ |J⁻¹(ψ(x) − p)|.
- The noise is isotropic in the space whose measure does not depend on θ.

### 2.2 Log-normaliser Σ log c(x): omit.
- A −Σ f log c term arises only under the other reading: the datum is the moving-space distance D, with heteroscedastic precision λc².
- That term is unbounded below under compression: a global scale s gives c = 1/s and −log c = log s → −∞ as s → 0, while c·D stays bounded. It would reintroduce the shrink preference of the unmodulated loss (scale collapsing to 0.002 in Exp 5b), now also available locally to the SVF.
- Σ log c is not the Jacobian of any change of variables of the data x. That would be log|det J|, which belongs to the unmodulated model with moving-space noise.
- With the term omitted, W is invariant to first order under local similarity for structures with no counterpart. No scale preference remains, up to the linearisation caveat below.

### 2.3 Residual caveat: linearisation scale.
- c extrapolates a 1-voxel J over a distance D. If J varies on a scale shorter than D, W is no longer the true distance.
- The exact gradient can then lower W by stretching ψ along n in a 1-voxel neighbourhood of a label voxel with a large residual. Only the regulariser resists this.
- Frozen c cannot exploit this. It has the opposite defect (2.4).
- Decision point after step 5 of the phasing; mitigations are in Open question 3.

### 2.4 What frozen c optimises.
- Its direction is the gradient of Q(θ|θ_t) = Σ f ρ(c_t D(ψ_θ)).
- Q does not majorise E, and ∇Q ≠ ∇E at θ_t. It is neither an MM scheme nor a fixed-point scheme for E.
- Its direction always pulls ψ(x) toward the structure, including for unmatched voxels, where the exact total derivative cancels. Example: global scale about a point structure gives dW/ds = 0 exactly, but |x|/s with frozen c.
- The iteration stops where the line search on the true E rejects this biased direction. That point is not a stationary point of E, so it is not a MAP estimate.

### 2.5 `-w auto`.
- λ is MAP-estimated from Σ f W² with the current local c. The closed form, the IRLS for Student-t and the Gamma prior are unchanged.
- The value is the profiled objective. By the envelope argument, the gradient with λ held fixed is exact, J-term included, because γ = g·m carries λ.
- Side effect to document: the profiled objective is close to (N/2) log S, so the pull of the J-term relative to the regulariser grows as the fit improves. This is the same mechanism as the level-dependent λ seen in Exp 5a.

---

## 3. Gauss-Newton Hessian

Per residual: dr_x = Σ_y α_{x,y}ᵀ w(y), with
- α_{x,x} = c·gv (plus the edge-stencil diagonal entries)
- α_{x,x±e_j} = m·u·v_j·s_j(x, x±e_j), with |s_j| = ½ in the interior

The solver (`solve_grid_fmg`/`solve_grid_sym`) accepts only a per-voxel symmetric D×D Hessian.

| Option | Hessian | Assessment |
|---|---|---|
| (a) frozen | H = h c² gv gvᵀ | PSD. With the exact gradient and the default Wolfe line search, −(H+L)⁻¹∇E is a descent direction (H+L ≻ 0), so E decreases monotonically to a stationary point of E. It under-estimates curvature in the high-frequency directions the J-term excites, where it relies on L and backtracking. |
| (b) diagonal majoriser | Jensen bound, below | Block-diagonal, PSD, H̃ ⪰ H_GN(full). A unit step minimises a majoriser of the GN quadratic model. Conservative for residuals with large D. |
| (c) full GN | Σ h (dr)(dr)ᵀ through the stencil | Couples a (2D+1)-point star. Needs a matrix-free data-Hessian operator inside the FMG/CG solvers: cross-cutting. Not recommended. |

### Bound for (b)
For any π_{x,y} > 0 with Σ_y π_{x,y} = 1: (Σ_y t_y)² ≤ Σ_y t_y²/π_{x,y}.

With the Jensen-optimal π_{x,y} = ‖α_{x,y}‖/S_x and S_x = Σ_y ‖α_{x,y}‖ (interior: S = c|gv| + |m||u|‖v‖₁):

**H̃(y) = Σ_x h_x S_x α_{x,y} α_{x,y}ᵀ / ‖α_{x,y}‖**

- Centre: the usual h c² gv gvᵀ, inflated by κ = S/(c|gv|) ≥ 1.
- Neighbours: scatter (h S |m||v_j| / |u|)·u uᵀ with the absolute-value stencil adjoint |S_j|ᵀ.
- κ → 1 where D → 0 (matched structures), so the bound is tight where the fit matters.
- κ ≈ 1 + D[voxels]·‖n‖₁ for far residuals. These are mostly unmatched voxels, and under Student-t they are already down-weighted through h.
- Edge rows are handled by treating every stencil entry as its own Jensen term (still a valid bound).
- H̃ then goes through `propagate_grad` and `exp_backward` like any block Hessian.

### Recommendation
- Exact gradient with (b) as the default, matching the library's precedents (the `_push_grad_fixed` majoriser and the factor 2 in the symmetric affine).
- Keep (a) behind a module constant.
- Decision rule in step 5: if (b) needs more than 1.5× the evaluations of (a) for the same TRE on Exp 5b, make (a) the default. It is still convergent with the line search.

### Is the current frozen-c scheme (frozen gradient and Hessian) acceptable as a cheap phase 1?
- Only as a heuristic. It is not a valid MM or fixed-point iteration for E (2.4).
- It is acceptable to ship as an explicit `frozen` derivative mode for comparison.
- It should not be the default: the answer is then not the MAP of the stated objective.

---

## 4. Robustness

- **Folds, det J ≤ 0, blow-up of |J⁻¹n|.**
  - As σ_min(J) → 0, c → ∞. This acts as a barrier at label voxels, but the gradient grows like 1/σ_min².
  - Safeguard: where det J_w ≤ `DET_MIN` (e.g. 1e-3) or c > `C_MAX` (e.g. 8), set c = `C_MAX` and zero u at those voxels. The gradient stays consistent with the clamped objective.
  - Count the clamped voxels at verbose ≥ 3.
  - The clamp is inactive for an affine, so affine equality is preserved.
- **`DISTANCE_EPS` and the medial axis.**
  - As gv → 0 (inside labels, on medial axes), c → 1 and u → 0 smoothly, and γ ∝ D·g also vanishes on the structures.
  - Exp 5d showed insensitivity over ε from 1e-8 to 1e-2. Keep 1e-6.
  - n flips across the medial axis, so c (and W) is discontinuous there for anisotropic J. This is an existing property (0.6% of voxels in Exp 5d).
  - Guard the ‖α‖ and |u| divisions in the majoriser with the same ε.
- **Stencil boundary.**
  - One-sided edge rows with an exact hand-written adjoint.
  - Axes of size 1 (2D, `Nonlin2dModel`): `torch.gradient` fails. Use the affine column, or the identity, for that axis, with a zero adjoint.
  - Voxels whose ψ leaves the warped image's field of view are already handled by `warped_mask`.
  - ψ sampled with `bound='zero'` outside the velocity lattice is still continuous; no special case.
- **Pyramid.**
  - J is differenced on each level's static lattice with that level's voxel-to-world matrices, which `Modulation` already uses.
  - D in voxels is smaller at coarse levels, so the majoriser is tighter there.
  - If the velocity lattice is coarser than the image (e.g. `-v 2 mm`), ψ is piecewise linear and central differences average the kinks: acceptable.
- **Dtype.** Per-voxel 3×3 inverses in double are affordable. Cast T, G and H back to the image dtype.

---

## 5. API and CLI

- **CLI.** `@loss edt --jacobian {auto|affine|local}`, via `loss.add_suboption('edt', …)` in `nitorch/cli/registration/register/parser.py`. Pick a short flag only if one is free.
  - `affine`: constant c (current behaviour).
  - `local`: per-voxel J of the full transform.
  - `auto`: `local` if a `@nonlin` is present, else `affine` (the two are identical without a nonlinear part).
  - Default: `affine` until step 5 validates, then `auto`.
  - Resolve `auto` in `build_losses` (`cli.py`, about lines 673–705) and pass it to `make_image`. Update the `--modulate` help text, which says "affine part of the transform".
- **Python.**
  - New `Image` attribute `modulation_jacobian = 'affine'` next to `modulation`: `objects.py:377–405`, `ImagePyramid` property at `:629`, pyramid propagation at `:668–744`.
  - `pairwise_makeobj.make_image(..., modulation_jacobian=)`.
  - It applies to 'distance' channels only; 'density' channels keep the affine determinant (document; out of scope).
- **Where the code lives.**
  - `nitorch/tools/registration/modulation.py`:
    - `local_jacobian(psi)`, its adjoint and absolute adjoint;
    - `Modulation` generalised to a batched `jac` of shape (*spatial, D, D), replacing `.T` by `transpose(-1,-2)` (no new class);
    - new methods `warp_derivatives(g, h, warped)` → (G, H) and `dfactor_local(djac_left, djac_right, …)`;
    - the clamp;
    - `CoordinateImage`;
    - `affine_derivatives(..., gwarp=None)`;
    - module constants `LOCAL_GRADIENT = 'exact'|'frozen'`, `LOCAL_HESSIAN = 'majoriser'|'frozen'`, `C_MAX`, `DET_MIN`.
  - `nitorch/tools/registration/pairwise_impl.py`:
    - `_modulation(..., local=False)` computes J from ψ when `moving.modulation_jacobian == 'local'` and the caller is `do_vel` or `do_affine`;
    - `do_vel` (about lines 1163–1241) branches to the single `propagate_grad` call with `CoordinateImage`;
    - `do_affine` (about lines 1487–1605) passes `gwarp` and the local `dc`;
    - `do_affine_only` is untouched.
  - `nitorch/tools/registration/losses/edt.py`: docstring only.
  - `nitorch/tools/registration/objects.py`: attribute plumbing only. No changes to the model classes or to the loss↔model interface.

---

## 6. Tests

New file `nitorch/tests/test_registration_modulation_local.py`, plus additions to `test_registration_modulation.py`.

1. **Stencil.** Dot-product test ⟨S[w], T⟩ = ⟨w, SᵀT⟩ in double, 2D and 3D, including an axis of size 2. J of an affine ψ equals the matrix exactly, edges included. Port `test_local_jacobian_matches_autograd` from `experiments/edt/common/test_common.py`.
2. **Affine equality.** With φ = 0:
   - the local `factor` equals the library `factor` (port `test_local_modulation_affine_equals_library`);
   - `do_affine` in local mode returns the same value, gradient and Hessian as `affine` mode;
   - `do_vel` returns the same value.
3. **Autograd wrt ψ (kernel level).**
   - Analytic D(y) and n(y), with n detached (the lagged-n objective); ψ = identity + smooth random field; E = Σ f ρ(D(ψ)·c(S[ψ], n)).
   - `torch.autograd.grad(E, ψ)` must equal G from `warp_derivatives` (`allclose`, double).
   - Run a second time with a planar D (zero curvature) and n not detached: it must also match, which documents exactly what is neglected.
4. **Autograd/finite-difference wrt v (end to end, through `PairwiseRegisterStep.do_vel`), on a 12³–16³ grid with a planar-ramp moving distance map.**
   - smalldef, equal lattices: directional finite differences match ⟨grad, dv⟩ to rtol 1e-4.
   - smalldef, 2× coarser velocity lattice: the same.
   - svf: cosine > 0.99 with autograd through `spatial.exp_forward`, and relative error < 0.08 (the tolerance of `test_svf_backward.py`).
   - One backward-term case (`--space moving`).
5. **Affine gradient with φ ≠ 0.** Finite differences of the `do_affine` value against its gradient, for affine positions 'm', 'f' and 's'. In 'm', also check that the pointwise Σ g·m·dc_k equals Σ G_J·dψ_k.
6. **Majoriser.** On a 4³ grid:
   - build the dense full-GN matrix by autograd Jacobian of the residuals wrt ψ;
   - assert blockdiag(H̃) − H_GN is PSD (smallest eigenvalue ≥ −1e-10);
   - assert each block is PSD.
7. **Descent.** For a random smooth v on a tube phantom: ⟨∇E, d⟩ < 0 with d the registration's GN step, and E(v + t·d) < E(v) for small t. Run for both Hessian modes.
8. **Clamp.** A folded ψ gives finite c ≤ `C_MAX` and finite derivatives.
9. **Regression (Exp 5b, cheap).**
   - 32³–40³ phantom of 6–8 thin random segments; truth = similarity (s = 1.1) plus one smooth bump.
   - One-sided `@loss edt`, `@affine similitude`, `@nonlin svf`, reduced settings as in Exp 5.
   - Assert: with `local`, fitted scale within ±7% of truth and endpoint TRE below the initial TRE; with `affine`, scale off by more than 15% or TRE above initial.
   - Tune the phantom so the constant-c failure reproduces on 2 seeds before asserting it. Otherwise assert only the `local` half.
   - Mark slow if it takes more than 30 s.
10. **CLI.** `--jacobian` parsing and `auto` resolution. One symmetric run smoke test.

---

## 7. Phasing, cost, risks

### Steps (one Opus task each)
1. **Kernels** — `modulation.py`, new test file (tests 1, 3, 6, 8). Jacobian, adjoints, batched `Modulation`, `warp_derivatives` with both Hessian modes, the clamp.
2. **Nonlinear step** — `pairwise_impl.py` (`_modulation`, `do_vel`), `objects.py` and `pairwise_makeobj.py` (attribute), `CoordinateImage` (tests 2-value, 4, 7). Verify the symmetric-storage layout of `regutils.jhj` for K(K+1)/2 input before relying on it.
3. **Affine step** — `pairwise_impl.py` (`do_affine`), `modulation.py` (`affine_derivatives(gwarp)`, `dfactor_local`) (tests 2-derivatives, 5).
4. **CLI and docs** — `parser.py`, `cli.py`, docstrings of `modulation.py` and `edt.py` (test 10). Default stays `affine`.
5. **Validation and default** — rerun Exp 5b and the Exp 6 filaments with the library option, in three modes: frozen, exact gradient with frozen Hessian, exact gradient with majoriser.
   - Record TRE, scale, evaluation counts and clamp counts.
   - Choose `LOCAL_HESSIAN`, decide whether J needs smoothing (2.3), add regression test 9, and switch the default to `auto`.
   - Files: `experiments/edt/exp5_weighting`, the test file, the parser default.
6. **Optional** — the curvature term (Open question 1); evaluating J, c and T only at label voxels (f > 0), which could remove most of the 0.22 s; retiring `experiments/edt/common/local_jacobian.py` in favour of the option.

### Cost per iteration at 72³, relative to frozen c (about 0.95–1.0 s, of which 0.22 s is J and c)
- Value-only evaluations (line search): unchanged.
- Gradient evaluations add T (9 channels), the adjoint (D² shifted adds) and the majoriser (6×D channels of shifted adds).
- They save the duplicate `pull_grad` that `propagate_grad` currently performs (Issues found, item 2).
- The pushes are the same size as now when lattices differ (D and D(D+1)/2 channels).
- Estimate: +5–15% per gradient evaluation, and about 36·N transient floats. This is an estimate, not a measurement.
- Affine steps: +0.2 s for J; `dc` is pointwise as now.

### Risks
- **Local-stretch exploit of the linearisation (2.3).** The exact objective may fit unmatched structures by 1-voxel dilation. Detect it in step 5 from the det J histogram at label voxels.
- **Slow early iterations with the majoriser.** κ is large when everything is far.
- **Curvature term omitted.** The gradient is not the true gradient for anisotropic local J on curvilinear structures (Issues found, item 1). The line search guards the value, but stationarity is approximate.
- **`exp_backward` is approximate.** The SVF tests can only be as tight as the existing ones.
- **`CoordinateImage` relies on `propagate_grad` using only `pull_grad`, `grad` and `shape`.** This was verified by reading the SVF, smalldef, shoot and 2D variants; the implementer should re-check.
- **The Exp 5b/6 "local" results used a different affine-step objective** (Issues found, item 3), so the library numbers may differ from 0.85/1.30 mm.

---

## 8. Open questions for the maintainer

1. **Curvature term.** Accept the lagged-normal objective, consistent with the current affine derivatives? Or add the term D·∇²D·∂c/∂n? It can be obtained with no extra pulls as ∇²D ≈ S[gv∘ψ]·J⁻¹, but it is noisy near medial axes.
2. **Default.** Switch `@loss edt` to `auto` (local when a `@nonlin` is present) within #291, or in a follow-up? Keep `frozen` as a user-visible mode or as a module constant only?
3. **Scale of J.** A 1-voxel stencil, or J smoothed or computed at the velocity-lattice scale to block the local-stretch exploit? To be decided on the step 5 evidence.
4. **Folds.** Clamp (c ≤ `C_MAX`, zero derivative when active), or leave the barrier and rely on the regulariser?
5. **Future direction.** Is the non-linearised distance W = |x − ψ⁻¹(p)| through the inverse warp (`exp2`) of interest? It needs no Jacobian and has no linearisation exploit. Likewise local `density` modulation, which the same T/Sᵀ machinery gives with ∂c/∂J = det·J⁻ᵀ.

---

## Issues found

1. **`nitorch/tools/registration/modulation.py:40–41` (docstring), `:199` and `:269` (`affine_derivatives`).** The dependence of the distance factor on ψ through n = ∇D(ψ) is dropped from the gradient, not only from the Hessian. "As in Gauss-Newton" is misleading: GN drops curvature in the Hessian only.
   - The missing term is D·∇²D·J⁻ᵀJ⁻¹n/c. It vanishes for similitude or rigid J and for planar structures. It is O(1) for point-like and curve-like structures under anisotropic J.
   - Numerical check run by the planning agent (point structure, J with singular values of roughly 1.5/0.7/1.1): the library's c·n differs from the exact ∂W/∂ψ by 56% in relative norm.
   - It affects 12-parameter `@affine affine` EDT runs (e.g. Exp 5d) and will affect any local-J mode.
   - `nitorch/tests/test_registration_modulation.py:4` only tests a linear image, where the term is zero.
2. **`nitorch/tools/registration/pairwise_impl.py:1166`.** `mod, _ = _modulation(...)` discards the `mugrad` it just pulled; `propagate_grad` then pulls it again at the same ψ (`objects.py:2045`, `:2164`, `:1846`). Performance only.
3. **`experiments/edt/common/local_jacobian.py:115`.** Affine steps keep the affine-only c while nonlinear steps use the local c. The two interleaved steps therefore evaluate different objectives, and the Exp 5b/6 "local" numbers were obtained that way.
4. **`experiments/edt/common/local_jacobian.py:39`.** `torch.gradient` fails on axes of size 1 (2D, `Nonlin2dModel`). Handle this in the library version.
5. **`experiments/edt/common/local_jacobian.py` (module docstring).** It describes the lagged-c step as a "fixed-point" step. It is not a fixed-point iteration of the modulated objective (2.4).

## Critical files for implementation
- `nitorch/tools/registration/modulation.py`
- `nitorch/tools/registration/pairwise_impl.py`
- `nitorch/tools/registration/objects.py`
- `nitorch/cli/registration/register/cli.py` (and `parser.py` in the same folder)
- `experiments/edt/common/local_jacobian.py` (reference implementation; tests to port in `experiments/edt/common/test_common.py`)
