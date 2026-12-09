# Modulated EDT distance under nonlinear warps: derivation and recommendation

> Follow-up to [`PLAN_local_jacobian.md`](PLAN_local_jacobian.md), answering the maintainer's decision 3 (no heuristics: use a linearisation of, or a bound on, the true distance). Derivation by a Fable planning agent (plan only; nothing was run, all costs are estimates). Status: **awaiting maintainer decision** on section 5. If accepted, it supersedes sections 1–4 and 6 of `PLAN_local_jacobian.md` as listed in section 4 below.

**Recommendation:** replace W = c(x)·D by the exact corresponding-point distance U(x) = |x − ψ⁻¹(p*)|. ψ⁻¹(p*) is found by a Newton solve on the forward warp, at label voxels only. This is the inverse-warp distance that was declined "for now". It is the principled answer, and it is cheap because no inverse grid is needed.

## 1. Verdict on the starting observations

Notation, in world mm: X is a label voxel, Y = Ψ(X), n = ∇D(Y) (unit), P* = Y − D·n ∈ S_m, X* = Ψ⁻¹(P*), J = ∂Ψ/∂X.

1. **The current factor is the left-endpoint rule.**
   - U(X) = |X − X*| = D·|∫₀¹ J(Ψ⁻¹(Y − tDn))⁻¹ n dt| ≥ d(X), because P* ∈ S_m.
   - c·D = D·|J(X)⁻¹n| is the left-endpoint rule for that integral. Its error is |U − cD| ≤ ½ D² Lip(J_{Ψ⁻¹}), of either sign, so **c·D is a bound on nothing once Ψ is nonlinear.**
   - Equivalently, X − J(X)⁻¹Dn is the first Newton iterate for solving Ψ(z) = P* from z = X. The current model is the length of one Newton step.
   - This explains the exploit. A stretch by s in an ε-ball centred on X (keeping Ψ(X) fixed) changes c·D by D·c·(1 − 1/s), independent of ε. It changes U by exactly 0, since neither Ψ(X) nor Ψ⁻¹(P*) moves.
   - By the fundamental theorem of calculus, the exact integral is just two endpoint evaluations of Ψ⁻¹, so the exact rule is simpler than any quadrature.
2. **The sensitivity lives at the foot point.**
   - Exact: δU = bᵀ[δΨ(X*) − P·δΨ(X)], with ê = (X − X*)/U, b = J(X*)⁻ᵀê and P = ∂P*/∂Y = I − nnᵀ − D∇²D.
   - The term at X is the correspondence sliding along S_m. It vanishes when ê is normal to the warped structure at X*, i.e. when U = d. It does not involve ∂J.
   - With n lagged (maintainer decision 1), P = I − nnᵀ, so **δU = κ·n·δΨ(X) + b·[δΨ(X*) − δΨ(X)], with κ = b·n.**
   - For an affine Ψ this is identical to the library: κ = c and b·[δΨ(X*) − δΨ(X)] = D·uᵀδJ·v.
   - The 1-voxel stencil term SᵀT of the first plan is the same force couple with a lever arm of one voxel instead of D. The nodal forces are therefore about D/h too large and local: that is the exploit, seen in the derivative.

## 2. Candidates

| | Status | Affine exact | Local-stretch exploit | Derivatives | Extra cost |
|---|---|---|---|---|---|
| **(a) U = \|X − Ψ⁻¹(P*)\|** | Exact corresponding-point (ICP) distance; upper bound of d for any diffeomorphism | Yes: value, gradient and pointwise GN | **Impossible:** U ≥ d, and U has no ∂J dependence | Two point masses per label voxel, at Ψ(X) and Ψ(X*); no stencil | A few point pulls at N_lab points |
| (b) K-node quadrature | Order 1 (left, right), order 2 (midpoint, trapezoid); error divided by K or K² when composite; not a bound | Yes (weights sum to 1) | Reduced by the largest weight, not removed; trapezoid only halves it | K stencil adjoints at off-lattice nodes, plus node-position terms needing ∇J | At least K times the plan's J-term |
| (c) Linearise at X*: D·\|J(X*)⁻¹n\| | Right-endpoint rule, order 1, not a bound | Yes | Moved to X*, same size | As the plan, at off-lattice X* | Needs X* anyway, so (a) dominates it |
| (d) D·sup_z\|J(z)⁻¹n\| | Rigorous upper bound of U | Yes (directional form only) | Impossible | Non-smooth argmax; one compressed voxel raises W everywhere | Loose by the dynamic range of J (2–3× in Exp 5); unusable in GN |
| (e) Keep c(X), rely on the regulariser | **No theorem exists** | Yes | Present | As the plan | None |

- **Why (e) fails.** A stretch of amplitude (s−1) in an ε-ball costs about (s−1)²ε³ in membrane, linear-elastic or absolute energy, which tends to 0, while the gain λD²(1 − 1/s²) is fixed. Bending costs about (s−1)²/ε, but H² does not embed in C¹ in 3D, so there is no pointwise control of J. At lattice scale h the exploit pays when λD²h ≳ β, and `-w auto` raises λ as the fit improves.
- **Quadrature nodes for (b)** are Ψ⁻¹(γ(t_k)), so (b) needs the inverse too. The inverse-free form is the ODE ż = −J(z)⁻¹Dn, whose Euler step is the current model.
- **Likelihood reading.** All of (a)–(c) keep it: W is a deterministic function of θ, the noise is isotropic in fixed mm, and there is no log c term. For (a) it becomes exact: x is half-normal about its corresponding warped point (the ICP point-to-point model), not a first-order estimate of it. `-w auto` is unchanged.

**Ranking:** (a) ≫ (b) with K ≥ 2 > (c) > current plan > (d), (e).

## 3. Recommended design: (a), as a point computation at label voxels

- **Value.** For each voxel with f > 0, solve Ψ_h(Z) = P* by damped Newton on the forward warp, using `pairwise_points.warp_points(Z, phi00, left, right, lattice, jacobian=True)`.
  - Ψ_h is the same trilinear, zero-bound warp as the dense forward pass, and it is defined outside the fixed field of view.
  - Start from Z₀ = X − J(X)⁻¹Dn. For an affine Ψ the residual is already zero, so the nonlinear code path gives the library value to round-off.
  - Set cmod = W/D at label voxels and 1 elsewhere; the loss is untouched.
- **Models.** The same code serves svf, shoot, smalldef, 2D and the backward term (ψ_b, via `inv`). No `exp2`, `iphi` or `grid_inv` is needed.
- **Derivatives.** By the implicit function theorem (exact for Ψ_h once Newton has converged, n lagged), each label voxel gives two gradients with respect to warped points:
  - g·(κn − b) at X;
  - g·b at X*.

  The 2N points go through the existing `propagate_point_grad` → `push_point_derivatives` → `exp_backward` chain, and through `points_to_affine` for the interleaved affine step. `CoordinateImage`, the stencil S and its adjoint are not needed.
- **Hessian.** dr = α₀·δΨ(X) + b·δΨ(X*), with α₀ = κn − b and S = |α₀| + |b|. The Jensen majoriser is
  - H(X) = h·S·α₀α₀ᵀ/|α₀|
  - H(X*) = h·S·bbᵀ/|b|

  Both are PSD and their sum majorises the GN term, by (t₀ + t₁)² ≤ S(t₀²/|α₀| + t₁²/|b|). The inflation S/|b| is at most 2 along n and independent of D, against 1 + D‖n‖₁ in the first plan. For a locally similar J, α₀ = 0 and it is tight.
- **New machinery.** `push_point_derivatives` and `points_to_affine` take a diagonal (N, D) Hessian only. They must accept a rank-one or symmetric D×D Hessian per point. This is the only interface change.
- **Cost at 72³ (estimate).** With thin labels (about 10³–10⁴ points) the Newton pulls and the 2N-point push are milliseconds. The plan's dense J and c (0.22 s), T, SᵀT and dense majoriser disappear. Expected to be cheaper than both the first plan and frozen c: roughly the unmodulated 0.87 s plus a few percent. Cost scales with N_lab, so thick labels (about 10⁵ points) cost about one dense pull per Newton iteration.

## 4. Changes to `PLAN_local_jacobian.md` if accepted

**Summary of the design:** replace the Objective, Derivatives, Interface and Hessian bullets with section 3 above.

**Section 1**
- **1.2 (replace).** W(x) = sqrt(|X − X*|² + εD²/nw), with X* = Ψ_h⁻¹(Y − D·gw/√nw). The ε term reproduces `Modulation` exactly for an affine warp (c → 1 as gw → 0). Point-to-plane is dropped.
- **1.3 (keep),** with "each half solves on its own ψ".
- **1.4 and 1.5 (delete)** dc/dJ, S and Sᵀ. Replace with: δW = κ̃·gw·δΨ(X) + b·[δΨ(X*) − δΨ(X)], where b = J_w(X*)⁻ᵀê, ê = (X − X*)/W and κ̃ = (b·gw)/√nw + εD/(nw·W). For an affine warp, κ̃·gw = c·gw.
- **New 1.5: solver.** Damped Newton on `warp_points`, tolerance 1e-3 voxel, a maximum iteration count as a solver constant (not a model parameter), and a count of non-converged points at verbose ≥ 3. No fold handling (decision 4).
- **1.6 (replace)** the table and `CoordinateImage` with: 2N point gradients → `propagate_point_grad(g, H, cache, L, inv=loss.backward)`. Keep the `exp_backward` note.
- **1.7 (replace).** The affine gradient and Hessian come from `points_to_affine` on the same 2N points. Both are exact pointwise, including the ∇²φ lever-arm term the first plan dropped. `do_affine_only` is unchanged.

**Section 2**
- **2.1.** Replace "first-order estimate of r" with "W is the distance from x to its corresponding warped point ψ⁻¹(p*); d ≤ W for any diffeomorphism; equality for point structures and locally similar warps".
- **2.2.** Keep.
- **2.3 (replace)** with "Why not c(x)·D": the left-endpoint rule, the ε-ball counterexample, and the absence of a regulariser theorem (candidate (e)).
- **2.4.** Keep, as rationale only. Delete the `frozen` mode.
- **2.5.** Keep; γ no longer appears.

**Section 3 (replace)** with the majoriser of section 3 above. Delete options (a), (c) and the 1.5× decision rule.

**Knock-ons outside sections 1–3 and 6**
- Section 4: remove the clamp, the stencil-boundary items and the size-1 axis issue.
- Section 5: only the `modulation.py` and `pairwise_impl.py` point path, plus the `pairwise_points.py` Hessian extension.
- `modulation.py` docstring: its "upper bound" claim becomes true for nonlinear warps.

**Section 6**
- Drop tests 1 (stencil), 8 (clamp) and 10 (CLI).
- **Test 2.** Unchanged in intent: φ = 0 gives the library value, gradient and Hessian.
- **Test 3.** Analytic diffeomorphism with n detached; autograd through an unrolled, converged Newton solve must equal the two-point formula (double, 1e-6). Add: Newton converges in 0 iterations for an affine warp.
- **New: bound.** Random smooth diffeomorphism and a point-cloud S_m: W ≥ brute-force d at every label voxel, with equality for a single-point S_m.
- **New: no exploit.** A stretch in a 1-voxel ball centred on X leaves W unchanged to 1e-6, while c(X)·D drops by D·c·(1 − 1/s).
- **Tests 4, 5 and 7.** Unchanged, through the point chain.
- **Test 6.** Dense GN from the autograd Jacobian against the pushed majoriser: PSD difference.
- **Test 9.** Unchanged. Add the assertion that det J at label voxels shows no 1-voxel spikes.

## 5. Open questions for the maintainer
1. **Lagged n or lagged foot point?**
   - P = I − nnᵀ (lagged n) is the only choice that reproduces the current affine derivatives, so it is kept here.
   - P = 0 (ICP: P* held fixed during the step) is exact for point structures and needs no Jensen split (one point per residual). Each step then minimises a true upper bound of Σρ(d), but the affine derivatives change.
   - The exact P needs ∇²D.
2. **Is "ψ⁻¹ := Newton inverse of the interpolated forward warp" acceptable for every model?** The alternative for svf and shoot is the model inverse (exp(−v), iphi). That gives W ≠ 0 at D = 0 through inverse-consistency error unless W is written |iψ(y) − iψ(p*)|, needs a second propagate chain, and leaves smalldef without an exact answer.
3. **Rank-one Hessian in the point chain.** Extending `push_point_derivatives` and `points_to_affine` also touches `@points` code (#295). Is that acceptable, or should the X-term stay on the dense `propagate_grad` route?

## Critical files for implementation
- `nitorch/tools/registration/modulation.py`
- `nitorch/tools/registration/pairwise_points.py`
- `nitorch/tools/registration/pairwise_impl.py`
- `nitorch/tools/registration/objects.py`
