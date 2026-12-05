# Adversarial verification of round-1 item "theory" (I3: P1 sandwich, P2 gate theory, R02 transfer)

Verifier directory: `rsi/round_01/theory/verify/`. All numbers below were produced by the verifier's own scripts in
this directory, using fresh seeds and, wherever possible, independent code paths. The implementer's library
(`p1_lib.py`) is imported only to evaluate the implementer's own bounds against the verifier's references. Nothing
outside this directory was modified.

Every statement carries its evidence type: **[proof]** (re-derived by hand), **[symbolic]** (sympy),
**[numeric: n, seed, SE]**, or **[static]** (code reading).

## 0. Bottom line

* **P1 (identity, Bhattacharyya upper bound, Cauchy–Schwarz lower bound, closed forms, A.3/A.4 reduction): confirmed.**
  I re-derived every proof. The closed forms match 2-D quadrature to 2e-13. sympy confirms the A.4 reduction for
  n = 1..6, and the numerics match to 7e-15 up to n = 30.
* **All tightened bounds are valid.** I found no counterexample in 192 instances (L = 1, 2) checked against a
  *deterministic* quadrature truth, with relative accuracy about 1e-11. I found none in 72 instances (L = 4, 8)
  checked against my own bounded-weight IS (a different proposal from the implementer's). The prototype values
  re-implemented with my own closed-form code agree with the implementer's to 1e-12: GCS 0.600211, dictionary 0.603728,
  regression with 43 features 0.621785. Monte Carlo of the explicit 127-feature predictor agrees with 0.613280.
* **Wrong headline number (medium).** The generalised-Chernoff optimiser did not converge on the prototype pair
  RBF–linear_trend. The reported value 7.578e-3 equals the 2-component start. The implementer's own
  `genchernoff_pair_log`, evaluated at my θ, gives 6.512e-3. So the prototype generalised-Chernoff bound is
  **≤ 0.624225, not 0.625292**, and the "exponential-majorant ceiling 0.6253" in Sec. 4.3 and in the R08 verdict is
  wrong. The theorem itself is fine.
* **Gate-objective conclusion is confounded (medium-high).** "Regression onto m(X) beats ID-CE by 40%" reproduces.
  But a **soft-label CE against the exact posterior w(X)** does just as well. That objective is not forecast-aligned:
  it has the same population objective as ID-CE, only without label noise. Paired distill − softCE is
  −1.8e-5 ± 0.6e-5 on the prototype training set and **+5.0e-5 ± 0.6e-5 on a fresh training set**. Simply plugging in
  the closed-form Bayes gate, with no training at all, is equally good. The 40% gain therefore comes from using the
  known prior to denoise the labels, not from forecast alignment. The conclusion "the right gate objective is the
  forecast excess risk / m(X)" is not supported.
* **Prototype R_Bayes (minor).** The implementer reports 0.608729 ± 0.000016. My stratified MC over 1.12e8 histories
  gives **0.6086974 ± 0.0000042** (z = −1.9). My defensive IS gives 0.6087165 ± 0.0000106. The closed-form regression
  risk minus my paired MC excess gives 0.6087066 ± 0.0000131. My best value is 0.60870 ± 0.00001. The sandwich
  claims are unaffected.
* **R02.** The inequality, the mixture lemma and the finiteness criterion are confirmed. The AR(0.5) numbers
  reproduce (bound 0.2175 vs 0.2152; measured 0.01137). For the sinusoid, the in-prior moment of order a' = 7.67 is
  **not Monte-Carlo-converged**. Its estimate rises from 0.34 at n = 2.5e5 to 0.70 at n = 2e6, and is 0.65 at n = 4e6;
  the implementer had 0.485 ± 0.034 at n = 2e6. The bound is therefore about 2.03, not 1.55, so the looseness is about
  200×, not 154×. The quoted delta-method SE (7%) is not trustworthy.
* **Other numerical claims reproduce with fresh seeds.** These include the P2 decomposition, Theorem A, C1, C2, the
  local Fisher-pencil ratio (n = 4.8e5: [0.12, 6.4], out-of-sample top 5.6–6.5) and the two negative gate results
  (weighted CE +0.00095 ± 0.00003; MSE on Y +0.0213 ± 0.0002, with training MSE 0.5973 below the Bayes risk).

## 1. Independent methods (scripts, seeds, sizes)

| script | what it does (independent of the implementer's code unless stated) | output |
|---|---|---|
| `vlib.py` | own mixture class, own Gaussian-exponent integrals, textbook Bhattacharyya, seed bounds, Chernoff-α, **defensive-mixture IS** (proposal = equal mixture of Chernoff geometric means α ∈ {.25,.5,.75}; bounded weights), stratified MC | – |
| `v1_p1_quadrature.py` | 192 instances of the verifier's own generator (L ∈ {1,2}, K ∈ {2,3,5,8}, M ∈ {1,3}; families generic / separated / nested / unident / coincide; nonzero means; Dirichlet π). **Deterministic truth**: L=1 uniform-grid trapezoid (4e5 and 2e5 points must agree); L=2 Rao–Blackwell form T_kj = π_k∫p_k w_j g on the whitened grid of p_k **and** π_j∫p_j w_k g on the grid of p_j (two coordinate systems must agree). All implementer bounds evaluated against it. | `out_v1_quadrature_shard{0,1}.json`, `out_v_analyze.json` |
| `v2_p1_highdim.py` | 72 instances, L ∈ {4,8}, K ∈ {3,5,8}, M ∈ {1,3}; truth = own defensive IS, 2e5 draws per pair (seeds SeedSequence(6660000+i)); + paired MC of the regression predictor | `out_v2_highdim_shard0.json` |
| `v3_prototype_reference.py` | prototype: stratified MC, 1.6e7 histories per mechanism (1.12e8 total, seeds SeedSequence(97000+l)); own defensive IS, 1e6 per pair (seed 424242); own seed bounds and Chernoff-α (199-point grid) | `out_v3_prototype_reference.json` |
| `v3b_prototype_tight_bounds.py` | prototype: own closed-form regression bound (43 features); MC of the implementer's 127-feature predictor (1.4e6 stratified, seed 8080); own closed-form b, G for the implementer's optimised GCS weights and dictionaries + MC of b, G (1.4e6, seed 1357); own generalised-Chernoff re-optimisation | `out_v3b_prototype_tight_bounds.json` |
| `v3c_genchernoff_pairs.py` | per-pair generalised-Chernoff re-optimisation (Nelder–Mead, 25 starts) + the implementer's `genchernoff_pair_log` at the verifier's θ | `out_v3c_genchernoff_pairs.json` |
| `v4_p1e_symbolic.py` | own sympy derivation of A.3/A.4 reduction (n = 1..6), numeric n ≤ 30, 2-D quadrature check of BC/I/G with nonzero means (36 pairs) | `out_v4_p1e_symbolic.json` |
| `v5_p2_decomp.py` | P2 decompositions/bounds on the trained student (2e5, rng 4321), C1, C2 (6e5, rng 8642; KL computed directly) | `out_v5_p2_decomp.json` |
| `v5b_p2_local.py` | Fisher pencil with n = 2.4e5 per sample (seeds 1111, 2222), pooled 4.8e5, out-of-sample Rayleigh quotients, exact finite perturbations of the Bayes gate on a third sample (2e5, seed 3333) | `out_v5b_p2_local.json` |
| `v6_p2_objectives.py` | gate objectives with fixed experts: ID-CE (prototype), ID-CE strict optimiser, **soft-label CE vs w(X)** (new control), distillation onto m(X); prototype training set and a fresh one (SeedSequence 770011, OLS experts refitted); fresh test set 2e5 (rng 97531), paired | `out_v6_p2_objectives.json` |
| `v6b_p2_negative.py`, `v6c_p2_mse_hz.py` | disagreement-weighted CE, MSE-on-Y and MSE-on-h_Z gates, same test set | `out_v6b_p2_negative.json`, `out_v6c_p2_mse_hz.json` |
| `v7_r02.py`, `v7b_r02_renyi.py` | R02: measured transfer terms (4e5 per Q, seeds 1717/2929/3131), in-prior moments (4e6, seed 555777) with sub-sample convergence, own geometric-mixture Rényi bound with feasibility phase, **search for certificates of D_a = ∞** | `out_v7_r02.json`, `out_v7b_r02_renyi.json` |
| `v8_identity_check.py` | identity (a): plain MC of E‖Y−m(X)‖²/M with joint (X,Y) draws (1e6 per instance, 60 instances) vs R_oracle + quadrature ID | `out_v8_identity_check.json` |

Thread caps were `OPENBLAS/OMP/MKL_NUM_THREADS=1`. The longest run was 11.5 min (v3) and peak RSS was below 1.5 GB.

## 2. Proposition P1

**(a) identity [proof + numeric].** I re-derived it. Cov(Y|x) = Σ w_k S_k + Σ w_k (h_k−m)(h_k−m)ᵀ. The pairwise form
Σ_{k<j} w_k w_j‖h_k−h_j‖² = Σ_k w_k‖h_k−m‖² follows from Σ_k w_k (h_k−m) = 0, and E[w_k] = π_k.
Numeric check (`v8`): 60 instances of my generator, each with 1e6 joint (X,Y) draws. MC of E‖Y−m‖²/M against
R_oracle + ID_quadrature gives z with mean −0.11, sd 1.01 and max |z| 2.43, with none above 3. **Confirmed.**

**(b), (c) [proof].** Both steps are correct: p ≥ a_k + a_j and ab/(a+b) ≤ √(ab)/2 for (b); Cauchy–Schwarz with
√(a_k a_j) g = √(a_k a_j g/p)·√(p g) for (c). The equality cases (AM–GM tight iff w_k = w_j; C–S exact iff the
posterior is constant) are correctly stated. Numerics: 0 violations among 184 non-degenerate quadrature instances
(`v1`). Upper/ID is 1.0005–15.8 (median 2.26); lower/ID is 0 to 1 (median 0.73). In the unident family the lower bound
is exact to 8.6e-12 relative. In the 8 exact-zero instances (coincide, K = 2) every bound is below 4e-14 in absolute
value. My bound code and the implementer's agree to 4e-14. **Confirmed.**

**(d) closed forms [proof + numeric].** I re-derived them by completing the square and using the parallel-sum
identity P_k(P_k+P_j)^{-1}P_j = (C_k+C_j)^{-1}. Against my own 2-D quadrature (3001² grid, nonzero means,
36 pairs), the maximum relative error is 2.2e-13 for BC, I and G. The textbook D_B and the exponent algebra agree to
4e-15. **Confirmed.**

**(e) A.4/A.3 reduction [symbolic + numeric].** I did my own sympy derivation for n = 1..6 with symbolic r. P̄ is
diagonal diag(1, 1+r², …, 1)/q, |C_±| = qⁿ, |P̄| = q^{-(n+1)}(1+r²)^{n-1}, (P̄^{-1})_{nn} = q, the upper bound equals
q + r²q^{3/2}(1+r²)^{-(n-1)/2}, and the posterior log-odds equal 2rQ_n/q (A.3). All of these are true. Numerically,
n ∈ {1,2,3,5,8,15,30} and r ∈ {.3,.6,.9} give a maximum relative error of 7.3e-15. **Confirmed.**

**Falsification claim [numeric].** I used two independent test beds with references independent of `p1_lib`. In v1
(192 instances, deterministic truth), *no* bound (seed, Chernoff-α, generalised Chernoff, GCS, dictionary,
regression) exceeds the truth beyond quadrature or floating-point tolerance. The worst relative "violations" are
about 1e-11, all in exact-equality families. In v2 (72 instances, L = 4, 8, defensive IS with median relative SE
0.17%), no slack is below −3 SE. The minimum is −1.92 SE, in unident instances where lower = upper = truth exactly.
There, IS − exact gives z ∈ [−1.92, 1.61]. The regression implied-ID z lies in [−2.53, 2.01]. **Confirmed (no
counterexample).**

Remark (static). The implementer's primary IS reference reuses the closed-form BC, μ_kj and Σ_kj that the bounds use,
so an error in BC would cancel in their comparison. The implementer's own quadrature check of BC and my independent
tests rule this out, but the main-run comparison alone was not independent.

## 3. Tightenings of P1 (prototype K=7, L=16, M=8)

| quantity | implementer | verifier (independent) | verdict |
|---|---|---|---|
| R_oracle, R_lin | 0.5883205, 0.7739203 | same (own code) | ✓ |
| seed lower / upper | 0.5897776 / 0.6319825 | 0.5897776 / 0.6319825 (own code) | ✓ |
| Chernoff-α upper | 0.6298386 (grid + Brent) | 0.6298393 (own 199-point grid); optimal α ∈ [0.352, 0.675] (991-point grid) | ✓ |
| **generalised Chernoff** | **0.6252918** | **0.6242254** (own Nelder–Mead; the implementer's own code at my θ gives the same) | **implementer's optimiser unconverged** |
| LP over exponential majorants | 0.6255187 | – (built on the unconverged θ) | ceiling claim wrong |
| regression, 43 features | 0.6217853116093 | 0.6217853116101 (own implementation, Δ = 8e-13) | ✓ |
| regression, 127 features | 0.6132805 | MC risk of the same explicit predictor 0.6133321 ± 0.0000633 (z = −0.82); paired excess 0.0045739 ± 0.0000131 | ✓ |
| GCS (1 optimised Gaussian/pair) | 0.6002112380 | own closed-form b, G: 0.6002112380; MC of b, G: 0.6002064 ± 0.0000356; per-pair z ∈ [−1.89, 1.61] | ✓ |
| dictionary projection | 0.6037282825 | own closed-form b, G, own pseudo-inverse: 0.6037282826 (Gram cond ≤ 1.5e6) | ✓ |
| R_Bayes | 0.608729 ± 0.000016 (IS) | 0.6086974 ± 0.0000042 (stratified 1.12e8); 0.6087165 ± 0.0000106 (defensive IS 1e6/pair); 0.6087066 ± 0.0000131 (closed-form R(f) − paired MC excess) | 1.9σ high; best 0.60870 ± 0.00001 |

*Generalised Chernoff, pair detail.* All 20 other pairs agree to four digits. For RBF–linear_trend the implementer
reports 7.5782e-3, which is exactly their two-component Chernoff value. The optimum is 6.5120e-3 at
θ ≈ (0, 0.124, 0, 0, 0, 0.336, 0.540): a third mechanism, AR+, dominates the overlap. Mechanism (static): the start
puts weight e^{-12} on the other components, so their softmax gradients are about 1e-6 and below L-BFGS-B's gtol.
Random starts with more weight on other components hit non-PD exponents (the code returns 1e6 and a zero gradient)
and are skipped. Consequences:

1. The theory-genchernoff value 0.62529 is a valid bound but not the optimum. The ID ratio is 1.76, not 1.81.
2. The theorem in Sec. 4.3 is correct, but its numeric "saturation at 0.6253 / ID ratio ≈ 1.8" is wrong: the
   ceiling is ≤ 0.6242. The "LP confirmation" evaluates the LP at the same unconverged θ_others, so it cannot detect
   this.
3. The falsification statistics for the generalised Chernoff bound (for example "generalised < two-component Chernoff
   in 73%") are probably pessimistic for the same reason. Validity is unaffected, because any θ gives a valid bound.

*Theorem 4.3 (majorant optimality) [proof].* I re-checked it. Point-mass duality, Sion's theorem (E compact convex;
log W convex and l.s.c. by Hölder and Fatou; ℓ ↦ ℓ_k+ℓ_j−lse(ℓ) concave) and lse* = negative entropy on the simplex
are all correctly applied. The convex hull of the exponents used is a valid compact E, because log W is convex. The
scope is "majorants valid for **all** ℓ ∈ ℝ^K". The actual image of x ↦ ℓ(x) is a proper subset (for example
ℓ_k ≤ c_k), so majorants valid only on the image are not covered. "Provably saturates" (R08 verdict) should carry
this qualifier.

*Proofs of 4.1, 4.2, 4.4 and 4.5 [proof].* All four are correct as stated. The convergence statements need
L²-density of the dictionary spans (the exponentials e^{ηᵀx} are dense in L² of a Gaussian mixture by Laplace-transform
uniqueness). The finiteness of b_r follows automatically from 2Λ_r + P_l ≻ 0, as claimed.

*Prototype R_Bayes.* Per-pair comparison (`v3` output) shows that the largest discrepancy is periodic–local_periodic:
implementer IS 4.6756e-3 ± 0.0077e-3 against stratified 4.6556e-3 ± 0.0013e-3 (z = 2.56). The three verifier
estimates and the implementer's give χ² ≈ 6 on 2 df when pooled with the stratified and defensive-IS values. This
is not decisive, but the implementer's ±0.000016 looks slightly optimistic. A previous checker (ledger) found
0.608705 ± 0.000015, consistent with mine.

## 4. Proposition P2

**Decomposition and pointwise bounds [proof + numeric].** I re-derived all parts: Σ(q−w) = 0, Cauchy–Schwarz with
weights w_k, and the δ⁺/δ⁻ convex-hull argument for TV·diam. These are correct. On fresh data (2e5, rng 4321) the
results are: total 0.004181 ± 0.000035 (implementer 0.004139); E1 0.002498, E2 0.001712; E1' 0.002496, E2' 0.001722;
dCE 0.01952. There are **0 pointwise violations** of χ²V, TV²D, D ≤ 4max, Pinsker and TV²D̂. Bound/actual ratios:
min(χ²V, 4TV²max) 1.34; **χ²V alone 1.47** (the JSON calls the 1.34 figure "chi2 bound"); TV²D 5.40; 4TV²max 15.4.
**Confirmed (nit on labelling).**

**Theorem A [proof].** I checked the Pinsker + diameter step, E min(1, KL/2) ≤ min(1, dCE/2) by concavity, the
layer-cake/bathtub step and the quantile identity, and I recomputed the corollary:
ε t₀ + ∫_{t₀}^∞ c e^{-t/β} = εβ(1 + log(c/ε)). All are correct. A small point: using D = max over pairs with a union
bound puts the pair count only into c, as the note says; the note's displayed D ≤ Σ_{k<j} is looser.
Numeric: εCVaR_ε = 0.1246 (implementer 0.1274), 73× the actual. **Confirmed.**

**C1 [proof + numeric].** Pure AR(1) with variances 1 and 4 gives identical experts (max |ΔA| = 0.0 exactly), so the
gate term vanishes for every gate while KL can be made arbitrarily large. Fresh check (1e5 histories, rng 31): dCE is
0.617 for the uniform gate, 8.99 for the swapped gate and 26.79 for the one-hot-wrong gate (implementer: 0.618, 9.04,
26.8). **Confirmed.**

**C2 [proof + numeric].** I re-derived the lower bound λ²t/(4 log(1/(1−λ))) and the dCE log(1/dCE) rate from a matching
lower tail. Fresh 6e5 sample, KL computed directly rather than in closed form:

| tail | dCE | M·gate/dCE | implementer | Thm A bound/actual |
|---|---|---|---|---|
| 0.5 | 0.3436 | 7.15 | 7.2 | 2.96 |
| 0.1 | 0.0692 | 15.18 | 15.2 | 2.43 |
| 0.01 | 0.00693 | 29.09 | 29.1 | 2.22 |
| 0.001 | 0.00069 | 45.63 | 45.6 | 2.13 |
| 0.0005 | 0.00035 | 50.55 | 50.3 | 2.13 |

For the reverse case C2', dCE = 0.0645 gives gate 0.00225, against the top-10% value 0.131. **Confirmed.**

**Local (Fisher-pencil) ratio [numeric].** With n = 2.4e5 per sample, the ratio ranges are [0.121, 6.06] and
[0.120, 6.93]; pooled 4.8e5 gives [0.122, 6.40]. Out of sample, the top eigenvector of A scores 6.46 in B, and that of
B scores 5.61 in A. Exact finite perturbations of the Bayes gate on a third sample agree with the quadratic model at
dCE ≈ 0.002 (top 6.11–6.24 vs 6.27–6.40; bottom 0.122–0.125). At dCE ≈ 0.02 the top direction drops to 4.35–4.39.
For the trained student, the quadratic prediction is dCE 0.0199 and M·gate 0.0144, against exact values 0.0196 and
0.0138. **Confirmed:** the range is about [0.12, 6–6.5].

**Gate objectives [numeric, the main new evidence].** Fresh test set (2e5, rng 97531); paired values are per-step
excess E‖g−m‖²/M.

| training set | ID-CE (prototype) | ID-CE strict | **soft-label CE vs w(X)** | distill onto m(X) | exact Bayes gate (no training) = E1' |
|---|---|---|---|---|---|
| prototype 24k | 0.004217 ± 0.000034 | 0.004223 | **0.002510** (gate term 2.6e-5) | 0.002492 (gate term 5.3e-4) | 0.002490 |
| fresh 24k (refit experts) | 0.003948 ± 0.000035 | 0.003947 | **0.002096** | 0.002145 | 0.002078 |

Paired differences:

* softCE − CE: −0.001706 ± 0.000034 and −0.001853 ± 0.000035.
* distill − CE: −0.001724 ± 0.000033 and −0.001803 ± 0.000034. This reproduces the implementer's −0.00165 to
  −0.00169.
* **distill − softCE: −0.0000177 ± 0.0000061 and +0.0000496 ± 0.0000061.**

Soft-label CE has *the same population objective as ID-CE* (E[−log q_Z | X] = −Σ_k w_k log q_k) and no forecast
alignment. It matches distillation on one training set and beats it on the other. The CE baseline was converged: a
stricter optimiser changes it by 6e-6. The 40% gain is therefore label denoising made possible by the closed-form
prior (the target m(X) requires it too), not forecast alignment.

When m(X) is computable, so is the exact gate (`exact_gate_coefficients`). It lies inside the student's class and is
as good or better with no training. The negative results reproduce: Dhat-weighted CE gives +0.000951 ± 0.000030;
MSE-on-Y (zero init) gives +0.02127 ± 0.00023, with training MSE 0.5973 per step, below R_Bayes ≈ 0.6087.
MSE against h_Z(X) gives +0.00291 ± 0.00006 (`v6c`; implementer +0.00295 ± 0.00006).

* theory-P2-distill: **partially confirmed**. The numbers reproduce, but the interpretation is unsupported.
* weightedCE and mseY: **confirmed**.

## 5. R02 transfer

**Inequality and decomposition [proof].** Hölder with r = dQ/dP gives ‖r‖_{L^a(P)} = e^{(a−1)D_a/a}. The triangle
inequality in L²(Q) and R_Q(f) − R_Q(m_Q) = ‖f−m_Q‖²/M are both correct. **Confirmed.**

**Mixture lemma and finiteness [proof + numeric].** I checked the weighted AM–GM on p, the monotonicity of t^{1−a}
and the Jensen KL bound. Finiteness: the "max over k" criterion is correct in both directions (zero means), and the
single-component threshold is a* = 1/(1−ρ_k).

My certificate search finds directions v with v'(aP_Q−(a−1)P_k)v < 0 for all k, which proves D_a = ∞:

* AR(0.5): a certificate exists at a = 2.35 (value −0.022); at a = 2.29 the min–max is +0.002. So the true threshold
  lies in [2.294, 2.35), close to the closed-form bound's 2.294.
* sinusoid-12: a certificate exists at a = 1.27 (−0.0017), against the bound's threshold of 1.2667.
* RBF: finite for every a, as expected.

The note's reading "D_a is finite only for a ≤ 2.29 / 1.27" is therefore correct to two digits.

My own geometric-mixture bound, which uses a feasibility phase, reproduces D_a: 4.914909 (AR, a = 1.75) and
9.92356 (sinusoid, a = 1.2) match the implementer to 1e-12. **Confirmed.**

**Evaluation [numeric], fresh seeds:**

| | implementer | verifier |
|---|---|---|
| AR(0.5) E_Q u | 0.011372 ± 0.000075 | 0.011368 ± 0.000078 |
| AR(0.5) prior mismatch | 0.0601 | 0.05995 ± 0.00020 (ratio 5.27) |
| AR(0.5) best bound | 0.2152 (a=1.75) | 0.2175 (a=1.75; moment 0.02646 vs 0.02618) |
| sinusoid E_Q u | 0.010071 ± 0.000071 | 0.010031 ± 0.000070 |
| sinusoid prior mismatch | 0.930 | 0.92962 ± 0.00149 (ratio 92.7) |
| sinusoid R_Q(f) − R_Q(m_P) | 1.032 − 1.043 | paired −0.01083 ± 0.00016 |
| **sinusoid best bound** | **1.551 (a=1.15, moment 0.485 ± 0.034)** | **2.027 (a=1.2); at a=1.15: 2.072 with moment 0.647** |
| RBF (in prior) bound | 0.0239 (a=6) | 0.02395 (a=6), measured 0.00539 (4.4×) |

*Moment convergence* for (E_P u^{a'})^{1/a'} at a' = 7.67, on the first n of 4e6 fresh prior histories:

| n | value |
|---|---|
| 2.5e5 | 0.338 |
| 5e5 | 0.365 |
| 1e6 | 0.530 |
| 2e6 | 0.699 |
| 4e6 | 0.647 |

The estimate is tail-dominated and not converged, so the delta-method SE is meaningless here. The inequality remains
valid with the true moment. The reported sinusoid bound is an MC estimate that is likely too small, so the reported
looseness of 154× understates it (about 200× with my estimate). At a' = 2.33 (AR) the value is stable (0.025–0.027).

* theory-R02-eval: **partially confirmed**. The qualitative conclusions hold (valid but very loose; prior mismatch
  dominates 5× and 93×).

## 6. Issues

1. **[medium-high] Gate-objective conclusion confounded (Sec. 5.4, R03/R04 verdicts, next step 1).** The comparison
   lacks the denoised-CE control and the exact-gate control. Evidence: the `v6` table above. Fix: report soft-label CE
   and the closed-form gate, and restrict the "right objective" claim to settings without a closed-form prior, where
   neither m(X) nor w(X) is available.
2. **[medium] Unconverged generalised-Chernoff optimiser.** The prototype pair RBF–linear_trend is stuck at its
   two-component start. The true bound is ≤ 0.624225, not 0.625292, and the "exponential-majorant ceiling 0.6253 /
   ID ratio 1.81" (Sec. 4.3, 4.6, R08 verdict) is wrong (≤ 0.6242 / 1.76). Evidence: `out_v3c_genchernoff_pairs.json`,
   which includes the implementer's own function evaluated at my θ. Fix: start from feasible interior θ (for example
   maximise λ_min first), or use a log-barrier / projected method.
3. **[low-medium] Prototype R_Bayes point value** 0.608729 ± 0.000016 is 1.9σ above the 1.12e8-history stratified
   estimate 0.6086974 ± 0.0000042. The per-pair z for periodic–local_periodic is 2.56, so the IS SE may be optimistic.
   Recommended: R_Bayes = 0.60870 ± 0.00001.
4. **[low-medium] R02 sinusoid bound uses a non-converged a' = 7.67 moment.** The reported 1.551 bound and the
   "154×" figure are too small; my estimate gives about 2.03 and 200×. The bound is an MC estimate, not a certified
   one.
5. **[low] Scope of Theorem 4.3.** It covers majorants valid on all of ℝ^K. The image of ℓ(x) is a strict subset, so
   "provably saturates" overstates the scope.
6. **[low] Labelling.** The JSON's "chi2 bound 1.34×" is E min(χ²V, 4TV²max); χ²V alone is 1.47×. The note's table is
   labelled correctly.
7. **[low] Falsification reference not code-independent.** The main-run IS shares BC, μ_kj and Σ_kj with the bounds.
   This is mitigated by the implementer's quadrature check and by my independent tests.
8. **[nit] Mis-normalised z in the re-test.** `p1_falsification_retest.json` reports `implied_vs_IS_z = −52` for
   instance 57 by dividing by the IS SE only. With the MC-excess SE (4.2e-6) included, z ≈ −0.9. This number is not
   used in any claim.

No test-data leakage was found. Gate objectives were trained on training histories only, with test sets fresh. The
dictionaries and a-values were chosen with knowledge of the truth, but every such choice gives a valid bound, so this
affects tightness, not validity.

## 7. Open-problem verdicts

* **R08.** I agree with "answered in computable form": the sandwich [0.60373, 0.61328] is verified. Correct the
  majorant ceiling to ≤ 0.6242.
* **R04.** I agree (partially resolved). Theorem A, C1/C2 and the local ratio are verified.
* **R02.** I agree. Note that the sinusoid looseness is understated.
* **R05.** I agree (C1).
* **R03.** The statement "IDs are not needed if m(X) is used" is true, but it holds equally for the exact posterior
  w(X) and for the closed-form gate. The evidence does not single out forecast-aligned distillation.
