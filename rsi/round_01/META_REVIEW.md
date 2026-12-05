# RSI round 1: meta-review

Date: 2026-12-05. Role: meta-critic (RSI_DESIGN.md §3.1 step 6; HANDOFF.md §4.1 step 6).

Scope: the four round-1 items (`idfree`, `realdata`, `theory`, `scaling`), their adversarial verifications, and the loop process itself.

Outputs written: this file and `rsi/round_01/meta/` (meta-check scripts and their JSON outputs). Nothing else was modified and nothing was committed.

Evidence tags used throughout:

| tag | meaning |
|---|---|
| **[proof]** | re-derived by hand |
| **[numeric]** | Monte Carlo or computation, reported with n, seed and SE |
| **[static]** | from reading code, logs or git history |
| **[verifier]** | established by the item's own verifier, with independent code and new seeds |
| **[meta]** | re-checked by me, with scripts in `rsi/round_01/meta/` |

---

## 0. Bottom line

1. **No verifier rubber-stamped.**
   - Across the four items the implementers made 74 claims.
   - Verifiers confirmed 52, partially confirmed 22, and refuted 0 outright.
   - 11 of the 22 partial confirmations are material: a refuted premise or attribution, a false sub-claim, or a headline factor off by ≥25% (§3).
   - Every verifier re-implemented the core computations with new seeds. Three of the four found at least one medium- or high-severity problem.
2. **The typical implementer error was overstatement, not bad mathematics.** It took two forms.
   - *Headline factors against weak baselines.*
     - Unregularised E2E training: 8.5× → about 6× with a validation-chosen ridge.
     - Untuned 20k MLP: 12–14× → 8.7×.
     - A pooled single-seed MLP set against per-series closed-form models: "ties the MLP" → loses to a per-series MLP by 8% scale-free.
     - Matérn compared at lower state dimension: 40–200× → 2.4–16.5× at matched dimension.
   - *Mechanism attributions without the minimal control.*
     - The gain from gate distillation is label denoising; soft-label CE does as well.
     - The learned bank's "best log score" is partly driven by quantisation artefacts ([meta] M2).
3. **Status of the open problems.**
   - R03 is answered in-prior.
   - R07 (Markov mechanisms), R08, and R10 (L scan) are largely answered. R06 is answered as a counting question.
   - R02, R04, R09, R11, R12 and R13 are partially answered. R15 was not touched.
4. **R01 ("is this more than a known-prior Bayes solution?") is still open, and for forecasting value the evidence is negative so far.**
   - On ETT at L=16 the best learned closed-form forecaster performs about like per-series OLS: scale-free MSE ratio 0.982, with the whole edge coming from ETTh1.
   - It is about 8% worse than a per-series MLP (ratio 0.923 in the MLP's favour) ([meta] M3).
   - What has been demonstrated is its value as a measurement instrument: exact Bayes gaps, the prior-vs-student decomposition, and exact in-prior calibration. This is almost entirely in-prior. The one real-data use was the decomposition: it said "fix the prior, not the student", and that advice was right.
5. **Process failure: round 1 started before round-0.5 verification was integrated.**
   - Round-1 agents started around 05:17 UTC; ledger v2 was committed at 08:12 UTC.
   - Consequences:
     - `realdata` built on the stale P3 v0 premise ("posterior mean = MRE").
     - `idfree` and `scaling` re-derived ledger results V04, V05, V10 and V11 without saying so.
     - Only one real-data source family was tested: ETT, i.e. two physical transformers.
6. **Round 2 should spend most of its budget on external validity and on R01** (§6):
   - a sealed out-of-time re-test on ETT days 600–725, which no script has ever read ([meta] M4);
   - at least 5 independent sources, with fair point and probabilistic baselines;
   - few-shot and cross-source transfer, the regime where a prior ought to matter;
   - the F1 diagnostic-validity falsifier;
   - a test of training signals (Rao–Blackwellised closed-form targets, NLL heads);
   - a foundation step that propagates corrections and audits prior art.

---

## 1. Inputs and meta-checks

### 1.1 Inputs read

- **Design and state.**
  - `rsi/RSI_DESIGN.md`
  - `rsi/ledger.json` (v2)
  - `rsi/seed/SEED_PROPOSITIONS.md`
  - `HANDOFF.md`
  - `.claude/agents/forecastability-rsi.md`
- **Round-0.5 document verification.**
  - `verification/SUMMARY_ZH.md`
  - `verification/final_verdicts.json`, all 106 verdicts, with focus on the prior-art, literature and redteam entries.
- **Implementer and verifier outputs for all four items.**
  - The structured outputs, plus `idfree/results/`, `realdata/{TABLES.md, test_losses.npz, PREREGISTRATION.json}` and `theory/theory_note.md` (spot reads).
  - The verifier directories:
    - `idfree/verify/results/verify_tables.md`
    - `theory/verify/VERIFICATION_REPORT.md`
    - `realdata/verify/v_*_results.json` and `v_summary.json`
    - `scaling/verify/v_*.json`

### 1.2 Meta-checks I ran

| id | question | result | evidence |
|---|---|---|---|
| M1 | Does the `idfree` headline ("ID-free EM+GMR beats the ID-supervised student") rely on the oracle K=7? | **Only through the restart budget.** On the implementer's own validation set (SeedSequence 2026120502, 50k windows), the K=7 ML-basin fit beats K=10 by 0.0215±0.0008, 0.0199±0.0008 and 0.0219±0.0007 nats/window (paired, seeds 0/1/2), and beats K=4 by 0.69–0.78. BIC agrees. But the 5-restart seed-1 K=7 fit, which is stuck in a local optimum, *loses* to K=10 by 0.061±0.002. K=10's test approx on that seed is 0.0038, roughly equal to the ID-supervised student's 0.00379. So label-free selection over K∈{4,7,10} recovers K=7 if EM reaches the ML basin (≥20 restarts). K∈{5,6,8,9} were not run. | [meta][numeric] `meta/m1_idfree_K_selection.py`, `.json` |
| M2 | Is the learned bank's log-score advantage robust? | **Partly tail-driven on quantised data.** Per-time gain of i (iK4series) over hB, mean vs median in nats/step: ETTh1 0.109/0.113, ETTh2 0.250/0.098, ETTm1 0.074/0.028, ETTm2 0.200/0.019. The 99th percentile is 3.19 (ETTh2) and 1.93 (ETTm2), and the top 1% of time points contribute 16% and 13% of the summed gain. On ETTh2/ETTm2 the mean is 2.5–10× the median. This fits the verifier's finding that ridge-floor (near-singular) components hold 0.38–0.58 of the mixture mass on quantised columns. Without discretisation-aware scoring, log score cannot rank these models. The median gain is still positive on all four datasets. | [meta][numeric] `meta/m2_m3_realdata_checks.py`, `.json` |
| M3 | Are pooled ETT comparisons dominated by one dataset? | **Yes; see the scale-free table below.** Equal-weight pooled MSE is dominated by ETTh1, whose test MSE is 0.37–1.0 against 0.07–0.21 elsewhere. | [meta][numeric] same script |
| M4 | Is there an uncontaminated ETT holdout? | **Yes.** ETT has 17,420 hourly and 69,680 15-minute rows. Every split definition stops at day 600 (rows 14,400 / 57,600): `realdata/rd_common.borders`, `realdata/verify/v_common.split_bounds`, `verification/redteam/exp3_etth1.py SPLITS`. Days 600–725 (2018-02-20 → 2018-06-26) give about 3,013 hourly and 12,073 15-minute windows per column that no script has read. | [meta][static] |
| M5 | Are additional real sources reachable? | **Yes.** HTTP 200 via raw.githubusercontent.com on 2026-12-05: exchange_rate, electricity, traffic and solar_AL (laiguokun/multivariate-time-series-data); M4 Hourly train/test (Mcompetitions/M4-methods); NAB nyc_taxi; daily-min-temperatures. | [meta][static] HEAD requests |
| M6 | Why did items re-derive ledger results and use a stale premise? | **Concurrency.** Round-1 directories were created at 05:17–05:20, and `realdata` was preregistered at 06:16. Ledger v2 (P3 correction; V04, V05, V10, V11) was committed at 08:12:34. | [meta][static] `git log` |
| M7 | Is the corrected MRE (P3 v1) right? | **Yes.** Under the right-Haar prior, τ=s⁻² given x,k is Gamma((L−1)/2, Q_k/2), so E[τ\|x,k]=(L−1)/Q_k. E[y\|x,k,s] does not depend on s, because the conditional mean of c given s is ĉ_k. Hence E[yτ\|x]/E[τ\|x] = Σ_k w_k Q_k⁻¹ m_k / Σ_k w_k Q_k⁻¹ (gate exponent (L+1)/2). This agrees with ledger P3 v1 and with the realdata verifier. | [meta][proof] |
| M8 | Do the R_Bayes reference numbers agree? | **A mild tension, which does not matter for any claim.** Stratified MC with 1.12e8 histories (theory verifier) gives 0.6086974±0.0000042. V03's control variate gives 0.608656±0.000021 (z=−1.9). The theory implementer's IS gives 0.608729±0.000016 (z=+1.9). Defensive IS gives 0.6087165±0.0000106, and the regression-implied value is 0.6087066±0.0000131. Recommended reference: **0.60870 ± 0.00001**. | [meta][static] |

**M3 detail: scale-free ETT comparisons.** Test MSE ratio A/B per dataset; the per-series MLP is averaged over 3 seeds; source files are `realdata/test_losses.npz` and `realdata/verify/v_mlp_series_losses.npz`.

| A / B | ETTh1 | ETTh2 | ETTm1 | ETTm2 | geometric mean | equal-weight pooled Δ |
|---|---|---|---|---|---|---|
| learned i (iK4series) / per-series OLS d3 | 0.906 | 0.994 | 1.021 | 1.014 | 0.982 | −0.0105 |
| per-series MLP / learned i | 0.846 | 0.988 | 0.867 | 1.003 | **0.923** | −0.0241 |
| learned i / pooled MLP d2 (seed 0) | 1.040 | 0.964 | 1.001 | 0.982 | 0.996 | +0.0027 |
| per-series OLS d3 / prototype-EB g | 0.788 | 0.872 | 0.546 | 0.862 | **0.754** | −0.0813 |
| library-EB hB / prototype-EB g | 1.072 | 0.957 | 0.594 | 0.865 | 0.852 | −0.0296 |

What this table shows:
- The rejection of the hand-designed banks holds on every dataset.
- "i beats per-series OLS" is an ETTh1-only effect.
- The per-series MLP beats i on the two less-quantised datasets (ETTh1, ETTm1) and ties it on the two heavily quantised ones (ETTh2, ETTm2).

---

## 2. What round 1 established (verifier-confirmed only)

Only claims the item's verifier marked **confirmed** are listed. Numbers are the verifier's where they differ from the implementer's.

### 2.1 `idfree` (R03, R05, R06): in-prior, prototype prior, n ∈ {24k, 96k}

**E1. Orthogonality (classical).** E‖y−g‖² = E‖y−m‖² + E‖g−m‖² for g independent of the test set. So "approx" and paired excess estimate the same quantity. [proof][verifier]

**E2. ID-free EM on the joint window + GMR beats the document's ID-supervised student (CE gate + per-mechanism OLS).** [numeric][verifier]
- Excess as a ratio of the student's, at 24k: 0.66 (zero-mean EM) and 0.72 (free-mean EM). At 96k: 0.70 and 0.74.
- Paired Δ per seed has SE ≤ 4e-5. Verifier test set: 250k windows, entropy 31415926.
- Conditions:
  - EM must reach the ML basin, i.e. 10–20 k-means++ restarts, or a warm start at 96k.
  - The model family must be correct.
  - K=7 is recovered by validation log-likelihood given the basin ([meta] M1).

**E3. The document's recipe uses its IDs inefficiently.** [numeric][verifier]
- With the same IDs, the complete-data MLE plug-in gate (QDA + identical OLS experts, |ΔE| ≤ 7e-15) has 35% less excess at 24k (ratio 0.651) and 33% less at 96k (0.671).
- This is not a ridge-tuning artefact.
- It replicates ledger V11 and the classical logistic-vs-discriminant efficiency result (Efron 1975).

**E4. ID recovery reaches the ceiling, merges are costly, splits are cheap.** [numeric][verifier]
- ARI 0.857–0.858 against a ceiling of 0.863 on the joint window, and 0.719–0.720 against 0.724 on the history alone.
- The seed-1 local optimum merges AR+ with RBF and costs +0.0036.
- K=10 costs +0.0013.
- The Bhattacharyya coefficient 0.64 is history-only; on the joint window it is 0.49.

**E5. Forecasting-loss training in the same architecture does not approach Bayes at n ≤ 96k.** [numeric][verifier]
- E2E MSE, λ=1e-8: 0.032–0.035 from EM or truth initialisation; random initialisation 0.051. Training MSE ends 0.022–0.026 *below* the Bayes training MSE.
- Best tuned ridge, λ=1e-4: 0.0246 mean (0.0194/0.0290/0.0255), about 6× the student. This closes about 85% of the linear→Bayes gap, against about 98% for the likelihood routes.
- Gate-only MSE training with the exact experts: 16–17× the CE gate at λ=1e-8, about 9× at λ=1e-4.
- Validation early stopping from EM or truth initialisation returns the start point.

**E6. Information ordering.** I_CE ⪰ I_NLL(y|x) ⪰ H V⁻¹ H for the gate parameters. [proof][verifier]
- Proof: law of total covariance, plus matrix Cauchy–Schwarz with E[s_NLL ψ_LS'] = H.
- Numerics [verifier, 60k histories]:
  - The share of ID information that MSE keeps per direction has median 0.108 (10–90%: 0.038–0.274). For NLL the median is 0.625.
  - Predicted gate excess at 24k: CE 0.00159, NLL 0.00251, MSE 0.0120 per step.

**E7. Parameter counting.** [proof + numeric][verifier]
- The 2023-parameter class has Jacobian rank 1870 (a 153-dim softmax gauge).
- The zero-mean generic class has 1718 parameters, with full rank.
- The bank-structure facts are exact: rank-1 AR experts, rank-2 periodic/trend experts, centrosymmetric precisions, and AR± related by a sign flip.
- 652 is an *upper bound*.

**E8. The reduced 1718-parameter student has 8% less excess** (ratio 0.921 at 24k, 0.930 at 96k; negative on every seed). This replicates ledger V04. [numeric][verifier]

**E9. Failure mode: degenerate EM components propagate into fine-tuning.** A 3e-4-weight component sitting at the covariance floor made one E2E run diverge to approx ≈ 6.4e4. [numeric][verifier]

### 2.2 `realdata` (R02, R12, R13): ETT, L=16, M=8, frozen preregistered protocol

**E10. Implementation checks.**
- Seed P3 is reproduced exactly (0.706761200817543).
- Per-time losses agree with the implementer's to ≤ 3e-14 (6e-11 for i).
- 2-D quadrature of the Haar marginals matches the closed-form multivariate-t predictive to ≤ 4.5e-13.

[numeric][verifier]

**E11. The exact predictive is calibrated in-prior.** [proof (K=1)][numeric][verifier]
- Under right-Haar dc ds/s, the predictive for each mechanism is t_{L−1}(A x + ĉ d, (Q/(L−1))Ω).
- The mixture-of-t predictive is exactly calibrated: 80% coverage is 0.8003±0.0007 at extreme fixed (c,s), and 0.7990 for a sparse library π.
- The RevIN Gaussian plug-in covers 0.708.
- For mixtures this is the classical exact predictive-matching property of right-invariant priors (e.g. Severini, Mukerjee & Ghosh 2002, cited from memory).

**E12. White-noise floor.** If π_white > 0, the shape log-likelihood is at least log π_white. Low-likelihood out-of-family screens are therefore structurally weak. The floor disappears when EB sets π_white = 0. [proof][verifier]

**E13. EB optimality certificate.** f* − f(π) ≤ max_k ∂f/∂π_k − 1. This is the classical concave-duality / Lindsay (1983) gradient condition. All frozen EB fits are certified to ≤ 3.1e-10. [proof][verifier]

**E14. Empirical-Bayes reweighting of the prototype bank helps.** g − f = −0.0116 (t=−11.8; block-bootstrap CI [−0.0143, −0.0100]). It holds on 3 of 4 datasets; ETTm1 shows +0.0005 (not significant). [numeric][verifier]

**E15. Bank expansion helps only together with EB, and unevenly.** [numeric][verifier]
- hB − g = −0.0296 (t=−5.9).
- On ETTh1 it hurts: +0.0446 (t=+8.3).
- Without EB, expansion hurts: h0 − f = +0.0354.

**E16. Attribution.** One learned Gaussian mechanism per series is per-series OLS: −0.0011 ± 0.0011 on test, +0.0025 (t=2.6) on validation. The Bayes machinery adds nothing to the MSE of a single mechanism. [numeric][verifier]

**E17. Equivariant beats RevIN with the same bank.** f − e = −0.0282 (t=−6.2). [numeric][verifier]

**E18. Real windows are not low-likelihood outliers.** 0.07–1.31% fall below the in-prior q01. The mismatch appears instead as an upper-tail excess, 4.3–11.4% above q99. Constant-history windows make up 0.95–16.4% of each dataset. [numeric][verifier]

**E19. Prior mismatch dominates student error on real inputs.** The prototype student's cost is +0.0049 (t=9.6), about 27× smaller than the prior's own excess over the MLP (0.134). [numeric][verifier]

**E20. Marginal likelihood is not a reliable acceptance signal.** [numeric][verifier]
- On ETTh1 the library bank has higher *held-out* likelihood: +0.48 nats/window on validation, +0.40 on test.
- Its MSE is worse: 0.6345 vs 0.6091 on validation, 0.6645 vs 0.6200 on test.
- Paired validation tests predicted the sign of every RSI-step test effect.

### 2.3 `theory` (R08, R04, R02)

**E21. P1 holds as stated.** [proof][symbolic][numeric][verifier]
- (a) the identity, (b) the Bhattacharyya upper bound, (c) the Cauchy–Schwarz lower bound, (d) the closed forms with nonzero means, (e) the exact reduction to Appendix A.3/A.4.
- Checks:
  - 192 deterministic-quadrature instances and 72 independent defensive-IS instances, with 0 violations.
  - Closed forms agree with quadrature to 2.2e-13.
  - sympy confirms the reduction for n=1..6.

**E22. Tighter bounds on the prototype.** [proof + numeric][verifier]
- The new hierarchies are Gaussian-feature regression risks from above and L²(p g)-projection (Gaussian-weighted Cauchy–Schwarz) from below.
- They give **0.60373 ≤ R_Bayes ≤ 0.61328**, 4.4× narrower than the seed sandwich.
- The values are confirmed to 1e-12 by independent code, and the explicit 127-feature predictor is confirmed by MC (z=−0.82).
- Chernoff-α alone gives 0.62984.

**E23. P2 decomposition and bounds.** [proof][numeric][verifier]
- Both decompositions hold.
- The χ² and TV-diameter bounds hold, with 0 pointwise violations.
- Theorem A (CVaR): E‖E2‖² ≤ ε CVaR_ε(D), so the rate is dCE·log(1/dCE).
- C1: identical experts give gate term 0 for any dCE.
- C2: the log factor is attained (M·gate/dCE goes 7.15 → 50.55).
- Locally, inside the quadratic gate class, the ratio lies in [0.12, 6.4].

**E24. Two negative gate results.** [numeric][verifier]
- Disagreement-weighted CE is worse than plain CE (+0.00095 ± 0.00003).
- A gate trained on MSE against noisy y overfits (+0.0213; training MSE 0.5973 is below R_Bayes).

**E25. R02 transfer inequality** (Hölder + Rényi), the mixture-Rényi lemma and its finiteness criterion. [proof][verifier] This is the classical change-of-measure argument (cf. Rényi-divergence importance-weighting bounds).

### 2.4 `scaling` (R09, R07, R10, R14)

**E26. Midpoint identity.** An equal-weight, equal-width-midpoint bank is the midpoint quadrature of the continuous-prior Bayes predictor, so its risk equals R_Bayes + E‖m_K − m‖²/M. [proof][verifier]

**E27. Excess law (\*).** [heuristic + numeric][verifier]
- It has a quantisation regime (Ĝ → r²/12, Bennett-type) and a resolution regime (Poisson summation).
- With no fitted constants it predicts K_1% within −2.3% to +0.3% for the sinusoid, and conservatively (+11–18%) for AR.

**E28. Bank size for point-forecast MSE follows predictive sensitivity, not the Jeffreys volume.** [numeric][verifier]
- AR coefficient: K_1% = 4.17, 5.29, 5.67 and 5.62–6.18 at L=16, 64, 256, 1024. The slope is 0.07–0.09, against 0.51 for the Jeffreys volume. Saturation beyond L=1024 is a theoretical extrapolation.
- Frequency: K_1% = 38.5, 218, 1151, 5274–5426. Local slopes are ≤1.25 and falling; the theoretical asymptote is 5.74 L.

**E29. Jeffreys-volume scaling does hold for posterior-resolution criteria.** For KL ≤ 0.01 nats and for excess ≤ 10% of the identification cost, the slopes are 0.49–0.54 (AR) and 1.49–1.50 (frequency). [numeric][verifier]

**E30. Placement.** Jeffreys or s^{1/3} placement cuts the AR bank by 23–27% at 1% and by 32–48% at 0.1%; it gives nothing for frequency. Midpoint banks have a K⁻⁴ boundary tail, whereas a Gauss–Legendre control decays super-exponentially. [numeric][verifier]

**E31. MMAE exactness.** For the 5 Markov mechanisms the Bayes forecaster is exactly a Kalman-filter bank with a log-likelihood softmax, matching to ≤ 1e-12 at L ≤ 1024 in two independent implementations. This is classical (Magill 1965) and replicates ledger V10. [proof][verifier]

**E32. The R10 trend inconsistency.** [proof + numeric][verifier]
- In physical units the prototype trend changes with L: the per-step slope has sd 0.632/(L−1).
- The KL between windows sharing a forecast origin is 0.29–1.05 nats; the fixed-unit version is consistent.
- The effect on R_Bayes(L) is ≤ 3e-4.

**E33. The identification cost of the 7-mechanism prior collapses with L.** It goes 0.0205 → 3.1e-3 → 4.4e-4 → 4.1e-5 → 1.2e-6 at L=16, 32, 64, 128, 256. [numeric][verifier]

---

## 3. Refuted or weakened claims

The "material" column marks a refuted premise or attribution, a false sub-claim, or a headline factor off by ≥25%.

| claim | what was claimed | what survives | why / who found it | material |
|---|---|---|---|---|
| idfree-11 (Prop. 2 iii) | "The forecasting loss sees at most a fraction S/σ² ≈ 0.05 of the ID information" | The algebra holds (Jδ = Cov_w(a,h); Cauchy–Schwarz) | S(x) is a sum over 8 steps and the bound needs λ_min(Cov(y\|x)). Mean S/λ_min is 1.29 and exceeds 1 on 29% of windows, so the bound is vacuous on average. S/trCov is not a bound: actual fractions exceed it (0.595 > 0.372). Only the direct eigenvalue result (median 11%) stands. (verifier) | yes |
| idfree-18, -14 (factors) | E2E 8.5× the student (closes 80%); MLPs 12–14× | E2E about 6× (85%) with a validation-chosen ridge λ=1e-4; tuned 20k MLP 8.7× | Validation selection covered initialisations but not λ; MLP alpha was fixed at 1e-4. (verifier) | yes |
| idfree-04 | CE-gate error "equals" tr(HI⁻¹)/n (+4%) | Same order and 1/n scaling | The unregularised MLE is 12–22% above the prediction; ridge shrinkage offsets finite-sample inflation. (verifier) | no |
| idfree-05, -06 | Price of missing IDs 11–12%; "the only failure mode is EM local optima" | 8–12%; local optima are the main failure mode | Seed dependence; covariance-floor degeneracy also occurs; strong dependence on initialiser and restart budget. (verifier) | no |
| idfree-13 | Full ID-free mixture-density fit 0.0073 | Gate-only NLL well posed (0.00325 vs 0.00324) | The full fit was not re-run, so it is unverified. | no |
| realdata-hand-banks-falsified, -two-sided, theory item 6 | "The Haar posterior mean f is the minimum-risk equivariant rule, so an equivariant rule that beats it falsifies the prior" | Rejection holds against the correct MRE f*: OLS − f* = −0.0757 (t=−7.6), OLS − g* = −0.0662, OLS − hB* = −0.0339 | The premise is false: f* (gate exponent (L+1)/2) beats f in-prior by −0.0097±0.00024 (t=−40). The stale seed premise (P3 v0) was already corrected in ledger v2. Also needs (c,s) ⊥ (mechanism, shape). (verifier; [meta] M7) | yes |
| realdata-ranking, -learned-mechanisms | "i ties the MLP"; "i ranks first by MAE"; "the learned closed form matches strong learned baselines" | i ≈ per-series OLS (scale-free 0.982, ETTh1-only edge) and ≈ pooled MLP (0.996) | A per-series MLP with the same protocol beats i on test (+0.0248, t=9.5), validation (+0.0134, t=5.8) and MAE (+0.0071, t=5.9); the tie with the pooled MLP depends on the seed (t up to 2.9). (verifier; [meta] M3) | yes |
| realdata-learned-mechanisms-identity | Learned mechanisms are the Haar-ML / ACG-mixture MLE | The identity is proved; synthetic recovery works | On quantised ETT the MLE does not exist: components collapse to the 1e-6 ridge and carry up to 0.58 of the mass. Likelihoods depend on the ridge; 3 of 28 fits stopped at the iteration cap; an independent refit is better (0.2091 vs 0.2125). (verifier) | yes |
| realdata-calibration | 80% coverage: f 0.690, g 0.732, hB 0.799, i 0.783 | Consistent handling: f 0.732, g 0.754, hB 0.811, i 0.794. Non-degenerate windows: f 0.717, g 0.740, hB 0.803, i 0.783 | The PIT of constant-history windows depended on floating-point round-off; π changes of order 1e-15 moved coverage by up to 0.06. (verifier) | yes |
| realdata-posterior-mass | EB gives zero weight to every periodic kernel, including daily periods | True for per-dataset and global EB | False for the *selected* per-series EB: ETTh1 OT 0.176 on daily kernels; ETTm2 HUFL 0.039. (verifier) | yes |
| realdata log score | i has the best log score (0.503 nats/step) | Positive median gain over hB on all 4 datasets | Best only among the closed-form probabilistic forecasters; no probabilistic learned baseline was run. On ETTh2/ETTm2 the mean gain is 2.5–10× the median. (verifier; [meta] M2) | yes |
| realdata-likelihood-vs-mse | Evidence: train likelihoods of nested banks | Conclusion holds on held-out likelihood | Nested train likelihoods cannot favour the smaller bank. (verifier) | no |
| theory-P2-distill | Distilling the gate onto m(X) is "forecast-aligned" and beats ID-CE by 40% | The 40% gain reproduces | Soft-label CE against the exact posterior w(X) does as well (Δ = −1.8e-5 and +5.0e-5 ± 0.6e-5), and the exact closed-form gate with no training is as good. The gain is label denoising via the known prior, i.e. a known-prior quantity (§4.3). (verifier) | yes |
| theory-genchernoff, -majorant-optimality | Prototype generalised-Chernoff 0.625292; "exponential-majorant ceiling 0.6253" | The theorem holds for majorants valid on all of R^K | The optimiser did not converge on the RBF–trend pair; the optimum is ≤ 0.624225. The theorem does not cover majorants valid only on the image of l(x). (verifier) | no |
| theory-prototype-RBayes | 0.608729 ± 0.000016 | Sandwich and 4.4× narrowing | Stratified MC with 1.12e8 histories gives 0.6086974 ± 0.0000042 (z=−1.9). (verifier; [meta] M8) | no |
| theory-R02-eval | Sinusoid bound 1.551 (154× loose) | Valid but very loose bound; prior mismatch dominates (92.7×) | The a′=7.67 moment is not MC-converged; the bound is about 2.03 (≈200×) and is an MC estimate, not a certified bound. (verifier) | no |
| scaling-nonmarkov-taylor | "Matérn substitutes are 40–200× worse than Taylor-6" | Taylor-6 is best (2.85e-5, 0.0047% of R) | At matched state dimension Matérn is better at d=2, about equal at d=3, and 2.4×, 6.1× and 16.5× worse at d=4, 5 and 6. (verifier) | yes |
| scaling-idcost-1overL | Identification cost ∝ 1/L in both families | AR: slope −0.99 | Sinusoid local exponents are −1.39, −1.13, −1.04, so 1/L holds only asymptotically. (verifier) | no |
| scaling-mmae-cost | Kalman bank wall-clock advantage only beyond L≈1024; 2.2× at 4096 | Memory O(KLd); about 1700× less than the stored-precision gate | Implementation-specific: another numpy bank crosses over at about L=1024 and is 4.3× faster at 4096. Structured dense evaluation (Toeplitz, Woodbury) is also O(L) in memory. (verifier) | no |
| scaling R09 verdict, boundary-tail, K-AR at L=1024 | "Bank size resolved quantitatively"; quoted K⁻⁴ numbers; K_1%=6.18 at L=1024 | Scalar uniform-prior results hold | Only two scalar families, one SNR, and no switching or multi-parameter families. The boundary numbers cannot be traced to artefacts. The L=1024 value sits at the high end; independent runs give 5.62–5.74. (verifier) | no |

---

## 4. Synthesis across items

### 4.1 R01 after round 1

| possible source of value beyond "the Bayes solution of a known prior" | round-1 evidence | status |
|---|---|---|
| V1. Better point forecasts on real data | Hand-designed banks lose about 25% (scale-free) to per-series OLS on all 4 ETT sets. Learned closed form ≈ per-series OLS, and about 8% worse than a per-series MLP. One dataset family, L=16, about one year of training data. | **negative so far** (full-data, short context) |
| V2. Better probabilistic forecasts | Exact in-prior calibration (classical). Learned banks have near-nominal coverage after the bug fix. Log-score lead is partly a quantisation artefact. No probabilistic learned baseline; no CRPS. | **untested** |
| V3. Value when target data are scarce (few-shot, transfer) | None. | **untested**; this is where a prior should help |
| V4. Diagnostics for prior or synthetic-data design (redteam-08, F1) | One diagnostic fails: held-out marginal likelihood is anti-aligned with MSE on ETTh1. One works: the prior-vs-student decomposition (student term about 1/27 of the prior term) pointed loop B to "change the prior", and each prior change improved MSE. | **partially supported, n = 1 dataset family** |
| V5. Better training signals for amortised learners (TSFM-style) | In-prior only. MSE training is 6–14× further from Bayes than likelihood or ID training, robust across four independent implementations (idfree implementer and verifier, theory implementer and verifier). Closed-form targets (m(X), w(X)) remove label noise. | **in-prior only**; transfer untested |
| V6. Exact Bayes-gap benchmark for TSFMs (HANDOFF G1) | Not attempted: there is no GPU here and HuggingFace is blocked. | **blocked here** |

Round 2 is designed to settle V1–V5 with preregistered decision rules (§6). If V1–V5 all come out negative, R01 should be closed as follows: *no demonstrated value beyond textbook known-prior Bayes for forecasting; value limited to in-prior analysis.*

### 4.2 Replications and consistency across items

- **Forecasting-loss / MSE-trained gates overfit below the Bayes training risk.** Found independently four times:
  - idfree implementer: E2E 0.034 and gate 0.031;
  - idfree verifier: 0.032–0.035 and 0.026;
  - theory implementer: +0.0209;
  - theory verifier: +0.0213, with training MSE 0.5973 < 0.6087.

  This is the most robust round-1 result.
- **Generative plug-in vs discriminative CE gate.** −33/−35% (idfree implementer and verifier) replicates ledger V11, i.e. Efron 1975.
- **Reduced student.** −8% (idfree) replicates ledger V04.
- **MMAE exactness.** Matches ledger V10, now covering all 5 Markov mechanisms up to L=1024.
- **Two exact-gate routes agree in-prior.** The QDA plug-in gate (idfree a′) and the distilled or soft-label gates (theory) both exploit the known generative structure. The exact closed-form gate is as good as either. These are the same phenomenon, so they should not count as two findings.
- **Identification cost.** idfree's E S/M = 0.0203, P1's 0.0202, and the stratified value 0.02038 = 0.60870 − 0.588321 agree.

### 4.3 In-prior gains built on the known prior do not answer R01

Several of the round's best in-prior numbers are obtained with quantities only available because the prior is known:
- the QDA plug-in gate with the correct Gaussian family;
- EM+GMR with the correct family and K;
- distillation onto m(X);
- soft labels w(X);
- the exact gate itself.

They show *how much* a learner leaves on the table. They do not show that the framework helps outside the prior.

Prompt rule for round 2: an in-prior result counts toward R01 only if its method uses nothing beyond what a practitioner has. Examples: a simulator that reveals the per-sample mechanism (so h_Z(x) is allowed); real validation data.

### 4.4 Benchmarks: anti-alignment, test exposure, reference numbers

- **The prototype synthetic benchmark is anti-aligned with real data.** Every real-data-adapted forecaster scores 0.98–2.05 on B-loc-scale, against 0.70 for f.
  - RSI_DESIGN §3.2 step 4 accepts a prior update only if "the student's in-prior Bayes gap does not get worse". It must be restated: measure the gap with respect to the *new* prior, and never use B-in-prior-7 or B-loc-scale as a proxy for real-data progress.
- **The ETT round-1 test split is spent.**
  - The implementer read it once, after preregistration.
  - The verifier then read it many times: alternative fits, f*, MLP seeds, per-series MLP, refits. That is legitimate for verification, but the split can no longer support selection or confirmation in round 2.
  - Days 600–725 are unread ([meta] M4). Seal them for R2-1 and keep a `TEST_EXPOSURE.json` log from now on.
- **R_Bayes reference.** Use 0.60870 ± 0.00001 ([meta] M8).

### 4.5 Primary metrics after round 1 (RSI_DESIGN §3.1)

| metric | value |
|---|---|
| Real-data proper score vs strong baselines (ETT, L=16, scale-free test MSE) | best closed form / per-series MLP = 1.083; best closed form / per-series OLS = 0.982. CRPS not measured. |
| In-prior Bayes gap, best ID-free learner (EM+GMR, K=7, enough restarts) | 0.0027–0.0029 at 24k; 0.0007–0.0008 at 96k |
| In-prior Bayes gap, best ID-supervised learner (QDA plug-in) | 0.0025–0.0026 at 24k; 0.00062–0.00072 at 96k |
| In-prior Bayes gap, best forecasting-loss learner (tuned) | 0.0246 (E2E, λ=1e-4) at 24k; 0.0353 (tuned 20k MLP) |
| Real-data calibration, learned bank i (consistent atom handling) | 80% coverage 0.794; 0.783 on non-degenerate windows |
| Proved claims added this round | about 25 (P1 a–e and the tightened hierarchies; P2 decompositions, Theorem A, C1, C2; information ordering; parameter counting; t-predictive (K=1); white floor; EB certificate; ACG identity; midpoint identity; MMAE; trend units; R02 inequality and lemmas). Many are classical (see R2-6). |

---

## 5. Role scores

Scales:
- **Implementer calibration (1–5):** how well claims match evidence; 5 means nothing material needed correcting.
- **Verifier yield (1–5):** independence × material problems found × coverage; 5 means it found everything material that I or the verifiers of other items found.

| role | score | assessment |
|---|---|---|
| idfree implementer | 3.5 | Excellent protocol: separate validation and test, nested streams, paired SEs, FD-checked gradients, 18 claims. 11/18 confirmed, 7 partial, 0 refuted. 3 material overstatements: the Prop. 2(iii) number, the E2E factor from the unregularised arm, and the under-tuned MLP. Also "equals"/"only" wording; replicated V04 and V11 without citing them (concurrency); used oracle K=7 without label-free selection ([meta] M1: benign given ≥20 restarts). |
| idfree verifier | 4.5 | Fully independent EM, Fisher, E2E and MLP code; new test set and seeds; added n=48k; ran the λ grid. Found the conceptual misreading of Prop. 2(iii) and the λ-selection problem. Did not re-run K=4/K=10, the full NLL fit, or the 96k E2E probe, though these were listed honestly. Missed the oracle-K question and the duplication with the ledger. |
| realdata implementer | 3.0 | Strongest protocol in the round: hash-pinned data, preregistration with frozen-parameter hashes, calendar-block SEs, decision log. 11/18 confirmed, 7 partial, 6 of them material. Problems: the stale P3 premise (not the implementer's fault: concurrency); a pooled single-seed MLP as the "strong learned baseline" against per-series closed-form models; a coverage bug; ACG "MLE" that does not exist on quantised data and fits stopped at the iteration cap; a false posterior-mass sub-claim; a log-score claim without a probabilistic baseline; pooled MSE dominated by ETTh1. |
| realdata verifier | 5.0 | The best adversarial yield of the round. Found 2 high-severity problems (the MRE premise, re-derived independently; the per-series MLP baseline), the coverage bug, MLE non-existence and ridge dependence, and the false sub-claim. Used Newey–West and block-bootstrap SEs and multi-seed MLPs, and found and fixed a bug of its own. Minor misses: did not quantify the log-score tail ([meta] M2) or the scale dominance ([meta] M3); no probabilistic learned baseline; its many test reads were not logged as exposure. |
| theory implementer | 4.0 | Correct proofs and strong falsification (384 instances, including ill-conditioned and degenerate families). New convergent hierarchies narrow the sandwich 4.4×. Honest negative results. 18/23 confirmed. One material attribution error (distillation credited to "forecast alignment" without the soft-label-CE / exact-gate controls). An unconverged optimiser value was presented as an optimum and a "ceiling". One heavy-tailed MC moment had not converged. |
| theory verifier | 5.0 | Built truth sources that do not depend on `p1_lib`: deterministic quadrature and its own defensive IS. Found the decisive missing control (soft-label CE), the optimiser non-convergence, and the unconverged moment. Not its brief, but missed: the R02 inequality is classical change of measure. |
| scaling implementer | 4.0 | Well calibrated: theory with no fitted constants matches MC; equivalences proved exactly; useful pitfalls (subnormals). 12/15 confirmed. 1 material unfair comparison (Matérn at lower state dimension). Some quoted numbers cannot be traced to artefacts; "resolved" is too strong for R09; timings are implementation-specific; part of V10 was re-derived. |
| scaling verifier | 4.0 | Independent GMRF, FFT and Fourier-inversion implementations. Separated sampling noise from implementation differences by re-running on the implementer's test sets. Added a Gauss–Legendre control that *strengthened* a claim. Found the matched-dimension problem and the untraceable numbers. Little challenge on decision relevance (is "1% of R_Bayes" the right target?) or prior art (Bennett/Gersho, Balasubramanian 1997, Hartikainen–Särkkä 2010). |
| planner / critic (round-1 selection and scheduling) | 3.0 | Good choice of items: all four produced substantive and mostly confirmed results. But round 1 was launched before the verification was integrated (stale premise, re-derivations), had a single real-data source family despite the "≥2 sources" guardrail (RSI_DESIGN §3.3), had no item aimed at R01's decision question, and did not run the F1 falsifier (redteam-08). |

### 5.1 Lessons → prompt changes (apply in round 2)

**All implementers:**
1. *Ledger diff.* Diff your premises against the current `rsi/ledger.json` at the start and again before finalising. Cite the ledger IDs you rely on or replicate, and label replications as replications.
2. *Baseline parity table.* For every comparative claim, list for each arm:
   - the hyperparameter grid;
   - the selection rule (validation only);
   - the number of seeds (≥3 for stochastic learners);
   - the scope (per-series vs pooled);
   - the compute and state dimension.

   Headline ratios must use validation-selected settings for every arm. Untuned or unregularised variants are secondary.
3. *Minimal control.* When you credit a gain to a mechanism, also run and report the control that has the same information but not the mechanism. Examples: soft-label CE alongside distillation; the exact closed-form gate; matched state dimension; K chosen without the oracle.
4. *Privileged-information table.* List what each method knows: K, model family, zero means, noise variance, IDs, the prior, the exact m. Results that use known-prior quantities are labelled "in-prior reference" and do not count toward R01.
5. *Convergence evidence.* Every optimiser behind a headline number reports iteration-cap hits, final gradient norm, and agreement across starts. Every MC estimate of a heavy-tailed quantity gets a convergence table over n.
6. *Precision words.* Do not write "equals", "only", "every", "resolved" or "best" without a CI, a proof, or an explicit scope. "Best" must name the candidate set.
7. *Traceability.* Every number in a claim must appear in a results file. Run a grep-based traceability check before submitting.
8. *Real data.*
   - Report per-dataset results plus a scale-free aggregate.
   - Use CRPS (or bin-probability scores) for quantised data.
   - Include a probabilistic learned baseline for any probabilistic claim.
   - Log every test-split read in `TEST_EXPOSURE.json`.

**All verifiers** (keep what worked; add the rest):
1. *Baseline-strengthening attempt.* Required, with at least 20% of the budget. The realdata and idfree verifiers did this and it produced their most important findings.
2. *Minimal-control attempt* for every mechanism claim (the theory verifier's best finding).
3. *Premise check against the current ledger.* A stale premise is high severity.
4. *Prior-art pass.* Label each "proved" claim as classical, likely classical, or plausibly new, with a reference or a search note.
5. *Unverified means unverified.* Claims you did not re-run are reported as "not independently verified", not "confirmed".
6. *Decision impact.* For each issue, state whether it changes a ledger status or an R-problem verdict.

**Planner / critic:**
1. *Integration barrier.* Start round-N+1 implementers only after round-N verification and the ledger update are committed. If you must run in parallel, broadcast ledger deltas to running agents.
2. *Per-round quotas.* Each round has at least one R01 item with a preregistered decision rule. Any external-validity claim uses at least 2 independent real sources.
3. *Seal a fresh holdout per round* and keep the exposure log.

**Meta-critic (next round):** compute per-role calibration (share of claims confirmed with no material correction) and verifier miss rate (material issues found later, by the meta-critic or the next round, that the verifier missed). Track both across rounds.

### 5.2 Missing lenses (add as critics in round 2's critique step)

1. **Baseline parity and fairness.** This round's dominant failure mode.
2. **Privileged information and known-prior leakage.** §4.3.
3. **Prior art and novelty, per claim.** The ledger's R01 note lists overlapping 2026 work (Simulacrum; "Diagnosing Data Needs in Synthetic-Prior TSFMs"; SynForecast) that no round-1 item engaged. arXiv is blocked here, so record "abstract-level only".
4. **R01 decision relevance.** For each claim: what would a TSFM or forecasting practitioner do differently?
5. **Statistical aggregation and exposure.** Scale-free pooling, per-source reporting, multiplicity across many forecasters × datasets, test-exposure accounting.
6. **Optimiser and MC convergence.**
7. **Traceability.**

---

## 6. Round-2 items (at most 6)

VOI and cost are on a 1–5 scale. All items inherit the prompt changes in §5.1. R2-6 is a prerequisite for R2-1 to R2-5.

### R2-1. Sealed out-of-time re-test of the frozen round-1 real-data conclusions (ETT days 600–725)

VOI 4 · cost 1 · targets R02, R11, R12, R01.

**Rationale.**
- The round-1 ETT test split has been read repeatedly ([§4.4](#44-benchmarks-anti-alignment-test-exposure-reference-numbers)).
- Days 600–725 were never read ([meta] M4).
- Re-testing frozen models costs about an hour. It gives an uncontaminated, out-of-time check of the conclusions behind R01 and R02:
  - rejection of the hand-designed banks;
  - the ETTh1-only edge of i over per-series OLS;
  - the per-series MLP's 8% edge over i;
  - the EB gain;
  - corrected coverage.

**Success criteria.**
1. Before reading test-2, commit `PREREG_TEST2.json` containing:
   - SHA-256 of `frozen_params.pkl`, `frozen_learned.pkl` and the 4 CSVs;
   - scaling with the round-1 train-split moments;
   - the windows: those whose 8 targets lie in days [600, 725);
   - the frozen forecasters: a, d, d3, the per-series MLP (verifier configuration, seeds 0–2), d2 (seed 0), f, f\*, g, g\*, hB, hB\*, i (iK4series, frozen) and iK1series;
   - six directional hypotheses:

     | id | hypothesis |
     |---|---|
     | H1 | d3 < f\* |
     | H2 | d3 < hB\* |
     | H3 | i < d3 |
     | H4 | per-series MLP < i |
     | H5 | g < f |
     | H6 | \|cov80(i) − 0.80\| ≤ 0.03 with randomised PIT for atoms |

2. Run a single evaluation. Report:
   - per-dataset paired MSE differences, with 6-day calendar-block bootstrap 95% CIs (2,000 resamples);
   - the scale-free aggregate (mean over the 4 datasets of the log MSE ratio) with its block-bootstrap CI.
3. Replication rules:
   - H1–H5 each replicate if and only if the scale-free CI excludes 0 in the predicted direction, Holm-adjusted over the five.
   - H6 replicates if and only if the pooled coverage CI lies inside [0.77, 0.83].
4. No refits or code changes after unsealing; log any deviation.
5. Write `TEST2_RESULTS.json` and the resulting ledger lines (replicated / not replicated) for realdata-hand-banks-falsified, -learned-mechanisms, -eb-reweighting and -calibration.

### R2-2. Multi-source frozen-protocol benchmark with fair point and probabilistic baselines (R01 forecasting value with full training data)

VOI 4 · cost 4 · targets R01, R02, R12, R13, R11, R07, R10.

**Rationale.**
- All round-1 real-data evidence comes from one dataset family and one short protocol (L=16), against a baseline set that turned out to be beatable.
- The probabilistic claims had no probabilistic learned baseline.
- L=96 makes daily cycles visible: per-series EB already put weight on daily kernels for some series.

**Success criteria.**
1. **Sources.** At least 5, of which at least 4 are non-ETT, all SHA-256-pinned:
   - exchange_rate (8 daily series);
   - electricity (20 series from a preregistered random draw with a fixed seed);
   - traffic (20 series);
   - solar_AL (10 series);
   - M4-Hourly (all 414 series, official split).

   ETT is development-only. Use chronological 60/20/20 splits, except M4.
2. **Protocols** (preregistered):
   - P16: L=16, M=8;
   - P96: L=96, M=24.
3. **Candidates**, frozen before any test read.
   - Closed-form:
     - f\*;
     - g\* (EB π);
     - hB\* (library EB);
     - i\*: learned ACG mixtures with K∈{1,2,4}, ridge chosen on validation, MRE-tilted gate, explicit atom handling for constant windows, and no fit stopping at the iteration cap.
   - Learned:
     - per-series and pooled OLS/ridge;
     - per-series and pooled MLP (≥3 seeds; L2 and width chosen on validation);
     - per-series Gaussian-head or MDN MLP (3 seeds);
     - seasonal naive;
     - per-series ETS (statsmodels).
   - Every point forecaster also gets a split-conformal Gaussian predictive per horizon, so that CRPS and coverage are defined for it.
4. **Metrics.**
   - MSE and MAE.
   - CRPS: closed form for Gaussian mixtures; numerical for t-mixtures, validated against quadrature to relative error < 1e-6.
   - 80% coverage, with randomised PIT for atoms.
   - Scale-free aggregate: mean over sources of the log MSE or CRPS ratio to per-series OLS, with block-bootstrap CIs.
5. **Preregistered decision rule** (Holm over {MSE, CRPS} × {P16, P96}):
   - *Closed-form forecasting value*: the validation-selected closed-form variant beats the validation-selected best learned baseline on the scale-free aggregate at adjusted p < 0.05, and is not worse by more than 2 block SEs on any single source.
   - *Negative*: the best learned baseline wins at adjusted p < 0.05.
   - Otherwise *tie*.
6. **Test exposure.** Exactly one test read per source, logged. Deliver per-source tables and the R01 V1/V2 verdict.

### R2-3. Few-shot and cross-source transfer of learned closed-form priors, with a predicted crossover (R01 in the low-data regime)

VOI 5 · cost 4 · targets R01, R02, R11, R09.

**Rationale.**
- A prior should matter most when target data are scarce. Round 1 tested only about a year of training data per series, where learned linear and MLP models are expected to win.
- A prior learned on *other* sources that beats learned baselines on short target histories would be value beyond "the Bayes solution of a known prior".
- Predicting the crossover in advance makes the item falsifiable.

**Success criteria.**
1. **Source priors.** Leave one source out over the R2-2 sources (P16). On all sources except the target B, learn the mechanism library (Haar-ML ACG mixture, K∈{2,4,8}, ridge chosen on source validation), then freeze it.
2. **Arms on target B**, for N ∈ {0 (zero-shot), 1, 3, 7, 30 days, full}:
   - the MRE-tilted closed form, with EB re-weighting of π on the first N days;
   - per-series OLS/ridge and a per-series MLP (3 seeds) trained on the same N days;
   - a pooled MLP pretrained on the other sources, both zero-shot and fine-tuned on the N days;
   - an MLP student trained on 96k synthetic windows from the frozen learned prior (zero-shot).
3. **Prediction first.** Before running step 2, write `PREDICTION.json` with N* = p·σ̂²/Δ̂ windows, where:
   - p = L+1;
   - σ̂² is the per-series OLS residual variance on source validation;
   - Δ̂ is the frozen prior's cross-source excess over full-data per-series OLS on source validation.
4. **Evaluation.** Evaluate every arm on B's test windows: paired, block bootstrap, 3 seeds for stochastic arms.
5. **Decision rules.**
   - *Low-data value*: the closed-form arm beats every learned arm at N ≤ 7 days in the scale-free aggregate over targets (95% CI excluding 0) and on at least 3 of 5 targets.
   - *No value*: some learned arm is not worse at every N ≥ 1 day.
   - *Theory supported*: the observed crossover is within a factor of 2 of N* on at least 3 of 5 targets.
6. **Decomposition.** Report, per target, R_real(student) − R_real(m_P) against R_real(m_P) − R_real(per-series OLS).

### R2-4. F1 falsifier: do closed-form diagnostics rank synthetic priors by real-data usefulness? (R01 diagnostic value)

VOI 5 · cost 4 · targets R01, R15, R02.

**Rationale.**
- The current positioning of the framework (ledger R01; redteam-01 and -08) is "an exact measurement instrument for synthetic-prior design". No test of that claim exists.
- In round 1, one diagnostic failed (marginal likelihood) and one worked (the decomposition), each on a single dataset family.
- If the closed-form score of m_P on real validation data ranks priors the same way students trained on those priors do, the closed form saves a training run per candidate prior.

**Success criteria.**
1. **Priors.** Freeze at least 8 before any real-data evaluation:
   - prototype;
   - prototype-EB;
   - prototype with fixed-unit trend;
   - 45-mechanism library, uniform and EB;
   - learned ACG (from the R2-3 source pool);
   - KernelSynth-like finite random compositions (≤ 2 operations over about 10 base kernels);
   - prototype plus local-level/random-walk and point-mass mechanisms.

   Each needs a sampler and an exact dense closed-form m_P at L=16.
2. **Student.** The same for every prior: sklearn MLP 16-128-128-8, L2 chosen on a synthetic validation set from that prior, 3 seeds, 96k synthetic windows, MSE head. Students never see real data.
3. **Diagnostics**, computed on real *validation* windows of the R2-2 sources only:

   | id | diagnostic |
   |---|---|
   | D1 | mean held-out shape log-likelihood (no labels needed) |
   | D2 | \|cov80 − 0.8\| of the exact predictive |
   | D3 | validation MSE of m_P (closed form, no training) |
   | D4 | exact in-prior Bayes gap of the student |

   Outcome: each student's zero-shot test MSE per source.
4. **Validity rule.** A diagnostic is *valid* if and only if its Spearman correlation with the outcome across priors, averaged over sources, is ≥ 0.6, with a 95% bootstrap lower bound > 0 (bootstrap over priors and calendar blocks).
5. **Falsification rule.** The design claim (redteam-08) is FALSIFIED if:
   - none of D1–D3 is valid; or
   - the prior ranked best by the best valid diagnostic fails to beat the student of the KernelSynth-like prior by more than 2 block SEs on at least 3 sources.
6. **Cost.** Report the CPU-time saving of D3 relative to training one student per prior.

### R2-5. Training-signal theory and test: Rao–Blackwellised closed-form targets and NLL heads for generic students

VOI 3 · cost 3 · targets R03, R04, R13, R01.

**Rationale.**
- Round 1's most robust in-prior finding is that forecasting-loss training is far from Bayes, while likelihood or ID signals are efficient.
- Two cheap remedies follow, both relevant to TSFM training:
  - (a) Regress on the per-sample mechanism mean h_Z(x) instead of noisy y. Any conditionally Gaussian simulator provides h_Z(x), even when the mixture posterior is intractable. Alternatively regress on m(x) where it is available.
  - (b) Use a mixture-density NLL head.
- Linear-smoother theory predicts that h_Z targets shrink the variance term by a factor of about E S(x)/E tr V(x) ≈ 0.0203/0.6087 ≈ 1/30 in the prototype prior.
- The real-data arm tests whether the effect survives prior mismatch; the decomposition predicts a near-null result for poor priors.

**Success criteria.**
1. **Theory.**
   - Give the predicted variance-term ratios for y, h_Z and m targets (a student linear in its features; exact expression E[φφ′ Var(t|x)]).
   - Give the asymptotic MSE-vs-NLL gate ratio from the round-1 information matrices: tr(VH⁻¹)/tr(HI_NLL⁻¹) ≈ 2308/481 ≈ 4.8.
   - FD-check every gradient (relative error < 1e-6).
2. **In-prior experiment.**
   - Priors: the prototype, and a KernelSynth-like prior with at least 10³ mechanisms.
   - Students: MLPs with about 2k and 20k parameters, L2 chosen on validation, 3 seeds, n ∈ {24k, 96k, 384k}.
   - Outcomes: E‖g−m‖²/M on a common 200k test set (prototype), or paired MSE (large prior).
   - H_E1: at n=24k, h_Z targets cut the excess by at least 2× relative to y targets, on every seed.
   - H_E2: at n=24k, the point forecast of an MDN head (K=7) has lower excess than an MSE head, on every seed.
   - The theory is supported if the measured ratios are within a factor of 2 of the predicted ones.
3. **Out-of-prior.**
   - Train with the same targets and heads on the learned prior from R2-3. Measure zero-shot paired test MSE on at least 3 real sources.
   - *Transfers*: the in-prior ordering holds in the scale-free aggregate with a 95% CI excluding 0.
   - Otherwise report whether the outcome is the predicted null, Δ within ±1% scale-free.

### R2-6. Round-2 foundation: correction propagation, shared real-data and metrics module, regression tests, prior-art audit

VOI 4 · cost 2 · targets R01, R08, R04, R13, R12.

**Rationale.**
- Several round-1 numbers are stale or wrong:
  - the P3 v0 premise in realdata;
  - the coverage tie bug;
  - the unconverged generalised-Chernoff optimum;
  - the Prop. 2(iii) reading;
  - the R_Bayes digits.
- R2-1 to R2-5 all need the same loaders, splits, scale-free metrics, block bootstrap, mixture CRPS and atom-aware PIT. Building these once avoids five divergent implementations.
- The prior-art audit feeds R01 directly: which round-1 "proved" results are classical?

**Success criteria.**
1. **Corrected library**, in `rsi/round_02/foundation/`, with passing unit tests for:
   - the f\* predictor: paired in-prior test f\* − f < 0 at z < −20 (n=200k, B-loc-scale);
   - randomised-PIT coverage for atoms: invariant to perturbations of π of order 1e-15, and reproducing the verifier's consistent ETT coverages (f 0.732, g 0.754, hB 0.811, i 0.794);
   - a converged generalised-Chernoff optimiser (multi-start, gradient norm < 1e-8) that reproduces ≤ 0.624225;
   - Prop. 2(iii) evaluated with λ_min, reproducing mean S/λ_min ≈ 1.29;
   - Gaussian- and t-mixture CRPS against quadrature (relative error < 1e-6).
2. **Data module**:
   - SHA-256-pinned loaders for ETT (with test-2 sealed) and the R2-2 sources;
   - split and window functions;
   - scale-free aggregation;
   - calendar-block bootstrap;
   - a `TEST_EXPOSURE.json` logger.
3. **`corrections.json`.** One entry per corrected round-1 number (claim id, old value, new value, evidence path). Include the R_Bayes reference 0.60870 ± 0.00001 with all three estimates.
4. **Prior-art table** covering every round-1 claim with status "proved".
   - Label each classical, likely classical, or plausibly new, with at least one reference or search note.
   - Candidate references, cited from memory: Efron 1975; Orchard & Woodbury 1972; Louis 1982; Magill 1965; Hora & Buehler 1966; Severini, Mukerjee & Ghosh 2002; Tyler 1987; Lindsay 1983; Bennett 1948; Balasubramanian 1997; Hartikainen & Särkkä 2010; Rényi-divergence importance-weighting bounds.
   - Also cover the overlapping 2026 works named in ledger R01, at abstract level only.

### Recommended order and selection

- **Order.** R2-6 → R2-1, then {R2-3, R2-4} in parallel, then {R2-2, R2-5}. R2-3 and R2-4 can reuse R2-6's data module and do not need R2-2.
- **Under HANDOFF's cap of 4 research items:**
  - R2-6 and R2-1 are run by the integrator *before* the round starts. They are hygiene and confirmation (cost 3 together).
  - The research items are then R2-3, R2-4, R2-2 and R2-5.
  - This satisfies "≥1 real-data, ≥1 theory": R2-5 carries the theory, together with R2-3's preregistered N* prediction.
- **If only two research items fit:** R2-3 and R2-4. These are the two direct R01 tests with genuinely uncertain outcomes.
- **Still blocked here:** HANDOFF G1 (exact Bayes-gap benchmark of real TSFMs) needs GPU and HuggingFace access. Keep it queued; it remains the most direct test of the measurement value of the framework.

---

## 7. Ledger updates

Proposed; the integrator applies them. New claim IDs reuse the item claim IDs so they stay traceable.

| id | new status | note |
|---|---|---|
| P1 | proved | Statement and closed forms proved (theory-P1a–e). Verifier re-derived them, with 0 violations in 192 quadrature + 72 independent-IS instances. Tightened prototype sandwich 0.60373 ≤ R_Bayes ≤ 0.61328 (proved bounds; values confirmed to 1e-12). Generalised-Chernoff ≤ 0.624225, corrected from 0.625292. |
| P2 | proved | Decompositions, χ²/TV-diameter bounds, Theorem A (CVaR rate dCE·log(1/dCE)), C1 and C2 proved and confirmed. The "prediction-weighted gate loss" idea is a negative result at n=24k: disagreement-weighted CE +0.00095; MSE-trained gates 9–17× CE. The gain from distilling onto m(X) is label denoising (soft-label CE equal). |
| P3 | corrected (unchanged status; add evidence) | realdata verifier re-derived the MRE tilt independently: in-prior f\*−f = −0.0097 ± 0.00024 (n=200k) and −0.0093 (n=400k). On ETT the hand-bank rejection holds against f\* (OLS−f\* = −0.0757, t=−7.6). realdata claims premised on "f is MRE" must be restated. |
| P4 | numerically_supported (unchanged) | Not tested in round 1. The identification-cost collapse with L (scaling E33) is only qualitatively consistent. |
| V04 | proved; replicated | idfree reduced 1718-parameter student −7.8% (implementer) and −7.9% (verifier) excess. |
| V05 | proved (refined) | Identifiable dimension 1870 (Jacobian rank of the 2023 class); 1718 for the zero-mean generic class; ≤ 652 bank-specific (upper bound, not shown minimal). |
| V08 | numerically_supported (refined) | ID-free 20k MLP with L2 tuned on validation: excess 0.0353 (3 seeds), about 8.7× the ID-supervised student; untuned 0.0475. |
| V10 | proved (prior art: Magill 1965); replicated | All 5 Markov mechanisms match to ≤ 1e-12 up to L=1024, in two independent implementations. Taylor-6 SSM for RBF/LP adds ≤ 0.011% excess up to L=1024. |
| V11 | numerically_supported; replicated twice | QDA plug-in vs CE gate: −33% (implementer) and −35% (verifier) at 24k; −33% at 96k. Experts identical to 7e-15. Classical (Efron 1975). |
| idfree-02 | numerically_supported | ID-free EM+GMR excess is 0.66–0.74× the document's ID-supervised student at 24k and 96k, replicated independently. Conditions: correct Gaussian family; EM reaches the ML basin (≥20 restarts); K=7 recovered by validation LL over {4,7,10} ([meta] M1). In-prior only. |
| idfree-05 | numerically_supported | Price of missing IDs on the efficient route: +8–12% (seed-dependent). Missing information, not optimisation (EM from the truth gives the same solution). |
| idfree-08/09/10 | numerically_supported | In the QMoE class, forecasting-loss training is ≥6× further from Bayes than the ID-supervised student at 24k, even with a validation-chosen ridge. Gate-only MSE is 9–17×; tuned MLPs about 9×. Training MSE ends below the Bayes training MSE. Found by 4 independent implementations. |
| idfree-11 | proved (algebra); numeric reading refuted | Jδ = Cov_w(a,h) and the Cauchy–Schwarz bound hold. "Forecast loss sees ≤ S/σ² ≈ 0.05 of the ID information" is wrong: the valid S/λ_min averages 1.29 (vacuous). |
| idfree-12 | proved | I_CE ⪰ I_NLL ⪰ HV⁻¹H. Median information share per direction: MSE 0.108, NLL 0.625. Predicted gate excess at 24k: 0.00159 / 0.00251 / 0.0120. Specialisation of the missing-information principle and quasi-likelihood efficiency. |
| idfree-04 | numerically_supported (qualified) | CE-gate excess ≈ tr(HI⁻¹)/n: ridge-regularised fit within +3–8%, unregularised MLE +12–22%, at 24k, 48k and 96k. |
| idfree-15/16 | proved / numerically_supported | See V05 and V04. "Redundancies" should read "structural zeros" for the 96 linear-gate and 56 intercept parameters. |
| realdata-exact-calibration | proved (K=1); classical for mixtures | Mixture-of-t predictive exactly calibrated in-prior under right-Haar; numerically confirmed at extreme (c,s). |
| realdata-white-floor | proved | Scope: requires π_white > 0. EB can remove the floor. |
| realdata-eb-certificate | proved (classical) | Lindsay-type gradient condition; frozen fits certified to ≤ 3.1e-10. |
| realdata-learned-mechanisms-identity | proved; real-data caveat | Haar-ML equals the ACG-mixture MLE. On quantised ETT the MLE does not exist, so the fitted mechanisms are ridge-regularised estimates. |
| realdata-hand-banks-falsified | numerically_supported (restated) | An exactly equivariant per-series OLS beats every hand-designed bank including the MRE f\*: scale-free MSE ratio 0.73–0.75, worse on all 4 ETT sets. Rejection is of bank+π with (c,s) ⊥ (mechanism, shape). |
| realdata-eb-reweighting, -bank-expansion | numerically_supported | g−f −0.0116 (t=−11.8). hB−g −0.0296, heterogeneous (ETTh1 +0.0446). Expansion without EB hurts. |
| realdata-learned-mechanisms | numerically_supported (corrected) | Learned closed form ≈ per-series OLS (scale-free 0.982, ETTh1-only edge) and ≈ pooled MLP (0.996). **Loses to a per-series MLP**: 0.923; test +0.0248 (t=9.5), validation +0.0134. |
| realdata-learned-attribution | numerically_supported | K=1 learned mechanism ≡ per-series OLS (−0.0011 ± 0.0011). The Bayes machinery adds no MSE. |
| realdata-calibration | corrected | 80% coverage with consistent atom handling: f 0.732, g 0.754, hB 0.811, i 0.794. Non-degenerate windows: 0.717, 0.740, 0.803, 0.783. Old values were affected by round-off. |
| realdata-posterior-mass | partially refuted | Zero weight on daily-period kernels holds for per-dataset and global EB, not for the selected per-series EB (ETTh1 OT 0.176). |
| realdata-logscore-best | weakened / open | Best only among closed-form probabilistic forecasters. Tail-driven on quantised sets (ETTh2/ETTm2 mean gain 2.5–10× the median; [meta] M2). Needs CRPS and a probabilistic learned baseline (R2-2). |
| realdata-student | numerically_supported | Student term on ETT +0.0049 (t=9.6), about 1/27 of the prior-mismatch term. |
| realdata-likelihood-vs-mse | numerically_supported | Held-out likelihood can favour a bank with worse MSE (ETTh1). Marginal likelihood is not an acceptance criterion; use paired validation scores. |
| theory-regression-upper, theory-projection-lower | proved | Convergent closed-form hierarchies; prototype values 0.61328 (127 features) and 0.60373 (dictionary). |
| theory-majorant-optimality | proved (scope-limited) | Holds for majorants valid on all of R^K. The numeric "ceiling" is ≤ 0.6242, not 0.6253. |
| theory-P2-distill | refuted as stated; reinterpreted | The 40% gain over ID-CE reproduces, but soft-label CE and the exact closed-form gate match it. The mechanism is label denoising via the known prior, not forecast alignment. Known-prior quantity: does not count toward R01. |
| theory-R02-ineq, -mixture | proved (classical change of measure) | Finiteness thresholds confirmed: AR 2.294–2.35; sinusoid 1.2667–1.27. |
| theory-R02-eval | numerically_supported (corrected) | AR(0.5) bound 19× loose. Sinusoid bound ≈ 2.03 (≈200× loose; MC estimate, not certified). Prior mismatch dominates student transfer by 5–93×. |
| scaling-midpoint-identity | proved | — |
| scaling-excess-law | numerically_supported (heuristic) | Sinusoid K_1% within about 2.6%; AR conservative +7–18%. |
| scaling-K-AR-saturates, -K-freq-linear, -jeffreys-for-density, -placement | numerically_supported | For MSE, K follows predictive sensitivity: AR saturates near 5.6–6.7 equal-width nodes (beyond L=1024 by theory only); frequency grows about linearly in L (asymptote 5.74 L). The Jeffreys volume governs density accuracy only. Placement saves 23–48% for AR. Scope: scalar parameters, uniform priors, one SNR. |
| scaling-nonmarkov-taylor | numerically_supported (corrected) | Taylor-6 SSM ≤ 0.011% excess up to L=1024. Against KL-fitted Matérn at matched state dimension the advantage is 2.4–16.5× (d=4–6); Matérn is better at d=2. |
| scaling-trend-physical-units, -trend-effect-small | proved / numerically_supported | Prototype trend prior inconsistent across L (KL 0.29–1.05 nats); fixed-unit version consistent; R_Bayes effect ≤ 3e-4. |
| scaling-proto-idcost-collapse | numerically_supported | Identification cost 0.0205 → 1.2e-6 from L=16 to 256. |
| R01 | partially_answered (forecasting value: negative so far) | Hand banks lose; learned closed form ≈ per-series OLS and 8% worse than a per-series MLP on ETT (L=16). Instrument value (Bayes gaps, decomposition, calibration) is mostly in-prior. Decision rules for V1–V5 in round 2 (R2-2 to R2-5). Overlapping 2026 work still not engaged. |
| R02 | partially_answered | Hölder–Rényi transfer inequality proved but 19–200× loose. Real data: prior mismatch ≫ student term (27×). Coverage gap measures misspecification (after the bug fix). Likelihood screening fails (white floor; held-out likelihood anti-aligned with MSE). |
| R03 | answered_in_prior | IDs are unnecessary for likelihood training of the correctly specified family (EM+GMR beats the ID-supervised student). The training signal is the bottleneck: forecasting-loss training is ≥6× further from Bayes at n ≤ 96k. Information ordering CE ⪰ NLL ⪰ MSE proved. External validity untested (R2-5). |
| R04 | partially_answered | Asymptotic tr(HI⁻¹)/n for CE gates (within 3–22%). CVaR Theorem A with an attained rate. Local factor ≤ about 6. No finite-sample bound; MSE gates 2.6–3.6× above their asymptotic prediction. |
| R05 | partially_answered (strengthened) | Merging predictively different mechanisms costs MSE; splits are cheap; ID recovery at the ceiling. CE penalises predictively irrelevant distinctions (C1). |
| R06 | answered (relative to hypothesis class) | 1870 identifiable / 1718 zero-mean generic / ≤ 652 bank-specific. Reduced student −8%. |
| R07 | answered_for_markov | MMAE exact (classical); Taylor-6 SSM for smooth kernels; memory O(KLd). Wall-clock implementation-specific. Switching (IMM) untested. |
| R08 | largely_answered | Closed-form sandwich [0.60373, 0.61328]; convergent hierarchies; exponential-majorant route saturates at ≤ 0.6242. |
| R09 | partially_answered | Scalar continuous parameters with uniform priors resolved (sensitivity law). Switching and multi-parameter families open. |
| R10 | answered_for_L_scan | Prototype trend inconsistent across L; fixed-unit version proposed; effect on R_Bayes ≤ 3e-4. The h scan is not done. |
| R11 | partially_answered | Multi-seed in-prior done. One real dataset family. Held-out mechanisms not done. |
| R12 | partially_answered | Strongest real-data baseline at ETT L=16 is a per-series MLP (scale-free 0.923 vs learned closed form). In-prior: tuned 20k MLP excess 0.0353. |
| R13 | partially_answered | Exact in-prior calibration of the t-mixture; coverage corrected. CRPS not done. Log score unreliable on quantised data. |
| R15 | open | Not addressed in round 1. |
| B-in-prior-7 | update | R_Bayes = 0.60870 ± 0.00001 (stratified MC over 1.12e8 histories; V03's 0.608656 ± 0.000021 at z=−1.9). Add reference rows at 24k: QDA plug-in 0.0025–0.0026, EM+GMR 0.0027–0.0029, document student 0.0040, tuned E2E 0.0246, tuned 20k MLP 0.0353. |
| B-loc-scale | update | Add f\* = 0.6970 (realdata verifier, n=200k), consistent with seed MRE 0.6967. Anti-aligned with real-data performance: do not use as a real-data proxy. |
| B-ETT-L16-v1 (new) | test split exposed | Round-1 frozen protocol (realdata). Test read repeatedly during verification: regression use only, not selection or confirmation. |
| B-ETT-test2 (new) | sealed | ETT days 600–725 (2018-02-20 → 2018-06-26), unread by any script. Reserved for R2-1 (one read). |

---

## 8. Limitations of this meta-review

- **Scope of re-checking.** I re-ran no implementer or verifier pipeline. My checks are:
  - M1 and M2/M3: new computations on saved artefacts;
  - M4–M6: static reading of code, logs and git history;
  - M7: a proof;
  - M8: a reconciliation of reported numbers.

  Everything else relies on the verifiers' independent reproductions.
- **Prior-art labels.** The labels (classical / likely classical) come from memory and were not checked: arXiv and journal sites are blocked from this shell. R2-6 should confirm them where access allows.
- **M1 coverage.** M1 uses BIC and validation log-likelihood on the implementer's validation set, only over K∈{4,7,10}.
- **M2 limits.** M2 uses per-time log scores already averaged over columns, so it cannot attribute tail windows to specific collapsed components. The verifier's per-column analysis supports the attribution only qualitatively.
- **Role scores.** These are judgments on a coarse 1–5 scale, based on one round. Next round should compute them from the calibration and miss-rate statistics in §5.1.

---

## Errata (added by the integrator after a fact-check of the round-1 report)

A fact-check workflow (5 checkers, each followed by an adversarial second reader) re-read the Chinese report against the evidence files. Four of its confirmed corrections apply to statements in this meta-review; they are recorded here instead of editing the text above.

| where | as written above | corrected |
|---|---|---|
| §0 point 1 | "Three of the four found at least one medium- or high-severity problem." | All four verifiers did: idfree (2 medium), realdata (2 high, 3 medium), theory (1 medium-high, 1 medium), scaling (1 medium). |
| §0 point 2 | "Untuned 20k MLP: 12–14× → 8.7×." | Only the 20k MLP went from 12× to 8.7× after L2 tuning; the 2k MLP gained nothing from tuning and stays at about 13.7×. |
| §1.2 M3 | "ETTh1, whose test MSE is 0.37–1.0 against 0.07–0.21 elsewhere" | Over the report's main forecasters, the other datasets span 0.07–0.40: the prototype-bank forecasters and their student reach 0.36–0.40 on ETTm1 (f 0.358, g 0.358, e 0.393, e2 0.403). ETTh1 still dominates comparisons among the strong forecasters. |
| §4.4 | "Every real-data-adapted forecaster scores 0.98–2.05 on B-loc-scale" | 0.98–2.08 (the ETTm1-trained MLP scores 2.084). Anti-alignment was measured on B-loc-scale only; B-in-prior-7 was not evaluated, although it should not be used as a proxy either. |

Related clarifications that affect how numbers in this file should be read:
- "Gate-only MSE is 9–17×" (§7, idfree-08/09/10) is relative to the CE gate with the same true experts; relative to the ID-supervised student it is about 4–7×.
- "MSE gates 2.6–3.6× above their asymptotic prediction" (§7, R04) is the implementer's figure for nearly unregularised fits (λ=1e-8) that stopped at the iteration cap. The verifier's fits from the truth give 2.2–2.3×, and about 1.3× with ridge λ=1e-4 (single seed).

The machine-readable list is in `rsi/ledger.json` (round 1, `errata_after_factcheck`).
