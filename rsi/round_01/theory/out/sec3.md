---

## 3. Falsification test of P1 and of all tightened bounds [numeric]
**Design** (`p1_falsification.py`, master seed 20261205, per-instance seeds `[20261205, index, ·]`). 384 instances, 0 runtime errors.
* *generic* (312): every cell of $K\in\{2,3,5,8\}\times L\in\{2,4,8\}\times M\in\{1,3\}$, 13 instances each; joint $(L+M)$-dim covariances $(1-\rho)\Sigma_{\rm base}+\rho\Sigma_k$ with random orthogonal eigenvectors and log10 condition numbers $\sim U[0,4]$, $\rho\sim U[0.05,1]$ (overlap from near-duplicate to unrelated), random nonzero joint means of scale $\tau\sim\log U[0.05,2]$, $\pi\sim$ Dirichlet$(a)$, $a\in\{0.3,1,3\}$ (floored at $10^{-4}$).
* *illcond* (24): log10 condition numbers $\sim U[5,8]$.
* *unident* (24): all components share the history law but not the conditional law of $Y$, so $w\equiv\pi$ and the exact value $\mathrm{ID}=\frac1M\sum_{k<j}\pi_k\pi_jG_{kj}$ is known in closed form (the seed lower bound must be exact).
* *coincide* (24): components 0 and 1 share $(A,b,S)$ but not the history law, so pair (0,1) contributes exactly 0; for $K=2$ the whole identification cost is 0.

**Reference values.** Primary: the bounded-weight IS representation (2.1), $4\times10^4$ draws per pair, refined to $4\times10^5$ per pair whenever any non-regression bound was within 6 SE. Secondary (independent code path, scipy densities): plain MC with $2\times10^5$ joint $(X,Y)$ draws, also used for the identity check of (a) ($E[\|Y-m\|^2-\operatorname{tr}S_Z-V]/M=0$). All bound comparisons are on the identification-cost scale $\mathrm{ID}=R-R_{\rm oracle}$: a first run that stored $R_{\rm oracle}+\mathrm{ID}$ produced spurious 'violations' for instances with $\mathrm{ID}\approx10^{-26}$ (lost in double precision) and is kept only in `out/run1_superseded/`.

**Family `generic`** (312 instances; 312 compared in SE units; IS refined in 88). True ID quantiles (p0/p50/p100): 1.01e-28 / 0.0226 / 1.64; relative IS SE p50 0.0023, max 0.036.

| bound | min slack (IS SE units) | # slack < 0 | # slack < −3 | ratio bound/ID: p0 | p5 | p50 | p95 | p100 |
|---|---|---|---|---|---|---|---|---|
| seed lower (C–S, h=1) | 5.2 | 0 | 0 | 1.52e-10 | 0.000491 | 0.329 | 0.942 | 0.992 |
| Gaussian-weighted C–S | -0.431 | 4 | 0 | 0.493 | 0.637 | 0.924 | 0.997 | 1 |
| dictionary projection | -0.752 | 8 | 0 | 0.547 | 0.697 | 0.949 | 0.999 | 1 |
| seed upper (Bhattacharyya) | 32.4 | 0 | 0 | 1.07 | 1.33 | 2.29 | 4.69 | 50.2 |
| Chernoff-α | 0.326 | 0 | 0 | 1 | 1.1 | 1.9 | 3.21 | 5.49 |
| generalised Chernoff | 0.326 | 0 | 0 | 1 | 1.07 | 1.53 | 3.04 | 5.49 |
| regression (risk of explicit predictor) | -3.14 | – | 1 | 0.997 | 1 | 1.04 | 17.2 | 2.02e+08 |

Checks: identity (a) max |z| = 2.84 (0 with |z|>3 of 312); IS vs plain MC in the non-rare regime (max BC ≥ 1e-3, ID ≥ 1e-6; n=289): max |z| = 3.36, fraction |z|>3 = 0.014; plain MC below a proven lower bound by >3 SE in 12 instances (max BC of those 5e-07; IS consistent with the bounds there: True); regression closed-form risk vs MC risk of the same predictor: max |z| = 3.12 (1 with |z|>3); $R_{\rm Bayes}\le R_{\rm lin}$ violations: 0.

Improvement frequencies (instances with ID > 1e-12): Gaussian-weighted C–S > seed lower in 100%, dictionary > single Gaussian in 100%, Chernoff-α < seed upper in 100%, generalised < two-component Chernoff in 73%, regression < generalised Chernoff in 86%. Best lower bound / ID: median 0.949, p5 0.697; best upper bound / ID: median 1.04, p95 3.04.

Median ratio bound/ID by cell (generic):

| cell | seed lo | GCS lo | dict lo | seed up | Chernoff | gen. Chernoff | regression |
|---|---|---|---|---|---|---|---|
| K=2 | 0.34 | 0.933 | 0.944 | 1.81 | 1.42 | 1.42 | 1.15 |
| K=3 | 0.43 | 0.936 | 0.953 | 1.82 | 1.59 | 1.43 | 1.04 |
| K=5 | 0.328 | 0.923 | 0.96 | 2.34 | 2.03 | 1.54 | 1.03 |
| K=8 | 0.305 | 0.902 | 0.943 | 2.84 | 2.42 | 1.69 | 1.02 |
| L=2 | 0.57 | 0.965 | 0.989 | 2.09 | 1.7 | 1.35 | 1.01 |
| L=4 | 0.329 | 0.916 | 0.939 | 2.26 | 1.88 | 1.49 | 1.06 |
| L=8 | 0.116 | 0.771 | 0.814 | 2.45 | 2.15 | 1.9 | 1.38 |
| M=1 | 0.322 | 0.909 | 0.943 | 2.23 | 1.88 | 1.54 | 1.06 |
| M=3 | 0.339 | 0.936 | 0.959 | 2.34 | 1.96 | 1.53 | 1.02 |

**Family `illcond`** (24 instances; 24 compared in SE units; IS refined in 4). True ID quantiles (p0/p50/p100): 1.68e-11 / 0.00193 / 0.286; relative IS SE p50 0.0032, max 0.02.

| bound | min slack (IS SE units) | # slack < 0 | # slack < −3 | ratio bound/ID: p0 | p5 | p50 | p95 | p100 |
|---|---|---|---|---|---|---|---|---|
| seed lower (C–S, h=1) | 43.2 | 0 | 0 | 5.39e-11 | 1.11e-08 | 0.0238 | 0.425 | 0.739 |
| Gaussian-weighted C–S | 14.1 | 0 | 0 | 0.0492 | 0.372 | 0.826 | 0.975 | 0.982 |
| dictionary projection | 6.42 | 0 | 0 | 0.0535 | 0.511 | 0.836 | 0.991 | 0.994 |
| seed upper (Bhattacharyya) | 48.9 | 0 | 0 | 1.31 | 1.41 | 2.38 | 19.7 | 26.5 |
| Chernoff-α | 44.8 | 0 | 0 | 1.29 | 1.32 | 1.91 | 3.71 | 5.07 |
| generalised Chernoff | 44.8 | 0 | 0 | 1.29 | 1.31 | 1.79 | 3.71 | 5.07 |
| regression (risk of explicit predictor) | -0.0753 | – | 0 | 1 | 1 | 1.67 | 3.19e+04 | 2.11e+07 |

Checks: identity (a) max |z| = 1.93 (0 with |z|>3 of 24); IS vs plain MC in the non-rare regime (max BC ≥ 1e-3, ID ≥ 1e-6; n=20): max |z| = 2.64, fraction |z|>3 = 0; plain MC below a proven lower bound by >3 SE in 2 instances (max BC of those 1.87e-06; IS consistent with the bounds there: True); regression closed-form risk vs MC risk of the same predictor: max |z| = 1.7 (0 with |z|>3); $R_{\rm Bayes}\le R_{\rm lin}$ violations: 0.

**Family `unident`** (24 instances; 24 compared in SE units; IS refined in 0). True ID quantiles (p0/p50/p100): 0.000107 / 0.203 / 3.89; relative IS SE p50 0.0041, max 0.007.

| bound | min slack (IS SE units) | # slack < 0 | # slack < −3 | ratio bound/ID: p0 | p5 | p50 | p95 | p100 |
|---|---|---|---|---|---|---|---|---|
| seed lower (C–S, h=1) | -1.54 | 13 | 0 | 0.993 | 0.996 | 1 | 1 | 1.01 |
| Gaussian-weighted C–S | -1.54 | 13 | 0 | 0.993 | 0.996 | 1 | 1 | 1.01 |
| dictionary projection | -1.54 | 13 | 0 | 0.993 | 0.996 | 1 | 1 | 1.01 |
| seed upper (Bhattacharyya) | 0.173 | 0 | 0 | 1 | 1.09 | 2.39 | 23.4 | 50 |
| Chernoff-α | -1.42 | 6 | 0 | 0.997 | 0.997 | 1.45 | 3.79 | 4 |
| generalised Chernoff | -1.42 | 11 | 0 | 0.993 | 0.996 | 1 | 1 | 1.01 |
| regression (risk of explicit predictor) | -1.42 | – | 0 | 0.993 | 0.996 | 1 | 1 | 1.01 |

Checks: identity (a) max |z| = 1.51 (0 with |z|>3 of 24); IS vs plain MC in the non-rare regime (max BC ≥ 1e-3, ID ≥ 1e-6; n=24): max |z| = 1.47, fraction |z|>3 = 0; plain MC below a proven lower bound by >3 SE in 0 instances (max BC of those –; IS consistent with the bounds there: True); regression closed-form risk vs MC risk of the same predictor: max |z| = 2.41 (0 with |z|>3); $R_{\rm Bayes}\le R_{\rm lin}$ violations: 0.

Exactness: IS − exact (z) in [-1.54, 1.42], plain MC − exact (z) in [-2.06, 2.33]; seed lower bound equals the exact value to relative 3.2e-14; the generalised Chernoff and regression upper bounds are also exact here (max rel. dev. 1.5e-09 and 8.2e-13), since $w\equiv\pi$ makes $\prod_lw_l^{\theta_l}$ constant for $\theta=\pi$ and $m$ affine. Negative slacks in this family are pure MC noise around an exact equality.

**Family `coincide`** (24 instances; 17 compared in SE units; IS refined in 7). True ID quantiles (p0/p50/p100): 0.000401 / 0.0494 / 0.394; relative IS SE p50 0.0017, max 0.0052.
Exact-zero instances ($K=2$): 7; max |bound| 1.81e-32, max IS 7.23e-33, max plain MC 1.07e-31 (all below $10^{-25}$: True; roundoff of $h_0-h_1\approx10^{-16}$, squared).

| bound | min slack (IS SE units) | # slack < 0 | # slack < −3 | ratio bound/ID: p0 | p5 | p50 | p95 | p100 |
|---|---|---|---|---|---|---|---|---|
| seed lower (C–S, h=1) | 17.9 | 0 | 0 | 0.00556 | 0.00855 | 0.535 | 0.956 | 0.97 |
| Gaussian-weighted C–S | 0.159 | 0 | 0 | 0.695 | 0.756 | 0.965 | 0.999 | 1 |
| dictionary projection | -0.174 | 1 | 0 | 0.744 | 0.79 | 0.972 | 1 | 1 |
| seed upper (Bhattacharyya) | 132 | 0 | 0 | 1.35 | 1.42 | 2.17 | 3.17 | 3.78 |
| Chernoff-α | 82.4 | 0 | 0 | 1.18 | 1.24 | 1.8 | 2.79 | 3.56 |
| generalised Chernoff | 18.1 | 0 | 0 | 1.03 | 1.05 | 1.47 | 2.08 | 2.11 |
| regression (risk of explicit predictor) | -1.99 | – | 0 | 1 | 1 | 1.02 | 1.45 | 2.56 |

Checks: identity (a) max |z| = 2.14 (0 with |z|>3 of 24); IS vs plain MC in the non-rare regime (max BC ≥ 1e-3, ID ≥ 1e-6; n=17): max |z| = 1.81, fraction |z|>3 = 0; plain MC below a proven lower bound by >3 SE in 0 instances (max BC of those –; IS consistent with the bounds there: True); regression closed-form risk vs MC risk of the same predictor: max |z| = 1.45 (0 with |z|>3); $R_{\rm Bayes}\le R_{\rm lin}$ violations: 0.

Pair (0,1): $I_{01}\le1e-31$ and seed upper term $\le1.8e-32$ (roundoff zeros).

**Confirmatory re-test** (`p1_falsification_retest.py`; fresh random numbers, IS $4\times10^5$ per pair, plain MC $2\times10^6$, paired regression excess on $10^6$). Re-tested: every instance with any slack below −2 SE or with IS-vs-plain-MC |z| > 3 in the non-rare regime (5 instances; under N(0,1) about 0.8 such IS/MC flags would be expected among 289, 4 were seen).

| instance | main-run min slack | re-test min slack | re-test IS vs MC z |
|---|---|---|---|
| 233 (generic, K=5, L=8, M=3) | 35.81 | 115.50 | -0.05 |
| 183 (generic, K=5, L=4, M=1) | 36.48 | 110.94 | -0.20 |
| 57 (generic, K=2, L=8, M=1) | 32.33 | 100.71 | 1.05 |
| 284 (generic, K=8, L=4, M=3) | 1.51 | 16.21 | 0.16 |
| 238 (generic, K=8, L=2, M=1) | -3.14 | 2.32 | -0.38 |

All re-tested minimum slacks > −3: True. The main-run flags were therefore Monte Carlo artefacts: with $4\times10^4$ draws per pair the IS standard error is underestimated when a pair's overlap mass lies in the tail of $q_{kj}$ (seen for $K=8$), and plain MC under-samples rare overlaps.

**Prototype dictionary lower bound, independent MC check** (`p1_dict_mc_check.py`, $2\times10^6$ histories, rng 555): for the explicit dictionary function of each of the six largest pairs, MC estimates of $b$ and $G$ give $b^2/G$ (×1e-3, per step): periodic-local_periodic: closed 4.3195, MC 4.3169 ± 0.0105; RBF-linear_trend: closed 3.1573, MC 3.1572 ± 0.0133; AR_positive_OU-RBF: closed 2.1474, MC 2.1495 ± 0.0066; local_periodic-RBF: closed 1.7143, MC 1.7027 ± 0.0124; AR_positive_OU-local_periodic: closed 0.8799, MC 0.8846 ± 0.0059; AR_positive_OU-linear_trend: closed 1.1846, MC 1.1836 ± 0.0056.

**Verdict.** No counterexample: across 384 instances no bound is violated beyond MC error once the flagged cases are re-tested; the seed lower/upper bounds and the Chernoff bounds have large positive slack everywhere; the tightened lower bounds and the regression upper bound are frequently within a few percent of the truth (then slack in SE units is small by construction); in the `unident` family the lower bounds (and here also the generalised-Chernoff and regression upper bounds) are exact, as the theory predicts. The regression upper bound carries a floating-point error of order $10^{-6}$ absolute when its Gram matrix has condition number $\sim10^{10}$ (seen as a 2e-6 excess at instance 36, where ID = 2.3e-5); it is always re-verified by MC of the explicit predictor.
