---

## 5. Proposition P2: gate/expert decomposition, and what the excess cross-entropy controls

**Setting.** Any measurable gate $q:\mathbb R^L\to\Delta_K$ and experts $\hat h_k$ with $E\|\hat h_k(X)\|^2<\infty$;
student $g=\sum_kq_k\hat h_k$; expert errors $e_k=\hat h_k-h_k$; $\mathrm{TV}=\frac12\sum_k|q_k-w_k|$,
$\chi^2(q\|w)=\sum_k(q_k-w_k)^2/w_k$, $V(x)=\sum_kw_k\|h_k-m\|^2$, $D(x)=\max_{k,j}\|h_k(x)-h_j(x)\|^2$ (squared diameter),
$\hat D$ the same for $\hat h$, and $\mathrm{dCE}=E\,\mathrm{KL}(w(X)\|q(X))=\mathrm{CE}(q)-H(Z\mid X)$.

### 5.1 Statement and proof [proof]

**Proposition P2.**
1. $g-m=E_1+E_2$ with $E_1=\sum_kq_ke_k$, $E_2=\sum_k(q_k-w_k)(h_k-m)$; and also $g-m=E_1'+E_2'$ with
   $E_1'=\sum_kw_ke_k$ (independent of the gate), $E_2'=\sum_k(q_k-w_k)\hat h_k$.
2. Pointwise: $\|E_2\|^2\le\chi^2(q\|w)\,V$; $\|E_2\|\le\mathrm{TV}\sqrt{D}\le2\,\mathrm{TV}\max_k\|h_k-m\|$; $\|E_2'\|\le\mathrm{TV}\sqrt{\hat D}$;
   and $\mathrm{TV}^2\le\min(1,\mathrm{KL}(w\|q)/2)$.
3. $E\|E_1\|^2\le\sum_k\pi_kE_{p_k}\|e_k\|^2+E\sum_k(q_k-w_k)\|e_k\|^2$ and $E\|E_1'\|^2\le\sum_k\pi_kE_{p_k}\|e_k\|^2$
   (closed form for affine experts: $e_k=c_k+D_kx$ gives $\|c_k+D_k\mu_k\|^2+\operatorname{tr}D_kC_kD_k^\top$).
4. $R(g)-R_{\rm Bayes}=\frac1ME\|g-m\|^2$ and $\sqrt{E\|g-m\|^2}\le\sqrt{E\|E_1\|^2}+\sqrt{E\|E_2\|^2}$ (same for the primed pair).

*Proof.* (1) Expand and use $\sum_k(q_k-w_k)=0$ and $\sum_kw_kh_k=m$. (2) Cauchy–Schwarz on
$\sum_k\frac{|q_k-w_k|}{\sqrt{w_k}}\cdot\sqrt{w_k}\|h_k-m\|$ ($w_k>0$ everywhere for Gaussian components). For the TV form write
$\delta=q-w=\delta^+-\delta^-$ with $\sum\delta^+=\sum\delta^-=\mathrm{TV}$; then $E_2=\sum_k\delta_kh_k=\mathrm{TV}(\bar u-\bar v)$ with $\bar u,\bar v$
convex combinations of $\{h_k\}$, and the diameter of a convex hull equals that of the point set; $\sqrt D\le2\max_k\|h_k-m\|$
by the triangle inequality. Pinsker and $\mathrm{TV}\le1$. (3) Convexity of $\|\cdot\|^2$ ($q$, $w$ are probability vectors) and
$E[w_k(X)f(X)]=\pi_kE_{p_k}f$ for $f\ge0$. (4) Orthogonality $E\langle Y-m,m-g\rangle=0$ and Minkowski in $L^2$. $\square$

**Trained prototype student [numeric: $2\times10^5$ fresh histories, rng 777; per step; SE in brackets].**
$E\|g-m\|^2/M=0.004139\,(0.000034)$; (I) $E_1$: $0.002481$, $E_2$: $0.001690$; (II) $E_1'$: $0.002478$, $E_2'$: $0.001702$.
Expert term: closed form $\sum_k\pi_kE_k\|e_k\|^2/M=0.002998$ (1.2× $E_1'$). Gate-term bounds and their looseness:

| bound on the gate term | value | / actual |
|---|---|---|
| $E\min(\chi^2V,\,4\mathrm{TV}^2\max\|h_k-m\|^2)$ (seed) | 0.002259 | 1.34 |
| $E\,\mathrm{TV}^2D$ (new, diameter form) | 0.009342 | 5.5 |
| $E\,4\mathrm{TV}^2\max_k\|h_k-m\|^2$ (seed) | 0.026813 | 15.9 |
| $E\,\tfrac12\mathrm{KL}\,\hat D$ (II, learned experts; trainable, see 5.4) | 0.015626 | 9.2 |
| dCE only: Theorem A (CVaR) | 0.1274 | 75 |
| dCE only: Hölder (seed) | 0.504 | 298 |

No pointwise violation of any inequality in 2 occurred on the $2\times10^5$ histories (`out/p2_gate.json`).

### 5.2 Does a small dCE control the gate term? Theorem A (CVaR) [proof]

**Theorem A.** For any gate, with $\varepsilon=\min(1,\mathrm{dCE}/2)$,
$$E\|E_2\|^2\ \le\ \int_0^\infty\min\big(\varepsilon,\,P(D(X)>t)\big)\,dt\ =\ \int_0^{\varepsilon}Q_D(1-s)\,ds\ =\ \varepsilon\cdot\mathrm{CVaR}_\varepsilon(D),$$
where $Q_D$ is the quantile function of $D(X)$ and $\mathrm{CVaR}_\varepsilon$ the mean of its upper $\varepsilon$-tail. The same holds for
$E_2'$ with $\hat D$. The layer-cake step is the best possible bound on $E[uD]$ given only $Eu\le\varepsilon$ and the law of
$D$ (equality for $u=1$ on the top-$\varepsilon$ set of $D$); the preceding Pinsker/diameter step is never exactly tight, but
family C2 below attains the bound up to a factor 2–3, so the *rate* is sharp.
*Proof.* By 5.1(2), $\|E_2\|^2\le uD$ with $u=\min(1,\mathrm{KL}/2)\in[0,1]$ and $Eu\le\min(1,E\,\mathrm{KL}/2)=\varepsilon$ (concavity).
Layer cake: $E[uD]=\int_0^\infty E[u\,1\{D>t\}]dt$ and $E[u1\{D>t\}]\le\min(Eu,P(D>t))$. The last identity is the quantile
representation $\int_0^\infty\min(\varepsilon,S(t))dt=\int_0^\varepsilon S^{-1}(s)ds$. $\square$

**Corollary (Gaussian mixtures, affine experts).** If $P(D>t)\le ce^{-t/\beta}$ then
$E\|E_2\|^2\le\frac{\mathrm{dCE}}2\,\beta\big(1+\log\frac{2c}{\mathrm{dCE}}\big)$ for $\mathrm{dCE}\le2c$
($\int_0^{t_0}\varepsilon\,dt+\int_{t_0}^\infty ce^{-t/\beta}dt$ with $t_0=\beta\log(c/\varepsilon)$). Under (G) with affine experts, $D(X)\le\sum_{k<j}\|\Delta A_{kj}X+\Delta b_{kj}\|^2$
and each summand under each component is a Gaussian quadratic form, so explicit $(c,\beta)$ exist (e.g. via
$E e^{\|\xi\|^2/4}=2^{M/2}$: $\beta=8\max_{k<j,l}\lambda_{\max}(\Delta A_{kj}C_l\Delta A_{kj}^\top)$ up to the pair-count factor in $c$).
**So dCE $\to0$ does force the gate term to 0, but only at rate $\mathrm{dCE}\log(1/\mathrm{dCE})$ and with a constant set by the
tail scale of the expert disagreement — not proportionally.** On the trained student this bound is 75× loose because the
student's KL is not concentrated where $D$ is large.

### 5.3 Counterexample families [proof + numeric]

**C1 — large dCE, zero gate term (predictive equivalence).** If $h_k\equiv h_j$ for all $k,j$, then $E_2\equiv0$ for every gate
while dCE is unbounded. Concrete instance: two pure AR(1) mechanisms with $\phi=0.8$ and variances 1 and 4 ($L=16$, $M=8$):
$A_1=A_2=(\phi^h e_L^\top)_h$ exactly (max difference 0.0). On $10^5$ histories (rng 11): uniform gate $\mathrm{dCE}=0.618$,
swapped posterior $\mathrm{dCE}=9.04$, one-hot-wrong gate $\mathrm{dCE}=26.8$; gate term $\le2\times10^{-61}$ (floating-point zero) in
all cases. A CE-trained gate spends capacity separating mechanisms whose forecasts coincide (R05).

**C2 — dCE $\to0$ while gate/dCE $\to\infty$ (the log factor is necessary).** For any instance with unbounded $D$, put
$q_t=w$ off $T_t=\{D>t\}$ and $q_t=(1-\lambda)w+\lambda e_{j^*(x)}$ on $T_t$, $j^*=\arg\max_k\|h_k-m\|$. Then $\mathrm{KL}\le\log\frac1{1-\lambda}$ and
$\|E_2\|^2=\lambda^2\max_k\|h_k-m\|^2\ge\lambda^2D/4$ on $T_t$, so $\mathrm{dCE}_t\le\log\frac1{1-\lambda}P(T_t)\to0$ while
$\frac{M\cdot\text{gate}_t}{\mathrm{dCE}_t}\ge\frac{\lambda^2t}{4\log(1/(1-\lambda))}\to\infty$; with a matching lower tail $P(D>t)\ge c'e^{-t/\beta'}$
(true for nondegenerate Gaussian quadratic forms) gate$_t\gtrsim\mathrm{dCE}_t\log(1/\mathrm{dCE}_t)$, so Theorem A's rate is attained.
Prototype bank, true experts, $\lambda=\frac12$, $6\times10^5$ histories (rng 2024; KL in closed form):

| tail fraction | $t$ | dCE | gate (per step) | $M\cdot$gate/dCE | $\log(1/\mathrm{dCE})$ | Theorem A bound |
|---|---|---|---|---|---|---|
| 0.5 | 9.0 | 0.344 | 0.307 | 7.2 | 1.07 | 0.909 |
| 0.1 | 33.2 | 0.0692 | 0.132 | 15.2 | 2.67 | 0.321 |
| 0.01 | 78.3 | 0.00693 | 0.0252 | 29.1 | 4.97 | 0.0562 |
| 0.001 | 135.8 | 0.000693 | 0.00395 | 45.6 | 7.27 | 0.00832 |
| 0.0005 | 155.3 | 0.000347 | 0.00218 | 50.3 | 7.97 | 0.00459 |

The ratio grows like $\approx6\log(1/\mathrm{dCE})$ and Theorem A holds within a factor 2–3 throughout (rate-sharp).
**C2' (reverse).** The same perturbation placed on the *lowest*-disagreement 10% of histories gives $\mathrm{dCE}=0.064$ but gate
$=0.0023$, versus $\mathrm{dCE}=0.069$, gate $=0.132$ for the top 10%: equal dCE, 58× different gate terms.

**Local analysis inside the student's own gate class [numeric].** At the exact Bayes gate (which the quadratic-softmax class
contains), $\mathrm{dCE}\approx\frac12\delta^\top F_{\rm CE}\delta$ and $M\cdot\text{gate}\approx\delta^\top F_{\rm pr}\delta$ with
$F_{\rm CE}=E[\Omega\otimes\phi\phi^\top]$, $F_{\rm pr}=E[\Omega HH^\top\Omega\otimes\phi\phi^\top]$, $\Omega=\operatorname{diag}w-ww^\top$,
$H=[h_k-m]_k$ (918 gauge-fixed parameters). The ratio $M\cdot$gate/dCE ranges over $2[\lambda_{\min},\lambda_{\max}]$ of the pencil
$(F_{\rm pr},F_{\rm CE})$: $[0.115,\,7.1]$ and $[0.115,\,5.2]$ on two independent MC samples of $6\times10^4$ (the top eigenvalue is
noise-sensitive), median 0.47. The quadratic model reproduces the trained student (predicted dCE 0.0200 vs measured 0.0196;
predicted $M\cdot$gate 0.0140 vs 0.0135). **So within this parametric class, near the Bayes gate, dCE does control the gate
term proportionally** (factor $\lesssim$ 5–7 per sample, i.e. gate per step $\lesssim0.9\,$dCE), with a 50× spread across
directions; C1/C2 need predictively equivalent mechanisms or gates able to place errors in the tails (high-capacity gates,
large deviations). (`p2_local_ratio.py`.)

### 5.4 Which gate-training objective is right for forecasting? [proof + numeric]

*Population level [proof].* With experts fixed, $R(g)-R_{\rm Bayes}=\frac1ME\|g-m\|^2$, and
$E\|g-Y\|^2$, $E\|g-h_Z(X)\|^2$, $E\|g-m(X)\|^2$ differ from $E\|g-m\|^2$ only by constants ($E[Y\mid X]=E[h_Z(X)\mid X]=m(X)$), so all
three are exactly forecast-aligned, with the same minimiser over any gate class. ID cross-entropy targets $w$ instead and,
by 5.2–5.3, controls the gate term only up to a tail factor (globally) or a direction-dependent factor (locally). The
disagreement-weighted CE $E[\hat D(X)(-\log q_Z(X))]$ has excess $E[\hat D\,\mathrm{KL}]\ge2E\|E_2'\|^2$ (no log factor).

*Finite sample [numeric].* Same 24k ID-labelled training histories as the prototype, learned prototype experts held fixed,
L-BFGS with analytic gradients (FD errors $\le4\times10^{-11}$), paired evaluation on the same $2\times10^5$ test histories:

| gate objective | excess $E\|g-m\|^2/M$ | gate term (II) | dCE | paired $\Delta$ vs ID-CE |
|---|---|---|---|---|
| ID cross-entropy (prototype; reproduced exactly) | 0.004139 (0.000034) | 0.001702 | 0.0196 | – |
| $\hat D$-weighted CE (effective sample 44%) | 0.005099 | 0.002654 | 0.0350 | +0.00096 (0.00003) |
| MSE vs $Y$, zero init | 0.02501 | 0.02289 | 0.931 | +0.0209 (0.0002) |
| MSE vs $Y$, CE init | 0.02096 | 0.01866 | 0.645 | +0.0168 (0.0002) |
| MSE vs $h_Z(X)$ (both inits within $2\times10^{-5}$) | 0.00709 | 0.00506 | 0.076 | +0.00295 (0.00006) |
| **MSE vs closed-form $m(X)$ (Bayes distillation; both inits agree)** | **0.002488 (0.000010)** | **0.000536** | 0.0104 | **−0.00165 (0.00003)** |

MSE on $Y$ overfits the within-mechanism noise (training MSE 0.5973/step, *below* $R_{\rm Bayes}=0.6087$): the per-sample
label noise $\operatorname{tr}S_Z\approx4.7$ swamps a gate signal of order $10^{-2}$. The target $h_Z(X)$ removes that noise but keeps
the identification noise $E\|h_Z-m\|^2\approx0.16$/sample, which is still worse than ID-CE. Regressing on the closed-form
$m(X)$ removes all label noise and cuts the student's excess risk by 40% (the gate term by 3.2×); the remaining 0.00249 is
essentially the gate-independent expert term $E\|E_1'\|^2/M=0.00248$, so experts are now the bottleneck.
**Replication** (`p2_objectives_replicate.py`): two fresh training sets (SeedSequence 20261205, 20261206), OLS experts
re-fitted on each, common fresh test set (rng 4242, $2\times10^5$): ID-CE excess 0.004200 / 0.004175 vs distilled 0.002510 /
0.002650; paired $\Delta=-0.00169\pm0.00003$ and $-0.00152\pm0.00003$. Together with the main run: three training sets,
$\Delta\in[-0.00169,-0.00152]$, each $>50$ SE. (`p2_gate.py`, `p2_objectives_denoised.py`, `out/p2_*.json`.)

**Conclusion (R04/R03/R05).** For forecasting, the right gate objective is the forecast excess risk itself, i.e. a squared
error whose target has conditional mean $m(X)$, and in a closed-form prior the best such target is $m(X)$ itself
(distillation). It needs no per-sample IDs (only the known prior). ID-CE is a good finite-sample surrogate, much better than
MSE on noisy $Y$ at $n=24$k, but it is mis-aligned in exactly the ways C1/C2 show. The theoretically aligned $\hat D$-weighted CE
did *not* help here (negative result). Caveats: gate-only (experts fixed), one prior, $n=24$k; distilling the experts as well, and other banks, are untested.
