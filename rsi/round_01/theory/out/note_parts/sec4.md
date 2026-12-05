---

## 4. Tightening P1

Reference values for the prototype bank (K=7, L=16, M=8, uniform $\pi$), all **[numeric]**:
$R_{\rm oracle}=0.5883205$ (exact), $R_{\rm lin}=0.7739203$ (exact), and from the IS representation (2.1) with
$4\times10^5$ draws per pair (seed 31415): $\mathrm{ID}=0.020408\pm0.000016$, i.e. $R_{\rm Bayes}=0.608729\pm0.000016$;
plain MC over $10^6$ histories (seed 27182): $R_{\rm Bayes}=0.608727\pm0.000045$; the seed's $0.60848\pm0.00041$ agrees.
(`p1_prototype_tighten.py`, `out/p1_prototype_tighten.json`.)

### 4.1 Chernoff-$\alpha$ upper bound (per-pair $\alpha$) [proof]

For $\alpha\in(0,1)$ and $c_\alpha=\alpha^\alpha(1-\alpha)^{1-\alpha}$,
$$T_{kj}\le c_\alpha\,\pi_k^{\alpha}\pi_j^{1-\alpha}\int p_k^{\alpha}p_j^{1-\alpha}g_{kj}\,dx
= c_\alpha\,\pi_k^{\alpha}\pi_j^{1-\alpha}\,\mathrm{CC}_\alpha\big[\operatorname{tr}(\Delta A\Sigma_\alpha\Delta A^\top)+\|\Delta A\mu_\alpha+\Delta b\|^2\big],$$
$\Sigma_\alpha=(\alpha P_k+(1-\alpha)P_j)^{-1}$, $\mu_\alpha=\Sigma_\alpha(\alpha P_k\mu_k+(1-\alpha)P_j\mu_j)$,
$-\log\mathrm{CC}_\alpha=\frac{\alpha(1-\alpha)}2\Delta\mu^\top[(1-\alpha)C_k+\alpha C_j]^{-1}\Delta\mu+\frac12\log\frac{|(1-\alpha)C_k+\alpha C_j|}{|C_k|^{1-\alpha}|C_j|^{\alpha}}$.
*Proof.* $p\ge a_k+a_j$, and with $t=a/b$: $\frac{ab}{a+b}\big/(a^\alpha b^{1-\alpha})=\frac{t^{1-\alpha}}{1+t}$, maximised at
$t^*=\frac{1-\alpha}{\alpha}$ with value $c_\alpha$. The integral is Lemma 0 with exponent $\alpha(\log p_k)+(1-\alpha)(\log p_j)$; the
Mahalanobis term is the weighted parallel-sum identity $P_k(\alpha P_k+(1-\alpha)P_j)^{-1}P_j=((1-\alpha)C_k+\alpha C_j)^{-1}$. $\alpha=\frac12$ is (b). $\square$
The optimal $\alpha$ is found per pair by a 49-point grid plus bounded Brent refinement (any $\alpha$ gives a valid bound).

**Prototype:** upper bound $0.63198\to0.62984$; ID-upper/ID $=2.14\to2.03$. Optimal $\alpha\in[0.35,0.68]$; gains only where
the two mechanisms have very different "volumes" (e.g. periodic–RBF $1.345\to1.074$, white–RBF $0.649\to0.548$, $\times10^{-3}$).
**This is a small improvement, and Section 4.3 explains why it cannot be large.**

### 4.2 Generalised (multi-component) Chernoff upper bound [proof]

For any $\theta$ in the simplex $\Delta_K$, with $e=1_k+1_j-\theta$ (so $\sum_le_l=1$),
$$T_{kj}\le\Big(\prod_{l:\theta_l>0}\theta_l^{\theta_l}\Big)\prod_l\pi_l^{e_l}\int\prod_lp_l^{e_l}\,g_{kj}\,dx ,$$
closed form by Lemma 0 when $\sum_le_lP_l\succ0$ (otherwise the right side is $+\infty$, still true).
*Proof.* Weighted AM–GM over the support $S$ of $\theta$: $p\ge\sum_{l\in S}a_l=\sum_{l\in S}\theta_l\frac{a_l}{\theta_l}\ge\prod_{l\in S}(a_l/\theta_l)^{\theta_l}$,
so $\frac{a_ka_j}{p}\le\prod_{l\in S}\theta_l^{\theta_l}\,a_k^{1-\theta_k}a_j^{1-\theta_j}\prod_{l\ne k,j}a_l^{-\theta_l}$. $\square$
Equivalently $\frac{a_ka_j}{p}=\prod_la_l^{e_l}\cdot\prod_lw_l^{\theta_l}$ and $\prod_lw_l^{\theta_l}\le\prod_l\theta_l^{\theta_l}$; the bound is tight where
$w(x)=\theta$. $\theta=(1-\alpha)1_k+\alpha1_j$ is 4.1. The other components enter with **negative** exponents, which removes
the "dropping other components" slack of (b). $\theta$ is optimised by L-BFGS on a softmax parametrisation with an analytic
gradient (finite-difference check error $\le1.3\times10^{-9}$), started from the optimal two-component $\alpha$.

**Prototype:** $0.62529$ (ID ratio 1.81). Large gains where a third mechanism dominates the overlap region,
e.g. white–RBF $0.649\to0.086$ (truth $0.048$), white–linear_trend $0.272\to0.027$ (truth $0.012$).

### 4.3 Optimality of the generalised Chernoff bound among exponential majorants (negative result) [proof]

Let $\ell(x)=(\log a_1(x),\dots,\log a_K(x))$ and $F(\ell)=\exp(\ell_k+\ell_j-\operatorname{lse}(\ell))=a_ka_j/p$.
Consider **any** majorant $\sum_rc_r\exp(e_r^\top\ell)$ with $c_r\ge0$, exponents $e_r$ in a compact convex set $\mathcal E$ on which
$W(e)=\int\exp(e^\top\ell(x))g_{kj}(x)dx<\infty$, valid for all $\ell\in\mathbb R^K$ (a bound that uses only the log-likelihood
coordinates). Then
$$\sum_rc_rW(e_r)\ \ge\ \min_{e\in\mathcal E,\ \theta:=1_k+1_j-e\in\Delta_K}\ \prod_l\theta_l^{\theta_l}\,W(e),$$
i.e. **no positive combination of exponential majorants beats the single optimal generalised-Chernoff term.**
*Proof.* For any $\ell^*$: $\sum_rc_rW(e_r)=\sum_rc_re^{e_r^\top\ell^*}\cdot W(e_r)e^{-e_r^\top\ell^*}\ge F(\ell^*)\min_{e\in\mathcal E}W(e)e^{-e^\top\ell^*}$.
Take $\sup_{\ell^*}$. The function $\Psi(e,\ell)=\log W(e)-e^\top\ell+\log F(\ell)$ is convex and lower semicontinuous in $e$
($\log W$ is a log-Laplace transform: convex by Hölder, l.s.c. by Fatou), and concave and continuous in $\ell$
($\log F=\ell_k+\ell_j-\operatorname{lse}(\ell)$); $\mathcal E$ is compact convex, so the minimum over $e$ is attained and Sion's minimax
theorem gives $\sup_\ell\min_e\Psi=\min_e\sup_\ell\Psi$. Finally
$\sup_\ell[(1_k+1_j-e)^\top\ell-\operatorname{lse}(\ell)]=\operatorname{lse}^*(\theta)=\sum_l\theta_l\log\theta_l$ if $\theta\in\Delta_K$ and $+\infty$ otherwise. $\square$
The same argument restricted to the two log-ratio coordinate $s=\log(a_k/a_j)$ shows that per-pair Chernoff-$\alpha$ is optimal
among positive combinations $\sum_rc_re^{\alpha_rs}$ majorising the two-component posterior.

**Numerical confirmation [numeric].** A linear program over 41 exponents $\alpha_r\in[0,1]$ (and over the segment through the
generalised-Chernoff optimum), with a rigorous validity certificate (majorant at grid point $s_i$ $\ge$ target at $s_{i+1}$,
monotone tails; `p1_lib.majorant_lp`), returns $0.62552$, i.e. the single-term value plus $0.6\%$ (the certificate's grid
inflation is at most $e^{0.01}-1\approx1\%$); the LP
optimum has 2 active exponents bracketing the optimal $\alpha$. **Consequence:** upper bounds of the "pointwise majorant in
log-likelihood coordinates" type saturate at ID ratio $\approx1.8$ on the prototype. Closing the gap needs a different idea.

### 4.4 Predictor-based upper bounds: a convergent closed-form hierarchy [proof]

For every measurable $f$ with $E\|f(X)\|^2<\infty$, $R(f)=R_{\rm Bayes}+\frac1ME\|f-m\|^2\ge R_{\rm Bayes}$. Take
$f(x)=\sum_{r=1}^R\psi_r(x)(B_rx+d_r)=\Theta\Phi(x)$ with Gaussian functions $\psi_r(x)=e^{-\frac12x^\top\Lambda_rx+\eta_r^\top x}$,
$\Lambda_r\succeq0$, $\Phi=(\psi_r\cdot(1,x^\top))_r$. Then, by Lemma 0,
$$G=E[\Phi\Phi^\top]=\sum_l\pi_lE_{p_l}[\Phi\Phi^\top],\quad \mathcal C=E[\Phi Y^\top]=\sum_l\pi_lE_{p_l}[\Phi\,h_l^\top],\quad
E\|Y\|^2=\sum_l\pi_l[\operatorname{tr}S_l+\operatorname{tr}A_lC_lA_l^\top+\|A_l\mu_l+b_l\|^2]$$
are closed form, and $\min_\Theta R(\Theta\Phi)=\frac1M[E\|Y\|^2-\operatorname{tr}(\mathcal C^\top G^+\mathcal C)]$, the population
least-squares projection of $m$ onto $\operatorname{span}\Phi$ in $L^2(P_X)$. With $\psi\equiv1$ this is exactly $R_{\rm lin}$
(reproduced to $4\times10^{-16}$). If the dictionary grows so that $\operatorname{span}\{\psi_r\cdot(1,x)\}$ becomes dense in
$L^2(P_X;\mathbb R^M)$ (Gaussian functions are dense), the bound converges to $R_{\rm Bayes}$. **Numerical rigour:** the reported
number is the exact risk $R(\hat\Theta\Phi)$ of the explicit predictor returned by a truncated-eigenvalue solve (any $\hat\Theta$
gives a valid bound), and every value is re-checked by Monte Carlo of that same predictor. Floating-point error in the
closed-form risk is of order $10^{-6}$ absolute when the Gram matrix has condition number $\sim10^{10}$ (Section 3); on the
prototype the closed-form excess and the paired MC excess agree to $4\times10^{-6}$ (0.15 SE), far below the slack.

**Prototype** (dictionaries: tempered likelihoods $\psi=p_k^\tau$, $\tau\in\{0.02,0.05,0.1,0.2,0.4,0.8\}$, plus pair overlaps
$(p_kp_j)^{\tau/2}$):

| features | closed-form $R(f)$ | MC excess $E\|f-m\|^2/M$ (3e5, seed 2026) | closed-form $R(f)-R_{\rm Bayes}^{\rm IS}$ | ID ratio |
|---|---|---|---|---|
| 43 (affine + 6 tempered × 7) | 0.62179 | 0.013064 ± 0.000067 | 0.013056 | 1.64 |
| 85 (+ 2 pair levels × 21) | 0.61454 | 0.005822 ± 0.000032 | 0.005806 | 1.28 |
| 127 (+ 4 pair levels × 21) | **0.61328** | 0.004547 ± 0.000028 | 0.004551 | **1.22** |

### 4.5 Lower bounds as projections: Gaussian-weighted Cauchy–Schwarz and a convergent dictionary [proof]

Let $\mu_{kj}(dx)=p(x)g_{kj}(x)dx$ and $\varphi_{kj}=\sqrt{w_kw_j}$. Then $T_{kj}=\|\varphi_{kj}\|^2_{L^2(\mu_{kj})}$, and for any
functions $h_1,\dots,h_R$ with $b_r=\int h_r\sqrt{a_ka_j}\,g_{kj}=\langle h_r,\varphi_{kj}\rangle$ and $G_{rs}=\int h_rh_s\,p\,g_{kj}=\langle h_r,h_s\rangle$ finite,
$$T_{kj}\ \ge\ b^\top G^{+}b=\|\Pi_{\operatorname{span}h}\varphi_{kj}\|^2 .$$
*Proof.* For $h=\sum_rc_rh_r$, Cauchy–Schwarz as in (c) with the factorisation $h\sqrt{a_ka_j}g=\sqrt{a_ka_jg/p}\cdot h\sqrt{pg}$ gives
$(b^\top c)^2\le T_{kj}\,c^\top Gc$; maximise the Rayleigh quotient over $c$. $\square$
$h\equiv1$ is the seed bound (c); equality holds iff $\varphi_{kj}\in\operatorname{span}h$ $\mu$-a.e. (e.g. $w$ constant, the
unidentifiable case), and the hierarchy converges to $T_{kj}$ for dictionaries dense in $L^2(\mu_{kj})$.
With Gaussian $h_r(x)=e^{-\frac12x^\top\Lambda_rx+\eta_r^\top x}$ every $b_r,G_{rs}$ is closed form (Lemma 0) provided
$\Lambda_r+\Lambda_s+P_l\succ0$ for all $l$ (finiteness of $b_r$ is then automatic).
*Single optimised Gaussian:* $\log(b^2/G)$ is maximised over all $(\Lambda,\eta)$ ($L(L+1)/2+L$ parameters) by L-BFGS with an
analytic gradient (FD check error $\le2\times10^{-9}$), starting from $h\equiv1$.
*Dictionary:* $h^*$, $h^*e^{\alpha s}$ ($\alpha=\pm0.1,\pm0.25$; $s=\log(a_k/a_j)$ keeps $h$ Gaussian), $h^*p_l^{0.1}$ ($l=1..K$),
$(h^*)^{0.5},(h^*)^{1.5}$; candidates with a non-integrable Gram entry are skipped; coefficients from a truncated
pseudo-inverse; the reported value is $(b^\top c)^2/(c^\top Gc)$ for that explicit $c$, deflated by a rounding allowance
($10^{-11}$ relative per entry times the explicit cancellation factor).

**Prototype:** lower bound $0.58978$ (ID ratio 0.071) $\to$ single Gaussian $0.60021$ (0.58) $\to$ dictionary $0.60373$ (0.75).

### 4.6 Prototype summary

| bound | value | ID-bound / ID | slack (IS SE units) |
|---|---|---|---|
| seed lower (h=1) | 0.589778 | 0.071 | 1198 |
| Gaussian-weighted C–S | 0.600211 | 0.583 | 538 |
| dictionary projection | **0.603728** | **0.755** | 316 |
| $R_{\rm Bayes}$ (IS) | **0.608729 ± 0.000016** | 1 | – |
| regression, 127 features | **0.613280** | **1.223** | 288 |
| regression, 85 features | 0.614535 | 1.284 | 367 |
| generalised Chernoff | 0.625292 | 1.812 | 1047 |
| LP over exponential majorants | 0.625519 | 1.823 | 1061 |
| per-pair Chernoff-$\alpha$ | 0.629839 | 2.034 | 1334 |
| seed upper (Bhattacharyya) | 0.631983 | 2.139 | 1470 |
| $R_{\rm lin}$ | 0.773920 | – | – |

The sandwich width shrinks from $0.04220$ to $0.00955$ (4.4×). Per pair ($\times10^{-3}$, per step; truth by IS):

| pair | truth | seed lo | GCS lo | dict lo | seed up | Chernoff | gen. Chernoff |
|---|---|---|---|---|---|---|---|
| periodic–local_periodic | 4.676 | 0.286 | 3.736 | 4.320 | 6.446 | 6.436 | 6.436 |
| RBF–linear_trend | 3.736 | 0.267 | 2.360 | 3.157 | 7.799 | 7.578 | 7.578 |
| AR+–RBF | 2.669 | 0.394 | 1.561 | 2.147 | 3.754 | 3.751 | 3.751 |
| local_periodic–RBF | 2.465 | 0.100 | 1.361 | 1.714 | 5.748 | 5.482 | 4.844 |
| AR+–local_periodic | 1.592 | 0.071 | 0.683 | 0.880 | 4.389 | 4.106 | 3.627 |
| AR+–linear_trend | 1.578 | 0.126 | 0.825 | 1.185 | 3.822 | 3.774 | 2.988 |
| white–AR− | 1.058 | 0.103 | 0.406 | 0.601 | 2.087 | 1.987 | 1.987 |
| white–AR+ | 1.007 | 0.076 | 0.189 | 0.418 | 2.087 | 1.987 | 1.986 |

**Anatomy of the upper-bound slack [numeric].** With the IS representation (2.1) we also estimated the two-component
quantity $\sum_{k<j}\int\frac{a_ka_j}{a_k+a_j}g_{kj}/M=0.025465\pm0.000018$. Hence of the seed's factor 2.14: dropping the
other components accounts for $\times1.25$ and the AM–GM step for $\times1.71$. Chernoff-$\alpha$ only attacks the second
and, by 4.3, cannot do much better than $\times1.63$ there; the generalised Chernoff bound attacks the first. The
regression hierarchy has no such ceiling.
