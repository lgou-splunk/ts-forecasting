# Theory consolidation (RSI round 1, item I3): P1 sandwich and tightenings, P2 gate/expert theory, R02 transfer

Author: round-1 theory implementer. Directory: `rsi/round_01/theory/`. Every claim below is tagged
**[proof]**, **[symbolic]** (sympy), **[numeric: n, seed, SE]** or **[static]**. Numerical agreement is never used
as a substitute for a proof; it is used to falsify statements and to catch implementation errors.

> 中文摘要：P1 夹逼界给出完整证明（含非零均值闭式、附录 A.4 的符号化归约），并在 384 个随机实例上做证伪测试（无反例）。
> 上界的 Chernoff-α 收紧只带来小改进；我们证明了“多分量广义 Chernoff 界在所有指数型逐点上界中最优”（minimax 定理），
> 因此进一步收紧必须换思路：用“任意闭式可积预测器的风险”做上界（可收敛层级），用“√(w_k w_j) 在 L²(p·g) 中的投影”做下界（可收敛层级）。
> 原型上夹逼从 [0.58978, 0.63198] 收紧到 [0.60373, 0.61328]（真值 0.60873±0.00002）。
> P2：给出证明；ΔCE 只能以 ΔCE·log(1/ΔCE) 的速率控制门控项（CVaR 定理），且对数因子不可去（反例族实现该速率）；
> 专家重合时 ΔCE 可任意大而门控项为 0；但在学生自身的二次门控类内、Bayes 门控附近，ΔCE 局部按比例控制门控项（系数 ≲5–7）。
> 训练目标：总体上 MSE 精确对齐，但有限样本下 Y 噪声使其远差于 ID-CE（过拟合到低于 Bayes 风险）；对闭式 Bayes 均值 m(X)
> 回归（蒸馏）在 3 个训练集上都比 ID-CE 降低约 40% 的超额风险（配对 Δ≈−0.0016±0.00003）；按专家分歧加权的 CE 反而更差（第 5.4 节）。
> R02：Hölder–Rényi 迁移不等式、学生/先验误差分解、混合先验 Rényi 散度的闭式上界与有限性判据；在 AR(0.5) 与周期 12 正弦
> 两个错配 Q 上界成立但松 19×/154×，且先验错配项分别是学生迁移项的 5×/92×（应改先验而非学生）。

---

## 0. Headline results (details and status table in Section 8)

1. **P1 proved** (finite $K$, SPD history covariances, arbitrary means and $\pi$): identity, Bhattacharyya upper bound,
   Cauchy–Schwarz lower bound, closed forms with nonzero means, and the exact reduction to Appendix A.4 (sympy).
   **No counterexample** in 384 random instances, including condition numbers up to $10^8$, unidentifiable and
   coinciding-expert families (Section 3).
2. **Prototype sandwich** $[0.58978,\,0.63198]\to[0.60373,\,0.61328]$ around $R_{\rm Bayes}=0.608729\pm0.000016$ (width 4.4×
   smaller). The requested Chernoff-$\alpha$ step alone gives only $0.62984$; the generalised (multi-component) Chernoff bound
   gives $0.62529$, and **we prove that no positive combination of exponential majorants can do better** (minimax). The large
   gains come from two convergent closed-form hierarchies: risks of explicit Gaussian-feature predictors (upper) and
   $L^2(p\,g)$-projections of $\sqrt{w_kw_j}$ onto Gaussian dictionaries, i.e. Gaussian-weighted Cauchy–Schwarz (lower).
3. **P2** proved in two forms. A small dCE controls the gate term only like $\varepsilon\,\mathrm{CVaR}_\varepsilon(D)\approx
   \mathrm{dCE}\log(1/\mathrm{dCE})$ (sharp: an explicit family attains the log factor), and not at all under predictive
   equivalence (gate term 0 with unbounded dCE); locally inside the student's quadratic gate class the conversion factor is
   bounded ($\lesssim5$–$7$ per sample). **Best gate objective found: regression onto the closed-form Bayes mean $m(X)$**,
   about 40% lower student excess than ID cross-entropy on three training sets; MSE on noisy $Y$ and disagreement-weighted CE
   are worse (negative results).
4. **R02**: Hölder–Rényi transfer inequality, student-vs-prior deployment decomposition, closed-form Rényi bound to a
   Gaussian mixture and a finiteness criterion. On AR(0.5) / period-12 sinusoid deployments the bound is valid but 19× / 154×
   loose, and prior mismatch exceeds the student-transfer error by 5× / 92×.

---

## 1. Setting and notation

**Assumption (G).** $K\ge 2$ is finite, $\pi_k>0$, $\sum_k\pi_k=1$. Given $Z=k$, $(X,Y)\in\mathbb R^L\times\mathbb R^M$ is jointly
Gaussian with mean $(\mu_k,\nu_k)$ and covariance $\begin{pmatrix}C_k&B_k^\top\\B_k&V_k\end{pmatrix}$, where $C_k\succ0$.
Nothing else is assumed: means are arbitrary, $\pi$ is arbitrary, $S_k$ may be singular.

Notation. $p_k=\mathcal N(\mu_k,C_k)$, $P_k=C_k^{-1}$, $a_k(x)=\pi_kp_k(x)$, $p=\sum_ka_k$, $w_k=a_k/p$ (posterior),
$h_k(x)=E[Y\mid X=x,Z=k]=A_kx+b_k$ with $A_k=B_kC_k^{-1}$, $b_k=\nu_k-A_k\mu_k$, $S_k=V_k-B_kC_k^{-1}B_k^\top$,
$m(x)=E[Y\mid X=x]=\sum_kw_kh_k$, and for a pair $k\neq j$: $\Delta A=A_k-A_j$, $\Delta b=b_k-b_j$,
$g_{kj}(x)=\|h_k(x)-h_j(x)\|^2=\|\Delta Ax+\Delta b\|^2$.
Risks are per forecast step: $R(f)=\frac1M E\|Y-f(X)\|^2$; $R_{\rm oracle}=\frac1M\sum_k\pi_k\operatorname{tr}S_k$,
$R_{\rm Bayes}=R(m)$, and the **identification cost** is $\mathrm{ID}=R_{\rm Bayes}-R_{\rm oracle}$.

**Lemma 0 (Gaussian-exponent integrals) [proof].** For symmetric $P$, $\eta\in\mathbb R^L$, $c\in\mathbb R$,
$\int e^{-\frac12x^\top Px+\eta^\top x+c}\,dx$ is finite iff $P\succ0$, and then equals
$e^{c+\frac12\eta^\top P^{-1}\eta}(2\pi)^{L/2}|P|^{-1/2}$; the normalised function is $\mathcal N(P^{-1}\eta,P^{-1})$, and for
$U\sim\mathcal N(\mu,\Sigma)$, $E\|\Delta AU+\Delta b\|^2=\operatorname{tr}(\Delta A\Sigma\Delta A^\top)+\|\Delta A\mu+\Delta b\|^2$.
Every product of real powers of the $p_l$ times a Gaussian weight is of this form, which is why all bounds below are
"closed form": each needs only Cholesky factorisations, traces and quadratic forms (implemented once, `p1_lib.gexp_integral`).

---

## 2. Proposition P1 (closed-form Bayes-risk sandwich) and complete proofs

**Proposition P1.** Under (G), for every pair $k<j$ let
$T_{kj}=E[w_k(X)w_j(X)g_{kj}(X)]$, $I_{kj}=\int\sqrt{p_kp_j}\,g_{kj}\,dx$, $G_{kj}=E_{X\sim p}[g_{kj}(X)]$. Then

* **(a) identity** $\displaystyle R_{\rm Bayes}=R_{\rm oracle}+\frac1M\sum_{k<j}T_{kj}$, and $T_{kj}=\int\frac{a_ka_j}{p}g_{kj}\,dx$;
* **(b) upper bound** $\displaystyle T_{kj}\le\tfrac12\sqrt{\pi_k\pi_j}\,I_{kj}$, hence
  $R_{\rm Bayes}\le\min\Big\{R_{\rm lin},\ R_{\rm oracle}+\frac1{2M}\sum_{k<j}\sqrt{\pi_k\pi_j}\,I_{kj}\Big\}$;
* **(c) lower bound** $\displaystyle T_{kj}\ge\frac{\pi_k\pi_j I_{kj}^2}{G_{kj}}$ (with $0/0:=0$), hence
  $R_{\rm Bayes}\ge R_{\rm oracle}+\frac1M\sum_{k<j}\pi_k\pi_jI_{kj}^2/G_{kj}$;
* **(d) closed forms (arbitrary means)** $\sqrt{p_kp_j}=\mathrm{BC}_{kj}\,\mathcal N(x;\mu_{kj},\Sigma_{kj})$ with
  $$\Sigma_{kj}=\big(\tfrac12(P_k+P_j)\big)^{-1},\quad \mu_{kj}=\Sigma_{kj}\tfrac12(P_k\mu_k+P_j\mu_j),\quad
  \mathrm{BC}_{kj}=e^{-D_B},\quad D_B=\tfrac18\Delta\mu^\top\bar C^{-1}\Delta\mu+\tfrac12\log\frac{|\bar C|}{\sqrt{|C_k||C_j|}},$$
  $\bar C=\frac12(C_k+C_j)$, $\Delta\mu=\mu_k-\mu_j$, and
  $$I_{kj}=\mathrm{BC}_{kj}\big[\operatorname{tr}(\Delta A\Sigma_{kj}\Delta A^\top)+\|\Delta A\mu_{kj}+\Delta b\|^2\big],\qquad
  G_{kj}=\sum_l\pi_l\big[\operatorname{tr}(\Delta AC_l\Delta A^\top)+\|\Delta A\mu_l+\Delta b\|^2\big];$$
* **(e) reduction to Appendix A.4** For $K=2$, $\pi=(\frac12,\frac12)$ and the sign-flip AR(1) of Appendix A
  (history $D_n=(X_0,\dots,X_n)$, $L=n+1$, $M=1$, $h_\pm=\pm rx_n$, $q=1-r^2$), the upper bound in (b) equals
  $q+r^2q^{3/2}(1+r^2)^{-(n-1)/2}$, which is exactly the boxed A.4 bound, and the identity (a) is exactly A.3.

**Proof of (a) [proof].** All moments exist (Gaussian mixture; $h_k$ affine). Conditionally on $X=x$,
$P(Z=k\mid x)=w_k(x)$ and $Y\mid(x,Z=k)\sim\mathcal N(h_k(x),S_k)$, so $Y\mid x$ is the mixture
$\sum_kw_k\mathcal N(h_k,S_k)$ with covariance $\sum_kw_kS_k+\sum_kw_k(h_k-m)(h_k-m)^\top$. Since $m$ is the conditional mean,
$E\|Y-f(X)\|^2=E\|Y-m(X)\|^2+E\|m(X)-f(X)\|^2$ for every $f$ with $E\|f(X)\|^2<\infty$ (cross term vanishes by the tower
rule), so $R_{\rm Bayes}=\frac1ME\operatorname{tr}\operatorname{Cov}(Y\mid X)$. Because $\sum_kw_k=1$ and
$\sum_kw_k(h_k-m)=0$,
$\sum_{k,j}w_kw_j\|h_k-h_j\|^2=2\sum_kw_k\|h_k-m\|^2-2\|\sum_kw_k(h_k-m)\|^2=2\sum_kw_k\|h_k-m\|^2$, i.e.
$V(x):=\sum_kw_k\|h_k-m\|^2=\sum_{k<j}w_kw_jg_{kj}$. Finally $E_x[w_k(X)]=\int p\,a_k/p=\pi_k$ gives
$E\sum_kw_k\operatorname{tr}S_k=\sum_k\pi_k\operatorname{tr}S_k$, and $E[w_kw_jg]=\int p\frac{a_k}{p}\frac{a_j}{p}g=\int\frac{a_ka_j}pg$. $\square$

**Proof of (b) [proof].** Pointwise, $p\ge a_k+a_j$ and, for $a,b>0$, $\frac{ab}{a+b}\le\frac12\sqrt{ab}$ (equivalent to
$2\sqrt{ab}\le a+b$). Hence $\frac{a_ka_j}{p}g\le\frac12\sqrt{\pi_k\pi_j}\sqrt{p_kp_j}\,g$; integrate. $R_{\rm Bayes}\le R_{\rm lin}$
because $m$ minimises the risk over all square-integrable predictors, affine ones included. $\square$

*Equivalent form used later.* $\frac{a_ka_j}{p}=\sqrt{a_ka_j}\cdot\sqrt{w_kw_j}$, so with $q_{kj}=\mathcal N(\mu_{kj},\Sigma_{kj})$,
$$T_{kj}=\sqrt{\pi_k\pi_j}\,\mathrm{BC}_{kj}\,E_{q_{kj}}\big[\sqrt{w_kw_j}\,g_{kj}\big],\qquad \sqrt{w_kw_j}\le\tfrac{w_k+w_j}2\le\tfrac12 .\tag{2.1}$$
The two inequalities in (2.1) are exactly the two slacks of (b): AM–GM (tight iff $w_k=w_j$) and dropping the other
components (tight iff $w_k+w_j=1$). (2.1) is also an unbiased importance-sampling representation whose weight is bounded
by $1/2$; it is the high-precision reference estimator used throughout (`p1_lib.is_pair`).

**Proof of (c) [proof].** Cauchy–Schwarz with the factorisation $\sqrt{a_ka_j}\,g=\big(\sqrt{a_ka_jg/p}\big)\big(\sqrt{pg}\big)$:
$\big(\int\sqrt{a_ka_j}g\big)^2\le\int\frac{a_ka_j}{p}g\cdot\int pg$, i.e. $\pi_k\pi_jI_{kj}^2\le T_{kj}G_{kj}$. If $G_{kj}=0$ then
$g_{kj}=0$ $p$-a.e. and $T_{kj}=0$. $\square$

**Proof of (d) [proof].** $\sqrt{p_kp_j}=(2\pi)^{-L/2}(|C_k||C_j|)^{-1/4}\exp\{-\frac14[(x-\mu_k)^\top P_k(x-\mu_k)+(x-\mu_j)^\top P_j(x-\mu_j)]\}$.
Completing the square with $\bar P=\frac12(P_k+P_j)$ gives the Gaussian factor $\mathcal N(\mu_{kj},\bar P^{-1})$ and the mass
$\mathrm{BC}=(|C_k||C_j|)^{-1/4}|\bar P|^{-1/2}\exp\{-\frac14[\mu_k^\top P_k\mu_k+\mu_j^\top P_j\mu_j-v^\top(P_k+P_j)^{-1}v]\}$,
$v=P_k\mu_k+P_j\mu_j$. Two identities finish it: (i) $\bar P=C_k^{-1}\bar CC_j^{-1}$, so $|\bar P|=|\bar C|/(|C_k||C_j|)$ and the
determinant factor is $(|\bar C|/\sqrt{|C_k||C_j|})^{-1/2}$; (ii) the parallel-sum identity
$\mu_k^\top P_k\mu_k+\mu_j^\top P_j\mu_j-v^\top(P_k+P_j)^{-1}v=\Delta\mu^\top P_k(P_k+P_j)^{-1}P_j\Delta\mu$ with
$P_k(P_k+P_j)^{-1}P_j=(C_k+C_j)^{-1}=\frac12\bar C^{-1}$, which gives $\frac18\Delta\mu^\top\bar C^{-1}\Delta\mu$.
$I_{kj}$ and $G_{kj}$ then follow from Lemma 0 ($G_{kj}=\sum_l\pi_lE_{p_l}g_{kj}$). $\square$

**Proof of (e) [proof + symbolic].** With $C_\pm=((\pm r)^{|s-t|})$, the AR(1) precision is tridiagonal with off-diagonals
$\mp r/q$, so $\bar P=\frac12(P_++P_-)=q^{-1}\operatorname{diag}(1,1+r^2,\dots,1+r^2,1)$, $|C_\pm|=q^n$ and
$|\bar P|=q^{-(n+1)}(1+r^2)^{n-1}$. Hence $\mathrm{BC}=|\bar P|^{-1/2}(|C_+||C_-|)^{-1/4}=\sqrt q(1+r^2)^{-(n-1)/2}=A_n$ (A.4's
constant) and $(\Sigma_{+-})_{nn}=q$. With $\Delta A=2re_n^\top$, $\Delta b=0$, $\mu_{+-}=0$: $I=4r^2qA_n$, $R_{\rm oracle}=q$,
and (b) gives $q+\frac12\cdot\frac12\cdot4r^2qA_n=q+r^2q^{3/2}(1+r^2)^{-(n-1)/2}$. For $K=2$ the step $p\ge a_k+a_j$ is an
equality, so the only slack is AM–GM, which is precisely A.4's inequality $2ab/(a+b)\le\sqrt{ab}$. For (a): the posterior
log-odds are $2rQ_n/q$, so $w_+w_-=\frac14\operatorname{sech}^2(rQ_n/q)$ and $T=4r^2E[w_+w_-x_n^2]=r^2E[x_n^2\operatorname{sech}^2(rQ_n/q)]$, A.3. $\square$
Checks: the rational identities ($|C_\pm|=q^n$, $|\bar P|$, diagonality of $\bar P$, $(\Sigma)_{nn}=q$, experts
$A_\pm=\pm re_n^\top$) verified in sympy for $n=1,\dots,6$ with symbolic $r$ **[symbolic]**; the general library code
reproduces the A.4 value for $n\in\{1,2,3,5,8,15,30\}$, $r\in\{0.3,0.6,0.9\}$ with max relative error $5.8\times10^{-16}$
**[numeric]** (`p1_closed_form_checks.py`, `out/p1_closed_form_checks.json`).

**Independent checks of (d) [numeric].** 36 pairs (L=1 and L=2, K=3, random nonzero means, random SPD covariances) by
brute-force quadrature on dense grids (direct density evaluation, an independent code path): max relative error
$2.1\times10^{-13}$ for BC, $I$, $G$, the Chernoff integrals, and $\le4\times10^{-13}$ (absolute) for $\mu_{kj},\Sigma_{kj}$; the
textbook Bhattacharyya formula and the exponent-algebra value agree to $10^{-15}$; quadrature confirms
lower $\le T_{kj}\le$ upper for all 36 pairs.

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


---

## 6. Synthetic-to-real transfer inequality (R02)

**Proposition R02 (Hölder–Rényi transfer) [proof].** Let $P_x,Q_x$ be probability measures on $\mathbb R^L$ with $Q_x\ll P_x$,
$r=dQ_x/dP_x$, $u\ge0$ measurable, $a>1$, $a'=a/(a-1)$. Then
$$E_Q[u]\ \le\ \big(E_P[u^{a'}]\big)^{1/a'}\exp\Big(\tfrac{a-1}{a}D_a(Q_x\|P_x)\Big),\qquad D_a(Q\|P)=\tfrac1{a-1}\log E_P[r^a]=\tfrac1{a-1}\log\!\int q^ap^{1-a}.$$
*Proof.* $E_Qu=E_P[ur]\le\|u\|_{L^{a'}(P)}\|r\|_{L^a(P)}$ (Hölder) and $\|r\|_{L^a(P)}=(E_Pr^a)^{1/a}=e^{\frac{a-1}{a}D_a}$. Equality iff
$u^{a'}\propto r^a$ $P$-a.s. Limits: $a\to\infty$ gives $E_Qu\le E_Pu\cdot\operatorname{ess\,sup}r$; $a\downarrow1$ needs $\operatorname{ess\,sup}u$. $\square$

Applied to $u=\|f-m_P\|^2/M$ (student vs the prior-Bayes target), the assumptions are: **(A1)** $Q_x\ll P_x$ (automatic when
$Q_x$ has a density, since $p>0$); **(A2)** $D_a(Q_x\|P_x)<\infty$ for some $a>1$, a *tail* condition on the deployment history law
relative to the prior; **(A3)** $E_Pu^{a'}<\infty$ (automatic here: $u$ grows quadratically, $P$ has Gaussian tails). Nothing is
assumed about $Y\mid X$ under $Q$, and no bounded-loss assumption is needed (cf. the document's warning in R02 against TV
bounds for unbounded MSE).

**Deployment decomposition [proof].** With $m_Q=E_Q[Y\mid X]$, $R_Q(f)-R_Q(m_Q)=\frac1M\|f-m_Q\|^2_{L^2(Q)}$ and
$\big|\|f-m_P\|-\|m_P-m_Q\|\big|\le\|f-m_Q\|\le\|f-m_P\|+\|m_P-m_Q\|$ (norms in $L^2(Q_x)$). The **student-transfer** term is
controlled by the Proposition using only synthetic quantities and the divergence of the *history* laws; the
**prior-mismatch** term $\|m_P-m_Q\|$ is not identifiable from $P$ and must be measured on deployment data.

**Lemma (Rényi divergence to a Gaussian mixture) [proof].** For $\lambda\in\Delta_K$ and $a>1$,
$D_a(Q\|\sum_k\pi_kP_k)\le\frac1{a-1}\log\int q^a\prod_k(\pi_kp_k/\lambda_k)^{(1-a)\lambda_k}dx$, which for Gaussian $Q$ is closed
form (Lemma 0) whenever $aP_Q+(1-a)\sum_k\lambda_kP_k\succ0$; $\lambda=e_k$ gives $D_a\le\log\frac1{\pi_k}+D_a(Q\|P_k)$.
*Proof:* weighted AM–GM $p\ge\prod_k(\pi_kp_k/\lambda_k)^{\lambda_k}$ and $t\mapsto t^{1-a}$ is decreasing. Similarly
$\mathrm{KL}(Q\|P)\le-\log\sum_k\pi_ke^{-\mathrm{KL}(Q\|P_k)}$ (Jensen on $\log p$). $\square$
**Finiteness [proof].** For Gaussian $Q$: if for every unit $v$ some $k$ has $v^\top(aP_Q-(a-1)P_k)v>0$ then $D_a(Q\|P)<\infty$
(bound $p^{1-a}\le(\max_k\pi_kp_k)^{1-a}$ and compactness of the sphere); if for some $v$ all $k$ have $<0$, then $D_a=\infty$
($p\le K\max_k\pi_kp_k$ on a cone around $v$). A single component suffices for $a<a_k^*=1/(1-\rho_k)$,
$\rho_k=\lambda_{\min}(P_k^{-1/2}P_QP_k^{-1/2})$; and $D_a<\infty$ for all $a$ if $C_Q\preceq C_k$ for some $k$.

**Evaluation [numeric]** (`r02_transfer.py`, `r02_thresholds.py`, `out/r02_*.json`). Trained prototype student $f$;
three zero-mean Gaussian deployment laws with the bank's noise 0.1: $Q_{\rm AR05}$ (AR(1), $\phi=0.5$, unit latent
variance; bank has $\pm0.85$), $Q_{\rm SIN12}$ (random-phase sinusoid of period 12; bank period is 8), and the in-prior
sanity case $Q_{\rm RBF}$ = the bank's own RBF(3) component. In-prior moments from $2\times10^6$ prior histories (rng 99);
$4\times10^5$ histories per $Q$. Per-step values:

| | $Q_{\rm AR05}$ | $Q_{\rm SIN12}$ | $Q_{\rm RBF}$ (in prior) |
|---|---|---|---|
| in-prior student error $E_Pu$ | 0.004188 (0.000011) | same | same |
| **measured student transfer** $E_Qu$ | **0.01137** (0.00007) | **0.01007** (0.00007) | **0.00540** (0.00003) |
| best Hölder–Rényi bound (at $a$) | 0.2152 ($a=1.75$) | 1.551 ($a=1.15$) | 0.0239 ($a=6$) |
| bound / measured | 18.9 | 154 | 4.4 |
| $D_a$: closed-form upper / MC estimate at that $a$ | 4.92 / 3.71 (0.02) | 8.92 / 8.69 (0.02) | 1.82 / 1.74 |
| largest $a$ with finite bound: best single comp. / geometric mixture | 1.60 / 2.29 | 1.27 / 1.27 | $\infty$ |
| $\mathrm{KL}(Q\|P)$: Jensen upper / MC | 3.58 / 2.478 | 7.45 / 7.033 | 1.74 / 1.395 |
| Donsker–Varadhan (KL) bound, best $\lambda$ | 0.90 | 1.67 | 0.53 |
| **prior mismatch** $E_Q\|m_P-m_Q\|^2/M$ | **0.0601** (0.0002) | **0.930** (0.0015) | 0.0376 (0.0002) |
| total excess $E_Q\|f-m_Q\|^2/M$ | 0.0653 | 0.919 | 0.0452 |
| $R_Q(m_Q)$ (closed form) | 1.0620 | 0.1128 | 0.8194 |
| $R_Q(m_P)$ / $R_Q(f)$ | 1.1225 / 1.1277 | 1.0430 / 1.0322 | 0.8565 / 0.8644 |

**Reading.** (1) Out of prior, the deployment excess is dominated by prior mismatch (5× the student term for AR(0.5),
92× for the period-12 sinusoid, where $m_P$ is 9× worse than $m_Q$): the decomposition says *fix the prior, not the
student*. (2) The Hölder–Rényi bound is valid and computable but loose (19× and 154×). The reason is structural: $D_a$ is
finite only for $a\le2.29$ (AR) and $a\le1.27$ (sinusoid), because the deployment law has more variance than every
mechanism in some directions (period-12 directions for the sinusoid); small $a$ forces high in-prior moments $a'\ge1.8$
(resp. $\ge4.7$), which are dominated by the tails of $u$. (3) For an in-prior sub-population the bound is 4.4× loose and
beats the trivial $E_Pu/\pi_k=0.0293$. (4) Under mismatch, Bayes-optimality under $P$ does not transfer: on the
sinusoid the student beats $m_P$ (1.032 vs 1.043). (5) The KL/Donsker–Varadhan variant is useless here (KL $\ge2.5$ nats).
Caveats: in-prior moments of order $a'\ge5$ are tail-dominated (delta-method SEs 5–7%, possibly optimistic); MC estimates
of $D_a$ lose effective sample size beyond the finiteness thresholds and are reported only as diagnostics, never used in a
bound.


---

## 7. Negative and null results, caveats, prior art

**Negative / null results (stated plainly).**
1. Per-pair Chernoff-$\alpha$ barely helps on the prototype ($0.63198\to0.62984$), and Section 4.3 proves that no positive
   combination of exponential majorants in the log-likelihood coordinates can beat the single best generalised-Chernoff
   term ($0.62529$). The requested route (i) is therefore near its ceiling; the large improvement comes from a different
   construction (predictor-based upper bounds).
2. The disagreement-weighted cross-entropy, although it is the surrogate whose excess provably bounds the gate term
   without a log factor, made the student *worse* than plain ID-CE (+0.00096 ± 0.00003, single training set).
3. Training the gate on the forecast MSE against noisy $Y$ is much worse than ID-CE at $n=24$k (+0.017 to +0.021): it
   overfits (training MSE below the Bayes risk). The "aligned objective" is only useful with a denoised target.
4. The Hölder–Rényi transfer bound is 19× and 154× loose on the two out-of-prior deployment laws, and its
   Donsker–Varadhan/KL variant is useless (KL ≥ 2.5 nats).
5. Plain Monte Carlo of $R_{\rm Bayes}$ (sampling histories from the mixture) fails silently on well-separated banks: in the
   falsification set it fell *below proven lower bounds* (rare-event problem). The bounded-weight IS representation (2.1)
   does not have this problem and is the reference used everywhere here.

**Caveats.** The P2 objective comparison is gate-only (experts fixed) on one prototype configuration; the replication in
Section 5.4 uses two further training seeds. All "closed-form" bounds are computed in floating point; the dictionary lower
bound includes an explicit rounding allowance, the regression upper bound is re-verified by MC of the explicit
predictor, and comparisons are made on the identification-cost scale (Section 3). The in-prior moments used in Section 6
are MC estimates.

**Prior art (from memory; the shell cannot reach arXiv).** Bhattacharyya/Chernoff bounds on Bayes *classification* error
(Chernoff 1952; Kailath 1967; Hellman & Raviv 1970) are classical; P1 transfers them to the regression identification cost,
where the integrand is weighted by the expert disagreement $g_{kj}$. Gaussian-mixture regression / cluster-weighted modelling
is the model class. The Hölder + Rényi change of measure is standard in domain adaptation (Mansour, Mohri & Rostamizadeh,
UAI 2009; Cortes, Mansour & Mohri, NeurIPS 2010); our contribution there is the student-vs-prior decomposition, the
closed-form mixture bound and finiteness criterion, and the evaluation. The bathtub/layer-cake step in Theorem A and the
LP-duality + Sion argument in 4.3 are standard tools; we are not aware of these exact statements for this setting, but
novelty has not been checked against the literature.

---

## 8. Claims, status and evidence

| id | claim | status | how established |
|---|---|---|---|
| theory-P1a | identity $R_{\rm Bayes}=R_{\rm oracle}+\frac1M\sum_{k<j}E[w_kw_jg_{kj}]$ under (G) | proved | proof 2(a); identity check on 384 instances (Section 3) |
| theory-P1b | upper bound $R_{\rm oracle}+\frac1{2M}\sum\sqrt{\pi_k\pi_j}I_{kj}$ (and $\le R_{\rm lin}$) | proved | proof 2(b); falsification: no violation |
| theory-P1c | lower bound $R_{\rm oracle}+\frac1M\sum\pi_k\pi_jI_{kj}^2/G_{kj}$ | proved | proof 2(c); exact when $w$ is constant (unident family, rel. err $\le3\times10^{-13}$) |
| theory-P1d | closed forms of BC, $\Sigma_{kj},\mu_{kj},I_{kj},G_{kj}$ with arbitrary means | proved | proof 2(d); quadrature, 36 pairs, rel. err $\le2.1\times10^{-13}$ |
| theory-P1e | $K=2$ sign-flip AR: P1 upper bound = A.4, identity = A.3 | proved | proof 2(e); sympy $n\le6$; numeric $n\le30$ (rel. err $6\times10^{-16}$) |
| theory-P1-falsification | no counterexample to (a)–(c) or to any tightened bound on 384 random instances | numerically_supported | Section 3 (main run + confirmatory re-test of 5 flagged instances) |
| theory-chernoff-alpha | per-pair Chernoff-$\alpha$ upper bound; prototype $0.63198\to0.62984$ | proved (+numeric) | 4.1 |
| theory-genchernoff | multi-component Chernoff upper bound; prototype $0.62529$ | proved (+numeric) | 4.2 |
| theory-majorant-optimality | no positive combination of exponential majorants beats the optimal generalised-Chernoff term | proved | 4.3 (LP duality + Sion); LP confirms numerically |
| theory-regression-upper | predictor-based closed-form upper bounds, convergent hierarchy; prototype $0.61328$ | proved (+numeric) | 4.4; MC of the explicit predictor agrees |
| theory-projection-lower | projection (Gaussian-weighted C–S) lower bounds, convergent hierarchy; prototype $0.60021$ (1 Gaussian), $0.60373$ (dictionary) | proved (+numeric) | 4.5 |
| theory-prototype-RBayes | $R_{\rm Bayes}=0.608729\pm0.000016$ on the prototype | numerically_supported | IS, $4\times10^5$ per pair; plain MC $10^6$ agrees |
| theory-P2-decomp | $g-m=E_1+E_2=E_1'+E_2'$, $\chi^2$, TV·diameter and expert bounds | proved | 5.1; no pointwise violation in $2\times10^5$ draws |
| theory-P2-thmA | $E\|E_2\|^2\le\varepsilon\,\mathrm{CVaR}_\varepsilon(D)$, $\varepsilon=\mathrm{dCE}/2$; rate $\mathrm{dCE}\log(1/\mathrm{dCE})$ under sub-exponential disagreement | proved | 5.2 |
| theory-P2-C1 | coinciding experts: gate term 0 for every gate while dCE unbounded | proved (+numeric) | 5.3 |
| theory-P2-C2 | tail-localised gate errors: dCE→0, gate/dCE→∞; log factor of Thm A unavoidable | proved (+numeric) | 5.3, prototype table |
| theory-P2-local | within the quadratic-softmax class near the Bayes gate, $M\cdot$gate/dCE $\in[0.115,\approx5\text{–}7]$ | numerically_supported | 5.3, Fisher pencil, 2 MC samples |
| theory-P2-distill | gate regressed on closed-form $m(X)$ beats ID-CE: excess $0.00249$ vs $0.00414$ (paired $-0.00165\pm0.00003$), replicated on 2 fresh training sets | numerically_supported | 5.4 |
| theory-P2-weightedCE | disagreement-weighted CE does not beat ID-CE (+0.00096 ± 0.00003) | numerically_supported (negative) | 5.4 |
| theory-P2-mseY | gate MSE on noisy $Y$ is far worse than ID-CE at $n=24$k (overfits below Bayes risk) | numerically_supported (negative) | 5.4 |
| theory-R02-ineq | Hölder–Rényi transfer inequality and deployment decomposition | proved | 6 |
| theory-R02-mixture | closed-form Rényi bound to a Gaussian mixture; finiteness criterion | proved | 6 |
| theory-R02-eval | bound valid but 19× (AR 0.5) and 154× (sinusoid 12) loose; prior mismatch dominates student transfer 5× and 92× | numerically_supported | 6 |

---

## 9. Files and reproduction

All scripts are in `rsi/round_01/theory/`, outputs in `rsi/round_01/theory/out/`. Activate the venv and set
`OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`.

| script | purpose | output | runtime (loaded 4-core box) |
|---|---|---|---|
| `p1_lib.py` | closed forms, all bounds, IS/MC estimators | – | – |
| `p1_closed_form_checks.py` | (d) quadrature checks, (e) sympy + numeric A.4 | `p1_closed_form_checks.json` | ~1 min |
| `p1_falsification.py SHARD 3 OUT` | 384 random instances | `falsification_shard{0,1,2}.json` | ~10–25 min per shard |
| `p1_falsification_analyze.py` | summary statistics | `p1_falsification_summary.json` | seconds |
| `p1_falsification_retest.py` | confirmatory re-test of flagged instances (fresh seeds, 10× samples) | `p1_falsification_retest.json` | ~1 min |
| `p1_dict_mc_check.py` | independent MC check of the prototype dictionary lower bound | `p1_dict_mc_check.json` | ~1 min |
| `p1_prototype_tighten.py` | all bounds on the prototype + IS/MC reference | `p1_prototype_tighten.json` | ~2 min |
| `p2_gate.py` | P2 decompositions, Theorem A, C1, C2, weighted-CE/MSE gates | `p2_gate.json` | ~6 min |
| `p2_local_ratio.py` | second-order (Fisher pencil) analysis in the gate class | `p2_local_ratio.json` | <1 min |
| `p2_objectives_denoised.py` | gate objectives with $h_Z$ / $m$ targets | `p2_objectives_denoised.json` | ~4 min |
| `p2_objectives_replicate.py` | distillation vs CE on two fresh training sets | `p2_objectives_replicate.json` | ~5 min |
| `r02_transfer.py`, `r02_thresholds.py` | transfer inequality, $D_a$ finiteness thresholds | `r02_transfer.json`, `r02_thresholds.json` | ~2 min |

`out/run1_superseded/` holds a first falsification run whose bounds were stored as $R_{\rm oracle}+\mathrm{ID}$; it is
superseded (identical seeds) because tiny identification costs ($<10^{-16}$) are lost in that representation (Section 3).
This note is generated by `assemble_note.py` from `theory_note_skeleton.md` (Sections 0–2), `out/sec3.md` (rendered from the
falsification summary by `make_sec3.py`) and the hand-written parts in `out/note_parts/` (Sections 4–9).

