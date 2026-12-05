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

PLACEHOLDER_FALSIFICATION

PLACEHOLDER_TIGHTENING

PLACEHOLDER_P2

PLACEHOLDER_R02

PLACEHOLDER_END
