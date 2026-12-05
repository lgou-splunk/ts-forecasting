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
