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
