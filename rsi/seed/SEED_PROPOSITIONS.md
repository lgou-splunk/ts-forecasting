# Round 0 种子命题：陈述、证明要点与数值证据

记号沿用原文第二部分：机制 Z~Cat(π)，X|Z=k ~ N(μ_k, C_k)（C_k ≻ 0，P_k=C_k⁻¹），
h_k(x)=E[Y|X=x,Z=k]=A_k x+b_k，Cov(Y|X,Z=k)=S_k，w_k(x)=P(Z=k|x)，m(x)=Σ_k w_k h_k。
M 为未来步数，风险按每步平均平方误差计。所有脚本在 `rsi/seed/`，可直接运行。

---

## P1　Bayes 风险的初等闭式夹逼界（回应 R08、R15）

**恒等式。**
$$R_{\rm Bayes}=R_{\rm oracle}+\frac1M\sum_{k<j}E_x\big[w_k(x)w_j(x)\,\|h_k(x)-h_j(x)\|^2\big].$$
证明：Var(Y|x)=Σ_k w_k S_k+Σ_k w_k(h_k−m)(h_k−m)ᵀ；加权方差恒等式 Σ_k w_k‖h_k−m‖²=½Σ_{k,j}w_kw_j‖h_k−h_j‖²（因 Σw=1）；再用 E_x[w_k(x)]=π_k 处理第一项。∎

**命题 P1。** 记 g_kj(x)=‖h_k(x)−h_j(x)‖²，
I_kj=∫√(p_k p_j)·g_kj dx，G_kj=E_{x∼p}[g_kj]（p=Σπ_l p_l 为混合历史密度）。则
$$R_{\rm oracle}+\frac1M\sum_{k<j}\frac{\pi_k\pi_j I_{kj}^2}{G_{kj}}\ \le\ R_{\rm Bayes}\ \le\ \min\Big\{R_{\rm lin},\ R_{\rm oracle}+\frac1{2M}\sum_{k<j}\sqrt{\pi_k\pi_j}\,I_{kj}\Big\}.$$

证明要点：E_x[w_kw_j g]=∫(π_kp_k)(π_jp_j)g/p dx。
- 上界：p ≥ π_kp_k+π_jp_j，且 ab/(a+b) ≤ √(ab)/2（AM–GM）。
- 下界：Cauchy–Schwarz，(∫√(ab)g)² ≤ (∫ab g/p)(∫p g)。∎

**闭式。** √(p_kp_j)=BC_kj·N(x; μ_kj, Σ_kj)，其中
- Σ_kj=(½(P_k+P_j))⁻¹，μ_kj=Σ_kj·½(P_kμ_k+P_jμ_j)；
- BC_kj=exp(−D_B)，D_B=⅛Δμᵀ C̃⁻¹Δμ+½log(|C̃|/√(|C_k||C_j|))，C̃=½(C_k+C_j)；
- 记 ΔA=A_k−A_j、Δb=b_k−b_j，则 I_kj=BC_kj·[tr(ΔA Σ_kj ΔAᵀ)+‖ΔA μ_kj+Δb‖²]，G_kj=Σ_l π_l[tr(ΔA C_l ΔAᵀ)+‖ΔA μ_l+Δb‖²]。

全部只需行列式、逆矩阵和迹。

**特例。** K=2、π=½ 的符号翻转 AR（附录 A）：h_±=±r x_n，上界逐字退化为附录 A.4 的 q+r²qA_n。P1 是 A.4 的 K 机制推广。

**数值（原型 K=7、L=16、M=8）。**

| 量 | 值 |
|---|---|
| 闭式下界 | 0.58978 |
| R_Bayes（10⁶ 条历史的 Monte Carlo） | 0.60848 ± 0.00041 |
| 闭式上界 | **0.63198** |
| R_lin | 0.77392 |

即不做积分就证明了门控目标比最优线性至少好 0.142/步。辨识代价（MC 0.0202）的上界松 2.2×，下界松约 14×；收紧方向见 round 1 的 theory 项。

两两分解（每步 ×10⁻³，MC 值）：

| 机制对 | MC 值 |
|---|---|
| periodic↔local_periodic | 4.67 |
| RBF↔trend | 3.72 |
| AR+↔RBF | 2.66 |
| local_periodic↔RBF | 2.44 |

white 与 periodic/trend 的混淆几乎为零。

---

## P2　学生超额风险的门控/专家分解（回应 R04、R03、R05）

对任意门控 q(x)（概率向量）与专家 ĥ_k，学生 g=Σq_kĥ_k：
$$g-m=\underbrace{\sum_k q_k(\hat h_k-h_k)}_{E_1\ \text{专家项}}+\underbrace{\sum_k (q_k-w_k)(h_k-m)}_{E_2\ \text{门控项}}\quad(\text{因 }\textstyle\sum_k(q_k-w_k)=0).$$

- ‖E_2‖² ≤ min{ χ²(q‖w)·Σ_k w_k‖h_k−m‖²,　4·TV(q,w)²·max_k‖h_k−m‖² }（Cauchy–Schwarz；Σ_k w_k‖h_k−m‖² 恰是辨识代价的被积函数）。
- E‖E_1‖² ≤ E Σ_k q_k‖ĥ_k−h_k‖² = Σ_k π_k E_{p_k}‖ĥ_k−h_k‖² + E Σ_k(q_k−w_k)‖ĥ_k−h_k‖²。第一项闭式，因为 E_x[w_k f]=π_k E_{p_k} f。
- 合并：E‖g−m‖² ≤ (‖E_1‖_{L²}+‖E_2‖_{L²})²。

**数值（原型已训练学生，2×10⁵ 条独立测试历史，每步值）。**

| 量 | 值 |
|---|---|
| 实际逼近误差 | 0.00414 |
| 其中专家项 | 0.00248 |
| 其中门控项 | 0.00169 |
| 专家项闭式界 | 0.00300（1.2×） |
| 门控 χ²×分歧 界 | 0.00226（1.3×） |
| 门控 4TV²·max 界 | 0.0268（16×） |
| 门控只用超额交叉熵 ΔCE=0.0196 的 Pinsker+Hölder 界 | 0.50（无用） |

含义：
1. 有限训练的主要误差来自**专家估计**而非门控。
2. 交叉熵度量的是所有机制的辨识；预测只在乎“专家有分歧处”的后验误差。所以以机制 ID 的 CE 训练门控与预测目标不对齐（R03/R05）。端到端 MSE 或按专家分歧加权的门控损失才是对的目标。round 1 的 idfree 项将检验这一点。

---

## P3　位置–尺度等变的闭式 Bayes 预测器（回应 R02 与 B3 漏项：真实数据的水平与尺度）

**模型。** 窗口 X=c·1+s·Z，Z|k ~ N(0,Σ_k)，对 (c,s) 取右 Haar（广义）先验 dc·ds/s，π 不变。

**推导。**
- 对 c 积分（GLS）：剩下 P̃_k=P_k−P_k11ᵀP_k/(1ᵀP_k1)，以及因子 (1ᵀP_k1)^{-1/2}。
- 再对 s 积分（逆 Gamma）：得到 (xᵀP̃_k x)^{-(L−1)/2}。于是
$$w_k(x)=\operatorname{softmax}_k\Big[\log\pi_k-\tfrac12\log|C_k|-\tfrac12\log(\mathbf 1^\top P_k\mathbf 1)-\tfrac{L-1}2\log(x^\top\tilde P_k x)\Big],$$
$$E[y|x,k]=A_kx+\hat c_k(\mathbf 1_M-A_k\mathbf 1_L),\qquad \hat c_k=\frac{\mathbf 1^\top P_kx}{\mathbf 1^\top P_k\mathbf 1}.$$
- 这里 s 对 A_k 无影响，因为 B、C 同乘 s²。由此后验均值 m(a+bx)=a+b·m(x)（b≠0）。门控由“对数二次型”给出，不再是二次型；对尺度零阶齐次。

> **更正（v1，2026-12-05）。** v0 把上面的**后验均值**当成了最优等变规则，这是错的。该错误由验证 workflow 的红队发现（`verification/redteam/findings.json` 中的 redteam-12），对抗检查者独立复现并维持（upheld）。我自己重新推导确认如下。

**正确的最优等变规则（MRE）。** 损失 ‖y−ŷ‖²/s² 在位置–尺度群下不变。此时广义 Bayes 规则最小化后验期望损失 E[‖y−ŷ‖²/s² | x]，解为
$$\hat y_{\rm MRE}(x)=\frac{E[y\,\tau\mid x]}{E[\tau\mid x]},\qquad \tau=1/s^2 ,$$
而不是 E[y|x]。

在 (x,k) 下，τ ~ Gamma((L−1)/2, 速率 Q_k/2)，其中 Q_k=xᵀP̃_kx，故 E[τ|x,k]=(L−1)/Q_k。又因 E[y|x,k,s]=A_kx+ĉ_k(1−A_k1) 与 s 无关，
$$\hat y_{\rm MRE}=\sum_k \tilde w_k h_k,\qquad \tilde w_k\propto \frac{w_k}{Q_k},$$
即门控指数由 (L−1)/2 变为 **(L+1)/2**（“倾斜”规则），专家不变。

**最优性（更正后）。** 经典结论：最小风险等变（MRE）规则等于右 Haar 先验下、对**该不变损失**的广义 Bayes 规则，其风险与 (c,s) 无关（Berger 1985 §6；Eaton 1989）。仿射群可解，因此也满足 Hunt–Stein，MRE 同时是 minimax。
- 倾斜规则本身可写成 x̄+sd·g(x̃)，即 RevIN 形式。所以“RevIN/实例归一化 + 任意内部预测器的风险不低于 MRE”这一推论对**倾斜规则**成立。
- v0 的后验均值规则也是等变的，但不是 MRE。

**数值。** 原型先验，c~N(0,10²)，log s~U(log0.1, log10)，2×10⁵ 条，normalized MSE：

| 预测器 | normalized MSE |
|---|---|
| 原始 bank | 6.18 |
| RevIN 插值 | 0.7246 ± 0.0018 |
| v0 后验均值规则（指数 (L−1)/2） | 0.7068 ± 0.0018 |
| **MRE 倾斜规则（指数 (L+1)/2）** | **0.6967 ± 0.0018** |
| 已知 (c,s) 的 oracle | 0.6099 |

配对差（同一批窗口）：
- 倾斜 − 后验均值 = −0.0100 ± 0.0003（z≈−35）；
- 倾斜 − RevIN = −0.0279 ± 0.0005。

红队用另一种子得 −0.0096 ± 0.0003，检查者得 −0.0098 ± 0.0003，三者一致。两规则的等变性数值误差均 ≤1.7×10⁻¹¹。0.087 是 16 点历史下“不知道水平与尺度”的不可约代价（MRE − oracle）。

**副作用。** 白噪声窗口上，等变规则比 RevIN 差：
- 后验均值规则 1.29，倾斜规则 1.21，RevIN 1.18。

去掉水平/尺度后白噪声的证据变弱，模型更容易“看见”结构。这是 B3.6 担心的“幻觉”的一个可量化实例。倾斜把它缓解了约 2/3。

**真实数据。** 红队在 ETTh1 上发现倾斜与否差别很小，且真实数据上训练的 OLS 仍胜出。所以 P3 解决的是“尺度/水平”这一项错配，不是全部错配；见 round 1 的 realdata 项。

---

## P4　辨识代价的谱 Bhattacharyya 速率（回应 R10、R08）

**命题。** 平稳 Gaussian 机制 k、j 的谱密度 f_k、f_j 有界且远离 0。由 Szegő 极限定理（Toeplitz 行列式的对数），长度 n 窗口的 Bhattacharyya 系数满足
$$-\frac1n\log BC_n(k,j)\ \longrightarrow\ B_{kj}=\frac1{4\pi}\int_{-\pi}^{\pi}\log\frac{f_k(\lambda)+f_j(\lambda)}{2\sqrt{f_k(\lambda)f_j(\lambda)}}\,d\lambda .$$
因此 P1 上界中 (k,j) 一项按 exp(−n·B_kj) 衰减（相差多项式因子）。分辨该对所需 context 约为 n≈log(1/ε)/B_kj。

**附录 A 特例。** 用 Jensen 公式可得 B=½log(1+r²)。这**恰好是 A.4 界的每步速率** (1+r²)^{-1/2}。数值上，有限 n 的增量速率从 n=4 起与 0.15374（r=0.6）完全相等。

**原型的速率（每步）。**

| 机制对 | B_kj |
|---|---|
| AR+0.85↔AR−0.85 | 0.181 |
| white↔AR+ | 0.119 |
| AR+↔RBF(3) | **0.0326** |

AR+↔RBF(3) 约需 90 点才能把 BC 压到 0.05，这解释了它在 L=16 时的高代价。周期核是线谱，B 不由上式给出：线谱与连续谱可在多项式速率内分辨，需单独处理。
