# 可预测性推导文档：严格验证与 RSI 报告（v1）

- 日期：2026-12-05。分支：`claude/peaceful-lamport-55zgel`。
- 审阅对象：`docs/Forecastability_Full_Derivation_and_AI_Review_ZH.md`（下称“文档”）。
- 本报告是原会话的 v1。round ≥2 与 GPU 轨道交给 `HANDOFF.md` 中的接手 agent，最终版 v2 由它完成。

---

## 0. 结论速览

<!-- ROUND1-TLDR -->

1. **数学是对的。** 5 个独立验证者 + 5 个对抗复核者逐条重推导了第一部分、第二部分与附录 A，没有发现数学错误。§10 的 25 个数值逐位可复现，原型代码无泄漏、无功能性 bug。
2. **但第二部分的核心链条不是新结果。** §3–§7 依次是：
   - 条件 Gaussian / Kalman 预测；
   - QDA 后验与 Gaussian 门控 MoE；
   - Gaussian mixture regression / cluster-weighted modeling / MMAE 多模型估计器 / BMA 预测均值；
   - 线性投影与 OLS 超额风险恒等式。

   文档第 7 行已声明不把标准结果包装成首创，所以这是“需补引用与改名”，不是“夸大”。但 R01（“这是否只是已知先验的 Bayes 解”）的答案是：**对 §3–§7 而言，是。**
3. **价值必须来自“用途”。** 外部有效性目前不成立：
   - 离开先验后，精确 Bayes 混合在 16 个族外过程中有 12 个以 z>5 输给朴素基线；
   - 在 ETTh1/ETT 真实数据上，固定的手工先验输给用真实数据拟合的同规模线性模型。
   - 文档 §11 “帮助设计更好的合成数据”目前没有证据。
4. **本会话自己也犯了一个错，已更正。** 种子命题 P3 v0 把后验均值当作“最优等变规则”。对 s² 归一化损失，正确的 MRE 规则要按 1/Q_k 倾斜门控。红队发现，复核者复现，我重新推导确认。

---

## 1. 严格验证（详见 `verification/SUMMARY_ZH.md`）

**设计。** 5 个维度，每维一个独立验证者，再配一个以“推翻”为目标的对抗复核者：
- `math_part1_appA`：第一部分 A2–A7 与附录 A；
- `math_part2`：第二部分 §2–§8.3 与 §9–§10 数值；
- `code_stats`：代码审计、多种子、学习曲线、硬/软门控、强基线、白噪声幻觉；
- `literature`：S01–S11 核验与先验工作映射；
- `redteam`：先验错配、预测等价、真实数据、B3 漏项。

共 106 条发现、113 次复核：84 维持、29 修正、0 推翻。复核者另补 27 条漏项。

**最终判定（复核后）：**

| 判定 | 条数 | 说明 |
|---|---|---|
| verified | 57 | 独立重推导或精确数值核验通过 |
| verified_with_caveat | 23 | 正确，但缺正则条件或措辞需收紧 |
| prior_art | 22 | 正确，属已有理论（GMR/CWM/QDA/MoE/MMAE/BMA/OLS 等） |
| overclaimed | 1 | §11 的“设计更好的合成数据”（复核后降为 medium） |
| unverifiable | 2 | 文献章节指针（arxiv 被阻断）；§11 的设计价值 |
| incorrect | 1 | **本会话种子 P3 v0**，不是文档 |

**文档需要修改或补充的要点**（按严重度，完整 17 条见 SUMMARY_ZH.md 第 2 节）：

1. **[High] 明确回答 R01，并按标准名称重命名、补引用。**
   - 需引用：GMR（Ghahramani & Jordan 1994）、CWM（Gershenfeld 1999）、QDA、MMAE（Magill 1965）、Gaussian 门控 MoE（Xu, Jordan & Hinton 1995）、BMA、Bayesian multi-process models（Harrison & Stevens 1976；West & Harrison 1997 第 12 章）。
   - 把贡献改写为“精确测量仪器”：Bayes gap、辨识代价分解、先验诊断。
2. **[High] 量化外部有效性（B3.5、R09）。** 族外面板 12/16 输给朴素基线；off-grid 参数约一半输。门控在幅度错配时“自信地错”：c=5 时 MAP 准确率 0.347，但平均最大权重 0.992，方差低估 20 倍。
3. **[High] §11 改写为待检验假设**，并给出可证伪实验（红队 F1）。
4. **[Medium] 补 PFN / ICL-as-Bayes 与 2025–26 文献。** 其中两篇必须正面回应：
   - The Simulacrum（arXiv 2606.27711）；
   - “Diagnosing Data Needs in Synthetic-Prior TSFMs”（NeurIPS 2026）。
5. **[Medium] 强基线（R12）。** 加入逐序列 Yule–Walker AR(4)（0.7255，不训练、不用先验），使 Bayes 的实际优势从“相对零预测 0.44”降到 0.117；加入无 ID 的通用 MLP（0.6561）。
6. **[Medium] 收紧代码断言。** 6-SE 容差大于其要认证的效应，复核者注入的多个 bug 全部通过断言。
7. **[Medium] B3 增补。** SNR 错配（族内周期 8 正弦在噪声方差 1.0 时只得 0.010 门控权重）、幅度错配、RevIN 破坏闭式、真实数据比较须用块标准误。
8. **[Low] 正则条件与措辞。**
   - σ(G)⊆σ(H)；标准 Borel；隐藏状态包含参数 θ；
   - §5 需要 S_k≻0；
   - 代码默认 μ_k=0，而文档未说明；
   - 2023 参数非必要；
   - ExpSinSquared 应为 ExpSineSquared。

**可以直接写进文档的更强陈述（已证明）：**
- **附录 A** 有精确的一维积分表示。A.4 界只松 Θ(n^{−1/2})，其每步速率就是真速率（Chernoff = Bhattacharyya）。r²X_{n−1} 对每个 n 都是全历史最优线性预测器。
- **A7 的非线性增益**可以用闭式多项式矩证书认证：(x, x³) 给出增益的 52%，到 x^15 时为 99.75%。
- **§7.1 恒等式**对任意有限二阶矩分布成立。
- **R_Bayes 的控制变量估计器**：0.608656 ± 0.000021（方差降低 62 倍）。
- **Kalman 滤波器组等价**：7 个机制中 5 个可由 MMAE 计算，代价为 O(K L d³)。

---

## 2. 种子命题 P1–P4 的状态

| ID | 命题 | 状态 | 依据 |
|---|---|---|---|
| P1 | R_Bayes 的初等闭式夹逼界（Bhattacharyya 上界、Cauchy–Schwarz 下界；K=2 时退化为附录 A.4） | **已证明** | round 1 theory 给出完整证明；384 个随机实例无反例；`math_part2` 独立重推导了两两恒等式 |
| P2 | 学生超额风险 = 专家项 + 门控项；门控项 ≤ χ²(q‖w)·专家分歧 | **已证明**，并扩展了 TV×直径界与 CVaR 定理 | round 1 theory；“专家误差占主导”被三方独立确认 |
| P3 | 位置–尺度等变闭式 Bayes 预测器 | **v0 有误，已更正** | 对 ‖y−ŷ‖²/s²，MRE = E[yτ\|x]/E[τ\|x]，门控指数为 (L+1)/2。MRE 0.6967，后验均值规则 0.7068，RevIN 0.7246 |
| P4 | 辨识代价按谱 Bhattacharyya 速率 exp(−n·B_kj) 衰减 | 数值支持；**附录 A 特例已严格证明** | `math_part1_appA`：Chernoff = Bhattacharyya，R*_n−q = Θ(n^{−1/2}(1+r²)^{−n/2}) |

---

## 3. RSI round 1

<!-- ROUND1-RESULTS -->

---

## 4. RSI 过程本身（meta-review）

<!-- ROUND1-META -->

---

## 5. 下一步

<!-- NEXT-STEPS -->

---

## 6. 复现与文件索引

| 内容 | 位置 |
|---|---|
| 原型逐位复现 | `original/`（`python original/closed_form_pipeline.py`，结果在 `original/artifacts/`） |
| 种子命题与脚本 | `rsi/seed/`（`SEED_PROPOSITIONS.md` 与 4 个脚本） |
| 严格验证 | `verification/<维度>/`（`findings.json`、`adversarial_check.json`、脚本、日志）；汇总在 `verification/SUMMARY_ZH.md`、`verification/final_verdicts.json` |
| RSI round 1 | `rsi/round_01/<项>/`（`impl_result.json`、`verify_result.json`、脚本、结果、`verify/`）；`rsi/round_01/META_REVIEW.md` |
| 机器可读状态 | `rsi/ledger.json` |
| RSI 设计 | `rsi/RSI_DESIGN.md` |
| 交接 | `HANDOFF.md`、`.claude/agents/forecastability-rsi.md` |

计算环境：本会话的云端沙箱（4 vCPU、16 GB 内存、无 GPU）。所有数值都由固定种子的脚本打印。
