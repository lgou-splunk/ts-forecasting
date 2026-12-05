# HANDOFF：时间序列可预测性——严格验证 + RSI（递归自我改进）研究闭环

> **给接手 agent 的启动指令（复制粘贴即可）：**
> “Read `HANDOFF.md` in full, then `rsi/RSI_DESIGN.md`, `rsi/seed/SEED_PROPOSITIONS.md` and `rsi/ledger.json`. Sync the repo (§0), triage what is already done (§2.3), then execute the work queue (§5) under the RSI protocol (§4). Report in Chinese (§6).”
> 也可直接调用本仓库自带的 agent 定义：`.claude/agents/forecastability-rsi.md`。

- 仓库：`lgou-splunk/ts-forecasting`
- 分支：`claude/peaceful-lamport-55zgel`（原会话在此持续推送）
- 本文件写于：2026-12-05 05:30 UTC；**round 1 完成后更新于 2026-12-05 10:10 UTC**（先读 `REPORT_ZH.md` 第 3、5 节）
- 原会话环境：4 vCPU、16 GB、无 GPU、HuggingFace/arXiv 被网络策略屏蔽，因此 GPU/大模型/大数据工作交给你。

---

## 0. 快速开始（≤10 分钟）

```bash
git clone https://github.com/lgou-splunk/ts-forecasting.git && cd ts-forecasting
git checkout claude/peaceful-lamport-55zgel && git pull
git checkout -b rsi-gpu            # 你在自己的分支上工作，定期 merge（见 §2.4 协调规则）
python -m venv .venv && . .venv/bin/activate
pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 sympy scikit-learn statsmodels pandas
# GPU 轨道额外依赖（按你的 CUDA 版本选择 index-url；版本写入 requirements-gpu.txt 并固定）
pip install torch            # 例如 --index-url https://download.pytorch.org/whl/cu124
pip install chronos-forecasting timesfm uni2ts statsforecast datasets   # TSFM 与经典基线；装不上的记录原因
```

**冒烟测试（必须先过）：**

```bash
# 1) 原型逐位复现：应与 original/reported_results_C3.json 全部浮点数完全一致
python original/closed_form_pipeline.py --output /tmp/art --train 24000 --test 20000 --max-iter 800 --seed 20261204
# 2) 种子命题脚本
python rsi/seed/bhattacharyya_sandwich.py     # 期望：0.58978 ≤ R_Bayes(MC≈0.6085) ≤ 0.63198
python rsi/seed/gate_error_bound.py           # 期望：实际逼近误差 ≈0.00414 = 专家项 0.00248 + 门控项 0.00169
python rsi/seed/equivariant_bayes.py          # 期望：RevIN 0.7246 > 后验均值规则 0.7068 > MRE 倾斜规则 0.6967 > oracle 0.6099
python rsi/seed/spectral_bhattacharyya_rate.py  # 期望：附录 A（r=0.6）速率 0.15374 = ½log(1+r²)
```

---

## 1. 背景：被审阅的文档在说什么

被审文档：`docs/Forecastability_Full_Derivation_and_AI_Review_ZH.md`（中文，约 1300 行）。行号地图：

| 部分 | 行号 | 内容 |
|---|---|---|
| 第一部分 | 32–208 | 可预测性定义 A2–A7 与 Simulator 分类 A8 |
| 第二部分 | 210–626 | 闭式链路与原型 |
| 第三部分 | 629–710 | 开放问题 R01–R15、B3 限定条件 |
| 附录 A | 712–797 | 隐藏符号 AR 与有限历史界 |
| 附录 B | 800–814 | 来源 |
| 附录 C | 817–1328 | 源码与结果 |

**核心链路。**
1. 机制 Z~Cat(π)，X|Z=k ~ N(μ_k, Σ_k)，历史 x（长 L）、未来 y（长 M）。
2. 单机制条件：A_k=B_kC_k⁻¹，S_k=D_k−B_kC_k⁻¹B_kᵀ。
3. 后验 w_k(x)=softmax[logπ_k−½log|C_k|−½(x−μ)ᵀC_k⁻¹(x−μ)]（二次门控，即 QDA）。
4. Bayes 均值 m(x)=Σw_k(A_kx+b_k)。这就是 Gaussian mixture regression / cluster-weighted modeling。
5. 风险链 R_oracle ≤ R_Bayes ≤ R_lin ≤ R_0。最优线性风险与已拟合线性模型风险都有闭式。
6. 学生模型：153 个二次特征的 softmax 门控 + 7 个仿射专家，共 2023 参数。门控用**真实机制 ID** 的交叉熵训练，专家按机制分别做 OLS。

**原型设定。** K=7 个零均值机制，等权：white、AR+0.85、AR−0.85、周期核（周期 8）、局部周期 cos×RBF(12)、RBF(3)、线性趋势 0.6+0.4·t̃s̃（t̃=t/15）。观测噪声方差 0.1，L=16，M=8，t=−15..8。

**参考数值（回归测试用）。**

| 量 | 值 |
|---|---|
| R_0 | 1.0493333 |
| R_lin | 0.7739203 |
| R_oracle | 0.5883205 |
| R_Bayes | **0.60870 ± 0.00001**（round 1 验证者 1.12×10⁸ 条分层 MC：0.6086974 ± 0.0000042）。控制变量估计器（4.2M 条历史）0.608656 ± 0.000021，低约 1.9σ；我的 10⁶ 条 MC 0.60848 ± 0.00041；文档自报 0.609905 ± 0.00245。四位小数一致 |
| R_Bayes 的闭式夹逼（round 1，已证明） | [0.60373, 0.61328] |
| 原型 2023 参数学生（独立测试） | 0.606163（20 次重复：学生 − Bayes = 0.00405 ± 0.00020） |
| 已拟合线性模型的解析风险 | 0.774608 |
| **最强简单基线**：逐序列 Yule–Walker AR(4)，不训练、不用先验 | 0.7255 ± 0.0017 |
| GP：7 个核中按边际似然选择（= MAP 路由） | 0.6158 |
| 无 ID 通用 MLP（19.7k 参数，24k 轨迹，单种子） | 0.6561（拿到零→Bayes 增益的约 89%） |

---

## 2. 当前状态

### 2.1 已确定

- **复现。** 原型逐位复现，C3 JSON 全部浮点数相对误差 0。仅 Python 版本不同（3.13 vs 3.12）。结果在 `original/artifacts/`。
- **严格验证已完成**（5 个验证者 + 5 个对抗复核者；106 条发现，113 次复核：84 维持、29 修正、0 推翻）。**先读 `verification/SUMMARY_ZH.md`。**
  - 文档中未发现数学错误；§10 数值逐位可复现。
  - 主要问题：新颖性（§3–§7 = GMR/CWM/QDA-MoE/MMAE 教科书结果）、外部有效性（16 个族外过程中 12 个输给朴素基线；ETTh1 上真实数据拟合的 OLS 胜过所有 bank 变体）、基线偏弱（YW-AR(4) 0.7255）、§11 尚无证据。
  - 逐条结论在 `verification/final_verdicts.json`。
- **R14（共享代码风险）已解决。** 独立按生成定义（递推/基函数/独立核代码）实现的协方差与原型差 ≤1.8e−15；200 万窗口经验协方差与原型一致（汇总 LRT p=0.56–0.86）。
  - 证据：`verification/math_part2/logs/b1_generative_covariance.log`
- **附录 A.4 界成立。** 数值上 (R_n*−q)/bound ≈ 0.64–0.90，界相当紧。证据：`verification/math_part1_appA/logs_appA_mc.txt`。

### 2.2 Round 0 种子命题（P1、P2 已在 round 1 证明）

详见 `rsi/seed/SEED_PROPOSITIONS.md`，脚本与输出在 `rsi/seed/`；P1、P2 的证明在 `rsi/round_01/theory/theory_note.md`。

| ID | 命题 | 关键数值 |
|---|---|---|
| P1（**已证明**） | R_Bayes 的**初等闭式夹逼界**（Bhattacharyya 系数 + Gaussian 二次矩），K=2 时退化为附录 A.4。round 1 又给出两个收敛的闭式层级（显式预测器风险从上、Gaussian 字典投影从下） | 种子 0.5898 ≤ R_Bayes ≤ 0.6320；round 1 收紧到 [0.60373, 0.61328]；R_lin=0.7739 |
| P2（**已证明**） | 学生超额风险 = 专家项 + 门控项；门控项 ≤ χ²(q‖w)·Σw_k‖h_k−m‖²；另有 TV×直径界和 CVaR 定理（dCE·log(1/dCE) 速率，可达） | 专家项 0.00248 > 门控项 0.00169；逐点取 χ²/TV 较小者时界只松 1.34×（单用 χ² 1.47×） |
| P3（**v1 已更正**） | **位置–尺度等变闭式 Bayes**（右 Haar 先验）。对损失 ‖y−ŷ‖²/s²，最优等变（MRE）规则是 **1/Q_k 倾斜**规则：专家按 w_k/Q_k 加权，门控指数 (L+1)/2。v0 误把后验均值（指数 (L−1)/2）当作 MRE，由红队发现。倾斜规则本身是 RevIN 形式，所以任何 RevIN 型规则都不优于它 | nMSE：RevIN 0.7246；后验均值规则 0.7068；**MRE 0.6967**；oracle 0.6099。白噪声：RevIN 1.18 / 后验均值 1.29 / MRE 1.21 |
| P4 | 辨识代价按**谱 Bhattacharyya 速率** exp(−n·B_kj) 衰减，B_kj=(1/4π)∫log[(f_k+f_j)/(2√(f_kf_j))]；附录 A 的速率恰为 ½log(1+r²) | AR+↔RBF(3) 仅 0.0326/步，约需 90 点 context |

### 2.3 原会话中仍在运行或刚完成的工作

原会话会继续推送到 `claude/peaceful-lamport-55zgel`，**先 `git pull` 再判断**。

**A. 严格验证 workflow：5 个验证者 + 5 个对抗复核者（✅ 已完成）。**
- 目录 `verification/<dim>/`，复核者的脚本在 `verification/<dim>/check/`。
- 每维的结构化结果：`findings.json`（验证者）和 `adversarial_check.json`（复核与漏项）。子 agent 策略不允许写 Markdown 报告，所以长文论证在 evidence/reasoning 字段里。
- 汇总：`verification/SUMMARY_ZH.md`。

| dim | 内容 |
|---|---|
| `math_part1_appA` | A2–A7 + 附录 A |
| `math_part2` | §2–§8.3 推导 + 独立实现 + 10⁶ 条历史的 R_Bayes |
| `code_stats` | 代码审计 + ≥10 种子配对统计 + 学习曲线 + 硬/软门控 + 强基线 + 白噪声幻觉 |
| `literature` | S01–S11 核验 + 先验工作映射（GMR/CWM、QDA、MoE、IMM、PFN、ICL-as-Bayes、Raventós 2023 等） |
| `redteam` | 先验错配反例、预测等价、ETTh1 真实数据、B3 漏项 |

判断某维完成的标志：该目录下有 Markdown 报告，且 `check/` 中有复核报告。

**B. RSI round 1：4 个实现者 + 4 个对抗验证者 + meta-critic（✅ 已完成）。**
- 目录 `rsi/round_01/<item>/`。每项有 `impl_result.json`（实现者的主张、对开放问题的结论、下一步）和 `verify_result.json`（验证者逐条复核与问题清单）；验证者的代码与结果在 `<item>/verify/`。meta-critic 的结果见 `rsi/round_01/META_REVIEW.md` 与 `rsi/round_01/meta/`。
- **结果：** 74 条主张，52 确认、22 部分确认、0 推翻；41 个问题，其中 2 个 high。中文汇总见 `REPORT_ZH.md` 第 3、4 节；机器可读版见 `rsi/ledger.json`（v4）的 `round_01_claims`，每条带验证结论和 meta-critic 给的 ledger 状态。
- **R01 现状（meta-critic）：** 预测价值目前是否定的。在 ETT、L=16 上，按数据集取比值再几何平均，学到的闭式模型 / 每序列 OLS = 0.982（优势只来自 ETTh1），每序列 MLP / 学到的闭式模型 = 0.923。已证明的价值是先验内的“测量仪器”。低数据（少样本、跨源迁移）与“诊断价值”还没测，这是 round 2 的重点。

| item | 回答的问题 | 复核后的结论 |
|---|---|---|
| `idfree` | R03/R05/R06/R04 | **分两半：** 整窗（生成式）似然训练不需要 ID（EM + GMR 的超额只有 ID 监督学生的 0.66–0.74）；MSE 训练（各臂在验证集上调参）的超额是 ID 监督学生的约 6–14 倍。已证明门控 Fisher 信息满足 CE ⪰ 条件 NLL ⪰ MSE（中位数保留 100% / 63% / 11%）。文档的 CE 门控比同 ID 的 QDA 完全数据 MLE 差 35%。最少参数 1718 |
| `realdata` | R02/R12/R13/R01 | 手工 bank 全输给等变 OLS（MRE 修正后仍成立）；学习机制协方差（i，0.2125）胜过每序列 OLS（0.2229），但输给**公平的每序列 MLP**（0.188）；Bayes 机制本身不带来 MSE 增益；边际似然不能当接受准则 |
| `theory` | R08/R04/R02 | P1、P2 已证明；夹逼区间 [0.60373, 0.61328]；迁移不等式成立但松 19–200 倍；“门控蒸馏到 m(X)”的增益实为用已知先验给标签去噪 |
| `scaling` | R09/R07/R10/R14 | 点预测所需 bank 规模由预测敏感度决定（AR 约 6 个节点就饱和，频率约 5.74·L），密度精度才按 Jeffreys 体积；Markov 机制的 Bayes 预测器 = Kalman bank（精确）；原型趋势依赖 L，已给固定单位版本 |

### 2.4 协调规则（避免与原会话重复/冲突）

- **所有权。** 原会话负责：验证 workflow + RSI round 1 + 报告 v1。你负责：**round ≥2、GPU 轨道（§5 Track G）、最终报告 v2**。
- **目录。** 不要修改 `verification/` 与 `rsi/round_01/` 下原会话的文件。你的产出写到 `rsi/round_02/`、`rsi/round_03/` … 与 `gpu/`。
- **分支。** 在 `rsi-gpu` 上工作。原会话的验证与 round 1 都已完成，直接把 `claude/peaceful-lamport-55zgel` merge 进来即可。
- **round 2 选题。** 按 `REPORT_ZH.md` 第 5 节的排序，并使用 `rsi/round_01/META_REVIEW.md` 中的 “Lessons → prompt changes”。

---

## 3. 仓库地图

```
docs/                          被审文档（只读）
original/                      原型源码（附录 C1 原文）、C3 报告结果、逐位复现产物
verification/<dim>/            严格验证（原会话）；check/ 为对抗复核
rsi/RSI_DESIGN.md              brainstorm + RSI 设计（中文）
rsi/ledger.json                机器可读状态：claims（状态/证据/数值/todo）、open_problems R01–R15、benchmarks
rsi/seed/                      P1–P4 脚本、输出、SEED_PROPOSITIONS.md
rsi/round_01/<item>/           round 1 产物；verify/ 为对抗验证；META_REVIEW.md 为 meta-critic
rsi/round_0N/                  你的后续轮次
gpu/                           你的 GPU 实验（建议）
```

---

## 4. RSI 协议（必须遵守）

### 4.1 研究闭环（每一轮）

1. **Critique（批评）。** 至少 4 个视角：数学严谨、统计、文献新颖性、真实数据有效性、实现。round 1 的 meta-review 要求再加 7 个：基线公平、特权信息与已知先验泄漏、逐条已有文献、R01 决策相关性、统计汇总与测试暴露、优化与 MC 收敛、可追溯性。读 ledger、上一轮 META_REVIEW 和最新结果，产出带 VOI（1–5）与成本（1–5）的问题。
2. **Select（选题）。** 选 ≤4 项。硬约束：至少 1 项真实数据外部有效性，至少 1 项理论。每项写明可证伪的**成功标准**。
3. **Execute（执行）。** 每项一个独立目录。产出包括：命题、证明或数值证据（样本量、种子、SE）、证伪测试、可复现脚本、报告 `report.md`。
4. **Verify（验证）。** 独立验证者**换种子/换方法重做**，不只重跑脚本。重点检查：测试集泄漏、不公平基线、bug、梯度错误、未收敛、MC 精度不足、结论强于证据。只有至少一次独立复现的结论才进入 ledger 的 confirmed。
5. **Integrate（整合）。** 更新 `rsi/ledger.json`（claim → proved / numerically_supported / refuted / open / prior_art）。被否定的结论转为回归测试。新失败模式加入 benchmarks。
6. **Meta-improve（递归所在）。** 给各角色打分：实现者是否夸大、验证者是否“橡皮图章”、批评者漏掉了什么。把教训写成下一轮的 prompt 修改，并在 `rsi/round_0N/META_REVIEW.md` 中列出 “Lessons → prompt changes”。下一轮必须实际使用这些修改。
7. **停止条件。** 连续 2 轮既无新确认命题、也无新的高严重度问题，且主指标无显著改进；或预算耗尽。

若你有多 agent/workflow 工具：每轮按“实现者 ×N → 验证者 ×N → meta-critic → integrator（更新 ledger 并 commit/push）”运行。若没有：自己按同样步骤串行做，验证步骤必须换方法。

### 4.2 模型闭环（先验自我改进，Loop B）

1. 在真实**验证**窗口上计算闭式边际似然、后验 w(x)、PIT。
2. 诊断：
   - 低似然窗口聚类 → 从候选库（Matérn、未知周期、变点、随机游走、季节+趋势、谱混合…）提出新机制，按验证集似然增益与预测增益打分；
   - 用 EM 重估 π（empirical Bayes），或对 π 与核超参**经闭式 Bayes 预测器求梯度**，直接最小化验证 MSE；
   - 用 P1 的两两辨识代价矩阵合并或删除预测等价或从未使用的机制。
3. 重建闭式 Bayes 预测器，并在新先验上重训学生。
4. 记录两侧指标：先验内精确 Bayes gap，以及真实数据得分（test 只用于报告）。
5. 接受条件：验证集配对检验显著改善，且学生的先验内 Bayes gap 不变差。

**真实误差分解：** 先验错配项 = R_real(m_P)；学生逼近项 = R_real(f) − R_real(m_P)。

### 4.3 护栏

- **整合屏障（round 1 的教训）：** 上一轮的验证与 ledger 更新提交之后，才启动下一轮的实现者。round 1 违反了这一条，导致过时的 P3 前提和未声明的重复推导。
- **测试暴露：** round 1 的 ETT 测试集已被验证者反复读取，只能作回归测试。ETT 第 600–725 天从未被读过，封存给 R2-1，只读一次。每次读取测试集都记入 `TEST_EXPOSURE.json`。
- **真实数据汇总：** 分数据集报告，并给出无量纲汇总（每个数据集取比值再平均）；pooled MSE 会被量级最大的数据集主导。
- **R01 计分规则：** 先验内结果只有在方法只用实践者拿得到的信息时，才计入 R01。用到已知先验量（精确门控、m(X)、w(X)、正确的族与 K）的结果标为“先验内参照”。
- 真实 test 每轮只读一次；记录所有候选先验与结果。
- 比较预测器时一律用同一测试集上的**配对 SE**；报告 ≥3 种子的方差。
- 数值吻合 ≠ 证明；6 倍 SE 检查只用于发现实现错误。
- 不提交数据集（`.gitignore` 已忽略 `*.csv`）；大模型权重与缓存放仓库外。
- 不在 commit/代码/报告中写入任何模型标识；不泄露个人信息到外部服务。

---

## 5. 工作队列（按信息价值排序）

**round 2 的研究项以 `rsi/round_01/META_REVIEW.md` 第 6 节为准**（中文摘要见 `REPORT_ZH.md` 5.2），每项都有预注册的决策规则：
- R2-6：基础（更正传播、共享数据/指标模块、`corrections.json`、已有文献表）；
- R2-1：ETT 第 600–725 天的封存复测；
- R2-3：少样本与跨源迁移；
- R2-4：F1 证伪实验（闭式诊断能否给合成先验排序）；
- R2-2：多源冻结协议基准；
- R2-5：训练信号（Rao–Blackwell 化目标、NLL 头）。

顺序为 R2-6 → R2-1 → {R2-3, R2-4} → {R2-2, R2-5}。下面的 Track G 是其中需要 GPU 的部分和补充（G1 是检验“测量价值”最直接的实验；G2 是 R2-5 的大规模版）。

### Track G：需要 GPU/网络，这是交接的主要原因

**G1　TSFM 的 “Bayes-gap 基准”**（回答 R01 的最有力实验：“TSFM 在其自身合成先验上离 Bayes 多远？”）

- **可解先验：**
  - (a) 原型 7-bank + 随机水平/尺度。参照取决于指标：
    - **对 s² 归一化的 MSE**：参照是 **MRE 倾斜规则**（P3 v1）：位置–尺度时专家权重 ∝ w_k/Q_k（门控指数 (L+1)/2）。仅尺度时，τ|x,k ~ Gamma(L/2, xᵀP_kx/2)，权重 ∝ π_k|C_k|^{−1/2}(xᵀP_kx)^{−(L+2)/2}，专家 A_k x。
    - **原始单位的损失**：参照是后验均值（指数分别为 (L−1)/2 和 L/2）。
    - 不要把两者混用（P3 v0 的错误）。
  - (b) KernelSynth 式**有限核 bank**（Chronos 论文 Appendix A / Algorithm 2 的核库：linear、RBF、periodic 多周期、RQ、constant、white），枚举深度 ≤2 的 +/× 组合，得到有限 Gaussian mixture 与精确 Bayes。GPU 上对 L≤512 用稠密代数；更长用 Kalman 组。
- **模型：** 可获得的 Chronos-Bolt、Chronos-2、TimesFM 2.x、Moirai 等，以及一个经典基线（AutoETS/AutoARIMA，来自 statsforecast）。
- **指标：**
  - 每窗口 MSE 与 Bayes 均值的差（归一化单位），配对 SE；
  - CRPS 差：模型分位数 vs 混合预测分布的 CRPS（Gaussian/t 混合 CRPS 用数值积分）；
  - 按 L∈{16,64,256,512}、M∈{8,64}、机制与机制对（P1 的高代价对）分解。
- **成功标准：** 一张 “Bayes gap vs L × 模型” 表/图；指出 TSFM 显著偏离 Bayes 的区域（预期在高辨识代价、短 context 处），并给出统计显著性。
- **新颖性定位（必须先读）。** 验证的文献复核发现了直接重叠的 2026 工作，G1 的贡献必须相对它们定位，并在报告中正面讨论：
  - The Simulacrum（Montero-Manso & Scharth，arXiv 2606.27711）：在指定生成模型的模拟上训练网络，逼近最优决策规则；
  - “Diagnosing Data Needs in Synthetic-Prior Time-Series Foundation Models”（NeurIPS 2026）：以显式合成先验为参照，诊断欠训练 vs 缺失的生成结构；
  - SynForecast（arXiv 2611.02802）。
  - 以上只核到摘要层面，请先读全文。差异点可能在：精确闭式参照（不是另一个训练出来的网络）、两两辨识代价分解（P1/P4）、等变 MRE 参照（P3）。

**G2　PFN 式 Transformer 学生的缩放（R03/R06/R11）**

- **round 1 之后的核心实验：输出头 / 损失。** I1 证明了门控 Fisher 信息 CE ⪰ 条件 NLL ⪰ MSE（中位数保留 100% / 63% / 11%），渐近门控超额约为 CE 的 1.6 倍（NLL）和 7.5 倍（MSE）；I1 还观察到预渐近膨胀：几乎不正则（λ=1e-8）、撞到迭代上限的 MSE 门控，24k 时实测超额是渐近预测的约 2.2–2.6 倍（96k 单种子 3.6 倍）；加 ridge（λ=1e-4）后约 1.3 倍。所以同一网络要分别配 MSE、混合密度 NLL、分位数、分箱 CE（Chronos 式）四种头，n ∈ {24k, 96k, 384k, 1.5M}，3 个种子，测 Bayes gap 和“数据倍数”。
- 无 ID，在原型先验上训练（含水平/尺度增强）。参数 10k–10M，数据 1e5–1e8 窗口。
- 测量 Bayes gap 随参数、数据、context 的缩放。对照组：
  - 2023 参数门控模型、无 ID 的 GMM-EM（样本效率极高）、生成式 QDA 门控（逼近项比 CE 门控低约 33%）；
  - 已有参照点：无 ID MLP 0.6561（19.7k 参数、24k 轨迹）、YW-AR(4) 0.7255。
- 留出机制测试：训练时去掉 1 个机制，测试其上的 gap。错配族测试：AR φ=0.5/0.95、周期 7/12、随机游走、t 噪声等。
- **成功标准：** 缩放曲线；“结构化闭式模型 vs 通用 Transformer” 的样本效率比；留出/错配上的失败模式清单。

**G3　真实数据大规模评估 + 可微先验学习（R02，Loop B 主战场）**

- **round 1 的教训（必须遵守）：**
  - 基线要公平：每序列模型对每序列基线；MLP ≥3 种子、L2 在验证集上调。round 1 的池化 MLP 让“学到的闭式模型与 MLP 打平”看起来成立，换成每序列 MLP 后不成立。
  - L=16 放不下日周期（24/96），EB 几乎把所有周期核权重置零。改用 L ∈ {96, 336}，配 Kalman bank 或学习 Toeplitz/低秩协方差。
  - 接受准则用配对验证集 MSE/log score；边际似然只作诊断（ETTh1 上 held-out 似然偏好扩库，MSE 却变差）。
  - 量化数据有 1–16% 的常值历史窗口：加点质量机制，PIT/覆盖率对平局做一致处理。
  - ACG 混合 MLE 在量化窗口上不存在（分量塌缩），需要显式正则并报告对正则的敏感度。
  - ETTh1/ETTm1 与 ETTh2/ETTm2 是同样的变压器，至少再加 2 个独立来源。
- **数据：** GIFT-Eval（HF `Salesforce/GiftEval`）、Chronos benchmark（HF `autogluon/chronos_datasets`）、ETT/Electricity/Traffic 等。
- **评估：** 短中 context（L=16…512）下比较等变闭式 Bayes（原型 bank 与扩展 bank）、seasonal naive、AutoETS/ARIMA、TSFM（G1 同一批）。
- **先验学习：**
  - (i) EM 重估 π；
  - (ii) torch 对 π logits 与核超参经闭式预测器反传，最小化验证 MSE/CRPS；
  - (iii) 用 Loop B 迭代加机制。
- **闭环验证：** 用学到的先验生成合成数据训练 G2 学生，在真实 test 上与原型先验训练的学生对比。这是“可解先验能否改进合成数据设计”的直接检验。
- **成功标准：** 学到的先验在 ≥2 个数据源的真实 test 上，对原型先验有配对显著改善（MSE 与 CRPS）；并给出“真实误差 = 先验错配 + 学生逼近”的分解表。

**G4　长 context 与连续参数（R07/R09/R10）——CPU 部分已在 round 1 完成**

- 已完成（`rsi/round_01/scaling/`）：
  - K(L) 律：点预测 MSE 的 bank 规模由预测敏感度决定（AR 饱和在约 6 个等宽节点；频率约 5.74·L），Jeffreys 体积只管密度精度（AR ∝ L^{0.54}，频率 ∝ L^{1.50}）。原先“AR∝L^{1/2}、频率∝L^{3/2}”的预测对点预测被推翻。
  - Kalman bank（MMAE）对 Markov 机制精确等于 Bayes 预测器；RBF/局部周期用 6 阶 Taylor 状态空间，超额 ≤0.011%。
  - 固定物理单位的趋势先验已给出并证明一致。
- 剩余：
  - GPU 向量化（或编译）的 Kalman bank，L 到 8192；计时要注明实现（numpy 结果依赖实现）。
  - 机制切换：IMM 截断误差 vs L 与切换率。
  - 多参数族（频率 × 阻尼 × 长度尺度）的张量 bank 何时爆炸。
  - 未知频率的 FFT/zoom-FFT 门控，并放进真实数据流程。
- **成功标准：** 时间/内存 vs L 曲线（编译实现）；IMM 误差律；推荐的长 context 架构在切换先验下是否仍成立。

### Track T：理论定稿

- **T1　P1：✅ round 1 已完成**（证明、264+384 个实例证伪、夹逼收紧 4.4 倍）。剩余：广义 Chernoff 优化器在 RBF–linear_trend 对上未收敛（正确值 ≤0.624225）；只在 l(x) 像集上成立的 majorant 不在饱和定理覆盖范围内；更大 bank（KernelSynth 式）上的证书化字典。
- **T2　P2：✅ round 1 已完成**（证明 + CVaR 定理，速率 dCE·log(1/dCE) 可达；专家重合时 dCE 无界而门控项为 0）。“按分歧加权的 CE”实测更差；“蒸馏到 m(X)”的 40% 增益来自用已知先验去噪标签，对照“软标签 CE 对 w(X)”与“精确门控”同样好。剩余：有限样本学习保证（R04）。
- **T3　P3（已更正为 1/Q 倾斜规则）：** 剩余工作：
  - 最小风险等变 = 右 Haar 广义 Bayes 的精确引用与条件（Hora & Buehler 1966；Berger 1985 §6；Eaton 1989），注意必须是对**不变损失**的广义 Bayes；
  - proper-prior 版本；
  - 白噪声幻觉的理论解释与修正（倾斜已把 1.29 降到 1.21，RevIN 为 1.18）；
  - 红队发现 ETTh1 上倾斜与否差别很小，真实数据增益主要来自别处。
- **T4　P4：** 基于 Szegő 定理的定理陈述（谱密度有界且远离 0）；线谱（周期核）情形的多项式速率；用于 L 扫描（R10）。
- **T5　** 合成→真实迁移不等式（Hölder + Rényi）：**round 1 已证明**，有效但松 19–200 倍；所需高阶矩的 MC 未收敛时只是估计，不是证书。剩余：真实数据上的可计算版本；以“先验内精确校准”为锚的错配风险界（覆盖缺口能否预测 MSE 缺口）。
- **T6　** 以“真实数据边际似然 + 高代价机制对覆盖”为目标的合成先验设计准则（R15）。

### Track V：验证补全

五个验证维度都已完成并经过复核（见 `verification/SUMMARY_ZH.md`）。剩余缺口只有一项：**文献全文核对**。原会话中 arxiv.org 被网络策略阻断，S01–S11 的章节/公式指针和 2025–26 重叠工作都只核到摘要层面。若你的环境能访问 arxiv，请补做这部分，并更新 `verification/SUMMARY_ZH.md` 第 5 节。

---

## 6. 交付物与完成定义

1. **`REPORT_ZH.md`（中文，仓库根目录）：**
   - 总体判断；
   - 逐条核验表（第一部分、第二部分、附录 A、数值与代码、文献）；
   - 文档需修改/补充之处（按严重度）；
   - 新命题 P1–P4（+后续）及证明；
   - 各 RSI 轮次结果；
   - 下一步。
2. 更新后的 `rsi/ledger.json` 与各轮 `rsi/round_0N/META_REVIEW.md`（含 role scores 与 prompt 修改）。
3. 所有实验可复现：脚本 + 固定种子 + `requirements*.txt` 中固定的依赖版本。每轮结束 commit 并 push。

**完成定义：**
- R01、R02、R03 各有一个“有证据的结论”，可以是肯定、否定或部分；
- G1 与 G3 至少各完成一个数据源；
- 满足停止条件或预算耗尽，并在报告中说明。

---

## 7. 已知坑

- 二次门控特征数 ∝ L²；L>64 时改用 Kalman 组或低秩/Toeplitz 结构。
- **端到端 MSE 训练 MoE 会过拟合或陷入坏局部最优**（24k 样本时超额是 ID 监督学生的 6–8.5 倍，训练 MSE 低于 Bayes）。round 1 的解释：MSE 只保留门控 Fisher 信息的中位数 11%。ridge、早停、EM 初始化都救不回来；只用 MSE 训练门控（专家固定为真值）时，超额是同样用真专家的 CE 门控的 9–17 倍，即 ID 监督学生的约 4–7 倍。用似然（EM/条件 NLL）训练。
- **EM 局部最优与退化分量：** 普通 k-means++ 单次命中 ML 盆地的概率约 0.23；K 偏大时会出现贴着协方差下限的退化分量，并把后续微调带崩。多起点 + 按训练似然选择。
- **Bayes 风险的 MC：** 在分离良好的 bank 上，朴素 MC 会悄悄落到已证明的下界以下；改用有界权重的 IS 或分层估计。两两辨识代价很小时直接存 ID 本身，不要存 R_oracle + ID（双精度会丢失）。
- **截断均匀先验上的等宽中点 bank** 只按 K^{−4} 收敛；要精确就用 Gauss–Legendre 节点。
- **长 context 的稠密精度矩阵** 在 L=4096 时含约 280 万个次正规数，GEMM 慢 45 倍；flush-to-zero 或改用 Kalman bank。
- **量化数据的常值窗口**（ETT 上 1–16%）在任何连续位置–尺度模型下概率为 0；PIT/覆盖率要对平局做一致处理。
- RevIN 式逐窗口标准化会破坏 Gaussian 先验假设。用 P3 的等变版本做参照。
- 周期核是线谱：谱速率公式不适用，需单独处理。
- 原型所有机制均值为零：`exact_gate_coefficients` 省略了线性项，推广到非零均值时必须补上。
- 文档的 6 倍 SE 检查很宽松：比较预测器用配对差的 SE，同一测试集上 SE 可小一个数量级。
- 多个 agent 共享机器时限制 BLAS 线程（`OPENBLAS_NUM_THREADS`），并让每个 agent 只写自己的目录。
