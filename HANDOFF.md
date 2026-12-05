# HANDOFF：时间序列可预测性——严格验证 + RSI（递归自我改进）研究闭环

> **给接手 agent 的启动指令（复制粘贴即可）：**
> “Read `HANDOFF.md` in full, then `rsi/RSI_DESIGN.md`, `rsi/seed/SEED_PROPOSITIONS.md` and `rsi/ledger.json`. Sync the repo (§0), triage what is already done (§2.3), then execute the work queue (§5) under the RSI protocol (§4). Report in Chinese (§6).”
> 也可直接调用本仓库自带的 agent 定义：`.claude/agents/forecastability-rsi.md`。

- 仓库：`lgou-splunk/ts-forecasting`
- 分支：`claude/peaceful-lamport-55zgel`（原会话在此持续推送）
- 本文件写于：2026-12-05 05:30 UTC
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
python rsi/seed/equivariant_bayes.py          # 期望：RevIN 0.7246 > 等变 Bayes 0.7068 > oracle 0.6099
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
| R_Bayes（控制变量估计器，4.2M 条历史） | **0.608656 ± 0.000021**（我的 10⁶ 条 MC 0.60848±0.00041；文档自报 0.609905±0.00245，均一致） |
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

### 2.2 Round 0 种子命题（数值支持，证明待定稿）

详见 `rsi/seed/SEED_PROPOSITIONS.md`，脚本与输出在 `rsi/seed/`。

| ID | 命题 | 关键数值 |
|---|---|---|
| P1 | R_Bayes 的**初等闭式夹逼界**（Bhattacharyya 系数 + Gaussian 二次矩），K=2 时退化为附录 A.4 | 0.5898 ≤ 0.6085 ≤ 0.6320 < R_lin=0.7739 |
| P2 | 学生超额风险 = 专家项 + 门控项；门控项 ≤ χ²(q‖w)·Σw_k‖h_k−m‖² | 专家项 0.00248 > 门控项 0.00169；χ² 界仅松 1.3× |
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

**B. RSI round 1：4 个实现者 + 4 个验证者 + meta-critic。** 目录 `rsi/round_01/<item>/`，验证者写在 `<item>/verify/`，meta 写在 `rsi/round_01/META_REVIEW.md`。

| item | 内容 |
|---|---|
| `idfree`（R03） | 部分结果见下表（待验证者确认） |
| `realdata`（R02） | ETT 四数据集 × 7 列；等变 Bayes、RevIN、OLS、朴素基线；empirical-Bayes 重估 π；扩展 bank；覆盖率 |
| `theory`（R04/R08/R02） | P1/P2 正式证明与 ≥300 个随机实例的证伪测试；Chernoff-α 与加权 C–S 收紧；合成→真实迁移不等式（Hölder+Rényi） |
| `scaling`（R09/R07/R10） | 连续先验求积 vs K 点 bank、K(L) 与 Jeffreys 体积；Kalman 滤波器组 = MMAE/IMM 结构的 Bayes 预测器与 O(KL²) 对比 |

`idfree` 的部分结果（24k 训练，2×10⁵ 配对测试）：

| 方法 | 超额 MSE（相对 Bayes） | 备注 |
|---|---|---|
| ID 监督（原型方法） | 0.00413 ± 0.00016 | |
| 生成式 plug-in（零均值） | 0.0024 | 1718 参数 |
| **无 ID 的联合 GMM-EM + GMR** | **0.00294 ± 0.00013** | ARI 0.86 |
| 端到端 MSE（随机初始化） | 0.059 | 训练 MSE 低于 Bayes，过拟合 |

初步结论：**特权 ID 不是必要的；生成式无监督路线反而更好**。

### 2.4 协调规则（避免与原会话重复/冲突）

- **所有权。** 原会话负责：验证 workflow + RSI round 1 + 报告 v1。你负责：**round ≥2、GPU 轨道（§5 Track G）、最终报告 v2**。
- **目录。** 不要修改 `verification/` 与 `rsi/round_01/` 下原会话的文件。你的产出写到 `rsi/round_02/`、`rsi/round_03/` … 与 `gpu/`。
- **分支。** 在 `rsi-gpu` 上工作。原会话完成后（出现 `rsi/round_01/META_REVIEW.md` 与各 `verification/*/check/`），把 `claude/peaceful-lamport-55zgel` merge 进来。
- **round 1 未完成时。** 先做不依赖它的 Track G（G1、G2、G4）。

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

1. **Critique（批评）。** 至少 4 个视角：数学严谨、统计、文献新颖性、真实数据有效性、实现。读 ledger、上一轮 META_REVIEW 和最新结果，产出带 VOI（1–5）与成本（1–5）的问题。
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

- 真实 test 每轮只读一次；记录所有候选先验与结果。
- 比较预测器时一律用同一测试集上的**配对 SE**；报告 ≥3 种子的方差。
- 数值吻合 ≠ 证明；6 倍 SE 检查只用于发现实现错误。
- 不提交数据集（`.gitignore` 已忽略 `*.csv`）；大模型权重与缓存放仓库外。
- 不在 commit/代码/报告中写入任何模型标识；不泄露个人信息到外部服务。

---

## 5. 工作队列（按信息价值排序）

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

- 无 ID，在原型先验上训练（含水平/尺度增强）。参数 10k–10M，数据 1e5–1e8 窗口。
- 测量 Bayes gap 随参数、数据、context 的缩放。对照组：
  - 2023 参数门控模型、无 ID 的 GMM-EM（样本效率极高）、生成式 QDA 门控（逼近项比 CE 门控低约 33%）；
  - 已有参照点：无 ID MLP 0.6561（19.7k 参数、24k 轨迹）、YW-AR(4) 0.7255。
- 留出机制测试：训练时去掉 1 个机制，测试其上的 gap。错配族测试：AR φ=0.5/0.95、周期 7/12、随机游走、t 噪声等。
- **成功标准：** 缩放曲线；“结构化闭式模型 vs 通用 Transformer” 的样本效率比；留出/错配上的失败模式清单。

**G3　真实数据大规模评估 + 可微先验学习（R02，Loop B 主战场）**

- **数据：** GIFT-Eval（HF `Salesforce/GiftEval`）、Chronos benchmark（HF `autogluon/chronos_datasets`）、ETT/Electricity/Traffic 等。
- **评估：** 短中 context（L=16…512）下比较等变闭式 Bayes（原型 bank 与扩展 bank）、seasonal naive、AutoETS/ARIMA、TSFM（G1 同一批）。
- **先验学习：**
  - (i) EM 重估 π；
  - (ii) torch 对 π logits 与核超参经闭式预测器反传，最小化验证 MSE/CRPS；
  - (iii) 用 Loop B 迭代加机制。
- **闭环验证：** 用学到的先验生成合成数据训练 G2 学生，在真实 test 上与原型先验训练的学生对比。这是“可解先验能否改进合成数据设计”的直接检验。
- **成功标准：** 学到的先验在 ≥2 个数据源的真实 test 上，对原型先验有配对显著改善（MSE 与 CRPS）；并给出“真实误差 = 先验错配 + 学生逼近”的分解表。

**G4　长 context 与连续参数（R07/R09/R10）**

- GPU 向量化的 Kalman 滤波器组（MMAE/IMM），L 到 8192。
- 连续先验（AR 系数、频率）的求积 bank；所需 K 随 L 的缩放 vs Jeffreys 体积（预测 AR∝L^{1/2}、频率∝L^{3/2}）。
- 非 Markov 核（RBF、局部周期）的状态空间近似误差。
- 趋势先验改为固定物理时间单位（原型 t/(L−1) 会随 L 改变先验）。
- **成功标准：** 时间/内存 vs L 曲线；K(L) 经验律与理论对照；推荐的长 context 架构。

### Track T：理论定稿

- **T1　P1：** 正式证明；随机实例证伪（若 round 1 theory 未完成）；收紧下界（加权 Cauchy–Schwarz）和上界（Chernoff-α）。
- **T2　P2：** 证明，并回答“小 ΔCE 是否控制门控项”（给条件或反例）。提出并实证“按专家分歧加权的门控损失”。
- **T3　P3（已更正为 1/Q 倾斜规则）：** 剩余工作：
  - 最小风险等变 = 右 Haar 广义 Bayes 的精确引用与条件（Hora & Buehler 1966；Berger 1985 §6；Eaton 1989），注意必须是对**不变损失**的广义 Bayes；
  - proper-prior 版本；
  - 白噪声幻觉的理论解释与修正（倾斜已把 1.29 降到 1.21，RevIN 为 1.18）；
  - 红队发现 ETTh1 上倾斜与否差别很小，真实数据增益主要来自别处。
- **T4　P4：** 基于 Szegő 定理的定理陈述（谱密度有界且远离 0）；线谱（周期核）情形的多项式速率；用于 L 扫描（R10）。
- **T5　** 合成→真实迁移不等式（Hölder + Rényi）在真实数据上的可计算版本。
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
- **端到端 MSE 训练 MoE 会过拟合或陷入坏局部最优**（24k 样本时 test 超额 0.059）。需要正则化、更多数据、EM 初始化或预测加权门控。
- RevIN 式逐窗口标准化会破坏 Gaussian 先验假设。用 P3 的等变版本做参照。
- 周期核是线谱：谱速率公式不适用，需单独处理。
- 原型所有机制均值为零：`exact_gate_coefficients` 省略了线性项，推广到非零均值时必须补上。
- 文档的 6 倍 SE 检查很宽松：比较预测器用配对差的 SE，同一测试集上 SE 可小一个数量级。
- 多个 agent 共享机器时限制 BLAS 线程（`OPENBLAS_NUM_THREADS`），并让每个 agent 只写自己的目录。
