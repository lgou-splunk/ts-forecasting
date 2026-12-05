# 时间序列可预测性：完整假设、推导与 AI 审阅交接

版本：v1.0，2026-12-04。语言：中文，保留必要英文术语。

用途：把本轮讨论从“什么动力学可预测”，到 Simulator 分类、可解生成先验、闭式预测器和最小模型验证，整理为可独立审阅的材料。文末提供明确的开放问题、给另一位 AI 的审阅任务，以及实际运行的完整原型源码和结果摘要。

本文不把标准概率论、GP 条件推断和 mixture-of-experts 结构包装成学术首创。需要审阅的是推理是否正确、假设是否充分、边界是否诚实，以及这个组合框架是否足以形成有价值的后续研究。

## 阅读导航与结论状态

- 第一部分：根本定义、基础命题、反例，以及 Simulator 的数学分类。
- 第二部分：当前最完整的“synthesis → pattern → prediction → training → validation”构造，含证明和实际结果。
- 第三部分：仍然卡住的问题、优先级和可直接交给另一位 AI 的审阅 prompt。
- 附录 A：隐藏动力学符号的 AR 例子与有限历史误差界。
- 附录 B：原始论文和官方材料。
- 附录 C：完整可运行代码、依赖版本和本次记录的结果。

| 结论 | 当前状态 | 不应被扩大的含义 |
|---|---|---|
| 条件均值是平方损失下的最优点预测 | 有完整概率论证明 | 不等于所有目标/损失都应预测均值 |
| 固定高斯机制可解析条件化 | 已在明确正定性与观测条件下证明 | 不等于所有非线性 Simulator 都是 GP |
| 有限高斯机制混合的最优均值是门控线性专家 | 已证明函数类包含性 | 未证明全局最少参数或真实数据最优 |
| 已拟合线性模型的风险可由已知总体矩直接算出 | 已证明；本原型完成浮点求值 | 对未知真实部署分布没有同样的现成证书 |
| 小型门控模型接近本先验的 Bayes 参考值 | 单次训练和独立测试的数值结果 | 不是多随机种子、跨域或分布外保证 |
| 该方法能指导通用 TSFM 数据设计 | 研究方向，尚待建立外部有效性 | 不能由 toy example 直接推出 |
| 现有 Simulator 全部完成源码审计 | 没有完成 | 尤其 Simons 底层生成族明细仍有证据缺口 |

### 给审阅者的核心问题

这条链路在选定可解先验内已经闭合。最需要挑战的是：我们是否只是重新写出了一个已知先验下的 Bayes 解？怎样使这种可解性真正帮助选择合成数据，并改善未知机制与现实分布上的预测？请把“公式正确”和“研究价值成立”分开审阅。

## 第一部分：从根本定义到动力学与 Simulator

### A1. 研究目标与术语

给定历史信息 H、未来目标 Y、预测步长 h 和损失函数，讨论可预测性。H 可以包括已观察的通道和明确允许的已知未来协变量，但不能暗中包含未来目标或未来创新。

需要区分：

1. 完美可预测：给定 H 后，Y 几乎处处唯一。
2. 有点预测收益：平方损失下，读取 H 比预测已知边际均值更好。
3. 有概率预测收益：历史改变未来条件分布，即使不改变条件均值。
4. 有实际价值：收益足以满足误差、延迟与成本要求。

同一序列可能只能预测波动率，无法改善均值；也可能短期可预测而长期没有有用收益。可预测性不是脱离损失、输入和 horizon 的单一标签。

### A2. 平方损失下的必要充分判据

假设 E[Y²] 有限。令 m(H)=E[Y|H]。对任意预测器 g：

$$Y-g(H)=(Y-m(H))+(m(H)-g(H)).$$

条件于 H，第一项均值为零，所以交叉项期望为零：

$$E[(Y-g(H))^2]=E[\operatorname{Var}(Y|H)]+E[(g(H)-m(H))^2].$$

因此：

$$\boxed{R_H^*=E[\operatorname{Var}(Y|H)].}$$

以边际均值为 baseline，总方差公式进一步给出：

$$\boxed{R_0-R_H^*=\operatorname{Var}(E[Y|H]).}$$

所以，点预测严格有收益，当且仅当条件均值不是几乎处处的常数。完美预测要求更强：

$$\operatorname{Var}(Y|H)=0\quad\text{几乎处处。}$$

若与一个已经读取部分信息 G 的 baseline 比较，G⊆H，则：

$$R_G^*-R_H^*=E[(E[Y|H]-E[Y|G])^2].$$

这也是后续讨论多变量输入和协变量收益时的统一基准。

### A3. 确定性动力学：什么条件使历史唯一决定未来

写成状态与观测：

$$Z_{t+1}=F_\theta(Z_t),\qquad X_t=G_\theta(Z_t).$$

把允许的初态和参数统称为 ω，历史映射为 H(ω)，目标未来为 Y(ω)。存在对所有允许机制都正确的预测函数，当且仅当：

$$\boxed{H(\omega_1)=H(\omega_2)\ \Longrightarrow\ Y(\omega_1)=Y(\omega_2).}$$

必要性：相同输入无法同时输出两个不同未来。

充分性：如果每个历史对应的未来唯一，直接把该未来定义为预测函数即可。

这一命题要求所有允许初态；随机风险为零的命题只要求几乎处处。可观测性是把这个条件落实到具体状态方程的一种工具。恢复所有隐藏状态是充分条件，但不一定必要，只需恢复影响目标未来的部分。

### A4. 约束决定外推是否可辨识：多项式与周期例子

若序列来自次数不超过 d 的多项式，d+1 个不同时间点的无噪观测可唯一确定未来。证明：两个候选多项式之差次数≤d，却有 d+1 个根，只能恒为零。

线性趋势可直接写成：

$$X_{t+1}=2X_t-X_{t-1}.$$

但不限制次数时，给定历史 t=0,…,n，若 p(t) 符合历史，则：

$$q(t)=p(t)+c\prod_{i=0}^{n}(t-i)$$

同样符合全部历史，而：

$$q(n+1)-p(n+1)=c(n+1)!.$$

所以，即使只允许光滑、解析的多项式，也不能在不限制复杂度的情况下由有限历史保证外推。

对固定已知频率 ω：

$$X_t=A\cos(\omega t)+B\sin(\omega t)$$

由三角恒等式可得：

$$\boxed{X_{t+1}=2\cos\omega\,X_t-X_{t-1}.}$$

两个精确历史值足以递推，但这不是未知频率、噪声或频率漂移情形下的同一保证。

### A5. 加性创新：什么非线性动力学有一步预测收益

设状态 Zt 已由历史确定，f 已知：

$$X_{t+1}=f(Z_t)+\epsilon_{t+1},\qquad E[\epsilon_{t+1}|H_t]=0.$$

令 σ²=E[ε²]，允许条件方差随状态变化。则：

$$E[X_{t+1}|H_t]=f(Z_t),\qquad R^*=\sigma^2.$$

交叉协方差为零，故：

$$\operatorname{Var}(X_{t+1})=\operatorname{Var}(f(Z_t))+\sigma^2.$$

得到：

$$\boxed{\operatorname{Skill}
=\frac{\operatorname{Var}(f(Z_t))}
{\operatorname{Var}(f(Z_t))+\sigma^2}.}$$

只有在实际访问到的状态分布上 Var(f(Zt))>0，才相对边际均值有严格增益。函数在别的状态上非恒定，不足以保证当前任务有收益。

若想达到至少 γ 的相对 MSE 改善：

$$\operatorname{Var}(f(Z_t))\ge\frac{\gamma}{1-\gamma}\sigma^2.$$

这只是一阶条件均值推导。对有噪非线性系统，一般不能把多步条件均值写成 f 的反复代入，因为 E[f(X)] 通常不等于 f(E[X])。

### A6. 稳定性、确定性与可预测性必须分开

平稳 AR(1)：

$$X_{t+1}=aX_t+\epsilon_{t+1},\quad |a|<1,\quad \operatorname{Var}(\epsilon)=q$$

在参数与当前状态已知时：

$$\hat X_{t+h}=a^hX_t,\qquad
R_h^*=\frac{q}{1-a^2}(1-a^{2h}),\qquad
\operatorname{Skill}_h=a^{2h}.$$

确定性系统也可能放大观测误差。若 Xt+h=2^hXt，而给定观测后 Xt 的条件方差为 δ²，则最小条件 MSE 恰为 4^hδ²。对绝对 RMSE 容忍度 ε，预测期限满足 h≤log(ε/δ)/log2。这不是与某个非平稳边际 baseline 比较得到的相对收益期限。

稳定的独立白噪声没有历史均值预测收益；已知精确初态的不稳定确定性系统却能精确演算。因此稳定性不是单独的必要充分判据。

### A7. 零协方差不等于没有非线性预测信息

这是对第二部分“最优线性风险证书”的一个重要限制，而且在有限高斯混合内部就能构造反例。

设两类机制各以 1/2 概率出现，ε~N(0,σ²) 独立：

- 第一类：x~N(0,1)，y=x+ε。
- 第二类：x~N(0,4)，y=−x/4+ε。

总体均值为零，而：

$$\operatorname{Cov}(x,y)=\tfrac12(1)+\tfrac12(-1)=0.$$

所以最优线性预测为零，没有线性增益。但机制后验：

$$w_1(x)=\frac{N(x;0,1)}{N(x;0,1)+N(x;0,4)}$$

随 x 变化，条件均值：

$$E[y|x]=x\left(\frac54w_1(x)-\frac14\right)$$

并非恒零。因此其 Bayes 点预测严格有收益。

这个反例说明：固定联合高斯下，“交叉协方差非零”是完整判据；对高斯混合，它只能构成一个线性收益证书。

### A8. Simulator 的分类与证据边界

前一轮 survey 核对了原论文、附录和官方文档。这里保留与推导直接相关的分类，完整来源见附录 B。

| 来源 | 生成原理 | 本研究使用的数学接口 |
|---|---|---|
| KernelSynth/Chronos [S01] | 随机 GP 核组合 | 固定核时的条件高斯分布 |
| ForecastPFN [S02] | 趋势、季节与乘性扰动 | 有限函数结构与噪声矩 |
| TimesFM 原始配方 [S03] | ARMA、趋势、正弦/余弦组合 | 递归过程和基函数 |
| Freq-Synth [S04] | 基频及谐波池 | 频率辨识、相位误差 |
| TimePFN/LMC-Synth [S05] | GP 潜函数线性混合 | 多变量联合协方差 |
| CauKer [S06] | GP 根过程经 DAG 非线性传播 | 时间结构与静态变换的区分 |
| TempoPFN [S07] | GP、SDE、事件与增强混合 | 可解子类与完整管线的边界 |
| Chronos-2 [S08] | 基础生成器加同时刻/跨时刻多变量构造 | 条件信息与输入角色 |
| Timestral [S09] | 多类时间模式和跨变量依赖 | 先验设计框架；完整生成算法未获 |
| Simons [S10] | 官方披露 17 族及协变量课程 | 本轮未完成各族源码核验 |
| TimeSynth [S11] | 谐波、GP、AR、CAR、NARMA 等 | 传统动力学原语 |

不能把包装项目数量当作独立先验数量：OU、其离散采样的高斯 AR(1) 与指数协方差 GP 可以描述同一过程。另一方面，同样“像周期”的轨迹，可能是固定频率，也可能是相位漂移或局部周期，远期风险不同。

下一部分据此选一个有意受限的可解模型族。它是为验证推理而构造的，不是声称复现以上任一项目的全部生成器。

## 第二部分：当前闭合 formulation 与已运行原型

以下保留当前构造的完整假设、公式、训练协议及结果。阅读时请特别区分“条件分布的有限表达式”“总体风险积分”和“有限训练的数值结果”。

### 1. 我们要闭合什么

完整链路为：

    机制族与参数先验
      → 有限窗口的联合分布
      → pattern 的统计表示
      → 只根据历史的机制后验
      → 未来条件分布
      → 最优预测与风险
      → 小模型的训练目标
      → 合成数据上的实现验证

闭合的关键是先限制模型族。本篇选用“有限个高斯生成机制的混合”。在这个族内，生成函数、条件密度、条件均值和条件协方差都是有限表达式；总体最优线性风险也是闭式矩阵表达式。

对于多个机制混合后的总体 Bayes 风险，一般仍需对历史积分。本篇明确保留这个积分，不把 Monte Carlo 估计说成 elementary closed form。我们同时提供不需要该积分的风险上下界，以及训练完成后线性模型的解析风险计算。

### 2. 生成假设：有限高斯机制先验

固定历史长度 L、未来长度 M，整段窗口为 X∈R^(L+M)。

首先选择机制：

$$Z\sim\operatorname{Categorical}(\pi_1,\ldots,\pi_K).$$

再生成整段序列：

$$\boxed{X=\mu_Z+G_Z\xi,\qquad \xi\sim N(0,I),\qquad G_ZG_Z^\top=\Sigma_Z.}$$

所以：

$$X\mid Z=k\sim N(\mu_k,\Sigma_k).$$

这里的 Z、核参数和静态结构是机制元数据；随机向量 ξ 提供实际随机性。预测器只读历史部分，不读取 ξ、未来观测或测试时的 Z。

按历史 x 与未来 y 分块：

$$
\mu_k=
\begin{bmatrix}\mu_{x,k}\\\mu_{y,k}\end{bmatrix},
\qquad
\Sigma_k=
\begin{bmatrix}
C_k&B_k^\top\\
B_k&D_k
\end{bmatrix}.
$$

假设 Ck 正定。本原型在每个机制中加入正的观测噪声，保证这一条件。

#### 2.1 “pattern”在这里是什么

pattern 不是先画曲线再给出的主观类别，而是由机制 k 规定的均值、时间协方差和参数结构。相同 pattern 可以产生无数随机轨迹。

| Pattern 原语 | 一种高斯表达 | 重要限制 |
|---|---|---|
| 随机趋势 | Xt=a+bt+εt，a,b 为高斯系数 | 时间单位及系数先验固定 |
| 周期 | Xt=a cos(ωt)+b sin(ωt)+εt | 此处使用高斯系数、固定频率 |
| AR/采样 OU | Cov(Xt,Xs)=\(a^{\lvert t-s\rvert}\) 加观测噪声 | 平稳初始化、固定参数 |
| 局部平滑 | RBF 协方差 | 有限 context 与相关长度决定远期收益 |
| 局部周期 | 周期核×RBF 包络 | 周期结构可随时间失去相关 |
| 多变量潜因子 | Xt=AFt+εt，F 为高斯过程 | 固定 A，允许跨通道协方差 |
| 白噪声 | Σ 为对角阵 | 已知均值后没有历史点预测信息 |

有限 Gaussian Fourier 基和实际 Freq-Synth 的振幅/相位先验不是同一个分布；相似 pattern 标签并不等于相同生成先验。演示的周期核是 cos 核，也不冒充 KernelSynth 的 ExpSinSquared 核。

#### 2.2 与 state-space dynamics 的关系

例如高斯线性系统

$$S_{t+1}=AS_t+\eta_{t+1},\quad X_t=CS_t+\epsilon_t$$

在高斯初态与独立高斯创新下，任意有限窗口均联合高斯，所以可先由状态方程求出 μ、Σ，再进入同一链路。

非线性 DAG、非高斯振幅先验和一般 SDE，不一定具有这个闭合性质。标准 Markov switching linear-Gaussian 系统可在条件于完整 regime 路径后展开为高斯混合，但路径数通常指数增长；本原型没有声称用很小 K 精确覆盖这类系统。

### 3. 已知机制时：从方程得到一个线性专家

令残差

$$e_k=y-\mu_{y,k}-B_kC_k^{-1}(x-\mu_{x,k}).$$

计算：

$$\operatorname{Cov}(e_k,x\mid Z=k)=B_k-B_kC_k^{-1}C_k=0.$$

因为联合高斯，零交叉协方差意味着 e 与 x 独立。于是

$$\boxed{y\mid x,Z=k\sim N(m_k(x),S_k)}$$

其中

$$\boxed{m_k(x)=A_kx+b_k,\quad A_k=B_kC_k^{-1},\quad b_k=\mu_{y,k}-A_k\mu_{x,k}}$$

$$\boxed{S_k=D_k-B_kC_k^{-1}B_k^\top.}$$

这是一个已知参数、只读取历史的最优线性专家。它不知道未来创新项。

若损失为未来 M 步的平均平方误差：

$$\ell(y,\hat y)=\frac1M\|y-\hat y\|^2,$$

已知机制 ID 的总体 oracle 风险为

$$\boxed{R_{\rm oracle}=\frac1M\sum_k\pi_k\operatorname{tr}(S_k).}$$

这是闭式表达式。oracle 额外知道测试机制 ID，只用作信息更充分时的参考下限。

### 4. 未知机制时：从历史辨识 pattern

由 Bayes 公式：

$$w_k(x)=P(Z=k\mid x)=\frac{\pi_kN(x;\mu_{x,k},C_k)}{\sum_j\pi_jN(x;\mu_{x,j},C_j)}.$$

写成 softmax：

$$
\boxed{
w_k(x)=\operatorname{softmax}_k\left[
\log\pi_k-\frac12\log|C_k|
-\frac12(x-\mu_{x,k})^\top C_k^{-1}(x-\mu_{x,k})
\right].
}
$$

这里的 pattern recognition 是一个明确的似然比较，不需要另行假设一个无法解释的 embedding。

单条轨迹可能无法确定唯一机制；后验权重保留这种歧义。知道哪种机制最可能，与已经确定该机制，不是同一件事。

### 5. 从 pattern 后验到 prediction：完整闭式预测函数

对机制积分（此处是有限求和）：

$$\boxed{p(y\mid x)=\sum_{k=1}^K w_k(x)N(y;m_k(x),S_k).}$$

因此：

$$\boxed{
m(x)=E[y\mid x]=\sum_{k=1}^K w_k(x)(A_kx+b_k).
}$$

这是整条推理链的中心公式：历史决定机制权重，每个机制给出一个预测，最终预测对它们加权。

#### 最优性的证明

对任意读取同样历史的预测器 g：

$$y-g(x)=(y-m(x))+(m(x)-g(x)).$$

由于 E[y−m(x)|x]=0，交叉项取期望为零。因此：

$$\boxed{
R(g)=R_{\rm Bayes}+\frac1M E[\|g(x)-m(x)\|^2].
}$$

所以 m(x) 是平方损失下的最优预测。这个结论是对指定生成分布的证明，而不是对任何真实数据分布的保证。

#### 条件不确定性的闭式表达

$$
\boxed{
V(x)=\operatorname{Var}(y\mid x)
=\sum_k w_k(x)\left[S_k+(m_k(x)-m(x))(m_k(x)-m(x))^\top\right].
}
$$

第一部分是机制内的不确定性，第二部分是尚未辨识机制的代价。

$$R_{\rm Bayes}=E_x[\operatorname{tr}(V(x))/M].$$

注意：V(x) 闭式，不代表对混合历史分布的积分也一定有初等闭式。

又因为 E_x[w_k(x)]=πk：

$$\boxed{
R_{\rm Bayes}
=R_{\rm oracle}+\frac1M E_x\!\left[\sum_k w_k(x)\|m_k(x)-m(x)\|^2\right].
}$$

这清楚区分了预测机制本身的随机性与有限历史的辨识代价。

### 6. 它对应什么最小模型

展开门控的二次型：

$$
-\frac12(x-\mu_{x,k})^\top C_k^{-1}(x-\mu_{x,k})
=x^\top Q_kx+q_k^\top x+c'_k.
$$

因此，最优预测函数恰好属于以下模型类：

$$
\phi(x)=[1,x_i,x_ix_j\ (i\le j)],
$$

$$
\boxed{
g(x)=\sum_k\operatorname{softmax}_k(W^\top\phi(x))(A_kx+b_k).
}
$$

也就是“二次特征 softmax 门控＋线性专家”。

这证明该模型类足以表达本模型族的最优条件均值；不需要通过增加 Transformer 层数来猜测表达能力。它不是对参数个数全局最小性的证明，也不排除其他架构同样适合。

#### 两条建模路线

1. 已知生成机制：由 μ、Σ 直接计算门控和专家，无需训练，作为参考预测器。
2. 希望模型从合成数据学习：拟合同一函数类，再检查它与参考预测器的误差。

第二条还需要有限样本和优化验证，不能用第一条的表达能力结论直接替代。

### 7. 如果要求总体风险也完全闭式：从最小线性模型开始

将混合分布的均值记为

$$\bar\mu_x=\sum_k\pi_k\mu_{x,k},\quad \bar\mu_y=\sum_k\pi_k\mu_{y,k}.$$

总体历史协方差与未来—历史交叉协方差为

$$
\bar C=\sum_k\pi_k[C_k+(\mu_{x,k}-\bar\mu_x)(\mu_{x,k}-\bar\mu_x)^\top],
$$

$$
\bar B=\sum_k\pi_k[B_k+(\mu_{y,k}-\bar\mu_y)(\mu_{x,k}-\bar\mu_x)^\top].
$$

未来总体协方差：

$$
\bar D=\sum_k\pi_k[D_k+(\mu_{y,k}-\bar\mu_y)(\mu_{y,k}-\bar\mu_y)^\top].
$$

这些是全方差与全协方差公式，不要求混合后仍是高斯。

最优仿射预测器为

$$\boxed{
g_{\rm lin}(x)=\bar\mu_y+\bar B\bar C^{-1}(x-\bar\mu_x).
}$$

其总体风险恰为

$$\boxed{
R_{\rm lin}=\frac1M\operatorname{tr}(\bar D-\bar B\bar C^{-1}\bar B^\top).
}$$

忽略历史、只预测总体均值的 baseline 风险为

$$R_0=\operatorname{tr}(\bar D)/M.$$

所以：

$$\boxed{
R_0-R_{\rm lin}
=\frac1M\operatorname{tr}(\bar B\bar C^{-1}\bar B^\top).
}$$

这给出无需训练即可计算的“存在一个极小线性模型能够改善预测”的证书。

并且：

$$\boxed{R_{\rm oracle}\le R_{\rm Bayes}\le R_{\rm lin}\le R_0.}$$

如果线性增益为零，不能据此断定混合机制完全不可预测；非线性门控仍可能利用高阶信息。若 K=1，则 Gaussian 情形下 RBayes=Rlin。

#### 7.1 不仅能证明存在，还能计算训练完成后的线性模型风险

设拟合得到 ĝ(x)=Âx+b̂。令 A= B̄ C̄⁻¹，并定义

$$d=\hat b+\hat A\bar\mu_x-\bar\mu_y.$$

由于线性投影残差与任意仿射历史函数正交：

$$\boxed{
R(\hat g)=R_{\rm lin}
+\frac{\|d\|^2+
\operatorname{tr}[(\hat A-A)\bar C(\hat A-A)^\top]}M.
}$$

这个等式对高斯混合分布也成立。已知生成分布和训练后的系数时，实际线性模型的总体风险可以直接计算，不需要用测试集来猜。

这也是本原型最强的闭合点：生成分布已知 → 最优线性风险已知 → 拟合后参数已知 → 拟合模型的总体风险可算。

### 8. 合成数据与训练目标怎么选

#### 8.1 数据

每个样本独立生成：

    抽机制 Z → 抽独立 Gaussian 随机量 → 生成完整窗口
      → 输入只取过去 x → 监督目标取未来 y

训练集与测试集使用独立随机流和独立轨迹，没有从同一长轨迹抽出重叠窗口分别放入训练与测试。

保留 Z 用于诊断及小门控模型的训练，但不作为测试预测输入；也不对整段窗口使用会在预测时无法获得的未来统计量做归一化。

#### 8.2 136 参数的最小训练基线

用普通最小二乘拟合 16 个历史值到 8 个未来值的仿射映射，参数数为 (16+1)×8=136。训练只需要 (x,y)，不使用机制标签。

其 population 目标的解就是上一节的解析最优线性模型。只要样本矩收敛且 C̄ 正定，样本矩得到的系数也收敛到该解；有限样本风险则使用 7.1 节直接计算。

#### 8.3 2023 参数的门控模型

本原型另训练一个较小的非线性对照：

- 特征数：1+16+16×17/2=153。
- 7 类 softmax 门控：153×7=1071 个参数。
- 7 个仿射专家：7×17×8=952 个参数。
- 合计：2023 个参数。

训练利用合成器提供的机制 ID：
- 门控用 (x,Z) 的交叉熵训练，输入只有 x。
- 第 k 个专家在 Z=k 的训练样本上用普通最小二乘拟合 (x,y)。
- 推断时没有 Z，使用模型从 x 算出的软权重。

对任意机制后验预测 q，交叉熵与最优后验的差是

$$E[-\log q(Z|x)]-H(Z|x)=E_x[D_{\rm KL}(w(x)\|q(x))]\ge0.$$

因此，在 population、充分优化和合适的正则化极限下，门控目标对应真实后验；专家目标对应条件线性均值；组合后对应第 5 节的 Bayes 预测。

代码使用微小 L2 正则和有限迭代，有限样本结果不宣称精确达到上述极限。这也不是普通 TSFM 自监督训练的复现：它是一个主动使用合成机制元数据的验证原型。

### 9. 实际运行设置

- 7 个机制等权混合：white、正 AR/采样 OU、负 AR、周期、局部周期、RBF、随机线性趋势。
- 历史 L=16，未来 M=8。
- 观测噪声方差为 0.1，另有明确计入协方差的数值稳定项 1e−10。
- 周期为 8；AR 系数分别为 ±0.85；RBF 长度尺度为 3；局部周期包络长度尺度为 12。
- 随机趋势为 Gaussian 截距和斜率，协方差 0.6+0.4 t_scaled s_scaled。
- 训练 24,000 条独立轨迹；测试 20,000 条独立轨迹。
- 随机种子 20261204。
- 趋势时间尺度在本演示中按固定 L 定义；本次没有据此对不同 L 作公平比较的结论。
- 误差为 8 个未来位置的平均 MSE，标准误以独立轨迹为单位计算。

以上是可复现实验设定，不是现实时间序列分布的估计，也不是某个现有模型的公开训练配方。

### 10. 结果

| 预测器 | 解析总体风险 | 独立测试 MSE | 测试标准误 |
|---|---:|---:|---:|
| 忽略历史，只预测均值 | 1.049333 | 1.051700 | 0.006863 |
| 已知先验的最优线性公式 | 0.773920 | 0.770755 | 0.005371 |
| 合成数据训练的线性模型（136 参数） | 0.774608 | 0.771364 | 0.005376 |
| Bayes 混合预测公式 | — | 0.602353 | 0.004722 |
| 合成数据训练的门控专家（2023 参数） | — | 0.606163 | 0.004767 |
| 额外获得机制 ID 的 oracle | 0.588321 | 0.582482 | 0.004605 |

表中“解析总体风险”来自公式；Bayes 行保留对历史的积分，因此只给该积分的数值估计。测试 MSE 来自独立未来实现，两者不应被要求逐位相等。

Bayes 总体风险的历史积分估计为 0.609905，该估计的 Monte Carlo 标准误为 0.002452。这不是一个新的初等闭式数值。

已拟合线性模型的解析总体风险为 0.774608281，相对最优线性的有限样本代价为 0.000687962。在指定的真实生成分布下，它相对均值 baseline 的解析改善为 26.1809%。这里的数值是风险恒等式的浮点求值，不依赖测试 MSE 来认定收益。

门控模型的参数数为 2023；测试输入不含机制 ID。它是一个小规模合成任务上的结果，不用于推断大规模真实任务上必然同样有效。

Bayes 条件均值与学生之间的平均平方差，是风险分解中的逼近项。门控学生在测试历史上的该估计为 0.004081；线性学生为 0.168768。这是“线性模型已利用平均协方差，但尚未充分利用机制识别”的可量化例子。

#### 数值检查

- 已知均值 baseline、最优线性公式、已知机制 oracle，以及拟合线性模型的测试风险，均在实现检查采用的六倍 Monte Carlo 标准误范围内符合解析值。
- Bayes 实现满足“误差平方期望=条件方差”的数值一致性检查。
- 对两个学生，检查了 excess-risk 恒等式。
- 二次门控展开和直接 Gaussian likelihood 后验的最大权重误差为 5.55e-15。
- 门控交叉熵梯度通过方向导数检查；最终优化器按相对目标变化阈值正常停止，共 624 次迭代。
- 只含白噪声机制的独立负控制，其 Bayes 均值严格为零，参考 MSE 为 1.1（另加 1e−10 稳定项）。

六倍标准误是发现实现错误的宽松数值检查，不是逻辑证明。图中的误差条为近似 95% Monte Carlo 区间，只反映固定已训练模型的测试抽样，不覆盖重新训练的变异。

- 已保存模型重新加载后的预测，与原运行保存的预测最大差异为 0。

### 11. 为什么这条链路能帮助设计更好的合成数据

现在可以按理论问题选择数据，而不必先假设更多 pattern 就更好：

1. 固定机制，把 SNR、相关长度和周期改变，计算 Sk 如何变化，分离“机制本身不可预测”与“模型没有利用信息”。
2. 固定机制内风险，改变机制间相似性，观察后验 wk 与机制辨识代价如何变化。
3. 保持 Bayes 目标不变，改变样本量，检查训练学生的逼近/估计误差。
4. 加入白噪声等负控制，检验模型是否虚构可预测结构。
5. 改变协变量可用性，比较条件风险下降，而不是把信息增多的收益全部归到模型架构。
6. 对超出该族的新机制，先说明 Gaussian 闭合在哪里失效，再决定使用近似推断还是更复杂的生成与预测模型。

这种顺序把 synthesis、pattern recognition、prediction 和验证连接到同一套条件分布。

### 12. 边界与未声称的结论

- 本文没有证明所有 Simulator 或真实动力学都具有闭式预测器。
- 有限高斯机制是有意选择的可解族；未知连续参数通常需要积分或有限离散近似，不能把近似称为原始先验的精确解。
- 同一视觉 pattern 可来自不同先验。高斯 Fourier 系数与任意振幅/相位采样，不应被默认为同一机制。
- 均值、协方差和机制先验错配后，最优预测器和上述数值风险均会改变。
- 门控的分位数不是各专家分位数的加权平均。每个未来维度的 CDF 是 Gaussian CDF 的有限混合，但其逆一般需要一维求根。
- Gaussian mixture 通常非 Gaussian，不能把“均值±1.96×标准差”当作它的精确 95% 预测区间。
- 理论给出目标与风险证书；测试集数值用于核对实现及测量有限训练结果，两者承担不同角色。

### 13. 交付文件与复现

- closed_form_pipeline.py：生成器、解析预测器、两个学生模型及实现检查。
- artifacts/results.json：解析值、测试结果、逐机制结果、标准误和环境版本。
- artifacts/trained_model.npz：学习到的门控、专家、线性系数，以及生成协方差。
- artifacts/forecast_examples.npz：少量独立预测示例。
- artifacts/risk_comparison.png、forecast_examples.png：结果图与示例图。
- requirements.txt：本次运行版本。
- README.md：运行命令和信息条件说明。

运行：

    python closed_form_pipeline.py --output artifacts --train 24000 --test 20000 --max-iter 800 --seed 20261204

本篇的机制选择受到前一份 Simulator survey 中核、基函数、递归过程与混合先验分类的启发；这里新增的是一个信息条件明确、可运行的统一验证原型，而非新增一项现有产品能力声明。


## 第三部分：尚未解决的问题与审阅任务

### B1. 现阶段真正卡住的地方

当前已经解决的是：在一个明确、可解的先验内，写出正确预测目标、设计包含该目标的小模型，并检查生成、学习和风险计算的一致性。

尚未解决的是：怎样证明这个可解先验包含真实任务需要的结构；怎样在未知、连续或漂移的机制族中保持可计算的风险界；以及不用合成机制 ID 时，有限样本训练能否可靠学会相同推断。

因此，“理论闭合”目前指选定模型族内的闭合，并不意味着已经完成通用时间序列 forecasting 的理论。

### B2. 需要优先挑战的论证

| ID | 优先级 | 缺口或风险 | 希望审阅者提供什么 |
|---|---|---|---|
| R01 | 最高 | 可解性是否来自过强的先验假设，导致研究价值近似“已知分布的 Bayes 解” | 指出真正非平凡的研究问题、最小扩展或能推翻价值主张的反例 |
| R02 | 最高 | 未建立训练先验与真实部署分布之间的适配理论 | 给出需要哪些支持集、矩、平滑性或漂移假设；不要对无界 MSE 直接套用无条件 TV 风险界 |
| R03 | 最高 | 2023 参数模型训练使用了合成机制 ID | 设计不使用 ID、直接用预测损失/NLL 的对照；分析特权监督造成的可比性差异 |
| R04 | 高 | 门控 CE 接近真实后验，尚不自动给出无条件的有限样本预测风险界 | 推导门控误差与专家误差怎样控制最终 MSE，处理 Gaussian 尾部和小后验权重区域 |
| R05 | 高 | 正确辨识生成器 ID 不是预测成功的必要条件 | 定义预测等价机制；当不同机制的条件均值相同时，识别 ID 是否浪费容量 |
| R06 | 高 | “最小模型”只表示小型可运行，并非全局最小性 | 提出更小的充分表示、参数冗余消除方式，或给出有意义的模型复杂度下界 |
| R07 | 高 | 二次特征门控随 L 约按 K L² 增长 | 对长 context 提出低秩、Toeplitz、状态空间或稀疏近似，并分析其风险代价 |
| R08 | 高 | 总体 Bayes 风险通常仍需历史积分 | 给出可计算且更紧的上下界、特殊可解子类，或明确不能期待初等闭式的部分 |
| R09 | 高 | 连续超参数、未知频率、机制切换尚未完整纳入 | 分析离散机制 bank 对连续先验的近似误差；识别何时混合分量数爆炸 |
| R10 | 中高 | 目前仅固定 L=16、M=8，趋势尺度还随代码中的固定 L 定义 | 在固定物理时间单位和参数先验下做 L/h 扫描，避免把换任务当成增加 context |
| R11 | 中高 | 仅一个训练随机种子、小型自洽合成分布 | 区分实现正确、统计稳定和外部泛化；提出多 seed、分布错配和保留机制测试 |
| R12 | 中 | 尚未建立严格的最强实际 baseline 比较 | 纳入合适的 AR、季节 naive、Kalman/GP 等；均值 baseline 的改善不是普遍优势证明 |
| R13 | 中 | 多数实际 TSFM 输出分位数，本文主要证明 MSE 最优均值 | 明确改用 pinball、CRPS 或 NLL 时的目标、模型头与理论基准 |
| R14 | 中 | 生成器与参考预测器共享部分协方差代码 | 用独立的状态递推/解析子例核对，避免共同实现错误相互掩盖 |
| R15 | 中 | 多种实现可能覆盖同一个预测先验，视觉多样性不是预测覆盖证明 | 提出按条件未来分布或风险曲线衡量覆盖与去重的方法 |

表中是尚待解决的问题，不是已经证明存在错误。请优先检验 R01–R05，而不是先建议把模型换成更大的 Transformer。

### B3. 哪些结论必须限定条件

1. “条件预测闭式”不等于“对所有历史平均后的 Bayes 风险有初等闭式”。
2. “联合高斯下零协方差无均值预测收益”不能推广到所有混合机制。
3. “额外信息不增加最优 Bayes 风险”不意味着有限训练模型加入变量后必然改善。
4. “模型类包含最优函数”不意味着优化必然找到它。
5. “当先验正确时 Bayes 最优”不意味着先验错配后仍最优。
6. “白噪声-only 负控制输出零”不意味着一个混合先验预测器在每条真正白噪声轨迹上都必然输出零。
7. “有限窗口可以抽样”不意味着任意改变窗口长度后的先验自动保持同一个过程的一致性。
8. “小门控模型接近参考值”不意味着它已经恢复真实动力学，或适用于同名但不同参数先验的 Simulator。
9. 本次约 26.18% 的解析改善只对指定生成分布及已拟合线性参数成立；它不是对现实业务数据的置信保证。
10. 机制内噪声和机制辨识的划分，依赖 oracle 允许知道什么。不得把未来创新或完整未来潜在轨迹当作已知机制参数。

### B4. 交给另一个 AI 的完整审阅 prompt

你正在审阅一份关于时间序列可预测性、程序化合成先验与最小预测模型的研究草案。请把本文当作待挑战的论证，而不是需要赞同的结论。

任务：

1. 先独立复核关键推导：单机制 Gaussian 条件均值/协方差；机制后验与二次门控；混合预测的条件方差；最优线性风险；拟合线性模型的总体风险恒等式。
2. 检查每条证明所需的独立性、正定性、可积性、观测可用性，以及参数已知/未知的条件。区分必要条件、充分条件和一般直觉。
3. 复核第一部分的反例与附录 A 的有限历史界。若结论不成立，请给出具体反例或指出出错等式；不要只说“假设较强”。
4. 检查报告是否混淆固定机制、机制混合、训练分布与部署分布，以及条件风险与总体风险。
5. 对 R01–R15 排优先级。特别分析：已知先验 toy model 是否足以支持合成数据设计的研究主张；机制 ID 监督是否构成特权信息；预测是否真的需要完整机制识别。
6. 提出至少一个有明确假设、可证明结论的改进命题。可以修改模型族、导出更紧风险界，或建立有限样本学习保证。
7. 若审阅源码，明确区分静态检查与实际执行。没有运行就不要声称已复现实验。数值结果不能替代数学证明。
8. 如果能检索文献，请识别哪些部分是既有 GP、Bayesian model averaging、mixture-of-experts 和线性投影理论；不要把标准结果重新命名成新贡献。

建议输出格式：

- 总体判断：哪些结论成立、哪些过度、哪一处最影响研究方向。
- 逐项问题表：问题 ID、文中位置、严重性、数学理由或反例、修正方案、是否改变主要结论。
- 至少四个关键公式的独立推导或核验。
- 一个改进后的明确假设与命题，并给出证明、证明草图或卡住的具体步骤。
- 最值得实施的三个后续研究步骤，按信息价值排序。

你不需要延续原作者的框架。如果一个更简单的反例能否定核心研究价值，请直接给出；如果公式正确但研究贡献不足，也请明确说明。对无法确定的事项，请标注尚缺哪些信息。

### B5. 返回意见时便于继续工作的结构

建议将意见保留为可引用的问题 ID，并把修正分成：

- 必须纠正的数学错误；
- 需要补充的假设；
- 正确但价值有限的结果；
- 值得新增的理论命题；
- 实现或实验协议问题；
- 对真实问题的适配证据。

这样下一轮可以逐条修改，不需要重新复述整段对话。

## 附录 A：从未知动力学到可预测性的一个完整例子

这是在统一混合模型之前构造的例子，用来说明“每种机制可预测”与“有限历史下可利用机制”之间的差别。

令 q=1−r²，0<r<1；每条序列的符号 J∈{−1,+1} 等概率选择且固定：

$$X_{t+1}=JrX_t+\sqrt q\,\epsilon_{t+1},\qquad X_0\sim N(0,1).$$

初态、J、标准高斯创新相互独立。每种机制下均平稳，边际方差为 1。

### A.1 单点历史的限制

只观察 Xt 时，其在两个 J 下的分布相同，因此 E[J|Xt]=0，E[Xt+1|Xt]=0。对任意 g(Xt)：

$$E[(X_{t+1}-g(X_t))^2]=1+E[g(X_t)^2]\ge1.$$

这是按上述先验平均的 MSE 结论，不否认条件方差或完整条件分布依赖 Xt。

### A.2 两点历史已经足够改善预测

两步展开：

$$X_{t+1}=r^2X_{t-1}+\sqrt q(Jr\epsilon_t+\epsilon_{t+1}).$$

所以显式预测器 r²Xt−1 的风险为：

$$q(1+r^2)=1-r^4<1.$$

它没有先恢复 J，而是利用两种机制共享的关系，说明“正确分类机制”不是预测的必要步骤。

### A.3 完整历史下的最优预测与风险

设 Dn=(X0,…,Xn)，Qn=Σj XjXj+1。将两机制的 Gaussian 转移似然相除：

$$\log\frac{P(J=+1|D_n)}{P(J=-1|D_n)}
=\frac{2r}{q}Q_n.$$

因此：

$$m_n(D_n)=rX_n\tanh(rQ_n/q).$$

最优风险：

$$R_n^*=q+r^2E[X_n^2\operatorname{sech}^2(rQ_n/q)].$$

其中 sech²u=1−tanh²u。

### A.4 逼近已知机制下限的有限历史界

对于 n≥1，设两机制下历史密度为 p+、p−。它们的几何平均为：

$$
\sqrt{p_+p_-}
=C_n\exp\left[-\frac{x_0^2+x_n^2+(1+r^2)\sum_{j=1}^{n-1}x_j^2}{2q}\right],
$$

其中 Cn=(2π)^−(n+1)/2 q^−n/2。直接对独立 Gaussian 项积分：

$$A_n:=\int\sqrt{p_+p_-}\,dx
=\sqrt q(1+r^2)^{-(n-1)/2}.$$

几何平均归一化后的端点方差为 q，因此：

$$\int x_n^2\sqrt{p_+p_-}\,dx=qA_n.$$

又因为：

$$\frac{2ab}{a+b}\le\sqrt{ab},$$

可得：

$$
E[X_n^2\operatorname{sech}^2(rQ_n/q)]
=\int x_n^2\frac{2p_+p_-}{p_++p_-}\,dx
\le qA_n.
$$

所以：

$$\boxed{
0\le R_n^*-q
\le r^2q^{3/2}(1+r^2)^{-(n-1)/2},\qquad n\ge1.
}$$

这一界依赖固定符号、已知 r、平稳初态和指定 Gaussian 噪声。不能无条件用于频繁切换或未知连续参数的系统。请审阅者独立复核该界，尤其是几何平均积分的常数与加权不等式。



## 附录 B：原始论文和官方资料

- [S01] Chronos: Learning the Language of Time Series。[原始资料](https://arxiv.org/html/2403.07815) 。重点：§4.1–4.2、Appendix A Algorithm 2、Table 2。
- [S02] ForecastPFN: Synthetically-Trained Zero-Shot Forecasting。[原始资料](https://papers.nips.cc/paper_files/paper/2023/file/0731f0e65559059eb9cd9d6f44ce2dd8-Paper-Conference.pdf) 。重点：§3.2、Appendix D。
- [S03] A decoder-only foundation model for time-series forecasting。[原始资料](https://arxiv.org/html/2310.10688) 。重点：§5、Appendix A.8。原论文描述不能替代未逐一核验的后续 TimesFM 版本。
- [S04] Beyond Data Scarcity: A Frequency-Driven Framework for Zero-Shot Forecasting。[原始资料](https://arxiv.org/pdf/2411.15743) 。重点：§4.2、Appendix B.3。
- [S05] TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data。[原始资料](https://arxiv.org/html/2502.16294v1) 。重点：LMC-Synth、Eq. (2)。
- [S06] CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data。[原始资料](https://arxiv.org/html/2508.02879) 。重点：§3.2、Appendix C。
- [S07] TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting。[原始资料](https://arxiv.org/html/2510.25502v5) 。重点：合成管线和 Appendix C/D。官方代码入口：[原始资料](https://github.com/automl/TempoPFN) 。
- [S08] Chronos-2: From Univariate to Universal Forecasting。[原始资料](https://arxiv.org/html/2510.15821) 。重点：§4.1–4.2。
- [S09] Timestral。[原始资料](https://arxiv.org/abs/2610.37585) 。本次阅读的同论文 PDF 镜像：[原始资料](https://borowiecki.dev/pdf/2610.37585) 。重点：§2.1、§4.1。
- [S10] Simons 官方发布：[原始资料](https://abel.ai/research/introducing-simons/) 。训练文档：[原始资料](https://github.com/Abel-ai-lab/Simons/blob/main/docs/TRAINING.md) 。数据文档：[原始资料](https://github.com/Abel-ai-lab/Simons/blob/main/docs/DATA.md) 。生成代码入口：[原始资料](https://github.com/Abel-ai-lab/Simons/tree/main/src/simons/synth) 。本次未完整读取该目录源码。
- [S11] TimeSynth 官方项目：[原始资料](https://github.com/TimeSynth/TimeSynth) 。重点：README 的 signal/noise 类型。

证据缺口：本轮没有逐一审计所有项目的随机种子、实现细节和版本差异；Simons 底层源码与 Timestral 完整生成算法尤需保留这个边界。未将仅见到摘要/索引但未成功读取的方法作为核心证据，也未据排行榜替代动力学分析。


## 附录 C：可运行源码、环境与结果记录

以下为本次实际原型源码的完整文本。训练使用合成机制 ID 的位置、随机流划分和风险检查均可直接审阅。代码本身及下列结果记录不等于另一位审阅者已经执行或复现。

### C1. Python 源码

```python
"""A finite Gaussian-prior forecasting pipeline; no deep-learning dependency.

Each train/test item is an independent simulated trajectory. A mechanism ID is
available only during synthetic-data training of the small gated model, never
as a forecasting input. Theory checks are implementation checks, not proofs.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp


def pattern_bank(context=16, horizon=8, noise=0.1):
    t = np.arange(-context + 1, horizon + 1, dtype=float)
    lag = t[:, None] - t[None, :]
    distance = np.abs(lag)
    periodic = np.cos(2 * np.pi * lag / 8)
    scaled = t / max(context - 1, 1)
    kernels = [
        ("white", np.eye(len(t))),
        ("AR_positive_OU", 0.85 ** distance),
        ("AR_negative", (-0.85) ** distance.astype(int)),
        ("periodic", periodic),
        ("local_periodic", periodic * np.exp(-lag**2 / (2 * 12.0**2))),
        ("RBF", np.exp(-lag**2 / (2 * 3.0**2))),
        ("linear_trend", 0.6 + 0.4 * np.outer(scaled, scaled)),
    ]
    bank = []
    for name, latent in kernels:
        covariance = latent + (noise + 1e-10) * np.eye(len(t))
        chol = np.linalg.cholesky(covariance)
        C = covariance[:context, :context]
        B = covariance[context:, :context]
        V = covariance[context:, context:]
        factor = cho_factor(C, lower=True)
        A = cho_solve(factor, B.T).T
        S = V - A @ B.T
        assert np.linalg.eigvalsh(S).min() > 0
        bank.append(dict(name=name, covariance=covariance, chol=chol,
                         C=C, A=A, S=S,
                         precision=cho_solve(factor, np.eye(context)),
                         logdet=2 * np.log(np.diag(factor[0])).sum()))
    return bank


def sample(bank, probabilities, size, rng):
    ids = rng.choice(len(bank), size=size, p=probabilities)
    dimension = len(bank[0]["covariance"])
    trajectories = np.empty((size, dimension))
    for k, item in enumerate(bank):
        rows = np.flatnonzero(ids == k)
        trajectories[rows] = rng.normal(size=(len(rows), dimension)) @ item["chol"].T
    return trajectories, ids


def posterior(X, bank, probabilities):
    logits = np.stack([
        np.log(probabilities[k]) - 0.5 * item["logdet"]
        - 0.5 * np.einsum("ni,ij,nj->n", X, item["precision"], X)
        for k, item in enumerate(bank)
    ], axis=1)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def bayes_prediction(X, bank, probabilities):
    weights = posterior(X, bank, probabilities)
    experts = np.stack([X @ item["A"].T for item in bank], axis=1)
    mean = np.einsum("nk,nkh->nh", weights, experts)
    within = weights @ np.stack([np.diag(item["S"]) for item in bank])
    between = np.einsum("nk,nkh->nh", weights, (experts - mean[:, None, :])**2)
    return mean, within + between, weights, experts


def quadratic_features(X, indices=None):
    if indices is None:
        indices = np.triu_indices(X.shape[1])
    return np.column_stack((np.ones(len(X)), X,
                            X[:, indices[0]] * X[:, indices[1]])), indices


def exact_gate_coefficients(bank, probabilities, context, indices):
    K = len(bank)
    coefficients = np.zeros((1 + context + len(indices[0]), K))
    for k, item in enumerate(bank):
        coefficients[0, k] = np.log(probabilities[k]) - 0.5 * item["logdet"]
        P = item["precision"]
        coefficients[1 + context:, k] = np.where(
            indices[0] == indices[1], -0.5 * P[indices], -P[indices])
    return coefficients


def train_gate(features, labels, classes, max_iter):
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    target = np.eye(classes)[labels]
    regularization = 1e-5

    def objective(flat):
        W = flat.reshape(design.shape[1], classes)
        logits = design @ W
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * logp).sum() / len(design)
        residual = np.exp(logp) - target
        gradient = design.T @ residual / len(design)
        penalty = W.copy()
        penalty[0] = 0.0
        return (loss + regularization * np.square(penalty).sum() / 2,
                (gradient + regularization * penalty).ravel())

    # A directional derivative check validates this nontrivial training path.
    rng = np.random.default_rng(91)
    point = rng.normal(scale=0.005, size=design.shape[1] * classes)
    direction = rng.normal(size=point.shape)
    direction /= np.linalg.norm(direction)
    epsilon = 1e-5
    fd = (objective(point + epsilon * direction)[0]
          - objective(point - epsilon * direction)[0]) / (2 * epsilon)
    analytic = objective(point)[1] @ direction
    derivative_error = float(abs(fd - analytic))
    assert derivative_error < 1e-7, derivative_error
    result = minimize(objective, np.zeros_like(point), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=max_iter, ftol=1e-8, gtol=1e-5))
    W = result.x.reshape(design.shape[1], classes) / scale[:, None]
    return W, dict(success=bool(result.success), iterations=int(result.nit),
                   message=str(result.message), loss=float(result.fun),
                   gradient_max_abs=float(np.max(np.abs(result.jac))),
                   gradient_direction_error=derivative_error)


def fit_linear(X, Y):
    design = np.column_stack((np.ones(len(X)), X))
    return np.linalg.lstsq(design, Y, rcond=None)[0]


def mse_statistics(target, prediction):
    losses = np.mean((target - prediction)**2, axis=1)
    return dict(mse=float(losses.mean()),
                standard_error=float(losses.std(ddof=1) / np.sqrt(len(losses))))


def predict_from_saved(model_path, history, model="gated"):
    """Predict from a saved student. Input: [L] or [batch,L]; no ID needed."""
    values = np.asarray(history, dtype=float)
    single = values.ndim == 1
    X = np.atleast_2d(values)
    with np.load(model_path) as saved:
        context = int(saved["context"])
        if X.ndim != 2 or X.shape[1] != context or not np.isfinite(X).all():
            raise ValueError(f"Expected finite history of shape [batch,{context}]")
        augmented = np.column_stack((np.ones(len(X)), X))
        if model == "linear":
            prediction = augmented @ saved["linear"]
        elif model == "gated":
            features, _ = quadratic_features(X)
            logits = features @ saved["gate"]
            weights = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            experts = np.einsum("ni,kih->nkh", augmented, saved["experts"])
            prediction = np.einsum("nk,nkh->nh", weights, experts)
        else:
            raise ValueError("model must be 'linear' or 'gated'")
    return prediction[0] if single else prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--train", type=int, default=24000)
    parser.add_argument("--test", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    L, H = 16, 8
    bank = pattern_bank(L, H)
    pi = np.full(len(bank), 1 / len(bank))
    seed_train, seed_test, seed_control = np.random.SeedSequence(args.seed).spawn(3)
    train, labels = sample(bank, pi, args.train, np.random.default_rng(seed_train))
    test, test_labels = sample(bank, pi, args.test, np.random.default_rng(seed_test))
    X, Y = train[:, :L], train[:, L:]
    Xtest, Ytest = test[:, :L], test[:, L:]
    mixture_cov = sum(p * item["covariance"] for p, item in zip(pi, bank))
    C, B = mixture_cov[:L, :L], mixture_cov[L:, :L]
    Alinear = np.linalg.solve(C, B.T).T
    linear_S = mixture_cov[L:, L:] - Alinear @ B.T
    learned_linear = fit_linear(X, Y)
    features, indices = quadratic_features(X)
    test_features, _ = quadratic_features(Xtest, indices)
    analytic_W = exact_gate_coefficients(bank, pi, L, indices)
    logits = test_features[:256] @ analytic_W
    gate_exact = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    posterior_gap = float(np.max(np.abs(gate_exact - posterior(Xtest[:256], bank, pi))))
    assert posterior_gap < 1e-12, posterior_gap
    trained_gate, optimizer = train_gate(features, labels, len(bank), args.max_iter)
    logits = test_features @ trained_gate
    learned_weights = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    learned_experts = np.stack([fit_linear(X[labels == k], Y[labels == k])
                                for k in range(len(bank))])
    augmented_test = np.column_stack((np.ones(len(Xtest)), Xtest))
    expert_predictions = np.einsum("ni,kih->nkh", augmented_test, learned_experts)
    learned_mixture = np.einsum("nk,nkh->nh", learned_weights, expert_predictions)
    mean, variance, weights, true_experts = bayes_prediction(Xtest, bank, pi)
    known_component = true_experts[np.arange(args.test), test_labels]
    predictions = {
        "zero_mean_baseline": np.zeros_like(Ytest),
        "persistence_baseline": np.repeat(Xtest[:, -1:], H, axis=1),
        "analytic_best_linear": Xtest @ Alinear.T,
        "trained_linear": augmented_test @ learned_linear,
        "analytic_Bayes_mixture": mean,
        "trained_quadratic_gate_linear_experts": learned_mixture,
        "oracle_with_component_ID": known_component,
    }
    summary = {name: mse_statistics(Ytest, value) for name, value in predictions.items()}
    exact = dict(
        zero_mean_risk=float(np.trace(mixture_cov[L:, L:]) / H),
        best_linear_risk=float(np.trace(linear_S) / H),
        known_component_oracle_risk=float(sum(p * np.trace(item["S"]) / H
                                             for p, item in zip(pi, bank))),
        Bayes_risk_history_integral_estimate=float(variance.mean()),
        Bayes_risk_history_integral_standard_error=float(
            variance.mean(axis=1).std(ddof=1) / np.sqrt(args.test)),
    )
    # Conditional on fitted coefficients, this is exact even for a mixture:
    # an affine predictor's risk depends only on the joint first two moments.
    delta_A = learned_linear[1:].T - Alinear
    linear_estimation_penalty = (
        np.square(learned_linear[0]).sum()
        + np.trace(delta_A @ C @ delta_A.T)) / H
    exact["trained_linear_risk_conditional_on_fitted_weights"] = (
        exact["best_linear_risk"] + float(linear_estimation_penalty))
    exact["trained_linear_finite_sample_excess_risk"] = float(linear_estimation_penalty)
    exact["trained_linear_certified_relative_gain"] = float(
        1 - exact["trained_linear_risk_conditional_on_fitted_weights"] / exact["zero_mean_risk"])
    checks = []
    for name, expected in [
        ("zero_mean_baseline", exact["zero_mean_risk"]),
        ("analytic_best_linear", exact["best_linear_risk"]),
        ("oracle_with_component_ID", exact["known_component_oracle_risk"]),
        ("trained_linear", exact["trained_linear_risk_conditional_on_fitted_weights"]),
    ]:
        error = abs(summary[name]["mse"] - expected)
        tolerance = 6 * summary[name]["standard_error"] + 1e-10
        assert error <= tolerance, (name, error, tolerance)
        checks.append(dict(name=name + "_risk", error=error, tolerance=tolerance))
    discrepancy = ((Ytest - mean)**2 - variance).mean(axis=1)
    tolerance = 6 * discrepancy.std(ddof=1) / np.sqrt(args.test) + 1e-10
    assert abs(discrepancy.mean()) <= tolerance
    checks.append(dict(name="Bayes_conditional_variance_identity",
                       error=float(abs(discrepancy.mean())), tolerance=float(tolerance)))
    gap_identity = {}
    for name in ("trained_linear", "trained_quadratic_gate_linear_experts"):
        delta = predictions[name] - mean
        approximation = np.square(delta).mean(axis=1)
        residual = (((Ytest - predictions[name])**2 - (Ytest - mean)**2).mean(axis=1)
                    - approximation)
        tolerance = 6 * residual.std(ddof=1) / np.sqrt(args.test) + 1e-10
        assert abs(residual.mean()) <= tolerance
        gap_identity[name] = dict(approximation_MSE=float(approximation.mean()),
                                  identity_residual=float(residual.mean()),
                                  tolerance=float(tolerance))
    white = [bank[0]]
    control, _ = sample(white, np.array([1.0]), 4000, np.random.default_rng(seed_control))
    control_mean, control_variance, _, _ = bayes_prediction(control[:, :L], white, np.array([1.0]))
    assert np.max(np.abs(control_mean)) == 0.0
    assert np.max(np.abs(control_variance - (1.1 + 1e-10))) < 1e-12
    assert exact["known_component_oracle_risk"] <= exact["best_linear_risk"] + 1e-12
    by_component = {}
    for k, item in enumerate(bank):
        mask = test_labels == k
        by_component[item["name"]] = {
            name: mse_statistics(Ytest[mask], pred[mask]) for name, pred in predictions.items()
        }
    output_data = dict(
        configuration=dict(context=L, horizon=H, train=args.train, test=args.test,
                           seed=args.seed, measurement_noise_variance=0.1,
                           patterns=[item["name"] for item in bank],
                           probabilities=pi.tolist(), feature_count=features.shape[1],
                           gate_parameters=int(trained_gate.size),
                           expert_parameters=int(learned_experts.size),
                           mechanism_labels_used_only_during_training=True),
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        exact_or_reference=exact, test_metrics=summary, by_component=by_component,
        gate_optimizer=optimizer, posterior_formula_max_error=posterior_gap,
        risk_gap_checks=gap_identity, checks=checks,
        negative_control=dict(white_mean_max_abs=float(abs(control_mean).max()),
                              white_theoretical_MSE=float(control_variance.mean())),
        caveat="Bayes mixture average risk is a history-integral estimate, not an elementary closed form."
    )
    (output / "results.json").write_text(json.dumps(output_data, indent=2))
    np.savez_compressed(output / "trained_model.npz", gate=trained_gate,
                        experts=learned_experts, linear=learned_linear,
                        probabilities=pi, covariance=np.stack([x["covariance"] for x in bank]),
                        context=L, horizon=H)
    selected = np.array([np.flatnonzero(test_labels == k)[0] for k in range(len(bank))])
    np.savez_compressed(output / "forecast_examples.npz", trajectories=test[selected],
                        component=test_labels[selected], Bayes=mean[selected],
                        variance=variance[selected], trained=learned_mixture[selected])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [n for n in predictions if n != "persistence_baseline"]
        labels_short = ["Mean", "Linear formula", "Linear trained", "Bayes formula", "Gated trained", "ID oracle"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        values = [summary[name]["mse"] for name in names]
        errors = [1.96 * summary[name]["standard_error"] for name in names]
        ax.bar(labels_short, values, yerr=errors,
               color=["#94a3b8", "#64748b", "#94a3b8", "#0f766e", "#2a9d8f", "#a7c4bc"], capsize=3)
        ax.set_ylabel("MSE averaged over the 8-step horizon")
        ax.set_title("Closed-form targets and minimal trained forecasters")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.99, 0.96, "Independent synthetic test trajectories; error bars: 95% Monte Carlo intervals",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        fig.tight_layout()
        fig.savefig(output / "risk_comparison.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
        # Exclude white noise from trajectory illustration, keeping it in metrics.
        for ax, index, item in zip(axes.flat, selected[1:], bank[1:]):
            observed = test[index]
            ax.plot(np.arange(-L + 1, 1), observed[:L], color="#334155", label="History")
            ax.plot(np.arange(1, H + 1), observed[L:], color="#64748b", label="Realized future")
            ax.plot(np.arange(1, H + 1), mean[index], color="#0f766e", label="Bayes mean")
            ax.plot(np.arange(1, H + 1), learned_mixture[index], "--", color="#e76f51", label="Trained gated")
            ax.axvline(0, color="#94a3b8", linewidth=0.8)
            ax.set_title(item["name"].replace("_", " "))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("One independent example per structured generator; not a performance estimate")
        fig.tight_layout()
        fig.savefig(output / "forecast_examples.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(dict(theory=exact, metrics=summary, optimizer=optimizer,
                          checks_passed=True), indent=2))


if __name__ == "__main__":
    main()

```

### C2. 依赖版本

```text
numpy==2.3.5
scipy==1.17.0
matplotlib==3.10.8
```

### C3. 本次运行记录

```json
{
  "configuration": {
    "context": 16,
    "horizon": 8,
    "train": 24000,
    "test": 20000,
    "seed": 20261204,
    "measurement_noise_variance": 0.1,
    "patterns": [
      "white",
      "AR_positive_OU",
      "AR_negative",
      "periodic",
      "local_periodic",
      "RBF",
      "linear_trend"
    ],
    "probabilities": [
      0.14285714285714285,
      0.14285714285714285,
      0.14285714285714285,
      0.14285714285714285,
      0.14285714285714285,
      0.14285714285714285,
      0.14285714285714285
    ],
    "feature_count": 153,
    "gate_parameters": 1071,
    "expert_parameters": 952,
    "mechanism_labels_used_only_during_training": true
  },
  "environment": {
    "python": "3.12.16",
    "numpy": "2.3.5",
    "scipy": "1.17.0"
  },
  "exact_or_reference": {
    "zero_mean_risk": 1.0493333334333332,
    "best_linear_risk": 0.7739203192753175,
    "known_component_oracle_risk": 0.5883205228602485,
    "Bayes_risk_history_integral_estimate": 0.6099048003969645,
    "Bayes_risk_history_integral_standard_error": 0.002451525101295453,
    "trained_linear_risk_conditional_on_fitted_weights": 0.7746082813085876,
    "trained_linear_finite_sample_excess_risk": 0.0006879620332701299,
    "trained_linear_certified_relative_gain": 0.261809134782622
  },
  "test_metrics": {
    "zero_mean_baseline": {
      "mse": 1.051699972536698,
      "standard_error": 0.0068628305475351885
    },
    "persistence_baseline": {
      "mse": 1.6894785633064064,
      "standard_error": 0.01413216491242313
    },
    "analytic_best_linear": {
      "mse": 0.770754710639928,
      "standard_error": 0.005371413601482212
    },
    "trained_linear": {
      "mse": 0.771363863403707,
      "standard_error": 0.005376173252535311
    },
    "analytic_Bayes_mixture": {
      "mse": 0.6023532811101708,
      "standard_error": 0.004722481997609036
    },
    "trained_quadratic_gate_linear_experts": {
      "mse": 0.6061627454335415,
      "standard_error": 0.004766555407863405
    },
    "oracle_with_component_ID": {
      "mse": 0.582481638287965,
      "standard_error": 0.004604934494428364
    }
  },
  "gate_optimizer": {
    "success": true,
    "iterations": 624,
    "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
    "loss": 0.33801830566346336,
    "gradient_max_abs": 6.342931798023426e-05,
    "gradient_direction_error": 1.0867091948529861e-11
  },
  "posterior_formula_max_error": 5.551115123125783e-15,
  "risk_gap_checks": {
    "trained_linear": {
      "approximation_MSE": 0.1687680258056387,
      "identity_residual": 0.000242556487897512,
      "tolerance": 0.014216002418430122
    },
    "trained_quadratic_gate_linear_experts": {
      "approximation_MSE": 0.0040814775314293355,
      "identity_residual": -0.00027201320805847826,
      "tolerance": 0.0029436271660221495
    }
  },
  "checks": [
    {
      "name": "zero_mean_baseline_risk",
      "error": 0.002366639103364765,
      "tolerance": 0.041176983385211134
    },
    {
      "name": "analytic_best_linear_risk",
      "error": 0.003165608635389505,
      "tolerance": 0.032228481708893274
    },
    {
      "name": "oracle_with_component_ID_risk",
      "error": 0.0058388845722835425,
      "tolerance": 0.027629607066570187
    },
    {
      "name": "trained_linear_risk",
      "error": 0.0032444179048806143,
      "tolerance": 0.03225703961521187
    },
    {
      "name": "Bayes_conditional_variance_identity",
      "error": 0.0075515192867937645,
      "tolerance": 0.024284017045685148
    }
  ],
  "negative_control": {
    "white_mean_max_abs": 0.0,
    "white_theoretical_MSE": 1.1000000000999999
  },
  "caveat": "Bayes mixture average risk is a history-integral estimate, not an elementary closed form."
}
```

### C4. 复现命令

```bash
python closed_form_pipeline.py --output artifacts --train 24000 --test 20000 --max-iter 800 --seed 20261204
```

将 C1 保存为 Python 文件、C2 保存为 requirements.txt 即可按命令重新生成。另一个 AI 若仅做数学审阅，不需要执行代码；如果报告复现结果，必须明确其实际运行的环境、命令和输出。
