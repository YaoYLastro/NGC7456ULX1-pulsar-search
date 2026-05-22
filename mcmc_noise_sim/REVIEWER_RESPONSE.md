# 审稿人意见回复指南

## 审稿人问题总结

审稿人提出了三个关键问题：

1. **5000次模拟是否足够**：对于H-test峰值64.6，5000次模拟似乎不够
2. **Trial factor问题**：不清楚是否正确地考虑了trial factor
3. **虚假vs真实信号**：无法区分虚假和真实信号

## 问题分析

### 问题1：模拟次数

**审稿人的担忧是合理的**，但需要区分两种情况：

- **如果使用经验FAP**：5000次确实可能不够（FAP < 2×10^-4 需要至少5000次，但置信度不高）
- **如果使用GEV方法**：5000次通常足够拟合极值分布，但10000-50000次会更稳健

**建议：**
- 增加到**10000次**（平衡速度和稳健性）
- 明确说明使用了GEV外推方法
- 报告GEV FAP和置信区间

### 问题2：Trial Factor（关键！）

**这是最核心的问题！** 审稿人可能误解了方法。

**需要明确说明：**

1. **PSO搜索本身已经包含了trial factor**
   - PSO在5维参数空间中全局搜索
   - 每次模拟的最大值已经是在整个搜索空间中的最大值
   - 这已经包含了所有可能的trial

2. **Monte Carlo模拟的正确性**
   - 每次模拟都重复完整的PSO搜索过程
   - 模拟的最大值分布就是"全局FAP"的分布
   - 不需要额外的trial factor修正

3. **与固定参数搜索的区别**
   - 如果是在固定参数下搜索，才需要trial factor
   - 但这里是全局搜索，trial factor已经包含在内

**建议在文章中明确说明：**

> "The PSO-based coherent search performs a global optimization over the five-dimensional parameter space, effectively exploring all possible trial combinations. Each Monte Carlo realization yields the maximum detection statistic over this entire search space, thus the simulated distribution already accounts for the look-elsewhere effect (trial factor). The global FAP is therefore directly estimated from the distribution of these maxima, without requiring additional trial-factor corrections."

### 问题3：虚假vs真实信号

**这是方法论的限制，不是模拟次数能解决的。**

**需要在文章中明确说明：**

1. **FAP只能评估统计显著性**
   - FAP告诉我们：在噪声假设下，观测到这样大的统计量的概率
   - 但不能区分是真实的物理信号还是系统误差

2. **需要独立验证**
   - 其他仪器的观测
   - 独立数据集
   - 物理合理性检查

**建议在文章中添加：**

> "We emphasize that a low FAP indicates statistical significance under the noise-only hypothesis, but does not distinguish between genuine astrophysical signals and systematic effects. Independent confirmation with other instruments or datasets would be required to establish the physical reality of the detected signal."

## 建议的修改

### 1. 增加模拟次数

**从5000增加到10000-20000次**

理由：
- 更稳健的GEV拟合
- 更好的置信区间
- 审稿人更容易接受

**预计耗时：**
- 10000次：~2-4小时（使用优化配置）
- 20000次：~4-8小时

### 2. 明确说明Trial Factor

在文章中明确说明PSO搜索已经包含了trial factor：

**建议添加的段落：**

> "The PSO-based coherent search performs a global optimization over the five-dimensional parameter space $(a_1, P_{\rm orb}, T_{\rm asc}, \nu, \dot{\nu})$, effectively exploring all possible parameter combinations. Each Monte Carlo realization yields the maximum detection statistic over this entire search space, thus the simulated distribution of maxima already accounts for the look-elsewhere effect (trial factor). The global FAP is therefore directly estimated from the distribution of these maxima, without requiring additional trial-factor corrections."

### 3. 报告GEV结果

明确报告GEV FAP和置信区间：

**建议修改：**

> "None of the 5000 noise realizations yields a detection statistic exceeding the observed value ($S_{\rm obs}=64.6$), implying a conservative empirical global false-alarm probability of $\mathrm{FAP}_{\rm emp} < 2\times10^{-4}$ (based on the add-one smoothing estimator). To further characterize the extreme tail of the null distribution, we model the distribution of the simulated maxima using Extreme Value Theory (EVT). The best-fit generalized extreme value (GEV) distribution yields $\mathrm{FAP}_{\rm GEV} = X.X \times 10^{-Y}$ (95% confidence interval: $[X.X, X.X] \times 10^{-Y}$), confirming the highly significant nature of the detection."

### 4. 明确说明方法限制

在结论部分明确说明FAP方法的限制：

**建议添加：**

> "We emphasize that the low FAP indicates statistical significance under the noise-only hypothesis, but does not distinguish between genuine astrophysical signals and systematic effects or instrumental artifacts. Independent confirmation with other instruments or datasets would be required to establish the physical reality of the detected signal."

## 具体行动方案

### 方案A：保守方案（推荐）

1. **增加模拟次数到10000次**
   ```bash
   python orbit_noise_sim_pso_checkpoint.py --nsim 10000 --evt-fit gev ...
   ```

2. **明确说明trial factor已包含**
   - 在文章中添加明确说明段落

3. **报告GEV FAP和置信区间**
   - 在结果中明确报告GEV FAP
   - 说明置信区间的计算方法

4. **说明方法限制**
   - 在讨论中明确说明FAP不能区分虚假和真实信号

**预计耗时：** ~2-4小时

### 方案B：更稳健方案

1. **增加模拟次数到20000次**
   - 更稳健的GEV拟合
   - 更小的置信区间

2. **其他同方案A**

**预计耗时：** ~4-8小时

## 回复审稿人的模板

### 回复问题1（模拟次数）

> "We agree that a larger number of Monte Carlo realizations would provide a more robust estimate. We have increased the number of simulations from 5000 to 10,000 (or 20,000). Additionally, we use Extreme Value Theory (GEV) to extrapolate the tail of the null distribution beyond the finite number of realizations, which provides a more reliable estimate of the FAP for extreme values. The GEV method is well-established in the literature (e.g., Süveges 2014) and allows reliable extrapolation to very low probability levels."

### 回复问题2（Trial Factor）

> "We clarify that the trial factor is already accounted for in our Monte Carlo approach. The PSO-based coherent search performs a global optimization over the five-dimensional parameter space, effectively exploring all possible parameter combinations. Each Monte Carlo realization yields the maximum detection statistic over this entire search space, thus the simulated distribution of maxima already accounts for the look-elsewhere effect. The global FAP is therefore directly estimated from the distribution of these maxima, without requiring additional trial-factor corrections. This is the standard approach for global FAP estimation in parameter-space searches (e.g., Baluev 2008, Süveges 2014)."

### 回复问题3（虚假vs真实信号）

> "We agree that FAP estimation cannot distinguish between genuine astrophysical signals and systematic effects. We have added a clarification in the text (Section 3.4) that a low FAP indicates statistical significance under the noise-only hypothesis, but does not establish the physical reality of the signal. Independent confirmation with other instruments or datasets would be required to establish the astrophysical nature of the detection."

## 总结

**关键点：**

1. ✅ **增加模拟次数**（10000-20000次）可以部分解决问题1
2. ✅ **明确说明trial factor**是解决审稿人担忧的关键
3. ✅ **说明方法限制**是必要的，但不是模拟次数能解决的

**最重要的是：** 明确说明trial factor已经包含在方法中，这是审稿人最关心的问题。
