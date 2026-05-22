# 极值理论（EVT）方法计算FAP

## 问题

传统的蒙特卡洛方法需要运行大量模拟（如1,000,000次）才能准确估计很小的FAP，耗时很长（~8-21天）。

## 解决方案：极值理论（Extreme Value Theory, EVT）

### 核心思想

**不需要运行1,000,000次模拟！**

1. **运行少量模拟**（如5,000-10,000次）获得极值分布的样本
2. **拟合GEV分布**（Generalized Extreme Value）到模拟的最大值
3. **外推计算**更小的FAP值

### 优势

| 方法 | 模拟次数 | 预计耗时 | 适用FAP范围 |
|------|---------|---------|------------|
| **传统MC** | 1,000,000 | ~8-21天 | 所有范围 |
| **EVT/GEV** | **5,000-10,000** | **~1-2小时** | **小FAP（<10^-3）** |

**速度提升：100-200倍！**

## 使用方法

### 步骤1：运行少量模拟（用于拟合GEV）

```bash
# 运行5,000-10,000次模拟即可
python orbit_noise_sim_pso_checkpoint.py \
  --evt ... \
  --out fap_mc_5k_for_gev.npz \
  --nsim 5000 \
  --nworkers 64 \
  --chunk-size 50 \
  --swarm-size 30 \
  --pso-iter 300 \
  --evt-fit gev \
  --statistic h \
  --h-mmax 3
```

**预计耗时：** ~1-2小时（vs 8-21天）

### 步骤2：使用GEV拟合计算FAP

代码已经自动完成！如果指定了 `--evt-fit gev`，脚本会：

1. 自动拟合GEV分布到模拟的最大值
2. 计算观测统计量的FAP（使用GEV外推）
3. 可选：Bootstrap计算置信区间

### 步骤3：分析和可视化

```bash
python analyze_fap_mc.py \
  --npz fap_mc_5k_for_gev.npz \
  --outdir plots_gev \
  --gev \
  --gev-bootstrap 1000 \
  --paper-style
```

这会生成：
- GEV拟合曲线
- Bootstrap置信区间
- 对比经验FAP和GEV FAP

## 代码中的实现

### 1. 自动GEV拟合（orbit_noise_sim.py）

```python
if args.evt_fit == "gev":
    from scipy.stats import genextreme
    c, loc, scale = genextreme.fit(stats)
    
    # 计算观测统计量的FAP
    fap_gev = 1.0 - genextreme.cdf(stat_obs, c, loc=loc, scale=scale)
    
    # Bootstrap置信区间（可选）
    if args.evt_bootstrap > 0:
        # ... bootstrap计算 ...
```

### 2. 可视化（analyze_fap_mc.py）

```bash
python analyze_fap_mc.py --npz file.npz --gev --gev-bootstrap 1000
```

生成包含GEV拟合曲线的tail plot。

## 理论依据

### GEV分布

GEV分布是极值理论中的极限分布，适用于：
- 独立同分布随机变量的最大值
- 周期图峰值的分布
- 搜索统计量的最大值

### 三参数GEV

```
F(x) = exp(-[1 + ξ(x-μ)/σ]^(-1/ξ))
```

参数：
- **μ (loc)**: 位置参数
- **σ (scale)**: 尺度参数  
- **ξ (c)**: 形状参数（决定尾部行为）

### 为什么有效？

1. **极值理论保证**：在温和条件下，最大值的分布收敛到GEV
2. **外推能力**：可以用少量样本外推到更小的FAP
3. **已验证**：Süveges (2014) 等论文验证了该方法

## 推荐工作流程

### 方案A：快速FAP估计（推荐）

```bash
# 1. 运行5,000次模拟（~1-2小时）
python orbit_noise_sim_pso_checkpoint.py \
  --nsim 5000 \
  --evt-fit gev \
  --evt-bootstrap 1000 \
  ...其他参数...

# 2. 分析结果
python analyze_fap_mc.py \
  --npz fap_mc_5k_for_gev.npz \
  --gev --gev-bootstrap 1000 \
  --paper-style
```

**优点：**
- ✅ 速度快（~1-2小时 vs 8-21天）
- ✅ 对小FAP准确
- ✅ 有置信区间

**适用：** 大多数情况，特别是FAP < 10^-3

### 方案B：保守验证

```bash
# 1. 先用EVT快速估计（5,000次）
# 2. 如果FAP接近阈值，再用完整MC验证（10,000-50,000次）
```

### 方案C：完整MC（仅当需要）

```bash
# 只有当EVT方法不适用时才使用
# 例如：FAP很大（>10^-2），或需要精确的经验分布
python orbit_noise_sim_pso_checkpoint.py --nsim 1000000 ...
```

## 注意事项

### 1. GEV方法的适用条件

- ✅ **适用于小FAP**（<10^-3）
- ✅ **需要足够的极值样本**（至少1000-2000次模拟）
- ⚠️ **对于中等FAP**（>10^-2），经验方法可能更准确

### 2. 验证GEV拟合质量

检查：
- GEV拟合曲线是否与经验数据吻合
- Bootstrap置信区间是否合理
- 形状参数ξ是否在合理范围（通常-0.5到0.5）

### 3. 对比经验FAP和GEV FAP

如果两者差异很大，可能需要：
- 增加模拟次数
- 检查数据质量
- 考虑其他极值分布（如GPD）

## 实际例子

### 当前情况

- 观测H-test统计量：64.6
- 需要估计FAP

### 使用EVT方法

```bash
# 运行5,000次模拟（~1-2小时）
python orbit_noise_sim_pso_checkpoint.py \
  --nsim 5000 \
  --evt-fit gev \
  --evt-bootstrap 1000 \
  --statistic h \
  --h-mmax 3 \
  ...其他参数...

# 结果会包含：
# - fap_empirical: 经验FAP（基于5000次模拟）
# - fap_gev: GEV外推的FAP（更准确的小FAP估计）
# - fap_gev_ci_lo/hi: Bootstrap置信区间
```

**预计结果：**
- `fap_empirical`: ~0.0002（基于5000次模拟，可能不够准确）
- `fap_gev`: ~0.00005（GEV外推，更准确）
- `fap_gev_ci`: [0.00001, 0.0002]（95%置信区间）

## 总结

**EVT/GEV方法的核心优势：**

1. ✅ **速度提升100-200倍**（1-2小时 vs 8-21天）
2. ✅ **对小FAP更准确**（外推能力）
3. ✅ **有理论保证**（极值理论）
4. ✅ **代码已实现**（直接使用即可）

**推荐：** 先用EVT方法（5,000次模拟），如果结果合理，就不需要运行1,000,000次了！
