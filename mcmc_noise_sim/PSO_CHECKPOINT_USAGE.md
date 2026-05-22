# PSO模式噪声模拟（带Checkpoint功能）使用说明

## 概述

`orbit_noise_sim_pso_checkpoint.py` 是专门用于PSO模式噪声模拟的脚本，支持：
- ✅ **Checkpoint功能**：定期保存中间结果，避免程序中断后重新运行
- ✅ **断点续跑**：从checkpoint恢复，继续未完成的模拟
- ✅ **大规模模拟**：适合运行1e6次以上的大规模模拟

## 基本用法

### 首次运行（带checkpoint）

```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --nsim 1000000 \
  --out fap_mc_1e6.npz \
  --checkpoint-interval 100 \
  --resume \
  --nworkers 64 \
  --chunk-size 200
```

**关键参数：**
- `--checkpoint-interval 100`：每完成100个chunks保存一次checkpoint
- `--resume`：启用checkpoint功能（如果checkpoint存在会自动恢复）
- checkpoint文件会自动保存为 `{out}.checkpoint.npz`

### 从checkpoint恢复

如果程序中断，直接重新运行相同的命令即可：

```bash
# 使用相同的命令，脚本会自动检测checkpoint并从中断点继续
python orbit_noise_sim_pso_checkpoint.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --nsim 1000000 \
  --out fap_mc_1e6.npz \
  --checkpoint-interval 100 \
  --resume \
  --nworkers 64 \
  --chunk-size 200
```

脚本会：
1. 自动检测 `fap_mc_1e6.checkpoint.npz` 是否存在
2. 如果存在，加载已完成的chunks
3. 继续处理剩余的chunks
4. 完成后删除checkpoint文件

## 完整参数示例

### 大规模模拟（1e6次，64 workers）

```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --nsim 1000000 \
  --out fap_mc_1e6.npz \
  --checkpoint-interval 100 \
  --resume \
  --statistic h \
  --h-mmax 3 \
  --emin 500 \
  --emax 12000 \
  --nworkers 64 \
  --chunk-size 200 \
  --swarm-size 50 \
  --pso-iter 500 \
  --seed 2025 \
  --evt-fit gev \
  --evt-bootstrap 1000
```

### 带观测参数（计算FAP）

```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --nsim 1000000 \
  --out fap_mc_1e6.npz \
  --checkpoint-interval 100 \
  --resume \
  --obs-best 128.105 197679.920 799364223.341 0.218952962 1.318e-09 \
  --nworkers 64 \
  --chunk-size 200
```

`--obs-best` 参数用于计算观测统计量的FAP，需要5个值：`a1 porb tasc freq fdot`

## Checkpoint机制说明

### Checkpoint保存时机

- 每完成 `--checkpoint-interval` 个chunks时自动保存
- 程序正常完成时，checkpoint文件会被自动删除
- 如果程序中断，checkpoint文件会保留，下次运行可以恢复

### Checkpoint文件内容

checkpoint文件（`.checkpoint.npz`）包含：
- `stats`: 已完成的模拟统计量数组
- `pvals`: 已完成的p值数组
- `best_params`: 已完成的PSO最佳参数
- `aux`: 辅助信息（最佳谐波数等）
- `completed_chunks`: 已完成的chunks数量
- `total_chunks`: 总chunks数量
- `seeds_used`: 已使用的随机种子（用于验证）

### 推荐checkpoint间隔

| 总模拟数 | 推荐chunk_size | 推荐checkpoint_interval | 说明 |
|---------|---------------|------------------------|------|
| 10,000 | 100 | 10 | 小规模，频繁保存 |
| 100,000 | 200 | 50 | 中等规模 |
| 1,000,000 | 200 | 100 | 大规模，平衡保存频率 |
| 10,000,000 | 500 | 200 | 超大规模，减少I/O |

**经验法则：** `checkpoint_interval` 应该让checkpoint文件大小在合理范围内（< 1GB），同时不要太频繁（避免I/O开销）

## 性能优化建议

### 1. chunk_size选择

```bash
# 对于1e6次模拟，64 workers
--chunk-size 200  # 推荐：chunks=5000，并行度良好
--chunk-size 500  # 也可以：chunks=2000，通信开销更小
--chunk-size 100  # 不推荐：chunks=10000，通信开销大
```

### 2. checkpoint_interval选择

```bash
# 平衡保存频率和I/O开销
--checkpoint-interval 100  # 推荐：每100个chunks保存一次
```

### 3. PSO参数优化（加速）

对于大规模模拟，可以适当降低PSO参数：

```bash
--swarm-size 50    # 默认200，降低到50可加速4倍
--pso-iter 500     # 默认2000，降低到500可加速4倍
```

**注意：** 降低PSO参数可能会略微影响搜索精度，但对于FAP估计通常足够。

## 监控进度

脚本会输出详细的进度信息：

```
[10:30:15] INFO Loaded 15730 photons; GTI count=1
[10:30:15] INFO Processing 5000 chunks (starting from 0) with 64 workers
[10:30:20] INFO Submitted 5000 tasks to process pool
[10:35:30] INFO Checkpoint saved: 100/5000 chunks (2.0%)
[10:40:45] INFO Checkpoint saved: 200/5000 chunks (4.0%)
...
```

## 常见问题

### Q: 如何知道checkpoint是否正常工作？

A: 运行时会看到类似日志：
```
[10:30:15] INFO Loaded checkpoint: 2500/5000 chunks completed (50.0%)
[10:30:15] INFO Resuming from checkpoint at chunk 2500
```

### Q: checkpoint文件很大怎么办？

A: checkpoint文件大小 = `已完成模拟数 × 数据大小`。如果太大：
- 增加 `--checkpoint-interval`（减少保存频率）
- 或者定期手动备份并删除checkpoint，重新开始

### Q: 可以手动删除checkpoint文件吗？

A: 可以，但会丢失进度。建议：
- 程序正常完成时，checkpoint会自动删除
- 如果需要重新开始，先备份checkpoint文件

### Q: 如何验证checkpoint的完整性？

A: checkpoint文件包含 `seeds_used` 数组，可以验证：
- 已完成的模拟数量应该等于 `len(seeds_used)`
- 重新运行时会跳过这些seeds

## 与原始脚本的对比

| 特性 | orbit_noise_sim.py | orbit_noise_sim_pso_checkpoint.py |
|------|-------------------|-----------------------------------|
| PSO模式 | ✅ | ✅ |
| Single模式 | ✅ | ❌ |
| Checkpoint | ❌ | ✅ |
| 断点续跑 | ❌ | ✅ |
| 大规模模拟 | ⚠️ 风险高 | ✅ 推荐 |

## 输出文件格式

输出文件（`.npz`）格式与原始脚本兼容，包含：
- `stats`: 统计量数组
- `pvals`: p值数组
- `best_params`: PSO最佳参数
- `aux`: 辅助信息
- `stat_obs`, `fap_empirical`: 如果提供了 `--obs-best`
- `gev_*`: 如果启用了 `--evt-fit gev`
- 其他元数据

可以直接用 `analyze_fap_mc.py` 分析结果。
