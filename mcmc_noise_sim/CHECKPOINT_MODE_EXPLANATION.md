# Checkpoint保存模式说明

## 当前实现

### 默认模式：覆盖模式（Overwrite）

**行为：**
- 每次保存checkpoint时，**覆盖**同一个文件：`{out}.checkpoint.npz`
- 只保留最后一次保存的checkpoint
- 如果程序中断，只能从最后一次保存点恢复

**优点：**
- 节省磁盘空间
- 简单直接
- 适合大多数场景

**缺点：**
- 无法回溯到更早的checkpoint
- 如果最后一次保存后程序立即崩溃，可能丢失部分进度

**示例：**
```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt events.evt --nsim 1000000 \
  --out results.npz \
  --checkpoint-interval 100 \
  --resume
```

### 历史模式：保留历史（Keep History）

**行为：**
- 每次保存checkpoint时：
  1. 保存一个带时间戳的历史文件：`{out}_history_YYYYMMDD_HHMMSS.npz`
  2. 同时更新主checkpoint文件：`{out}.checkpoint.npz`
- 可以回溯到任意历史checkpoint

**优点：**
- 可以回溯到更早的checkpoint
- 更安全，不会丢失进度
- 可以分析不同时间点的中间结果

**缺点：**
- 占用更多磁盘空间
- 需要手动清理历史文件

**使用方法：**
```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt events.evt --nsim 1000000 \
  --out results.npz \
  --checkpoint-interval 100 \
  --resume \
  --keep-checkpoint-history  # 添加这个参数
```

## 文件结构对比

### 覆盖模式（默认）

```
results.npz                    # 最终结果
results.checkpoint.npz         # 当前checkpoint（覆盖更新）
```

### 历史模式（--keep-checkpoint-history）

```
results.npz                                    # 最终结果
results.checkpoint.npz                         # 当前checkpoint（覆盖更新）
results.checkpoint_history_20250115_103045.npz # 历史checkpoint 1
results.checkpoint_history_20250115_104530.npz # 历史checkpoint 2
results.checkpoint_history_20250115_110015.npz # 历史checkpoint 3
...
```

## 使用建议

### 何时使用覆盖模式（默认）

- ✅ 磁盘空间有限
- ✅ 只需要从最后一次保存点恢复
- ✅ 大多数常规场景

### 何时使用历史模式

- ✅ 非常重要的长时间运行任务（如1e6次模拟）
- ✅ 需要分析中间结果
- ✅ 担心最后一次保存后立即崩溃
- ✅ 磁盘空间充足

## 恢复方式

### 从主checkpoint恢复（两种模式都支持）

```bash
# 自动从 results.checkpoint.npz 恢复
python orbit_noise_sim_pso_checkpoint.py \
  --evt events.evt --nsim 1000000 \
  --out results.npz \
  --resume
```

### 从历史checkpoint恢复（仅历史模式）

如果需要从特定的历史checkpoint恢复：

1. **方法1：重命名历史文件**
```bash
# 将历史checkpoint重命名为主checkpoint
cp results.checkpoint_history_20250115_104530.npz results.checkpoint.npz

# 然后正常恢复
python orbit_noise_sim_pso_checkpoint.py \
  --evt events.evt --nsim 1000000 \
  --out results.npz \
  --resume
```

2. **方法2：指定checkpoint文件**
```bash
python orbit_noise_sim_pso_checkpoint.py \
  --evt events.evt --nsim 1000000 \
  --out results.npz \
  --checkpoint-file results.checkpoint_history_20250115_104530.npz \
  --resume
```

## 清理历史文件

历史模式会产生多个checkpoint文件，完成后可以清理：

```bash
# 删除所有历史checkpoint文件（保留主checkpoint）
rm results.checkpoint_history_*.npz

# 或者只保留最近的几个
ls -t results.checkpoint_history_*.npz | tail -n +4 | xargs rm
```

## 总结

| 模式 | 参数 | 文件数 | 磁盘占用 | 安全性 | 推荐场景 |
|------|------|--------|---------|--------|---------|
| **覆盖模式** | 默认 | 1个 | 小 | 中等 | 常规使用 |
| **历史模式** | `--keep-checkpoint-history` | 多个 | 大 | 高 | 重要任务 |

**建议：**
- 对于1e6次模拟这种长时间任务，推荐使用 `--keep-checkpoint-history`
- 对于常规任务，使用默认的覆盖模式即可
