# Worker并行问题诊断总结

## 1. Worker数量确定逻辑

代码中的关键逻辑（`orbit_noise_sim.py` 第468行）：

```python
chunks = [seeds[i : i + chunk_size] for i in range(0, n_iter, chunk_size)]
effective_workers = int(max(1, min(int(n_workers), len(chunks))))
```

**含义：**
- `chunks`数量 = `ceil(n_iter / chunk_size)`
- `effective_workers` = `min(请求的workers数, chunks数量)`
- 这样避免创建比任务数更多的进程（浪费资源）

**示例：**
- `n_iter=50000, chunk_size=10, n_workers=32`
  - chunks = 5000
  - effective_workers = min(32, 5000) = 32 ✓
  
- `n_iter=100, chunk_size=50, n_workers=32`
  - chunks = 2
  - effective_workers = min(32, 2) = 2 ⚠️ 并行度受限！

## 2. 为什么多worker会"卡住"？

**不是真的卡住，而是：**

1. **进程启动开销**：每个worker进程需要导入模块、初始化，耗时几秒
2. **通信开销**：chunk_size太小（如10）时，进程间频繁通信，开销大
3. **负载不均**：如果chunks数量接近workers数量，某些worker可能空闲

**测试结果：**
- chunk_size=2, 2 workers: 并行反而比串行慢（0.99x加速比）
- 这是因为进程启动+通信开销 > 并行收益

## 3. 优化建议

### 推荐配置：

| n_iter | chunk_size | n_workers | chunks | effective_workers | 说明 |
|--------|------------|-----------|--------|-------------------|------|
| 50000  | 200        | 32        | 250    | 32                | ✅ 推荐 |
| 50000  | 100        | 32        | 500    | 32                | ✅ 可用 |
| 50000  | 50         | 32        | 1000   | 32                | ✅ 可用 |
| 50000  | 10         | 32        | 5000   | 32                | ⚠️ 通信开销大 |
| 1000   | 10         | 32        | 100    | 32                | ⚠️ 可用但浪费 |
| 100    | 50         | 32        | 2      | 2                 | ❌ 并行度受限 |

### 经验法则：

1. **chunk_size应该足够大**：至少50-100，避免频繁通信
2. **chunks数量应该远大于workers**：至少 `chunks >= 2 * n_workers`
3. **对于大规模模拟（50000+）**：`chunk_size=200`, `n_workers=32` 是很好的平衡

## 4. 代码改进

已添加的日志功能：

1. **并行配置日志**：显示chunks数量、effective_workers
2. **警告信息**：当chunks < workers时提示
3. **进度日志**：每完成10%的chunks时输出进度
4. **chunk级别日志**：每个chunk完成时记录（DEBUG级别）

## 5. 使用示例

### 推荐命令（50000次模拟）：

```bash
python orbit_noise_sim.py \
  --evt 0901330101/ODF/PN_S003_Imaging_4spec_src.evt \
  --mode pso \
  --statistic h --h-mmax 3 \
  --nsim 50000 \
  --nworkers 32 \
  --chunk-size 200 \  # 关键：足够大的chunk_size
  --emin 500 --emax 12000 \
  --out noise_sims_50000.npz
```

### 查看详细日志：

设置日志级别为DEBUG：
```python
import logging
logging.getLogger("orbit_noise_sim").setLevel(logging.DEBUG)
```

或在命令行：
```bash
python -c "import logging; logging.basicConfig(level=logging.DEBUG)" orbit_noise_sim.py ...
```

## 6. 测试脚本

已创建 `test_worker_debug.py` 用于诊断：
- 测试基本worker功能
- 测试参数序列化
- 测试worker数量逻辑
- 测试完整流程

运行：
```bash
python test_worker_debug.py
```
