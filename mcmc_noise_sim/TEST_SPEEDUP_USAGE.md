# 多进程加速测试脚本使用说明

## 快速开始

### 快速测试（推荐）
```bash
python test_multiprocess_speedup.py --quick
```

这会测试：
- 串行基准（1 worker）
- 2进程并行
- 4进程并行  
- 8进程并行

使用快速PSO参数（swarm_size=50, pso_iter=50），每个配置20次模拟。

### 完整测试
```bash
python test_multiprocess_speedup.py
```

这会测试更多配置组合，包括不同chunk_size的影响。

### 指定事件文件
```bash
python test_multiprocess_speedup.py --evt /path/to/your/event_file.evt --quick
```

## 输出说明

测试会显示：

1. **配置信息**：
   - chunks数量
   - effective_workers（实际使用的进程数）
   - 每个chunk包含的模拟次数

2. **性能指标**：
   - 耗时（秒）
   - 速度（模拟/秒）
   - 吞吐量（chunks/秒）

3. **性能对比总结**：
   - 不同配置的耗时对比
   - 加速比（相对于串行基准）
   - 推荐的最佳配置

4. **chunk_size影响分析**：
   - 不同chunk_size对性能的影响
   - 帮助选择最优chunk_size

## 示例输出

```
======================================================================
PSO模式性能对比:
n_iter   chunk_size   workers    耗时(秒)     速度(sim/s)     加速比    
----------------------------------------------------------------------
20       10           1           245.32       0.08           1.00x
20       10           2           125.45       0.16           1.96x
20       10           4           65.23        0.31           3.76x
20       10           8           35.12        0.57           6.99x

推荐配置:
PSO模式最佳配置: workers=8, chunk_size=10, 速度=0.57 sim/s
```

## 注意事项

1. **PSO模式较慢**：每次模拟需要运行完整的PSO搜索，所以测试时间较长
2. **快速参数**：测试使用较小的PSO参数（swarm_size=50, pso_iter=50）以加快测试
3. **实际使用**：实际运行大规模模拟时，建议使用更大的chunk_size（如200）

## 如何解读结果

- **加速比接近workers数**：并行效率高 ✓
- **加速比远小于workers数**：可能有通信开销或负载不均 ⚠️
- **chunks数量 < workers数量**：并行度受限，建议增加chunk_size或减少workers

## 推荐配置（基于测试结果）

对于50000次PSO模拟：
```bash
--nworkers 32 --chunk-size 200
```

这样可以：
- 充分利用32个进程
- 减少通信开销（250个chunks vs 5000个chunks）
- 保持良好的负载均衡
