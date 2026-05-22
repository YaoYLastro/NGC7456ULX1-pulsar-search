# chunk_size vs workers 的区别

## 基本概念

### `workers` (n_workers)
- **含义**：同时运行的**进程数量**
- **作用**：决定并行度（有多少个CPU核心同时工作）
- **例子**：`--nworkers 32` 表示同时启动32个进程

### `chunk_size`
- **含义**：每个**任务单元**包含多少个模拟
- **作用**：决定任务粒度（一次提交多少个模拟给worker处理）
- **例子**：`--chunk-size 200` 表示每个任务包含200次模拟

## 它们的关系

```
总模拟数 (n_iter) = 50000
chunk_size = 200
→ chunks数量 = ceil(50000 / 200) = 250个任务

workers = 32
→ 同时运行32个进程

effective_workers = min(32, 250) = 32
→ 实际使用32个进程并行处理250个任务
```

## 工作流程示意

```
时间轴：
t=0s:  启动32个worker进程
       Worker1-32 都空闲，等待任务

t=1s:  提交250个chunks到任务队列
       Worker1 领取 chunk1 (200次模拟) → 开始计算
       Worker2 领取 chunk2 (200次模拟) → 开始计算
       ...
       Worker32 领取 chunk32 (200次模拟) → 开始计算
       chunk33-250 在队列中等待

t=30s: Worker1 完成 chunk1 → 领取 chunk33
       Worker2 完成 chunk2 → 领取 chunk34
       ... (继续处理剩余chunks)

t=60s: 所有250个chunks处理完成
```

## 关键区别

| 参数 | 控制什么 | 影响什么 | 如何选择 |
|------|---------|---------|---------|
| **workers** | 并行进程数 | CPU利用率、内存占用 | 通常 = CPU核心数（如32） |
| **chunk_size** | 任务粒度 | 通信开销、负载均衡 | 越大越好，但要平衡内存 |

## 为什么需要chunk_size？

### 如果没有chunking（chunk_size=1）：
```
50000次模拟 = 50000个独立任务
→ 需要50000次进程间通信
→ 通信开销巨大！
```

### 使用chunking（chunk_size=200）：
```
50000次模拟 = 250个任务
→ 只需要250次进程间通信
→ 通信开销减少200倍！
```

## 实际例子

### 例子1：chunk_size太小
```bash
--nsim 50000 --chunk-size 10 --nworkers 32
```
- chunks = 5000个
- workers = 32个
- **问题**：需要5000次进程间通信，开销大
- **结果**：并行效率低

### 例子2：chunk_size合适
```bash
--nsim 50000 --chunk-size 200 --nworkers 32
```
- chunks = 250个
- workers = 32个
- **优势**：只需要250次通信，开销小
- **结果**：并行效率高

### 例子3：chunk_size太大
```bash
--nsim 50000 --chunk-size 10000 --nworkers 32
```
- chunks = 5个
- workers = 32个
- **问题**：effective_workers = min(32, 5) = 5
- **结果**：只有5个进程在工作，浪费27个进程

## 代码中的体现

```python
# 1. 将总模拟数分成chunks
chunks = [
    seeds[i : i + chunk_size]  # 每个chunk包含chunk_size个模拟
    for i in range(0, n_iter, chunk_size)
]
# chunks数量 = ceil(n_iter / chunk_size)

# 2. 确定实际使用的worker数量
effective_workers = min(n_workers, len(chunks))
# 不能超过chunks数量（否则有worker会空闲）

# 3. 并行执行
with ProcessPoolExecutor(max_workers=effective_workers) as pool:
    # 提交所有chunks到进程池
    futures = {
        pool.submit(_simulate_chunk, chunk, ...): len(chunk)
        for chunk in chunks  # 250个chunks
    }
    # 32个worker并行处理这250个chunks
```

## 选择建议

### 对于大规模模拟（50000+）：
```bash
--nworkers 32 --chunk-size 200
```
- ✅ chunks数量(250) >> workers数量(32)
- ✅ 通信开销小
- ✅ 负载均衡好

### 对于小规模模拟（1000-）：
```bash
--nworkers 8 --chunk-size 50
```
- ✅ 避免chunks数量太少
- ✅ 保持合理的并行度

### 经验法则：
1. **chunk_size应该足够大**：至少50-100，减少通信开销
2. **chunks数量应该远大于workers**：`chunks >= 2 * workers`
3. **workers通常等于CPU核心数**：充分利用硬件

## 总结

- **workers** = 并行度（多少进程同时工作）
- **chunk_size** = 任务粒度（每个任务包含多少工作）
- **chunks** = 总任务数（总模拟数 / chunk_size）
- **effective_workers** = 实际并行度（min(workers, chunks)）

两者配合使用才能实现高效的并行计算！
