#!/usr/bin/env python3
"""
测试多进程加速效果
比较不同配置下的串行vs并行性能
"""

import logging
import time
from pathlib import Path
import numpy as np
import sys

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("test_speedup")

# 导入orbit_noise_sim的函数
try:
    from orbit_noise_sim import (
        load_events,
        simulate_noise,
        PSOConfig,
    )
except ImportError as e:
    LOGGER.error(f"无法导入orbit_noise_sim: {e}")
    sys.exit(1)


def test_configuration(
    evt_path: Path,
    n_iter: int,
    chunk_size: int,
    n_workers: int,
    mode: str = "single",
    pso_iter: int = 50,
    swarm_size: int = 50,
):
    """测试单个配置的性能"""
    LOGGER.info("=" * 70)
    LOGGER.info(
        f"测试配置: n_iter={n_iter}, chunk_size={chunk_size}, "
        f"n_workers={n_workers}, mode={mode}"
    )
    LOGGER.info("=" * 70)
    
    # 加载数据
    try:
        times, gti = load_events(evt_path, 30.0, 12000.0)
        LOGGER.info(f"✓ 加载了 {times.size} 个光子")
    except Exception as e:
        LOGGER.error(f"✗ 加载事件文件失败: {e}")
        return None
    
    # 准备PSO配置（如果mode=pso）或fixed_params（如果mode=single）
    pso_cfg = None
    fixed_params = {}
    
    if mode == "pso":
        pso_cfg = PSOConfig(
            a1_min=10.0, a1_max=200.0,
            pb_min=4.0e4, pb_max=3.5e5,
            tasc_min=7.99123529e8 - 5.0e5, tasc_max=7.99109e8 + 5.0e5,
            freq_min=0.21, freq_max=0.23,
            fdot_min=-5.0e-9, fdot_max=5.0e-9,
            swarm_size=swarm_size,
            n_iter=pso_iter,
            w_inertia=0.5, c1=1.3, c2=1.3,
            statistic="h", h_mmax=3,
        )
    elif mode == "single":
        # Single模式需要固定参数
        fixed_params = {
            "a1": 128.105,
            "porb": 197679.920,
            "tasc": 799364223.341,
            "freq": 0.218952962,
            "fdot": 1.318e-09,
        }
    
    # 计算chunks数量
    chunks_count = (n_iter + chunk_size - 1) // chunk_size
    effective_workers = min(n_workers, chunks_count)
    
    LOGGER.info(f"配置信息:")
    LOGGER.info(f"  - chunks数量: {chunks_count}")
    LOGGER.info(f"  - effective_workers: {effective_workers}")
    LOGGER.info(f"  - 每个chunk包含: {chunk_size} 次模拟")
    
    if chunks_count < n_workers:
        LOGGER.warning(
            f"  ⚠ chunks({chunks_count}) < workers({n_workers}), "
            f"并行度受限！"
        )
    
    # 运行测试
    try:
        start_time = time.time()
        stats, pvals, best_params, aux = simulate_noise(
            n_iter=n_iter,
            times=times,
            gti=gti,
            mode=mode,
            seed=12345,
            fixed_params=fixed_params,
            pso_cfg=pso_cfg,
            n_workers=n_workers,
            chunk_size=chunk_size,
            null_model="uniform",
            bins_lr=None,
            cdf=None,
        )
        elapsed = time.time() - start_time
        
        # 计算性能指标
        sims_per_sec = n_iter / elapsed if elapsed > 0 else 0
        chunks_per_sec = chunks_count / elapsed if elapsed > 0 else 0
        
        result = {
            "n_iter": n_iter,
            "chunk_size": chunk_size,
            "n_workers": n_workers,
            "effective_workers": effective_workers,
            "chunks_count": chunks_count,
            "mode": mode,
            "elapsed": elapsed,
            "sims_per_sec": sims_per_sec,
            "chunks_per_sec": chunks_per_sec,
            "stats_mean": float(stats.mean()),
            "stats_max": float(stats.max()),
        }
        
        LOGGER.info("✓ 测试完成")
        LOGGER.info(f"  耗时: {elapsed:.2f} 秒")
        LOGGER.info(f"  速度: {sims_per_sec:.2f} 模拟/秒")
        LOGGER.info(f"  吞吐: {chunks_per_sec:.2f} chunks/秒")
        LOGGER.info(f"  统计量: mean={result['stats_mean']:.2f}, max={result['stats_max']:.2f}")
        
        return result
        
    except Exception as e:
        LOGGER.error(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def compare_configurations(evt_path: Path):
    """比较不同配置的性能"""
    LOGGER.info("\n" + "=" * 70)
    LOGGER.info("PSO模式多进程加速测试")
    LOGGER.info("=" * 70)
    
    # 测试配置列表（只测试PSO模式）
    test_configs = [
        # (n_iter, chunk_size, n_workers, mode, pso_iter, swarm_size)
        # 1. 串行基准（PSO模式，快速参数）
        (20, 10, 1, "pso", 50, 50),
        
        # 2. 小规模并行（PSO模式）
        (20, 10, 2, "pso", 50, 50),
        (20, 10, 4, "pso", 50, 50),
        (20, 10, 8, "pso", 50, 50),
        
        # 3. 中等规模（PSO模式，不同chunk_size）
        (50, 10, 4, "pso", 50, 50),
        (50, 25, 4, "pso", 50, 50),
        (50, 50, 4, "pso", 50, 50),
        
        # 4. 更大规模并行测试
        (100, 20, 8, "pso", 50, 50),
        (100, 50, 8, "pso", 50, 50),
    ]
    
    results = []
    
    for config in test_configs:
        n_iter, chunk_size, n_workers, mode, pso_iter, swarm_size = config
        result = test_configuration(
            evt_path, n_iter, chunk_size, n_workers, mode, pso_iter, swarm_size
        )
        if result:
            results.append(result)
        LOGGER.info("")  # 空行分隔
    
    # 分析结果
    LOGGER.info("=" * 70)
    LOGGER.info("PSO模式性能对比总结")
    LOGGER.info("=" * 70)
    
    if not results:
        LOGGER.error("没有成功的测试结果")
        return
    
    # PSO模式对比
    pso_results = [r for r in results if r["mode"] == "pso"]
    
    if pso_results:
        LOGGER.info("\nPSO模式性能对比:")
        LOGGER.info(f"{'n_iter':<8} {'chunk_size':<12} {'workers':<10} {'耗时(秒)':<12} {'速度(sim/s)':<15} {'加速比':<10}")
        LOGGER.info("-" * 70)
        
        # 找到基准（串行）
        baseline = None
        for r in pso_results:
            if r["n_workers"] == 1:
                baseline = r
                break
        
        for r in sorted(pso_results, key=lambda x: (x["n_iter"], x["n_workers"])):
            speedup = baseline["elapsed"] / r["elapsed"] if baseline and r["n_workers"] > 1 else 1.0
            LOGGER.info(
                f"{r['n_iter']:<8} {r['chunk_size']:<12} {r['n_workers']:<10} "
                f"{r['elapsed']:<12.2f} {r['sims_per_sec']:<15.2f} {speedup:<10.2f}x"
            )
    
    # 推荐配置
    LOGGER.info("\n" + "=" * 70)
    LOGGER.info("推荐配置")
    LOGGER.info("=" * 70)
    
    if pso_results:
        best_pso = max(
            [r for r in pso_results if r["n_workers"] > 1],
            key=lambda x: x["sims_per_sec"]
        )
        LOGGER.info(
            f"PSO模式最佳配置: workers={best_pso['n_workers']}, "
            f"chunk_size={best_pso['chunk_size']}, "
            f"速度={best_pso['sims_per_sec']:.2f} sim/s"
        )
        
        # 分析不同chunk_size的影响
        LOGGER.info("\n不同chunk_size的影响:")
        chunk_groups = {}
        for r in pso_results:
            key = (r["n_iter"], r["n_workers"])
            if key not in chunk_groups:
                chunk_groups[key] = []
            chunk_groups[key].append(r)
        
        for (n_iter, n_workers), group in sorted(chunk_groups.items()):
            if len(group) > 1:
                LOGGER.info(f"  n_iter={n_iter}, workers={n_workers}:")
                for r in sorted(group, key=lambda x: x["chunk_size"]):
                    LOGGER.info(
                        f"    chunk_size={r['chunk_size']:<6} -> "
                        f"{r['sims_per_sec']:.2f} sim/s, "
                        f"{r['chunks_per_sec']:.2f} chunks/s"
                    )


def quick_test(evt_path: Path):
    """快速测试：只测试关键配置"""
    LOGGER.info("\n" + "=" * 70)
    LOGGER.info("快速测试（PSO模式，只测试关键配置）")
    LOGGER.info("=" * 70)
    
    # PSO模式快速测试（使用快速参数）
    configs = [
        (20, 10, 1, "pso", 50, 50),   # 串行基准
        (20, 10, 2, "pso", 50, 50),   # 2进程
        (20, 10, 4, "pso", 50, 50),   # 4进程
        (20, 10, 8, "pso", 50, 50),   # 8进程
    ]
    
    results = []
    for config in configs:
        if len(config) == 4:
            n_iter, chunk_size, n_workers, mode = config
            pso_iter, swarm_size = 50, 50
        else:
            n_iter, chunk_size, n_workers, mode, pso_iter, swarm_size = config
        result = test_configuration(evt_path, n_iter, chunk_size, n_workers, mode, pso_iter, swarm_size)
        if result:
            results.append(result)
        LOGGER.info("")
    
    # 计算加速比
    if len(results) >= 2:
        baseline = results[0]  # 串行
        LOGGER.info("=" * 70)
        LOGGER.info("加速比分析")
        LOGGER.info("=" * 70)
        for r in results[1:]:
            speedup = baseline["elapsed"] / r["elapsed"]
            efficiency = speedup / r["n_workers"] * 100
            LOGGER.info(
                f"{r['n_workers']} workers: "
                f"加速比={speedup:.2f}x, "
                f"效率={efficiency:.1f}% "
                f"(理想情况应该是{r['n_workers']}x)"
            )


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="测试多进程加速效果")
    parser.add_argument(
        "--evt",
        type=Path,
        default=Path("0901330101/ODF/PN_S003_Imaging_4spec_src.evt"),
        help="事件文件路径",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速测试（只测试关键配置）",
    )
    args = parser.parse_args()
    
    evt_path = args.evt
    if not evt_path.exists():
        LOGGER.error(f"事件文件不存在: {evt_path}")
        LOGGER.info("请使用 --evt 指定正确的事件文件路径")
        sys.exit(1)
    
    if args.quick:
        quick_test(evt_path)
    else:
        compare_configurations(evt_path)
    
    LOGGER.info("\n测试完成！")


if __name__ == "__main__":
    main()
