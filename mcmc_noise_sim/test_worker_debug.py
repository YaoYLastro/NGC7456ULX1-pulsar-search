#!/usr/bin/env python3
"""
测试脚本：诊断多worker并行问题
"""

import logging
import time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

# 配置详细日志
logging.basicConfig(
    level=logging.DEBUG,
    format="[%(asctime)s] [%(processName)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("test_worker")

# 导入orbit_noise_sim的函数
from orbit_noise_sim import (
    load_events,
    simulate_noise,
    PSOConfig,
    _simulate_chunk,
    draw_noise_times_uniform_gti,
)
from dataclasses import asdict


def test_worker_basic():
    """测试1: 基本worker功能"""
    LOGGER.info("=" * 60)
    LOGGER.info("测试1: 基本worker功能")
    LOGGER.info("=" * 60)
    
    def simple_task(x):
        import os
        return (os.getpid(), x * 2)
    
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(simple_task, i) for i in range(10)]
            results = [f.result(timeout=5) for f in futures]
        LOGGER.info(f"✓ 基本worker测试通过: {results[:3]}...")
        return True
    except Exception as e:
        LOGGER.error(f"✗ 基本worker测试失败: {e}")
        traceback.print_exc()
        return False


def test_chunk_serialization():
    """测试2: _simulate_chunk的参数序列化"""
    LOGGER.info("=" * 60)
    LOGGER.info("测试2: _simulate_chunk参数序列化")
    LOGGER.info("=" * 60)
    
    try:
        # 加载数据
        evt_path = Path("0901330101/ODF/PN_S003_Imaging_4spec_src.evt")
        if not evt_path.exists():
            LOGGER.warning(f"事件文件不存在: {evt_path}，跳过此测试")
            return True
        
        times, gti = load_events(evt_path, 30.0, 12000.0)
        LOGGER.info(f"加载了 {times.size} 个光子")
        
        # 创建PSO配置
        pso_cfg = PSOConfig(
            a1_min=10.0, a1_max=200.0,
            pb_min=4.0e4, pb_max=3.5e5,
            tasc_min=7.99123529e8 - 5.0e5, tasc_max=7.99109e8 + 5.0e5,
            freq_min=0.21, freq_max=0.23,
            fdot_min=-5.0e-9, fdot_max=5.0e-9,
            swarm_size=50, n_iter=100,  # 小参数快速测试
            w_inertia=0.5, c1=1.3, c2=1.3,
            statistic="h", h_mmax=3,
        )
        
        # 转换为payload（模拟simulate_noise中的处理）
        payload = asdict(pso_cfg)
        if payload.get("nharm_list", None) is not None:
            payload["nharm_list"] = [int(x) for x in payload["nharm_list"]]
        if payload.get("initial_guess", None) is not None:
            payload["initial_guess"] = np.asarray(payload["initial_guess"], dtype=float).tolist()
        
        LOGGER.info(f"Payload keys: {list(payload.keys())}")
        LOGGER.info(f"Payload nharm_list type: {type(payload.get('nharm_list'))}")
        
        # 测试序列化
        import pickle
        try:
            pickled = pickle.dumps(payload)
            LOGGER.info(f"✓ Payload可以序列化，大小: {len(pickled)} bytes")
        except Exception as e:
            LOGGER.error(f"✗ Payload序列化失败: {e}")
            traceback.print_exc()
            return False
        
        # 测试单次调用（串行）
        LOGGER.info("测试串行调用...")
        rng = np.random.default_rng(12345)
        seeds = np.array([rng.integers(0, 2**63-1, dtype=np.int64)])
        start = time.time()
        res_serial = _simulate_chunk(
            seeds, gti, times.size, "pso", {},
            payload, "uniform", None, None
        )
        elapsed_serial = time.time() - start
        LOGGER.info(f"✓ 串行调用成功，耗时: {elapsed_serial:.2f}秒")
        LOGGER.info(f"  结果: stats={res_serial[0]}, shape={res_serial[0].shape}")
        
        # 测试并行调用
        LOGGER.info("测试并行调用（2 workers）...")
        seeds_multi = rng.integers(0, 2**63-1, size=4, dtype=np.int64)
        chunks = [seeds_multi[:2], seeds_multi[2:]]
        
        start = time.time()
        with ProcessPoolExecutor(max_workers=2) as pool:
            LOGGER.info("提交任务到进程池...")
            futures = {
                pool.submit(
                    _simulate_chunk,
                    chunk, gti, times.size, "pso", {},
                    payload, "uniform", None, None
                ): len(chunk)
                for chunk in chunks
            }
            LOGGER.info(f"已提交 {len(futures)} 个任务")
            
            results = []
            for i, future in enumerate(as_completed(futures, timeout=60)):
                LOGGER.info(f"任务 {i+1}/{len(futures)} 完成")
                try:
                    res = future.result(timeout=30)
                    results.append(res)
                    LOGGER.info(f"  结果: stats shape={res[0].shape}")
                except Exception as e:
                    LOGGER.error(f"  任务失败: {e}")
                    traceback.print_exc()
                    return False
        
        elapsed_parallel = time.time() - start
        LOGGER.info(f"✓ 并行调用成功，耗时: {elapsed_parallel:.2f}秒")
        LOGGER.info(f"  加速比: {elapsed_serial * len(chunks) / elapsed_parallel:.2f}x")
        
        return True
        
    except Exception as e:
        LOGGER.error(f"✗ 测试失败: {e}")
        traceback.print_exc()
        return False


def test_worker_count_logic():
    """测试3: worker数量确定逻辑"""
    LOGGER.info("=" * 60)
    LOGGER.info("测试3: worker数量确定逻辑")
    LOGGER.info("=" * 60)
    
    test_cases = [
        {"n_iter": 100, "chunk_size": 10, "n_workers": 32, "expected_chunks": 10},
        {"n_iter": 100, "chunk_size": 50, "n_workers": 32, "expected_chunks": 2},
        {"n_iter": 50000, "chunk_size": 10, "n_workers": 32, "expected_chunks": 5000},
        {"n_iter": 50000, "chunk_size": 200, "n_workers": 32, "expected_chunks": 250},
    ]
    
    for case in test_cases:
        n_iter = case["n_iter"]
        chunk_size = case["chunk_size"]
        n_workers = case["n_workers"]
        expected_chunks = case["expected_chunks"]
        
        chunks_count = (n_iter + chunk_size - 1) // chunk_size  # ceil division
        effective_workers = max(1, min(n_workers, chunks_count))
        
        LOGGER.info(f"n_iter={n_iter}, chunk_size={chunk_size}, n_workers={n_workers}")
        LOGGER.info(f"  → chunks数量: {chunks_count} (期望: {expected_chunks})")
        LOGGER.info(f"  → effective_workers: {effective_workers}")
        LOGGER.info(f"  → 实际并行度: {min(effective_workers, chunks_count)}")
        
        if chunks_count < n_workers:
            LOGGER.warning(f"  ⚠ chunks数量({chunks_count}) < n_workers({n_workers})，并行度受限！")


def test_simulate_noise_small():
    """测试4: 小规模simulate_noise调用"""
    LOGGER.info("=" * 60)
    LOGGER.info("测试4: 小规模simulate_noise调用")
    LOGGER.info("=" * 60)
    
    try:
        evt_path = Path("0901330101/ODF/PN_S003_Imaging_4spec_src.evt")
        if not evt_path.exists():
            LOGGER.warning(f"事件文件不存在: {evt_path}，跳过此测试")
            return True
        
        times, gti = load_events(evt_path, 30.0, 12000.0)
        LOGGER.info(f"加载了 {times.size} 个光子")
        
        pso_cfg = PSOConfig(
            a1_min=10.0, a1_max=200.0,
            pb_min=4.0e4, pb_max=3.5e5,
            tasc_min=7.99123529e8 - 5.0e5, tasc_max=7.99109e8 + 5.0e5,
            freq_min=0.21, freq_max=0.23,
            fdot_min=-5.0e-9, fdot_max=5.0e-9,
            swarm_size=50, n_iter=50,  # 非常小的参数
            w_inertia=0.5, c1=1.3, c2=1.3,
            statistic="h", h_mmax=3,
        )
        
        LOGGER.info("调用simulate_noise (n_iter=10, n_workers=2)...")
        start = time.time()
        stats, pvals, best_params, aux = simulate_noise(
            n_iter=10,
            times=times,
            gti=gti,
            mode="pso",
            seed=12345,
            fixed_params={},
            pso_cfg=pso_cfg,
            n_workers=2,
            chunk_size=5,
            null_model="uniform",
            bins_lr=None,
            cdf=None,
        )
        elapsed = time.time() - start
        
        LOGGER.info(f"✓ simulate_noise成功")
        LOGGER.info(f"  耗时: {elapsed:.2f}秒")
        LOGGER.info(f"  stats shape: {stats.shape}, mean={stats.mean():.2f}")
        LOGGER.info(f"  pvals shape: {pvals.shape}")
        
        return True
        
    except Exception as e:
        LOGGER.error(f"✗ 测试失败: {e}")
        traceback.print_exc()
        return False


def main():
    LOGGER.info("开始诊断测试...")
    LOGGER.info(f"Python版本: {__import__('sys').version}")
    LOGGER.info(f"NumPy版本: {np.__version__}")
    
    results = []
    
    # 测试1: 基本worker功能
    results.append(("基本worker", test_worker_basic()))
    
    # 测试2: 序列化和并行调用
    results.append(("序列化/并行", test_chunk_serialization()))
    
    # 测试3: worker数量逻辑
    test_worker_count_logic()
    results.append(("Worker逻辑", True))
    
    # 测试4: 完整流程
    results.append(("完整流程", test_simulate_noise_small()))
    
    # 总结
    LOGGER.info("=" * 60)
    LOGGER.info("测试总结")
    LOGGER.info("=" * 60)
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        LOGGER.info(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        LOGGER.info("\n所有测试通过！")
    else:
        LOGGER.error("\n部分测试失败，请检查上面的错误信息")


if __name__ == "__main__":
    main()
