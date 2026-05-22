#!/usr/bin/env python3
"""
PSO模式的噪声模拟脚本（带checkpoint功能）

支持定期保存中间结果，避免程序中断后重新运行。
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
from astropy.io import fits
from scipy.stats import genextreme  # type: ignore

try:
    from tqdm import tqdm  # type: ignore
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(kwargs.get("total", 0))

# 导入orbit_noise_sim中的函数
from orbit_noise_sim import (
    load_events,
    PSOConfig,
    empirical_fap,
    _simulate_chunk,
    build_piecewise_rate,
    eval_stat,
    _clip_params_to_bounds,
)

LOGGER = logging.getLogger("orbit_noise_sim_pso")

def setup_logging(debug: bool = False):
    """设置日志级别和格式"""
    level = logging.DEBUG if debug else logging.INFO
    format_str = "[%(asctime)s] [%(processName)s] [%(levelname)s] %(message)s" if debug else "[%(asctime)s] %(levelname)s %(message)s"
    logging.basicConfig(
        level=level,
        format=format_str,
        datefmt="%H:%M:%S",
        force=True,  # 覆盖之前的配置
    )


def _npz_get(data: np.lib.npyio.NpzFile, key: str, default):
    """Safe getter for optional keys in npz payloads."""
    return data[key] if key in data.files else default


def load_checkpoint(checkpoint_path: Path) -> dict | None:
    """加载checkpoint文件"""
    if not checkpoint_path.exists():
        return None
    
    try:
        data = np.load(checkpoint_path, allow_pickle=True)
        checkpoint = {
            "stats": data["stats"],
            "pvals": data["pvals"],
            "best_params": _npz_get(data, "best_params", None),
            "aux": data["aux"],
            "completed_chunks": int(_npz_get(data, "completed_chunks", 0)),
            "total_chunks": int(_npz_get(data, "total_chunks", 0)),
            "chunk_size": int(_npz_get(data, "chunk_size", 0)),
            "seeds_used": _npz_get(data, "seeds_used", np.array([], dtype=np.int64)),
            "completed_indices": _npz_get(data, "completed_indices", np.array([], dtype=np.int64)),
        }
        LOGGER.info(
            "Loaded checkpoint: %d/%d chunks completed (%.1f%%)",
            checkpoint["completed_chunks"],
            checkpoint["total_chunks"],
            100 * checkpoint["completed_chunks"] / checkpoint["total_chunks"] if checkpoint["total_chunks"] > 0 else 0,
        )
        return checkpoint
    except Exception as e:
        LOGGER.warning("Failed to load checkpoint: %s", e)
        return None


def save_checkpoint(
    checkpoint_path: Path,
    stats: np.ndarray,
    pvals: np.ndarray,
    best_params: np.ndarray | None,
    aux: np.ndarray,
    completed_chunks: int,
    total_chunks: int,
    chunk_size: int,
    seeds_used: np.ndarray,
    completed_indices: np.ndarray,
    metadata: dict,
    keep_history: bool = False,
):
    """
    保存checkpoint文件
    
    Args:
        keep_history: 如果True，保留历史checkpoint（带时间戳），否则覆盖
    """
    checkpoint_data = {
        "stats": stats,
        "pvals": pvals,
        "aux": aux,
        "completed_chunks": completed_chunks,
        "total_chunks": total_chunks,
        "chunk_size": chunk_size,
        "seeds_used": seeds_used,
        "completed_indices": completed_indices,
        **metadata,
    }
    if best_params is not None:
        checkpoint_data["best_params"] = best_params
    
    try:
        history_info = ""
        if keep_history:
            # 保留历史：保存为带时间戳的文件，同时更新主checkpoint
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            history_path = checkpoint_path.parent / (
                checkpoint_path.stem + f"_history_{timestamp}.npz"
            )
            np.savez(history_path, **checkpoint_data)
            history_info = f" (history: {history_path.name})"
            LOGGER.debug("Saved history checkpoint: %s", history_path)
        
        # 总是保存/更新主checkpoint文件
        np.savez(checkpoint_path, **checkpoint_data)
        LOGGER.info(
            "Checkpoint saved: %d/%d chunks (%.1f%%)%s",
            completed_chunks,
            total_chunks,
            100 * completed_chunks / total_chunks if total_chunks > 0 else 0,
            history_info,
        )
    except Exception as e:
        LOGGER.error("Failed to save checkpoint: %s", e)


def simulate_noise_with_checkpoint(
    n_iter: int,
    times: np.ndarray,
    gti: np.ndarray,
    pso_cfg: PSOConfig,
    n_workers: int,
    chunk_size: int,
    seed: int,
    checkpoint_path: Path | None,
    checkpoint_interval: int,
    null_model: str = "uniform",
    bins_lr: np.ndarray | None = None,
    cdf: np.ndarray | None = None,
    keep_checkpoint_history: bool = False,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    带checkpoint功能的噪声模拟
    
    checkpoint_interval: 每完成多少个chunks保存一次checkpoint
    """
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**63 - 1, size=n_iter, dtype=np.int64)
    
    # 尝试加载checkpoint
    checkpoint = None
    stats_list = []
    pvals_list = []
    best_list = []
    aux_list = []
    seeds_used = np.array([], dtype=np.int64)
    completed_indices = np.array([], dtype=np.int64)
    
    if checkpoint_path and checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint:
            stats_list.append(checkpoint["stats"])
            pvals_list.append(checkpoint["pvals"])
            if checkpoint["best_params"] is not None:
                best_list.append(checkpoint["best_params"])
            aux_list.append(checkpoint["aux"])
            seeds_used = checkpoint["seeds_used"]
            completed_indices = checkpoint["completed_indices"]
            LOGGER.info(
                "Resuming from checkpoint with %d completed chunks",
                int(completed_indices.size),
            )
    
    # 准备chunks
    chunks = [
        seeds[i : i + chunk_size]
        for i in range(0, n_iter, chunk_size)
    ]
    total_chunks = len(chunks)
    
    # 跳过已完成的chunks（按 chunk index 精确恢复，避免 as_completed 乱序导致错跳）
    done_set = {int(x) for x in np.asarray(completed_indices, dtype=np.int64)}
    pending_indices = [i for i in range(total_chunks) if i not in done_set]
    chunks_to_process = [chunks[i] for i in pending_indices]
    
    if len(chunks_to_process) == 0:
        LOGGER.info("All chunks already completed!")
        stats = np.concatenate(stats_list) if stats_list else np.array([])
        pvals = np.concatenate(pvals_list) if pvals_list else np.array([])
        best_params = np.concatenate(best_list) if best_list else np.array([])
        aux = np.concatenate(aux_list) if aux_list else np.array([])
        return stats, pvals, best_params, aux
    
    # 准备payload
    payload = asdict(pso_cfg)
    if payload.get("initial_guess", None) is not None:
        payload["initial_guess"] = np.asarray(payload["initial_guess"], dtype=float).tolist()
    if payload.get("nharm_list", None) is not None:
        payload["nharm_list"] = [int(x) for x in payload["nharm_list"]]
    
    n_events = times.size
    effective_workers = int(max(1, min(int(n_workers), len(chunks_to_process))))
    
    LOGGER.info(
        "Processing %d pending chunks (total=%d, completed=%d) with %d workers",
        len(chunks_to_process), total_chunks, len(done_set), effective_workers
    )
    if debug:
        LOGGER.debug("Chunk size: %d, PSO config: swarm_size=%d, pso_iter=%d", 
                    chunk_size, pso_cfg.swarm_size, pso_cfg.n_iter)
    
    # 并行执行
    start_time = time.time()
    init_done_sims = int(sum(len(chunks[i]) for i in done_set))
    with ProcessPoolExecutor(max_workers=effective_workers) as pool, tqdm(
        total=n_iter, desc="Noise sims (pso)", unit="sim", initial=init_done_sims
    ) as pbar:
        futures = {}
        chunk_start_times = {}  # 记录每个chunk开始时间
        for chunk_idx, chunk in zip(pending_indices, chunks_to_process):
            chunk_start_times[chunk_idx] = time.time()
            if debug and chunk_idx < 3:  # 前3个chunks输出详细日志
                LOGGER.debug("Submitting chunk %d (size=%d) to worker pool", chunk_idx, len(chunk))
            futures[pool.submit(
                _simulate_chunk,
                chunk,
                gti,
                n_events,
                "pso",
                {},
                payload,
                null_model,
                bins_lr,
                cdf,
            )] = (chunk_idx, len(chunk))
        
        completed_chunks = len(done_set)
        for future in as_completed(futures):
            chunk_idx, chunk_len = futures[future]
            chunk_start_time = chunk_start_times.pop(chunk_idx, start_time)
            chunk_elapsed = time.time() - chunk_start_time
            
            try:
                res = future.result()
                stats_list.append(res[0])
                pvals_list.append(res[1])
                if res[2] is not None:
                    best_list.append(res[2])
                aux_list.append(res[3])
                
                # 更新seeds_used
                chunk_start_idx = chunk_idx * chunk_size
                chunk_seeds = seeds[chunk_start_idx : chunk_start_idx + chunk_len]
                seeds_used = np.concatenate([seeds_used, chunk_seeds])
                if chunk_idx not in done_set:
                    done_set.add(chunk_idx)
                    completed_indices = np.asarray(sorted(done_set), dtype=np.int64)
                
                # 日志输出
                sims_per_sec = chunk_len / chunk_elapsed if chunk_elapsed > 0 else 0
                LOGGER.info(
                    "✓ Chunk %d/%d completed: %d sims in %.1f s (%.2f sim/s), "
                    "stats range=[%.2f, %.2f], progress=%.1f%%",
                    chunk_idx + 1, total_chunks, chunk_len, chunk_elapsed, sims_per_sec,
                    float(res[0].min()), float(res[0].max()),
                    100 * len(done_set) / total_chunks
                )
                
                pbar.update(chunk_len)
                completed_chunks = len(done_set)
                
                # 定期保存checkpoint
                if checkpoint_path and completed_chunks % checkpoint_interval == 0:
                    stats_temp = np.concatenate(stats_list)
                    pvals_temp = np.concatenate(pvals_list)
                    best_temp = np.concatenate(best_list) if best_list else None
                    aux_temp = np.concatenate(aux_list)
                    
                    metadata = {
                        "mode": "pso",
                        "null_model": null_model,
                        "statistic": pso_cfg.statistic,
                        "nsim": n_iter,
                        "seed": seed,
                    }
                    
                    save_checkpoint(
                        checkpoint_path,
                        stats_temp,
                        pvals_temp,
                        best_temp,
                        aux_temp,
                        completed_chunks,
                        total_chunks,
                        chunk_size,
                        seeds_used,
                        completed_indices,
                        metadata,
                        keep_history=keep_checkpoint_history,
                    )
                    
            except Exception as e:
                LOGGER.error("Chunk %d processing failed: %s", chunk_idx, e, exc_info=True)
                raise
    
    elapsed_total = time.time() - start_time
    LOGGER.info(
        "Completed %d chunks in %.1f seconds (%.2f chunks/s)",
        len(chunks_to_process), elapsed_total,
        len(chunks_to_process) / elapsed_total if elapsed_total > 0 else 0
    )
    
    # 合并结果
    stats = np.concatenate(stats_list)
    pvals = np.concatenate(pvals_list)
    best_params = np.concatenate(best_list) if best_list else None
    aux = np.concatenate(aux_list)
    
    return stats, pvals, best_params, aux


def main():
    parser = argparse.ArgumentParser(
        description="PSO模式噪声模拟（带checkpoint功能）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 首次运行（每100个chunks保存一次checkpoint）
  python orbit_noise_sim_pso_checkpoint.py \\
    --evt events.evt --nsim 1000000 \\
    --checkpoint-interval 100 --checkpoint-file checkpoint.npz \\
    --out results.npz

  # 从checkpoint恢复
  python orbit_noise_sim_pso_checkpoint.py \\
    --evt events.evt --nsim 1000000 \\
    --checkpoint-file checkpoint.npz --out results.npz \\
    --resume
        """
    )
    
    # 必需参数
    parser.add_argument("--evt", type=Path, required=True, help="Input event file (FITS)")
    parser.add_argument("--nsim", type=int, required=True, help="Total number of simulations")
    parser.add_argument("--out", type=Path, required=True, help="Output npz file")
    
    # Checkpoint参数
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        help="Checkpoint file path (default: {out}.checkpoint.npz)",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Save checkpoint every N chunks (default: 100)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint if exists",
    )
    parser.add_argument(
        "--keep-checkpoint-history",
        action="store_true",
        help="Keep historical checkpoints (with timestamps) instead of overwriting",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging (verbose output from workers)",
    )
    
    # 数据筛选
    parser.add_argument("--emin", type=float, default=30.0, help="Minimum PI channel")
    parser.add_argument("--emax", type=float, default=12000.0, help="Maximum PI channel")
    
    # PSO配置
    parser.add_argument(
        "--statistic",
        type=str,
        default="h",
        choices=("leahy", "z2", "maxz2", "h"),
        help="Detection statistic",
    )
    parser.add_argument("--nharm", type=int, default=1, help="Harmonic number for z2")
    parser.add_argument(
        "--nharm-list",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Harmonic numbers for maxz2",
    )
    parser.add_argument("--h-mmax", type=int, default=20, help="Maximum harmonic for H-test")
    
    # PSO bounds
    parser.add_argument("--a1-min", type=float, default=10.0)
    parser.add_argument("--a1-max", type=float, default=200.0)
    parser.add_argument("--porb-min", type=float, default=4.0e4)
    parser.add_argument("--porb-max", type=float, default=3.5e5)
    parser.add_argument("--tasc-min", type=float, default=7.99123529e8 - 5.0e5)
    parser.add_argument("--tasc-max", type=float, default=7.99109e8 + 5.0e5)
    parser.add_argument("--freq-min", type=float, default=0.21)
    parser.add_argument("--freq-max", type=float, default=0.23)
    parser.add_argument("--fdot-min", type=float, default=-5.0e-9)
    parser.add_argument("--fdot-max", type=float, default=5.0e-9)
    
    # PSO算法参数
    parser.add_argument("--swarm-size", type=int, default=200)
    parser.add_argument("--pso-iter", type=int, default=2000)
    parser.add_argument("--w-inertia", type=float, default=0.5)
    parser.add_argument("--c1", type=float, default=1.3)
    parser.add_argument("--c2", type=float, default=1.3)
    
    # 并行参数
    parser.add_argument("--nworkers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--chunk-size", type=int, default=200, help="Simulations per chunk")
    
    # 其他
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument(
        "--null",
        choices=("uniform", "piecewise"),
        default="uniform",
        help="Null model",
    )
    parser.add_argument("--rate-bin", type=float, default=800.0, help="Bin size [s] for piecewise null")
    parser.add_argument(
        "--evt-fit",
        choices=("none", "gev"),
        default="none",
        help="EVT tail model",
    )
    parser.add_argument("--evt-bootstrap", type=int, default=0, help="Bootstrap replicates for EVT")
    parser.add_argument("--evt-alpha", type=float, default=0.05, help="Alpha for EVT bootstrap CI")
    
    # 观测数据参数（可选）
    parser.add_argument(
        "--obs-best",
        type=float,
        nargs=5,
        default=None,
        metavar=("A1", "PORB", "TASC", "FREQ", "FDOT"),
        help="Best-fit parameters for observed data (to compute stat_obs)",
    )
    
    args = parser.parse_args()
    
    # 设置日志级别
    setup_logging(debug=args.debug)
    
    # 如果启用debug，设置环境变量让worker进程也输出PSO进度
    if args.debug:
        import os
        os.environ["PSO_DEBUG"] = "1"
        LOGGER.info("Debug mode enabled: detailed logging from workers")
    
    # 加载事件数据
    times, gti = load_events(args.evt, args.emin, args.emax)
    LOGGER.info("Loaded %d photons; GTI count=%d", times.size, len(gti))
    
    # 构建piecewise null model（如果需要）
    bins_lr = None
    cdf = None
    if args.null == "piecewise":
        bins_lr, cdf = build_piecewise_rate(times, gti, bin_s=float(args.rate_bin))
        LOGGER.info("Built piecewise null with %d bins", len(cdf))
    
    # 创建PSO配置
    pso_cfg = PSOConfig(
        a1_min=args.a1_min,
        a1_max=args.a1_max,
        pb_min=args.porb_min,
        pb_max=args.porb_max,
        tasc_min=args.tasc_min,
        tasc_max=args.tasc_max,
        freq_min=args.freq_min,
        freq_max=args.freq_max,
        fdot_min=args.fdot_min,
        fdot_max=args.fdot_max,
        swarm_size=args.swarm_size,
        n_iter=args.pso_iter,
        w_inertia=args.w_inertia,
        c1=args.c1,
        c2=args.c2,
        statistic=str(args.statistic).lower(),
        nharm=int(args.nharm),
        nharm_list=tuple(int(x) for x in args.nharm_list),
        h_mmax=int(args.h_mmax),
    )
    
    # 确定checkpoint文件路径
    checkpoint_path = args.checkpoint_file
    if checkpoint_path is None:
        checkpoint_path = args.out.parent / (args.out.stem + ".checkpoint.npz")
    
    # 如果指定了resume但checkpoint不存在，警告
    if args.resume and not checkpoint_path.exists():
        LOGGER.warning("Checkpoint file not found: %s. Starting from scratch.", checkpoint_path)
    
    # 运行模拟（带checkpoint）
    stats, pvals, best_params, aux = simulate_noise_with_checkpoint(
        n_iter=args.nsim,
        times=times,
        gti=gti,
        pso_cfg=pso_cfg,
        n_workers=max(1, args.nworkers),
        chunk_size=max(1, args.chunk_size),
        seed=args.seed,
        checkpoint_path=checkpoint_path if args.resume else None,
        checkpoint_interval=args.checkpoint_interval,
        null_model=str(args.null),
        bins_lr=bins_lr,
        cdf=cdf,
        keep_checkpoint_history=args.keep_checkpoint_history,
        debug=args.debug,
    )
    
    LOGGER.info("Completed %d simulations", stats.size)
    
    # 计算观测统计量（如果提供了参数）
    stat_obs = None
    best_obs = None
    aux_obs = None
    if args.obs_best is not None:
        best_obs = np.asarray(args.obs_best, dtype=float)
        best_obs = _clip_params_to_bounds(best_obs.copy(), pso_cfg)
        stat_obs, aux_obs = eval_stat(times, best_obs, pso_cfg)
        LOGGER.info(
            "Observed: stat_obs=%.3f aux_obs=%s",
            float(stat_obs), str(int(aux_obs))
        )
    
    # 准备结果
    results = {
        "stats": stats,
        "pvals": pvals,
        "aux": aux,
        "mode": "pso",
        "null_model": str(args.null),
        "statistic": str(args.statistic).lower(),
        "nharm": int(args.nharm),
        "nharm_list": np.asarray(args.nharm_list, dtype=int),
        "h_mmax": int(args.h_mmax),
        "emin": args.emin,
        "emax": args.emax,
        "nsim": args.nsim,
        "seed": args.seed,
    }
    
    if best_params is not None:
        results["best_params"] = best_params
    
    if stat_obs is not None:
        results["stat_obs"] = float(stat_obs)
        results["best_obs"] = best_obs
        results["aux_obs"] = int(aux_obs)
        results["fap_empirical"] = float(empirical_fap(float(stat_obs), stats))
    
    # EVT拟合（如果需要）
    if args.evt_fit == "gev":
        c, loc, scale = genextreme.fit(stats)
        results["gev_c"] = float(c)
        results["gev_loc"] = float(loc)
        results["gev_scale"] = float(scale)
        
        if stat_obs is not None:
            fap_gev = 1.0 - float(genextreme.cdf(float(stat_obs), c, loc=loc, scale=scale))
            results["fap_gev"] = float(fap_gev)
            
            if args.evt_bootstrap > 0:
                alpha = float(args.evt_alpha)
                alpha = min(max(alpha, 1e-6), 0.5)
                rngb = np.random.default_rng(int(args.seed) + 54321)
                faps = np.zeros(args.evt_bootstrap, dtype=float)
                n = len(stats)
                for i in range(args.evt_bootstrap):
                    samp = stats[rngb.integers(0, n, size=n)]
                    cc, ll, ss = genextreme.fit(samp)
                    faps[i] = 1.0 - float(genextreme.cdf(float(stat_obs), cc, loc=ll, scale=ss))
                results["fap_gev_ci_lo"] = float(np.quantile(faps, alpha / 2.0))
                results["fap_gev_ci_hi"] = float(np.quantile(faps, 1.0 - alpha / 2.0))
    
    # 保存最终结果
    np.savez(args.out, **results)
    LOGGER.info("Saved results to %s", args.out)
    
    # 删除checkpoint文件（如果存在）
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        LOGGER.info("Removed checkpoint file: %s", checkpoint_path)
    
    # 输出摘要
    LOGGER.info("Summary:")
    LOGGER.info("  Simulations: %d", stats.size)
    LOGGER.info("  Max stat: %.2f", float(stats.max()))
    if stat_obs is not None:
        LOGGER.info("  Observed stat: %.2f", float(stat_obs))
        LOGGER.info("  Empirical FAP: %.3e", float(results["fap_empirical"]))


if __name__ == "__main__":
    main()
