"""
在固定频率(f)和频率导数(fdot)的基础上，在(a1, P_orb, Tasc)三维空间中搜索，
生成A1-Pb热力图，显示每个(a1, Pb)组合的最佳功率值。

对于每个(a1, Pb)组合，在Tasc维度上优化以找到最大功率。
"""

import argparse
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt/X11 issues
import matplotlib.pyplot as plt
from astropy.io import fits
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_2d_heatmap")

# 默认参数范围（可以从数据集配置覆盖）
A1_MIN, A1_MAX = 10.0, 200.0  # s
PB_MIN, PB_MAX = 4e4, 3.5e5  # s
TASC_MIN, TASC_MAX = 0.0, 0.0  # s

# 网格分辨率（可以更细致，因为维度降低了）
A1_NPOINTS = 200  # a1 网格点数
PB_NPOINTS = 300  # Pb 网格点数
TASC_NPOINTS = 50  # 每个(a1, Pb)组合在Tasc维度上的搜索点数

# 固定参数（从命令行或配置指定）
FIXED_FREQ = 0.2218  # Hz
FIXED_FDOT = 0.0  # Hz/s

EVT_PATH = ""

DATASETS = {
    "2018": {
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.430716719e8,
        "tasc_span": 5.0e4,
        "a1_min": 10.0,
        "a1_max": 100.0,
        "pb_min": 4e4,
        "pb_max": 2e5,
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.991246727e8,
        "tasc_span": 5.0e5,
        "a1_min": 10.0,
        "a1_max": 200.0,
        "pb_min": 4e4,
        "pb_max": 3.5e5,
    },
}

_GLOBAL_TIMES = None
_GLOBAL_FREQ = None
_GLOBAL_FDOT = None


def use_dataset(epoch: str):
    """根据数据集配置设置全局参数。"""
    global EVT_PATH, TASC_MIN, TASC_MAX, A1_MIN, A1_MAX, PB_MIN, PB_MAX
    cfg = DATASETS[epoch]
    EVT_PATH = cfg["evt"]
    TASC_MIN = cfg["tasc_center"] - cfg["tasc_span"]
    TASC_MAX = cfg["tasc_center"] + cfg["tasc_span"]
    A1_MIN = cfg["a1_min"]
    A1_MAX = cfg["a1_max"]
    PB_MIN = cfg["pb_min"]
    PB_MAX = cfg["pb_max"]
    LOGGER.info(
        "Using %s dataset: evt=%s, Tasc=[%.1f, %.1f], a1=[%.1f, %.1f], Pb=[%.1f, %.1f]",
        epoch, EVT_PATH, TASC_MIN, TASC_MAX, A1_MIN, A1_MAX, PB_MIN, PB_MAX,
    )


def load_events(path):
    """加载事件时间，应用能量和GTI过滤。"""
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask = (energies > 200.0) & (energies < 12000.0)
            times = times[mask]
        gti = np.asarray(hdul["GTI"].data, dtype=np.float64) if "GTI" in hdul else None
    if gti is not None:
        mask = np.zeros_like(times, dtype=bool)
        for start, stop in gti:
            mask |= (times >= start) & (times <= stop)
        times = times[mask]
    return np.sort(times)


def correct_times_circular(t, a1lt_s, pb_s, tasc_s):
    """应用圆形轨道时间修正。"""
    phase = 2 * np.pi * (t - tasc_s) / pb_s
    delay = a1lt_s * np.sin(phase)
    return t - delay


def apply_fdot(times, freq, fdot):
    """应用频率导数修正。"""
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def leahy_power(times, freq):
    """计算Leahy功率。"""
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def _init_worker(shared_times, shared_freq, shared_fdot):
    """初始化工作进程的全局变量。"""
    global _GLOBAL_TIMES, _GLOBAL_FREQ, _GLOBAL_FDOT
    _GLOBAL_TIMES = shared_times
    _GLOBAL_FREQ = shared_freq
    _GLOBAL_FDOT = shared_fdot


def optimize_tasc_for_a1_pb(args):
    """
    对于给定的(a1, pb)组合，在Tasc维度上搜索最大功率。
    
    Returns:
        (i_idx, j_idx, best_power, best_tasc)
    """
    i_idx, j_idx, a1, pb = args
    times = _GLOBAL_TIMES
    freq = _GLOBAL_FREQ
    fdot = _GLOBAL_FDOT
    
    if times is None or len(times) == 0:
        return i_idx, j_idx, 0.0, (TASC_MIN + TASC_MAX) / 2.0
    
    # 在Tasc维度上创建搜索网格
    tasc_grid = np.linspace(TASC_MIN, TASC_MAX, TASC_NPOINTS)
    best_power = -np.inf
    best_tasc = tasc_grid[0]
    
    for tasc in tasc_grid:
        # 应用轨道修正
        t_corr = correct_times_circular(times, a1, pb, tasc)
        # 应用频率导数修正
        t_corr = apply_fdot(t_corr, freq, fdot)
        # 归一化时间
        t_corr = np.ascontiguousarray(t_corr - t_corr.min())
        # 计算功率
        power = leahy_power(t_corr, freq)
        
        if power > best_power:
            best_power = power
            best_tasc = tasc
    
    return i_idx, j_idx, best_power, best_tasc


def generate_heatmap(times, freq, fdot, output_prefix="heatmap"):
    """
    生成A1-Pb热力图。
    
    对于每个(a1, pb)组合，在Tasc维度上优化以找到最大功率。
    """
    # 创建网格
    a1_grid = np.linspace(A1_MIN, A1_MAX, A1_NPOINTS)
    pb_grid = np.linspace(PB_MIN, PB_MAX, PB_NPOINTS)
    
    # 存储结果
    power_map = np.zeros((len(a1_grid), len(pb_grid)))
    tasc_map = np.zeros_like(power_map)
    
    # 创建任务列表
    task_list = [
        (i, j, a1_grid[i], pb_grid[j])
        for i in range(len(a1_grid))
        for j in range(len(pb_grid))
    ]
    
    total = len(task_list)
    LOGGER.info("Starting grid search: %d x %d = %d points", 
                len(a1_grid), len(pb_grid), total)
    LOGGER.info("For each (a1, Pb), searching %d Tasc values", TASC_NPOINTS)
    
    # 使用多进程并行计算
    try:
        from tqdm import tqdm
        progress = tqdm(total=total, desc="Computing heatmap")
    except ImportError:
        progress = None
    
    with ProcessPoolExecutor(
        max_workers=os.cpu_count(),
        initializer=_init_worker,
        initargs=(times, freq, fdot)
    ) as pool:
        futures = [pool.submit(optimize_tasc_for_a1_pb, task) for task in task_list]
        for fut in as_completed(futures):
            i_idx, j_idx, best_power, best_tasc = fut.result()
            power_map[i_idx, j_idx] = best_power
            tasc_map[i_idx, j_idx] = best_tasc
            if progress:
                progress.update(1)
    
    if progress:
        progress.close()
    
    # 找到全局最佳值
    best_idx = np.unravel_index(np.argmax(power_map), power_map.shape)
    best_a1 = a1_grid[best_idx[0]]
    best_pb = pb_grid[best_idx[1]]
    best_power = power_map[best_idx]
    best_tasc = tasc_map[best_idx]
    
    LOGGER.info(
        "Best found: a1=%.3f s, P_orb=%.1f s (%.1f ks), Tasc=%.1f, power=%.2f, p_local=%.3e",
        best_a1, best_pb, best_pb / 1e3, best_tasc, best_power, np.exp(-0.5 * best_power)
    )
    
    # 绘制热力图
    extent = [pb_grid[0] / 1e3, pb_grid[-1] / 1e3, a1_grid[0], a1_grid[-1]]
    
    # 功率热力图
    plt.figure(figsize=(10, 8))
    im = plt.imshow(power_map, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)", fontsize=12)
    plt.ylabel("a1 (s)", fontsize=12)
    plt.title(
        f"Leahy Power Map (f={freq:.6f} Hz, fdot={fdot:.2e} Hz/s)\n"
        f"Best: a1={best_a1:.2f} s, P={best_pb/1e3:.1f} ks, power={best_power:.2f}",
        fontsize=11
    )
    plt.tight_layout()
    power_file = f"{output_prefix}_power.png"
    plt.savefig(power_file, dpi=250)
    plt.close()
    LOGGER.info("Saved power heatmap to %s", power_file)
    
    # -log10(p) 热力图
    p_local_map = np.exp(-0.5 * power_map)
    logp_map = -np.log10(np.maximum(p_local_map, 1e-300))
    
    plt.figure(figsize=(10, 8))
    im = plt.imshow(logp_map, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    plt.colorbar(im, label="-log10(p_local)")
    plt.xlabel("P_orb (10^3 s)", fontsize=12)
    plt.ylabel("a1 (s)", fontsize=12)
    plt.title(
        f"-log10(p_local) Map (f={freq:.6f} Hz, fdot={fdot:.2e} Hz/s)\n"
        f"Best: a1={best_a1:.2f} s, P={best_pb/1e3:.1f} ks, -log10(p)={logp_map[best_idx]:.2f}",
        fontsize=11
    )
    plt.tight_layout()
    logp_file = f"{output_prefix}_logp.png"
    plt.savefig(logp_file, dpi=250)
    plt.close()
    LOGGER.info("Saved -log10(p) heatmap to %s", logp_file)
    
    # 保存数据
    np.savez(
        f"{output_prefix}_data.npz",
        a1_grid=a1_grid,
        pb_grid=pb_grid,
        power_map=power_map,
        tasc_map=tasc_map,
        best_a1=best_a1,
        best_pb=best_pb,
        best_tasc=best_tasc,
        best_power=best_power,
        freq=freq,
        fdot=fdot,
    )
    LOGGER.info("Saved data to %s_data.npz", output_prefix)
    
    return power_map, tasc_map, a1_grid, pb_grid


def main():
    parser = argparse.ArgumentParser(
        description="在固定f和fdot的基础上，生成A1-Pb功率热力图"
    )
    parser.add_argument(
        "--epoch",
        choices=sorted(DATASETS.keys()),
        default="2018",
        help="使用的数据集（2018或2023）",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=0.2218,
        help="固定的频率 (Hz)",
    )
    parser.add_argument(
        "--fdot",
        type=float,
        default=0.0,
        help="固定的频率导数 (Hz/s)",
    )
    parser.add_argument(
        "--a1-npoints",
        type=int,
        default=200,
        help="a1维度的网格点数",
    )
    parser.add_argument(
        "--pb-npoints",
        type=int,
        default=300,
        help="Pb维度的网格点数",
    )
    parser.add_argument(
        "--tasc-npoints",
        type=int,
        default=50,
        help="每个(a1, Pb)组合在Tasc维度上的搜索点数",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="heatmap",
        help="输出文件前缀",
    )
    
    args = parser.parse_args()
    
    # 设置全局参数
    global A1_NPOINTS, PB_NPOINTS, TASC_NPOINTS
    A1_NPOINTS = args.a1_npoints
    PB_NPOINTS = args.pb_npoints
    TASC_NPOINTS = args.tasc_npoints
    
    use_dataset(args.epoch)
    
    LOGGER.info("Fixed parameters: freq=%.6f Hz, fdot=%.2e Hz/s", args.freq, args.fdot)
    LOGGER.info("Grid resolution: a1=%d, Pb=%d, Tasc=%d", A1_NPOINTS, PB_NPOINTS, TASC_NPOINTS)
    
    # 加载数据
    times = load_events(EVT_PATH)
    LOGGER.info("Loaded %d photons from %s", len(times), EVT_PATH)
    
    # 生成热力图
    generate_heatmap(times, args.freq, args.fdot, args.output)
    
    LOGGER.info("Done!")


if __name__ == "__main__":
    main()

