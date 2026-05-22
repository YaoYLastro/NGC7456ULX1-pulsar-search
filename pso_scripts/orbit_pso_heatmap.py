"""
使用PSO算法在固定f和fdot的基础上搜索(a1, P_orb, Tasc)空间，
记录所有评估过的点，然后绘制A1-Pb热力图。

策略：
1. 使用PSO在三维空间(a1, Pb, Tasc)中搜索
2. 记录所有评估过的(a1, Pb)组合及其对应的功率值
3. 对于每个(a1, Pb)组合，记录在Tasc维度优化后的最佳功率
4. 使用记录的数据绘制热力图
"""

import argparse
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt/X11 issues
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import griddata
from multiprocessing import Pool, cpu_count
from functools import partial
import time

# Try to import tqdm for progress bar
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    LOGGER.warning("tqdm not available, progress bar disabled. Install with: pip install tqdm")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso_heatmap")

# PSO参数
SWARM_SIZE = 200
N_ITER = 50000
W_INERTIA = 0.3
C1 = 1.4
C2 = 1.4
N_PROCESSES = 60  # None表示自动检测CPU核心数

# 参数范围
A1_MIN, A1_MAX = 80.0, 100.0  # s
PB_MIN, PB_MAX = 1e5, 3e5  # s
TASC_MIN, TASC_MAX = 0.0, 0.0  # s

# 固定参数
FIXED_FREQ = 0.2218  # Hz
FIXED_FDOT = 0.0  # Hz/s

EVT_PATH = ""
INITIAL_GUESS = None

DATASETS = {
    "2018": {
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.430716719e8,
        "tasc_span": 5.0e3,
        "a1_min": 10.0,
        "a1_max": 100.0,
        "pb_min": 4e4,
        "pb_max": 2e5,
        "initial_guess": np.array([31.65, 98492.7, 643071671.9]),
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.991246727e8,
        "tasc_span": 5.0e5,
        "a1_min": 10.0,
        "a1_max": 200.0,
        "pb_min": 4e4,
        "pb_max": 3.5e5,
        "initial_guess": np.array([78.183, 1.227547e5, 7.991246727e8]),
    },
}


def use_dataset(epoch: str):
    """根据数据集配置设置全局参数。"""
    global EVT_PATH, TASC_MIN, TASC_MAX, A1_MIN, A1_MAX, PB_MIN, PB_MAX, INITIAL_GUESS
    cfg = DATASETS[epoch]
    EVT_PATH = cfg["evt"]
    TASC_MIN = cfg["tasc_center"] - cfg["tasc_span"]
    TASC_MAX = cfg["tasc_center"] + cfg["tasc_span"]
    A1_MIN = cfg["a1_min"]
    A1_MAX = cfg["a1_max"]
    PB_MIN = cfg["pb_min"]
    PB_MAX = cfg["pb_max"]
    INITIAL_GUESS = cfg["initial_guess"].copy()  # 只取前三个参数 (a1, pb, tasc)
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


def objective(params, times, freq, fdot):
    """目标函数：返回负功率（PSO最小化）。"""
    a1, pb, tasc = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = leahy_power(t_corr, freq)
    return -power  # PSO最小化


def project_bounds(position):
    """将位置投影到边界内。"""
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    return position


def project_bounds_in_region(position, a1_min, a1_max, pb_min, pb_max):
    """将位置投影到指定区域内。"""
    position[0] = np.clip(position[0], a1_min, a1_max)
    position[1] = np.clip(position[1], pb_min, pb_max)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    return position


def run_pso_in_region(args):
    """
    在指定的(a1, pb)区域内运行PSO算法。
    
    Args:
        args: (region_id, a1_min, a1_max, pb_min, pb_max, times, freq, fdot, 
               swarm_size, n_iter, initial_guess)
    
    Returns:
        (region_id, recorded_points, best_power_dict, best_pos, best_power)
    """
    (region_id, a1_min, a1_max, pb_min, pb_max, times, freq, fdot, 
     swarm_size, n_iter, initial_guess) = args
    
    # 初始化粒子群（限制在区域内）
    positions = np.zeros((swarm_size, 3))
    positions[:, 0] = np.random.uniform(a1_min, a1_max, swarm_size)
    positions[:, 1] = np.random.uniform(pb_min, pb_max, swarm_size)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, swarm_size)
    
    # 如果有初始猜测且在区域内，使用它
    if initial_guess is not None:
        if (a1_min <= initial_guess[0] <= a1_max and 
            pb_min <= initial_guess[1] <= pb_max):
            positions[0] = project_bounds_in_region(
                initial_guess.copy(), a1_min, a1_max, pb_min, pb_max
            )
    
    velocities = np.zeros_like(positions)
    
    # 记录所有评估过的点
    recorded_points = []  # [(a1, pb, power), ...]
    best_power_dict = {}  # {(a1, pb): best_power}
    
    # 初始化个体最优和全局最优
    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times, freq, fdot) for pos in positions])
    
    # 记录初始评估的点
    for i, pos in enumerate(positions):
        a1, pb, tasc = pos
        power = -pbest_val[i]
        recorded_points.append((a1, pb, power))
        key = (round(a1, 2), round(pb, 1))
        if key not in best_power_dict or power > best_power_dict[key]:
            best_power_dict[key] = power
    
    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]
    
    # PSO主循环
    for iteration in range(n_iter):
        r1 = np.random.rand(swarm_size, 3)
        r2 = np.random.rand(swarm_size, 3)
        
        velocities = (
            W_INERTIA * velocities
            + C1 * r1 * (pbest_pos - positions)
            + C2 * r2 * (gbest_pos - positions)
        )
        positions = positions + velocities
        for i in range(swarm_size):
            positions[i] = project_bounds_in_region(
                positions[i], a1_min, a1_max, pb_min, pb_max
            )
        
        # 评估所有粒子
        for i in range(swarm_size):
            val = objective(positions[i], times, freq, fdot)
            power = -val
            
            # 记录评估的点
            a1, pb, tasc = positions[i]
            recorded_points.append((a1, pb, power))
            key = (round(a1, 2), round(pb, 1))
            if key not in best_power_dict or power > best_power_dict[key]:
                best_power_dict[key] = power
            
            # 更新个体最优
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                # 更新全局最优
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
    
    best_power = -gbest_val
    return region_id, recorded_points, best_power_dict, gbest_pos, best_power


def run_pso_regions_parallel(times, freq, fdot):
    """
    将A1-Pb空间划分成多个区域，每个进程在各自区域内运行完整的PSO算法。
    
    Returns:
        best_pos: 全局最佳参数 [a1, pb, tasc]
        best_power: 全局最佳功率
        all_recorded_points: 所有区域记录的点 [(a1, pb, power), ...]
        all_best_power_dict: 所有区域的最佳功率字典
    """
    # 确定使用的进程数
    n_proc = N_PROCESSES if N_PROCESSES is not None else cpu_count()
    
    # 确定区域划分
    n_regions_a1 = N_REGIONS_A1 if N_REGIONS_A1 is not None else int(np.sqrt(n_proc))
    n_regions_pb = N_REGIONS_PB if N_REGIONS_PB is not None else int(np.sqrt(n_proc))
    
    # 确保区域数不超过进程数
    total_regions = n_regions_a1 * n_regions_pb
    if total_regions > n_proc:
        # 调整区域数，使其接近但不超过进程数
        ratio = np.sqrt(n_proc / total_regions)
        n_regions_a1 = max(1, int(n_regions_a1 * ratio))
        n_regions_pb = max(1, int(n_regions_pb * ratio))
        total_regions = n_regions_a1 * n_regions_pb
    
    LOGGER.info(
        "Dividing A1-Pb space into %d x %d = %d regions, using %d processes",
        n_regions_a1, n_regions_pb, total_regions, min(n_proc, total_regions)
    )
    
    # 创建区域列表
    a1_step = (A1_MAX - A1_MIN) / n_regions_a1
    pb_step = (PB_MAX - PB_MIN) / n_regions_pb
    
    regions = []
    region_id = 0
    for i in range(n_regions_a1):
        a1_min = A1_MIN + i * a1_step
        a1_max = A1_MIN + (i + 1) * a1_step if i < n_regions_a1 - 1 else A1_MAX
        for j in range(n_regions_pb):
            pb_min = PB_MIN + j * pb_step
            pb_max = PB_MIN + (j + 1) * pb_step if j < n_regions_pb - 1 else PB_MAX
            regions.append((
                region_id, a1_min, a1_max, pb_min, pb_max,
                times, freq, fdot, SWARM_SIZE, N_ITER, INITIAL_GUESS
            ))
            region_id += 1
    
    LOGGER.info("Starting parallel PSO in %d regions...", len(regions))
    start_time = time.time()
    
    # 并行运行各区域的PSO
    all_recorded_points = []
    all_best_power_dict = {}
    region_results = {}  # {region_id: (best_pos, best_power)}
    
    if len(regions) == 1 or n_proc == 1:
        # 串行执行
        LOGGER.info("Running in serial mode (1 region or 1 process)")
        if HAS_TQDM:
            pbar = tqdm(total=len(regions), desc="Regions", unit="region")
        else:
            pbar = None
        
        for region_args in regions:
            region_id, recorded_points, best_power_dict, best_pos, best_power = run_pso_in_region(region_args)
            all_recorded_points.extend(recorded_points)
            all_best_power_dict.update(best_power_dict)
            region_results[region_id] = (best_pos, best_power)
            if pbar:
                pbar.update(1)
                pbar.set_postfix({'best_power': f'{best_power:.2f}'})
        
        if pbar:
            pbar.close()
    else:
        # 并行执行
        n_workers = min(n_proc, len(regions))
        LOGGER.info("Running in parallel mode with %d workers", n_workers)
        
        if HAS_TQDM:
            pbar = tqdm(total=len(regions), desc="Regions", unit="region")
        else:
            pbar = None
        
        with Pool(n_workers) as pool:
            # 使用imap_unordered以便实时显示进度
            if pbar:
                # 使用imap_unordered可以实时获取完成的任务
                for result in pool.imap_unordered(run_pso_in_region, regions):
                    region_id, recorded_points, best_power_dict, best_pos, best_power = result
                    all_recorded_points.extend(recorded_points)
                    all_best_power_dict.update(best_power_dict)
                    region_results[region_id] = (best_pos, best_power)
                    pbar.update(1)
                    # 更新最佳功率显示
                    if region_results:
                        global_best = max(r[1] for r in region_results.values())
                        pbar.set_postfix({'best_power': f'{global_best:.2f}'})
            else:
                # 没有进度条时使用map
                results = pool.map(run_pso_in_region, regions)
                for region_id, recorded_points, best_power_dict, best_pos, best_power in results:
                    all_recorded_points.extend(recorded_points)
                    all_best_power_dict.update(best_power_dict)
                    region_results[region_id] = (best_pos, best_power)
        
        if pbar:
            pbar.close()
    
    # 找到全局最佳值
    best_region_id = max(region_results.keys(), key=lambda rid: region_results[rid][1])
    best_pos, best_power = region_results[best_region_id]
    
    total_time = time.time() - start_time
    LOGGER.info(
        "All regions completed in %.1f s: %d total points recorded, "
        "global best Leahy=%.2f (a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f) from region %d",
        total_time, len(all_recorded_points),
        best_power, best_pos[0], best_pos[1] / 1e3, best_pos[2], best_region_id
    )
    LOGGER.info("p_local ≈ %.3e", np.exp(-0.5 * best_power))
    
    return best_pos, best_power, all_recorded_points, all_best_power_dict


def create_heatmap_from_points(recorded_points, best_power_dict, output_prefix="pso_heatmap"):
    """
    从记录的点创建热力图。
    
    使用两种方法：
    1. 直接使用记录的点（散点图风格）
    2. 插值到规则网格（热力图风格）
    """
    if len(recorded_points) == 0:
        LOGGER.warning("No points recorded, cannot create heatmap")
        return
    
    LOGGER.info("Creating heatmaps from %d recorded points...", len(recorded_points))

    # 提取数据
    a1_vals = np.array([p[0] for p in recorded_points])
    pb_vals = np.array([p[1] for p in recorded_points])
    power_vals = np.array([p[2] for p in recorded_points])

    # 创建规则网格用于插值
    a1_grid = np.linspace(a1_vals.min(), a1_vals.max(), 200)
    pb_grid = np.linspace(pb_vals.min(), pb_vals.max(), 300)
    a1_mesh, pb_mesh = np.meshgrid(a1_grid, pb_grid, indexing='ij')

    # 方法1：使用best_power_dict（每个(a1, pb)组合的最佳功率）
    if len(best_power_dict) > 0:
        dict_a1 = []
        dict_pb = []
        dict_power = []
        for (a1, pb), power in best_power_dict.items():
            dict_a1.append(a1)
            dict_pb.append(pb)
            dict_power.append(power)
        
        dict_a1 = np.array(dict_a1)
        dict_pb = np.array(dict_pb)
        dict_power = np.array(dict_power)
        
        # 插值到网格
        power_grid_dict = griddata(
            (dict_a1, dict_pb), dict_power,
            (a1_mesh, pb_mesh),
            method='linear', fill_value=0.0
        )
        
        # 绘制热力图（使用best_power_dict）
        extent = [pb_grid[0] / 1e3, pb_grid[-1] / 1e3, a1_grid[0], a1_grid[-1]]
        plt.figure(figsize=(12, 8))
        im = plt.imshow(power_grid_dict, origin="lower", aspect="auto", extent=extent, cmap="plasma")
        plt.colorbar(im, label="Leahy Power")
        plt.xlabel("P_orb (10^3 s)", fontsize=12)
        plt.ylabel("a1 (s)", fontsize=12)
        plt.title(
            f"PSO Heatmap (Best Power per (a1, Pb) from {len(best_power_dict)} unique points)\n"
            f"Total evaluations: {len(recorded_points)}",
            fontsize=11
        )
        plt.tight_layout()
        power_file = f"{output_prefix}_best_power.png"
        plt.savefig(power_file, dpi=250)
        plt.close()
        LOGGER.info("  ✓ Saved best power heatmap to %s", power_file)

    # 方法2：使用所有记录的点（插值）
    power_grid_all = griddata(
        (a1_vals, pb_vals), power_vals,
        (a1_mesh, pb_mesh),
        method='linear', fill_value=0.0
    )

    extent = [pb_grid[0] / 1e3, pb_grid[-1] / 1e3, a1_grid[0], a1_grid[-1]]
    
    # 功率热力图（所有点）
    plt.figure(figsize=(12, 8))
    im = plt.imshow(power_grid_all, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)", fontsize=12)
    plt.ylabel("a1 (s)", fontsize=12)
    plt.title(
        f"PSO Heatmap (All Evaluated Points, {len(recorded_points)} points)\n"
        f"Interpolated to regular grid",
        fontsize=11
    )
    plt.tight_layout()
    power_file = f"{output_prefix}_all_points.png"
    plt.savefig(power_file, dpi=250)
    plt.close()
    LOGGER.info("  ✓ Saved all points heatmap to %s", power_file)

    # -log10(p) 热力图
    p_local_grid = np.exp(-0.5 * power_grid_all)
    logp_grid = -np.log10(np.maximum(p_local_grid, 1e-300))
    
    plt.figure(figsize=(12, 8))
    im = plt.imshow(logp_grid, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    plt.colorbar(im, label="-log10(p_local)")
    plt.xlabel("P_orb (10^3 s)", fontsize=12)
    plt.ylabel("a1 (s)", fontsize=12)
    plt.title(
        f"-log10(p_local) Map from PSO Evaluations\n"
        f"Total evaluations: {len(recorded_points)}",
        fontsize=11
    )
    plt.tight_layout()
    logp_file = f"{output_prefix}_logp.png"
    plt.savefig(logp_file, dpi=250)
    plt.close()
    LOGGER.info("  ✓ Saved -log10(p) heatmap to %s", logp_file)

    # 散点图（显示所有评估的点）
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        pb_vals / 1e3, a1_vals, c=power_vals,
        cmap="plasma", s=1, alpha=0.6, edgecolors='none'
    )
    plt.colorbar(scatter, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)", fontsize=12)
    plt.ylabel("a1 (s)", fontsize=12)
    plt.title(
        f"PSO Evaluation Points Scatter Plot\n"
        f"Total evaluations: {len(recorded_points)}",
        fontsize=11
    )
    plt.tight_layout()
    scatter_file = f"{output_prefix}_scatter.png"
    plt.savefig(scatter_file, dpi=250)
    plt.close()
    LOGGER.info("  ✓ Saved scatter plot to %s", scatter_file)

    # 保存数据
    np.savez(
        f"{output_prefix}_data.npz",
        a1_vals=a1_vals,
        pb_vals=pb_vals,
        power_vals=power_vals,
        a1_grid=a1_grid,
        pb_grid=pb_grid,
        power_grid_all=power_grid_all,
        power_grid_dict=power_grid_dict if len(best_power_dict) > 0 else None,
        logp_grid=logp_grid,
        best_power_dict_keys=list(best_power_dict.keys()) if len(best_power_dict) > 0 else [],
        best_power_dict_values=list(best_power_dict.values()) if len(best_power_dict) > 0 else [],
    )
    LOGGER.info("  ✓ Saved data to %s_data.npz", output_prefix)


def main():
    parser = argparse.ArgumentParser(
        description="使用PSO搜索并记录所有评估点，生成A1-Pb热力图"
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
        "--swarm-size",
        type=int,
        default=200,
        help="PSO粒子群大小",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=50000,
        help="PSO迭代次数",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pso_heatmap",
        help="输出文件前缀",
    )
    parser.add_argument(
        "--n-processes",
        type=int,
        default=None,
        help="并行进程数（默认：自动检测CPU核心数，设为1禁用并行）",
    )
    parser.add_argument(
        "--n-regions-a1",
        type=int,
        default=None,
        help="A1维度的区域数（默认：自动计算，约为sqrt(n_processes)）",
    )
    parser.add_argument(
        "--n-regions-pb",
        type=int,
        default=None,
        help="Pb维度的区域数（默认：自动计算，约为sqrt(n_processes)）",
    )
    
    args = parser.parse_args()
    
    # 设置全局参数
    global SWARM_SIZE, N_ITER, N_PROCESSES, N_REGIONS_A1, N_REGIONS_PB
    SWARM_SIZE = args.swarm_size
    N_ITER = args.n_iter
    N_PROCESSES = args.n_processes
    N_REGIONS_A1 = args.n_regions_a1
    N_REGIONS_PB = args.n_regions_pb
    
    use_dataset(args.epoch)
    
    LOGGER.info("Fixed parameters: freq=%.6f Hz, fdot=%.2e Hz/s", args.freq, args.fdot)
    LOGGER.info("PSO parameters: swarm_size=%d, n_iter=%d", SWARM_SIZE, N_ITER)
    
    # 加载数据
    times = load_events(EVT_PATH)
    LOGGER.info("Loaded %d photons from %s", len(times), EVT_PATH)
    
    # 运行区域并行PSO并记录所有点
    best_pos, best_power, recorded_points, best_power_dict = run_pso_regions_parallel(
        times, args.freq, args.fdot
    )
    
    LOGGER.info("Recorded %d evaluation points", len(recorded_points))
    LOGGER.info("Unique (a1, Pb) combinations: %d", len(best_power_dict))
    
    # 创建热力图
    create_heatmap_from_points(recorded_points, best_power_dict, args.output)
    
    LOGGER.info("Done!")


if __name__ == "__main__":
    main()

