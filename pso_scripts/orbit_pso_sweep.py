"""
Run PSO over multiple parameter windows and aggregate best Leahy powers.
For each window, perform PSO on (a1, P_orb, Tasc, freq, fdot), record best
solution, and save all results to a parquet file. Also generate an aggregated
heatmap on the a1-P_orb plane using the max Leahy power found across windows.
"""

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from multiprocessing import Pool

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso_sweep")

EVT_PATH = "0901330101/ODF/PN_S003_Imaging_4spec_src_0.074_bary_ph.evt"

BASE_A1 = 20.0
BASE_PB = 1.5e5
A1_RANGE = 80.0
PB_RANGE = 2.5e5
TASC_BASE = 7.99109e8
TASC_SPAN = 1.0e4
FREQ_BASE = 0.22203
FREQ_SPAN = 5e-3
FDOT_SPAN = 5e-8

# Reference best solution (from previous PSO run) used for seeding
BEST_TASC = 7.991246327e8
BEST_FREQ = 0.226455
BEST_FDOT = 7.27e-11

# Global aggregation ranges
AGG_A1_MIN, AGG_A1_MAX = 10.0, 120.0
AGG_PB_MIN, AGG_PB_MAX = 1.0e4, 4.0e5

SWARM_SIZE = 80
N_ITER = 500
W_INERTIA = 0.7
C1 = 1.4
C2 = 1.4

WINDOWS = [
    {"a1_center": 20.0, "pb_center": 1.2e5},
    {"a1_center": 40.0, "pb_center": 1.6e5},
    {"a1_center": 60.0, "pb_center": 2.0e5},
    {"a1_center": 80.0, "pb_center": 2.4e5},
    {"a1_center": 100.0, "pb_center": 2.8e5},
    {"a1_center": 120.0, "pb_center": 3.2e5},
]

OUTPUT_PARQUET = "pso_sweep_results.parquet"
HEATMAP_FILE = "pso_sweep_heatmap.png"


def load_events():
    with fits.open(EVT_PATH) as hdul:
        times = np.asarray(hdul["EVENTS"].data["TIME"], dtype=np.float64)
        gti = np.asarray(hdul["GTI"].data, dtype=np.float64) if "GTI" in hdul else None
    if gti is not None:
        mask = np.zeros_like(times, dtype=bool)
        for start, stop in gti:
            mask |= (times >= start) & (times <= stop)
        times = times[mask]
    return np.sort(times)


def correct_times_circular(t, a1lt_s, pb_s, tasc_s):
    phase = 2 * np.pi * (t - tasc_s) / pb_s
    delay = a1lt_s * np.sin(phase)
    return t - delay


def apply_fdot(times, freq, fdot):
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def leahy_power(times, freq):
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def objective(params, times):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    return -leahy_power(t_corr, freq)


def pso_single_window(times, window):
    a1_center = window["a1_center"]
    pb_center = window["pb_center"]

    a1_min = max(10.0, a1_center - A1_RANGE / 2)
    a1_max = min(120.0, a1_center + A1_RANGE / 2)
    pb_min = max(1.0e4, pb_center - PB_RANGE / 2)
    pb_max = min(4.0e5, pb_center + PB_RANGE / 2)
    tasc_min = TASC_BASE - TASC_SPAN
    tasc_max = TASC_BASE + TASC_SPAN
    freq_min = FREQ_BASE - FREQ_SPAN
    freq_max = FREQ_BASE + FREQ_SPAN
    fdot_min = -FDOT_SPAN
    fdot_max = FDOT_SPAN

    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(a1_min, a1_max, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(pb_min, pb_max, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(tasc_min, tasc_max, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(freq_min, freq_max, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(fdot_min, fdot_max, SWARM_SIZE)
    positions[0] = np.array([a1_center, pb_center, BEST_TASC, BEST_FREQ, BEST_FDOT])

    velocities = np.zeros_like(positions)
    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    for _ in range(N_ITER):
        r1 = np.random.rand(SWARM_SIZE, 5)
        r2 = np.random.rand(SWARM_SIZE, 5)
        velocities = (
            W_INERTIA * velocities
            + C1 * r1 * (pbest_pos - positions)
            + C2 * r2 * (gbest_pos - positions)
        )
        positions += velocities
        positions[:, 0] = np.clip(positions[:, 0], a1_min, a1_max)
        positions[:, 1] = np.clip(positions[:, 1], pb_min, pb_max)
        positions[:, 2] = np.clip(positions[:, 2], tasc_min, tasc_max)
        positions[:, 3] = np.clip(positions[:, 3], freq_min, freq_max)
        positions[:, 4] = np.clip(positions[:, 4], fdot_min, fdot_max)

        for i in range(SWARM_SIZE):
            val = objective(positions[i], times)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()

    best_power = -gbest_val
    p_local = np.exp(-0.5 * best_power)

    return {
        "a1": gbest_pos[0],
        "pb": gbest_pos[1],
        "tasc": gbest_pos[2],
        "freq": gbest_pos[3],
        "fdot": gbest_pos[4],
        "leahy": best_power,
        "p_local": p_local,
        "window_a1": a1_center,
        "window_pb": pb_center,
    }


def aggregate_heatmap(df, bins_a1=100, bins_pb=100):
    heat = np.full((bins_a1, bins_pb), -np.inf)
    a1_vals = np.linspace(AGG_A1_MIN, AGG_A1_MAX, bins_a1)
    pb_vals = np.linspace(AGG_PB_MIN, AGG_PB_MAX, bins_pb)

    for _, row in df.iterrows():
        i = np.searchsorted(a1_vals, row["a1"]) - 1
        j = np.searchsorted(pb_vals, row["pb"]) - 1
        if 0 <= i < bins_a1 and 0 <= j < bins_pb:
            heat[i, j] = max(heat[i, j], row["leahy"])

    heat[heat == -np.inf] = np.nan
    extent = [pb_vals[0] / 1e3, pb_vals[-1] / 1e3, a1_vals[0], a1_vals[-1]]
    plt.figure(figsize=(8, 6))
    im = plt.imshow(heat, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Max Leahy power")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title("Aggregated PSO sweep (max per bin)")
    plt.tight_layout()
    plt.savefig(HEATMAP_FILE, dpi=250)
    plt.close()


def main():
    times = load_events()
    results = []
    for window in WINDOWS:
        LOGGER.info("Running PSO window around a1=%.1f s, P_orb=%.1f ks", window["a1_center"], window["pb_center"] / 1e3)
        res = pso_single_window(times, window)
        LOGGER.info(
            "Window best: Leahy=%.2f, a1=%.2f s, P=%.1f ks, freq=%.6f Hz",
            res["leahy"], res["a1"], res["pb"] / 1e3, res["freq"],
        )
        results.append(res)

    df = pd.DataFrame(results)
    df.to_parquet(OUTPUT_PARQUET, index=False)
    LOGGER.info("Saved PSO sweep results to %s", OUTPUT_PARQUET)
    aggregate_heatmap(df)
    LOGGER.info("Saved aggregated heatmap to %s", HEATMAP_FILE)


if __name__ == "__main__":
    main()

