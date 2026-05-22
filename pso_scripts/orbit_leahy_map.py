"""
Generate an A1–Porb heatmap using Leahy power at a fixed frequency.
Tasc is kept fixed (best-fit value), and the color encodes Leahy power
(equivalent to Z^2_1 Rayleigh statistic).
"""

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_leahy_map")

EVT_PATH = "0901330101/ODF/PN_S003_Imaging_4spec_src_0.074_bary_ph.evt"


# a1=78.395 s, P_orb=122.9 ks, Tasc=799124632.7, freq=0.226455 Hz, fdot=7.27e-11

N_A1 = 999
N_PB = 999
A1_GRID = np.linspace(2.0, 200.0, N_A1)
PB_GRID = np.linspace(1.8e4, 3.5e5, N_PB)
# A1_GRID = np.linspace(78.395 - 10.0, 78.395 + 10.0, N_A1)
# PB_GRID = np.linspace(122.9e3 - 10.0e3, 122.9e3 + 10.0e3, N_PB)

TASC_FIXED = 7.991246327e8  # s
FREQ_LIST = np.linspace(0.226455 - 5e-6, 0.226455 + 5e-6, 99)  # Hz


def load_events(path):
    with fits.open(path) as hdul:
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


def leahy_power(times, freq):
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def _compute_power(times, a1, pb, freq):
    t_corr = correct_times_circular(times, a1, pb, TASC_FIXED)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    return leahy_power(t_corr, freq)


def run_for_frequency(times, freq):
    leahy_map = np.zeros((len(A1_GRID), len(PB_GRID)))
    logp_map = np.zeros_like(leahy_map)
    best = None

    tasks = [(i, j, A1_GRID[i], PB_GRID[j]) for i in range(len(A1_GRID)) for j in range(len(PB_GRID))]
    progress = tqdm(total=len(tasks), desc=f"freq={freq:.6f} Hz")

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        futures = {
            pool.submit(_compute_power, times, a1, pb, freq): (i, j, a1, pb)
            for i, j, a1, pb in tasks
        }
        for fut in as_completed(futures):
            power = fut.result()
            i, j, a1, pb = futures[fut]
            leahy_map[i, j] = power
            p_local = np.exp(-0.5 * power)
            logp_map[i, j] = -np.log10(max(p_local, 1e-300))
            if best is None or power > best["power"]:
                best = {"a1": a1, "pb": pb, "power": power, "p_local": p_local}
            progress.update(1)

    progress.close()

    extent = [PB_GRID[0] / 1e3, PB_GRID[-1] / 1e3, A1_GRID[0], A1_GRID[-1]]
    plt.figure(figsize=(8, 6))
    im = plt.imshow(leahy_map, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title(f"Leahy power @ {freq:.6f} Hz (Tasc fixed)")
    plt.tight_layout()
    plt.savefig(f"leahy_map_{freq:.8f}Hz_{N_A1}_{N_PB}.png", dpi=250)
    plt.close()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(logp_map, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="-log10 p")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title(f"-log10(p) @ {freq:.6f} Hz")
    plt.tight_layout()
    plt.savefig(f"leahy_logp_map_{freq:.8f}Hz_{N_A1}_{N_PB}.png", dpi=250)
    plt.close()

    if best:
        LOGGER.info(
            "Best @ %.6f Hz: a1=%.3f s, P_orb=%.1f s, Leahy=%.2f, p_local=%.3e",
            freq, best["a1"], best["pb"], best["power"], best["p_local"],
        )


def main():
    times = load_events(EVT_PATH)
    for freq in FREQ_LIST:
        run_for_frequency(times, freq)


if __name__ == "__main__":
    main()

