"""
Generate A1-Porb power maps for fixed spin frequency using FFT and Z^2_n statistics.
"""

from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2
from stingray.pulse.search import z_n_search  # type: ignore
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

try:
    from tqdm import tqdm  # type: ignore
except ImportError:
    tqdm = None

EVT_PATH = "0901330101/ODF/PN_S003_Imaging_4spec_src_0.074_bary_ph.evt"

# Modes: "orbit" → map over (a1, Pb); "spin" → map over (freq, fdot)
MAP_MODE = "orbit"  # options: "orbit", "spin", "leahy_orbit"

# Target spin frequency (Hz) used in orbit-map mode
TARGET_FREQ = 0.2218

# FFT settings
FFT_DT = 0.5
FFT_BANDWIDTH = 0.01  # evaluate FFT power within +/- this range around TARGET_FREQ

# Z^2 settings
NHARM = 3
NBIN = 64

# Orbit grid (used in MAP_MODE="orbit")
A1_GRID = np.linspace(0.1, 2, 100)
PB_GRID = np.linspace(3.0e4, 5.0e4, 120)

# Spin grid (used in MAP_MODE="spin")
FREQ_GRID = np.linspace(0.20, 0.24, 200)  # Hz
FDOT_GRID = np.linspace(-2.0e-8, 2.0e-8, 201)  # Hz/s
ORBIT_FOR_SPIN_MAP = {
    "a1": 0.2,     # s
    "pb": 7.7e4,   # s
    "phase0": 0.0,
}

# Leahy-map configuration (fixed Tasc)
LEAHY_TARGET_FREQ = 0.22203
LEAHY_TASC_FIXED = 7.99109506e8  # s (from best-fit solution)

_GLOBAL_TIMES = None
_GLOBAL_GTI = None
_GLOBAL_TASC0 = None


def load_events(path):
    with fits.open(path) as hdul:
        times = np.asarray(hdul["EVENTS"].data["TIME"], dtype=np.float64)
        gti = np.asarray(hdul["GTI"].data, dtype=np.float64) if "GTI" in hdul else None
    if gti is not None:
        mask = np.zeros_like(times, dtype=bool)
        for start, stop in gti:
            mask |= (times >= start) & (times <= stop)
        times = times[mask]
    return np.sort(times), gti


def correct_times_circular(t, a1lt_s, pb_s, tasc_s, phase0=0.0):
    phase = 2 * np.pi * (t - tasc_s) / pb_s + phase0
    delay = a1lt_s * np.sin(phase)
    return t - delay


def correct_gti_intervals(gti, a1lt_s, pb_s, tasc_s, phase0=0.0):
    if gti is None:
        return None
    corrected = np.empty_like(gti, dtype=np.float64)
    corrected[:, 0] = correct_times_circular(gti[:, 0], a1lt_s, pb_s, tasc_s, phase0)
    corrected[:, 1] = correct_times_circular(gti[:, 1], a1lt_s, pb_s, tasc_s, phase0)
    return corrected


def fft_power_at_freq(times):
    duration = times.ptp()
    nbins = int(np.ceil(duration / FFT_DT))
    edges = times.min() + np.arange(nbins + 1) * FFT_DT
    counts, _ = np.histogram(times, bins=edges)
    fft_vals = np.fft.rfft(counts - np.mean(counts))
    freqs = np.fft.rfftfreq(nbins, d=FFT_DT)
    power = (fft_vals.conj() * fft_vals).real
    band_mask = np.abs(freqs - TARGET_FREQ) <= FFT_BANDWIDTH
    if not np.any(band_mask):
        return 0.0
    idx = np.argmax(power[band_mask])
    return power[band_mask][idx]


def z2_stat(times, gti, freq=TARGET_FREQ, fdots=None):
    freq_array = np.array([freq], dtype=np.float64)
    _, stats = z_n_search(times, freq_array, nharm=NHARM, nbin=NBIN, gti=gti, fdots=fdots)
    if stats.ndim == 1:
        return stats[0]
    return stats[0]


def leahy_power_single(times, freq):
    """Compute Rayleigh/Leahy power at a fixed frequency using event times."""
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def _init_worker(shared_times, shared_gti, shared_tasc0):
    global _GLOBAL_TIMES, _GLOBAL_GTI, _GLOBAL_TASC0
    _GLOBAL_TIMES = shared_times
    _GLOBAL_GTI = shared_gti
    _GLOBAL_TASC0 = shared_tasc0


def worker(args):
    i_idx, j_idx, a1, pb = args
    times = _GLOBAL_TIMES
    gti = _GLOBAL_GTI
    tasc0 = _GLOBAL_TASC0
    if times is None or tasc0 is None:
        return i_idx, j_idx, 0.0, 0.0, 1.0
    t_corr = correct_times_circular(times, a1, pb, tasc0)
    gti_corr = correct_gti_intervals(gti, a1, pb, tasc0) if gti is not None else None
    offset = t_corr.min()
    t_corr = np.ascontiguousarray(t_corr - offset)
    t_corr = np.clip(t_corr, 0.0, None)
    if gti_corr is not None:
        gti_corr = np.ascontiguousarray(gti_corr - offset)
        gti_corr = np.clip(gti_corr, 0.0, None)
        swap_mask = gti_corr[:, 0] > gti_corr[:, 1]
        if np.any(swap_mask):
            gti_corr[swap_mask] = gti_corr[swap_mask][:, ::-1]
        if np.any(gti_corr < 0):
            print(f"[DEBUG] Negative GTI after shift: min={gti_corr.min():.3e}, max={gti_corr.max():.3e}")
    if np.any(t_corr < 0):
        print(f"[DEBUG] Negative times after shift: min={t_corr.min():.3e}, max={t_corr.max():.3e}")
    fft_p = fft_power_at_freq(t_corr)
    try:
        z2_val = z2_stat(t_corr, gti_corr)
    except Exception as exc:
        print(f"[DEBUG] z2_stat failed for a1={a1:.3f}, pb={pb:.1f}: {exc}")
        raise
    p_local = chi2.sf(z2_val, 2 * NHARM)
    return i_idx, j_idx, fft_p, z2_val, p_local


def accel_power(dt, freq, fdot):
    phase = freq * dt + 0.5 * fdot * dt**2
    vec = np.exp(2j * np.pi * phase)
    return np.abs(vec.sum())**2 / vec.size


def plot_map(data, extent, xlabel, ylabel, title, filename, color_label):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(data, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label=color_label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=250)
    plt.close()


def run_orbit_map(times, gti, tasc0):
    power_fft = np.zeros((len(A1_GRID), len(PB_GRID)))
    power_z2 = np.zeros_like(power_fft)
    logp_map = np.zeros_like(power_fft)

    task_list = [(i, j, A1_GRID[i], PB_GRID[j]) for i in range(len(A1_GRID)) for j in range(len(PB_GRID))]
    total = len(task_list)

    progress = tqdm(total=total, desc="Orbit power map") if tqdm else None
    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init_worker, initargs=(times, gti, tasc0)) as pool:
        futures = [pool.submit(worker, task) for task in task_list]
        for fut in as_completed(futures):
            i_idx, j_idx, fft_p, z2_val, p_local = fut.result()
            power_fft[i_idx, j_idx] = fft_p
            power_z2[i_idx, j_idx] = z2_val
            logp_map[i_idx, j_idx] = -np.log10(max(p_local, 1e-300))
            if progress:
                progress.update(1)
    if progress:
        progress.close()

    extent = [PB_GRID[0] / 1e3, PB_GRID[-1] / 1e3, A1_GRID[0], A1_GRID[-1]]
    plot_map(power_fft, extent, "P_orb (10^3 s)", "a1 (s)", f"FFT power near {TARGET_FREQ:.4f} Hz", f"fft_map_{TARGET_FREQ:.4f}Hz.png", "FFT Power")
    plot_map(power_z2, extent, "P_orb (10^3 s)", "a1 (s)", f"Z^2 map at {TARGET_FREQ:.4f} Hz", f"z2_map_{TARGET_FREQ:.4f}Hz.png", f"Z^2_{NHARM}")
    plot_map(logp_map, extent, "P_orb (10^3 s)", "a1 (s)", f"-log10(p_local) at {TARGET_FREQ:.4f} Hz", f"logp_map_{TARGET_FREQ:.4f}Hz.png", "-log10 p")


def run_spin_map(times, gti, tasc0):
    params = ORBIT_FOR_SPIN_MAP
    times_corr = correct_times_circular(times, params["a1"], params["pb"], tasc0, params.get("phase0", 0.0))
    dt = times_corr - times_corr.min()

    freqs = FREQ_GRID
    fdots = FDOT_GRID

    fgrid, fdgrid, stats = z_n_search(times_corr, freqs, nharm=NHARM, nbin=NBIN, gti=gti, fdots=fdots)
    logp_map = -np.log10(np.maximum(chi2.sf(stats, 2 * NHARM), 1e-300))

    fft_map = np.zeros_like(stats)
    progress = tqdm(total=stats.size, desc="FFT f-fdot map") if tqdm else None
    for i, f in enumerate(freqs):
        for j, fd in enumerate(fdots):
            fft_map[i, j] = accel_power(dt, f, fd)
            if progress:
                progress.update(1)
    if progress:
        progress.close()

    extent = [fdots[0], fdots[-1], freqs[0], freqs[-1]]
    plot_map(fft_map, extent, "fdot (Hz/s)", "Frequency (Hz)", "FFT power map", f"fft_map_spin_{params['a1']:.3f}s.png", "FFT Power")
    plot_map(stats, extent, "fdot (Hz/s)", "Frequency (Hz)", "Z^2 map", f"z2_map_spin_{params['a1']:.3f}s.png", f"Z^2_{NHARM}")
    plot_map(logp_map, extent, "fdot (Hz/s)", "Frequency (Hz)", "-log10 p map", f"logp_map_spin_{params['a1']:.3f}s.png", "-log10 p")


def run_leahy_orbit_map(times, gti, tasc_fixed):
    leahy_map = np.zeros((len(A1_GRID), len(PB_GRID)))
    logp_map = np.zeros_like(leahy_map)
    best = None

    task_list = [(i, j, A1_GRID[i], PB_GRID[j]) for i in range(len(A1_GRID)) for j in range(len(PB_GRID))]
    progress = tqdm(total=len(task_list), desc="Leahy orbit map") if tqdm else None

    for i_idx, j_idx, a1, pb in task_list:
        t_corr = correct_times_circular(times, a1, pb, tasc_fixed)
        t_corr = np.ascontiguousarray(t_corr - t_corr.min())
        power = leahy_power_single(t_corr, LEAHY_TARGET_FREQ)
        leahy_map[i_idx, j_idx] = power
        p_local = np.exp(-0.5 * power)
        logp_map[i_idx, j_idx] = -np.log10(max(p_local, 1e-300))
        if best is None or power > best["power"]:
            best = {"a1": a1, "pb": pb, "power": power, "p_local": p_local}
        if progress:
            progress.update(1)

    if progress:
        progress.close()

    extent = [PB_GRID[0] / 1e3, PB_GRID[-1] / 1e3, A1_GRID[0], A1_GRID[-1]]
    plot_map(leahy_map, extent, "P_orb (10^3 s)", "a1 (s)", f"Leahy power at {LEAHY_TARGET_FREQ:.4f} Hz", f"leahy_map_{LEAHY_TARGET_FREQ:.4f}Hz.png", "Leahy Power")
    plot_map(logp_map, extent, "P_orb (10^3 s)", "a1 (s)", f"-log10(p) at {LEAHY_TARGET_FREQ:.4f} Hz", f"leahy_logp_map_{LEAHY_TARGET_FREQ:.4f}Hz.png", "-log10 p")

    if best:
        LOGGER = logging.getLogger("leahy_map")
        LOGGER.info(
            "Leahy map best: a1=%.3f s, P_orb=%.1f s, power=%.2f, p_local=%.3e",
            best["a1"], best["pb"], best["power"], best["p_local"],
        )


def main():
    times, gti = load_events(EVT_PATH)
    tasc0 = times.min()

    if MAP_MODE == "spin":
        run_spin_map(times, gti, tasc0)
    elif MAP_MODE == "leahy_orbit":
        run_leahy_orbit_map(times, gti, LEAHY_TASC_FIXED)
    else:
        run_orbit_map(times, gti, tasc0)
    print("Maps saved.")


if __name__ == "__main__":
    main()

