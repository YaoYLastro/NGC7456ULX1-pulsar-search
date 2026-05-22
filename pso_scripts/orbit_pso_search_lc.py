"""
PSO search on a background-subtracted light curve (lc) instead of event list.
Mimics orbit_pso_search.py but uses weighted Rayleigh/Leahy power on binned data.

Inputs
------
- Background-corrected light curve FITS (e.g., PN_S003_Imaging_4spec_lccorr.lc)
  with TIME and RATE (or COUNTS) columns; TIME is assumed barycentered (TDB).

Notes
-----
- Orbit correction: circular model with a1, P_orb, Tasc.
- Fdot: applied via de-chirp of times.
- Power: weighted Rayleigh Z1^2 with Leahy normalization (2/nph * (C^2+S^2)).
- Folding: weights counts into phase bins to derive pulse profile and PF.
- Defaults are set for the 2023 dataset; adjust ranges/initial guess as needed.
"""

import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso_lc")

# ---------- User-configurable inputs ----------
LC_PATH = "0901330101/ODF/PN_S003_Imaging_4spec_lccorr.lc"
A1_MIN, A1_MAX = 10.0, 200.0  # s
PB_MIN, PB_MAX = 4e4, 3.5e5   # s
TASC_MIN, TASC_MAX = 7.99120e8 - 5e4, 7.99120e8 + 5e4  # s (around 2023 epoch)
FREQ_MIN, FREQ_MAX = 0.20, 0.30  # Hz
FDOT_MIN, FDOT_MAX = -2e-8, 2e-8  # Hz/s

SWARM_SIZE = 400
N_ITER = 20000
W_INERTIA = 0.35
C1 = 1.4
C2 = 1.4

# Seed near 2023 best; adjust for other epochs
INITIAL_GUESS = np.array([78.18, 1.2275e5, 7.9912467e8, 0.22645, 3.0e-11])

NBIN_FOLD = 32

# Finite-difference steps for crude uncertainty estimate
PARAM_NAMES = ("a1 [s]", "P_orb [s]", "Tasc [s]", "freq [Hz]", "fdot [Hz/s]")
FD_STEPS = np.array([0.3, 800.0, 300.0, 3e-4, 5e-11], dtype=float)


def load_lc(path: str):
    with fits.open(path) as hdul:
        data = hdul[1].data
        time = np.asarray(data["TIME"], dtype=float)
        if "RATE" in data.columns.names:
            rate = np.asarray(data["RATE"], dtype=float)
            counts = rate
            dt_header = hdul[1].header.get("TIMEDEL", None)
        elif "COUNTS" in data.columns.names:
            counts = np.asarray(data["COUNTS"], dtype=float)
            dt_header = hdul[1].header.get("TIMEDEL", None)
        else:
            raise ValueError("Light curve must have RATE or COUNTS column.")
        # Infer bin width
        if dt_header is not None:
            dt = float(dt_header)
        else:
            dt = np.median(np.diff(time))
        # If RATE, convert to counts
        if "RATE" in data.columns.names:
            counts = counts * dt
        mask = np.isfinite(time) & np.isfinite(counts) & (counts >= 0)
        time = time[mask]
        counts = counts[mask]
    order = np.argsort(time)
    time = time[order]
    counts = counts[order]
    return time, counts, dt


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


def leahy_power_weighted(times, weights, freq):
    nph = weights.sum()
    if nph <= 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = (weights * np.cos(ang)).sum()
    s = (weights * np.sin(ang)).sum()
    return 2.0 / nph * (c * c + s * s)


def objective(params, times, weights):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = leahy_power_weighted(t_corr, weights, freq)
    return -power  # PSO minimizes


def bounded_objective(params, times, weights):
    clipped = project_bounds(params.copy())
    return objective(clipped, times, weights)


def project_bounds(position):
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def run_pso(times, weights):
    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(A1_MIN, A1_MAX, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(PB_MIN, PB_MAX, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(FREQ_MIN, FREQ_MAX, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(FDOT_MIN, FDOT_MAX, SWARM_SIZE)
    positions[0] = project_bounds(INITIAL_GUESS.copy())
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times, weights) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    LOGGER.info(
        "Init best: a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, Leahy=%.2f",
        gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], -gbest_val,
    )

    for iteration in range(N_ITER):
        r1 = np.random.rand(SWARM_SIZE, 5)
        r2 = np.random.rand(SWARM_SIZE, 5)
        velocities = (
            W_INERTIA * velocities
            + C1 * r1 * (pbest_pos - positions)
            + C2 * r2 * (gbest_pos - positions)
        )
        positions = positions + velocities
        for i in range(SWARM_SIZE):
            positions[i] = project_bounds(positions[i])

        for i in range(SWARM_SIZE):
            val = objective(positions[i], times, weights)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
        if (iteration + 1) % 50 == 0:
            LOGGER.info(
                "Iter %05d: best Leahy=%.2f (a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
                iteration + 1, -gbest_val, gbest_pos[0], gbest_pos[1] / 1e3,
                gbest_pos[2], gbest_pos[3], gbest_pos[4],
            )

    best_power = -gbest_val
    LOGGER.info(
        "PSO finished: Leahy=%.2f, a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f, freq=%.6f Hz, fdot=%.2e",
        best_power, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )
    LOGGER.info("p_local ≈ %.3e", np.exp(-0.5 * best_power))
    sigma = estimate_uncertainties(times, weights, gbest_pos)
    for name, val, err in zip(PARAM_NAMES, gbest_pos, sigma):
        if np.isfinite(err) and err > 0:
            LOGGER.info(
                "%s = %.6g ± %.3g (1σ) | ± %.3g (2σ) | ± %.3g (3σ)",
                name, val, err, 2 * err, 3 * err,
            )
        else:
            LOGGER.warning("Could not estimate uncertainty for %s", name)
    return gbest_pos, best_power


def estimate_uncertainties(times, weights, best_pos):
    npar = len(best_pos)
    hessian = np.zeros((npar, npar), dtype=float)
    base = bounded_objective(best_pos, times, weights)
    for i in range(npar):
        hi = FD_STEPS[i]
        if hi == 0:
            continue
        ei = np.zeros(npar)
        ei[i] = 1.0
        f_plus = bounded_objective(best_pos + hi * ei, times, weights)
        f_minus = bounded_objective(best_pos - hi * ei, times, weights)
        hessian[i, i] = (f_plus - 2 * base + f_minus) / (hi * hi)
        for j in range(i + 1, npar):
            hj = FD_STEPS[j]
            if hj == 0:
                continue
            ej = np.zeros(npar)
            ej[j] = 1.0
            f_pp = bounded_objective(best_pos + hi * ei + hj * ej, times, weights)
            f_pm = bounded_objective(best_pos + hi * ei - hj * ej, times, weights)
            f_mp = bounded_objective(best_pos - hi * ei + hj * ej, times, weights)
            f_mm = bounded_objective(best_pos - hi * ei - hj * ej, times, weights)
            hessian_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian_ij
            hessian[j, i] = hessian_ij
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian, rcond=1e-8)
    diag = np.clip(np.diag(cov), 0.0, None)
    sigma = np.sqrt(diag)
    return sigma


def fold_profile(times, weights, params, nbin=NBIN_FOLD):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    tref = t_corr.min()
    dt = t_corr - tref
    # Phase with fdot term folded into time correction above; here simple freq * dt
    phase = (freq * dt) % 1.0
    hist, edges = np.histogram(phase, bins=nbin, range=(0.0, 1.0), weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def pulse_fraction(profile):
    num = profile.max() - profile.min()
    den = profile.max() + profile.min()
    return num / den if den > 0 else 0.0


def plot_fold(phase, profile, out="lc_pso_fold.png"):
    prof_norm = profile / profile.mean() if profile.mean() > 0 else profile
    two_phase = np.concatenate([phase, phase + 1.0])
    two_prof = np.concatenate([prof_norm, prof_norm])
    plt.figure(figsize=(6, 4))
    plt.plot(two_phase, two_prof, "o-", lw=1.4)
    plt.xlabel("Pulse phase")
    plt.ylabel("Normalized counts")
    plt.title("Folded profile (light curve, PSO best)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()
    LOGGER.info("Saved folded profile to %s", out)


def main():
    times, counts, dt = load_lc(LC_PATH)
    LOGGER.info("Loaded LC: %d bins, dt=%.4f s, total counts=%.1f", len(times), dt, counts.sum())
    best_pos, best_power = run_pso(times, counts)
    LOGGER.info("Best params: %s", best_pos)
    phase, prof = fold_profile(times, counts, best_pos, nbin=NBIN_FOLD)
    pf = pulse_fraction(prof)
    LOGGER.info("Pulse fraction (lc weighted) = %.3f", pf)
    plot_fold(phase, prof)


if __name__ == "__main__":
    main()

