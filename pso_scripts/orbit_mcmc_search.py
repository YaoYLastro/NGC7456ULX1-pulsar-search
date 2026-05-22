"""
Run an MCMC sampler around the PSO best solution to estimate parameter
uncertainties and significance of the detected signal.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from astropy.io import fits

try:
    import emcee
except ImportError as exc:  # pragma: no cover
    raise SystemExit("emcee is required: pip install emcee") from exc

try:
    import corner  # type: ignore

    HAS_CORNER = True
except ImportError:
    HAS_CORNER = False

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_mcmc")

# EVT_PATH = Path("0824450401/ODF/PN_S003_Imaging_4spec_src_0.074.evt")
EVT_PATH = "0824450401/ODF/PN_S003_Imaging_4spec_src.evt"
# EVT_PATH = Path("0901330101/ODF/PN_S003_Imaging_4spec_src_0.074.evt")

"""
2023:
> python orbit_mcmc_search.py
[13:54:36] INFO Loaded 10448 photons from 0901330101/ODF/PN_S003_Imaging_4spec_src_0.074.evt
[13:54:36] INFO Running MCMC with 128 walkers, 60000 steps
100%|███████████████████████████████████████████████████████████████████████████| 60000/60000 [47:37<00:00, 21.00it/s]
[14:42:13] INFO Saved chain and diagnostics to orbit_mcmc_chain.npz
[14:42:13] INFO a1 (s) = 78.5841 (+0.659092 / -0.837796)
[14:42:13] INFO P_orb (s) = 122547 (+994.008 / -3925.55)
[14:42:13] INFO Tasc (s) = 7.99125e+08 (+1931.87 / -532.34)
[14:42:13] INFO freq (Hz) = 0.226462 (+5.92099e-05 / -8.16753e-06)
[14:42:13] INFO fdot (Hz/s) = 1.03998e-10 (+4.97904e-11 / -4.86804e-11)
[14:42:13] INFO Leahy power = 43.0768 (+4.04544 / -8.31849)
[14:42:13] INFO p_local = 4.42589e-10 (+2.78933e-08 / -3.84037e-10)
[14:42:13] INFO Mean acceptance fraction: 0.250
[14:42:14] WARNING Too few points to create valid contours
[14:42:14] WARNING Too few points to create valid contours
[14:42:19] INFO Saved corner plot to orbit_mcmc_corner.png
"""

A1_MIN, A1_MAX = 10.0, 200.0  # s
PB_MIN, PB_MAX = 4.0e4, 3.5e5  # s
# TASC_MIN, TASC_MAX = 7.99123529e8 - 5.0e5, 7.99109e8 + 5.0e5  # s
TASC_MIN, TASC_MAX = 643072116.4 - 500000.0, 643072116.4 + 500000.0  # s
FREQ_MIN, FREQ_MAX = 0.21, 0.23  # Hz
FDOT_MIN, FDOT_MAX = -5.0e-9, 5.0e-9  # Hz/s


"""
2018
[21:03:09] INFO Iter 50000: best Leahy=46.28 (a1=35.11 s, P=102957.5 s, Tasc=643072116.4, freq=0.221857, fdot=1.55e-10)
[21:03:09] INFO PSO finished: Leahy=46.28, a1=35.114 s, P_orb=103.0 ks, Tasc=643072116.4, freq=0.221857 Hz, fdot=1.55e-10
"""


# BEST_GUESS = np.array([78.49, 1.226503e5, 7.991247171e8, 0.226457, 1.027e-10])
BEST_GUESS = np.array([35.114, 102957.5, 643072116.4, 0.221857, 1.55e-10])

PRIOR_SIGMA = np.array([20.0, 2.0e5, 2.0e5, 3.0e-2, 5.0e-10])
PRIOR_MEAN = BEST_GUESS.copy()

N_WALKERS = 128
N_STEPS = 40000
BURN_IN = 8000
THIN = 5

CHAIN_FILE = Path("orbit_mcmc_chain_2018.npz")
CORNER_FILE = Path("orbit_mcmc_corner_2018.png")


def load_events(path: Path) -> np.ndarray:
    """Load photon arrival times and filter on PI 30-12000 if available."""
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask_pi = (energies >= 300.0) & (energies <= 12000.0)
            times = times[mask_pi]
        gti = np.asarray(hdul["GTI"].data, dtype=np.float64) if "GTI" in hdul else None
    if gti is not None:
        mask = np.zeros_like(times, dtype=bool)
        for start, stop in gti:
            mask |= (times >= start) & (times <= stop)
        times = times[mask]
    return np.sort(times)


def correct_times_circular(t: np.ndarray, a1lt_s: float, pb_s: float, tasc_s: float) -> np.ndarray:
    phase = 2.0 * np.pi * (t - tasc_s) / pb_s
    delay = a1lt_s * np.sin(phase)
    return t - delay


def apply_fdot(times: np.ndarray, freq: float, fdot: float) -> np.ndarray:
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def leahy_power(times: np.ndarray, freq: float) -> float:
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2.0 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def project_bounds(position: np.ndarray) -> np.ndarray:
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def log_prior(theta: Iterable[float]) -> float:
    a1, pb, tasc, freq, fdot = theta
    vec = np.array([a1, pb, tasc, freq, fdot])
    if np.any(vec < PRIOR_MEAN - 5 * PRIOR_SIGMA) or np.any(vec > PRIOR_MEAN + 5 * PRIOR_SIGMA):
        return -np.inf
    delta = (vec - PRIOR_MEAN) / PRIOR_SIGMA
    return -0.5 * np.sum(delta * delta)


def log_likelihood(theta: Iterable[float], times: np.ndarray) -> float:
    a1, pb, tasc, freq, fdot = theta
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = leahy_power(t_corr, freq)
    return 0.5 * power  # ∝ log-likelihood for Rayleigh statistic


def log_probability(theta: Iterable[float], times: np.ndarray) -> float:
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, times)


def initialize_walkers(best: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p0 = best + rng.normal(scale=PRIOR_SIGMA, size=(N_WALKERS, best.size))
    for row in p0:
        project_bounds(row)
    return p0


def summarize_chain(samples: np.ndarray, label: str) -> Tuple[float, float, float]:
    q16, q50, q84 = np.percentile(samples, [16, 50, 84])
    LOGGER.info("%s = %.6g (+%.6g / -%.6g)", label, q50, q84 - q50, q50 - q16)
    return q16, q50, q84


def run_mcmc():
    times = load_events(EVT_PATH)
    LOGGER.info("Loaded %d photons from %s", times.size, EVT_PATH)

    rng = np.random.default_rng(1234)
    p0 = initialize_walkers(BEST_GUESS, rng)

    sampler = emcee.EnsembleSampler(N_WALKERS, BEST_GUESS.size, log_probability, args=(times,))
    LOGGER.info("Running MCMC with %d walkers, %d steps", N_WALKERS, N_STEPS)
    sampler.run_mcmc(p0, N_STEPS, progress=True)

    chain = sampler.get_chain(discard=BURN_IN, thin=THIN, flat=False)
    flat_chain = chain.reshape(-1, BEST_GUESS.size)
    log_prob = sampler.get_log_prob(discard=BURN_IN, thin=THIN, flat=True)
    power_samples = 2.0 * log_prob
    p_values = np.exp(-0.5 * power_samples)

    np.savez(
        CHAIN_FILE,
        chain=chain,
        flat_chain=flat_chain,
        log_prob=log_prob,
        power_samples=power_samples,
        p_values=p_values,
        labels=np.array(["a1", "P_orb", "Tasc", "freq", "fdot"]),
    )
    LOGGER.info("Saved chain and diagnostics to %s", CHAIN_FILE)

    labels = ["a1 (s)", "P_orb (s)", "Tasc (s)", "freq (Hz)", "fdot (Hz/s)"]
    for idx, label in enumerate(labels):
        summarize_chain(flat_chain[:, idx], label)

    summarize_chain(power_samples, "Leahy power")
    summarize_chain(p_values, "p_local")

    acc_frac = np.mean(sampler.acceptance_fraction)
    LOGGER.info("Mean acceptance fraction: %.3f", acc_frac)

    if HAS_CORNER:
        fig = corner.corner(flat_chain, labels=labels, show_titles=True)
        fig.savefig(CORNER_FILE, dpi=200)
        LOGGER.info("Saved corner plot to %s", CORNER_FILE)


if __name__ == "__main__":
    run_mcmc()


