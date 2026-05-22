"""
PSO search using H-test statistic instead of Z^2_n or Leahy.

H-test formula: H = max_{n=1..N} (Z^2_n - 4*(n-1))
where Z^2_n is the Z^2 statistic using n harmonics.

Features
--------
- Choose dataset (2018 or 2023) via --epoch.
- Choose maximum harmonic number (N) via --maxharm (e.g., 1,2,3,...).
- Search parameters: a1, P_orb, Tasc, freq, fdot.
- Reports best H-test value and local p-value.
"""

import argparse
import logging
import numpy as np
from astropy.io import fits
import json
import pickle
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso_h")

# A1_MIN, A1_MAX = 10.0, 200.0  # s
# PB_MIN, PB_MAX = 3.5e4, 4.0e5  # s

A1_MIN, A1_MAX = 0.1, 50.0  # s
PB_MIN, PB_MAX = 3e4, 5.0e5  # s

EVT_PATH = ""
TASC_MIN, TASC_MAX = 0.0, 0.0  # s
FREQ_MIN, FREQ_MAX = 0.0, 0.0  # Hz
FDOT_MIN, FDOT_MAX = 0.0, 0.0  # Hz/s

# Energy range for event selection
EMIN = 200.0  # keV (PI channel units)
EMAX = 12000.0  # keV (PI channel units)

SWARM_SIZE = 500
N_ITER = 3000
W_INERTIA = 0.1
C1 = 1.4
C2 = 1.4

FD_STEPS = np.array([0.3, 800.0, 300.0, 3e-4, 5e-11], dtype=float)
PARAM_NAMES = ("a1 [s]", "P_orb [s]", "Tasc [s]", "freq [Hz]", "fdot [Hz/s]")

"""
2018
[10:49:18] INFO Iter 15000: H=41.77 (n=4, a1=52.23 s, P=122.2 ks, Tasc=643071903.3, freq=0.222006, fdot=5.40e-10)
[10:49:18] INFO PSO finished: H=41.77 (n=4), a1=52.226 s, P_orb=122.2 ks, Tasc=643071903.3, freq=0.222006 Hz, fdot=5.40e-10
[10:49:18] INFO p_local ≈ 8.503e-10
[10:49:18] INFO a1 [s] = 52.2255 ± 0.0692 (1σ) | ± 0.138 (2σ) | ± 0.208 (3σ)
[10:49:18] INFO P_orb [s] = 122199 ± 217 (1σ) | ± 434 (2σ) | ± 651 (3σ)
[10:49:18] INFO Tasc [s] = 6.43072e+08 ± 55.6 (1σ) | ± 111 (2σ) | ± 167 (3σ)
[10:49:18] INFO freq [Hz] = 0.222006 ± 3.39e-05 (1σ) | ± 6.78e-05 (2σ) | ± 0.000102 (3σ)
[10:49:18] INFO fdot [Hz/s] = 5.40474e-10 ± 1.27e-11 (1σ) | ± 2.54e-11 (2σ) | ± 3.82e-11 (3σ)

[02:32:12] INFO Iter 00650: H=50.08 (n=3, a1=55.93 s, P=217.7 ks, Tasc=643206755.2, freq=0.229169, fdot=1.00e-09)

[07:54:06] INFO Iter 01100: H=47.94 (n=3, a1=91.52 s, P=140.3 ks, Tasc=643306626.8, freq=0.222300, fdot=2.47e-09)

[08:21:15] INFO PSO finished: H=48.09 (n=3), a1=91.484 s, P_orb=140.6 ks, Tasc=643306988.5, freq=0.222294 Hz, fdot=2.35e-09
[08:21:15] INFO p_local ≈ 3.607e-11
[08:21:15] INFO a1 [s] = 91.4844 ± 0.0988 (1σ) | ± 0.198 (2σ) | ± 0.296 (3σ)
[08:21:15] INFO P_orb [s] = 140591 ± 85.7 (1σ) | ± 171 (2σ) | ± 257 (3σ)
[08:21:15] INFO Tasc [s] = 6.43307e+08 ± 31.2 (1σ) | ± 62.3 (2σ) | ± 93.5 (3σ)
[08:21:15] INFO freq [Hz] = 0.222294 ± 3.13e-05 (1σ) | ± 6.26e-05 (2σ) | ± 9.39e-05 (3σ)
[08:21:15] INFO fdot [Hz/s] = 2.34891e-09 ± 1.05e-11 (1σ) | ± 2.1e-11 (2σ) | ± 3.15e-11 (3σ)
[08:21:15] INFO Saved particle data to pso_htest_2018_N5_E500-12000_20251211_082115.pkl (pickle format)
[08:21:15] INFO Saved summary to pso_htest_2018_N5_E500-12000_20251211_082115_summary.json (JSON format)
[08:21:29] INFO Best harmonic number: n=3


2023:

[17:05:52] INFO Iter 29680: best Leahy=64.73 (a1=84.29 s, P=121104.7 s, Tasc=799126168.3, freq=0.226585, fdot=1.54e-09)
[17:05:53] INFO Iter 29690: best Leahy=64.73 (a1=84.29 s, P=121104.7 s, Tasc=799126168.3, freq=0.226585, fdot=1.54e-09)

[10:23:52] INFO Iter 01300: H=49.36 (n=1, a1=78.54 s, P=122.9 ks, Tasc=799124656.5, freq=0.226458, fdot=1.28e-10)
"""

DATASETS = {
    "2018": {
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.430714964e8,
        "tasc_span": 1.0e6,
        "freq_min": 0.22,
        "freq_max": 0.23,
        "fdot_min": 0,
        "fdot_max": 2e-8,
        # "initial_guess": np.array([86, 1.222e5, 6.430719033e8, 0.222006, 5.4e-10]),
        "initial_guess": np.array([78.55, 1.229e5, 6.430714964e8, 0.226458, 1.3e-10]),
        # "initial_guess": np.array([52.23, 1.222e5, 6.430719033e8, 0.222006, 5.4e-10]),
        # "initial_guess": np.array([86.72, 1.236e5, 6.430719033e8, 0.222006, 5.70e-10]),
        # "initial_guess": np.array([55.93, 2.177e5, 6.432067552e8, 0.229169, 1e-9]),
        # "initial_guess": np.array([91.52, 1.403e5, 6.433066268e8, 0.222300, 2.47e-9]),
        # "initial_guess": np.array([91.4844, 1.40591e5, 6.433069885e8, 0.222294, 2.34891e-9]),
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.991261683e8,
        "tasc_span": 5.0e5,
        "freq_min": 0.22,
        "freq_max": 0.23,
        "fdot_min": 0,
        "fdot_max": 2e-8,
        # "initial_guess": np.array([78.183, 1.227547e5, 7.991246727e8, 0.226453, 2.87e-11]),
        # "initial_guess": np.array([78.54, 1.229e5, 7.991246565e8, 0.226458, 1.28e-10]),
        # "initial_guess": np.array([53.99, 1.251e5, 7.995919257e8, 0.228698, 3.52e-9]),
        # "initial_guess": np.array([86.72, 1.236e5, 7.991244246e8, 0.226497, 5.70e-10]),
        "initial_guess": np.array([84.39, 1.211047e5, 7.991261683e8, 0.226585, 1.54e-9]),
    },
}


def use_dataset(epoch: str):
    """Populate global search bounds for a given epoch."""
    global EVT_PATH, TASC_MIN, TASC_MAX, FREQ_MIN, FREQ_MAX, FDOT_MIN, FDOT_MAX, INITIAL_GUESS
    cfg = DATASETS[epoch]
    EVT_PATH = cfg["evt"]
    TASC_MIN = cfg["tasc_center"] - cfg["tasc_span"]
    TASC_MAX = cfg["tasc_center"] + cfg["tasc_span"]
    FREQ_MIN = cfg["freq_min"]
    FREQ_MAX = cfg["freq_max"]
    FDOT_MIN = cfg["fdot_min"]
    FDOT_MAX = cfg["fdot_max"]
    INITIAL_GUESS = cfg["initial_guess"]
    LOGGER.info(
        "Using %s dataset: evt=%s, Tasc=[%.1f, %.1f], freq=[%.3f, %.3f]",
        epoch, EVT_PATH, TASC_MIN, TASC_MAX, FREQ_MIN, FREQ_MAX,
    )


def load_events(path, emin=None, emax=None):
    """Load events from FITS file with energy filtering.
    
    Parameters
    ----------
    path : str
        Path to FITS event file
    emin : float, optional
        Minimum energy (PI channel). If None, uses global EMIN.
    emax : float, optional
        Maximum energy (PI channel). If None, uses global EMAX.
    """
    if emin is None:
        emin = EMIN
    if emax is None:
        emax = EMAX
        
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask = (energies > emin) & (energies < emax)
            times = times[mask]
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


def z_n_power(times, freq, n_harm):
    """Compute Z^2_n statistic for phases at given freq."""
    if times.size == 0:
        return 0.0
    phase = (freq * times) % 1.0
    two_pi = 2.0 * np.pi
    z2 = 0.0
    for k in range(1, n_harm + 1):
        ang = two_pi * k * phase
        c = np.cos(ang).sum()
        s = np.sin(ang).sum()
        z2 += c * c + s * s
    return 2.0 * z2 / times.size


def h_test_power(times, freq, max_harm):
    """
    Compute H-test statistic: H = max_{n=1..N} (Z^2_n - 4*(n-1))
    
    Optimized version: computes harmonics incrementally to avoid redundant calculations.
    Instead of calling z_n_power() for each n (which recomputes all previous harmonics),
    this function accumulates the harmonic contributions incrementally.
    
    Parameters
    ----------
    times : array
        Event times
    freq : float
        Frequency to test
    max_harm : int
        Maximum harmonic number N to consider
        
    Returns
    -------
    h_value : float
        H-test statistic value
    best_n : int
        Harmonic number n that gave the maximum H value
    """
    if times.size == 0:
        return 0.0, 1
    
    n_events = times.size
    phase = (freq * times) % 1.0
    two_pi = 2.0 * np.pi
    
    # Compute harmonics incrementally, accumulating Z^2_n
    # This avoids recomputing lower harmonics for each n
    z2_cumulative = 0.0
    h_max = -np.inf
    best_n = 1
    
    for n in range(1, max_harm + 1):
        # Only compute the n-th harmonic contribution
        ang = two_pi * n * phase
        c = np.cos(ang).sum()
        s = np.sin(ang).sum()
        z2_cumulative += c * c + s * s
        
        # Z^2_n = 2 * cumulative_sum / n_events
        z2_n = 2.0 * z2_cumulative / n_events
        h_n = z2_n - 4.0 * (n - 1)
        
        if h_n > h_max:
            h_max = h_n
            best_n = n
    
    return h_max, best_n


def project_bounds(position):
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def objective(params, times, max_harm):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    h_value, _ = h_test_power(t_corr, freq, max_harm)
    return -h_value  # PSO minimizes


def bounded_objective(params, times, max_harm):
    clipped = project_bounds(params.copy())
    return objective(clipped, times, max_harm)


def estimate_uncertainties(times, best_pos, max_harm):
    """Approximate σ via finite-difference Hessian on -H."""
    npar = len(best_pos)
    hessian = np.zeros((npar, npar), dtype=float)
    base = bounded_objective(best_pos, times, max_harm)
    for i in range(npar):
        hi = FD_STEPS[i]
        if hi == 0:
            continue
        ei = np.zeros(npar)
        ei[i] = 1.0
        f_plus = bounded_objective(best_pos + hi * ei, times, max_harm)
        f_minus = bounded_objective(best_pos - hi * ei, times, max_harm)
        hessian[i, i] = (f_plus - 2 * base + f_minus) / (hi * hi)
        for j in range(i + 1, npar):
            hj = FD_STEPS[j]
            if hj == 0:
                continue
            ej = np.zeros(npar)
            ej[j] = 1.0
            f_pp = bounded_objective(best_pos + hi * ei + hj * ej, times, max_harm)
            f_pm = bounded_objective(best_pos + hi * ei - hj * ej, times, max_harm)
            f_mp = bounded_objective(best_pos - hi * ei + hj * ej, times, max_harm)
            f_mm = bounded_objective(best_pos - hi * ei - hj * ej, times, max_harm)
            hessian_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian_ij
            hessian[j, i] = hessian_ij
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian, rcond=1e-8)
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return sigma


def run_pso(times, max_harm):
    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(A1_MIN, A1_MAX, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(PB_MIN, PB_MAX, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(FREQ_MIN, FREQ_MAX, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(FDOT_MIN, FDOT_MAX, SWARM_SIZE)
    positions[0] = project_bounds(INITIAL_GUESS.copy())
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times, max_harm) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]
    
    # Get best harmonic number for initial best
    _, best_n_init = h_test_power(
        correct_times_circular(
            apply_fdot(times, gbest_pos[3], gbest_pos[4]),
            gbest_pos[0], gbest_pos[1], gbest_pos[2]
        ),
        gbest_pos[3],
        max_harm
    )

    LOGGER.info(
        "Init best: H=%.2f (n=%d, a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
        -gbest_val, best_n_init, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )

    # Store particle positions and powers for heatmap
    # Record every N iterations to save space
    particle_data = []  # List of dicts: {iteration, positions, powers}
    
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

        # Evaluate all particles and store their positions and powers
        current_powers = np.zeros(SWARM_SIZE)
        for i in range(SWARM_SIZE):
            val = objective(positions[i], times, max_harm)
            current_powers[i] = -val  # Store as positive H-test value
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
        
        # Store all particle positions and powers periodically
        if (iteration + 1) % 100 == 0 or iteration == 0:
            particle_data.append({
                'iteration': iteration + 1,
                'positions': positions.copy(),  # Shape: (SWARM_SIZE, 5)
                'powers': current_powers.copy(),  # Shape: (SWARM_SIZE,)
            })
        
        if (iteration + 1) % 50 == 0:
            # Get best harmonic number for logging
            t_corr = correct_times_circular(
                apply_fdot(times, gbest_pos[3], gbest_pos[4]),
                gbest_pos[0], gbest_pos[1], gbest_pos[2]
            )
            _, best_n = h_test_power(t_corr, gbest_pos[3], max_harm)
            LOGGER.info(
                "Iter %05d: H=%.2f (n=%d, a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
                iteration + 1, -gbest_val, best_n, gbest_pos[0], gbest_pos[1] / 1e3,
                gbest_pos[2], gbest_pos[3], gbest_pos[4],
            )

    best_power = -gbest_val
    # Get final best harmonic number
    t_corr = correct_times_circular(
        apply_fdot(times, gbest_pos[3], gbest_pos[4]),
        gbest_pos[0], gbest_pos[1], gbest_pos[2]
    )
    _, best_n_final = h_test_power(t_corr, gbest_pos[3], max_harm)
    
    LOGGER.info(
        "PSO finished: H=%.2f (n=%d), a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f, freq=%.6f Hz, fdot=%.2e",
        best_power, best_n_final, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )
    p_local = np.exp(-0.5 * best_power)
    LOGGER.info("p_local ≈ %.3e", p_local)
    # Trial number: total H-test evaluations in this PSO run (conservative upper bound for trials)
    n_eval = SWARM_SIZE * (1 + N_ITER)
    fap_upper = min(1.0, n_eval * p_local)
    LOGGER.info(
        "N_trials (N_eval) = %d (SWARM_SIZE×[1+N_ITER]); FAP_global_upper ≤ %.3e (use MC/GEV for definitive FAP).",
        n_eval, fap_upper,
    )
    
    # Store final iteration particle data
    final_powers = np.array([-objective(pos, times, max_harm) for pos in positions])
    particle_data.append({
        'iteration': N_ITER,
        'positions': positions.copy(),
        'powers': final_powers.copy(),
    })
    
    # Estimate uncertainties
    sigma = estimate_uncertainties(times, gbest_pos, max_harm)
    for name, val, err in zip(PARAM_NAMES, gbest_pos, sigma):
        if np.isfinite(err) and err > 0:
            LOGGER.info(
                "%s = %.6g ± %.3g (1σ) | ± %.3g (2σ) | ± %.3g (3σ)",
                name, val, err, 2 * err, 3 * err,
            )
        else:
            LOGGER.warning("Could not estimate uncertainty for %s", name)
    
    return times, gbest_pos, best_power, best_n_final, particle_data, sigma


def save_results(epoch, max_harm, best_pos, best_power, best_n, sigma, particle_data, 
                 emin, emax, output_prefix="pso_htest"):
    """Save PSO results including all particle positions and powers using pickle format.
    
    Parameters
    ----------
    epoch : str
        Dataset epoch (e.g., '2018', '2023')
    max_harm : int
        Maximum harmonic number used
    best_pos : array
        Best parameter position [a1, p_orb, tasc, freq, fdot]
    best_power : float
        Best H-test value
    best_n : int
        Best harmonic number
    sigma : array
        Parameter uncertainties
    particle_data : list
        List of dicts containing particle positions and powers for each recorded iteration
        Each dict has: {'iteration': int, 'positions': array (SWARM_SIZE, 5), 'powers': array (SWARM_SIZE,)}
    emin : float
        Minimum energy used
    emax : float
        Maximum energy used
    output_prefix : str
        Prefix for output files
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Prepare data dictionary for pickle
    data_dict = {
        'metadata': {
            'timestamp': timestamp,
            'epoch': epoch,
            'max_harm': int(max_harm),
            'energy_range': {'emin': float(emin), 'emax': float(emax)},
            'pso_params': {
                'swarm_size': SWARM_SIZE,
                'n_iter': N_ITER,
                'w_inertia': W_INERTIA,
                'c1': C1,
                'c2': C2,
            },
            'search_bounds': {
                'a1': [float(A1_MIN), float(A1_MAX)],
                'p_orb': [float(PB_MIN), float(PB_MAX)],
                'freq': [float(FREQ_MIN), float(FREQ_MAX)],
                'fdot': [float(FDOT_MIN), float(FDOT_MAX)],
            }
        },
        'best_result': {
            'h_value': float(best_power),
            'best_n': int(best_n),
            'position': best_pos.copy(),  # [a1, p_orb, tasc, freq, fdot]
        },
        'uncertainties': sigma.copy(),
        'particle_data': particle_data,  # All particle positions and powers
    }
    
    # Save as pickle (binary format, preserves numpy arrays and all data types)
    pickle_filename = f"{output_prefix}_{epoch}_N{max_harm}_E{emin:.0f}-{emax:.0f}_{timestamp}.pkl"
    with open(pickle_filename, 'wb') as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    LOGGER.info("Saved particle data to %s (pickle format)", pickle_filename)
    
    # Also save a JSON summary for quick inspection (without particle data)
    json_data = {
        'timestamp': timestamp,
        'epoch': epoch,
        'max_harm': int(max_harm),
        'energy_range': {'emin': float(emin), 'emax': float(emax)},
        'best_result': {
            'h_value': float(best_power),
            'best_n': int(best_n),
            'a1': float(best_pos[0]),
            'p_orb': float(best_pos[1]),
            'tasc': float(best_pos[2]),
            'freq': float(best_pos[3]),
            'fdot': float(best_pos[4]),
        },
        'uncertainties': {
            'a1': float(sigma[0]) if len(sigma) > 0 and np.isfinite(sigma[0]) else None,
            'p_orb': float(sigma[1]) if len(sigma) > 1 and np.isfinite(sigma[1]) else None,
            'tasc': float(sigma[2]) if len(sigma) > 2 and np.isfinite(sigma[2]) else None,
            'freq': float(sigma[3]) if len(sigma) > 3 and np.isfinite(sigma[3]) else None,
            'fdot': float(sigma[4]) if len(sigma) > 4 and np.isfinite(sigma[4]) else None,
        },
        'particle_data_summary': {
            'n_recorded_iterations': len(particle_data),
            'iterations': [d['iteration'] for d in particle_data],
            'n_particles_per_iteration': SWARM_SIZE,
        },
        'pso_params': {
            'swarm_size': SWARM_SIZE,
            'n_iter': N_ITER,
            'w_inertia': W_INERTIA,
            'c1': C1,
            'c2': C2,
        },
        'search_bounds': {
            'a1': [float(A1_MIN), float(A1_MAX)],
            'p_orb': [float(PB_MIN), float(PB_MAX)],
            'tasc': [float(TASC_MIN), float(TASC_MAX)],
            'freq': [float(FREQ_MIN), float(FREQ_MAX)],
            'fdot': [float(FDOT_MIN), float(FDOT_MAX)],
        }
    }
    
    json_filename = f"{output_prefix}_{epoch}_N{max_harm}_E{emin:.0f}-{emax:.0f}_{timestamp}_summary.json"
    with open(json_filename, 'w') as f:
        json.dump(json_data, f, indent=2)
    LOGGER.info("Saved summary to %s (JSON format)", json_filename)


def plot_local_heatmap(times, center, max_harm, span_a1=5.0, span_pb=1e4, n_a1=100, n_pb=100):
    a1_vals = np.linspace(center[0] - span_a1, center[0] + span_a1, n_a1)
    pb_vals = np.linspace(center[1] - span_pb, center[1] + span_pb, n_pb)
    heat = np.zeros((n_a1, n_pb))

    for i, a1 in enumerate(a1_vals):
        for j, pb in enumerate(pb_vals):
            t_corr = correct_times_circular(times, a1, pb, center[2])
            t_corr = apply_fdot(t_corr, center[3], center[4])
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            h_value, _ = h_test_power(t_corr, center[3], max_harm)
            heat[i, j] = h_value

    extent = [pb_vals[0] / 1e3, pb_vals[-1] / 1e3, a1_vals[0], a1_vals[-1]]
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        LOGGER.warning("matplotlib not available; skipping heatmap plot.")
        return
    plt.figure(figsize=(7, 5))
    im = plt.imshow(heat, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label=f"H-test (max N={max_harm})")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title(f"Local H-test heatmap near PSO best")
    plt.tight_layout()
    plt.savefig(f"pso_local_heatmap_htest_N{max_harm}_{np.max(heat)}_{center[0]:.2f}_{center[1]:.2f}_{center[2]:.2f}_{center[3]:.6f}_{center[4]:.2e}.png", dpi=250)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="PSO pulsation search using H-test statistic."
    )
    parser.add_argument(
        "--epoch",
        choices=sorted(DATASETS.keys()),
        default="2023",
        help="Dataset to use (sets evt, Tasc window, initial guess).",
    )
    parser.add_argument(
        "--maxharm",
        type=int,
        default=5,
        help="Maximum harmonic number N for H-test (e.g., 1,2,3,4,5...).",
    )
    parser.add_argument(
        "--emin",
        type=float,
        default=None,
        help=f"Minimum energy (PI channel). Default: {EMIN}",
    )
    parser.add_argument(
        "--emax",
        type=float,
        default=None,
        help=f"Maximum energy (PI channel). Default: {EMAX}",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving results to files.",
    )
    args = parser.parse_args()

    # Use provided energy range or defaults
    emin = args.emin if args.emin is not None else EMIN
    emax = args.emax if args.emax is not None else EMAX
    
    LOGGER.info("Energy range: %.1f - %.1f (PI channels)", emin, emax)

    use_dataset(args.epoch)
    times = load_events(EVT_PATH, emin=emin, emax=emax)
    times, best_pos, best_power, best_n, particle_data, sigma = run_pso(times, args.maxharm)
    
    # Save results
    if not args.no_save:
        save_results(args.epoch, args.maxharm, best_pos, best_power, best_n, 
                    sigma, particle_data, emin, emax)
    
    plot_local_heatmap(times, best_pos, args.maxharm)
    LOGGER.info("Best harmonic number: n=%d", best_n)


if __name__ == "__main__":
    main()

