"""
Simple PSO demo to maximize Leahy power over (a1, P_orb) space.
Search ranges:
    a1  ∈ [20, 60] s
    P_orb ∈ [2.0e5, 3.0e5] s
Frequency fixed near 0.222 Hz, Tasc fixed to best-fit value.
"""

import argparse
import logging
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso")

A1_MIN, A1_MAX = 0.1, 60.0  # s
PB_MIN, PB_MAX = 3.5e4, 5.0e5  # s (200–300 ks)

EVT_PATH = ""
TASC_MIN, TASC_MAX = 0.0, 0.0  # s
FREQ_MIN, FREQ_MAX = 0.0, 0.0  # Hz
FDOT_MIN, FDOT_MAX = 0.0, 0.0  # Hz/s

SWARM_SIZE = 500
N_ITER = 2000
W_INERTIA = 0.3
C1 = 1.4
C2 = 1.4
# INITIAL_GUESS = np.array([28.63, 2.508e5, 7.991072466e8, 0.222002, 0.0])
# INITIAL_GUESS = np.array([20.987, 2.579e5, 7.991048443e8, 0.221941, 1.58e-9])
# INITIAL_GUESS = np.array([87.008, 1.273e5, 7.99123529e8, 0.226539, 2.07e-9])
# INITIAL_GUESS = np.array([80.430, 1.239539e5, 7.991243696e8, 0.226475, 5.61e-10])
# INITIAL_GUESS = np.array([78.49, 1.226503e5, 7.991247171e8, 0.226457, 10.27e-11])
"""
[21:28:13] INFO Iter 50000: best Leahy=47.52 (a1=78.18 s, P=122754.7 s, Tasc=799124672.7, freq=0.226453, fdot=2.87e-11)
[21:28:13] INFO PSO finished: Leahy=47.52, a1=78.183 s, P_orb=122.8 ks, Tasc=799124672.7, freq=0.226453 Hz, fdot=2.87e-11
[21:28:13] INFO p_local ≈ 4.796e-11

array([4.77728733e+01, 2.73000000e+05, 7.98826424e+08, 2.22079670e-01, 1.03376925e-09])

[16:31:32] INFO Iter 01250: H=64.61 (n=1, a1=84.39 s, P=121.2 ks, Tasc=799126110.8, freq=0.226584, fdot=1.53e-09)

[04:16:37] INFO PSO finished: Leahy=46.03, a1=45.905 s, P_orb=273.4 ks, Tasc=798825825.1, freq=0.222068 Hz, fdot=8.22e-10
[04:16:37] INFO p_local ≈ 1.008e-10
[04:16:37] INFO a1 [s] = 45.9055 ± 0.381 (1σ) | ± 0.761 (2σ) | ± 1.14 (3σ)
[04:16:37] INFO P_orb [s] = 273448 ± 129 (1σ) | ± 258 (2σ) | ± 387 (3σ)
[04:16:37] INFO Tasc [s] = 7.98826e+08 ± 188 (1σ) | ± 375 (2σ) | ± 563 (3σ)
[04:16:37] INFO freq [Hz] = 0.222068 ± 3.2e-05 (1σ) | ± 6.4e-05 (2σ) | ± 9.6e-05 (3σ)
[04:16:37] INFO fdot [Hz/s] = 8.22479e-10 ± 1.49e-11 (1σ) | ± 2.99e-11 (2σ) | ± 4.48e-11 (3σ)

[05:16:30] INFO PSO finished: Leahy=47.69, a1=35.268 s, P_orb=280.9 ks, Tasc=798816452.1, freq=0.221997 Hz, fdot=-4.65e-10
[05:16:30] INFO p_local ≈ 4.399e-11
[05:16:30] INFO a1 [s] = 35.2679 ± 0.387 (1σ) | ± 0.775 (2σ) | ± 1.16 (3σ)
[05:16:30] INFO P_orb [s] = 280910 ± 196 (1σ) | ± 392 (2σ) | ± 587 (3σ)
[05:16:30] INFO Tasc [s] = 7.98816e+08 ± 281 (1σ) | ± 563 (2σ) | ± 844 (3σ)
[05:16:30] INFO freq [Hz] = 0.221997 ± 3.13e-05 (1σ) | ± 6.26e-05 (2σ) | ± 9.39e-05 (3σ)
[05:16:30] INFO fdot [Hz/s] = -4.646e-10 ± 1.48e-11 (1σ) | ± 2.97e-11 (2σ) | ± 4.45e-11 (3σ)


P=366828.5 s, Tasc=799624638.0, freq=0.221708, fdot=-5.82e-09

[16:23:44] INFO Iter 00100: H=46.71 (n=1, a1=12.75 s, P=200.0 ks, Tasc=798917529.7, freq=0.221929, fdot=-1.73e-09)
[17:18:46] INFO Iter 02250: H=45.25 (n=1, a1=17.06 s, P=76.0 ks, Tasc=798926760.2, freq=0.228655, fdot=1.98e-08)
"""

# Parameter labels and finite-difference steps for uncertainty estimate
PARAM_NAMES = ("a1 [s]", "P_orb [s]", "Tasc [s]", "freq [Hz]", "fdot [Hz/s]")
FD_STEPS = np.array([0.3, 800.0, 300.0, 3e-4, 5e-11], dtype=float)

INITIAL_GUESS = np.array([31.65, 98492.7, 643071671.9, 0.221848, 6.71e-10])

DATASETS = {
    "2018": {
        # "evt": "0824450401/ODF/PN_S003_Imaging_4spec_rateLT06_src_bary_ph.evt",
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.430716719e8,
        "tasc_span": 5.0e4,
        "freq_min": 0.2,
        "freq_max": 0.23,
        "fdot_min": -1e-8,
        "fdot_max": 1e-8,
        "initial_guess": np.array([31.65, 98492.7, 6.430716719e8, 0.221848, 6.71e-10]),
        # "initial_guess": np.array([80, 1.222e5, 6.430719033e8, 0.222006, 5.4e-10]),
        # "initial_guess": np.array([80, 1.22108893e+05, 6.43757424e+08, 2.26252778e-01, 7.41571626e-10])
        # "initial_guess": np.array([12.75, 2.0e5, 6.43757424e+08, 0.221929, -1.73e-9]),
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.988258251e+08,
        "tasc_span": 5.0e5,
        "freq_min": 0.22,
        "freq_max": 0.23,
        "fdot_min": -2e-8,
        "fdot_max": 2e-8,
        # "initial_guess": np.array([12.75, 2.0e5, 7.989175297e8, 0.221929, -1.73e-9]),
        # "initial_guess": np.array([12.0, 2.2208878e5, 7.988916513e8, 0.221904, -2.17e-9]),
        # "initial_guess": np.array([17.06, 7.6e4, 7.989267602e8, 0.228655, 1.98e-08]),
        "initial_guess": np.array([45.905, 2.73448e5, 7.988258251e+08, 0.222068, 8.22e-10])
    },
}


def use_dataset(epoch: str):
    """Populate global search bounds for a given epoch ('2018' or '2023')."""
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


# Default to 2023 parameters unless overridden via CLI
use_dataset("2018")

def load_events(path):
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask = (energies > 200.0) & (energies < 12000.0)
            # mask = ((energies > 200.0) & (energies < 12000.0)) | ((energies > 12000.0))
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


def leahy_power(times, freq):
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def apply_fdot(times, freq, fdot):
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def objective(params, times):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = leahy_power(t_corr, freq)
    return -power  # PSO minimizes


def bounded_objective(params, times):
    """Evaluate objective while enforcing bounds."""
    clipped = project_bounds(params.copy())
    return objective(clipped, times)


def project_bounds(position):
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def run_pso():
    times = load_events(EVT_PATH)

    # Initialize swarm
    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(A1_MIN, A1_MAX, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(PB_MIN, PB_MAX, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(FREQ_MIN, FREQ_MAX, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(FDOT_MIN, FDOT_MAX, SWARM_SIZE)
    positions[0] = project_bounds(INITIAL_GUESS.copy())
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    LOGGER.info("Init best: a1=%.2f s, P_orb=%.1f s, Tasc=%.1f, freq=%.6f, Leahy=%.2f",
                gbest_pos[0], gbest_pos[1], gbest_pos[2], gbest_pos[3], -gbest_val)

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
            val = objective(positions[i], times)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
        if (iteration + 1) % 10 == 0:
            LOGGER.info(
                "Iter %03d: best Leahy=%.2f (a1=%.2f s, P=%.1f s, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
                iteration + 1, -gbest_val, gbest_pos[0], gbest_pos[1],
                gbest_pos[2], gbest_pos[3], gbest_pos[4],
            )

    best_power = -gbest_val
    LOGGER.info(
        "PSO finished: Leahy=%.2f, a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f, freq=%.6f Hz, fdot=%.2e",
        best_power, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )
    LOGGER.info("p_local ≈ %.3e", np.exp(-0.5 * best_power))
    sigma = estimate_uncertainties(times, gbest_pos)
    for name, val, err in zip(PARAM_NAMES, gbest_pos, sigma):
        if np.isfinite(err) and err > 0:
            LOGGER.info(
                "%s = %.6g ± %.3g (1σ) | ± %.3g (2σ) | ± %.3g (3σ)",
                name,
                val,
                err,
                2 * err,
                3 * err,
            )
        else:
            LOGGER.warning("Could not estimate uncertainty for %s", name)
    return times, gbest_pos, best_power


def estimate_uncertainties(times, best_pos):
    """Approximate 1σ uncertainties via finite-difference Hessian."""
    npar = len(best_pos)
    hessian = np.zeros((npar, npar), dtype=float)
    base = bounded_objective(best_pos, times)
    for i in range(npar):
        hi = FD_STEPS[i]
        if hi == 0:
            continue
        ei = np.zeros(npar)
        ei[i] = 1.0
        f_plus = bounded_objective(best_pos + hi * ei, times)
        f_minus = bounded_objective(best_pos - hi * ei, times)
        hessian[i, i] = (f_plus - 2 * base + f_minus) / (hi * hi)
        for j in range(i + 1, npar):
            hj = FD_STEPS[j]
            if hj == 0:
                continue
            ej = np.zeros(npar)
            ej[j] = 1.0
            f_pp = bounded_objective(best_pos + hi * ei + hj * ej, times)
            f_pm = bounded_objective(best_pos + hi * ei - hj * ej, times)
            f_mp = bounded_objective(best_pos - hi * ei + hj * ej, times)
            f_mm = bounded_objective(best_pos - hi * ei - hj * ej, times)
            hessian_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian_ij
            hessian[j, i] = hessian_ij
    # Guard against singular Hessian
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian, rcond=1e-8)
    diag = np.clip(np.diag(cov), 0.0, None)
    sigma = np.sqrt(diag)
    return sigma


def plot_local_heatmap(times, center, span_a1=3.0, span_pb=6.0e3, n_a1=60, n_pb=60):
    a1_vals = np.linspace(center[0] - span_a1, center[0] + span_a1, n_a1)
    pb_vals = np.linspace(center[1] - span_pb, center[1] + span_pb, n_pb)
    heat = np.zeros((n_a1, n_pb))

    for i, a1 in enumerate(a1_vals):
        for j, pb in enumerate(pb_vals):
            t_corr = correct_times_circular(times, a1, pb, center[2])
            t_corr = apply_fdot(t_corr, center[3], center[4])
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            heat[i, j] = leahy_power(t_corr, center[3])

    extent = [pb_vals[0] / 1e3, pb_vals[-1] / 1e3, a1_vals[0], a1_vals[-1]]
    plt.figure(figsize=(7, 5))
    im = plt.imshow(heat, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title("Local Leahy heatmap near PSO best")
    plt.tight_layout()
    plt.savefig("pso_local_heatmap.png", dpi=250)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PSO pulsation search over orbit/spin parameters (2018 or 2023)."
    )
    parser.add_argument(
        "--epoch",
        choices=sorted(DATASETS.keys()),
        default="2023",
        help="Which dataset to use (selects event file, Tasc window, initial guess).",
    )
    args = parser.parse_args()

    use_dataset(args.epoch)
    times, best_pos, best_power = run_pso()
    plot_local_heatmap(times, best_pos)
"""
Simple PSO demo to maximize Leahy power over (a1, P_orb) space.
Search ranges:
    a1  ∈ [20, 60] s
    P_orb ∈ [2.0e5, 3.0e5] s
Frequency fixed near 0.222 Hz, Tasc fixed to best-fit value.
"""

import argparse
import logging
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso")

A1_MIN, A1_MAX = 0.1, 90.0  # s
PB_MIN, PB_MAX = 1.0e5, 5.0e5  # s (200–300 ks)

EVT_PATH = ""
TASC_MIN, TASC_MAX = 0.0, 0.0  # s
FREQ_MIN, FREQ_MAX = 0.0, 0.0  # Hz
FDOT_MIN, FDOT_MAX = 0.0, 0.0  # Hz/s

SWARM_SIZE = 500
N_ITER = 50000
W_INERTIA = 0.3
C1 = 1.4
C2 = 1.4
# INITIAL_GUESS = np.array([28.63, 2.508e5, 7.991072466e8, 0.222002, 0.0])
# INITIAL_GUESS = np.array([20.987, 2.579e5, 7.991048443e8, 0.221941, 1.58e-9])
# INITIAL_GUESS = np.array([87.008, 1.273e5, 7.99123529e8, 0.226539, 2.07e-9])
# INITIAL_GUESS = np.array([80.430, 1.239539e5, 7.991243696e8, 0.226475, 5.61e-10])
# INITIAL_GUESS = np.array([78.49, 1.226503e5, 7.991247171e8, 0.226457, 10.27e-11])
"""
[21:28:13] INFO Iter 50000: best Leahy=47.52 (a1=78.18 s, P=122754.7 s, Tasc=799124672.7, freq=0.226453, fdot=2.87e-11)
[21:28:13] INFO PSO finished: Leahy=47.52, a1=78.183 s, P_orb=122.8 ks, Tasc=799124672.7, freq=0.226453 Hz, fdot=2.87e-11
[21:28:13] INFO p_local ≈ 4.796e-11

[16:31:32] INFO Iter 01250: H=64.61 (n=1, a1=84.39 s, P=121.2 ks, Tasc=799126110.8, freq=0.226584, fdot=1.53e-09)
"""

# Parameter labels and finite-difference steps for uncertainty estimate
PARAM_NAMES = ("a1 [s]", "P_orb [s]", "Tasc [s]", "freq [Hz]", "fdot [Hz/s]")
FD_STEPS = np.array([0.3, 800.0, 300.0, 3e-4, 5e-11], dtype=float)

INITIAL_GUESS = np.array([31.65, 98492.7, 643071671.9, 0.221848, 6.71e-10])

DATASETS = {
    "2018": {
        # "evt": "0824450401/ODF/PN_S003_Imaging_4spec_rateLT06_src_bary_ph.evt",
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.43757424e+08,
        "tasc_span": 5.0e4,
        "freq_min": 0.2262,
        "freq_max": 0.2263,
        "fdot_min": -1e-9,
        "fdot_max": 1e-9,
        # "initial_guess": np.array([31.65, 98492.7, 6.430716719e8, 0.221848, 6.71e-10]),
        # "initial_guess": np.array([80, 1.222e5, 6.430719033e8, 0.222006, 5.4e-10]),
        "initial_guess": np.array([80, 1.22108893e+05, 6.43757424e+08, 2.26252778e-01, 7.41571626e-10])
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.991246727e8,
        "tasc_span": 5.0e5,
        "freq_min": 0.22,
        "freq_max": 0.23,
        "fdot_min": -2e-8,
        "fdot_max": 2e-8,
        "initial_guess": np.array([10.39, 1.212e5, 7.991261108e8, 0.226584, 1.53e-9]),
    },
}


def use_dataset(epoch: str):
    """Populate global search bounds for a given epoch ('2018' or '2023')."""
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


# Default to 2023 parameters unless overridden via CLI
use_dataset("2018")

def load_events(path):
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask = (energies > 200.0) & (energies < 12000.0)
            # mask = ((energies > 200.0) & (energies < 12000.0)) | ((energies > 12000.0))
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


def leahy_power(times, freq):
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def apply_fdot(times, freq, fdot):
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def objective(params, times):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = leahy_power(t_corr, freq)
    return -power  # PSO minimizes


def bounded_objective(params, times):
    """Evaluate objective while enforcing bounds."""
    clipped = project_bounds(params.copy())
    return objective(clipped, times)


def project_bounds(position):
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def run_pso():
    times = load_events(EVT_PATH)

    # Initialize swarm
    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(A1_MIN, A1_MAX, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(PB_MIN, PB_MAX, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(FREQ_MIN, FREQ_MAX, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(FDOT_MIN, FDOT_MAX, SWARM_SIZE)
    positions[0] = project_bounds(INITIAL_GUESS.copy())
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    LOGGER.info("Init best: a1=%.2f s, P_orb=%.1f s, Tasc=%.1f, freq=%.6f, Leahy=%.2f",
                gbest_pos[0], gbest_pos[1], gbest_pos[2], gbest_pos[3], -gbest_val)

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
            val = objective(positions[i], times)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
        if (iteration + 1) % 10 == 0:
            LOGGER.info(
                "Iter %03d: best Leahy=%.2f (a1=%.2f s, P=%.1f s, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
                iteration + 1, -gbest_val, gbest_pos[0], gbest_pos[1],
                gbest_pos[2], gbest_pos[3], gbest_pos[4],
            )

    best_power = -gbest_val
    LOGGER.info(
        "PSO finished: Leahy=%.2f, a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f, freq=%.6f Hz, fdot=%.2e",
        best_power, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )
    LOGGER.info("p_local ≈ %.3e", np.exp(-0.5 * best_power))
    sigma = estimate_uncertainties(times, gbest_pos)
    for name, val, err in zip(PARAM_NAMES, gbest_pos, sigma):
        if np.isfinite(err) and err > 0:
            LOGGER.info(
                "%s = %.6g ± %.3g (1σ) | ± %.3g (2σ) | ± %.3g (3σ)",
                name,
                val,
                err,
                2 * err,
                3 * err,
            )
        else:
            LOGGER.warning("Could not estimate uncertainty for %s", name)
    return times, gbest_pos, best_power


def estimate_uncertainties(times, best_pos):
    """Approximate 1σ uncertainties via finite-difference Hessian."""
    npar = len(best_pos)
    hessian = np.zeros((npar, npar), dtype=float)
    base = bounded_objective(best_pos, times)
    for i in range(npar):
        hi = FD_STEPS[i]
        if hi == 0:
            continue
        ei = np.zeros(npar)
        ei[i] = 1.0
        f_plus = bounded_objective(best_pos + hi * ei, times)
        f_minus = bounded_objective(best_pos - hi * ei, times)
        hessian[i, i] = (f_plus - 2 * base + f_minus) / (hi * hi)
        for j in range(i + 1, npar):
            hj = FD_STEPS[j]
            if hj == 0:
                continue
            ej = np.zeros(npar)
            ej[j] = 1.0
            f_pp = bounded_objective(best_pos + hi * ei + hj * ej, times)
            f_pm = bounded_objective(best_pos + hi * ei - hj * ej, times)
            f_mp = bounded_objective(best_pos - hi * ei + hj * ej, times)
            f_mm = bounded_objective(best_pos - hi * ei - hj * ej, times)
            hessian_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian_ij
            hessian[j, i] = hessian_ij
    # Guard against singular Hessian
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian, rcond=1e-8)
    diag = np.clip(np.diag(cov), 0.0, None)
    sigma = np.sqrt(diag)
    return sigma


def plot_local_heatmap(times, center, span_a1=3.0, span_pb=6.0e3, n_a1=60, n_pb=60):
    a1_vals = np.linspace(center[0] - span_a1, center[0] + span_a1, n_a1)
    pb_vals = np.linspace(center[1] - span_pb, center[1] + span_pb, n_pb)
    heat = np.zeros((n_a1, n_pb))

    for i, a1 in enumerate(a1_vals):
        for j, pb in enumerate(pb_vals):
            t_corr = correct_times_circular(times, a1, pb, center[2])
            t_corr = apply_fdot(t_corr, center[3], center[4])
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            heat[i, j] = leahy_power(t_corr, center[3])

    extent = [pb_vals[0] / 1e3, pb_vals[-1] / 1e3, a1_vals[0], a1_vals[-1]]
    plt.figure(figsize=(7, 5))
    im = plt.imshow(heat, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title("Local Leahy heatmap near PSO best")
    plt.tight_layout()
    plt.savefig("pso_local_heatmap.png", dpi=250)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PSO pulsation search over orbit/spin parameters (2018 or 2023)."
    )
    parser.add_argument(
        "--epoch",
        choices=sorted(DATASETS.keys()),
        default="2023",
        help="Which dataset to use (selects event file, Tasc window, initial guess).",
    )
    args = parser.parse_args()

    use_dataset(args.epoch)
    times, best_pos, best_power = run_pso()
    plot_local_heatmap(times, best_pos)
