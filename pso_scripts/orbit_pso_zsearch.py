"""
PSO search using Z^2_n (z-search) power instead of Rayleigh/Leahy.

Features
--------
- Choose dataset (2018 or 2023) via --epoch.
- Choose harmonic number (n) via --nharm (e.g., 1,2,3,...).
- Search parameters: a1, P_orb, Tasc, freq, fdot.
- Reports best Z^2_n power and local p-value (exp(-0.5 * Z^2_n)).
"""

import argparse
import logging
import numpy as np
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("orbit_pso_z")

A1_MIN, A1_MAX = 10, 100  # s
PB_MIN, PB_MAX = 1.1e5, 1.3e5  # s

EVT_PATH = ""
TASC_MIN, TASC_MAX = 0.0, 0.0  # s
FREQ_MIN, FREQ_MAX = 0.0, 0.0  # Hz
FDOT_MIN, FDOT_MAX = 0.0, 0.0  # Hz/s

SWARM_SIZE = 100
N_ITER = 50000
W_INERTIA = 0.3
C1 = 1.4
C2 = 1.4

FD_STEPS = np.array([0.3, 800.0, 300.0, 3e-4, 5e-11], dtype=float)
PARAM_NAMES = ("a1 [s]", "P_orb [s]", "Tasc [s]", "freq [Hz]", "fdot [Hz/s]")


"""
2018
[09:37:43] INFO Iter 07750: Z^2_2=44.13 (a1=45.57 s, P=115.5 ks, Tasc=643070736.4, freq=0.222006, fdot=1.72e-09)

[02:46:03] INFO Iter 02050: H=49.07 (n=5, a1=48.87 s, P=216.0 ks, Tasc=643205133.1, freq=0.229150, fdot=-1.11e-10)

[09:31:21] INFO Iter 00950: H=46.39 (n=2, a1=112.50 s, P=139.0 ks, Tasc=643508765.4, freq=0.210245, fdot=5.48e-10)

[09:45:22] INFO Iter 49950: Z^2_2=50.28 (a1=112.61 s, P=139.0 ks, Tasc=643508746.1, freq=0.210246, fdot=5.47e-10)
[09:45:22] INFO Iter 50000: Z^2_2=50.28 (a1=112.61 s, P=139.0 ks, Tasc=643508746.1, freq=0.210246, fdot=5.47e-10)
[09:45:22] INFO PSO finished: Z^2_2=50.28, a1=112.606 s, P_orb=139.0 ks, Tasc=643508746.1, freq=0.210246 Hz, fdot=5.47e-10
[09:45:22] INFO p_local ≈ 1.209e-11
[09:45:22] INFO a1 [s] = 112.606 ± 0.135 (1σ) | ± 0.271 (2σ) | ± 0.406 (3σ)
[09:45:22] INFO P_orb [s] = 139008 ± 86.5 (1σ) | ± 173 (2σ) | ± 259 (3σ)
[09:45:22] INFO Tasc [s] = 6.43509e+08 ± 39.1 (1σ) | ± 78.1 (2σ) | ± 117 (3σ)
[09:45:22] INFO freq [Hz] = 0.210246 ± 3.12e-05 (1σ) | ± 6.25e-05 (2σ) | ± 9.37e-05 (3σ)
[09:45:22] INFO fdot [Hz/s] = 5.47389e-10 ± 1.46e-11 (1σ) | ± 2.93e-11 (2σ) | ± 4.39e-11 (3σ)

{'h_value': 47.8932779519585, 'best_n': 3, 'position': array([7.98694765e+01, 1.18708479e+05, 6.42939972e+08, 2.23260271e-01, 3.49182771e-09])}
[17:20:59] INFO Iter 12250: Z^2_3=55.16 (a1=79.79 s, P=118.5 ks, Tasc=642940101.8, freq=0.223265, fdot=3.65e-09)


2023
[09:51:04] INFO Iter 00800: Z^2_3=53.60 (a1=78.36 s, P=122.4 ks, Tasc=799124974.5, freq=0.226472, fdot=3.03e-10)


[17:05:52] INFO Iter 29680: best Leahy=64.73 (a1=84.29 s, P=121104.7 s, Tasc=799126168.3, freq=0.226585, fdot=1.54e-09)

0.2 - 12kev:
[10:03:27] INFO Iter 13700: Z^2_1=55.10 (a1=84.34 s, P=121.2 ks, Tasc=799126120.4, freq=0.226585, fdot=1.54e-09)

"""
DATASETS = {
    "2018": {
        # "evt": "0824450401/ODF/PN_S003_Imaging_4spec_rateLT06_src.evt",
        "evt": "0824450401/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 6.42939972e+08,
        "tasc_span": 5.0e5,
        "freq_min": 0.2,
        "freq_max": 0.3,
        "fdot_min": -2e-8,
        "fdot_max": 2e-8,
        # "initial_guess": np.array([32.33, 9.95e4, 6.430714269e8, 0.221866, 9.6e-6]),
        # "initial_guess": np.array([45.57, 1.155e5, 6.430707364e8, 0.222006, 1.72e-9]),
        # "initial_guess": np.array([55.87, 1.252e5, 6.430714964e8, 0.222048, 9.39e-10]),
        # "initial_guess": np.array([78.55, 1.229e5, 6.430714964e8, 0.226458, 1.3e-10]),
        # "initial_guess": np.array([52.23, 1.222e5, 6.430719033e8, 0.222006, 5.4e-10]),
        # "initial_guess": np.array([55.93, 2.177e5, 6.432067552e8, 0.229169, 1e-9]),
        # "initial_guess": np.array([91.4844, 1.40591e5, 6.433069885e8, 0.222294, 2.34891e-9]),
        # "initial_guess": np.array([103.66, 4.81e4, 6.430707364e8, 0.220974, -1.0e-9]),
        # "initial_guess": np.array([ 1.03662703e+02,  4.81479442e+04,  6.43528203e+08,  2.20974115e-01, 9.99693279e-10]),
        # "initial_guess": np.array([112.61, 1.39e5, 6.435087461e8, 0.210246, 5.47e-10]),
        # "initial_guess": np.array([ 6.99730955e+01, 1.01827382e+05, 6.42978376e+08, 0.225480194, -4.88054736e-09])
        # "initial_guess": np.array([2.40000000e+01, 1.22108893e+05, 6.43757424e+08, 2.26252778e-01, 7.41571626e-10])
        "initial_guess": np.array([7.98694765e+01, 1.18708479e+05, 6.42939972e+08, 2.23260271e-01, 3.49182771e-09]),
        # "initial_guess": np.array([86.72, 1.236e5, 6.430719033e8, 0.222006, 5.70e-10]),
    },
    "2023": {
        "evt": "0901330101/ODF/PN_S003_Imaging_4spec_src.evt",
        "tasc_center": 7.991261683e8,
        "tasc_span": 5.0e5,
        "freq_min": 0.22,
        "freq_max": 0.23,
        "fdot_min": -2e-8,
        "fdot_max": 2e-8,
        # "initial_guess": np.array([78.183, 1.227547e5, 7.991246727e8, 0.226453, 2.87e-11]),
        # "initial_guess": np.array([78.59, 1.229e5, 7.99124655e8, 0.226460, 1.76e-10]),
        # "initial_guess": np.array([78.55, 1.229e5, 7.991246495e8, 0.226458, 1.3e-10]),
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
    print(TASC_MIN, TASC_MAX, FREQ_MIN, FREQ_MAX, FDOT_MIN, FDOT_MAX, PB_MIN, PB_MAX, A1_MIN, A1_MAX)
    LOGGER.info(
        "Using %s dataset: evt=%s, Tasc=[%.1f, %.1f], freq=[%.3f, %.3f]",
        epoch, EVT_PATH, TASC_MIN, TASC_MAX, FREQ_MIN, FREQ_MAX,
    )


def load_events(path):
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask = (energies > 30.0) & (energies < 120000.0)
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


def project_bounds(position):
    position[0] = np.clip(position[0], A1_MIN, A1_MAX)
    position[1] = np.clip(position[1], PB_MIN, PB_MAX)
    position[2] = np.clip(position[2], TASC_MIN, TASC_MAX)
    position[3] = np.clip(position[3], FREQ_MIN, FREQ_MAX)
    position[4] = np.clip(position[4], FDOT_MIN, FDOT_MAX)
    return position


def objective(params, times, n_harm):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    power = z_n_power(t_corr, freq, n_harm)
    return -power  # PSO minimizes


def bounded_objective(params, times, n_harm):
    clipped = project_bounds(params.copy())
    return objective(clipped, times, n_harm)


def estimate_uncertainties(times, best_pos, n_harm):
    """Approximate σ via finite-difference Hessian on -Z^2_n."""
    npar = len(best_pos)
    hessian = np.zeros((npar, npar), dtype=float)
    base = bounded_objective(best_pos, times, n_harm)
    for i in range(npar):
        hi = FD_STEPS[i]
        if hi == 0:
            continue
        ei = np.zeros(npar)
        ei[i] = 1.0
        f_plus = bounded_objective(best_pos + hi * ei, times, n_harm)
        f_minus = bounded_objective(best_pos - hi * ei, times, n_harm)
        hessian[i, i] = (f_plus - 2 * base + f_minus) / (hi * hi)
        for j in range(i + 1, npar):
            hj = FD_STEPS[j]
            if hj == 0:
                continue
            ej = np.zeros(npar)
            ej[j] = 1.0
            f_pp = bounded_objective(best_pos + hi * ei + hj * ej, times, n_harm)
            f_pm = bounded_objective(best_pos + hi * ei - hj * ej, times, n_harm)
            f_mp = bounded_objective(best_pos - hi * ei + hj * ej, times, n_harm)
            f_mm = bounded_objective(best_pos - hi * ei - hj * ej, times, n_harm)
            hessian_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj)
            hessian[i, j] = hessian_ij
            hessian[j, i] = hessian_ij
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian, rcond=1e-8)
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return sigma


def run_pso(times, n_harm):
    positions = np.zeros((SWARM_SIZE, 5))
    positions[:, 0] = np.random.uniform(A1_MIN, A1_MAX, SWARM_SIZE)
    positions[:, 1] = np.random.uniform(PB_MIN, PB_MAX, SWARM_SIZE)
    positions[:, 2] = np.random.uniform(TASC_MIN, TASC_MAX, SWARM_SIZE)
    positions[:, 3] = np.random.uniform(FREQ_MIN, FREQ_MAX, SWARM_SIZE)
    positions[:, 4] = np.random.uniform(FDOT_MIN, FDOT_MAX, SWARM_SIZE)
    positions[0] = project_bounds(INITIAL_GUESS.copy())
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times, n_harm) for pos in positions])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    LOGGER.info(
        "Init best: Z^2_%d=%.2f (a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
        n_harm, -gbest_val, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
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
            val = objective(positions[i], times, n_harm)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
        if (iteration + 1) % 50 == 0:
            LOGGER.info(
                "Iter %05d: Z^2_%d=%.2f (a1=%.2f s, P=%.1f ks, Tasc=%.1f, freq=%.6f, fdot=%.2e)",
                iteration + 1, n_harm, -gbest_val, gbest_pos[0], gbest_pos[1] / 1e3,
                gbest_pos[2], gbest_pos[3], gbest_pos[4],
            )

    best_power = -gbest_val
    LOGGER.info(
        "PSO finished: Z^2_%d=%.2f, a1=%.3f s, P_orb=%.1f ks, Tasc=%.1f, freq=%.6f Hz, fdot=%.2e",
        n_harm, best_power, gbest_pos[0], gbest_pos[1] / 1e3, gbest_pos[2], gbest_pos[3], gbest_pos[4],
    )
    LOGGER.info("p_local ≈ %.3e", np.exp(-0.5 * best_power))
    sigma = estimate_uncertainties(times, gbest_pos, n_harm)
    for name, val, err in zip(PARAM_NAMES, gbest_pos, sigma):
        if np.isfinite(err) and err > 0:
            LOGGER.info(
                "%s = %.6g ± %.3g (1σ) | ± %.3g (2σ) | ± %.3g (3σ)",
                name, val, err, 2 * err, 3 * err,
            )
        else:
            LOGGER.warning("Could not estimate uncertainty for %s", name)
    return times, gbest_pos, best_power


def plot_local_heatmap(times, center, n_harm, span_a1=3.0, span_pb=6.0e3, n_a1=60, n_pb=60):
    a1_vals = np.linspace(center[0] - span_a1, center[0] + span_a1, n_a1)
    pb_vals = np.linspace(center[1] - span_pb, center[1] + span_pb, n_pb)
    heat = np.zeros((n_a1, n_pb))

    for i, a1 in enumerate(a1_vals):
        for j, pb in enumerate(pb_vals):
            t_corr = correct_times_circular(times, a1, pb, center[2])
            t_corr = apply_fdot(t_corr, center[3], center[4])
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            heat[i, j] = z_n_power(t_corr, center[3], n_harm)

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
    plt.colorbar(im, label=f"Z^2_{n_harm}")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title(f"Local Z^2_{n_harm} heatmap near PSO best")
    plt.tight_layout()
    plt.savefig(f"pso_local_heatmap_z{n_harm}.png", dpi=250)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="PSO pulsation search using Z^2_n power (z-search objective)."
    )
    parser.add_argument(
        "--epoch",
        choices=sorted(DATASETS.keys()),
        default="2023",
        help="Dataset to use (sets evt, Tasc window, initial guess).",
    )
    parser.add_argument(
        "--nharm",
        type=int,
        default=2,
        help="Harmonic number n for Z^2_n (e.g., 1,2,3...).",
    )
    args = parser.parse_args()

    use_dataset(args.epoch)
    times = load_events(EVT_PATH)
    times, best_pos, best_power = run_pso(times, args.nharm)
    plot_local_heatmap(times, best_pos, args.nharm)


if __name__ == "__main__":
    main()
