#!/usr/bin/env python3
"""
Banana plot: H-test statistic on a (P_orb, a_1) grid for orbit demodulation.

For each grid point (projected light-travel semi-amplitude a_1 [s], orbital period P_orb [s]),
we maximize H over (Tasc, freq, fdot) with bounds consistent with orbit_pso_htest.DATASETS.

The vertical axis is the same timing delay amplitude used in correct_times_circular(); for a
circular orbit this corresponds to (a sin i)/c in seconds, i.e. "a_1 sin i" in light-travel units.

Contours (default): Wilks-style thresholds treating 2*(H_max - H) ~ chi^2 with 2 dof on this slice
(holding the maximization over nuisance parameters at each grid point — approximate but standard).

Optional --mc: draw uniform-in-GTI noise event lists and estimate the distribution of the *grid
maximum* H under the simple Poisson null (same N_events), for annotation.

Example:
  cd /home/yaoyl/WORK/my_paper/NGC7456ULX1
  python plot_banana_htest.py --epoch 2023 --emin 500 --out banana_h.pdf --workers 8
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orbit_pso_htest as oph

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("banana")

# --- defaults matching paper / production PSO solution (2023, PN 0.5--12 keV band) ---
DEFAULT_SEED_X0 = np.array(
    [84.29, 121_104.7, 799_126_168.3, 0.226585, 1.54e-9], dtype=np.float64
)


def draw_noise_uniform_gti(gti: np.ndarray, n_events: int, rng: np.random.Generator) -> np.ndarray:
    lengths = gti[:, 1] - gti[:, 0]
    weights = lengths / lengths.sum()
    gti_choices = rng.choice(len(gti), size=n_events, p=weights)
    u = rng.random(n_events)
    return np.sort(gti[gti_choices, 0] + u * lengths[gti_choices])


def load_times_and_gti(evt_path: Path, emin: float, emax: float) -> tuple[np.ndarray, np.ndarray]:
    from astropy.io import fits

    with fits.open(evt_path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            pi = np.asarray(events["PI"], dtype=np.float64)
            times = times[(pi >= emin) & (pi <= emax)]
        gti = (
            np.asarray(hdul["GTI"].data, dtype=np.float64)
            if "GTI" in hdul
            else np.array([[times.min(), times.max()]], dtype=np.float64)
        )
    mask = np.zeros(times.shape[0], dtype=bool)
    for t0, t1 in gti:
        mask |= (times >= t0) & (times <= t1)
    return np.sort(times[mask]), gti


def h_at(times: np.ndarray, a1: float, pb: float, tasc: float, freq: float, fdot: float, max_harm: int) -> float:
    t_corr = oph.correct_times_circular(times, a1, pb, tasc)
    t_corr = oph.apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - float(t_corr.min()))
    h_val, _ = oph.h_test_power(t_corr, freq, max_harm)
    return float(h_val)


def max_h_inner(
    times: np.ndarray,
    a1: float,
    pb: float,
    max_harm: int,
    x0_center: np.ndarray,
    rng: np.random.Generator,
    n_starts: int = 5,
) -> tuple[float, np.ndarray]:
    """Maximize H over (tasc, freq, fdot) for fixed (a1, pb).

    Uses a coarse grid on frequency and a few fdot values (holding an initial Tasc)
    so that when (a_1, P_orb) move away from the global PSO solution we still pick up
    the correct ridge in nu—pure random L-BFGS starts often stick to weak local maxima.
    """
    bounds = [
        (float(oph.TASC_MIN), float(oph.TASC_MAX)),
        (float(oph.FREQ_MIN), float(oph.FREQ_MAX)),
        (float(oph.FDOT_MIN), float(oph.FDOT_MAX)),
    ]

    def neg_h(vec: np.ndarray) -> float:
        return -h_at(times, a1, pb, float(vec[0]), float(vec[1]), float(vec[2]), max_harm)

    tasc0 = float(x0_center[2])
    f0 = float(x0_center[3])
    fd0 = float(x0_center[4])

    best_h = -np.inf
    best_x = np.array([tasc0, f0, fd0], dtype=np.float64)

    freqs = np.linspace(oph.FREQ_MIN, oph.FREQ_MAX, 33)
    fd_candidates = sorted(
        {float(oph.FDOT_MIN), fd0, 0.5 * (oph.FDOT_MIN + oph.FDOT_MAX), float(oph.FDOT_MAX)}
    )
    fd_candidates = [fd for fd in fd_candidates if oph.FDOT_MIN <= fd <= oph.FDOT_MAX]

    for fd in fd_candidates:
        for f in freqs:
            h = h_at(times, a1, pb, tasc0, float(f), float(fd), max_harm)
            if h > best_h:
                best_h = h
                best_x = np.array([tasc0, float(f), float(fd)], dtype=np.float64)

    # Light Tasc jitter around the reference epoch at the best (f, fdot) so far
    for dt in np.linspace(-3e5, 3e5, 7):
        tasc = float(np.clip(tasc0 + dt, oph.TASC_MIN, oph.TASC_MAX))
        h = h_at(times, a1, pb, tasc, best_x[1], best_x[2], max_harm)
        if h > best_h:
            best_h = h
            best_x = np.array([tasc, best_x[1], best_x[2]], dtype=np.float64)

    starts: list[np.ndarray] = [best_x.copy(), np.asarray(x0_center[2:5], dtype=np.float64)]
    for _ in range(max(0, n_starts - 2)):
        starts.append(
            np.array(
                [
                    rng.uniform(oph.TASC_MIN, oph.TASC_MAX),
                    rng.uniform(oph.FREQ_MIN, oph.FREQ_MAX),
                    rng.uniform(oph.FDOT_MIN, oph.FDOT_MAX),
                ],
                dtype=np.float64,
            )
        )

    for x0 in starts:
        x0c = np.clip(
            np.asarray(x0, dtype=np.float64),
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )
        try:
            res = minimize(
                neg_h,
                x0c,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 160, "ftol": 1e-12},
            )
            val = float(-res.fun)
            if np.isfinite(val) and val > best_h:
                best_h = val
                best_x = np.asarray(res.x, dtype=np.float64)
        except Exception:
            continue

    return best_h, best_x


_TIMES: np.ndarray | None = None
_MAX_HARM: int = 5
_X0_CENTER: np.ndarray | None = None
_SEED_BASE: int = 0


def _worker_init(times_arr: np.ndarray, max_harm: int, x0_center: np.ndarray, seed_base: int) -> None:
    global _TIMES, _MAX_HARM, _X0_CENTER, _SEED_BASE
    _TIMES = times_arr
    _MAX_HARM = max_harm
    _X0_CENTER = x0_center.copy()
    _SEED_BASE = seed_base


def _worker_eval(payload: tuple[int, int, float, float]) -> tuple[int, int, float]:
    i, j, a1, pb = payload
    assert _TIMES is not None and _X0_CENTER is not None
    rng = np.random.default_rng(_SEED_BASE + i * 10_000 + j)
    h_best, _ = max_h_inner(_TIMES, a1, pb, _MAX_HARM, _X0_CENTER, rng, n_starts=5)
    return i, j, h_best


def build_h_map(
    times: np.ndarray,
    pb_axis: np.ndarray,
    a1_axis: np.ndarray,
    max_harm: int,
    x0_center: np.ndarray,
    workers: int,
    seed_base: int,
) -> np.ndarray:
    ni, nj = len(pb_axis), len(a1_axis)
    h_map = np.full((nj, ni), np.nan, dtype=np.float64)
    tasks: list[tuple[int, int, float, float]] = []
    for j, a1 in enumerate(a1_axis):
        for i, pb in enumerate(pb_axis):
            tasks.append((i, j, float(a1), float(pb)))

    if workers <= 1:
        for i, j, a1, pb in tasks:
            rng = np.random.default_rng(seed_base + i * 10_000 + j)
            h_best, _ = max_h_inner(times, a1, pb, max_harm, x0_center, rng, n_starts=5)
            h_map[j, i] = h_best
        return h_map

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(times, max_harm, x0_center, seed_base),
    ) as ex:
        futures = {ex.submit(_worker_eval, t): t for t in tasks}
        done = 0
        for fut in as_completed(futures):
            i, j, hb = fut.result()
            h_map[j, i] = hb
            done += 1
            if done % 200 == 0 or done == len(tasks):
                LOGGER.info("Grid progress %d / %d", done, len(tasks))
    return h_map


def mc_grid_maxima(
    gti: np.ndarray,
    n_events: int,
    pb_axis: np.ndarray,
    a1_axis: np.ndarray,
    max_harm: int,
    x0_center: np.ndarray,
    n_mc: int,
    mc_seed: int,
    workers_mc: int,
) -> np.ndarray:
    """For each noise realization, compute max H over the same (sparse) grid via sequential scan."""
    maxima = np.zeros(n_mc, dtype=np.float64)
    rng_mc = np.random.default_rng(mc_seed)
    for m in range(n_mc):
        noise_times = draw_noise_uniform_gti(gti, n_events, rng_mc)
        # Sequential to avoid nested ProcessPool; MC iterations modest (e.g. 30--100).
        hm = build_h_map(
            noise_times,
            pb_axis,
            a1_axis,
            max_harm,
            x0_center,
            workers=workers_mc,
            seed_base=mc_seed + 17 * (m + 1),
        )
        maxima[m] = np.nanmax(hm)
        LOGGER.info("MC draw %d/%d: grid max H = %.2f", m + 1, n_mc, maxima[m])
    return maxima


def main() -> None:
    ap = argparse.ArgumentParser(description="H-test banana plot (P_orb vs a_1)")
    ap.add_argument("--epoch", choices=("2023", "2018"), default="2023")
    ap.add_argument(
        "--evt",
        type=str,
        default="",
        help="Full path to PN evt; default DATASETS[epoch]['evt'] under script dir",
    )
    ap.add_argument("--emin", type=float, default=500.0, help="PI min (eV), default 500 = 0.5 keV")
    ap.add_argument("--emax", type=float, default=12000.0)
    ap.add_argument("--max-harm", type=int, default=5)
    ap.add_argument("--out", type=str, default="banana_h.pdf")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))

    ap.add_argument("--pb-min", type=float, default=None, help="P_orb min [s]")
    ap.add_argument("--pb-max", type=float, default=None)
    ap.add_argument("--n-pb", type=int, default=42)
    ap.add_argument("--a1-min", type=float, default=None)
    ap.add_argument("--a1-max", type=float, default=None)
    ap.add_argument("--n-a1", type=int, default=42)

    ap.add_argument("--mc", type=int, default=0, help="Optional MC draws (uniform GTI null); slow")
    ap.add_argument("--mc-seed", type=int, default=42)
    ap.add_argument("--workers-mc", type=int, default=None, help="Workers per MC grid (default=min(workers,4))")
    ap.add_argument(
        "--save-npz",
        type=str,
        default="",
        help="Save h_map + axes to this .npz path (relative to script dir if not absolute)",
    )
    ap.add_argument(
        "--load-npz",
        type=str,
        default="",
        help="Skip grid search; load h_map from this .npz (must contain pb_axis, a1_axis, h_map)",
    )

    args = ap.parse_args()

    oph.use_dataset(args.epoch)
    oph.EMIN = args.emin
    oph.EMAX = args.emax

    cfg = oph.DATASETS[args.epoch]
    evt_path = Path(args.evt) if args.evt else SCRIPT_DIR / cfg["evt"]
    if not evt_path.is_file():
        raise FileNotFoundError(f"Event file not found: {evt_path}")

    times, gti = load_times_and_gti(evt_path, args.emin, args.emax)
    LOGGER.info("Loaded %d photons from %s (PI %g--%g eV)", times.size, evt_path, args.emin, args.emax)

    x0 = DEFAULT_SEED_X0.copy()
    if args.epoch == "2018":
        x0 = np.array(
            [91.484, 140_591.0, 6.433069885e8, 0.222294, 2.34891e-9], dtype=np.float64
        )

    pb_c, a1_c = float(x0[1]), float(x0[0])
    pb_lo = args.pb_min if args.pb_min is not None else max(35_000.0, pb_c - 35_000.0)
    pb_hi = args.pb_max if args.pb_max is not None else min(500_000.0, pb_c + 35_000.0)
    # Grid extent is independent of oph.A1_MIN/MAX (those limits may be narrow for some PSO configs).
    a1_lo = args.a1_min if args.a1_min is not None else max(1.0, a1_c - 50.0)
    a1_hi = args.a1_max if args.a1_max is not None else min(200.0, a1_c + 50.0)

    pb_axis = np.linspace(pb_lo, pb_hi, args.n_pb)
    a1_axis = np.linspace(a1_lo, a1_hi, args.n_a1)

    LOGGER.info(
        "Grid P_orb: %.1f--%.1f ks (%d pts); a1: %.1f--%.1f s (%d pts)",
        pb_lo / 1e3,
        pb_hi / 1e3,
        args.n_pb,
        a1_lo,
        a1_hi,
        args.n_a1,
    )

    if args.load_npz:
        npz_path = Path(args.load_npz)
        if not npz_path.is_absolute():
            npz_path = SCRIPT_DIR / npz_path
        z = np.load(npz_path)
        pb_axis = np.asarray(z["pb_axis"], dtype=np.float64)
        a1_axis = np.asarray(z["a1_axis"], dtype=np.float64)
        h_map = np.asarray(z["h_map"], dtype=np.float64)
        LOGGER.info("Loaded grid from %s shape=%s", npz_path, h_map.shape)
    else:
        h_map = build_h_map(
            times,
            pb_axis,
            a1_axis,
            args.max_harm,
            x0,
            workers=args.workers,
            seed_base=12345,
        )
        if args.save_npz:
            npz_out = Path(args.save_npz)
            if not npz_out.is_absolute():
                npz_out = SCRIPT_DIR / npz_out
            np.savez(
                npz_out,
                pb_axis=pb_axis,
                a1_axis=a1_axis,
                h_map=h_map,
                epoch=args.epoch,
            )
            LOGGER.info("Wrote %s", npz_out)

    h_max = float(np.nanmax(h_map))
    ij = np.unravel_index(np.nanargmax(h_map), h_map.shape)
    LOGGER.info(
        "Data grid max H=%.2f at (a1=%.2f s, P_orb=%.2f ks); paper seed H reference point",
        h_max,
        a1_axis[ij[0]],
        pb_axis[ij[1]] / 1e3,
    )

    # Wilks-style contour levels: H = Hmax - chi2_k / 2 with k=2 dof on this slice (approximate)
    chi2_1sig, chi2_2sig, chi2_3sig = 2.30, 5.99, 11.83
    levels = sorted(
        [
            h_max - 0.5 * chi2_3sig,
            h_max - 0.5 * chi2_2sig,
            h_max - 0.5 * chi2_1sig,
        ]
    )
    h_min_map = float(np.nanmin(h_map))
    levels = [float(L) for L in levels if L > h_min_map + 0.05]

    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    im = ax.imshow(
        h_map,
        origin="lower",
        aspect="auto",
        extent=[pb_axis[0] / 1e3, pb_axis[-1] / 1e3, a1_axis[0], a1_axis[-1]],
        cmap="viridis",
        interpolation="nearest",
    )
    PB, A1 = np.meshgrid(pb_axis / 1e3, a1_axis)
    if levels:
        ls_cycle = ["-", "--", ":"]
        linestyles = [ls_cycle[k % len(ls_cycle)] for k in range(len(levels))]
        cs = ax.contour(
            PB,
            A1,
            h_map,
            levels=levels,
            colors="white",
            linewidths=1.2,
            linestyles=linestyles,
        )
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    else:
        LOGGER.warning("Skipping contours (no levels above map minimum).")

    ax.scatter([pb_c / 1e3], [a1_c], marker="+", s=160, c="red", linewidths=2.0, label="PSO seed (paper)")
    ax.scatter(
        [pb_axis[ij[1]] / 1e3],
        [a1_axis[ij[0]]],
        marker="x",
        s=100,
        c="cyan",
        linewidths=2.0,
        label="Grid max",
    )

    cb = fig.colorbar(im, ax=ax, label=r"$H$ (max over $T_{\rm asc},\nu,\dot\nu$)")
    ax.set_xlabel(r"Orbital period $P_{\rm orb}$ (ks)")
    ax.set_ylabel(r"$a_1\sin i$ timing amplitude (s)")
    ax.set_title(f"NGC 7456 ULX-1 ({args.epoch}) H-test banana plot ({times.size} photons)")

    leg_txt = (
        "Contours: Wilks approx.\n"
        r"$H_{\max}-\Delta$, $\Delta=\chi^2/2$"
        "\n"
        rf"($\chi^2$ = {chi2_1sig:.2f}, {chi2_2sig:.2f}, {chi2_3sig:.2f})"
    )
    ax.text(
        0.02,
        0.98,
        leg_txt,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    mc_txt_extra = ""
    workers_mc = args.workers_mc if args.workers_mc is not None else min(args.workers, 4)
    if args.mc > 0:
        LOGGER.info("Running %d MC noise draws (this may take a while)...", args.mc)
        maxima = mc_grid_maxima(
            gti,
            times.size,
            pb_axis,
            a1_axis,
            args.max_harm,
            x0,
            args.mc,
            args.mc_seed,
            workers_mc,
        )
        p50, p90, p99 = np.percentile(maxima, [50, 90, 99])
        mc_txt_extra = (
            f"\nMC uniform null ({args.mc} draws):\n"
            f"grid max H: med={p50:.1f}, 90%={p90:.1f}, 99%={p99:.1f}"
        )
        ax.text(
            0.98,
            0.02,
            mc_txt_extra.strip(),
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9),
        )

    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = SCRIPT_DIR / out_path
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    LOGGER.info("Saved %s", out_path)


if __name__ == "__main__":
    main()
