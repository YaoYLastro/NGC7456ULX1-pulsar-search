#!/usr/bin/env python3
"""Make a real-data banana plot from a PSO dump.

The PSO dump supplies the best real-data solution.  This script fixes the
nuisance parameters (Tasc, frequency, fdot) at that solution and evaluates the
H-test on a regular (P_orb, a1) grid around it.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import orbit_pso_htest as oph


def h_at(times: np.ndarray, a1: float, pb: float, tasc: float, freq: float, fdot: float, max_harm: int) -> float:
    t_corr = oph.correct_times_circular(times, a1, pb, tasc)
    t_corr = oph.apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    h_value, _ = oph.h_test_power(t_corr, freq, max_harm)
    return float(h_value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot real-data H-test banana map from PSO dump.")
    parser.add_argument("pkl", type=Path, help="PSO pickle dump from real data")
    parser.add_argument("--epoch", choices=("2018", "2023"), default="2023")
    parser.add_argument("--emin", type=float, default=500.0)
    parser.add_argument("--emax", type=float, default=12000.0)
    parser.add_argument("--maxharm", type=int, default=5)
    parser.add_argument("--span-a1", type=float, default=0.8, help="Half-width in a1 [s]")
    parser.add_argument("--span-pb", type=float, default=900.0, help="Half-width in P_orb [s]")
    parser.add_argument("--n-a1", type=int, default=161)
    parser.add_argument("--n-pb", type=int, default=181)
    parser.add_argument("--out", type=Path, default=Path("real_pso_banana.pdf"))
    parser.add_argument("--out-npz", type=Path, default=Path("real_pso_banana_grid.npz"))
    args = parser.parse_args()

    with args.pkl.open("rb") as f:
        dump = pickle.load(f)
    best = np.asarray(dump["best_result"]["position"], dtype=float)
    best_h = float(dump["best_result"]["h_value"])
    a1_best, pb_best, tasc_best, freq_best, fdot_best = best

    oph.use_dataset(args.epoch)
    times = oph.load_events(oph.EVT_PATH, emin=args.emin, emax=args.emax)

    a1_axis = np.linspace(a1_best - args.span_a1, a1_best + args.span_a1, args.n_a1)
    pb_axis = np.linspace(pb_best - args.span_pb, pb_best + args.span_pb, args.n_pb)
    h_map = np.empty((args.n_a1, args.n_pb), dtype=float)

    for i, a1 in enumerate(a1_axis):
        for j, pb in enumerate(pb_axis):
            h_map[i, j] = h_at(times, float(a1), float(pb), tasc_best, freq_best, fdot_best, args.maxharm)

    np.savez(
        args.out_npz,
        pb_axis=pb_axis,
        a1_axis=a1_axis,
        h_map=h_map,
        best_position=best,
        best_h=best_h,
        epoch=args.epoch,
        emin=args.emin,
        emax=args.emax,
        maxharm=args.maxharm,
    )

    hmax_grid = float(np.nanmax(h_map))
    imax = np.unravel_index(np.nanargmax(h_map), h_map.shape)
    pb_grid, a1_grid = np.meshgrid(pb_axis / 1e3, a1_axis)

    # Two-parameter Wilks-style levels: H = Hmax - chi2_2d / 2.
    contour_levels = [
        hmax_grid - 0.5 * 11.83,
        hmax_grid - 0.5 * 5.99,
        hmax_grid - 0.5 * 2.30,
    ]
    contour_levels = [x for x in sorted(contour_levels) if x > np.nanmin(h_map)]

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    image = ax.imshow(
        h_map,
        origin="lower",
        aspect="auto",
        extent=[pb_axis[0] / 1e3, pb_axis[-1] / 1e3, a1_axis[0], a1_axis[-1]],
        cmap="viridis",
        interpolation="nearest",
    )
    if contour_levels:
        cs = ax.contour(pb_grid, a1_grid, h_map, levels=contour_levels, colors="white", linewidths=1.2)
        ax.clabel(cs, fmt={contour_levels[0]: "3σ", contour_levels[1]: "2σ", contour_levels[2]: "1σ"}, fontsize=8)

    ax.scatter([pb_best / 1e3], [a1_best], marker="+", s=180, c="red", linewidths=2.0, label="PSO best")
    ax.scatter([pb_axis[imax[1]] / 1e3], [a1_axis[imax[0]]], marker="x", s=90, c="cyan", linewidths=2.0, label="Grid max")
    ax.set_xlabel(r"Orbital period $P_{\rm orb}$ (ks)")
    ax.set_ylabel(r"$a_1\sin i$ timing amplitude (s)")
    ax.set_title("NGC 7456 ULX-1 real-data H-test banana plot")
    ax.legend(loc="lower right", fontsize=8)
    fig.colorbar(image, ax=ax, label=r"$H$")
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")

    print(f"Saved {args.out}")
    print(f"Saved {args.out_npz}")
    print(f"PSO best H={best_h:.3f} at a1={a1_best:.4f} s, P={pb_best/1e3:.4f} ks")
    print(f"Grid max H={hmax_grid:.3f} at a1={a1_axis[imax[0]]:.4f} s, P={pb_axis[imax[1]]/1e3:.4f} ks")


if __name__ == "__main__":
    main()
