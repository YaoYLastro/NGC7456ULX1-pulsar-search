"""
Quick analysis + visualization for orbit_noise_sim.py outputs (.npz).

Usage examples
--------------
python analyze_fap_mc.py --npz fap_mc_2023_H_test.npz --outdir plots_fap_2023
python analyze_fap_mc.py --npz fap_mc_2023_H_test.npz --outdir plots_fap_2023 --show
# Paper tail plot (GEV) with 5000 points for quick preview:
python analyze_fap_mc.py --npz fap_mc_5k_gev.npz --outdir plots_noise_sims_paper --gev --gev-bootstrap 500 --paper-style --max-stats 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _as_scalar(x):
    try:
        return x.item()
    except Exception:
        return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, required=True, help="Input .npz from orbit_noise_sim.py")
    ap.add_argument("--outdir", type=Path, default=Path("fap_mc_plots"), help="Output directory for plots")
    ap.add_argument("--show", action="store_true", help="Show figures interactively (if available)")
    ap.add_argument("--gev", action="store_true", help="Fit a GEV to the simulated maxima and overlay a paper-ready tail plot.")
    ap.add_argument("--gev-bootstrap", type=int, default=0, help="Bootstrap replicates for GEV uncertainty band (0 disables).")
    ap.add_argument("--gev-alpha", type=float, default=0.05, help="Two-sided alpha for bootstrap band (0.05 -> 95% band).")
    ap.add_argument("--gev-grid", type=int, default=300, help="Number of x-grid points for GEV curve.")
    ap.add_argument("--paper-style", action="store_true", help="Use a more publication-like matplotlib style.")
    ap.add_argument("--empirical-style", choices=("line", "scatter", "both"), default="scatter", help="How to draw empirical tail in paper plot.")
    ap.add_argument("--empirical-max-points", type=int, default=5000, help="Max points to draw for empirical tail (0 = no limit; downsample if larger).")
    ap.add_argument("--max-stats", type=int, default=0, help="Use only first N simulated stats for quick plot test (0 = use all).")
    ap.add_argument(
        "--stat-obs-manual",
        type=float,
        default=None,
        help="Override or provide observed detection statistic if not stored in the .npz (e.g. 64.7).",
    )
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)

    # Find the simulated statistic array
    stats = None
    stats_key = None
    for k in ("stats", "stat_sims", "powers"):
        if k in d:
            stats_key = k
            stats = np.asarray(d[k], dtype=float)
            break
    if stats is None:
        raise SystemExit(f"Could not find stats array in {args.npz}. Keys={sorted(d.files)}")

    if args.max_stats > 0 and stats.size > args.max_stats:
        stats = np.asarray(stats.flat[: args.max_stats], dtype=float).copy()
        print(f"\n### Using first --max-stats={args.max_stats} for quick plot")

    stat_obs = float(_as_scalar(d["stat_obs"])) if "stat_obs" in d else None
    if args.stat_obs_manual is not None:
        stat_obs = float(args.stat_obs_manual)
    fap_emp = float(_as_scalar(d["fap_empirical"])) if "fap_empirical" in d else None

    meta_keys = [
        "mode",
        "null_model",
        "statistic",
        "nsim",
        "seed",
        "emin",
        "emax",
        "h_mmax",
        "nharm",
        "nharm_list",
        "rate_bin",
        "tref",
    ]
    meta = {k: _as_scalar(d[k]) for k in meta_keys if k in d}

    print("### File")
    print(args.npz)
    print("\n### Keys")
    print(sorted(d.files))
    print(f"\n### Using stats array: {stats_key} shape={stats.shape} dtype={stats.dtype}")
    print("\n### Meta")
    for k, v in meta.items():
        print(f"{k}: {v}")
    print("\n### Summary stats")
    print("min/mean/median/max:", float(stats.min()), float(stats.mean()), float(np.median(stats)), float(stats.max()))
    for q in (0.9, 0.99, 0.999):
        print(f"q{q}:", float(np.quantile(stats, q)))
    if stat_obs is not None:
        print("\n### Observed")
        print("stat_obs:", stat_obs)
    if fap_emp is not None:
        print("fap_empirical:", fap_emp)

    # Plotting
    import matplotlib

    matplotlib.use("Agg")  # safe default on servers
    import matplotlib.pyplot as plt

    if args.paper_style:
        # Conservative "journal-like" styling (no seaborn dependency).
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 10,
                "axes.labelsize": 11,
                "axes.titlesize": 11,
                "legend.fontsize": 9,
                "axes.grid": True,
                "grid.alpha": 0.25,
                "grid.linestyle": "--",
                "axes.linewidth": 1.0,
                "xtick.direction": "in",
                "ytick.direction": "in",
                "xtick.top": True,
                "ytick.right": True,
            }
        )

    args.outdir.mkdir(parents=True, exist_ok=True)

    # Optional: EVT tail model (GEV) for the maxima distribution
    gev_params = None  # (c, loc, scale)
    gev_surv = None
    gev_band = None  # (lo, hi) survival bands
    gev_fap_at_obs = None
    gev_fap_ci = None  # (lo, hi) for fap at stat_obs
    x_grid = None
    if args.gev:
        from scipy.stats import genextreme  # type: ignore

        c, loc, scale = genextreme.fit(stats)
        gev_params = (float(c), float(loc), float(scale))

        xmin = float(np.min(stats))
        xmax = float(np.max(stats))
        if stat_obs is not None:
            xmax = max(xmax, float(stat_obs))
        x_grid = np.linspace(xmin, xmax * 1.02, max(int(args.gev_grid), 50))
        gev_surv = 1.0 - np.clip(genextreme.cdf(x_grid, c, loc=loc, scale=scale), 0.0, 1.0)

        if stat_obs is not None:
            gev_fap_at_obs = float(1.0 - genextreme.cdf(float(stat_obs), c, loc=loc, scale=scale))

        b = int(args.gev_bootstrap)
        if b > 0:
            alpha = float(args.gev_alpha)
            alpha = min(max(alpha, 1e-6), 0.5)
            rngb = np.random.default_rng(1234567)
            nbs = int(stats.size)
            surv_curves = np.zeros((b, x_grid.size), dtype=float)
            faps_at_obs = np.zeros(b, dtype=float) if stat_obs is not None else None
            for i in range(b):
                samp = stats[rngb.integers(0, nbs, size=nbs)]
                cc, ll, ss = genextreme.fit(samp)
                surv_curves[i] = 1.0 - np.clip(genextreme.cdf(x_grid, cc, loc=ll, scale=ss), 0.0, 1.0)
                if stat_obs is not None and faps_at_obs is not None:
                    faps_at_obs[i] = float(1.0 - genextreme.cdf(float(stat_obs), cc, loc=ll, scale=ss))
            lo = np.quantile(surv_curves, alpha / 2.0, axis=0)
            hi = np.quantile(surv_curves, 1.0 - alpha / 2.0, axis=0)
            gev_band = (lo, hi)
            if stat_obs is not None and faps_at_obs is not None:
                gev_fap_ci = (
                    float(np.quantile(faps_at_obs, alpha / 2.0)),
                    float(np.quantile(faps_at_obs, 1.0 - alpha / 2.0)),
                )

    # 1) Histogram / PDF-ish
    plt.figure(figsize=(7, 4.5))
    plt.hist(stats, bins="auto", density=True, alpha=0.85, color="#4477AA")
    if stat_obs is not None:
        plt.axvline(stat_obs, color="#CC3311", lw=2, label=f"obs={stat_obs:.2f}")
        plt.legend(frameon=False)
    plt.xlabel("Detection statistic (max over search)")
    plt.ylabel("Density")
    plt.title("MC null distribution (histogram)")
    plt.tight_layout()
    plt.savefig(args.outdir / "hist_stats.png", dpi=200)
    plt.close()

    # 2) ECDF with observed and empirical tail prob
    xs = np.sort(stats)
    n = xs.size
    ecdf = np.arange(1, n + 1) / n
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, ecdf, color="#4477AA", lw=1.8)
    if stat_obs is not None:
        # Empirical tail probability (no +1 smoothing here; just visualization)
        tail = float(np.mean(stats >= stat_obs))
        plt.axvline(stat_obs, color="#CC3311", lw=2, label=f"obs={stat_obs:.2f}")
        plt.axhline(1.0 - tail, color="#CC3311", lw=1.5, ls="--", label=f"tail≈{tail:.3g}")
        plt.legend(frameon=False)
    plt.xlabel("Detection statistic")
    plt.ylabel("ECDF")
    plt.title("Empirical CDF under H0")
    plt.tight_layout()
    plt.savefig(args.outdir / "ecdf_stats.png", dpi=200)
    plt.close()

    # 3) Tail plot: -log10(Survival) vs stat (good for EVT intuition)
    surv = 1.0 - ecdf + 1.0 / n  # simple finite-sample smoothing
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, -np.log10(np.clip(surv, 1e-300, 1.0)), color="#4477AA", lw=1.8)
    if stat_obs is not None:
        tail = float(np.mean(stats >= stat_obs))
        plt.axvline(stat_obs, color="#CC3311", lw=2, label=f"obs={stat_obs:.2f}")
        plt.axhline(-np.log10(max(tail, 1e-300)), color="#CC3311", lw=1.5, ls="--", label=f"-log10(tail)≈{-np.log10(max(tail,1e-300)):.2f}")
        plt.legend(frameon=False)
    plt.xlabel("Detection statistic")
    plt.ylabel(r"$-\log_{10}(\hat P(S\geq s))$")
    plt.title("Empirical tail (survival) under H0")
    plt.tight_layout()
    plt.savefig(args.outdir / "tail_log10.png", dpi=200)
    plt.close()

    # 4) Paper-ready tail plot with GEV overlay (and optional bootstrap band)
    if args.gev and (gev_params is not None) and (x_grid is not None) and (gev_surv is not None):
        emp_surv = np.clip(1.0 - ecdf + 0.5 / n, 1e-300, 1.0)
        plt.figure(figsize=(7.0, 4.6))

        # Downsample empirical points for publication (0 = no limit, draw all)
        idx = np.arange(xs.size)
        max_pts = int(args.empirical_max_points)
        if max_pts > 0 and xs.size > max_pts:
            step = max(int(np.ceil(xs.size / max_pts)), 1)
            idx = idx[::step]
        xs_plot = xs[idx]
        emp_plot = -np.log10(emp_surv[idx])

        if args.empirical_style in ("scatter", "both"):
            plt.scatter(
                xs_plot,
                emp_plot,
                s=22,
                color="#4477AA",
                alpha=0.88,
                edgecolors="none",
                label="Empirical (MC)",
                zorder=2,
            )
        if args.empirical_style in ("line", "both"):
            plt.plot(xs_plot, emp_plot, color="#4477AA", lw=1.0, alpha=0.6, zorder=1)

        plt.plot(
            x_grid,
            -np.log10(np.clip(gev_surv, 1e-300, 1.0)),
            color="#228833",
            lw=2.2,
            label="GEV fit",
            zorder=3,
        )
        if gev_band is not None:
            lo, hi = gev_band
            plt.fill_between(
                x_grid,
                -np.log10(np.clip(hi, 1e-300, 1.0)),
                -np.log10(np.clip(lo, 1e-300, 1.0)),
                color="#228833",
                alpha=0.18,
                lw=0,
                label=f"GEV band ({int(round((1.0 - float(args.gev_alpha)) * 100))}%)",
            )

        if stat_obs is not None:
            plt.axvline(stat_obs, color="#CC3311", lw=2, label="Observed")

        plt.xlabel("Detection statistic (max over search)")
        plt.ylabel(r"$-\log_{10}(\hat P(S\geq s))$")
        plt.title("Tail probability under $H_0$: empirical MC + GEV (EVT)")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(args.outdir / "tail_gev_paper.png", dpi=300)
        plt.close()

    print(f"\nSaved plots to: {args.outdir}")

    if args.show:
        # If user requests show, re-render using default backend (best effort)
        try:
            matplotlib.use("TkAgg")  # may fail on headless
        except Exception:
            pass


if __name__ == "__main__":
    main()


