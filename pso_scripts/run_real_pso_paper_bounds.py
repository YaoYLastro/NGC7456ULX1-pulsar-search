#!/usr/bin/env python3
"""Run the real-data H-test PSO with paper-style search bounds.

This wrapper keeps ``orbit_pso_htest.py`` unchanged, but overrides the global
search bounds before running the 2023 real event list. It writes the same
pickle/JSON dump format as ``orbit_pso_htest.py``.
"""

from __future__ import annotations

import argparse

import numpy as np

import orbit_pso_htest as oph


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-data PSO using paper search bounds.")
    parser.add_argument("--epoch", choices=("2018", "2023"), default="2023")
    parser.add_argument("--emin", type=float, default=500.0)
    parser.add_argument("--emax", type=float, default=12000.0)
    parser.add_argument("--maxharm", type=int, default=5)
    parser.add_argument("--swarm-size", type=int, default=500)
    parser.add_argument("--n-iter", type=int, default=3000)
    parser.add_argument("--a1-min", type=float, default=1.0)
    parser.add_argument("--a1-max", type=float, default=90.0)
    parser.add_argument("--pb-min", type=float, default=35_000.0)
    parser.add_argument("--pb-max", type=float, default=500_000.0)
    parser.add_argument("--fdot-min", type=float, default=0.0)
    parser.add_argument("--fdot-max", type=float, default=2e-8)
    parser.add_argument("--seed", type=int, default=20260503)
    parser.add_argument("--output-prefix", default="real_pso_paper_bounds")
    args = parser.parse_args()

    np.random.seed(args.seed)

    oph.SWARM_SIZE = args.swarm_size
    oph.N_ITER = args.n_iter
    oph.A1_MIN = args.a1_min
    oph.A1_MAX = args.a1_max
    oph.PB_MIN = args.pb_min
    oph.PB_MAX = args.pb_max
    oph.FDOT_MIN = args.fdot_min
    oph.FDOT_MAX = args.fdot_max

    oph.use_dataset(args.epoch)
    # use_dataset() sets FDOT bounds from DATASETS, so apply CLI overrides again.
    oph.FDOT_MIN = args.fdot_min
    oph.FDOT_MAX = args.fdot_max

    times = oph.load_events(oph.EVT_PATH, emin=args.emin, emax=args.emax)
    times, best_pos, best_power, best_n, particle_data, sigma = oph.run_pso(times, args.maxharm)
    oph.save_results(
        args.epoch,
        args.maxharm,
        best_pos,
        best_power,
        best_n,
        sigma,
        particle_data,
        args.emin,
        args.emax,
        output_prefix=args.output_prefix,
    )
    oph.plot_local_heatmap(times, best_pos, args.maxharm)


if __name__ == "__main__":
    main()
