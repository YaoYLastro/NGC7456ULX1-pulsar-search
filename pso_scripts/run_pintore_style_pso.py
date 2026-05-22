#!/usr/bin/env python3
"""Pintore-style multi-region PSO with particle dumps.

Unlike profiled grid maps, this script does not impose a grid in
(a1, P_orb). For each region it randomly initializes particles within full
5D bounds and records the evaluated particle positions for projection plots.
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import orbit_pso_htest as oph


def parse_region(text: str):
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 5:
        raise argparse.ArgumentTypeError("region format: name,a1_min,a1_max,pb_min_ks,pb_max_ks")
    name, a1_lo, a1_hi, pb_lo, pb_hi = parts
    return name, float(a1_lo), float(a1_hi), float(pb_lo) * 1e3, float(pb_hi) * 1e3


def objective_raw(params, times, maxharm):
    a1, pb, tasc, freq, fdot = params
    t_corr = oph.correct_times_circular(times, a1, pb, tasc)
    t_corr = oph.apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - float(t_corr.min()))
    h, n = oph.h_test_power(t_corr, freq, maxharm)
    return float(h), int(n)


def project(pos, lo, hi):
    return np.minimum(np.maximum(pos, lo), hi)


def run_region(task):
    (
        ridx,
        name,
        bounds,
        times,
        maxharm,
        swarm,
        n_iter,
        record_every,
        seed,
        w,
        c1,
        c2,
    ) = task
    rng = np.random.default_rng(seed + ridx * 100003)
    lo = np.array([bounds[0], bounds[2], bounds[4], bounds[6], bounds[8]], dtype=float)
    hi = np.array([bounds[1], bounds[3], bounds[5], bounds[7], bounds[9]], dtype=float)

    pos = rng.uniform(lo, hi, size=(swarm, 5))
    vel = rng.normal(0.0, 0.05, size=(swarm, 5)) * (hi - lo)
    pbest_pos = pos.copy()
    pbest_h = np.full(swarm, -np.inf)
    gbest_pos = pos[0].copy()
    gbest_h = -np.inf
    gbest_n = 1
    records = []

    for it in range(1, n_iter + 1):
        powers = np.empty(swarm, dtype=float)
        harms = np.empty(swarm, dtype=int)
        for i in range(swarm):
            h, n = objective_raw(pos[i], times, maxharm)
            powers[i] = h
            harms[i] = n
            if h > pbest_h[i]:
                pbest_h[i] = h
                pbest_pos[i] = pos[i].copy()
            if h > gbest_h:
                gbest_h = h
                gbest_pos = pos[i].copy()
                gbest_n = n

        if it == 1 or it % record_every == 0 or it == n_iter:
            records.append(
                {
                    "region_idx": ridx,
                    "region_name": name,
                    "iteration": it,
                    "positions": pos.copy(),
                    "powers": powers.copy(),
                    "best_h": float(gbest_h),
                    "best_pos": gbest_pos.copy(),
                    "best_n": int(gbest_n),
                }
            )

        r1 = rng.random((swarm, 5))
        r2 = rng.random((swarm, 5))
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        pos = project(pos + vel, lo, hi)

    return {
        "region_idx": ridx,
        "region_name": name,
        "bounds": bounds,
        "best_h": float(gbest_h),
        "best_n": int(gbest_n),
        "best_pos": gbest_pos,
        "records": records,
    }


def save_outputs(out_prefix, meta, region_results):
    pkl = Path(f"{out_prefix}.pkl")
    with pkl.open("wb") as f:
        pickle.dump({"metadata": meta, "regions": region_results}, f, protocol=pickle.HIGHEST_PROTOCOL)
    # compact npz for plotting
    positions = []
    powers = []
    region_idx = []
    iteration = []
    for reg in region_results:
        for rec in reg["records"]:
            n = rec["powers"].size
            positions.append(rec["positions"])
            powers.append(rec["powers"])
            region_idx.append(np.full(n, rec["region_idx"], dtype=int))
            iteration.append(np.full(n, rec["iteration"], dtype=int))
    np.savez(
        f"{out_prefix}.npz",
        positions=np.vstack(positions),
        powers=np.concatenate(powers),
        region_idx=np.concatenate(region_idx),
        iteration=np.concatenate(iteration),
        region_names=np.array([r["region_name"] for r in region_results]),
        region_bounds=np.array([r["bounds"] for r in region_results], dtype=float),
        best_positions=np.vstack([r["best_pos"] for r in region_results]),
        best_h=np.array([r["best_h"] for r in region_results]),
        best_n=np.array([r["best_n"] for r in region_results]),
        metadata=np.array([meta], dtype=object),
    )
    return pkl, Path(f"{out_prefix}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", choices=("2018", "2023"), default="2023")
    ap.add_argument("--emin", type=float, default=500.0)
    ap.add_argument("--emax", type=float, default=12000.0)
    ap.add_argument("--maxharm", type=int, default=5)
    ap.add_argument("--region", action="append", type=parse_region, required=True)
    ap.add_argument("--swarm", type=int, default=40)
    ap.add_argument("--n-iter", type=int, default=2500)
    ap.add_argument("--record-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tasc-span", type=float, default=60000.0)
    ap.add_argument("--freq-span", type=float, default=1e-4)
    ap.add_argument("--fdot-span", type=float, default=3e-10)
    ap.add_argument("--seed", type=int, default=20260504)
    ap.add_argument("--out-prefix", default="pintore_style_pso_2023")
    args = ap.parse_args()

    oph.use_dataset(args.epoch)
    times = oph.load_events(oph.EVT_PATH, emin=args.emin, emax=args.emax)
    # Use known real-data solution as the center for nuisance ranges only.
    ref = np.array([84.15722303403614, 120924.59117282645, 799126258.5793755, 0.22658531535943283, 1.526515982633913e-9])
    tasks = []
    for ridx, (name, a1_lo, a1_hi, pb_lo, pb_hi) in enumerate(args.region):
        bounds = np.array(
            [
                a1_lo,
                a1_hi,
                pb_lo,
                pb_hi,
                ref[2] - args.tasc_span,
                ref[2] + args.tasc_span,
                ref[3] - args.freq_span,
                ref[3] + args.freq_span,
                max(0.0, ref[4] - args.fdot_span),
                ref[4] + args.fdot_span,
            ],
            dtype=float,
        )
        tasks.append((ridx, name, bounds, times, args.maxharm, args.swarm, args.n_iter, args.record_every, args.seed, 0.72984, 1.496172, 1.496172))

    meta = vars(args).copy()
    meta["started_at"] = time.time()
    with Pool(processes=args.workers) as pool:
        results = pool.map(run_region, tasks)
    meta["ended_at"] = time.time()
    pkl, npz = save_outputs(args.out_prefix, meta, results)
    print(f"saved {pkl}")
    print(f"saved {npz}")
    for reg in results:
        bp = reg["best_pos"]
        print(f"{reg['region_name']}: H={reg['best_h']:.2f} n={reg['best_n']} a1={bp[0]:.2f} P={bp[1]/1e3:.2f}ks f={bp[3]:.7f} fdot={bp[4]:.2e}")


if __name__ == "__main__":
    main()
