#!/usr/bin/env python3
"""Long Pintore-style PSO run with periodic checkpoints.

This is intended for long background jobs. It randomly initializes particles
inside one 5D search region and periodically dumps the current swarm state and
recorded particle evaluations.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import orbit_pso_htest as oph


def objective_raw(params, times, maxharm):
    a1, pb, tasc, freq, fdot = params
    t_corr = oph.correct_times_circular(times, a1, pb, tasc)
    t_corr = oph.apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - float(t_corr.min()))
    return oph.h_test_power(t_corr, freq, maxharm)


def save_checkpoint(
    out: Path,
    args,
    iteration,
    bounds,
    pos,
    vel,
    pbest_pos,
    pbest_h,
    gbest_pos,
    gbest_h,
    gbest_n,
    record_iterations,
    record_positions,
    record_powers,
    record_regions,
):
    np.savez(
        out,
        args=np.array([vars(args)], dtype=object),
        iteration=int(iteration),
        bounds=bounds,
        positions=pos,
        velocities=vel,
        pbest_pos=pbest_pos,
        pbest_h=pbest_h,
        gbest_pos=gbest_pos,
        gbest_h=float(gbest_h),
        gbest_n=int(gbest_n),
        record_iterations=np.asarray(record_iterations, dtype=int),
        record_positions=np.asarray(record_positions, dtype=float),
        record_powers=np.asarray(record_powers, dtype=float),
        record_regions=np.asarray(record_regions),
        saved_at=time.time(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", choices=("2018", "2023"), default="2023")
    ap.add_argument("--emin", type=float, default=500.0)
    ap.add_argument("--emax", type=float, default=12000.0)
    ap.add_argument("--maxharm", type=int, default=5)
    ap.add_argument("--name", default="Center")
    ap.add_argument("--a1-min", type=float, default=78.0)
    ap.add_argument("--a1-max", type=float, default=90.0)
    ap.add_argument("--pb-min-ks", type=float, default=112.0)
    ap.add_argument("--pb-max-ks", type=float, default=130.0)
    ap.add_argument("--tasc-center", type=float, default=799126258.5793755)
    ap.add_argument("--tasc-span", type=float, default=60000.0)
    ap.add_argument("--freq-center", type=float, default=0.22658531535943283)
    ap.add_argument("--freq-span", type=float, default=1e-4)
    ap.add_argument("--fdot-center", type=float, default=1.526515982633913e-9)
    ap.add_argument("--fdot-span", type=float, default=3e-10)
    ap.add_argument("--swarm", type=int, default=200)
    ap.add_argument("--n-iter", type=int, default=20000)
    ap.add_argument("--record-every", type=int, default=100)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260504)
    ap.add_argument("--w", type=float, default=0.72984)
    ap.add_argument("--c1", type=float, default=1.496172)
    ap.add_argument("--c2", type=float, default=1.496172)
    ap.add_argument("--out", type=Path, default=Path("pintore_style_pso_long_center_checkpoint.npz"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    oph.use_dataset(args.epoch)
    times = oph.load_events(oph.EVT_PATH, emin=args.emin, emax=args.emax)

    lo = np.array(
        [
            args.a1_min,
            args.pb_min_ks * 1e3,
            args.tasc_center - args.tasc_span,
            args.freq_center - args.freq_span,
            max(0.0, args.fdot_center - args.fdot_span),
        ],
        dtype=float,
    )
    hi = np.array(
        [
            args.a1_max,
            args.pb_max_ks * 1e3,
            args.tasc_center + args.tasc_span,
            args.freq_center + args.freq_span,
            args.fdot_center + args.fdot_span,
        ],
        dtype=float,
    )
    bounds = np.vstack([lo, hi])

    rng = np.random.default_rng(args.seed)
    start_iter = 1
    record_iterations = []
    record_positions = []
    record_powers = []
    record_regions = []

    if args.resume and args.out.exists():
        ckpt = np.load(args.out, allow_pickle=True)
        pos = np.asarray(ckpt["positions"], dtype=float)
        vel = np.asarray(ckpt["velocities"], dtype=float)
        pbest_pos = np.asarray(ckpt["pbest_pos"], dtype=float)
        pbest_h = np.asarray(ckpt["pbest_h"], dtype=float)
        gbest_pos = np.asarray(ckpt["gbest_pos"], dtype=float)
        gbest_h = float(ckpt["gbest_h"])
        gbest_n = int(ckpt["gbest_n"])
        start_iter = int(ckpt["iteration"]) + 1
        record_iterations = list(np.asarray(ckpt["record_iterations"], dtype=int))
        record_positions = list(np.asarray(ckpt["record_positions"], dtype=float))
        record_powers = list(np.asarray(ckpt["record_powers"], dtype=float))
        record_regions = list(np.asarray(ckpt["record_regions"]))
        print(f"Resuming from iteration {start_iter}; current best H={gbest_h:.3f}", flush=True)
    else:
        pos = rng.uniform(lo, hi, size=(args.swarm, 5))
        vel = rng.normal(0.0, 0.05, size=(args.swarm, 5)) * (hi - lo)
        pbest_pos = pos.copy()
        pbest_h = np.full(args.swarm, -np.inf)
        gbest_pos = pos[0].copy()
        gbest_h = -np.inf
        gbest_n = 1

    for iteration in range(start_iter, args.n_iter + 1):
        powers = np.empty(args.swarm)
        ns = np.empty(args.swarm, dtype=int)
        for i in range(args.swarm):
            h, n = objective_raw(pos[i], times, args.maxharm)
            powers[i] = h
            ns[i] = n
            if h > pbest_h[i]:
                pbest_h[i] = h
                pbest_pos[i] = pos[i].copy()
            if h > gbest_h:
                gbest_h = h
                gbest_pos = pos[i].copy()
                gbest_n = int(n)

        if iteration == 1 or iteration % args.record_every == 0 or iteration == args.n_iter:
            record_iterations.append(iteration)
            record_positions.append(pos.copy())
            record_powers.append(powers.copy())
            record_regions.append(args.name)

        if iteration % 25 == 0 or iteration == 1:
            print(
                f"iter {iteration:06d}: H={gbest_h:.3f} n={gbest_n} "
                f"a1={gbest_pos[0]:.3f} P={gbest_pos[1]/1e3:.3f}ks "
                f"Tasc={gbest_pos[2]:.1f} f={gbest_pos[3]:.9f} fdot={gbest_pos[4]:.3e}",
                flush=True,
            )

        if iteration % args.checkpoint_every == 0 or iteration == args.n_iter:
            save_checkpoint(
                args.out,
                args,
                iteration,
                bounds,
                pos,
                vel,
                pbest_pos,
                pbest_h,
                gbest_pos,
                gbest_h,
                gbest_n,
                record_iterations,
                record_positions,
                record_powers,
                record_regions,
            )
            print(f"checkpoint saved to {args.out}", flush=True)

        r1 = rng.random((args.swarm, 5))
        r2 = rng.random((args.swarm, 5))
        vel = args.w * vel + args.c1 * r1 * (pbest_pos - pos) + args.c2 * r2 * (gbest_pos - pos)
        pos = np.minimum(np.maximum(pos + vel, lo), hi)

    print("finished", flush=True)


if __name__ == "__main__":
    main()
