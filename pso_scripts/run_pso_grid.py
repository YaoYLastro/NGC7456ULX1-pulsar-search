#!/usr/bin/env python3
"""
For each (a1, P_orb) grid point, run PSO to optimize fdot and phase (with fixed freq).
This should give higher Power than coarse scan + L-BFGS-B.
"""
import argparse
from pathlib import Path
import numpy as np
import orbit_pso_htest as oph
from plot_leahy_banana import leahy_power_phase

def simple_pso_2d(times, tref, a1, pb, freq, n_particles=30, n_iter=50):
    """
    Simple 2D PSO optimizing only fdot and phase (fixed a1, pb, freq).
    Returns best (phase, fdot, power).
    """
    # Bounds: phi in [0,1], fdot in [0, 3e-9]
    phi_lo, phi_hi = 0.0, 1.0
    fdot_lo, fdot_hi = 0.0, 3e-9
    
    # Initialize particles
    particles_phi = np.random.uniform(phi_lo, phi_hi, n_particles)
    particles_fdot = np.random.uniform(fdot_lo, fdot_hi, n_particles)
    
    # Velocities
    v_phi = np.random.uniform(-0.1, 0.1, n_particles)
    v_fdot = np.random.uniform(-5e-11, 5e-11, n_particles)
    
    # Personal best
    best_phi = particles_phi.copy()
    best_fdot = particles_fdot.copy()
    best_power = np.array([leahy_power_phase(
        np.array([a1, pb, particles_phi[i], freq, particles_fdot[i]]), 
        times, tref) for i in range(n_particles)])
    
    # Global best
    gbest_idx = np.argmax(best_power)
    gbest_phi = best_phi[gbest_idx]
    gbest_fdot = best_fdot[gbest_idx]
    gbest_power = best_power[gbest_idx]
    
    # PSO parameters
    w = 0.7  # inertia
    c1 = 1.5  # cognitive
    c2 = 1.5  # social
    
    for iteration in range(n_iter):
        for i in range(n_particles):
            # Update velocity
            r1, r2 = np.random.rand(2)
            v_phi[i] = (w * v_phi[i] + 
                       c1 * r1 * (best_phi[i] - particles_phi[i]) +
                       c2 * r2 * (gbest_phi - particles_phi[i]))
            
            r1, r2 = np.random.rand(2)
            v_fdot[i] = (w * v_fdot[i] + 
                        c1 * r1 * (best_fdot[i] - particles_fdot[i]) +
                        c2 * r2 * (gbest_fdot - particles_fdot[i]))
            
            # Update position
            particles_phi[i] += v_phi[i]
            particles_fdot[i] += v_fdot[i]
            
            # Wrap phase to [0,1]
            particles_phi[i] = particles_phi[i] % 1.0
            
            # Clamp fdot
            particles_fdot[i] = np.clip(particles_fdot[i], fdot_lo, fdot_hi)
            
            # Evaluate
            power = leahy_power_phase(
                np.array([a1, pb, particles_phi[i], freq, particles_fdot[i]]),
                times, tref)
            
            # Update personal best
            if power > best_power[i]:
                best_power[i] = power
                best_phi[i] = particles_phi[i]
                best_fdot[i] = particles_fdot[i]
                
                # Update global best
                if power > gbest_power:
                    gbest_power = power
                    gbest_phi = particles_phi[i]
                    gbest_fdot = particles_fdot[i]
    
    return gbest_power


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=int, required=True)
    parser.add_argument("--a1-min", type=float, required=True)
    parser.add_argument("--a1-max", type=float, required=True)
    parser.add_argument("--pb-min-days", type=float, required=True)
    parser.add_argument("--pb-max-days", type=float, required=True)
    parser.add_argument("--n-a1", type=int, default=40)
    parser.add_argument("--n-pb", type=int, default=40)
    parser.add_argument("--particles", type=int, default=30)
    parser.add_argument("--n-iter", type=int, default=50)
    parser.add_argument("--outdir", type=Path, default=Path("leahy_pso_grid"))
    args = parser.parse_args()
    
    args.outdir.mkdir(exist_ok=True)
    out_file = args.outdir / f"region_{args.region}_pso.npz"
    
    if out_file.exists():
        print(f"{out_file} exists, skipping.")
        return
    
    # Convert days to seconds
    pb_min_s = args.pb_min_days * 86400.0
    pb_max_s = args.pb_max_days * 86400.0
    
    oph.use_dataset("2023")
    times = oph.load_events(oph.EVT_PATH, emin=500, emax=12000)
    tref = times[0]
    
    best_freq = 0.226575825
    
    a1_grid = np.linspace(args.a1_min, args.a1_max, args.n_a1)
    pb_grid_s = np.linspace(pb_min_s, pb_max_s, args.n_pb)
    pb_grid_days = np.linspace(args.pb_min_days, args.pb_max_days, args.n_pb)
    
    print(f"Region {args.region}: {args.n_a1}x{args.n_pb} grid")
    print(f"  PSO: {args.particles} particles, {args.n_iter} iterations per cell")
    print(f"  Total evaluations: {args.n_a1 * args.n_pb * args.particles * args.n_iter}")
    
    h_map = np.zeros((args.n_a1, args.n_pb))
    
    total_cells = args.n_a1 * args.n_pb
    for i, a1 in enumerate(a1_grid):
        for j, pb in enumerate(pb_grid_s):
            cell_num = i * args.n_pb + j
            if cell_num % 10 == 0:
                print(f"  Cell {cell_num}/{total_cells}: a1={a1:.2f}, pb={pb/86400:.3f}d...")
            
            # PSO optimization for this cell
            best_power = simple_pso_2d(times, tref, a1, pb, best_freq, 
                                       args.particles, args.n_iter)
            h_map[i, j] = best_power
    
    np.savez(out_file,
             region=args.region,
             a1=a1_grid,
             pb_days=pb_grid_days,
             h_map=h_map,
             pso_particles=args.particles,
             pso_iter=args.n_iter)
    
    print(f"\nSaved {out_file}")
    print(f"  Max H = {np.max(h_map):.2f}")
    print(f"  >50 pts = {(h_map > 50).sum()}")
    print(f"  >40 pts = {(h_map > 40).sum()}")


if __name__ == "__main__":
    main()
