"""
Uniform grid search for H-test power over parameter space.

This script performs a uniform grid search in (a1, P_orb) space,
and for each grid point, optimizes over (Tasc, freq, fdot) to find
the best H-test power. Results are saved in a format compatible with
PSO results for combined visualization.

Strategy:
1. Create uniform grid in (a1, P_orb) space
2. For each grid point, search over (Tasc, freq, fdot) using local grid search
3. Parallelize computation across all grid points
4. Save results in format compatible with PSO results
"""

import argparse
import logging
import numpy as np
from astropy.io import fits
import pickle
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path
import sys

# Import functions from orbit_pso_htest
import orbit_pso_htest

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("grid_search_htest")


def evaluate_grid_point(args):
    """Evaluate H-test power for a single (a1, P_orb) grid point.
    
    For the given (a1, P_orb), searches over (Tasc, freq, fdot) space
    using a local grid to find the best H-test power.
    
    Parameters
    ----------
    args : tuple
        (grid_id, a1, p_orb, times, tasc_min, tasc_max, tasc_n,
         freq_min, freq_max, freq_n, fdot_min, fdot_max, fdot_n, max_harm)
        
    Returns
    -------
    result : dict
        Best result for this grid point
    """
    (grid_id, a1, p_orb, times, tasc_min, tasc_max, tasc_n,
     freq_min, freq_max, freq_n, fdot_min, fdot_max, fdot_n, max_harm) = args
    
    try:
        # Create local search grid for (Tasc, freq, fdot)
        tasc_grid = np.linspace(tasc_min, tasc_max, tasc_n)
        freq_grid = np.linspace(freq_min, freq_max, freq_n)
        fdot_grid = np.linspace(fdot_min, fdot_max, fdot_n)
        
        best_h = -np.inf
        best_params = None
        best_n = 1
        
        # Search over all combinations
        for tasc in tasc_grid:
            for freq in freq_grid:
                for fdot in fdot_grid:
                    # Apply corrections
                    t_corr = orbit_pso_htest.correct_times_circular(times, a1, p_orb, tasc)
                    t_corr = orbit_pso_htest.apply_fdot(t_corr, freq, fdot)
                    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
                    
                    # Compute H-test power
                    h_value, n_harm = orbit_pso_htest.h_test_power(t_corr, freq, max_harm)
                    
                    if h_value > best_h:
                        best_h = h_value
                        best_n = n_harm
                        best_params = np.array([a1, p_orb, tasc, freq, fdot])
        
        return {
            'grid_id': grid_id,
            'a1': float(a1),
            'p_orb': float(p_orb),
            'best_h': float(best_h),
            'best_n': int(best_n),
            'best_params': best_params.copy(),
            'success': True,
        }
    except Exception as e:
        logger = logging.getLogger(f"grid_search_htest.grid_{grid_id}")
        logger.error(f"Error in grid point {grid_id} (a1={a1:.2f}, P_orb={p_orb:.1f}): {e}")
        return {
            'grid_id': grid_id,
            'a1': float(a1),
            'p_orb': float(p_orb),
            'success': False,
            'error': str(e),
        }


def generate_grid(a1_range, p_orb_range, n_a1, n_p_orb):
    """Generate uniform grid in (a1, P_orb) space.
    
    Parameters
    ----------
    a1_range : tuple (min, max)
        a1 range [s]
    p_orb_range : tuple (min, max)
        P_orb range [s]
    n_a1 : int
        Number of grid points in a1 dimension
    n_p_orb : int
        Number of grid points in P_orb dimension
        
    Returns
    -------
    grid_points : list of tuples
        List of (a1, p_orb) tuples
    """
    a1_min, a1_max = a1_range
    p_orb_min, p_orb_max = p_orb_range
    
    a1_grid = np.linspace(a1_min, a1_max, n_a1)
    p_orb_grid = np.linspace(p_orb_min, p_orb_max, n_p_orb)
    
    grid_points = []
    for a1 in a1_grid:
        for p_orb in p_orb_grid:
            grid_points.append((a1, p_orb))
    
    LOGGER.info(f"Generated {len(grid_points)} grid points")
    LOGGER.info(f"  a1: {n_a1} points from {a1_min:.2f} to {a1_max:.2f} s")
    LOGGER.info(f"  P_orb: {n_p_orb} points from {p_orb_min/1e3:.1f} to {p_orb_max/1e3:.1f} ks")
    
    return grid_points


def save_grid_results(all_results, metadata, output_file):
    """Save grid search results to pickle file.
    
    Parameters
    ----------
    all_results : list
        List of result dictionaries from each grid point
    metadata : dict
        Metadata about the search
    output_file : str or Path
        Output filename
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Find best result
    successful = [r for r in all_results if r.get('success', False)]
    best_result = None
    if successful:
        best_result = max(successful, key=lambda x: x.get('best_h', -np.inf))
    
    # Format data similar to PSO results for compatibility
    # Create "particle_data" format: single entry with all grid points
    positions = []
    powers = []
    
    for result in successful:
        positions.append(result['best_params'])
        powers.append(result['best_h'])
    
    if len(positions) > 0:
        positions = np.array(positions)  # (N_grid, 5)
        powers = np.array(powers)  # (N_grid,)
        
        particle_data = [{
            'iteration': 0,
            'positions': positions,
            'powers': powers,
        }]
    else:
        particle_data = []
    
    data_dict = {
        'metadata': metadata,
        'grid_results': all_results,
        'particle_data': particle_data,  # Compatible with PSO format
        'summary': {
            'n_grid_points': len(all_results),
            'n_successful': len(successful),
            'n_failed': len(all_results) - len(successful),
            'best_h': best_result['best_h'] if best_result else 0,
            'best_grid_id': best_result['grid_id'] if best_result else None,
        }
    }
    
    with open(output_file, 'wb') as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    LOGGER.info(f"Saved grid search results to {output_file}")
    
    if best_result:
        LOGGER.info(f"Best result: H={best_result['best_h']:.2f} (n={best_result['best_n']}) "
                   f"at a1={best_result['a1']:.2f} s, P_orb={best_result['p_orb']/1e3:.1f} ks")


def main():
    parser = argparse.ArgumentParser(
        description="Uniform grid search for H-test power"
    )
    parser.add_argument(
        '--epoch',
        choices=sorted(orbit_pso_htest.DATASETS.keys()),
        default='2023',
        help='Dataset epoch'
    )
    parser.add_argument(
        '--a1-range',
        type=float,
        nargs=2,
        default=None,
        metavar=('MIN', 'MAX'),
        help='a1 search range [s] (default: use A1_MIN, A1_MAX from orbit_pso_htest)'
    )
    parser.add_argument(
        '--p-orb-range',
        type=float,
        nargs=2,
        default=None,
        metavar=('MIN', 'MAX'),
        help='P_orb search range [s] (default: use PB_MIN, PB_MAX from orbit_pso_htest)'
    )
    parser.add_argument(
        '--n-a1',
        type=int,
        default=50,
        help='Number of grid points in a1 dimension (default: 50)'
    )
    parser.add_argument(
        '--n-p-orb',
        type=int,
        default=50,
        help='Number of grid points in P_orb dimension (default: 50)'
    )
    parser.add_argument(
        '--tasc-n',
        type=int,
        default=5,
        help='Number of grid points for Tasc local search (default: 5)'
    )
    parser.add_argument(
        '--freq-n',
        type=int,
        default=5,
        help='Number of grid points for freq local search (default: 5)'
    )
    parser.add_argument(
        '--fdot-n',
        type=int,
        default=3,
        help='Number of grid points for fdot local search (default: 3)'
    )
    parser.add_argument(
        '--maxharm',
        type=int,
        default=5,
        help='Maximum harmonic number for H-test (default: 5)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of worker processes (default: auto-detect, max 80)'
    )
    parser.add_argument(
        '--emin',
        type=float,
        default=None,
        help=f'Minimum energy (default: {orbit_pso_htest.EMIN})'
    )
    parser.add_argument(
        '--emax',
        type=float,
        default=None,
        help=f'Maximum energy (default: {orbit_pso_htest.EMAX})'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output filename (default: auto-generated)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (default: current directory)'
    )
    args = parser.parse_args()
    
    # Setup dataset
    orbit_pso_htest.use_dataset(args.epoch)
    emin = args.emin if args.emin is not None else orbit_pso_htest.EMIN
    emax = args.emax if args.emax is not None else orbit_pso_htest.EMAX
    
    # Determine search ranges
    if args.a1_range is None:
        a1_range = (orbit_pso_htest.A1_MIN, orbit_pso_htest.A1_MAX)
    else:
        a1_range = tuple(args.a1_range)
    
    if args.p_orb_range is None:
        p_orb_range = (orbit_pso_htest.PB_MIN, orbit_pso_htest.PB_MAX)
    else:
        p_orb_range = tuple(args.p_orb_range)
    
    LOGGER.info(f"Loading events for {args.epoch} dataset (E={emin}-{emax})...")
    times = orbit_pso_htest.load_events(
        orbit_pso_htest.DATASETS[args.epoch]['evt'],
        emin=emin,
        emax=emax
    )
    LOGGER.info(f"Loaded {len(times)} events")
    
    # Get search parameters from dataset
    cfg = orbit_pso_htest.DATASETS[args.epoch]
    tasc_min = orbit_pso_htest.TASC_MIN
    tasc_max = orbit_pso_htest.TASC_MAX
    freq_min = orbit_pso_htest.FREQ_MIN
    freq_max = orbit_pso_htest.FREQ_MAX
    fdot_min = orbit_pso_htest.FDOT_MIN
    fdot_max = orbit_pso_htest.FDOT_MAX
    
    # Generate grid
    grid_points = generate_grid(
        a1_range=a1_range,
        p_orb_range=p_orb_range,
        n_a1=args.n_a1,
        n_p_orb=args.n_p_orb
    )
    
    # Determine number of workers
    if args.workers is None:
        n_workers = min(cpu_count(), 80)
    else:
        n_workers = min(args.workers, 80)
    
    LOGGER.info(f"Using {n_workers} worker processes")
    LOGGER.info(f"Local search grid: Tasc={args.tasc_n}, freq={args.freq_n}, fdot={args.fdot_n}")
    LOGGER.info(f"Total evaluations per grid point: {args.tasc_n * args.freq_n * args.fdot_n}")
    LOGGER.info(f"Total grid points: {len(grid_points)}")
    LOGGER.info(f"Total evaluations: {len(grid_points) * args.tasc_n * args.freq_n * args.fdot_n:,}")
    
    # Prepare tasks
    tasks = []
    for grid_id, (a1, p_orb) in enumerate(grid_points):
        tasks.append((
            grid_id, a1, p_orb, times,
            tasc_min, tasc_max, args.tasc_n,
            freq_min, freq_max, args.freq_n,
            fdot_min, fdot_max, args.fdot_n,
            args.maxharm
        ))
    
    # Prepare output
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path('.')
    
    if args.output:
        output_file = output_dir / args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"grid_htest_{args.epoch}_N{args.maxharm}_E{int(emin)}-{int(emax)}_{timestamp}.pkl"
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"Output file: {output_file.absolute()}")
    LOGGER.info("="*60)
    
    # Prepare metadata
    metadata = {
        'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
        'epoch': args.epoch,
        'max_harm': args.maxharm,
        'energy_range': {'emin': float(emin), 'emax': float(emax)},
        'grid_config': {
            'a1_range': list(a1_range),
            'p_orb_range': list(p_orb_range),
            'n_a1': args.n_a1,
            'n_p_orb': args.n_p_orb,
            'n_grid_points': len(grid_points),
        },
        'local_search_config': {
            'tasc_n': args.tasc_n,
            'freq_n': args.freq_n,
            'fdot_n': args.fdot_n,
            'tasc_range': [float(tasc_min), float(tasc_max)],
            'freq_range': [float(freq_min), float(freq_max)],
            'fdot_range': [float(fdot_min), float(fdot_max)],
        },
        'n_workers': n_workers,
    }
    
    LOGGER.info("Starting parallel grid search...")
    
    # Run parallel grid search
    all_results = []
    completed_count = 0
    
    with Pool(processes=n_workers) as pool:
        result_iter = pool.imap(evaluate_grid_point, tasks)
        
        for result in result_iter:
            all_results.append(result)
            completed_count += 1
            
            if result.get('success', False):
                if completed_count % 100 == 0 or completed_count == len(tasks):
                    LOGGER.info(f"[{completed_count}/{len(tasks)}] Grid point {result['grid_id']}: "
                              f"H={result['best_h']:.2f} (n={result['best_n']})")
            else:
                if completed_count % 100 == 0:
                    LOGGER.warning(f"[{completed_count}/{len(tasks)}] Grid point {result.get('grid_id', 'unknown')} failed")
    
    # Summary
    successful = [r for r in all_results if r.get('success', False)]
    failed = [r for r in all_results if not r.get('success', False)]
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info("Grid search completed:")
    LOGGER.info(f"  Successful: {len(successful)}/{len(all_results)}")
    LOGGER.info(f"  Failed: {len(failed)}/{len(all_results)}")
    
    if successful:
        best_result = max(successful, key=lambda x: x.get('best_h', -np.inf))
        LOGGER.info(f"  Best result: H={best_result['best_h']:.2f} (n={best_result['best_n']}) "
                   f"at a1={best_result['a1']:.2f} s, "
                   f"P_orb={best_result['p_orb']/1e3:.1f} ks")
    LOGGER.info("="*60)
    
    # Update metadata with final summary
    metadata['summary'] = {
        'n_grid_points': len(all_results),
        'n_successful': len(successful),
        'n_failed': len(failed),
    }
    
    # Save results
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info("Saving results...")
    save_grid_results(all_results, metadata, output_file)
    LOGGER.info("="*60)
    LOGGER.info("Done!")


if __name__ == "__main__":
    main()
