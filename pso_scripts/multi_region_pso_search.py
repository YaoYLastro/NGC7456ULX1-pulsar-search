"""
Automated multi-region PSO search for H-test power.

Automatically generates multiple (a1-center, P_orb-center) regions and runs
full PSO search in each region using orbit_pso_htest.py.
Uses multiprocessing to parallelize across 80+ cores.
Each region: P_orb span ≤ 10ks, a1 span ≤ 10s for high precision.
"""

import argparse
import logging
import numpy as np
from astropy.io import fits
import pickle
from datetime import datetime
from multiprocessing import Pool, cpu_count, Manager
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from pathlib import Path
import threading

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    LOGGER.warning("matplotlib not available; heatmap plotting will be skipped")

# Import functions and classes from orbit_pso_htest
# We need to import the module and modify globals in each process
import orbit_pso_htest

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("multi_region_pso")


def run_pso_in_region(args):
    """Run PSO search in a specific region.
    
    Parameters
    ----------
    args : tuple
        (a1_center, p_orb_center, a1_span, p_orb_span, times, tasc, freq, fdot, 
         max_harm, epoch, emin, emax, region_id)
        
    Returns
    -------
    result : dict
        Results from PSO search including best position, power, and particle data
    """
    (a1_center, p_orb_center, a1_span, p_orb_span, times, tasc, freq, fdot,
     max_harm, epoch, emin, emax, region_id) = args
    
    try:
        # Set up logging for this process
        logger = logging.getLogger(f"multi_region_pso.region_{region_id}")
        
        # Set search bounds for this region
        a1_min = max(orbit_pso_htest.A1_MIN, a1_center - a1_span / 2)
        a1_max = min(orbit_pso_htest.A1_MAX, a1_center + a1_span / 2)
        p_orb_min = max(orbit_pso_htest.PB_MIN, p_orb_center - p_orb_span / 2)
        p_orb_max = min(orbit_pso_htest.PB_MAX, p_orb_center + p_orb_span / 2)
        
        # Temporarily override global bounds in the module
        old_a1_min, old_a1_max = orbit_pso_htest.A1_MIN, orbit_pso_htest.A1_MAX
        old_pb_min, old_pb_max = orbit_pso_htest.PB_MIN, orbit_pso_htest.PB_MAX
        orbit_pso_htest.A1_MIN, orbit_pso_htest.A1_MAX = a1_min, a1_max
        orbit_pso_htest.PB_MIN, orbit_pso_htest.PB_MAX = p_orb_min, p_orb_max
        
        # Set TASC, FREQ, FDOT bounds (use dataset defaults)
        orbit_pso_htest.use_dataset(epoch)
        old_tasc_min = orbit_pso_htest.TASC_MIN
        old_tasc_max = orbit_pso_htest.TASC_MAX
        old_freq_min = orbit_pso_htest.FREQ_MIN
        old_freq_max = orbit_pso_htest.FREQ_MAX
        old_fdot_min = orbit_pso_htest.FDOT_MIN
        old_fdot_max = orbit_pso_htest.FDOT_MAX
        
        # Create initial guess for this region
        initial_guess = np.array([a1_center, p_orb_center, tasc, freq, fdot])
        initial_guess = orbit_pso_htest.project_bounds(initial_guess.copy())
        
        # Temporarily override INITIAL_GUESS
        old_initial_guess = orbit_pso_htest.INITIAL_GUESS.copy()
        orbit_pso_htest.INITIAL_GUESS = initial_guess
        
        logger.info(f"Region {region_id}: a1=[{a1_min:.2f}, {a1_max:.2f}] s, "
                   f"P_orb=[{p_orb_min/1e3:.1f}, {p_orb_max/1e3:.1f}] ks")
        
        # Run PSO
        times_result, best_pos, best_power, best_n, particle_data, sigma = orbit_pso_htest.run_pso(
            times, max_harm
        )
        
        # Restore global bounds
        orbit_pso_htest.A1_MIN, orbit_pso_htest.A1_MAX = old_a1_min, old_a1_max
        orbit_pso_htest.PB_MIN, orbit_pso_htest.PB_MAX = old_pb_min, old_pb_max
        orbit_pso_htest.TASC_MIN, orbit_pso_htest.TASC_MAX = old_tasc_min, old_tasc_max
        orbit_pso_htest.FREQ_MIN, orbit_pso_htest.FREQ_MAX = old_freq_min, old_freq_max
        orbit_pso_htest.FDOT_MIN, orbit_pso_htest.FDOT_MAX = old_fdot_min, old_fdot_max
        orbit_pso_htest.INITIAL_GUESS = old_initial_guess
        
        logger.info(f"Region {region_id} completed: H={best_power:.2f} (n={best_n})")
        
        return {
            'region_id': region_id,
            'a1_center': float(a1_center),
            'p_orb_center': float(p_orb_center),
            'a1_span': float(a1_span),
            'p_orb_span': float(p_orb_span),
            'best_pos': best_pos.copy(),
            'best_power': float(best_power),
            'best_n': int(best_n),
            'sigma': sigma.copy(),
            'particle_data': particle_data,
            'success': True,
        }
    except Exception as e:
        logger = logging.getLogger(f"multi_region_pso.region_{region_id}")
        logger.error(f"Error in region {region_id} (a1={a1_center:.2f}, P_orb={p_orb_center:.1f}): {e}")
        import traceback
        traceback.print_exc()
        return {
            'region_id': region_id,
            'a1_center': float(a1_center),
            'p_orb_center': float(p_orb_center),
            'success': False,
            'error': str(e),
        }


def generate_search_regions(a1_range, p_orb_range, a1_span=10.0, p_orb_span=10000.0,
                           overlap=0.1):
    """Generate a grid of search regions.
    
    Parameters
    ----------
    a1_range : tuple (min, max)
        Overall a1 search range [s]
    p_orb_range : tuple (min, max)
        Overall P_orb search range [s]
    a1_span : float
        Span of each a1 region [s] (default 10s, max 10s)
    p_orb_span : float
        Span of each P_orb region [s] (default 10000s = 10ks, max 10ks)
    overlap : float
        Overlap fraction between regions (default 0.1 = 10%)
        
    Returns
    -------
    regions : list of tuples
        List of (a1_center, p_orb_center) tuples
    """
    a1_min, a1_max = a1_range
    p_orb_min, p_orb_max = p_orb_range
    
    # Ensure spans don't exceed limits
    a1_span = min(a1_span, 10.0)
    p_orb_span = min(p_orb_span, 10000.0)
    
    # Calculate step sizes with overlap
    a1_step = a1_span * (1 - overlap)
    p_orb_step = p_orb_span * (1 - overlap)
    
    # Generate centers
    a1_centers = np.arange(a1_min + a1_span/2, a1_max - a1_span/2 + a1_step, a1_step)
    p_orb_centers = np.arange(p_orb_min + p_orb_span/2, p_orb_max - p_orb_span/2 + p_orb_step, p_orb_step)
    
    # Create all combinations
    regions = []
    for a1_c in a1_centers:
        for p_orb_c in p_orb_centers:
            regions.append((a1_c, p_orb_c))
    
    LOGGER.info(f"Generated {len(regions)} search regions")
    LOGGER.info(f"  a1: {len(a1_centers)} centers from {a1_centers[0]:.2f} to {a1_centers[-1]:.2f} s")
    LOGGER.info(f"  P_orb: {len(p_orb_centers)} centers from {p_orb_centers[0]/1e3:.1f} to {p_orb_centers[-1]/1e3:.1f} ks")
    
    return regions


def save_single_region(result, base_name, output_dir, metadata):
    """Save a single region result immediately.
    
    Parameters
    ----------
    result : dict
        Result from a single region
    base_name : str
        Base filename (without extension)
    output_dir : Path
        Output directory
    metadata : dict
        Metadata dictionary
    """
    if not result.get('success', False):
        LOGGER.warning(f"  ✗ Region {result.get('region_id', 'unknown')} not saved (failed)")
        return
    
    try:
        region_id = result['region_id']
        individual_file = output_dir / f"{base_name}_region{region_id:03d}.pkl"
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        region_data = {
            'metadata': {
                'timestamp': metadata['timestamp'],
                'epoch': metadata['epoch'],
                'max_harm': metadata['max_harm'],
                'energy_range': metadata['energy_range'],
                'region_id': region_id,
                'a1_center': result['a1_center'],
                'p_orb_center': result['p_orb_center'],
                'a1_span': result['a1_span'],
                'p_orb_span': result['p_orb_span'],
                'pso_params': metadata['pso_params'],
            },
            'best_result': {
                'h_value': result['best_power'],
                'best_n': result['best_n'],
                'position': result['best_pos'],
            },
            'uncertainties': result['sigma'],
            'particle_data': result['particle_data'],
        }
        
        LOGGER.info(f"  [SAVE] Region {region_id}: Writing to {individual_file}...")
        with open(individual_file, 'wb') as f:
            pickle.dump(region_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Verify file was written
        if not individual_file.exists():
            raise IOError(f"File {individual_file} was not created!")
        
        file_size = individual_file.stat().st_size / (1024 * 1024)  # MB
        LOGGER.info(f"  [SAVE] ✓ Region {region_id} saved: {individual_file.name} ({file_size:.2f} MB)")
    except Exception as e:
        LOGGER.error(f"  [SAVE] ✗ Failed to save region {result.get('region_id', 'unknown')}: {e}")
        import traceback
        LOGGER.error(traceback.format_exc())


def save_all_results(all_results, metadata, output_file, save_individual=False, output_dir=None):
    """Save all PSO search results to pickle file.
    
    Parameters
    ----------
    all_results : list
        List of result dictionaries from each region
    metadata : dict
        Metadata about the search
    output_file : str
        Output filename (will be placed in output_dir if specified)
    save_individual : bool
        If True, also save individual region results separately
    output_dir : str or Path, optional
        Directory to save results (will be created if doesn't exist)
    """
    # Create output directory if specified
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / Path(output_file).name
        LOGGER.info(f"Results will be saved to directory: {output_dir}")
    else:
        output_file = Path(output_file)
    
    # Find best result
    successful = [r for r in all_results if r.get('success', False)]
    best_result = None
    if successful:
        best_result = max(successful, key=lambda x: x.get('best_power', 0))
    
    data_dict = {
        'metadata': metadata,
        'results': all_results,
        'summary': {
            'n_regions': len(all_results),
            'n_successful': len(successful),
            'n_failed': len(all_results) - len(successful),
            'best_power': best_result['best_power'] if best_result else 0,
            'best_region_id': best_result['region_id'] if best_result else None,
        }
    }
    
    # Save combined results
    with open(output_file, 'wb') as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    LOGGER.info(f"Saved all results to {output_file}")
    
    # Optionally save individual region results (similar to orbit_pso_htest.py)
    if save_individual:
        base_name = output_file.stem  # filename without extension
        if output_dir is not None:
            base_path = output_dir / base_name
        else:
            base_path = output_file.parent / base_name
        
        for result in successful:
            region_id = result['region_id']
            individual_file = base_path.parent / f"{base_name}_region{region_id:03d}.pkl"
            
            # Format similar to orbit_pso_htest save_results
            region_data = {
                'metadata': {
                    'timestamp': metadata['timestamp'],
                    'epoch': metadata['epoch'],
                    'max_harm': metadata['max_harm'],
                    'energy_range': metadata['energy_range'],
                    'region_id': region_id,
                    'a1_center': result['a1_center'],
                    'p_orb_center': result['p_orb_center'],
                    'a1_span': result['a1_span'],
                    'p_orb_span': result['p_orb_span'],
                    'pso_params': metadata['pso_params'],
                },
                'best_result': {
                    'h_value': result['best_power'],
                    'best_n': result['best_n'],
                    'position': result['best_pos'],
                },
                'uncertainties': result['sigma'],
                'particle_data': result['particle_data'],
            }
            
            with open(individual_file, 'wb') as f:
                pickle.dump(region_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        LOGGER.info(f"Saved {len(successful)} individual region results to {base_path.parent}")


def plot_region_heatmap(result, output_file=None):
    """Plot heatmap for a single region using its particle data.
    
    Parameters
    ----------
    result : dict
        Result dictionary from a region (must have 'particle_data' and 'success'=True)
    output_file : str or Path, optional
        Output filename for the heatmap
    """
    if not HAS_MATPLOTLIB:
        return
    
    if not result.get('success', False) or 'particle_data' not in result:
        return
    
    # Collect all particle positions and powers from all recorded iterations
    all_positions = []
    all_powers = []
    
    for particle_data in result['particle_data']:
        positions = particle_data['positions']  # (SWARM_SIZE, 5)
        powers = particle_data['powers']  # (SWARM_SIZE,)
        all_positions.append(positions)
        all_powers.append(powers)
    
    if len(all_positions) == 0:
        return
    
    # Combine all particles
    all_positions = np.vstack(all_positions)  # (N_total, 5)
    all_powers = np.concatenate(all_powers)  # (N_total,)
    
    # Extract a1 and P_orb
    a1_vals = all_positions[:, 0]
    p_orb_vals = all_positions[:, 1]
    
    # Create 2D histogram
    n_bins = 100
    hist, xedges, yedges = np.histogram2d(
        a1_vals, p_orb_vals, bins=n_bins,
        weights=all_powers,
        range=[[a1_vals.min(), a1_vals.max()], 
               [p_orb_vals.min(), p_orb_vals.max()]]
    )
    
    count, _, _ = np.histogram2d(
        a1_vals, p_orb_vals, bins=n_bins,
        range=[[a1_vals.min(), a1_vals.max()], 
               [p_orb_vals.min(), p_orb_vals.max()]]
    )
    
    # Average power per bin
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_power = np.divide(hist, count, out=np.zeros_like(hist), where=count!=0)
    
    # Mask regions with no data
    avg_power_masked = np.ma.masked_where(count == 0, avg_power)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    extent = [p_orb_vals.min() / 1e3, p_orb_vals.max() / 1e3,
              a1_vals.min(), a1_vals.max()]
    
    cmap = plt.cm.plasma
    cmap.set_bad('white', 1.0)
    
    im = ax.imshow(
        avg_power_masked.T,
        origin='lower',
        aspect='auto',
        extent=extent,
        cmap=cmap,
        interpolation='bilinear'
    )
    
    cbar = plt.colorbar(im, ax=ax, label='H-test power')
    
    # Mark best point
    best_pos = result['best_pos']
    ax.plot(best_pos[1] / 1e3, best_pos[0], 'r*', markersize=15, 
            label=f"Best: H={result['best_power']:.2f}")
    
    ax.set_xlabel('P_orb (10^3 s)')
    ax.set_ylabel('a1 (s)')
    ax.set_title(f"Region {result['region_id']}: H-test Heatmap\n"
                f"a1=[{result['a1_center']-result['a1_span']/2:.2f}, "
                f"{result['a1_center']+result['a1_span']/2:.2f}] s, "
                f"P_orb=[{(result['p_orb_center']-result['p_orb_span']/2)/1e3:.1f}, "
                f"{(result['p_orb_center']+result['p_orb_span']/2)/1e3:.1f}] ks")
    ax.legend()
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        LOGGER.info(f"Saved region {result['region_id']} heatmap to {output_file}")
    else:
        plt.show()
    
    plt.close()


def plot_combined_heatmap(all_results, output_file=None):
    """Plot combined heatmap from all regions.
    
    Parameters
    ----------
    all_results : list
        List of result dictionaries from all regions
    output_file : str or Path, optional
        Output filename for the combined heatmap
    """
    if not HAS_MATPLOTLIB:
        return
    
    successful = [r for r in all_results if r.get('success', False) and 'particle_data' in r]
    
    if len(successful) == 0:
        LOGGER.warning("No successful results to plot")
        return
    
    # Collect all particles from all regions
    all_positions = []
    all_powers = []
    
    for result in successful:
        for particle_data in result['particle_data']:
            positions = particle_data['positions']
            powers = particle_data['powers']
            all_positions.append(positions)
            all_powers.append(powers)
    
    if len(all_positions) == 0:
        return
    
    # Combine all particles
    all_positions = np.vstack(all_positions)
    all_powers = np.concatenate(all_powers)
    
    # Extract a1 and P_orb
    a1_vals = all_positions[:, 0]
    p_orb_vals = all_positions[:, 1]
    
    # Create 2D histogram
    n_bins = 200
    hist, xedges, yedges = np.histogram2d(
        a1_vals, p_orb_vals, bins=n_bins,
        weights=all_powers,
        range=[[a1_vals.min(), a1_vals.max()], 
               [p_orb_vals.min(), p_orb_vals.max()]]
    )
    
    count, _, _ = np.histogram2d(
        a1_vals, p_orb_vals, bins=n_bins,
        range=[[a1_vals.min(), a1_vals.max()], 
               [p_orb_vals.min(), p_orb_vals.max()]]
    )
    
    # Average power per bin
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_power = np.divide(hist, count, out=np.zeros_like(hist), where=count!=0)
    
    # Mask regions with no data
    avg_power_masked = np.ma.masked_where(count == 0, avg_power)
    
    # Find best result
    best_result = max(successful, key=lambda x: x.get('best_power', 0))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    extent = [p_orb_vals.min() / 1e3, p_orb_vals.max() / 1e3,
              a1_vals.min(), a1_vals.max()]
    
    cmap = plt.cm.plasma
    cmap.set_bad('white', 1.0)
    
    im = ax.imshow(
        avg_power_masked.T,
        origin='lower',
        aspect='auto',
        extent=extent,
        cmap=cmap,
        interpolation='bilinear'
    )
    
    cbar = plt.colorbar(im, ax=ax, label='H-test power')
    
    # Mark best point
    best_pos = best_result['best_pos']
    ax.plot(best_pos[1] / 1e3, best_pos[0], 'r*', markersize=20,
            label=f"Best: H={best_result['best_power']:.2f} (n={best_result['best_n']})")
    
    ax.set_xlabel('P_orb (10^3 s)')
    ax.set_ylabel('a1 (s)')
    ax.set_title(f'Combined H-test Heatmap from {len(successful)} Regions\n'
                f'Total particles: {len(all_powers)}, Power range: {all_powers.min():.2f} - {all_powers.max():.2f}')
    ax.legend()
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        LOGGER.info(f"Saved combined heatmap to {output_file}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Automated multi-region PSO search for H-test power."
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
        help='Overall a1 search range [s] (default: use A1_MIN, A1_MAX from orbit_pso_htest)'
    )
    parser.add_argument(
        '--p-orb-range',
        type=float,
        nargs=2,
        default=None,
        metavar=('MIN', 'MAX'),
        help='Overall P_orb search range [s] (default: use PB_MIN, PB_MAX from orbit_pso_htest)'
    )
    parser.add_argument(
        '--a1-span',
        type=float,
        default=10.0,
        help='Span of each a1 region [s] (default: 10.0, max: 10.0)'
    )
    parser.add_argument(
        '--p-orb-span',
        type=float,
        default=10000.0,
        help='Span of each P_orb region [s] (default: 10000.0 = 10ks, max: 10ks)'
    )
    parser.add_argument(
        '--overlap',
        type=float,
        default=0.1,
        help='Overlap fraction between regions (default: 0.1 = 10%%)'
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
        '--output-prefix',
        type=str,
        default='multi_region_pso',
        help='Prefix for output files'
    )
    parser.add_argument(
        '--save-individual',
        action='store_true',
        help='Also save individual region results separately'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory to save results (default: current directory, will be created if needed)'
    )
    parser.add_argument(
        '--plot-heatmaps',
        action='store_true',
        help='Generate heatmap plots for each region and a combined heatmap'
    )
    args = parser.parse_args()
    
    # Validate spans
    if args.a1_span > 10.0:
        LOGGER.warning(f"a1_span ({args.a1_span}) > 10s, reducing to 10s for precision")
        args.a1_span = 10.0
    
    if args.p_orb_span > 10000.0:
        LOGGER.warning(f"p_orb_span ({args.p_orb_span}) > 10ks, reducing to 10ks for precision")
        args.p_orb_span = 10000.0
    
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
    tasc = cfg['tasc_center']
    freq = cfg['initial_guess'][3]
    fdot = cfg['initial_guess'][4]
    
    # Generate search regions
    regions = generate_search_regions(
        a1_range=a1_range,
        p_orb_range=p_orb_range,
        a1_span=args.a1_span,
        p_orb_span=args.p_orb_span,
        overlap=args.overlap
    )
    
    # Determine number of workers
    if args.workers is None:
        n_workers = min(cpu_count(), 80)
    else:
        n_workers = min(args.workers, 80)
    
    LOGGER.info(f"Using {n_workers} worker processes")
    LOGGER.info(f"Total regions to search: {len(regions)}")
    
    # Prepare tasks
    tasks = []
    for region_id, (a1_c, p_orb_c) in enumerate(regions):
        tasks.append((
            a1_c, p_orb_c, args.a1_span, args.p_orb_span,
            times, tasc, freq, fdot,
            args.maxharm, args.epoch, emin, emax, region_id
        ))
    
    # Prepare output directory
    if args.output_dir:
        output_dir_path = Path(args.output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
    else:
        output_dir_path = Path('.')
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{args.output_prefix}_{args.epoch}_{timestamp}"
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"Output directory: {output_dir_path.absolute()}")
    LOGGER.info(f"Base filename: {base_name}")
    LOGGER.info(f"Individual region files will be saved as: {base_name}_regionXXX.pkl")
    LOGGER.info("="*60)
    
    # Prepare metadata (will be updated with final summary)
    metadata = {
        'timestamp': timestamp,
        'epoch': args.epoch,
        'max_harm': args.maxharm,
        'energy_range': {'emin': float(emin), 'emax': float(emax)},
        'search_config': {
            'a1_range': list(a1_range),
            'p_orb_range': list(p_orb_range),
            'a1_span': float(args.a1_span),
            'p_orb_span': float(args.p_orb_span),
            'overlap': float(args.overlap),
            'n_regions': len(regions),
        },
        'fixed_params': {
            'tasc': float(tasc),
            'freq': float(freq),
            'fdot': float(fdot),
        },
        'pso_params': {
            'swarm_size': orbit_pso_htest.SWARM_SIZE,
            'n_iter': orbit_pso_htest.N_ITER,
            'w_inertia': orbit_pso_htest.W_INERTIA,
            'c1': orbit_pso_htest.C1,
            'c2': orbit_pso_htest.C2,
        },
        'n_workers': n_workers,
    }
    
    # Thread pool for saving results (non-blocking)
    save_executor = ThreadPoolExecutor(max_workers=min(10, n_workers))
    all_results = []
    completed_count = 0
    lock = threading.Lock()
    
    LOGGER.info("Starting parallel PSO searches...")
    LOGGER.info("Results will be saved immediately as each region completes.")
    
    # Use imap to get results as they complete
    with Pool(processes=n_workers) as pool:
        # Submit all tasks
        result_iter = pool.imap(run_pso_in_region, tasks)
        
        # Process results as they complete
        for result in result_iter:
            with lock:
                all_results.append(result)
                completed_count += 1
                
                if result.get('success', False):
                    LOGGER.info(f"[{completed_count}/{len(tasks)}] Region {result['region_id']} completed: "
                              f"H={result['best_power']:.2f} (n={result['best_n']})")
                else:
                    LOGGER.warning(f"[{completed_count}/{len(tasks)}] Region {result.get('region_id', 'unknown')} failed")
                
                # Save immediately (always save individual regions for safety)
                if result.get('success', False):
                    region_id = result['region_id']
                    LOGGER.info(f"  → Queueing save for region {region_id}...")
                    try:
                        future = save_executor.submit(save_single_region, result, base_name, output_dir_path, metadata)
                        # Add callback to log save completion/errors
                        def save_done(fut):
                            try:
                                fut.result()  # This will raise if save failed
                            except Exception as e:
                                LOGGER.error(f"  [SAVE] ✗ Region {region_id} save failed: {e}")
                        future.add_done_callback(save_done)
                    except Exception as e:
                        LOGGER.error(f"  [SAVE] ✗ Failed to queue save for region {region_id}: {e}")
                else:
                    LOGGER.warning(f"  → Region {result.get('region_id', 'unknown')} failed, skipping save")
    
    # Wait for all save operations to complete
    save_executor.shutdown(wait=True)
    LOGGER.info("All save operations completed.")
    
    # Summary
    successful = [r for r in all_results if r.get('success', False)]
    failed = [r for r in all_results if not r.get('success', False)]
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info("Search completed:")
    LOGGER.info(f"  Successful: {len(successful)}/{len(all_results)}")
    LOGGER.info(f"  Failed: {len(failed)}/{len(all_results)}")
    
    if successful:
        best_result = max(successful, key=lambda x: x.get('best_power', 0))
        LOGGER.info(f"  Best result: H={best_result['best_power']:.2f} (n={best_result['best_n']}) "
                   f"at a1={best_result['best_pos'][0]:.2f} s, "
                   f"P_orb={best_result['best_pos'][1]/1e3:.1f} ks")
    LOGGER.info("="*60)
    
    # Update metadata with final summary
    metadata['summary'] = {
        'n_regions': len(all_results),
        'n_successful': len(successful),
        'n_failed': len(failed),
    }
    
    # Save combined results file (individual files already saved during execution)
    output_file = f"{base_name}.pkl"
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info("Saving combined results file...")
    
    try:
        save_all_results(
            all_results, 
            metadata, 
            output_file, 
            save_individual=False,  # Individual files already saved during execution
            output_dir=args.output_dir
        )
        
        # Determine actual output path
        if args.output_dir:
            output_path = output_dir_path / output_file
        else:
            output_path = Path(output_file)
        
        LOGGER.info("="*60)
        LOGGER.info("All results saved successfully!")
        LOGGER.info(f"Main output file: {output_path.absolute()}")
        LOGGER.info(f"Individual region files: {output_dir_path.absolute() / (base_name + '_region*.pkl')}")
        LOGGER.info("="*60)
    except Exception as e:
        LOGGER.error(f"Error saving combined results: {e}")
        import traceback
        traceback.print_exc()
        LOGGER.warning("Combined results file may not have been saved, but individual region files should be safe.")
    
    # Plot heatmaps if requested
    if args.plot_heatmaps:
        if not HAS_MATPLOTLIB:
            LOGGER.warning("matplotlib not available; skipping heatmap plots")
        else:
            LOGGER.info("Generating heatmaps...")
            
            # Plot individual region heatmaps
            successful = [r for r in all_results if r.get('success', False)]
            for result in successful:
                region_id = result['region_id']
                heatmap_file = output_dir_path / f"{output_path.stem}_region{region_id:03d}_heatmap.png"
                plot_region_heatmap(result, heatmap_file)
            
            # Plot combined heatmap
            combined_heatmap_file = output_dir_path / f"{output_path.stem}_combined_heatmap.png"
            plot_combined_heatmap(all_results, combined_heatmap_file)
            
            LOGGER.info(f"Heatmaps saved to {output_dir_path}")


if __name__ == "__main__":
    main()

