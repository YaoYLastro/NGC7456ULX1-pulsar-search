"""
Plot heatmap from PSO pickle files.

Loads multiple PSO result files and creates a combined heatmap showing
all particle positions and their H-test values.
"""

import argparse
import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def load_pso_files(file_patterns):
    """Load multiple PSO pickle files and combine particle data.
    
    Parameters
    ----------
    file_patterns : list of str
        File patterns or paths to pickle files
        
    Returns
    -------
    combined_data : dict
        Combined data from all files
    """
    all_positions = []
    all_powers = []
    metadata_list = []
    
    for pattern in file_patterns:
        # Expand glob patterns
        files = glob.glob(pattern)
        for filename in files:
            print(f"Loading {filename}...")
            try:
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
                
                # Extract particle data from all iterations
                for particle_data in data['particle_data']:
                    positions = particle_data['positions']  # (SWARM_SIZE, 5)
                    powers = particle_data['powers']  # (SWARM_SIZE,)
                    
                    all_positions.append(positions)
                    all_powers.append(powers)
                
                metadata_list.append({
                    'filename': filename,
                    'epoch': data['metadata']['epoch'],
                    'max_harm': data['metadata']['max_harm'],
                    'energy_range': data['metadata']['energy_range'],
                })
                print(f"  Loaded {len(data['particle_data'])} iterations, "
                      f"{len(data['particle_data']) * len(particle_data['positions'])} particles")
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
                continue
    
    if len(all_positions) == 0:
        raise ValueError("No valid data loaded!")
    
    # Combine all positions and powers
    all_positions = np.vstack(all_positions)  # (N_total, 5)
    all_powers = np.concatenate(all_powers)  # (N_total,)
    
    print(f"\nTotal particles loaded: {len(all_powers)}")
    print(f"Power range: {all_powers.min():.2f} - {all_powers.max():.2f}")
    
    return {
        'positions': all_positions,
        'powers': all_powers,
        'metadata': metadata_list,
    }


def plot_2d_heatmap(positions, powers, param1_idx, param2_idx, param1_name, param2_name,
                    n_bins=100, power_threshold=None, output_file=None):
    """Create a 2D heatmap from particle positions and powers.
    
    Parameters
    ----------
    positions : array (N, 5)
        Particle positions [a1, p_orb, tasc, freq, fdot]
    powers : array (N,)
        H-test power values
    param1_idx : int
        Index of first parameter (0=a1, 1=p_orb, 2=tasc, 3=freq, 4=fdot)
    param2_idx : int
        Index of second parameter
    param1_name : str
        Name of first parameter for labels
    param2_name : str
        Name of second parameter for labels
    n_bins : int
        Number of bins for histogram
    power_threshold : float, optional
        Minimum power to include (for filtering)
    output_file : str, optional
        Output filename
    """
    # Extract parameters
    x = positions[:, param1_idx]
    y = positions[:, param2_idx]
    
    # Filter by power threshold if specified
    if power_threshold is not None:
        mask = powers >= power_threshold
        x = x[mask]
        y = y[mask]
        powers_filtered = powers[mask]
        print(f"After filtering (power >= {power_threshold}): {len(x)} particles")
    else:
        powers_filtered = powers
    
    # Create 2D histogram weighted by power
    hist, xedges, yedges = np.histogram2d(
        x, y, bins=n_bins, 
        weights=powers_filtered,
        range=[[x.min(), x.max()], [y.min(), y.max()]]
    )
    
    # Count particles per bin (for normalization)
    count, _, _ = np.histogram2d(
        x, y, bins=n_bins,
        range=[[x.min(), x.max()], [y.min(), y.max()]]
    )
    
    # Average power per bin (avoid division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_power = np.divide(hist, count, out=np.zeros_like(hist), where=count!=0)
    
    # Mask regions with no data (count == 0)
    avg_power_masked = np.ma.masked_where(count == 0, avg_power)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot heatmap - masked regions will appear white
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    cmap = plt.cm.plasma
    cmap.set_bad('white', 1.0)  # Set masked (bad) values to white
    
    im = ax.imshow(
        avg_power_masked.T, 
        origin='lower', 
        aspect='auto', 
        extent=extent,
        cmap=cmap,
        interpolation='bilinear'
    )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Average H-test power')
    
    # Labels
    ax.set_xlabel(param1_name)
    ax.set_ylabel(param2_name)
    ax.set_title(f'PSO Search Heatmap: {param1_name} vs {param2_name}\n'
                 f'Total particles: {len(powers)}, Power range: {powers.min():.2f} - {powers.max():.2f}')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved heatmap to {output_file}")
    else:
        plt.show()
    
    plt.close()


def plot_scatter(positions, powers, param1_idx, param2_idx, param1_name, param2_name,
                 power_threshold=None, output_file=None, alpha=0.1, s=1):
    """Create a scatter plot colored by power.
    
    Parameters
    ----------
    positions : array (N, 5)
        Particle positions
    powers : array (N,)
        H-test power values
    param1_idx : int
        Index of first parameter
    param2_idx : int
        Index of second parameter
    param1_name : str
        Name of first parameter
    param2_name : str
        Name of second parameter
    power_threshold : float, optional
        Minimum power to include
    output_file : str
        Output filename
    alpha : float
        Transparency
    s : float
        Marker size
    """
    x = positions[:, param1_idx]
    y = positions[:, param2_idx]
    
    if power_threshold is not None:
        mask = powers >= power_threshold
        x = x[mask]
        y = y[mask]
        powers_filtered = powers[mask]
    else:
        powers_filtered = powers
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(x, y, c=powers_filtered, cmap='plasma', 
                        alpha=alpha, s=s, edgecolors='none')
    
    cbar = plt.colorbar(scatter, ax=ax, label='H-test power')
    
    ax.set_xlabel(param1_name)
    ax.set_ylabel(param2_name)
    ax.set_title(f'PSO Search Scatter: {param1_name} vs {param2_name}\n'
                 f'Particles: {len(powers_filtered)}, Power range: {powers_filtered.min():.2f} - {powers_filtered.max():.2f}')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved scatter plot to {output_file}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot heatmaps from PSO pickle files."
    )
    parser.add_argument(
        'files',
        nargs='+',
        help='Pickle files or glob patterns (e.g., "*.pkl" or "pso_htest_*.pkl")'
    )
    parser.add_argument(
        '--plot-type',
        choices=['heatmap', 'scatter', 'both'],
        default='both',
        help='Type of plot to generate'
    )
    parser.add_argument(
        '--param1',
        choices=['a1', 'p_orb', 'tasc', 'freq', 'fdot'],
        default='a1',
        help='First parameter for 2D plot'
    )
    parser.add_argument(
        '--param2',
        choices=['a1', 'p_orb', 'tasc', 'freq', 'fdot'],
        default='p_orb',
        help='Second parameter for 2D plot'
    )
    parser.add_argument(
        '--bins',
        type=int,
        default=100,
        help='Number of bins for heatmap'
    )
    parser.add_argument(
        '--power-threshold',
        type=float,
        default=None,
        help='Minimum power to include (filter low-power particles)'
    )
    parser.add_argument(
        '--output-prefix',
        type=str,
        default='pso_combined',
        help='Prefix for output files'
    )
    args = parser.parse_args()
    
    # Map parameter names to indices
    param_map = {
        'a1': 0,
        'p_orb': 1,
        'tasc': 2,
        'freq': 3,
        'fdot': 4,
    }
    
    param1_idx = param_map[args.param1]
    param2_idx = param_map[args.param2]
    
    # Parameter labels
    param_labels = {
        'a1': 'a1 [s]',
        'p_orb': 'P_orb [s]',
        'tasc': 'Tasc [s]',
        'freq': 'freq [Hz]',
        'fdot': 'fdot [Hz/s]',
    }
    
    # Load data
    print("Loading PSO files...")
    data = load_pso_files(args.files)
    
    positions = data['positions']
    powers = data['powers']
    
    # Print summary
    print(f"\nData summary:")
    print(f"  Total particles: {len(powers)}")
    print(f"  Power statistics:")
    print(f"    Min: {powers.min():.2f}")
    print(f"    Max: {powers.max():.2f}")
    print(f"    Mean: {powers.mean():.2f}")
    print(f"    Median: {np.median(powers):.2f}")
    print(f"    Std: {powers.std():.2f}")
    
    # Generate plots
    param1_name = param_labels[args.param1]
    param2_name = param_labels[args.param2]
    
    if args.plot_type in ['heatmap', 'both']:
        output_file = f"{args.output_prefix}_heatmap_{args.param1}_vs_{args.param2}.png"
        plot_2d_heatmap(
            positions, powers, param1_idx, param2_idx,
            param1_name, param2_name,
            n_bins=args.bins,
            power_threshold=args.power_threshold,
            output_file=output_file
        )
    
    if args.plot_type in ['scatter', 'both']:
        output_file = f"{args.output_prefix}_scatter_{args.param1}_vs_{args.param2}.png"
        plot_scatter(
            positions, powers, param1_idx, param2_idx,
            param1_name, param2_name,
            power_threshold=args.power_threshold,
            output_file=output_file
        )
    
    print("\nDone!")


if __name__ == "__main__":
    main()

