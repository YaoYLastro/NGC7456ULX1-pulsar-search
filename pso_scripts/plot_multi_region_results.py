"""
Plot heatmaps and analysis from multi-region PSO search results.

Loads pickle files from a directory and creates comprehensive PDF report
with heatmaps and statistical analysis.
"""

import argparse
import glob
import pickle
import numpy as np
# Set matplotlib backend before importing pyplot (for headless environments)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("plot_multi_region")


def load_results_from_directory(directory):
    """Load all pickle files from a directory.
    
    Parameters
    ----------
    directory : str or Path
        Directory containing pickle files
        
    Returns
    -------
    all_data : dict
        Combined data from all files
    """
    directory = Path(directory)
    pkl_files = sorted(directory.glob("*.pkl"))
    
    # Filter out combined files (those without _region in name)
    region_files = [f for f in pkl_files if '_region' in f.name]
    combined_files = [f for f in pkl_files if '_region' not in f.name]
    
    LOGGER.info(f"Found {len(region_files)} region files and {len(combined_files)} combined files")
    
    all_positions = []
    all_powers = []
    all_results = []
    metadata_list = []
    
    # Load region files
    for filename in region_files:
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            
            if 'particle_data' in data:
                for particle_data in data['particle_data']:
                    positions = particle_data['positions']
                    powers = particle_data['powers']
                    all_positions.append(positions)
                    all_powers.append(powers)
            
            if 'best_result' in data:
                all_results.append({
                    'region_id': data['metadata'].get('region_id', -1),
                    'h_value': data['best_result']['h_value'],
                    'best_n': data['best_result']['best_n'],
                    'position': data['best_result']['position'],
                    'a1_center': data['metadata'].get('a1_center', 0),
                    'p_orb_center': data['metadata'].get('p_orb_center', 0),
                })
            
            metadata_list.append(data.get('metadata', {}))
        except Exception as e:
            LOGGER.warning(f"Error loading {filename}: {e}")
            continue
    
    # Also try loading combined files (PSO results or grid search results)
    for filename in combined_files:
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            
            # Check if this is a grid search result
            if 'grid_results' in data:
                LOGGER.info(f"Loading grid search results from {filename.name}")
                if 'particle_data' in data and len(data['particle_data']) > 0:
                    for particle_data in data['particle_data']:
                        positions = particle_data['positions']
                        powers = particle_data['powers']
                        all_positions.append(positions)
                        all_powers.append(powers)
                
                # Add grid results as "regions"
                if 'grid_results' in data:
                    for grid_result in data['grid_results']:
                        if grid_result.get('success', False):
                            all_results.append({
                                'region_id': grid_result.get('grid_id', -1),
                                'h_value': grid_result.get('best_h', 0),
                                'best_n': grid_result.get('best_n', 1),
                                'position': grid_result.get('best_params', np.zeros(5)),
                                'a1_center': grid_result.get('a1', 0),
                                'p_orb_center': grid_result.get('p_orb', 0),
                                'is_grid': True,  # Mark as grid result
                            })
            
            # Check if this is a PSO combined result
            elif 'results' in data:
                for result in data['results']:
                    if result.get('success', False) and 'particle_data' in result:
                        for particle_data in result['particle_data']:
                            positions = particle_data['positions']
                            powers = particle_data['powers']
                            all_positions.append(positions)
                            all_powers.append(powers)
                        
                        all_results.append({
                            'region_id': result.get('region_id', -1),
                            'h_value': result.get('best_power', 0),
                            'best_n': result.get('best_n', 1),
                            'position': result.get('best_pos', np.zeros(5)),
                            'a1_center': result.get('a1_center', 0),
                            'p_orb_center': result.get('p_orb_center', 0),
                            'is_grid': False,  # Mark as PSO result
                        })
            
            if 'metadata' in data:
                metadata_list.append(data['metadata'])
        except Exception as e:
            LOGGER.warning(f"Error loading {filename}: {e}")
            continue
    
    if len(all_positions) == 0:
        raise ValueError("No valid data loaded!")
    
    # Combine all positions and powers
    all_positions = np.vstack(all_positions)
    all_powers = np.concatenate(all_powers)
    
    n_grid_results = sum(1 for r in all_results if r.get('is_grid', False))
    n_pso_results = len(all_results) - n_grid_results
    
    LOGGER.info(f"Loaded {len(all_powers)} total data points")
    LOGGER.info(f"  - From {len(region_files)} PSO region files")
    LOGGER.info(f"  - From {len(combined_files)} combined files")
    LOGGER.info(f"Power range: {all_powers.min():.2f} - {all_powers.max():.2f}")
    LOGGER.info(f"Found {len(all_results)} results ({n_pso_results} PSO, {n_grid_results} grid)")
    
    return {
        'positions': all_positions,
        'powers': all_powers,
        'results': all_results,
        'metadata': metadata_list,
    }


def plot_heatmap_2d(positions, powers, param1_idx, param2_idx, param1_name, param2_name,
                    n_bins=200, output_file=None, title_suffix="", vmin=None, vmax=None, mode='mean'):
    """Create a 2D heatmap from particle positions and powers.
    
    Parameters
    ----------
    positions : array (N, 5)
        Particle positions [a1, p_orb, tasc, freq, fdot]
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
    n_bins : int
        Number of bins for histogram
    output_file : file-like or None
        If provided, save to this file (for PDF)
    title_suffix : str
        Additional text for title
    vmin, vmax : float, optional
        Colorbar range (if None, uses data range)
    mode : str
        'mean' for average power per bin, 'max' for maximum power per bin
    """
    x = positions[:, param1_idx]
    y = positions[:, param2_idx]
    
    if mode == 'max':
        # Compute maximum power per bin
        # Use histogram2d to get bin edges first
        _, xedges, yedges = np.histogram2d(
            x, y, bins=n_bins,
            range=[[x.min(), x.max()], [y.min(), y.max()]]
        )
        
        # Group particles by bin and find max in each bin
        x_bins = np.digitize(x, xedges) - 1
        y_bins = np.digitize(y, yedges) - 1
        
        # Clip to valid range (digitize can return n_bins for values at max edge)
        x_bins = np.clip(x_bins, 0, n_bins - 1)
        y_bins = np.clip(y_bins, 0, n_bins - 1)
        
        # Initialize with -inf so we can track which bins have data
        max_power = np.full((n_bins, n_bins), -np.inf)
        count = np.zeros((n_bins, n_bins), dtype=int)
        
        for i in range(len(powers)):
            bx, by = x_bins[i], y_bins[i]
            if powers[i] > max_power[by, bx]:
                max_power[by, bx] = powers[i]
            count[by, bx] += 1
        
        # Set bins with no data to NaN (will be masked)
        max_power[count == 0] = np.nan
        
        heatmap_data = max_power
        label_text = 'Maximum H-test power'
    else:
        # Average power per bin (original method)
        hist, xedges, yedges = np.histogram2d(
            x, y, bins=n_bins,
            weights=powers,
            range=[[x.min(), x.max()], [y.min(), y.max()]]
        )
        
        count, _, _ = np.histogram2d(
            x, y, bins=n_bins,
            range=[[x.min(), x.max()], [y.min(), y.max()]]
        )
        
        with np.errstate(divide='ignore', invalid='ignore'):
            heatmap_data = np.divide(hist, count, out=np.zeros_like(hist), where=count!=0)
        label_text = 'Average H-test power'
    
    # Mask regions with no data
    heatmap_masked = np.ma.masked_where(count == 0, heatmap_data)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    # Adjust extent for P_orb (divide by 1e3 for display)
    # extent format: [xmin, xmax, ymin, ymax]
    if param2_idx == 1:  # P_orb on y-axis
        extent = [xedges[0], xedges[-1], yedges[0] / 1e3, yedges[-1] / 1e3]
    elif param1_idx == 1:  # P_orb on x-axis
        extent = [xedges[0] / 1e3, xedges[-1] / 1e3, yedges[0], yedges[-1]]
    
    cmap = plt.cm.plasma
    cmap.set_bad('white', 1.0)
    
    # Use unified colorbar range if provided
    # Note: histogram2d returns hist[y_bins, x_bins], and imshow expects [rows, cols]
    # where rows correspond to y-axis and cols to x-axis, so we use hist directly (no transpose)
    im = ax.imshow(
        heatmap_masked,
        origin='lower',
        aspect='auto',
        extent=extent,
        cmap=cmap,
        interpolation='bilinear',
        vmin=vmin,
        vmax=vmax
    )
    
    cbar = plt.colorbar(im, ax=ax, label=label_text)
    
    # Adjust labels for P_orb
    xlabel = param1_name
    ylabel = param2_name
    if param1_idx == 1:
        xlabel = param1_name.replace('[s]', '[10^3 s]')
    if param2_idx == 1:
        ylabel = param2_name.replace('[s]', '[10^3 s]')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    # Show actual data range in title
    valid_mask = ~np.isnan(heatmap_data) & (count > 0)
    if np.any(valid_mask):
        data_max = heatmap_data[valid_mask].max()
        data_min = heatmap_data[valid_mask].min()
    else:
        data_max = powers.max()
        data_min = powers.min()
    
    ax.set_title(f'H-test Heatmap: {param1_name} vs {param2_name}{title_suffix}\n'
                f'Total particles: {len(powers):,}, '
                f'Heatmap range: {data_min:.2f} - {data_max:.2f} '
                f'(All data range: {powers.min():.2f} - {powers.max():.2f})')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, format='pdf', bbox_inches='tight', dpi=150)
    else:
        plt.show()
    
    plt.close()
    
    return data_min, data_max


def plot_statistics(data, pdf_pages):
    """Plot statistical analysis of results.
    
    Parameters
    ----------
    data : dict
        Data dictionary with positions, powers, results
    pdf_pages : PdfPages
        PDF pages object
    """
    positions = data['positions']
    powers = data['powers']
    results = data['results']
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(14, 10))
    
    # 1. Power distribution histogram
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(powers, bins=50, edgecolor='black', alpha=0.7)
    ax1.axvline(powers.max(), color='r', linestyle='--', linewidth=2, label=f'Max: {powers.max():.2f}')
    ax1.axvline(np.median(powers), color='g', linestyle='--', linewidth=2, label=f'Median: {np.median(powers):.2f}')
    ax1.set_xlabel('H-test Power')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Power Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Best harmonic number distribution
    ax2 = plt.subplot(2, 3, 2)
    if results:
        best_n_values = [r['best_n'] for r in results]
        unique_n, counts = np.unique(best_n_values, return_counts=True)
        ax2.bar(unique_n, counts, edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Best Harmonic Number (n)')
        ax2.set_ylabel('Number of Regions')
        ax2.set_title('Best Harmonic Number Distribution')
        ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. a1 distribution
    ax3 = plt.subplot(2, 3, 3)
    a1_vals = positions[:, 0]
    ax3.hist(a1_vals, bins=50, edgecolor='black', alpha=0.7)
    if results:
        best_a1 = max(results, key=lambda x: x['h_value'])['position'][0]
        ax3.axvline(best_a1, color='r', linestyle='--', linewidth=2, label=f'Best: {best_a1:.2f}')
    ax3.set_xlabel('a1 [s]')
    ax3.set_ylabel('Frequency')
    ax3.set_title('a1 Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. P_orb distribution
    ax4 = plt.subplot(2, 3, 4)
    p_orb_vals = positions[:, 1] / 1e3  # Convert to ks
    ax4.hist(p_orb_vals, bins=50, edgecolor='black', alpha=0.7)
    if results:
        best_p_orb = max(results, key=lambda x: x['h_value'])['position'][1] / 1e3
        ax4.axvline(best_p_orb, color='r', linestyle='--', linewidth=2, label=f'Best: {best_p_orb:.1f} ks')
    ax4.set_xlabel('P_orb [10^3 s]')
    ax4.set_ylabel('Frequency')
    ax4.set_title('P_orb Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Top 10 results
    ax5 = plt.subplot(2, 3, 5)
    if results:
        sorted_results = sorted(results, key=lambda x: x['h_value'], reverse=True)[:10]
        y_pos = np.arange(len(sorted_results))
        h_values = [r['h_value'] for r in sorted_results]
        ax5.barh(y_pos, h_values, edgecolor='black', alpha=0.7)
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels([f"Region {r['region_id']}" for r in sorted_results])
        ax5.set_xlabel('H-test Power')
        ax5.set_title('Top 10 Regions')
        ax5.grid(True, alpha=0.3, axis='x')
    
    # 6. Summary statistics text
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    stats_text = f"""
    Statistical Summary
    {'='*40}
    
    Total Particles: {len(powers):,}
    Total Regions: {len(results)}
    
    Power Statistics:
      Maximum: {powers.max():.2f}
      Minimum: {powers.min():.2f}
      Mean: {powers.mean():.2f}
      Median: {np.median(powers):.2f}
      Std Dev: {powers.std():.2f}
    
    Parameter Ranges:
      a1: [{positions[:, 0].min():.2f}, {positions[:, 0].max():.2f}] s
      P_orb: [{positions[:, 1].min()/1e3:.1f}, {positions[:, 1].max()/1e3:.1f}] ks
      freq: [{positions[:, 3].min():.6f}, {positions[:, 3].max():.6f}] Hz
      fdot: [{positions[:, 4].min():.2e}, {positions[:, 4].max():.2e}] Hz/s
    """
    
    if results:
        best_result = max(results, key=lambda x: x['h_value'])
        stats_text += f"""
    
    Best Result:
      Region ID: {best_result['region_id']}
      H-test: {best_result['h_value']:.2f}
      Best n: {best_result['best_n']}
      a1: {best_result['position'][0]:.2f} s
      P_orb: {best_result['position'][1]/1e3:.1f} ks
      freq: {best_result['position'][3]:.6f} Hz
      fdot: {best_result['position'][4]:.2e} Hz/s
    """
    
    ax6.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
            verticalalignment='center', transform=ax6.transAxes)
    
    plt.suptitle('Multi-Region PSO Search Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    pdf_pages.savefig(fig, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot heatmaps and analysis from multi-region PSO results."
    )
    parser.add_argument(
        'directory',
        type=str,
        help='Directory containing pickle files'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output PDF filename (default: analysis_{directory_name}.pdf)'
    )
    parser.add_argument(
        '--bins',
        type=int,
        default=200,
        help='Number of bins for heatmap (default: 200)'
    )
    args = parser.parse_args()
    
    # Load data
    LOGGER.info(f"Loading results from {args.directory}...")
    data = load_results_from_directory(args.directory)
    
    # Determine output filename
    if args.output is None:
        dir_name = Path(args.directory).name
        args.output = f"analysis_{dir_name}.pdf"
    
    LOGGER.info(f"Generating PDF report: {args.output}")
    
    # Create PDF
    with PdfPages(args.output) as pdf:
        # Page 1: Statistics
        LOGGER.info("Generating statistics page...")
        plot_statistics(data, pdf)
        
        # Page 2-11: Heatmaps for different parameter combinations (both mean and max)
        param_combinations = [
            (0, 1, 'a1 [s]', 'P_orb [s]'),  # a1 vs P_orb
            (0, 3, 'a1 [s]', 'freq [Hz]'),  # a1 vs freq
            (1, 3, 'P_orb [s]', 'freq [Hz]'),  # P_orb vs freq
            (0, 4, 'a1 [s]', 'fdot [Hz/s]'),  # a1 vs fdot
            (3, 4, 'freq [Hz]', 'fdot [Hz/s]'),  # freq vs fdot
        ]
        
        # Compute unified colorbar range based on actual power values
        unified_vmax = data['powers'].max()
        unified_vmin = data['powers'].min()
        LOGGER.info(f"Unified colorbar range: {unified_vmin:.2f} - {unified_vmax:.2f}")
        
        # Generate both mean and max versions for each parameter combination
        for param1_idx, param2_idx, param1_name, param2_name in param_combinations:
            # Mean version
            LOGGER.info(f"Generating heatmap (mean): {param1_name} vs {param2_name}...")
            plot_heatmap_2d(
                data['positions'],
                data['powers'],
                param1_idx,
                param2_idx,
                param1_name,
                param2_name,
                n_bins=args.bins,
                output_file=pdf,
                title_suffix=" (Average per bin)",
                vmin=unified_vmin,
                vmax=unified_vmax,
                mode='mean'
            )
            
            # Max version
            LOGGER.info(f"Generating heatmap (max): {param1_name} vs {param2_name}...")
            plot_heatmap_2d(
                data['positions'],
                data['powers'],
                param1_idx,
                param2_idx,
                param1_name,
                param2_name,
                n_bins=args.bins,
                output_file=pdf,
                title_suffix=" (Maximum per bin)",
                vmin=unified_vmin,
                vmax=unified_vmax,
                mode='max'
            )
        
        # Add metadata page
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        
        metadata_text = "Multi-Region PSO Search Results\n"
        metadata_text += "=" * 50 + "\n\n"
        
        if data['metadata']:
            meta = data['metadata'][0]
            metadata_text += f"Epoch: {meta.get('epoch', 'N/A')}\n"
            metadata_text += f"Max Harmonics: {meta.get('max_harm', 'N/A')}\n"
            if 'energy_range' in meta:
                metadata_text += f"Energy Range: {meta['energy_range'].get('emin', 'N/A')} - {meta['energy_range'].get('emax', 'N/A')}\n"
            if 'search_config' in meta:
                cfg = meta['search_config']
                metadata_text += f"\nSearch Configuration:\n"
                metadata_text += f"  a1 range: {cfg.get('a1_range', 'N/A')}\n"
                metadata_text += f"  P_orb range: {cfg.get('p_orb_range', 'N/A')}\n"
                metadata_text += f"  Number of regions: {cfg.get('n_regions', 'N/A')}\n"
            if 'pso_params' in meta:
                pso = meta['pso_params']
                metadata_text += f"\nPSO Parameters:\n"
                metadata_text += f"  Swarm size: {pso.get('swarm_size', 'N/A')}\n"
                metadata_text += f"  Iterations: {pso.get('n_iter', 'N/A')}\n"
                metadata_text += f"  Inertia: {pso.get('w_inertia', 'N/A')}\n"
        
        ax.text(0.1, 0.5, metadata_text, fontsize=11, family='monospace',
               verticalalignment='center', transform=ax.transAxes)
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
    
    LOGGER.info(f"PDF report saved to {args.output}")
    LOGGER.info(f"Total pages: {len(param_combinations) * 2 + 2} (1 stats + {len(param_combinations) * 2} heatmaps + 1 metadata)")


if __name__ == "__main__":
    main()

