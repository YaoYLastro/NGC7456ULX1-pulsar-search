"""
Run advanced pulsation search on NGC 7456 ULX1 data
"""

import numpy as np
import matplotlib.pyplot as plt
from advanced_pulse_search import AdvancedPulseSearch

try:
    from stingray.events import EventList 
    STINGRAY_AVAILABLE = True
except ImportError:
    STINGRAY_AVAILABLE = False
    print("Warning: Stingray not available")

# Data file paths
EVT_FILES = {
    '2018': "/home/yaoyl/data/NEWTON/NGC7456ULX1/0824450401/ODF/PN_S003_Imaging_4spec_src_0.074_rateLT06_src.evt",
    '2023': "/home/yaoyl/data/NEWTON/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src_0.074.evt"
}

# Background file paths (if available)
BG_FILES = {
    '2018': None,  # Add background file path if available
    '2023': None
}

def run_analysis(epoch='2023'):
    """
    Run advanced pulsation search for specified epoch
    """
    print(f"\n{'='*60}")
    print(f"Advanced Pulsation Search - {epoch} Observation")
    print(f"{'='*60}\n")
    
    # Load data
    if not STINGRAY_AVAILABLE:
        print("ERROR: Stingray is required for this analysis")
        return None
    
    print(f"Loading event file: {EVT_FILES[epoch]}")
    events = EventList.read(EVT_FILES[epoch])
    
    bg_events = None
    if BG_FILES[epoch] is not None:
        print(f"Loading background file: {BG_FILES[epoch]}")
        bg_events = EventList.read(BG_FILES[epoch])
    
    print(f"Total events: {len(events.time)}")
    print(f"Time range: {events.time[0]:.1f} - {events.time[-1]:.1f} s")
    print(f"Duration: {events.time[-1] - events.time[0]:.1f} s")
    
    # Initialize searcher
    searcher = AdvancedPulseSearch(events, background_events=bg_events, gti=events.gti)
    
    # Step 1: Background subtraction
    print("\n" + "-"*60)
    print("Step 1: Background Subtraction")
    print("-"*60)
    searcher.subtract_background(method='scaled')
    
    # Step 2: Frequency drift search
    print("\n" + "-"*60)
    print("Step 2: Frequency Drift Search")
    print("-"*60)
    
    # Known approximate frequency from previous analysis
    if epoch == '2018':
        f0_center = 0.1958  # ~5.11 s period
        fdot_center = 1.15e-9  # Hz/s
    else:  # 2023
        f0_center = 0.2218  # ~4.51 s period
        fdot_center = 4.03e-9  # Hz/s
    
    # Search around known values with wider range
    f0_range = (f0_center - 0.02, f0_center + 0.02)
    fdot_range = (fdot_center - 2e-9, fdot_center + 2e-9)
    
    drift_results, best_drift = searcher.search_frequency_drift(
        f0_range=f0_range,
        fdot_range=fdot_range,
        n_f0=200,
        n_fdot=100,
        method='coherent'
    )
    
    if best_drift:
        f0_best, fdot_best, fddot_best, z2_best, sig_best = best_drift
        print(f"\nBest candidate from drift search:")
        print(f"  Frequency: {f0_best:.6f} Hz")
        print(f"  Frequency derivative: {fdot_best:.2e} Hz/s")
        print(f"  Z² statistic: {z2_best:.2f}")
        print(f"  Significance: {sig_best:.2e}")
    
    # Step 3: Transient signal search
    print("\n" + "-"*60)
    print("Step 3: Transient Signal Search")
    print("-"*60)
    
    transient_candidates = searcher.search_transient_signals(
        f0_range=f0_range,
        window_sizes=[50, 100, 200, 500, 1000, 2000],
        overlap=0.5,
        min_significance=2.5  # Lower threshold for transient search
    )
    
    print(f"\nFound {len(transient_candidates)} transient candidates")
    if transient_candidates:
        print("\nTop 5 candidates:")
        sorted_transients = sorted(transient_candidates, 
                                 key=lambda x: x['significance_sigma'], 
                                 reverse=True)
        for i, cand in enumerate(sorted_transients[:5]):
            print(f"  {i+1}. f0={cand['f0']:.6f} Hz, "
                  f"σ={cand['significance_sigma']:.2f}, "
                  f"t={cand['t_start']:.1f}-{cand['t_end']:.1f} s")
    
    # Step 4: ML classification (if candidates found)
    if transient_candidates and len(transient_candidates) > 0:
        print("\n" + "-"*60)
        print("Step 4: Machine Learning Classification")
        print("-"*60)
        
        # Combine drift search best candidate with transients
        all_candidates = transient_candidates.copy()
        if best_drift:
            all_candidates.append({
                'f0': f0_best,
                'fdot': fdot_best,
                'z2': z2_best,
                'significance_sigma': -np.log10(sig_best) if sig_best > 0 else 0,
                'n_events': len(events.time)
            })
        
        classified = searcher.ml_signal_classification(all_candidates)
        if classified:
            print(f"\nML classification results:")
            for cand in classified[:5]:
                print(f"  f0={cand['f0']:.6f} Hz: "
                      f"anomaly_score={cand.get('ml_anomaly_score', 0):.3f}, "
                      f"is_signal={cand.get('ml_is_signal', False)}")
    
    # Step 5: Cross-validation
    print("\n" + "-"*60)
    print("Step 5: Cross-Validation")
    print("-"*60)
    
    # Use best candidates for validation
    candidates_to_validate = []
    if best_drift:
        candidates_to_validate.append({
            'f0': f0_best,
            'fdot': fdot_best,
            'z2': z2_best
        })
    if transient_candidates:
        # Add top transient candidates
        top_transients = sorted(transient_candidates, 
                              key=lambda x: x['significance_sigma'], 
                              reverse=True)[:3]
        candidates_to_validate.extend(top_transients)
    
    if candidates_to_validate:
        validated = searcher.cross_validate_signals(
            candidates_to_validate,
            methods=['z2', 'epoch_fold', 'lomb_scargle']
        )
        
        print(f"\nValidation results:")
        for cand in validated:
            f0 = cand['f0']
            print(f"\n  Candidate: f0 = {f0:.6f} Hz")
            if 'validation' in cand:
                for method, result in cand['validation'].items():
                    if 'significance_sigma' in result:
                        print(f"    {method}: {result['significance_sigma']:.2f}σ")
    
    # Step 6: Calculate pulse fraction
    print("\n" + "-"*60)
    print("Step 6: Pulse Fraction Calculation")
    print("-"*60)
    
    if best_drift:
        pf_result = searcher.calculate_pulse_fraction(
            f0_best,
            fdot=fdot_best,
            n_bins=32
        )
        
        print(f"\nPulse fraction (all energies):")
        print(f"  PF = {pf_result['pulse_fraction']:.4f} ± {pf_result['pulse_fraction_err']:.4f}")
        print(f"  Max counts: {pf_result['max_count']:.1f}")
        print(f"  Min counts: {pf_result['min_count']:.1f}")
        
        # Calculate for different energy bands
        energy_bands = [
            (0.3, 1.0, "0.3-1.0 keV"),
            (1.0, 2.0, "1.0-2.0 keV"),
            (2.0, 3.0, "2.0-3.0 keV"),
            (3.0, 12.0, "3.0-12.0 keV")
        ]
        
        print(f"\nPulse fraction by energy band:")
        for e_min, e_max, label in energy_bands:
            pf_band = searcher.calculate_pulse_fraction(
                f0_best,
                fdot=fdot_best,
                energy_range=(e_min, e_max),
                n_bins=32
            )
            print(f"  {label}: PF = {pf_band['pulse_fraction']:.4f} ± {pf_band['pulse_fraction_err']:.4f}")
    
    # Step 7: Plot results
    print("\n" + "-"*60)
    print("Step 7: Generating Plots")
    print("-"*60)
    
    plot_file = f'advanced_search_results_{epoch}.png'
    searcher.plot_search_results(save_path=plot_file)
    print(f"Plots saved to: {plot_file}")
    
    # Save results summary
    summary_file = f'search_summary_{epoch}.txt'
    with open(summary_file, 'w') as f:
        f.write(f"Advanced Pulsation Search Summary - {epoch} Observation\n")
        f.write("="*60 + "\n\n")
        
        if best_drift:
            f.write("Best Candidate from Frequency Drift Search:\n")
            f.write(f"  Frequency: {f0_best:.6f} Hz\n")
            f.write(f"  Period: {1/f0_best:.4f} s\n")
            f.write(f"  Frequency derivative: {fdot_best:.2e} Hz/s\n")
            f.write(f"  Period derivative: {-fdot_best/f0_best**2:.2e} s/s\n")
            f.write(f"  Z² statistic: {z2_best:.2f}\n")
            f.write(f"  Significance: {sig_best:.2e}\n\n")
        
        if transient_candidates:
            f.write(f"Transient Candidates: {len(transient_candidates)}\n")
            for i, cand in enumerate(sorted(transient_candidates, 
                                          key=lambda x: x['significance_sigma'], 
                                          reverse=True)[:10]):
                f.write(f"  {i+1}. f0={cand['f0']:.6f} Hz, "
                       f"σ={cand['significance_sigma']:.2f}, "
                       f"t={cand['t_start']:.1f}-{cand['t_end']:.1f} s\n")
    
    print(f"Summary saved to: {summary_file}")
    
    return searcher


if __name__ == "__main__":
    import sys
    
    epoch = '2023'
    if len(sys.argv) > 1:
        epoch = sys.argv[1]
    
    if epoch not in ['2018', '2023']:
        print(f"Invalid epoch: {epoch}. Use '2018' or '2023'")
        sys.exit(1)
    
    searcher = run_analysis(epoch=epoch)
    
    print("\n" + "="*60)
    print("Analysis Complete!")
    print("="*60)

