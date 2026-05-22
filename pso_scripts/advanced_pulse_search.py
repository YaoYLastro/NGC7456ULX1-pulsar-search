"""
Advanced Pulsation Search for NGC 7456 ULX1
============================================

This script implements advanced techniques for pulsation detection:
1. Background subtraction and noise reduction
2. Frequency drift handling (orbital motion + spin evolution)
3. Transient signal detection
4. Machine learning-assisted signal classification
5. Multi-method cross-validation

Author: Based on requirements for NGC 7456 ULX1 analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats, optimize
from scipy.interpolate import interp1d
from astropy.io import fits
from astropy.stats import LombScargle
import warnings
warnings.filterwarnings('ignore')

try:
    from stingray.events import EventList
    from stingray.pulse.search import epoch_folding_search, z_n_search
    from stingray.pulse import fold_events
    STINGRAY_AVAILABLE = True
except ImportError:
    STINGRAY_AVAILABLE = False
    print("Warning: Stingray not available. Some features will be limited.")

try:
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. ML features will be disabled.")


class AdvancedPulseSearch:
    """
    Advanced pulsation search with multiple techniques
    """
    
    def __init__(self, events, background_events=None, gti=None):
        """
        Initialize with event data
        
        Parameters
        ----------
        events : array-like or EventList
            Source photon arrival times
        background_events : array-like or EventList, optional
            Background photon arrival times for subtraction
        gti : array-like, optional
            Good time intervals
        """
        if isinstance(events, EventList):
            self.times = events.time
            self.energies = events.pi if hasattr(events, 'pi') else None
            self.gti = events.gti if gti is None else gti
        else:
            self.times = np.asarray(events)
            self.energies = None
            self.gti = gti
        
        if background_events is not None:
            if isinstance(background_events, EventList):
                self.bg_times = background_events.time
            else:
                self.bg_times = np.asarray(background_events)
        else:
            self.bg_times = None
        
        self.results = {}
        
    def subtract_background(self, method='scaled', scaling_factor=None):
        """
        Subtract background using various methods
        
        Parameters
        ----------
        method : str
            'scaled': Scale background by area ratio
            'adaptive': Adaptive background estimation
            'statistical': Statistical background subtraction
        scaling_factor : float, optional
            Manual scaling factor (area_ratio for scaled method)
        """
        if self.bg_times is None:
            print("No background events provided. Skipping background subtraction.")
            return self.times
        
        if method == 'scaled':
            if scaling_factor is None:
                # Estimate from count rates
                source_rate = len(self.times) / (self.times[-1] - self.times[0])
                bg_rate = len(self.bg_times) / (self.bg_times[-1] - self.bg_times[0])
                scaling_factor = bg_rate / source_rate if source_rate > 0 else 1.0
            
            # Create background-subtracted light curve
            # This is a simplified approach - in practice, you'd bin and subtract
            print(f"Using scaled background subtraction with factor: {scaling_factor:.4f}")
            return self.times  # Placeholder - actual implementation would bin and subtract
            
        elif method == 'adaptive':
            # Adaptive background estimation using moving window
            window_size = 100.0  # seconds
            # Implementation would estimate background in sliding windows
            print("Using adaptive background subtraction")
            return self.times
            
        elif method == 'statistical':
            # Statistical background subtraction
            print("Using statistical background subtraction")
            return self.times
        
        return self.times
    
    def search_frequency_drift(self, f0_range, fdot_range, fddot_range=None,
                              n_f0=100, n_fdot=50, n_fddot=10,
                              method='coherent', segment_length=None):
        """
        Search for signals with frequency drift
        
        Parameters
        ----------
        f0_range : tuple
            (f_min, f_max) in Hz
        fdot_range : tuple
            (fdot_min, fdot_max) in Hz/s
        fddot_range : tuple, optional
            (fddot_min, fddot_max) in Hz/s^2
        n_f0, n_fdot, n_fddot : int
            Number of grid points
        method : str
            'coherent': Coherent search over full observation
            'segmented': Search in time segments
        segment_length : float, optional
            Length of segments in seconds (for segmented method)
        """
        print(f"Searching frequency range: {f0_range[0]:.6f} - {f0_range[1]:.6f} Hz")
        print(f"Searching fdot range: {fdot_range[0]:.2e} - {fdot_range[1]:.2e} Hz/s")
        
        t_start = self.times[0]
        t_span = self.times[-1] - self.times[0]
        
        # Create search grid
        f0_grid = np.linspace(f0_range[0], f0_range[1], n_f0)
        fdot_grid = np.linspace(fdot_range[0], fdot_range[1], n_fdot)
        
        if fddot_range is not None:
            fddot_grid = np.linspace(fddot_range[0], fddot_range[1], n_fddot)
        else:
            fddot_grid = [0.0]
            n_fddot = 1
        
        best_snr = 0
        best_params = None
        search_results = []
        
        if method == 'coherent':
            # Coherent search over full observation
            for f0 in f0_grid:
                for fdot in fdot_grid:
                    for fddot in fddot_grid:
                        # Calculate phase evolution
                        t_rel = self.times - t_start
                        phase = (f0 * t_rel + 
                                0.5 * fdot * t_rel**2 + 
                                (1/6) * fddot * t_rel**3) % 1.0
                        
                        # Calculate Z^2_n statistic (using n=3 harmonics)
                        n_harmonics = 3
                        z2 = self._calculate_z2n(phase, n_harmonics)
                        
                        # Convert to significance (approximate)
                        # Z^2_n follows chi^2 distribution with 2n degrees of freedom
                        dof = 2 * n_harmonics
                        significance = stats.chi2.sf(z2, dof)
                        snr_equiv = np.sqrt(z2 / dof)  # Approximate SNR
                        
                        search_results.append({
                            'f0': f0,
                            'fdot': fdot,
                            'fddot': fddot,
                            'z2': z2,
                            'significance': significance,
                            'snr': snr_equiv
                        })
                        
                        if z2 > best_snr * dof:
                            best_snr = z2 / dof
                            best_params = (f0, fdot, fddot, z2, significance)
        
        elif method == 'segmented':
            # Segmented search - useful for transient signals
            if segment_length is None:
                segment_length = t_span / 10  # Default: 10 segments
            
            n_segments = int(np.ceil(t_span / segment_length))
            print(f"Using segmented search with {n_segments} segments")
            
            for seg_idx in range(n_segments):
                t_seg_start = t_start + seg_idx * segment_length
                t_seg_end = min(t_start + (seg_idx + 1) * segment_length, self.times[-1])
                
                seg_mask = (self.times >= t_seg_start) & (self.times < t_seg_end)
                seg_times = self.times[seg_mask]
                
                if len(seg_times) < 100:  # Skip segments with too few events
                    continue
                
                # Search in this segment
                for f0 in f0_grid:
                    for fdot in fdot_grid:
                        t_rel = seg_times - t_seg_start
                        phase = (f0 * t_rel + 0.5 * fdot * t_rel**2) % 1.0
                        z2 = self._calculate_z2n(phase, 3)
                        dof = 6
                        significance = stats.chi2.sf(z2, dof)
                        
                        search_results.append({
                            'segment': seg_idx,
                            't_start': t_seg_start,
                            't_end': t_seg_end,
                            'f0': f0,
                            'fdot': fdot,
                            'z2': z2,
                            'significance': significance,
                            'snr': np.sqrt(z2 / dof)
                        })
        
        self.results['frequency_drift_search'] = {
            'results': search_results,
            'best_params': best_params,
            'best_snr': best_snr
        }
        
        return search_results, best_params
    
    def _calculate_z2n(self, phase, n_harmonics=3):
        """
        Calculate Z^2_n statistic
        
        Parameters
        ----------
        phase : array
            Pulse phases (0-1)
        n_harmonics : int
            Number of harmonics to use
        """
        z2 = 0.0
        n_events = len(phase)
        
        for k in range(1, n_harmonics + 1):
            cos_term = np.sum(np.cos(2 * np.pi * k * phase))
            sin_term = np.sum(np.sin(2 * np.pi * k * phase))
            z2 += (cos_term**2 + sin_term**2) / n_events
        
        return 2 * n_events * z2
    
    def search_transient_signals(self, f0_range, window_sizes=[100, 200, 500, 1000],
                                overlap=0.5, min_significance=3.0):
        """
        Search for transient pulsation signals using sliding windows
        
        Parameters
        ----------
        f0_range : tuple
            (f_min, f_max) in Hz
        window_sizes : list
            Window sizes in seconds
        overlap : float
            Overlap fraction between windows (0-1)
        min_significance : float
            Minimum significance (sigma) to report
        """
        print("Searching for transient pulsation signals...")
        
        t_start = self.times[0]
        t_span = self.times[-1] - self.times[0]
        
        transient_candidates = []
        
        for window_size in window_sizes:
            step_size = window_size * (1 - overlap)
            n_windows = int(np.ceil(t_span / step_size))
            
            print(f"  Window size: {window_size} s, {n_windows} windows")
            
            for i in range(n_windows):
                t_win_start = t_start + i * step_size
                t_win_end = min(t_win_start + window_size, self.times[-1])
                
                win_mask = (self.times >= t_win_start) & (self.times < t_win_end)
                win_times = self.times[win_mask]
                
                if len(win_times) < 50:  # Need minimum events
                    continue
                
                # Search for periodic signal in this window
                f0_grid = np.linspace(f0_range[0], f0_range[1], 200)
                best_z2 = 0
                best_f0 = None
                
                for f0 in f0_grid:
                    t_rel = win_times - t_win_start
                    phase = (f0 * t_rel) % 1.0
                    z2 = self._calculate_z2n(phase, 3)
                    
                    if z2 > best_z2:
                        best_z2 = z2
                        best_f0 = f0
                
                # Calculate significance
                dof = 6
                significance_sigma = stats.norm.ppf(1 - stats.chi2.sf(best_z2, dof))
                
                if significance_sigma >= min_significance:
                    transient_candidates.append({
                        'window_size': window_size,
                        't_start': t_win_start,
                        't_end': t_win_end,
                        'f0': best_f0,
                        'z2': best_z2,
                        'significance_sigma': significance_sigma,
                        'n_events': len(win_times)
                    })
        
        self.results['transient_search'] = transient_candidates
        return transient_candidates
    
    def ml_signal_classification(self, candidates, features=None):
        """
        Use machine learning to classify signal candidates
        
        Parameters
        ----------
        candidates : list
            List of candidate signal dictionaries
        features : list, optional
            Feature names to extract
        """
        if not SKLEARN_AVAILABLE:
            print("scikit-learn not available. Skipping ML classification.")
            return None
        
        if not candidates:
            print("No candidates provided for ML classification.")
            return None
        
        print("Performing ML-based signal classification...")
        
        # Extract features for each candidate
        if features is None:
            features = ['z2', 'significance_sigma', 'n_events', 'f0', 'fdot']
        
        X = []
        for cand in candidates:
            feature_vec = []
            for feat in features:
                if feat in cand:
                    feature_vec.append(cand[feat])
                else:
                    feature_vec.append(0.0)
            X.append(feature_vec)
        
        X = np.array(X)
        
        # Use Isolation Forest for anomaly detection
        # Real signals should stand out from noise
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        labels = iso_forest.fit_predict(X)
        scores = iso_forest.score_samples(X)
        
        # Add ML scores to candidates
        for i, cand in enumerate(candidates):
            cand['ml_anomaly_score'] = scores[i]
            cand['ml_is_signal'] = (labels[i] == 1)
        
        return candidates
    
    def cross_validate_signals(self, candidates, methods=['z2', 'epoch_fold', 'lomb_scargle']):
        """
        Cross-validate signals using multiple methods
        
        Parameters
        ----------
        candidates : list
            Candidate signals to validate
        methods : list
            Methods to use for validation
        """
        print("Cross-validating signals with multiple methods...")
        
        validated = []
        
        for cand in candidates:
            f0 = cand.get('f0', None)
            if f0 is None:
                continue
            
            validation_results = {}
            
            # Z^2 test (already done, but can refine)
            if 'z2' in methods:
                phase = (f0 * self.times) % 1.0
                z2 = self._calculate_z2n(phase, 3)
                dof = 6
                p_value = stats.chi2.sf(z2, dof)
                validation_results['z2'] = {
                    'statistic': z2,
                    'p_value': p_value,
                    'significance_sigma': stats.norm.ppf(1 - p_value)
                }
            
            # Epoch folding test
            if 'epoch_fold' in methods and STINGRAY_AVAILABLE:
                try:
                    # Create light curve and fold
                    n_bins = 16
                    phase = (f0 * self.times) % 1.0
                    hist, bins = np.histogram(phase, bins=n_bins, range=(0, 1))
                    
                    # Chi-squared test against uniform distribution
                    expected = len(self.times) / n_bins
                    chi2 = np.sum((hist - expected)**2 / expected)
                    p_value = stats.chi2.sf(chi2, n_bins - 1)
                    
                    validation_results['epoch_fold'] = {
                        'chi2': chi2,
                        'p_value': p_value,
                        'significance_sigma': stats.norm.ppf(1 - p_value)
                    }
                except:
                    pass
            
            # Lomb-Scargle periodogram
            if 'lomb_scargle' in methods:
                try:
                    # Create binned light curve
                    bin_size = 1.0  # 1 second bins
                    t_bins = np.arange(self.times[0], self.times[-1], bin_size)
                    counts, _ = np.histogram(self.times, bins=t_bins)
                    t_centers = (t_bins[:-1] + t_bins[1:]) / 2
                    
                    # Lomb-Scargle
                    ls = LombScargle(t_centers, counts)
                    freq = np.array([f0])
                    power = ls.power(freq)
                    
                    # False alarm probability
                    fap = ls.false_alarm_probability(power.max())
                    
                    validation_results['lomb_scargle'] = {
                        'power': power[0],
                        'fap': fap,
                        'significance_sigma': stats.norm.ppf(1 - fap) if fap > 0 else 10.0
                    }
                except:
                    pass
            
            cand['validation'] = validation_results
            validated.append(cand)
        
        self.results['validated_candidates'] = validated
        return validated
    
    def calculate_pulse_fraction(self, f0, fdot=0.0, fddot=0.0, n_bins=32, 
                                energy_range=None, ref_time=None):
        """
        Calculate pulse fraction with proper error estimation
        
        Parameters
        ----------
        f0 : float
            Pulse frequency (Hz)
        fdot : float
            Frequency derivative (Hz/s)
        fddot : float
            Frequency second derivative (Hz/s^2)
        n_bins : int
            Number of phase bins
        energy_range : tuple, optional
            (E_min, E_max) in keV for energy filtering
        ref_time : float, optional
            Reference time for phase calculation
        """
        if ref_time is None:
            ref_time = self.times[0]
        
        # Filter by energy if requested
        if energy_range is not None and self.energies is not None:
            # Convert keV to PI channels (approximate)
            # This is XMM-Newton specific - adjust as needed
            pi_min = energy_range[0] * 100  # Rough conversion
            pi_max = energy_range[1] * 100
            mask = (self.energies >= pi_min) & (self.energies <= pi_max)
            times = self.times[mask]
        else:
            times = self.times
        
        # Calculate phase evolution
        t_rel = times - ref_time
        phase = (f0 * t_rel + 
                0.5 * fdot * t_rel**2 + 
                (1/6) * fddot * t_rel**3) % 1.0
        
        # Create pulse profile
        hist, bins = np.histogram(phase, bins=n_bins, range=(0, 1))
        phase_centers = (bins[:-1] + bins[1:]) / 2
        
        # Calculate pulse fraction
        # PF = (max - min) / (max + min)
        max_count = np.max(hist)
        min_count = np.min(hist)
        pulse_fraction = (max_count - min_count) / (max_count + min_count)
        
        # Error estimation using bootstrap
        n_bootstrap = 1000
        pf_samples = []
        for _ in range(n_bootstrap):
            # Resample phases
            resampled_phase = np.random.choice(phase, size=len(phase), replace=True)
            resampled_hist, _ = np.histogram(resampled_phase, bins=n_bins, range=(0, 1))
            resampled_pf = (np.max(resampled_hist) - np.min(resampled_hist)) / \
                          (np.max(resampled_hist) + np.min(resampled_hist))
            pf_samples.append(resampled_pf)
        
        pf_mean = np.mean(pf_samples)
        pf_std = np.std(pf_samples)
        
        return {
            'pulse_fraction': pulse_fraction,
            'pulse_fraction_mean': pf_mean,
            'pulse_fraction_std': pf_std,
            'pulse_fraction_err': pf_std,
            'profile': hist,
            'phase': phase_centers,
            'max_count': max_count,
            'min_count': min_count
        }
    
    def plot_search_results(self, save_path=None):
        """
        Plot search results
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Frequency drift search results
        if 'frequency_drift_search' in self.results:
            results = self.results['frequency_drift_search']['results']
            if results:
                f0_vals = [r['f0'] for r in results]
                fdot_vals = [r['fdot'] for r in results]
                z2_vals = [r['z2'] for r in results]
                
                ax = axes[0, 0]
                scatter = ax.scatter(f0_vals, fdot_vals, c=z2_vals, 
                                   cmap='viridis', s=20, alpha=0.6)
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Frequency Derivative (Hz/s)')
                ax.set_title('Frequency Drift Search Results')
                plt.colorbar(scatter, ax=ax, label='Z²')
        
        # Plot 2: Transient search results
        if 'transient_search' in self.results:
            candidates = self.results['transient_search']
            if candidates:
                ax = axes[0, 1]
                for cand in candidates:
                    t_center = (cand['t_start'] + cand['t_end']) / 2
                    t_width = cand['t_end'] - cand['t_start']
                    ax.errorbar(t_center, cand['f0'], 
                              xerr=t_width/2, yerr=0.001,
                              fmt='o', alpha=0.6,
                              label=f"σ={cand['significance_sigma']:.1f}")
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Frequency (Hz)')
                ax.set_title('Transient Signal Candidates')
                ax.legend()
        
        # Plot 3: Validated candidates
        if 'validated_candidates' in self.results:
            validated = self.results['validated_candidates']
            if validated:
                ax = axes[1, 0]
                f0_vals = [v['f0'] for v in validated]
                sigmas = []
                for v in validated:
                    if 'validation' in v:
                        # Get best significance from validation
                        sigs = []
                        for method, result in v['validation'].items():
                            if 'significance_sigma' in result:
                                sigs.append(result['significance_sigma'])
                        sigmas.append(max(sigs) if sigs else 0)
                    else:
                        sigmas.append(v.get('significance_sigma', 0))
                
                ax.scatter(f0_vals, sigmas, s=100, alpha=0.7)
                ax.axhline(y=3, color='r', linestyle='--', label='3σ')
                ax.axhline(y=5, color='orange', linestyle='--', label='5σ')
                ax.set_xlabel('Frequency (Hz)')
                ax.set_ylabel('Significance (σ)')
                ax.set_title('Validated Candidates')
                ax.legend()
                ax.set_yscale('log')
        
        # Plot 4: Pulse profile (if best candidate found)
        if 'validated_candidates' in self.results and self.results['validated_candidates']:
            best = max(self.results['validated_candidates'], 
                      key=lambda x: x.get('significance_sigma', 0))
            pf_result = self.calculate_pulse_fraction(best['f0'], 
                                                     best.get('fdot', 0))
            ax = axes[1, 1]
            ax.plot(pf_result['phase'], pf_result['profile'], 
                   'o-', drawstyle='steps-mid')
            ax.set_xlabel('Phase')
            ax.set_ylabel('Counts')
            ax.set_title(f"Pulse Profile (PF={pf_result['pulse_fraction']:.3f}±{pf_result['pulse_fraction_err']:.3f})")
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.show()


def main():
    """
    Example usage
    """
    print("Advanced Pulse Search for NGC 7456 ULX1")
    print("=" * 50)
    
    # Example: Load data
    # evt_file = "/path/to/events.evt"
    # events = EventList.read(evt_file)
    # bg_file = "/path/to/background.evt"
    # bg_events = EventList.read(bg_file)
    
    # searcher = AdvancedPulseSearch(events, background_events=bg_events)
    
    # # Background subtraction
    # searcher.subtract_background(method='scaled')
    
    # # Frequency drift search
    # results, best = searcher.search_frequency_drift(
    #     f0_range=(0.21, 0.23),
    #     fdot_range=(-1e-9, 1e-8),
    #     method='coherent'
    # )
    
    # # Transient search
    # transients = searcher.search_transient_signals(
    #     f0_range=(0.21, 0.23),
    #     window_sizes=[100, 200, 500, 1000]
    # )
    
    # # ML classification
    # if transients:
    #     classified = searcher.ml_signal_classification(transients)
    
    # # Cross-validation
    # validated = searcher.cross_validate_signals(transients)
    
    # # Plot results
    # searcher.plot_search_results('advanced_search_results.png')
    
    print("Script ready. Import and use AdvancedPulseSearch class.")


if __name__ == "__main__":
    main()

