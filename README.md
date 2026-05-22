# NGC 7456 ULX-1: Coherent Pulsation Search & Significance Assessment

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Scripts for detecting and assessing the significance of coherent pulsations in the ultraluminous X-ray source (ULX) NGC 7456 ULX-1, using data from *XMM-Newton*.

The pipeline consists of three stages:

1. **PSO search** — particle swarm optimisation over binary orbital parameters to find the best pulsar signal
2. **MCMC noise simulation** — Monte Carlo simulation under the null hypothesis to estimate global false-alarm probability (FAP)
3. **GEV extrapolation** — generalised extreme-value (GEV) fitting to the tail of the null distribution for robust significance assessment

---

## Directory structure

```
.
├── pso_scripts/          # PSO orbital parameter search & pulsar detection
├── mcmc_noise_sim/       # MCMC noise simulation & FAP estimation
├── gev_extrapolation/    # GEV tail fitting & paper-quality figures
└── README.md
```

---

## 1. PSO scripts — Pulsar signal search

Particle swarm optimisation over the 5-dimensional parameter space
(a sin *i*, P<sub>orb</sub>, T<sub>asc</sub>, ν, ν̇) to maximise the
pulsed detection statistic (Leahy power, Z²<sub>n</sub>, or H-test).

### Core search

| Script | Description |
|---|---|
| `orbit_pso_search.py` | PSO search maximising Leahy power |
| `orbit_pso_htest.py` | PSO search using the H-test statistic |
| `orbit_pso_zsearch.py` | PSO search using the Z²<sub>n</sub> statistic |
| `orbit_pso_search_lc.py` | PSO search driven by light-curve features |
| `orbit_pso_sweep.py` | 1-D / 2-D parameter sweeps with PSO refinement |
| `orbit_pso_heatmap.py` | PSO followed by local heatmap around the best-fit |
| `multi_region_pso_search.py` | Multi-region PSO over several frequency / fdot windows |
| `grid_search_htest.py` | Brute-force grid search with H-test |
| `orbit_mcmc_search.py` | MCMC (emcee) around the PSO solution for parameter uncertainties |

### Visualisation & utilities

| Script | Description |
|---|---|
| `plot_pso_heatmap.py` | 2-D heatmap of PSO particles in (P<sub>orb</sub>, a sin *i*) |
| `plot_banana_htest.py` | Profiled "banana" plot (Leahy / H-test vs f, fdot) |
| `plot_real_pso_banana.py` | Banana plot overlaid with real PSO particle positions |
| `plot_multi_region_results.py` | Summary plots for multi-region PSO results |
| `generate_pso_figs.py` | Batch figure generation from PSO output |
| `orbit_2d_heatmap.py` | Generic 2-D heatmap for orbit parameters |
| `orbit_leahy_map.py` | Leahy power map over orbit parameters |
| `orbit_power_map.py` | Power spectrum map after orbit correction |
| `pint_pso_timing.py` | Pintore-style PSO timing analysis |

### Run scripts

| Script | Description |
|---|---|
| `run_pso_grid.py` | Launch grid-based PSO search |
| `run_pintore_style_pso.py` | Pintore-style PSO with profiled search |
| `run_pintore_style_pso_checkpoint.py` | As above, with checkpoint / resume |
| `run_pintore_style_pso_phase_checkpoint.py` | Phase-targeted PSO with checkpoint |
| `run_real_pso_paper_bounds.py` | PSO with paper-defined parameter bounds |
| `run_advanced_search.py` | Advanced multi-stage search pipeline |
| `advanced_pulse_search.py` | Full-featured pulse search wrapper |
| `run_phase_pso_ensemble_2023.sh` | Shell launcher — phase ensemble PSO (2023 data) |
| `run_wide_banana_ensemble.sh` | Shell launcher — wide-orbit banana ensemble |
| `run_wide_orbit_phase_pso_2023.sh` | Shell launcher — wide-orbit phase PSO (2023 data) |

---

## 2. MCMC noise simulation — FAP estimation

Monte Carlo simulation of the **full search pipeline** on noise-only event lists
to build the null distribution of the maximum detection statistic. This yields the
global false-alarm probability without any trial-factor approximation.

### Core pipeline

| Script | Description |
|---|---|
| `orbit_noise_sim.py` | Main MC engine: draws noise times → runs PSO → records max statistic. Supports both PSO-mode and fixed-grid mode. Includes built-in GEV fitting via `scipy.stats.genextreme`. |
| `orbit_noise_sim_pso_checkpoint.py` | PSO-mode variant with periodic checkpoint saves (resumable). Used for large simulations (10⁴–10⁶ trials). |
| `analyze_noise_sims.py` | Quick analysis of `.npz` output from the noise simulation |
| `mcmc_analysis.py` | MCMC analysis of B-field / ṁ curves with parameter uncertainties |

### Run scripts (shell launchers)

| Script | N<sub>sim</sub> | Configuration |
|---|---|---|
| `run_1k_serial_test.sh` | 1,000 | Serial, for testing |
| `run_50k_checkpoint.sh` | 50,000 | PSO checkpoint mode, GEV bootstrap |
| `run_1e6_checkpoint.sh` | 1,000,000 | Full PSO mode, 64 workers |
| `run_1e6_fast.sh` | 1,000,000 | Reduced PSO iterations (faster) |
| `run_1e6_optimized.sh` | 1,000,000 | Optimised chunk / worker balance |
| `run_1e6_debug.sh` | 1,000,000 | Debug mode with extra logging |
| `run_1e6_sim.sh` | 1,000,000 | Original (non-PSO) mode |
| `run_fap_mc_fast.sh` | — | Fast FAP MC with H-test |
| `run_fap_mc_balanced.sh` | — | Balanced worker / chunk config |
| `run_evt_fap.sh` | — | EVT-based FAP estimation |
| `run_50k_serial.sh` | 50,000 | Serial execution (no multiprocessing) |

### Supporting docs

| File | Content |
|---|---|
| `CHECKPOINT_MODE_EXPLANATION.md` | How checkpoint / resume works |
| `PSO_CHECKPOINT_USAGE.md` | PSO checkpoint usage guide |
| `EVT_FAP_METHOD.md` | Extreme-value theory FAP method |
| `chunk_vs_worker_explanation.md` | Chunk size vs. worker count trade-offs |
| `swarm_vs_chunk_explanation.md` | PSO swarm size vs. chunk size |
| `optimization_guide.md` | Performance tuning guide |
| `ACCELERATION_GUIDE.md` | Acceleration search guide |
| `REVIEWER_RESPONSE.md` | Responses to reviewer comments |
| `TEST_SPEEDUP_USAGE.md` | Speed benchmark tool usage |
| `WORKER_DEBUG_SUMMARY.md` | Worker debugging notes |

---

## 3. GEV extrapolation

Generalised extreme-value distribution fitting to the tail of the null distribution,
following Süveges (2014). Produces publication-quality figures.

| Script | Description |
|---|---|
| `analyze_fap_mc.py` | Main GEV analysis: loads `.npz` → fits GEV → plots paper-style tail comparison. Supports bootstrap confidence bands, empirical vs. GEV overlay, and multiple plot styles. |
| `suveges2014_evt_periodogram.txt` | Example periodogram output (Süveges 2014 format) |
| `Süveges - 2014 - ...pdf` | Reference: Süveges (2014), MNRAS, extreme-value modelling for periodogram peaks |

### Usage

```bash
# Basic GEV tail plot
python analyze_fap_mc.py --npz fap_mc_2023_H_test.npz --outdir plots --gev --paper-style

# GEV with bootstrap uncertainty band
python analyze_fap_mc.py --npz fap_mc_50k_checkpoint.npz --gev --gev-bootstrap 1000 --paper-style

# Quick preview (first 5000 stats only)
python analyze_fap_mc.py --npz fap_mc_2e6_pso_checkpoint.npz --gev --paper-style --max-stats 5000
```

GEV fitting uses `scipy.stats.genextreme` (also called internally by `orbit_noise_sim.py` and `orbit_noise_sim_pso_checkpoint.py` when `--evt-fit gev` is passed).

---

## Dependencies

```
python >= 3.9
numpy
scipy
matplotlib
astropy
emcee          # for orbit_mcmc_search.py
tqdm           # optional, progress bars
```

Install with:

```bash
pip install numpy scipy matplotlib astropy emcee tqdm
```

---

## Data

The scripts expect *XMM-Newton* event files ( `.evt` ) with barycentered photon arrival times. Example data paths are embedded in the scripts and can be overridden via command-line arguments. Energy filtering is applied via the `PI` column (default: 200–12000 eV).

---

## Typical workflow

1. **Search for the signal**
   ```bash
   python orbit_pso_htest.py --epoch 2023 --maxharm 3
   ```
   Reports the best-fit orbital parameters and local p-value.

2. **Estimate global FAP via MC simulation**
   ```bash
   bash run_50k_checkpoint.sh
   ```
   Produces a `.npz` file containing simulated maxima under the null.

3. **Fit GEV and make the paper tail plot**
   ```bash
   python analyze_fap_mc.py --npz fap_mc_50k_checkpoint.npz --gev --gev-bootstrap 1000 --paper-style
   ```
   Yields the final significance assessment.

---

## Citation

If you use these scripts in your research, please cite the associated paper (in preparation) and:

- Süveges, M. 2014, MNRAS, 440, 2099 — for the GEV significance method
- Kennedy & Eberhart (1995) — for the PSO algorithm

---

## License

MIT
