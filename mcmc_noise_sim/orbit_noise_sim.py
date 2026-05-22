"""
Empirical (Monte Carlo) *global* false-alarm probability (FAP) for the
orbit-demodulation coherent pulsation search.

Core idea
---------
Reproduce the *same* search pipeline on noise-only event lists:

  draw noise times under a chosen null model -> run PSO over
  (a1, Porb, Tasc, nu, nudot) -> record the maximum detection statistic
  (Z^2_n, max over nharm, or H-test).

This yields the global null distribution of the *search maximum*, hence
the global FAP without any trial-factor approximation.

FAP estimator (add-one smoothing)
---------------------------------
    FAP = (1 + #{stat_sim >= stat_obs}) / (1 + Nsim)
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.stats import genextreme  # type: ignore

try:
    from tqdm import tqdm  # type: ignore
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(kwargs.get("total", 0))

LOGGER = logging.getLogger("orbit_noise_sim")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)


def load_events(path: Path, emin: float, emax: float) -> tuple[np.ndarray, np.ndarray]:
    """Return photon times and GTIs filtered by PI band."""
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            energies = np.asarray(events["PI"], dtype=np.float64)
            mask_pi = (energies >= emin) & (energies <= emax)
            times = times[mask_pi]
        gti = (
            np.asarray(hdul["GTI"].data, dtype=np.float64)
            if "GTI" in hdul
            else np.array([[times.min(), times.max()]])
        )
    return np.sort(times), gti


def correct_times_circular(times: np.ndarray, a1: float, pb: float, tasc: float) -> np.ndarray:
    phase = 2.0 * np.pi * (times - tasc) / pb
    delay = a1 * np.sin(phase)
    return times - delay


def apply_fdot(times: np.ndarray, freq: float, fdot: float, tref: float | None = None) -> np.ndarray:
    """
    Timing correction approximation used in the existing search scripts.

    Note: This is not the only way to handle fdot (a phase model is more direct),
    but we keep this form to match the current pipeline for apples-to-apples MC.
    """
    if abs(fdot) < 1e-16:
        return times
    if tref is None:
        tref = float(times.min())
    dt = times - float(tref)
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt**2


def _z2_from_phi(phi_rad: np.ndarray, nharm: int) -> float:
    """Compute Z^2_n given base harmonic phases (in radians)."""
    n = int(phi_rad.size)
    if n <= 0:
        return 0.0
    nh = max(int(nharm), 1)
    e1 = np.exp(1j * phi_rad)
    ek = e1.copy()
    ssum = 0.0
    for _k in range(1, nh + 1):
        c = float(ek.real.sum())
        s = float(ek.imag.sum())
        ssum += c * c + s * s
        ek *= e1
    return 2.0 * ssum / n


def z2_n_power(times: np.ndarray, freq: float, nharm: int) -> float:
    """Z^2_n at a single trial frequency for event data (Buccheri+ 1983)."""
    if times.size == 0:
        return 0.0
    # Keep phases well-scaled to avoid huge angles:
    phi = 2.0 * np.pi * ((float(freq) * times) % 1.0)
    return _z2_from_phi(phi, nharm=int(nharm))


def h_test(times: np.ndarray, freq: float, mmax: int = 20) -> tuple[float, int, float]:
    """
    H-test (de Jager et al.).

        H = max_{1<=m<=mmax} ( Z^2_m - 4(m-1) )

    Returns (H, m_best, Z2m_best).
    """
    n = int(times.size)
    if n <= 0:
        return 0.0, 1, 0.0
    phi = 2.0 * np.pi * ((float(freq) * times) % 1.0)
    e1 = np.exp(1j * phi)
    ek = e1.copy()
    ssum = 0.0
    best_h = -np.inf
    best_m = 1
    best_z = 0.0
    mm = max(int(mmax), 1)
    for m in range(1, mm + 1):
        c = float(ek.real.sum())
        s = float(ek.imag.sum())
        ssum += c * c + s * s
        z2m = 2.0 * ssum / n
        h = z2m - 4.0 * (m - 1)
        if h > best_h:
            best_h = h
            best_m = m
            best_z = z2m
        ek *= e1
    if not np.isfinite(best_h):
        best_h = 0.0
    return float(best_h), int(best_m), float(best_z)


def draw_noise_times_uniform_gti(gti: np.ndarray, n_events: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `n_events` arrival times uniformly within the GTIs."""
    lengths = gti[:, 1] - gti[:, 0]
    weights = lengths / lengths.sum()
    gti_choices = rng.choice(len(gti), size=n_events, p=weights)
    u = rng.random(n_events)
    return gti[gti_choices, 0] + u * (lengths[gti_choices])


def build_piecewise_rate(times: np.ndarray, gti: np.ndarray, bin_s: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a piecewise-constant rate model from the real event list.

    For each GTI: histogram in bins of size `bin_s`, with probability proportional to
    counts per bin (plus a small epsilon to avoid zero-prob bins).

    Returns:
      - bins_lr: array of [left,right] for each bin
      - cdf: cumulative probability for inverse-CDF sampling
    """
    if bin_s <= 0:
        raise ValueError("bin_s must be > 0")

    bins_lr: list[tuple[float, float]] = []
    weights: list[float] = []
    eps = 1e-6
    for t0, t1 in np.asarray(gti, dtype=float):
        if not np.isfinite(t0 + t1) or t1 <= t0:
            continue
        nb = max(int(np.ceil((t1 - t0) / float(bin_s))), 1)
        edges = t0 + float(bin_s) * np.arange(nb + 1, dtype=float)
        edges[-1] = t1
        # counts in [edge_i, edge_{i+1})
        sel = (times >= t0) & (times < t1)
        counts, _ = np.histogram(times[sel], bins=edges)
        w = counts.astype(np.float64) + eps
        for i in range(len(w)):
            bins_lr.append((float(edges[i]), float(edges[i + 1])))
            weights.append(float(w[i]))

    if len(weights) == 0:
        # Fallback to uniform over GTI if something went wrong.
        bins_lr = [(float(gti[0, 0]), float(gti[0, 1]))]
        weights = [1.0]

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = w_arr / w_arr.sum()
    cdf = np.cumsum(w_arr)
    return np.asarray(bins_lr, dtype=np.float64), cdf


def draw_noise_times_piecewise(
    bins_lr: np.ndarray, cdf: np.ndarray, n_events: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample times from a piecewise-constant rate model using inverse CDF."""
    u = rng.random(int(n_events))
    idx = np.searchsorted(cdf, u, side="right")
    idx = np.clip(idx, 0, len(cdf) - 1)
    left = bins_lr[idx, 0]
    right = bins_lr[idx, 1]
    return left + (right - left) * rng.random(int(n_events))


@dataclass
class PSOConfig:
    a1_min: float
    a1_max: float
    pb_min: float
    pb_max: float
    tasc_min: float
    tasc_max: float
    freq_min: float
    freq_max: float
    fdot_min: float
    fdot_max: float
    swarm_size: int
    n_iter: int
    w_inertia: float
    c1: float
    c2: float
    # Statistic configuration
    statistic: str = "leahy"  # leahy|z2|maxz2|h
    nharm: int = 1  # used by z2
    nharm_list: tuple[int, ...] = (1, 2, 3)  # used by maxz2
    h_mmax: int = 20  # used by h
    tref: float | None = None  # reference epoch for fdot correction (optional)
    log_every: int = 0  # if >0, log best-so-far every N PSO iterations
    initial_guess: np.ndarray | None = None


def project_bounds(vec: np.ndarray, cfg: PSOConfig) -> np.ndarray:
    vec[0] = np.clip(vec[0], cfg.a1_min, cfg.a1_max)
    vec[1] = np.clip(vec[1], cfg.pb_min, cfg.pb_max)
    vec[2] = np.clip(vec[2], cfg.tasc_min, cfg.tasc_max)
    vec[3] = np.clip(vec[3], cfg.freq_min, cfg.freq_max)
    vec[4] = np.clip(vec[4], cfg.fdot_min, cfg.fdot_max)
    return vec


def eval_stat(times: np.ndarray, params: np.ndarray, cfg: PSOConfig) -> tuple[float, int]:
    """
    Evaluate detection statistic for given parameters.

    Returns:
      - stat: value to maximize
      - aux: best harmonic number (H-test returns m_best; z2 returns nharm; leahy returns 1)
    """
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot, tref=cfg.tref)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())

    stat_name = str(cfg.statistic).lower()
    if stat_name == "leahy":
        return float(z2_n_power(t_corr, float(freq), 1)), 1
    if stat_name == "z2":
        nh = max(int(cfg.nharm), 1)
        return float(z2_n_power(t_corr, float(freq), nh)), nh
    if stat_name == "maxz2":
        best = -np.inf
        best_n = 1
        for nh in tuple(int(x) for x in cfg.nharm_list):
            nh = max(nh, 1)
            z = float(z2_n_power(t_corr, float(freq), nh))
            if z > best:
                best = z
                best_n = nh
        if not np.isfinite(best):
            best = 0.0
        return float(best), int(best_n)
    if stat_name == "h":
        hval, m_best, _zbest = h_test(t_corr, float(freq), mmax=int(cfg.h_mmax))
        return float(hval), int(m_best)
    raise ValueError(f"Unknown statistic: {cfg.statistic!r}")


def _clip_params_to_bounds(params: np.ndarray, cfg: PSOConfig) -> np.ndarray:
    """Clip a candidate parameter vector to the configured search bounds."""
    v = np.asarray(params, dtype=float).copy()
    return project_bounds(v, cfg)


def objective(params: np.ndarray, times: np.ndarray, cfg: PSOConfig) -> float:
    stat, _aux = eval_stat(times, params, cfg)
    return -stat  # PSO minimizes


def run_pso(times: np.ndarray, cfg: PSOConfig, rng: np.random.Generator, log_progress: bool = False) -> tuple[float, np.ndarray, int]:
    dim = 5
    positions = np.zeros((cfg.swarm_size, dim))
    positions[:, 0] = rng.uniform(cfg.a1_min, cfg.a1_max, cfg.swarm_size)
    positions[:, 1] = rng.uniform(cfg.pb_min, cfg.pb_max, cfg.swarm_size)
    positions[:, 2] = rng.uniform(cfg.tasc_min, cfg.tasc_max, cfg.swarm_size)
    positions[:, 3] = rng.uniform(cfg.freq_min, cfg.freq_max, cfg.swarm_size)
    positions[:, 4] = rng.uniform(cfg.fdot_min, cfg.fdot_max, cfg.swarm_size)
    initial_guess = None
    if cfg.initial_guess is not None:
        initial_guess = np.asarray(cfg.initial_guess, dtype=float)
        positions[0] = project_bounds(initial_guess.copy(), cfg)
    velocities = np.zeros_like(positions)

    pbest_pos = positions.copy()
    pbest_val = np.array([objective(pos, times, cfg) for pos in positions])
    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]
    gbest_aux = 1
    
    if log_progress:
        import os
        pid = os.getpid()
        stat_init, _ = eval_stat(times, gbest_pos, cfg)
        LOGGER.debug("[PID %d] PSO started: init stat=%.3f", pid, stat_init)

    for it in range(cfg.n_iter):
        r1 = rng.random((cfg.swarm_size, dim))
        r2 = rng.random((cfg.swarm_size, dim))
        velocities = (
            cfg.w_inertia * velocities
            + cfg.c1 * r1 * (pbest_pos - positions)
            + cfg.c2 * r2 * (gbest_pos - positions)
        )
        positions = positions + velocities
        for i in range(cfg.swarm_size):
            project_bounds(positions[i], cfg)
        for i in range(cfg.swarm_size):
            val = objective(positions[i], times, cfg)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = positions[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = positions[i].copy()
                    # keep aux in sync with the best position
                    stat, aux = eval_stat(times, gbest_pos, cfg)
                    gbest_aux = int(aux)
        if cfg.log_every and ((it + 1) % int(cfg.log_every) == 0):
            stat_now, aux_now = eval_stat(times, gbest_pos, cfg)
            LOGGER.info(
                "PSO iter %d/%d: best stat=%.3f aux=%s (a1=%.3f, Porb=%.3f, Tasc=%.3f, f=%.9f, fdot=%.3e)",
                it + 1,
                int(cfg.n_iter),
                float(stat_now),
                str(int(aux_now)),
                float(gbest_pos[0]),
                float(gbest_pos[1]),
                float(gbest_pos[2]),
                float(gbest_pos[3]),
                float(gbest_pos[4]),
            )
        elif log_progress and ((it + 1) % max(1, cfg.n_iter // 10) == 0):
            # 每10%进度输出一次（仅在debug模式）
            stat_now, aux_now = eval_stat(times, gbest_pos, cfg)
            import os
            pid = os.getpid()
            LOGGER.debug("[PID %d] PSO iter %d/%d: best stat=%.3f", pid, it + 1, cfg.n_iter, float(stat_now))
    best_stat = -gbest_val
    # ensure aux is consistent even if best found at init
    if not np.isfinite(gbest_aux) or gbest_aux <= 0:
        _stat, aux = eval_stat(times, gbest_pos, cfg)
        gbest_aux = int(aux)
    return float(best_stat), gbest_pos.copy(), int(gbest_aux)


def _simulate_chunk(
    seeds: np.ndarray,
    gti: np.ndarray,
    n_events: int,
    mode: str,
    fixed_params: dict,
    pso_cfg_payload: dict | None,
    null_model: str,
    bins_lr: np.ndarray | None,
    cdf: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Simulate a batch of noise realizations (helper for parallel execution)."""
    import os
    import time
    chunk_start = time.time()
    pid = os.getpid()
    
    stats = np.zeros(len(seeds))
    pvals = np.zeros(len(seeds))
    aux = np.zeros(len(seeds), dtype=int)
    best_params = np.zeros((len(seeds), 5)) if mode == "pso" else None
    cfg: PSOConfig | None = None
    if pso_cfg_payload is not None:
        # nharm_list arrives as list -> normalize to tuple[int,...]
        payload = dict(pso_cfg_payload)
        if "nharm_list" in payload and payload["nharm_list"] is not None:
            payload["nharm_list"] = tuple(int(x) for x in payload["nharm_list"])
        cfg = PSOConfig(**payload)
        if cfg.initial_guess is not None:
            cfg.initial_guess = np.asarray(cfg.initial_guess, dtype=float)
    
    LOGGER.debug("[PID %d] Processing chunk of %d simulations (mode=%s)", pid, len(seeds), mode)
    
    # 检查是否需要PSO debug日志
    import os
    pso_debug = os.environ.get("PSO_DEBUG", "0") == "1"
    
    for idx, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        if null_model == "uniform":
            mock_times = draw_noise_times_uniform_gti(gti, n_events, rng)
        elif null_model == "piecewise":
            if bins_lr is None or cdf is None:
                raise ValueError("piecewise null requested but bins_lr/cdf missing")
            mock_times = draw_noise_times_piecewise(bins_lr, cdf, n_events, rng)
        else:
            raise ValueError(f"Unknown null model: {null_model}")
        mock_times.sort()
        if mode == "single":
            t_corr = correct_times_circular(
                mock_times,
                fixed_params["a1"],
                fixed_params["porb"],
                fixed_params["tasc"],
            )
            t_corr = apply_fdot(
                t_corr,
                fixed_params["freq"],
                fixed_params["fdot"],
                tref=fixed_params.get("tref", None),
            )
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            # For single mode, statistic is implicitly "leahy" (Z^2_1) unless specified
            # by a PSO config; we keep compatibility with existing usage.
            stat = float(z2_n_power(t_corr, float(fixed_params["freq"]), 1))
            stats[idx] = stat
            aux[idx] = 1
            pvals[idx] = np.exp(-0.5 * stat)
            if best_params is not None:
                best_params[idx] = np.array(
                    [
                        fixed_params["a1"],
                        fixed_params["porb"],
                        fixed_params["tasc"],
                        fixed_params["freq"],
                        fixed_params["fdot"],
                    ]
                )
        else:
            assert cfg is not None
            stat, best_vec, best_aux = run_pso(mock_times, cfg, rng, log_progress=pso_debug)
            stats[idx] = stat
            aux[idx] = int(best_aux)
            if pso_debug and idx == 0:  # 第一个模拟输出详细信息
                LOGGER.debug("[PID %d] First sim completed: stat=%.3f", pid, float(stat))
            # local p-value proxy (chi2_2 tail) is only exact for Z^2_1 and not for H/maxZ2,
            # but we keep it for quick diagnostics; global FAP uses the MC distribution anyway.
            pvals[idx] = np.exp(-0.5 * stat)
            best_params[idx] = best_vec
    
    chunk_elapsed = time.time() - chunk_start
    LOGGER.debug(
        "[PID %d] Chunk completed: %d sims in %.2f s (%.2f sim/s), "
        "stats range=[%.2f, %.2f]",
        pid, len(seeds), chunk_elapsed, len(seeds) / chunk_elapsed if chunk_elapsed > 0 else 0,
        float(stats.min()), float(stats.max())
    )
    return stats, pvals, best_params, aux


def simulate_noise(
    n_iter: int,
    times: np.ndarray,
    gti: np.ndarray,
    mode: str,
    seed: int,
    fixed_params: dict,
    pso_cfg: PSOConfig | None,
    n_workers: int,
    chunk_size: int = 20,
    null_model: str = "uniform",
    bins_lr: np.ndarray | None = None,
    cdf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Return arrays of simulated statistics, p-values, best-fit params, and aux (best harmonic)."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**63 - 1, size=n_iter, dtype=np.int64)
    n_events = times.size
    payload = asdict(pso_cfg) if pso_cfg is not None else None
    if payload is not None:
        # Make payload JSON/pickle-friendly:
        if payload.get("initial_guess", None) is not None:
            payload["initial_guess"] = np.asarray(payload["initial_guess"], dtype=float).tolist()
        if payload.get("nharm_list", None) is not None:
            payload["nharm_list"] = [int(x) for x in payload["nharm_list"]]

    chunks = [
        seeds[i : i + chunk_size]
        for i in range(0, n_iter, chunk_size)
    ]
    # Avoid spawning more worker processes than tasks (huge overhead for small nsim).
    effective_workers = int(max(1, min(int(n_workers), len(chunks))))
    
    # Log worker configuration for debugging
    LOGGER.info(
        "Parallel configuration: n_iter=%d, chunk_size=%d, n_workers=%d -> "
        "chunks=%d, effective_workers=%d",
        n_iter, chunk_size, n_workers, len(chunks), effective_workers
    )
    if len(chunks) < n_workers:
        LOGGER.warning(
            "Chunks (%d) < requested workers (%d). Consider increasing chunk_size "
            "or reducing n_workers to avoid overhead.",
            len(chunks), n_workers
        )

    stats_list = []
    pvals_list = []
    best_list = [] if mode == "pso" else None
    aux_list = []

    desc = "Noise sims (pso)" if mode == "pso" else "Noise sims (single)"
    total = n_iter

    if effective_workers <= 1:
        with tqdm(total=total, desc=desc, unit="sim") as pbar:
            for chunk in chunks:
                res = _simulate_chunk(
                    chunk,
                    gti,
                    n_events,
                    mode,
                    fixed_params,
                    payload,
                    null_model,
                    bins_lr,
                    cdf,
                )
                stats_list.append(res[0])
                pvals_list.append(res[1])
                if best_list is not None:
                    best_list.append(res[2])
                aux_list.append(res[3])
                pbar.update(len(chunk))
    else:
        LOGGER.info("Starting parallel execution with %d workers...", effective_workers)
        import time
        start_time = time.time()
        with ProcessPoolExecutor(max_workers=effective_workers) as pool, tqdm(
            total=total, desc=desc, unit="sim"
        ) as pbar:
            futures = {
                pool.submit(
                    _simulate_chunk,
                    chunk,
                    gti,
                    n_events,
                    mode,
                    fixed_params,
                    payload,
                    null_model,
                    bins_lr,
                    cdf,
                ): len(chunk)
                for chunk in chunks
            }
            LOGGER.info("Submitted %d tasks to process pool", len(futures))
            completed = 0
            for future in as_completed(futures):
                chunk_len = futures[future]
                try:
                    res = future.result()
                    stats_list.append(res[0])
                    pvals_list.append(res[1])
                    if best_list is not None:
                        best_list.append(res[2])
                    aux_list.append(res[3])
                    pbar.update(chunk_len)
                    completed += 1
                    if completed % max(1, len(chunks) // 10) == 0:
                        elapsed = time.time() - start_time
                        rate = completed / elapsed if elapsed > 0 else 0
                        LOGGER.debug(
                            "Progress: %d/%d chunks completed (%.1f%%), "
                            "rate=%.2f chunks/s",
                            completed, len(chunks), 100 * completed / len(chunks), rate
                        )
                except Exception as e:
                    LOGGER.error("Chunk processing failed: %s", e, exc_info=True)
                    raise
        elapsed_total = time.time() - start_time
        LOGGER.info(
            "Parallel execution completed: %d chunks in %.1f seconds (%.2f chunks/s)",
            len(chunks), elapsed_total, len(chunks) / elapsed_total if elapsed_total > 0 else 0
        )

    stats = np.concatenate(stats_list)
    pvals = np.concatenate(pvals_list)
    best_params = np.concatenate(best_list) if best_list is not None else None
    aux = np.concatenate(aux_list) if len(aux_list) else np.zeros_like(stats, dtype=int)
    return stats, pvals, best_params, aux


def empirical_fap(stat_obs: float, stat_sims: np.ndarray) -> float:
    k = int(np.sum(stat_sims >= float(stat_obs)))
    return (k + 1.0) / (len(stat_sims) + 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evt", type=Path, required=True, help="Input event file (FITS)")
    parser.add_argument("--emin", type=float, default=300.0, help="Minimum PI channel")
    parser.add_argument("--emax", type=float, default=1200.0, help="Maximum PI channel")
    parser.add_argument("--nsim", type=int, default=2000, help="Number of Monte Carlo trials")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--out", type=Path, default=Path("noise_sims.npz"), help="Output npz file")
    parser.add_argument(
        "--mode",
        choices=("single", "pso"),
        default="pso",
        help="Noise evaluation strategy: fixed parameters or PSO search",
    )
    parser.add_argument(
        "--null",
        choices=("uniform", "piecewise"),
        default="uniform",
        help="Noise null model: uniform-in-GTI or piecewise rate from real light curve",
    )
    parser.add_argument("--rate-bin", type=float, default=800.0, help="Bin size [s] for piecewise null")

    # Single-mode fixed parameters (only used when mode=single)
    parser.add_argument("--freq", type=float, default=np.nan, help="Target spin frequency [Hz] for single mode")
    parser.add_argument("--a1", type=float, default=np.nan, help="Projected semi-major axis [s] for single mode")
    parser.add_argument("--porb", type=float, default=np.nan, help="Orbital period [s] for single mode")
    parser.add_argument("--tasc", type=float, default=np.nan, help="Ascending node epoch [s] for single mode")
    parser.add_argument("--fdot", type=float, default=0.0, help="Frequency derivative [Hz/s] for single mode")
    parser.add_argument("--tref", type=float, default=np.nan, help="Reference epoch [s] for fdot correction (optional)")

    # Statistic configuration (used when mode=pso)
    parser.add_argument(
        "--statistic",
        type=str,
        default="leahy",
        help="Detection statistic: leahy | z2 | maxz2 | h",
    )
    parser.add_argument("--nharm", type=int, default=1, help="Harmonic number for z2")
    parser.add_argument(
        "--nharm-list",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Harmonic numbers for maxz2 (space-separated list)",
    )
    parser.add_argument("--h-mmax", type=int, default=20, help="Maximum harmonic for H-test")

    # PSO bounds / config
    parser.add_argument("--a1-min", type=float, default=10.0)
    parser.add_argument("--a1-max", type=float, default=200.0)
    parser.add_argument("--porb-min", type=float, default=4.0e4)
    parser.add_argument("--porb-max", type=float, default=3.5e5)
    parser.add_argument("--tasc-min", type=float, default=7.99123529e8 - 5.0e5)
    parser.add_argument("--tasc-max", type=float, default=7.99109e8 + 5.0e5)
    parser.add_argument("--freq-min", type=float, default=0.21)
    parser.add_argument("--freq-max", type=float, default=0.23)
    parser.add_argument("--fdot-min", type=float, default=-5.0e-9)
    parser.add_argument("--fdot-max", type=float, default=5.0e-9)
    parser.add_argument("--swarm-size", type=int, default=200)
    parser.add_argument("--pso-iter", type=int, default=2000)
    parser.add_argument("--w-inertia", type=float, default=0.5)
    parser.add_argument("--c1", type=float, default=1.3)
    parser.add_argument("--c2", type=float, default=1.3)
    parser.add_argument(
        "--init-guess",
        type=float,
        nargs=5,
        metavar=("A1", "PORB", "TASC", "FREQ", "FDOT"),
        help="Optional initial PSO particle (5 numbers)",
    )
    parser.add_argument(
        "--obs-best",
        type=float,
        nargs=5,
        default=None,
        metavar=("A1", "PORB", "TASC", "FREQ", "FDOT"),
        help=(
            "Provide an externally obtained best-fit parameter vector for the observed data. "
            "If given, the script will compute stat_obs at this point and will NOT rerun PSO on real data."
        ),
    )
    parser.add_argument(
        "--obs-only",
        action="store_true",
        help="Only evaluate the observed statistic (using --obs-best or PSO on real data) and exit.",
    )
    parser.add_argument(
        "--obs-log-every",
        type=int,
        default=0,
        help="If >0, log best-so-far every N PSO iterations while searching real data.",
    )
    parser.add_argument("--nworkers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--chunk-size", type=int, default=20, help="Simulations per worker task")
    parser.add_argument(
        "--evt-fit",
        choices=("none", "gev"),
        default="none",
        help="Optional EVT tail model for the simulated maxima distribution (Süveges 2014 style).",
    )
    parser.add_argument(
        "--evt-bootstrap",
        type=int,
        default=0,
        help="Bootstrap replicates for EVT fit uncertainty (0 disables).",
    )
    parser.add_argument(
        "--evt-alpha",
        type=float,
        default=0.05,
        help="Two-sided alpha for EVT bootstrap CI (e.g., 0.05 -> 95%% CI).",
    )
    args = parser.parse_args()

    times, gti = load_events(args.evt, args.emin, args.emax)
    LOGGER.info("Loaded %d photons; GTI count=%d", times.size, len(gti))

    bins_lr = None
    cdf = None
    if args.null == "piecewise":
        bins_lr, cdf = build_piecewise_rate(times, gti, bin_s=float(args.rate_bin))
        LOGGER.info("Built piecewise null with %d bins (rate-bin=%.1fs)", len(cdf), float(args.rate_bin))

    tref = None if not np.isfinite(args.tref) else float(args.tref)
    fixed_params = dict(
        a1=float(args.a1),
        porb=float(args.porb),
        tasc=float(args.tasc),
        freq=float(args.freq),
        fdot=float(args.fdot),
        tref=tref,
    )
    pso_cfg = None
    if args.mode == "pso":
        pso_cfg = PSOConfig(
            a1_min=args.a1_min,
            a1_max=args.a1_max,
            pb_min=args.porb_min,
            pb_max=args.porb_max,
            tasc_min=args.tasc_min,
            tasc_max=args.tasc_max,
            freq_min=args.freq_min,
            freq_max=args.freq_max,
            fdot_min=args.fdot_min,
            fdot_max=args.fdot_max,
            swarm_size=args.swarm_size,
            n_iter=args.pso_iter,
            w_inertia=args.w_inertia,
            c1=args.c1,
            c2=args.c2,
            statistic=str(args.statistic).lower(),
            nharm=int(args.nharm),
            nharm_list=tuple(int(x) for x in args.nharm_list),
            h_mmax=int(args.h_mmax),
            tref=tref,
            initial_guess=np.array(args.init_guess) if args.init_guess is not None else None,
        )

    if args.mode == "pso":
        assert pso_cfg is not None
        pso_cfg.log_every = int(args.obs_log_every)
        if args.obs_best is not None:
            # Use a user-supplied best parameter vector and compute the observed statistic there.
            best_obs = np.asarray(args.obs_best, dtype=float)
            best_obs = _clip_params_to_bounds(best_obs, pso_cfg)
            stat_obs, aux_obs = eval_stat(times, best_obs, pso_cfg)
        else:
            # Evaluate the observed best stat by re-running PSO on real data.
            rng0 = np.random.default_rng(int(args.seed) + 12345)
            stat_obs, best_obs, aux_obs = run_pso(times, pso_cfg, rng0, log_progress=False)
        LOGGER.info(
            "Observed: stat_obs=%.3f aux_obs=%s best_obs=(a1=%.3f, Porb=%.3f, Tasc=%.3f, f=%.9f, fdot=%.3e)",
            float(stat_obs),
            str(int(aux_obs)),
            float(best_obs[0]),
            float(best_obs[1]),
            float(best_obs[2]),
            float(best_obs[3]),
            float(best_obs[4]),
        )

        if args.obs_only:
            results = {
                "mode": args.mode,
                "null_model": str(args.null),
                "rate_bin": float(args.rate_bin),
                "tref": (np.nan if tref is None else float(tref)),
                "statistic": str(args.statistic).lower(),
                "nharm": int(args.nharm),
                "nharm_list": np.asarray(args.nharm_list, dtype=int),
                "h_mmax": int(args.h_mmax),
                "emin": args.emin,
                "emax": args.emax,
                "nsim": int(args.nsim),
                "seed": int(args.seed),
                "stat_obs": float(stat_obs),
                "best_obs": best_obs,
                "aux_obs": int(aux_obs),
            }
            np.savez(args.out, **results)
            LOGGER.info("Saved observed-only result to %s", args.out)
            return

    # Now run Monte Carlo noise simulations (can be long).
    stats, pvals, best_params, aux = simulate_noise(
        n_iter=args.nsim,
        times=times,
        gti=gti,
        mode=args.mode,
        seed=args.seed,
        fixed_params=fixed_params,
        pso_cfg=pso_cfg,
        n_workers=max(1, args.nworkers),
        chunk_size=max(1, args.chunk_size),
        null_model=str(args.null),
        bins_lr=bins_lr,
        cdf=cdf,
    )

    results = {
        "stats": stats,
        "pvals": pvals,
        "aux": aux,
        "mode": args.mode,
        "null_model": str(args.null),
        "rate_bin": float(args.rate_bin),
        "tref": (np.nan if tref is None else float(tref)),
        "statistic": str(args.statistic).lower(),
        "nharm": int(args.nharm),
        "nharm_list": np.asarray(args.nharm_list, dtype=int),
        "h_mmax": int(args.h_mmax),
        "emin": args.emin,
        "emax": args.emax,
        "nsim": args.nsim,
        "seed": args.seed,
    }
    if best_params is not None:
        results["best_params"] = best_params
    if args.mode == "pso":
        # stat_obs/best_obs/aux_obs were computed above
        results["stat_obs"] = float(stat_obs)  # type: ignore[name-defined]
        results["best_obs"] = best_obs  # type: ignore[name-defined]
        results["aux_obs"] = int(aux_obs)  # type: ignore[name-defined]
        results["fap_empirical"] = float(empirical_fap(float(stat_obs), stats))  # type: ignore[name-defined]

        if str(args.evt_fit).lower() == "gev":
            # Fit GEV to the simulated *maxima* distribution and extrapolate tail.
            c, loc, scale = genextreme.fit(stats)
            fap_gev = 1.0 - float(genextreme.cdf(float(stat_obs), c, loc=loc, scale=scale))
            results["gev_c"] = float(c)
            results["gev_loc"] = float(loc)
            results["gev_scale"] = float(scale)
            results["fap_gev"] = float(fap_gev)

            b = int(args.evt_bootstrap)
            if b > 0:
                alpha = float(args.evt_alpha)
                alpha = min(max(alpha, 1e-6), 0.5)
                rngb = np.random.default_rng(int(args.seed) + 54321)
                faps = np.zeros(b, dtype=float)
                n = len(stats)
                for i in range(b):
                    samp = stats[rngb.integers(0, n, size=n)]
                    cc, ll, ss = genextreme.fit(samp)
                    faps[i] = 1.0 - float(genextreme.cdf(float(stat_obs), cc, loc=ll, scale=ss))
                lo = float(np.quantile(faps, alpha / 2.0))
                hi = float(np.quantile(faps, 1.0 - alpha / 2.0))
                results["fap_gev_ci_lo"] = lo
                results["fap_gev_ci_hi"] = hi
    np.savez(args.out, **results)

    if args.mode == "pso":
        LOGGER.info(
            "Saved %d simulations to %s | stat_obs=%.3f | max(stat_sim)=%.3f | FAP=%.3e",
            args.nsim,
            args.out,
            float(results["stat_obs"]),
            float(stats.max()),
            float(results["fap_empirical"]),
        )
        if str(args.evt_fit).lower() == "gev":
            msg = f"EVT(GEV) tail: fap_gev={float(results['fap_gev']):.3e}"
            if "fap_gev_ci_lo" in results and "fap_gev_ci_hi" in results:
                msg += f" (CI {float(results['fap_gev_ci_lo']):.3e}..{float(results['fap_gev_ci_hi']):.3e})"
            LOGGER.info("%s", msg)
    else:
        LOGGER.info(
            "Saved %d simulations to %s (max stat=%.2f, min p=%.3e)",
            args.nsim,
            args.out,
            float(stats.max()),
            float(pvals.min()),
        )


if __name__ == "__main__":
    main()


