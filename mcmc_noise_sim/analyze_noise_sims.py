"""
Aggregate results from one or more noise simulation batches and
estimate the empirical false-alarm probability for a measured power.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List

import numpy as np

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:  # pragma: no cover
    HAS_MPL = False

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("noise_analyze")


def load_arrays(paths: List[Path]):
    powers = []
    pvals = []
    best_params = []
    for path in paths:
        data = np.load(path)
        powers.append(data["powers"])
        if "pvals" in data.files:
            pvals.append(data["pvals"])
        if "best_params" in data.files:
            best_params.append(data["best_params"])
    power_all = np.concatenate(powers)
    pval_all = np.concatenate(pvals) if pvals else None
    best_all = np.concatenate(best_params) if best_params else None
    return power_all, pval_all, best_all


def summarize(powers: np.ndarray, real_power: float | None):
    stats = {
        "nsim": int(powers.size),
        "mean": float(powers.mean()),
        "std": float(powers.std(ddof=1)),
        "median": float(np.median(powers)),
        "p90": float(np.percentile(powers, 90)),
        "p99": float(np.percentile(powers, 99)),
        "max": float(powers.max()),
    }
    if real_power is not None:
        exceed = np.count_nonzero(powers >= real_power)
        stats["real_power"] = real_power
        stats["n_exceed"] = int(exceed)
        stats["empirical_p"] = exceed / powers.size
        stats["one_sided_upper"] = (exceed + 1) / (powers.size + 1)
    return stats


def plot_tail(powers: np.ndarray, real_power: float | None, out_path: Path):
    if not HAS_MPL:
        LOGGER.warning("matplotlib not available; skipping plot.")
        return
    sorted_pow = np.sort(powers)
    tail_prob = 1.0 - (np.arange(1, len(sorted_pow) + 1) / (len(sorted_pow) + 1))
    plt.figure(figsize=(6, 4))
    plt.semilogy(sorted_pow, tail_prob, drawstyle="steps-post")
    if real_power is not None:
        plt.axvline(real_power, color="red", linestyle="--", label=f"Real power {real_power:.2f}")
        plt.legend()
    plt.xlabel("Leahy power (max per simulation)")
    plt.ylabel("Tail probability (> power)")
    plt.title("Noise simulation tail distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    LOGGER.info("Saved tail plot to %s", out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Noise simulation npz files")
    parser.add_argument("--real-power", type=float, help="Observed Leahy power for comparison")
    parser.add_argument("--summary-json", type=Path, help="Optional path to save summary as JSON")
    parser.add_argument("--aggregate-npz", type=Path, help="Optional path to save merged arrays")
    parser.add_argument("--tail-plot", type=Path, help="Optional path for tail CCDF plot (requires matplotlib)")
    args = parser.parse_args()

    paths = [Path(p) for p in args.inputs]
    powers, pvals, best_params = load_arrays(paths)
    stats = summarize(powers, args.real_power)

    LOGGER.info("Loaded %d simulations (max power=%.2f)", stats["nsim"], stats["max"])
    if args.real_power is not None:
        LOGGER.info(
            "Power >= %.2f occurred %d times (empirical p=%.3e, upper bound=%.3e)",
            args.real_power,
            stats["n_exceed"],
            stats["empirical_p"],
            stats["one_sided_upper"],
        )

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(stats, indent=2))
        LOGGER.info("Saved summary to %s", args.summary_json)

    if args.aggregate_npz:
        payload = {"powers": powers}
        if pvals is not None:
            payload["pvals"] = pvals
        if best_params is not None:
            payload["best_params"] = best_params
        np.savez(args.aggregate_npz, **payload)
        LOGGER.info("Saved merged arrays to %s", args.aggregate_npz)

    if args.tail_plot:
        plot_tail(powers, args.real_power, args.tail_plot)


if __name__ == "__main__":
    main()


