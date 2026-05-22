"""
Generate PSO-related figures for the manuscript:
 - pso_heatmap.png: Leahy-power map around a best-fit (a1, P_orb)
 - pso_fold.png: folded pulse profile(s) at the best-fit parameters

CLI example (2023 epoch only):
  python generate_pso_figs.py \
    --evt /home/yaoyl/data/NEWTON/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src_0.074_bary_ph.evt \
    --a1 30.96 --porb 2.381818e5 --tasc 7.99109586e8 --freq 0.222028 --fdot 0.0

With both 2023 and 2018 folded profiles overlaid:
  python generate_pso_figs.py \
    --evt /home/yaoyl/data/NEWTON/NGC7456ULX1/0901330101/ODF/PN_S003_Imaging_4spec_src_0.074_bary_ph.evt \
    --a1 30.96 --porb 2.381818e5 --tasc 7.99109586e8 --freq 0.222028 --fdot 0.0 \
    --evt2 /home/yaoyl/data/NEWTON/NGC7456ULX1/0824450401/ODF/PN_S003_Imaging_4spec_rateLT06_src.evt \
    --a1-2 35.11 --porb-2 1.029575e5 --tasc-2 6.430721164e8 --freq-2 0.221857 --fdot-2 1.55e-10
"""

import argparse
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("generate_pso_figs")


def load_events(path, emin=300.0, emax=12000.0):
    with fits.open(path) as hdul:
        events = hdul["EVENTS"].data
        times = np.asarray(events["TIME"], dtype=np.float64)
        if "PI" in events.columns.names:
            pi = np.asarray(events["PI"], dtype=np.float64)
            mask = (pi > emin) & (pi < emax)
            times = times[mask]
        gti = np.asarray(hdul["GTI"].data, dtype=np.float64) if "GTI" in hdul else None
    if gti is not None:
        mask = np.zeros_like(times, dtype=bool)
        for start, stop in gti:
            mask |= (times >= start) & (times <= stop)
        times = times[mask]
    return np.sort(times)


def correct_times_circular(t, a1lt_s, pb_s, tasc_s):
    phase = 2 * np.pi * (t - tasc_s) / pb_s
    delay = a1lt_s * np.sin(phase)
    return t - delay


def apply_fdot(times, freq, fdot):
    """De-chirp times to account for fdot (small-angle approximation)."""
    if abs(fdot) < 1e-16:
        return times
    tref = times.min()
    dt = times - tref
    freq_safe = np.clip(freq, 1e-6, None)
    return times - 0.5 * (fdot / freq_safe) * dt * dt


def leahy_power(times, freq):
    n = len(times)
    if n == 0:
        return 0.0
    ang = 2 * np.pi * freq * times
    c = np.cos(ang).sum()
    s = np.sin(ang).sum()
    return 2.0 / n * (c * c + s * s)


def make_heatmap(times, center, span_a1=3.0, span_pb=6.0e3, n_a1=80, n_pb=80, outfile="pso_heatmap.png"):
    a1_vals = np.linspace(center[0] - span_a1, center[0] + span_a1, n_a1)
    pb_vals = np.linspace(center[1] - span_pb, center[1] + span_pb, n_pb)
    heat = np.zeros((n_a1, n_pb))

    for i, a1 in enumerate(a1_vals):
        for j, pb in enumerate(pb_vals):
            t_corr = correct_times_circular(times, a1, pb, center[2])
            t_corr = apply_fdot(t_corr, center[3], center[4])
            t_corr = np.ascontiguousarray(t_corr - t_corr.min())
            heat[i, j] = leahy_power(t_corr, center[3])

    extent = [pb_vals[0] / 1e3, pb_vals[-1] / 1e3, a1_vals[0], a1_vals[-1]]
    plt.figure(figsize=(6.6, 4.8))
    im = plt.imshow(heat, origin="lower", aspect="auto", extent=extent, cmap="plasma")
    plt.colorbar(im, label="Leahy Power")
    plt.xlabel("P_orb (10^3 s)")
    plt.ylabel("a1 (s)")
    plt.title("Local Leahy power near PSO best")
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()
    LOGGER.info("Saved heatmap -> %s", outfile)


def fold_profile(times, params, nbin=32):
    a1, pb, tasc, freq, fdot = params
    t_corr = correct_times_circular(times, a1, pb, tasc)
    t_corr = apply_fdot(t_corr, freq, fdot)
    t_corr = np.ascontiguousarray(t_corr - t_corr.min())
    phase = (freq * t_corr) % 1.0
    bins = np.linspace(0, 1, nbin + 1)
    prof, _ = np.histogram(phase, bins=bins)
    prof = prof.astype(float)
    prof /= prof.mean() if prof.mean() > 0 else 1.0
    pf = (prof.max() - prof.min()) / (prof.max() + prof.min())
    return prof, pf


def plot_fold(prof1, pf1, prof2=None, pf2=None, outfile="pso_fold.png"):
    # Duplicate to show two cycles (0–2)
    phase1 = np.linspace(0, 1, len(prof1), endpoint=False)
    phase2 = np.concatenate([phase1, phase1 + 1.0])
    prof1_twice = np.concatenate([prof1, prof1])
    plt.figure(figsize=(6.4, 4.2))
    plt.step(phase2, prof1_twice, where="mid", label=f"Epoch 1 (PF={pf1:.3f})", color="C0", lw=1.2)

    if prof2 is not None:
        prof2_twice = np.concatenate([prof2, prof2])
        plt.step(phase2, prof2_twice, where="mid", label=f"Epoch 2 (PF={pf2:.3f})", color="C1", lw=1.0, alpha=0.85)

    plt.xlabel("Phase (cycles)")
    plt.ylabel("Normalized counts")
    plt.xlim(0, 2)
    plt.ylim(0.5 * min(prof1_twice.min(), (prof2_twice.min() if prof2 is not None else prof1_twice.min())),
             1.2 * max(prof1_twice.max(), (prof2_twice.max() if prof2 is not None else prof1_twice.max())))
    plt.grid(True, ls="--", alpha=0.35)
    plt.legend(loc="upper right", frameon=True, fontsize="small")
    plt.tight_layout()
    plt.savefig(outfile, dpi=320)
    plt.close()
    LOGGER.info("Saved folded profile -> %s", outfile)


def parse_args():
    p = argparse.ArgumentParser(description="Generate PSO heatmap and folded profile figures.")
    p.add_argument("--evt", required=True, help="Event file (FITS) for primary epoch.")
    p.add_argument("--a1", type=float, required=True)
    p.add_argument("--porb", type=float, required=True, help="Orbital period in seconds.")
    p.add_argument("--tasc", type=float, required=True, help="Tasc in seconds (TDB).")
    p.add_argument("--freq", type=float, required=True)
    p.add_argument("--fdot", type=float, default=0.0)
    p.add_argument("--evt2", help="Optional second epoch event file.")
    p.add_argument("--a1-2", dest="a1_2", type=float)
    p.add_argument("--porb-2", dest="porb_2", type=float)
    p.add_argument("--tasc-2", dest="tasc_2", type=float)
    p.add_argument("--freq-2", dest="freq_2", type=float)
    p.add_argument("--fdot-2", dest="fdot_2", type=float, default=0.0)
    p.add_argument("--nbin", type=int, default=32)
    p.add_argument("--span-a1", type=float, default=3.0)
    p.add_argument("--span-porb", type=float, default=6.0e3)
    p.add_argument("--na1", type=int, default=80)
    p.add_argument("--npb", type=int, default=80)
    p.add_argument("--outdir", default="/home/yaoyl/data/NEWTON/NGC7456ULX1/manuscript/fig")
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    primary_params = np.array([args.a1, args.porb, args.tasc, args.freq, args.fdot], dtype=float)
    times1 = load_events(args.evt)

    heatmap_path = outdir / "pso_heatmap.png"
    make_heatmap(
        times1,
        primary_params,
        span_a1=args.span_a1,
        span_pb=args.span_porb,
        n_a1=args.na1,
        n_pb=args.npb,
        outfile=str(heatmap_path),
    )

    prof1, pf1 = fold_profile(times1, primary_params, nbin=args.nbin)

    prof2 = pf2 = None
    if args.evt2:
        # Use provided second-epoch parameters or fall back to primary.
        params2 = np.array(
            [
                args.a1_2 if args.a1_2 is not None else args.a1,
                args.porb_2 if args.porb_2 is not None else args.porb,
                args.tasc_2 if args.tasc_2 is not None else args.tasc,
                args.freq_2 if args.freq_2 is not None else args.freq,
                args.fdot_2 if args.fdot_2 is not None else args.fdot,
            ],
            dtype=float,
        )
        times2 = load_events(args.evt2)
        prof2, pf2 = fold_profile(times2, params2, nbin=args.nbin)

    fold_path = outdir / "pso_fold.png"
    plot_fold(prof1, pf1, prof2, pf2, outfile=str(fold_path))


if __name__ == "__main__":
    main()

