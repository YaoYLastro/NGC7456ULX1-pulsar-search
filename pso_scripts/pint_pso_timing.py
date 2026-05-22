#!/usr/bin/env python
"""
PINT timing helper using PSO-derived ephemerides.

Workflow:
1) Provide a barycentered XMM event file (TIME in seconds since 1998-01-01 TT; already barycentered to TDB/SSB via SAS barycen).
2) Provide a PINT .par file (e.g., pint_par_2023.par or pint_par_2018.par).
3) Script will:
   - load events, apply optional PI filter,
   - convert TIME to MJD(TDB) assuming XMM zero-point MJD 50814.0,
   - evaluate phases with the supplied model,
   - optionally fit F0/F1 (WLS) on a subset of TOAs,
   - plot folded profile and phase residuals.

Notes:
* If your events are NOT barycentered, run SAS barycen first; otherwise PINT cannot phase-connect without spacecraft orbit.
* RAJ/DECJ must be filled in the .par.
* For large event lists, building TOAs is slow; use --max-toas to downsample for fitting.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
import matplotlib.pyplot as plt

import pint.fitter
from pint.models import get_model_and_toas, get_model
from pint.toa import TOA, get_TOAs_list
def z2_n_local(phases, n=1):
    """Compute Z^2_n statistic for phases in [0,1)."""
    ph = np.asarray(phases, dtype=np.float64)
    two_pi = 2.0 * np.pi
    z2 = 0.0
    for k in range(1, n + 1):
        ang = two_pi * k * ph
        ck = np.cos(ang).sum()
        sk = np.sin(ang).sum()
        z2 += ck * ck + sk * sk
    return 2.0 * z2 / ph.size


XMM_MJD0 = 50814.0  # XMM TIME zero-point (TT), close to TDB at ms level for our use


def load_events(evt_path, emin=None, emax=None):
    with fits.open(evt_path) as hdul:
        times = hdul["EVENTS"].data["TIME"].astype(np.float64)
        if "PI" in hdul["EVENTS"].columns.names and (emin is not None or emax is not None):
            pi = hdul["EVENTS"].data["PI"].astype(np.float64)
            m = np.ones_like(pi, dtype=bool)
            if emin is not None:
                m &= pi >= emin
            if emax is not None:
                m &= pi <= emax
            times = times[m]
    return times


def times_to_mjd(times_sec):
    return XMM_MJD0 + times_sec / 86400.0


def build_toas(mjd, obs="@", err_us=300.0):
    # Build TOA objects with finite errors to avoid zero-uncertainty failures in fitters
    err = (err_us * u.us).to(u.s)
    toa_list = [TOA(Time(t, format="mjd", scale="tdb"), obs=obs, error=err) for t in mjd]
    return get_TOAs_list(toa_list, ephem="de440", planets=False)


def fit_f0_f1(model, toas):
    fit = pint.fitter.WLSFitter(toas, model)
    fit.fit_toas()
    return fit


def main():
    parser = argparse.ArgumentParser(description="PINT timing with PSO ephemerides")
    parser.add_argument("--evt", required=True, type=Path, help="Barycentered XMM event file (FITS)")
    parser.add_argument("--par", required=True, type=Path, help="PINT par file (from PSO best)")
    parser.add_argument("--emin", type=float, default=None, help="PI min (eV or PI channel, as in file)")
    parser.add_argument("--emax", type=float, default=None, help="PI max (eV or PI channel, as in file)")
    parser.add_argument("--nbin", type=int, default=32, help="Bins for folding")
    parser.add_argument("--nharm", type=int, default=3, help="Harmonics for Z^2_n")
    parser.add_argument("--max-toas", type=int, default=5000, help="Downsample TOAs for fitting (speeds up WLS)")
    parser.add_argument("--toa-err-us", type=float, default=300.0, help="Assigned TOA uncertainty (microseconds)")
    parser.add_argument("--no-fit", action="store_true", help="Skip WLS fit; only evaluate phases")
    args = parser.parse_args()

    times = load_events(args.evt, args.emin, args.emax)
    if times.size == 0:
        raise RuntimeError("No events after filtering.")

    mjd = times_to_mjd(times)
    model = get_model(str(args.par))

    # Build TOAs (optional downsample for fitting)
    toas_full = build_toas(mjd, err_us=args.toa_err_us)
    if args.no_fit:
        toas_fit = None
    else:
        if toas_full.ntoas > args.max_toas:
            step = int(np.ceil(toas_full.ntoas / args.max_toas))
            idx = np.arange(0, toas_full.ntoas, step)
            toas_fit = toas_full[idx]
        else:
            toas_fit = toas_full

    # Optional timing fit
    fit_result = None
    if toas_fit is not None:
        fit_result = fit_f0_f1(model, toas_fit)
        model = fit_result.model
        print("\n--- Fit summary (WLS, F0/F1 free) ---")
        print(fit_result)

    # Phases and Z2n on full TOAs
    ph = model.phase(toas_full).frac
    z2 = z2_n_local(ph, n=args.nharm)
    print(f"\nZ2_{args.nharm} on full events: {z2:.3f} (nbin={args.nbin})")

    # Folded profile
    hist, edges = np.histogram(ph, bins=args.nbin, range=(0.0, 1.0))
    centers = 0.5 * (edges[:-1] + edges[1:])

    plt.figure(figsize=(6, 4))
    plt.step(centers, hist / np.mean(hist), where="mid", lw=1.5)
    plt.xlabel("Pulse phase")
    plt.ylabel("Normalized counts")
    plt.title(f"Folded profile ({args.evt.name})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    if fit_result is not None:
        # Residuals plot
        res_us = fit_result.resids.time_resids.to_value("us")
        plt.figure(figsize=(6, 3.2))
        plt.plot(fit_result.toas.get_mjds().value, res_us, ".", ms=2)
        plt.axhline(0, color="k", lw=1)
        plt.xlabel("MJD")
        plt.ylabel("Residual (µs)")
        plt.title("Post-fit residuals (downsampled TOAs)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

