"""Parallel energy spectra E(k_par), one figure per quantity, with a slope fit.

Each figure has one curve per saved time, coloured by time. The x axis is
logarithmic, so a power law is a straight line; `--linear` uses a linear x
axis instead, which keeps the k_par = 0 shell.

A log-log slope s is fitted to one snapshot (the earliest by default, i.e. the
initial condition; `--fit-time` picks another) and printed for each quantity,
together with the parallel shells that carry energy at the earliest time, so
an initial band n_min_prl <= n_z <= n_max_prl can be checked (with Lz = 2 pi,
k_par is the parallel mode number n_z). For the `random_spectrum_one_wave`
initial condition the amplitude goes as n_prl^(-alpha_prl/2) and every k_par
shell has the same perpendicular sum, so

    E(k_par) ~ k_par^(-alpha_prl),   i.e.   alpha_prl = -s.

`--alpha-prl` draws a guide of slope -alpha_prl. (alpha_prl shapes only the
parallel spectrum; the separate `alpha` shapes the perpendicular one, whose
E(k_perp) slope is 3 - alpha.)

Reads `spectra_prl.csv` (long format: time, step, quantity, kprl, value) and
writes RUN_DIRECTORY/spectra_prl_plots/<quantity>.png unless `--output-dir`
is given.

    python vis/plot_spectra_prl.py RUN_DIRECTORY
    python vis/plot_spectra_prl.py RUN_DIRECTORY --quantities z_plus --alpha-prl 2 --fit-range 1 8 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, finalize_figure, import_pyplot, run_name
from vis.plot_spectra import guide_line, read_spectra_csv

OCCUPIED_FRACTION = 1.0e-12  # a shell "carries energy" above this fraction of the largest shell


def fit_slope(k, values, fit_range=None):
    """Least-squares fit of log10(values) against log10(k).

    Uses the positive points, within fit_range = (kmin, kmax) if given.
    Returns (slope, its standard error, k of the fitted points, fitted values),
    or None with fewer than 3 points.
    """
    valid = (k > 0.0) & (values > 0.0)
    if fit_range is not None:
        kmin, kmax = sorted(fit_range)
        valid &= (k >= kmin) & (k <= kmax)
    if np.count_nonzero(valid) < 3:
        return None

    log_k, log_e = np.log10(k[valid]), np.log10(values[valid])
    slope, intercept = np.polyfit(log_k, log_e, 1)
    residuals = log_e - (slope * log_k + intercept)
    stderr = float(np.sqrt(np.sum(residuals**2) / (log_k.size - 2) / np.sum((log_k - log_k.mean()) ** 2)))
    return float(slope), stderr, k[valid], 10.0 ** (slope * log_k + intercept)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or its spectra_prl.csv.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file).")
    parser.add_argument("--linear", action="store_true", help="Linear x axis (keeps the k_par = 0 shell).")
    parser.add_argument("--alpha-prl", type=float,
                        help="Draw a guide E ~ k_par^(-alpha_prl) through the fitted snapshot.")
    parser.add_argument("--fit-time", type=float,
                        help="Time of the snapshot to fit (nearest saved time; default: the earliest).")
    parser.add_argument("--fit-range", nargs=2, type=float, metavar=("KMIN", "KMAX"),
                        help="k_par range of the fit (default: every positive shell).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_prl_plots.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    if run_dir.is_file():  # the CSV was given
        run_dir = run_dir.parent
    output_dir = (args.output_dir or run_dir / "spectra_prl_plots").expanduser().resolve()

    spectra = read_spectra_csv(run_dir / "spectra_prl.csv", k_column="kprl")
    quantities = args.quantities or sorted(spectra)
    missing = [name for name in quantities if name not in spectra]
    if missing:
        raise SystemExit(f"Unknown spectra quantities requested: {missing}.")

    plt = import_pyplot(show=args.show)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # One time colour scale shared by every figure.
    times = sorted({time for by_time in spectra.values() for time in by_time})
    time_norm = Normalize(vmin=times[0], vmax=times[-1] if len(times) > 1 else times[0] + 1.0)
    cmap = plt.get_cmap()

    saved = []
    for quantity in quantities:
        quantity_times = sorted(spectra[quantity])

        # Which parallel shells carry energy at the earliest time.
        kprl, values = spectra[quantity][quantity_times[0]]
        if np.sum(values) > 0.0:
            occupied = np.sort(kprl[values > OCCUPIED_FRACTION * np.max(values)])
            print(f"{quantity}: t={quantity_times[0]:g} energy in parallel shells "
                  f"k_par = [{', '.join(f'{k:g}' for k in occupied)}]")
        else:
            print(f"{quantity}: no energy at t={quantity_times[0]:g}.")

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ymax = 0.0
        for time in quantity_times:
            kprl, values = spectra[quantity][time]
            shown = (values > 0.0) if args.linear else (values > 0.0) & (kprl > 0.0)
            if np.any(shown):
                ymax = max(ymax, float(np.max(values[shown])))
            ax.plot(kprl[shown], values[shown], color=cmap(time_norm(time)))

        # Slope fit to one snapshot.
        fit_time = quantity_times[0] if args.fit_time is None else min(quantity_times, key=lambda t: abs(t - args.fit_time))
        fit_curve = spectra[quantity][fit_time]
        fit = fit_slope(*fit_curve, fit_range=args.fit_range)
        if fit is not None:
            slope, stderr, k_fit, y_fit = fit
            ax.plot(k_fit, y_fit, color="black", ls="--",
                    label=rf"fit at t = {fit_time:.3g}: $s = {slope:.3f} \pm {stderr:.3f}$, "
                          rf"$\alpha_\parallel = -s = {-slope:.2f}$")
            fit_span = args.fit_range or (k_fit.min(), k_fit.max())
            print(f"{quantity}: slope s={slope:.4f} +/- {stderr:.4f}, implied alpha_prl=-s={-slope:.4f} "
                  f"(t={fit_time:g}, fit k_par in [{fit_span[0]:g}, {fit_span[1]:g}])")
        else:
            print(f"{quantity}: not enough points to fit a slope (t={fit_time:g}).")

        guide = None if args.alpha_prl is None else guide_line(*fit_curve, slope=-args.alpha_prl)
        if guide is not None:
            ax.plot(*guide, color="0.55", ls=":",
                    label=rf"$k_\parallel^{{-\alpha_\parallel}}$, $\alpha_\parallel = {args.alpha_prl:g}$")

        if ymax > 0.0:  # a field that is zero everywhere cannot go on a log axis
            ax.set_yscale("log")
            if args.y_span_decades > 0.0:
                ax.set_ylim(ymax / 10.0 ** args.y_span_decades, ymax * 3.0)
        if not args.linear:
            ax.set_xscale("log")
        if fit is not None or guide is not None:
            ax.legend()
        fig.colorbar(ScalarMappable(norm=time_norm, cmap=cmap), ax=ax, label="time")
        ax.set(xlabel=r"$k_\parallel$", ylabel=r"$E(k_\parallel)$")

        fig.suptitle(f"{run_name(run_dir)}: parallel spectrum of {LABELS.get(quantity, quantity)}")
        output = output_dir / f"{quantity}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
