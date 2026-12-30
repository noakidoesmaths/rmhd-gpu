"""Perpendicular energy spectra E(k_perp), one figure per quantity.

Each figure has one curve per saved time, coloured by time, on log-log axes,
with a k_perp^(-5/3) guide through the middle of the last curve. The y axis
spans at most `--y-span-decades` decades below the largest value. The
`heating_total` spectrum (dissipative energy loss per shell) gets no guide and
a symlog y axis if any value is negative. The flux spectra `V_*` can have either
sign, so they get a linear y axis and no guide (vis/plot_flux_spectra.py
averages them over time).

`--fit-range KMIN KMAX` measures the slope s of E(k_perp) ~ k_perp^s: a
least-squares line in log-log over the shells KMIN <= k_perp <= KMAX, fitted to
the spectrum averaged over `--tmin` / `--tmax` (default: the last 40% of the
run). The average (solid black) and the fit (dashed red) are drawn and s is printed.
There is no default range on purpose: it should lie above the forced shells and
below the dissipation range, which differ from run to run. The quoted error is
only the scatter of the shells about the line; a large one, or a slope that
moves when the range is shifted, means there is no clean power law there.
`heating_total` and the fluxes `V_*` are not fitted.

Reads `spectra.csv` (long format: time, step, quantity, kperp, value) and
writes RUN_DIRECTORY/spectra_plots/<quantity>.png unless `--output-dir` is
given.

    python vis/plot_spectra.py RUN_DIRECTORY
    python vis/plot_spectra.py RUN_DIRECTORY --quantities z_plus z_minus --show
    python vis/plot_spectra.py RUN_DIRECTORY --quantities z_plus --fit-range 4 12 --tmin 100
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, finalize_figure, import_pyplot, run_name
from vis.run_quantities import read_spectra_csv, run_directory, time_window


def guide_line(k, values, slope):
    """A power law k^slope through the middle positive point of one curve, or None."""
    valid = (k > 0.0) & (values > 0.0)
    if np.count_nonzero(valid) < 2:
        return None
    k_plot, y_plot = k[valid], values[valid]
    anchor = len(k_plot) // 2
    return k_plot, y_plot[anchor] * (k_plot / k_plot[anchor]) ** slope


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
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file).")
    parser.add_argument("--fit-range", nargs=2, type=float, metavar=("KMIN", "KMAX"),
                        help="Fit a power law over this k_perp range of the time-averaged spectrum (default: no fit).")
    parser.add_argument("--tmin", type=float,
                        help="Start of the averaging window of the fit (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window of the fit (default: end of the run).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_plots.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)
    if args.fit_range is None and (args.tmin is not None or args.tmax is not None):
        parser.error("--tmin / --tmax set the averaging window of the slope fit; give --fit-range as well.")

    run_dir = run_directory(args.run_dir)
    output_dir = (args.output_dir or run_dir / "spectra_plots").expanduser().resolve()

    try:
        spectra = read_spectra_csv(run_dir / "spectra.csv")
    except ValueError as error:
        raise SystemExit(str(error)) from None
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
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        # heating_total is minus the signed dissipative dE/dt per shell, not an
        # energy, so it is not guaranteed positive: keep its sign on a symlog
        # axis when any value is negative, and leave out the k^-5/3 energy guide.
        heating = quantity == "heating_total"
        # The fluxes across the background gradient have either sign: linear y axis.
        flux = quantity.startswith("V_")
        signed = flux or heating and any(np.any(values < 0.0) for _, values in spectra[quantity].values())
        if flux:
            ax.set_xscale("log")
        elif signed:
            largest = max(float(np.max(np.abs(values))) for _, values in spectra[quantity].values())
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=max(largest * 1e-6, np.finfo(float).tiny))
        ymax = 0.0
        for time in sorted(spectra[quantity]):
            kperp, values = spectra[quantity][time]
            keep = (kperp > 0.0) & (np.isfinite(values) if signed else values > 0.0)
            if np.any(keep):
                ymax = max(ymax, float(np.max(values[keep])))
            plot = ax.plot if signed else ax.loglog
            plot(kperp[keep], values[keep], color=cmap(time_norm(time)))

        guide = None if heating or flux else guide_line(*spectra[quantity][max(spectra[quantity])], slope=-5.0 / 3.0)
        if guide is not None:
            ax.loglog(*guide, color="0.55", ls=":", label=r"$k_\perp^{-5/3}$")

        # Slope of the time-averaged spectrum (energy spectra only).
        if args.fit_range is not None and not (heating or flux):
            quantity_times = np.array(sorted(spectra[quantity]))
            try:
                window = quantity_times[time_window(quantity_times, tmin=args.tmin, tmax=args.tmax)]
            except ValueError as error:
                raise SystemExit(f"{quantity}: {error}") from None
            kperp = spectra[quantity][window[0]][0]
            mean = np.mean([spectra[quantity][time][1] for time in window], axis=0)
            fit = fit_slope(kperp, mean, fit_range=args.fit_range)
            if fit is None:
                print(f"{quantity}: fewer than 3 positive shells in the fit range, no slope.")
            else:
                slope, stderr, k_fit, y_fit = fit
                keep = (kperp > 0.0) & (mean > 0.0)
                ax.loglog(kperp[keep], mean[keep], color="black",
                          label=f"mean over t = {window[0]:.4g} to {window[-1]:.4g}")
                ax.loglog(k_fit, y_fit, color="tab:red", ls="--", lw=2.4,
                          label=rf"fit: slope ${slope:.2f} \pm {stderr:.2f}$")
                print(f"{quantity}: slope s={slope:.4f} +/- {stderr:.4f} (mean over t in "
                      f"[{window[0]:g}, {window[-1]:g}], {k_fit.size} shells, k_perp in [{k_fit[0]:g}, {k_fit[-1]:g}])")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        if not signed and args.y_span_decades > 0.0 and ymax > 0.0:
            ax.set_ylim(ymax / 10.0 ** args.y_span_decades, ymax)
        fig.colorbar(ScalarMappable(norm=time_norm, cmap=cmap), ax=ax, label="time")
        ylabel = "signed energy loss per shell" if heating else "flux per shell" if flux else r"$E(k_\perp)$"
        ax.set(xlabel=r"$k_\perp$", ylabel=ylabel)

        fig.suptitle(f"{run_name(run_dir)}: spectrum of {LABELS.get(quantity, quantity)}")
        output = output_dir / f"{quantity}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
