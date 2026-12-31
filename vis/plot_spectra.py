"""Perpendicular energy spectra E(k_perp), one figure per quantity.

Each figure has one curve per saved time, coloured by time, on log-log axes,
with a k_perp^(-5/3) guide through the middle of the last curve (`--no-guide`
leaves it out). The y axis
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

`--side-by-side` puts all the `--quantities` in one figure instead, one panel
each in the order given, with the same k axis. Each panel has its own y range,
but on log axes they span the same number of decades, so slopes can be compared
by eye. The file is named after the quantities, e.g. drho_z_plus.png.

Several runs are compared side by side: each figure has one column per run, with
the same axes and the same time colours. By default it then draws every quantity
that all the runs have saved. With `--side-by-side` as well, each quantity is a row.

Reads `spectra.csv` (long format: time, step, quantity, kperp, value) and
writes RUN_DIRECTORY/spectra_plots/<quantity>.png, or for several runs
spectra_plots_compare/<quantity>.png in the folder holding them, unless
`--output-dir` is given.

    python vis/plot_spectra.py RUN_DIRECTORY
    python vis/plot_spectra.py RUN_DIRECTORY --quantities z_plus z_minus --show
    python vis/plot_spectra.py RUN_DIRECTORY --quantities z_plus --fit-range 4 12 --tmin 100
    python vis/plot_spectra.py RUN_DIRECTORY --quantities drho z_plus --side-by-side
    python vis/plot_spectra.py RUN_1 RUN_2 --quantities z_plus drho
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import default_output_dir, read_spectra_csv, resolve_run_dirs, time_window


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


def load_spectra_runs(paths, filename, k_column, quantities=None):
    """Read one spectra CSV per run: (run directories, their spectra, quantities to plot).

    `quantities` must exist in every run. Without it, the quantities that all
    the runs have are used, and the ones left out are printed.
    """
    try:
        run_dirs = resolve_run_dirs(paths)
        all_spectra = [read_spectra_csv(run_dir / filename, k_column=k_column) for run_dir in run_dirs]
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if quantities:
        for run_dir, spectra in zip(run_dirs, all_spectra):
            missing = [name for name in quantities if name not in spectra]
            if missing:
                raise SystemExit(f"Unknown spectra quantities requested: {missing} (not in {run_dir / filename}).")
        return run_dirs, all_spectra, list(quantities)
    shared = sorted(set.intersection(*(set(spectra) for spectra in all_spectra)))
    skipped = sorted(set().union(*all_spectra) - set(shared))
    if skipped:
        print(f"Not saved by every run, so not compared: {', '.join(skipped)}.")
    if not shared:
        raise SystemExit("The runs have no spectra quantity in common.")
    return run_dirs, all_spectra, shared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+",
                        help="One run, or several to compare: run directories, or any file inside one; "
                             "quoted wildcards are fine.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file, or in all the files).")
    parser.add_argument("--side-by-side", action="store_true",
                        help="Draw all the --quantities in one figure, one panel each.")
    parser.add_argument("--fit-range", nargs=2, type=float, metavar=("KMIN", "KMAX"),
                        help="Fit a power law over this k_perp range of the time-averaged spectrum (default: no fit).")
    parser.add_argument("--tmin", type=float,
                        help="Start of the averaging window of the fit (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window of the fit (default: end of the run).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--no-guide", action="store_true", help="Leave out the k_perp^(-5/3) guide line.")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_plots,"
                             " or spectra_plots_compare next to several runs.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.side_by_side and not args.quantities:
        parser.error("--side-by-side needs --quantities, the panels to draw.")
    if args.fit_range is None and (args.tmin is not None or args.tmax is not None):
        parser.error("--tmin / --tmax set the averaging window of the slope fit; give --fit-range as well.")

    run_dirs, all_spectra, quantities = load_spectra_runs(args.paths, "spectra.csv", "kperp", args.quantities)
    comparing = len(run_dirs) > 1
    default_output = default_output_dir(run_dirs) / ("spectra_plots_compare" if comparing else "spectra_plots")
    output_dir = (args.output_dir or default_output).expanduser().resolve()
    runs = [(f"{run_dir.name}: " if comparing else "", spectra) for run_dir, spectra in zip(run_dirs, all_spectra)]

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # One time colour scale shared by every run and figure.
    times = sorted({time for spectra in all_spectra for by_time in spectra.values() for time in by_time})
    time_norm = Normalize(vmin=times[0], vmax=times[-1] if len(times) > 1 else times[0] + 1.0)
    cmap = plt.get_cmap()

    saved = []
    quantities = list(dict.fromkeys(quantities))  # a quantity named twice is drawn once
    figures = [quantities] if args.side_by_side else [[quantity] for quantity in quantities]
    for shown_quantities in figures:
        # One run: rows of up to three panels. Several runs: one column per run, one row per quantity.
        n_panels = len(shown_quantities)
        cols = len(runs) if comparing else min(n_panels, 3)
        rows = n_panels if comparing else int(np.ceil(n_panels / cols))
        fig, grid = plt.subplots(rows, cols, figsize=(5.6 * cols + 0.9, 4.8 * rows), squeeze=False,
                                 sharex=True, sharey="row" if comparing else False)
        for ax in grid.flat[n_panels * len(runs):]:
            ax.set_visible(False)

        for i_quantity, quantity in enumerate(shown_quantities):
            axes = grid[i_quantity] if comparing else [grid.flat[i_quantity]]  # one per run
            # heating_total is minus the signed dissipative dE/dt per shell, not an
            # energy, so it is not guaranteed positive: keep its sign on a symlog
            # axis when any value is negative, and leave out the k^-5/3 energy guide.
            heating = quantity == "heating_total"
            # The fluxes across the background gradient have either sign: linear y axis.
            flux = quantity.startswith("V_")
            all_values = [values for _, spectra in runs for _, values in spectra[quantity].values()]
            signed = flux or heating and any(np.any(values < 0.0) for values in all_values)
            if signed:  # the scales are shared by every column
                axes[0].set_xscale("log")
            if signed and not flux:
                largest = max(float(np.max(np.abs(values))) for values in all_values)
                axes[0].set_yscale("symlog", linthresh=max(largest * 1e-6, np.finfo(float).tiny))
            ymax = 0.0
            for ax, (prefix, spectra) in zip(axes, runs):
                for time in sorted(spectra[quantity]):
                    kperp, values = spectra[quantity][time]
                    keep = (kperp > 0.0) & (np.isfinite(values) if signed else values > 0.0)
                    if np.any(keep):
                        ymax = max(ymax, float(np.max(values[keep])))
                    plot = ax.plot if signed else ax.loglog
                    plot(kperp[keep], values[keep], color=cmap(time_norm(time)))

                last = spectra[quantity][max(spectra[quantity])]
                guide = None if args.no_guide or heating or flux else guide_line(*last, slope=-5.0 / 3.0)
                if guide is not None:
                    ax.loglog(*guide, color="0.55", ls=":", label=r"$k_\perp^{-5/3}$")

                # Slope of the time-averaged spectrum (energy spectra only).
                if args.fit_range is not None and not (heating or flux):
                    quantity_times = np.array(sorted(spectra[quantity]))
                    try:
                        window = quantity_times[time_window(quantity_times, tmin=args.tmin, tmax=args.tmax)]
                    except ValueError as error:
                        raise SystemExit(f"{prefix}{quantity}: {error}") from None
                    kperp = spectra[quantity][window[0]][0]
                    mean = np.mean([spectra[quantity][time][1] for time in window], axis=0)
                    fit = fit_slope(kperp, mean, fit_range=args.fit_range)
                    if fit is None:
                        print(f"{prefix}{quantity}: fewer than 3 positive shells in the fit range, no slope.")
                    else:
                        slope, stderr, k_fit, y_fit = fit
                        keep = (kperp > 0.0) & (mean > 0.0)
                        ax.loglog(kperp[keep], mean[keep], color="black",
                                  label=f"mean over t = {window[0]:.4g} to {window[-1]:.4g}")
                        ax.loglog(k_fit, y_fit, color="tab:red", ls="--", lw=2.4,
                                  label=rf"fit: slope ${slope:.2f} \pm {stderr:.2f}$")
                        print(f"{prefix}{quantity}: slope s={slope:.4f} +/- {stderr:.4f} (mean over t in "
                              f"[{window[0]:g}, {window[-1]:g}], {k_fit.size} shells, k_perp in [{k_fit[0]:g}, {k_fit[-1]:g}])")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
            if not signed and args.y_span_decades > 0.0 and ymax > 0.0:
                axes[0].set_ylim(ymax / 10.0 ** args.y_span_decades, ymax)
            ylabel = "signed energy loss per shell" if heating else "flux per shell" if flux else r"$E(k_\perp)$"
            for ax in axes:
                ax.tick_params(labelbottom=True)  # also above another row
                ax.set_xlabel(r"$k_\perp$")
            axes[0].set_ylabel(ylabel)
            if n_panels > 1:
                for ax, run_dir in zip(axes, run_dirs):
                    label = LABELS.get(quantity, quantity)
                    ax.set_title(f"{run_name(run_dir)}: {label}" if comparing else label)
            elif comparing:
                for ax, run_dir in zip(axes, run_dirs):  # each column is headed by its run
                    ax.set_title(run_name(run_dir))

        fig.colorbar(ScalarMappable(norm=time_norm, cmap=cmap), ax=grid, label="time")
        title = "spectra" if n_panels > 1 else f"spectrum of {LABELS.get(quantity, quantity)}"
        fig.suptitle(title[0].upper() + title[1:] if comparing else f"{run_name(run_dirs[0])}: {title}")
        output = output_dir / f"{'_'.join(shown_quantities)}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
