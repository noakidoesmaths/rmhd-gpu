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

`--side-by-side` puts all the `--quantities` in one figure instead, one panel
each in the order given, with the same k axis. Each panel has its own y range,
but on log axes they span the same number of decades, so slopes can be compared
by eye. The file is named after the quantities, e.g. drho_z_plus.png.

Several runs are compared side by side: each figure has one column per run, with
the same axes and the same time colours. By default it then draws every quantity
that all the runs have saved. With `--side-by-side` as well, each quantity is a row.

Reads `spectra_prl.csv` (long format: time, step, quantity, kprl, value) and
writes RUN_DIRECTORY/spectra_prl_plots/<quantity>.png, or for several runs
spectra_prl_plots_compare/<quantity>.png in the folder holding them, unless
`--output-dir` is given.

    python vis/plot_spectra_prl.py RUN_DIRECTORY
    python vis/plot_spectra_prl.py RUN_DIRECTORY --quantities z_plus --alpha-prl 2 --fit-range 1 8 --show
    python vis/plot_spectra_prl.py RUN_DIRECTORY --quantities drho z_plus --side-by-side
    python vis/plot_spectra_prl.py RUN_1 RUN_2 --quantities z_plus drho
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.plot_spectra import fit_slope, guide_line, load_spectra_runs
from vis.run_quantities import default_output_dir

OCCUPIED_FRACTION = 1.0e-12  # a shell "carries energy" above this fraction of the largest shell


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+",
                        help="One run, or several to compare: run directories, or any file inside one; "
                             "quoted wildcards are fine.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file, or in all the files).")
    parser.add_argument("--side-by-side", action="store_true",
                        help="Draw all the --quantities in one figure, one panel each.")
    parser.add_argument("--linear", action="store_true", help="Linear x axis (keeps the k_par = 0 shell).")
    parser.add_argument("--alpha-prl", type=float,
                        help="Draw a guide E ~ k_par^(-alpha_prl) through the fitted snapshot.")
    parser.add_argument("--fit-time", type=float,
                        help="Time of the snapshot to fit (nearest saved time; default: the earliest).")
    parser.add_argument("--fit-range", nargs=2, type=float, metavar=("KMIN", "KMAX"),
                        help="k_par range of the fit (default: every positive shell).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_prl_plots,"
                             " or spectra_prl_plots_compare next to several runs.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.side_by_side and not args.quantities:
        parser.error("--side-by-side needs --quantities, the panels to draw.")

    run_dirs, all_spectra, quantities = load_spectra_runs(args.paths, "spectra_prl.csv", "kprl", args.quantities)
    comparing = len(run_dirs) > 1
    default_output = default_output_dir(run_dirs) / ("spectra_prl_plots_compare" if comparing else "spectra_prl_plots")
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
            ymax = 0.0
            for ax, (prefix, spectra) in zip(axes, runs):
                quantity_times = sorted(spectra[quantity])

                # Which parallel shells carry energy at the earliest time.
                kprl, values = spectra[quantity][quantity_times[0]]
                if np.sum(values) > 0.0:
                    occupied = np.sort(kprl[values > OCCUPIED_FRACTION * np.max(values)])
                    print(f"{prefix}{quantity}: t={quantity_times[0]:g} energy in parallel shells "
                          f"k_par = [{', '.join(f'{k:g}' for k in occupied)}]")
                else:
                    print(f"{prefix}{quantity}: no energy at t={quantity_times[0]:g}.")

                for time in quantity_times:
                    kprl, values = spectra[quantity][time]
                    shown = (values > 0.0) if args.linear else (values > 0.0) & (kprl > 0.0)
                    if np.any(shown):
                        ymax = max(ymax, float(np.max(values[shown])))
                    ax.plot(kprl[shown], values[shown], color=cmap(time_norm(time)))

                # Slope fit to one snapshot.
                fit_time = quantity_times[0]
                if args.fit_time is not None:
                    fit_time = min(quantity_times, key=lambda time: abs(time - args.fit_time))
                fit_curve = spectra[quantity][fit_time]
                fit = fit_slope(*fit_curve, fit_range=args.fit_range)
                if fit is not None:
                    slope, stderr, k_fit, y_fit = fit
                    ax.plot(k_fit, y_fit, color="black", ls="--",
                            label=rf"fit at t = {fit_time:.3g}: $s = {slope:.3f} \pm {stderr:.3f}$, "
                                  rf"$\alpha_\parallel = -s = {-slope:.2f}$")
                    fit_span = args.fit_range or (k_fit.min(), k_fit.max())
                    print(f"{prefix}{quantity}: slope s={slope:.4f} +/- {stderr:.4f}, implied alpha_prl=-s={-slope:.4f} "
                          f"(t={fit_time:g}, fit k_par in [{fit_span[0]:g}, {fit_span[1]:g}])")
                else:
                    print(f"{prefix}{quantity}: not enough points to fit a slope (t={fit_time:g}).")

                guide = None if args.alpha_prl is None else guide_line(*fit_curve, slope=-args.alpha_prl)
                if guide is not None:
                    ax.plot(*guide, color="0.55", ls=":",
                            label=rf"$k_\parallel^{{-\alpha_\parallel}}$, $\alpha_\parallel = {args.alpha_prl:g}$")

                if fit is not None or guide is not None:
                    ax.legend()

            if ymax > 0.0:  # a field that is zero everywhere cannot go on a log axis
                axes[0].set_yscale("log")
                if args.y_span_decades > 0.0:
                    axes[0].set_ylim(ymax / 10.0 ** args.y_span_decades, ymax * 3.0)
            if not args.linear:
                axes[0].set_xscale("log")
            for ax in axes:
                ax.tick_params(labelbottom=True)  # also above another row
                ax.set_xlabel(r"$k_\parallel$")
            axes[0].set_ylabel(r"$E(k_\parallel)$")
            if n_panels > 1:
                for ax, run_dir in zip(axes, run_dirs):
                    label = LABELS.get(quantity, quantity)
                    ax.set_title(f"{run_name(run_dir)}: {label}" if comparing else label)
            elif comparing:
                for ax, run_dir in zip(axes, run_dirs):  # each column is headed by its run
                    ax.set_title(run_name(run_dir))

        fig.colorbar(ScalarMappable(norm=time_norm, cmap=cmap), ax=grid, label="time")
        title = "parallel spectra" if n_panels > 1 else f"parallel spectrum of {LABELS.get(quantity, quantity)}"
        fig.suptitle(title[0].upper() + title[1:] if comparing else f"{run_name(run_dirs[0])}: {title}")
        output = output_dir / f"{'_'.join(shown_quantities)}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
