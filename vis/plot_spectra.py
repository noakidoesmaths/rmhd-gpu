"""Perpendicular energy spectra E(k_perp), one figure per quantity.

Each figure has one curve per saved time, coloured by time, on log-log axes,
with a k_perp^(-5/3) guide through the middle of the last curve. The y axis
spans at most `--y-span-decades` decades below the largest value. The
`heating_total` spectrum (dissipative energy loss per shell) gets no guide and
a symlog y axis if any value is negative. The flux spectra `V_*` can have either
sign, so they get a linear y axis and no guide (vis/plot_flux_spectra.py
averages them over time).

Reads `spectra.csv` (long format: time, step, quantity, kperp, value) and
writes RUN_DIRECTORY/spectra_plots/<quantity>.png unless `--output-dir` is
given.

    python vis/plot_spectra.py RUN_DIRECTORY
    python vis/plot_spectra.py RUN_DIRECTORY --quantities z_plus z_minus --show
"""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, finalize_figure, import_pyplot, run_name


def read_spectra_csv(path, k_column="kperp"):
    """A long-format spectra CSV as {quantity: {time: (k, value)}}, k sorted increasing.

    Also reads `spectra_prl.csv` with k_column="kprl".
    """
    grouped = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or k_column not in reader.fieldnames:
            raise SystemExit(f"Spectra file {path} has no '{k_column}' column.")
        for row in reader:
            pairs = grouped.setdefault(row["quantity"], {}).setdefault(float(row["time"]), [])
            pairs.append((float(row[k_column]), float(row["value"])))
    if not grouped:
        raise SystemExit(f"Spectra file {path} contains no data rows.")

    spectra = {}
    for quantity, by_time in grouped.items():
        spectra[quantity] = {}
        for time, pairs in by_time.items():
            data = np.asarray(sorted(pairs), dtype=np.float64)
            spectra[quantity][time] = (data[:, 0], data[:, 1])
    return spectra


def guide_line(k, values, slope):
    """A power law k^slope through the middle positive point of one curve, or None."""
    valid = (k > 0.0) & (values > 0.0)
    if np.count_nonzero(valid) < 2:
        return None
    k_plot, y_plot = k[valid], values[valid]
    anchor = len(k_plot) // 2
    return k_plot, y_plot[anchor] * (k_plot / k_plot[anchor]) ** slope


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or its spectra.csv.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_plots.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    if run_dir.is_file():  # the CSV was given
        run_dir = run_dir.parent
    output_dir = (args.output_dir or run_dir / "spectra_plots").expanduser().resolve()

    spectra = read_spectra_csv(run_dir / "spectra.csv")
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
