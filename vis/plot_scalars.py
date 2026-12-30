"""Scalar diagnostics of a run against time.

By default the common energy-like columns that the run saved are drawn
(total_energy, alfvenic_energy, the compressive energies, ...); `--columns`
picks any columns instead. `--log` uses a log y axis and then leaves out
columns that are not strictly positive.

Reads `scalar_diagnostics.csv`.

    python vis/plot_scalars.py RUN_DIRECTORY
    python vis/plot_scalars.py RUN_DIRECTORY --columns w_plus w_minus --log --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import read_columns, run_directory

# Drawn by default, when the CSV has them.
DEFAULT_COLUMNS = (
    "total_energy",
    "alfvenic_energy",
    "upar_energy",
    "dbpar_energy",
    "a_energy",
    "entropy_variance",
    "total_energy_proxy",
    "alfvenic_cross_helicity",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--columns", nargs="+", metavar="COLUMN",
                        help="Columns to plot (default: the common energy-like columns present).")
    parser.add_argument("--log", action="store_true",
                        help="Log y axis; only columns that stay strictly positive are drawn.")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/scalars.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "scalars.png").expanduser().resolve()

    try:
        columns = read_columns(run_dir / "scalar_diagnostics.csv")
    except ValueError as error:
        raise SystemExit(str(error)) from None
    time = columns["time"]

    # Which columns: the requested ones, else the default energy-like ones, else everything.
    if args.columns:
        names = args.columns
    else:
        names = [name for name in DEFAULT_COLUMNS if name in columns]
        names = names or [name for name in columns if name not in ("time", "step", "dt")]
    unknown = [name for name in names if name not in columns]
    if unknown:
        raise SystemExit(f"Unknown scalar columns requested: {unknown}.")
    if args.log:
        names = [name for name in names if np.all(columns[name] > 0.0)]
        if not names:
            raise SystemExit("No strictly positive scalar columns were selected for --log plotting.")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name in names:
        # Columns named like a quantity (w_plus, ...) get its colour and label; the rest keep their CSV name.
        color = COLORS["total"] if name == "total_energy" else COLORS.get(name)
        ax.plot(time, columns[name], color=color, label=LABELS.get(name, name))
    ax.set(xlabel="time", ylabel="value", yscale="log" if args.log else "linear")
    ax.legend()

    fig.suptitle(f"{run_name(run_dir)}: scalar diagnostics")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
