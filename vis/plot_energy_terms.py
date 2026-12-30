"""How much each budget term contributes to each energy reservoir, averaged over a time window.

One panel per reservoir (W+, W-, W_par^u, W_par^B, W^p, W_s). Each bar is
one saved budget term `<reservoir>_rhs_<term>`, averaged over the window:
green bars add energy and red bars remove it. Each bar's label gives its
share: a gain as a percentage of all the reservoir's gains, a loss as a
percentage of all its losses. The title gives the residual, measured d_t W
over the window minus the sum of the terms, which should be small next to
the bars; the measured d_t W itself is in the CSV.

The error bars show how steady each average is. The window is cut into
`--blocks` equal pieces, and the bar is the standard error of the block means.
A term whose bar is shorter than its error bar has no clear sign over the
window.

The terms (see `rmhdgpu/diagnostics/compressive_channels.py`):

    buoyancy      (g/2) <drho z±_x>                       W±
    drive_KB      vA K_b0 <du_par b_x>                    W_par^u        (the grad-B term)
    drive_KBKp    -vS^2 (K_b0 - K_p0/gamma) <db_par u_x>  W_par^B, W^p   (grad-B and grad-p)
    drive_Ks      -W_s-weight K_s <s u_x>                 W_s            (grad-s)
    exchange_lin  vA^2 <du_par d_z db_par> and partner     W_par^u <-> W_par^B + W^p
    exchange_nl   vA <du_par {psi, db_par}> and partner    (the delta B_perp . grad terms)
    dissipation, forcing, projection

`--hide projection` (or any other term names) leaves those terms off the
panels. The shares and the residual still count them, so the shares of the
bars that are drawn need not add up to 100%.

The same numbers are written to a CSV next to the figure (energy_terms.csv,
or the --output path with .csv). For the terms against time, use
`vis/plot_energy_budgets.py`.

    python vis/plot_energy_terms.py RUN_DIRECTORY
    python vis/plot_energy_terms.py RUN_DIRECTORY --tmin 5 --blocks 8 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    RESERVOIRS, budget_rates, budget_rows, read_columns, run_directory, write_summary_csv,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--hide", nargs="+", default=[], metavar="TERM",
                        help="Budget terms not to draw, e.g. projection (shares and residual still count them).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for the error bars; default 5 (0 for none).")
    parser.add_argument("--output", type=Path,
                        help="Image path; default: RUN_DIRECTORY/energy_terms.png. The CSV goes next to it.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "energy_terms.png").expanduser().resolve()

    try:
        columns = read_columns(run_dir / "scalar_diagnostics.csv")
        rows = budget_rows(columns["time"], tmin=args.tmin, tmax=args.tmax)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    missing = [name for name in RESERVOIRS if f"{name}_rhs_total" not in columns]
    if missing:
        raise SystemExit(f"{run_dir}/scalar_diagnostics.csv has no budget columns for {', '.join(missing)}; "
                         "rerun with a version that writes the energy reservoirs.")
    time = columns["time"]
    blocks = [block for block in np.array_split(rows, min(max(args.blocks, 1), rows.size)) if block.size]
    t_start, t_end = time[rows[0] - 1], time[rows[-1]]

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    table = []  # one row per (reservoir, term), written to the CSV

    for ax, name in zip(axes.flat, RESERVOIRS):
        rates = budget_rates(columns, name, rows)
        block_rates = [budget_rates(columns, name, block) for block in blocks]
        terms = [term for term in rates
                 if term not in ("measured_dt", "residual") and np.any(columns[f"{name}_rhs_{term}"][rows] != 0.0)]
        gains = sum(rates[term] for term in terms if rates[term] > 0)
        losses = -sum(rates[term] for term in terms if rates[term] < 0)

        labels, values, errors, colors = [], [], [], []
        for term in terms:
            rate = rates[term]
            error = np.std([b[term] for b in block_rates], ddof=1) / np.sqrt(len(blocks)) if len(blocks) > 1 else 0.0
            share = rate / gains if rate > 0 else (rate / losses if rate < 0 else 0.0)
            table.append({"quantity": name, "term": term, "rate": f"{rate:.10e}", "std_err": f"{error:.3e}",
                          "share": f"{share:.4f}", "t_start": t_start, "t_end": t_end})
            if term in args.hide:
                continue
            labels.append(f"{LABELS.get(term, term)}\n{abs(share):.0%} of {'gains' if rate > 0 else 'losses'}")
            values.append(rate)
            errors.append(error)
            colors.append(COLORS["gain"] if rate > 0 else COLORS["loss"])
        for term in ("measured_dt", "residual"):
            table.append({"quantity": name, "term": term, "rate": f"{rates[term]:.10e}", "std_err": f"{0.0:.3e}",
                          "share": "nan", "t_start": t_start, "t_end": t_end})

        position = np.arange(len(values))[::-1]
        ax.barh(position, values, xerr=errors, color=colors, capsize=3)
        ax.set_yticks(position, labels)
        ax.axvline(0.0, **ZERO_LINE)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
        ax.set(xlabel="rate", title=f"{LABELS[name]} (residual {rates['residual']:.1e})")

    write_summary_csv(table, output.with_suffix(".csv"))
    fig.suptitle(f"{run_name(run_dir)}: budget terms, mean over t = {t_start:.3g} to {t_end:.3g} "
                 f"({len(blocks)} blocks for error bars)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
