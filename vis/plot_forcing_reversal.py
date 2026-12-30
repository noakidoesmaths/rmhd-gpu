"""Where the external forcing of z+ changes sign: the W+ budget against K_rho0 or N^2, one column of points per run.

Window means of the three terms of d_t W+ (positive adds energy to z+), and their sum:

    buoyancy power     w_plus_rhs_buoyancy = -Q_DCF
    forcing power      w_plus_rhs_forcing, whatever the controller needs to hold z+ at its target
    dissipation        w_plus_rhs_dissipation, always negative
    sum                buoyancy + forcing + dissipation = d_t W+ - projection, near zero in a steady state

Three regimes, from the signs:

    1  buoyancy < 0, forcing > 0   buoyancy removes energy, the forcing supplies it
    2  buoyancy > 0, forcing > 0   buoyancy supplies energy, but less than is dissipated
    3  buoyancy > 0, forcing < 0   buoyancy supplies more than is dissipated, the forcing extracts it

The forcing changes sign where buoyancy balances dissipation, NOT where buoyancy
changes sign (that is N^2 = 0, see vis/plot_buoyancy_reversal.py). Each shaded band
joins the two neighbouring runs of opposite sign; the reversal is somewhere inside it.
Regime 2 lies between the two reversals, so if both bands join the same two runs, no
run has sampled it. A term within two standard errors of zero has no known sign.

The runs should share g, resolution, forcing, projection and z+ target. A run marked
with a cross is unsteady (|d_t W+| above 5% of its largest term). The means and regimes
are saved to forcing_reversal.csv.

    python vis/plot_forcing_reversal.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_forcing_reversal.py RUN_1 RUN_2 RUN_3 --x N_sq --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot
from vis.plot_buoyancy_reversal import load_budget, reversal_bracket
from vis.run_quantities import (
    DEFAULT_ETA_MODE, DEFAULT_LPERP_MODE, default_output_dir, describe_window, resolve_run_dirs, write_summary_csv,
)

TERMS = {  # name -> (label, colour, marker)
    "buoyancy": ("buoyancy power", COLORS["buoyancy"], "o"),
    "forcing": ("forcing power", COLORS["forcing"], "s"),
    "dissipation": ("dissipation", COLORS["dissipation"], "v"),
    "sum": ("sum of the three", COLORS["total"], "D"),
}
X_LABELS = {"K_rho0": r"$K_{\rho 0}$ (background density gradient)", "N_sq": r"$N^2$ (negative: unstable)"}


def regime(row):
    """1, 2 or 3 as in the module docstring; 0 when a sign is unknown or the signs fit none of them."""
    for term in ("buoyancy", "forcing"):
        if not np.isfinite(row[term]) or abs(row[term]) <= 2.0 * row[term + "_err"]:
            return 0
    return {(False, True): 1, (True, True): 2, (True, False): 3}.get((row["buoyancy"] > 0.0, row["forcing"] > 0.0), 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--x", dest="x_key", choices=tuple(X_LABELS), default="K_rho0", help="Horizontal axis (default K_rho0).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: forcing_reversal.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    try:
        run_dirs = resolve_run_dirs(args.paths)
        rows = [load_budget(run_dir, tmin=args.tmin, tmax=args.tmax, tail_fraction=0.4, n_blocks=args.blocks,
                            lperp_mode=DEFAULT_LPERP_MODE, eta_mode=DEFAULT_ETA_MODE)[2] for run_dir in run_dirs]
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    for row in rows:
        row["N_sq"] = row["g"] * (row["K_rho0"] - row["K_neutral"])  # = -g F_rho
        row["sum"] = row["buoyancy"] + row["forcing"] + row["dissipation"]
        row["regime"] = regime(row)
    rows.sort(key=lambda row: row[args.x_key])
    output = (args.output or default_output_dir(run_dirs) / "forcing_reversal.png").expanduser().resolve()

    print(f"{'run':<48} {'K_rho0':>7} {'N^2':>8} {'z+':>6} {'buoyancy':>10} {'forcing':>10} {'dissip.':>10} {'sum':>10} regime")
    for row in rows:
        print(f"{row['run']:<48} {row['K_rho0']:>7.3g} {row['N_sq']:>8.3g} {row['z_plus']:>6.3g} {row['buoyancy']:>10.2e} "
              f"{row['forcing']:>10.2e} {row['dissipation']:>10.2e} {row['sum']:>10.2e} {row['regime'] or '?':>6}"
              + ("  UNSTEADY" if row["unsteady"] else ""))
    write_summary_csv(rows, output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.array([row[args.x_key] for row in rows])
    for term, (label, color, marker) in TERMS.items():
        values = np.array([row[term] for row in rows])
        errors = np.array([row.get(term + "_err", np.nan) for row in rows])
        ax.errorbar(x, values, yerr=errors if np.isfinite(errors).any() else None, ls="none", marker=marker, ms=7,
                    color=color, capsize=3, label=label, mfc="none" if term == "sum" else color)
    for term, height in (("buoyancy", 0.0), ("forcing", 0.06)):
        bracket = reversal_bracket(x, [row[term] for row in rows], [row[term + "_err"] for row in rows])
        if bracket is None:
            print(f"{term}: no single sign change in these runs.")
            continue
        print(f"{term}: changes sign between {args.x_key} = {bracket[0]:.3g} and {bracket[1]:.3g}.")
        # Two strips along the bottom edge, so that equal brackets do not hide each other.
        ax.axvspan(*bracket, ymin=height, ymax=height + 0.05, color=TERMS[term][1], alpha=0.35, lw=0,
                   label=f"{term} changes sign in here")
    for row in rows:
        ax.annotate(str(row["regime"] or "?"), (row[args.x_key], 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -12), textcoords="offset points", ha="center", fontsize="medium")
    unsteady = [row for row in rows if row["unsteady"]]
    if unsteady:
        ax.plot([row[args.x_key] for row in unsteady], [row["forcing"] for row in unsteady], ls="none", marker="x",
                ms=11, color="black", zorder=5, label="unsteady run")
    ax.axhline(0.0, **ZERO_LINE)
    ax.axvline(0.0, **ZERO_LINE)
    ax.margins(y=0.15)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    ax.set(xlabel=X_LABELS[args.x_key], ylabel=r"window-mean contribution to $d_t W^+$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
              title="Regime (number above each run):\n1  buoyancy removes, forcing supplies\n"
                    "2  both supply\n3  buoyancy supplies, forcing extracts\n?  sign not resolved")
    fig.suptitle(f"Where the forcing of $z^+$ changes sign: {describe_window(args.tmin, args.tmax)}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
