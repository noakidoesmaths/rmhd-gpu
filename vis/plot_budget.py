"""The budget of one conserved quantity Q against time, term by term.

Top panel: Q(t). Bottom panel: the measured d_t Q (backward difference of the
saved Q), the saved `Q_rhs_total`, every saved term `Q_rhs_<term>`, and the
closure residual

    residual = measured d_t Q - sum of the saved terms

which should stay near zero when the saved terms explain how Q changes. The
terms are signed contributions to d_t Q, so dissipation is negative and
forcing is positive on average.

The inhomogeneous equation sets split their background-gradient source into
the three ACR channels `acr_B`, `acr_g` and `acr_th`, which add up exactly to
the single `stratification` source (see
`test_acr_channels_sum_to_stratification_source`). They are drawn as one
`stratification` curve unless `--split-acr` is given. The residual always uses
every saved term, so it does not depend on this choice.

Reads `scalar_diagnostics.csv`. Q is `total_energy` by default; `--quantity`
picks another, e.g. one reservoir such as `w_par_u`.

    python vis/plot_budget.py RUN_DIRECTORY
    python vis/plot_budget.py RUN_DIRECTORY --quantity w_par_u --split-acr --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import read_columns, run_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--quantity", default="total_energy",
                        help="Quantity whose budget is drawn (default: total_energy).")
    parser.add_argument("--split-acr", action="store_true",
                        help="Draw acr_B, acr_g and acr_th separately instead of their sum, stratification.")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/<quantity>_budget.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / f"{args.quantity}_budget.png").expanduser().resolve()

    csv_path = run_dir / "scalar_diagnostics.csv"
    try:
        columns = read_columns(csv_path)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    time = columns["time"]
    quantity = args.quantity
    prefix = f"{quantity}_rhs_"
    if quantity not in columns:
        raise SystemExit(f"Quantity {quantity!r} is not present in {csv_path}.")
    if prefix + "total" not in columns:
        raise SystemExit(f"Budget total column {prefix + 'total'!r} is not present in {csv_path}.")
    terms = sorted(name[len(prefix):] for name in columns if name.startswith(prefix) and name != prefix + "total")

    # Measured d_t Q: backward difference, so row i is the change over (t_{i-1}, t_i],
    # the same interval the saved terms are averaged over.
    measured = np.full_like(time, np.nan)
    dt = np.diff(time)
    valid = dt > 0.0
    measured[1:][valid] = np.diff(columns[quantity])[valid] / dt[valid]
    term_sum = np.sum([columns[prefix + term] for term in terms], axis=0) if terms else np.zeros_like(time)
    residual = measured - term_sum

    # The curves to draw: the ACR channels summed into stratification unless --split-acr.
    acr_terms = [term for term in terms if term.startswith("acr_")]
    if acr_terms and not args.split_acr:
        drawn = {term: columns[prefix + term] for term in terms if term not in acr_terms}
        drawn["stratification"] = np.sum([columns[prefix + term] for term in acr_terms], axis=0)
    else:
        drawn = {term: columns[prefix + term] for term in terms}

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_q, ax_terms) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    quantity_label = LABELS.get(quantity, quantity.replace("_", " "))

    ax_q.plot(time, columns[quantity], color=COLORS.get(quantity, "black"))
    ax_q.set(ylabel=quantity_label)

    ax_terms.plot(time, columns[prefix + "total"], color="0.75", lw=3, label="saved total")
    ax_terms.plot(time, measured, color="0.3", ls="--", label=r"measured $d_t Q$")
    for term, series in drawn.items():
        ax_terms.plot(time, series, color=COLORS.get(term), label=LABELS.get(term, term))
    ax_terms.plot(time, residual, color="black", lw=2.5, label="residual (measured - sum of terms)")
    ax_terms.axhline(0.0, **ZERO_LINE)
    ax_terms.set(xlabel="time", ylabel=r"$d_t Q$ and its terms")
    ax_terms.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))

    fig.suptitle(f"{run_name(run_dir)}: budget of {quantity_label}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
