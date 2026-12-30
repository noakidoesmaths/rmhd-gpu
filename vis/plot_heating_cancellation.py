"""How far the DCF and ACR heating cancel, against the density gradient K_rho0, one point per run.

    (a) the three heating rates   Q_DCF, Q_ACR, Q_CCR
    (b) what survives             Q_residual = Q_DCF + Q_ACR, next to Q_CCR
    (c) degree of cancellation    eps_cancel = |Q_DCF + Q_ACR| / (|Q_DCF| + |Q_ACR|)

eps_cancel = 0 is exact cancellation; 1 is none (one channel is zero, or both
have the same sign). The rates are window means, defined in
vis/plot_net_heating.py (`load_net_heating`), and the ratio is taken of the
means, not averaged over time.

The ratio means nothing when both channels are tiny. A run is flagged when
|Q_DCF| + |Q_ACR| < --min-fraction * |Q_CCR| (default 0.05): it is drawn as a
hollow grey point in (c). With g = 0 both channels are exactly zero, the ratio
is undefined, and the run is left out of (c). Both cases are printed, noted on
the panel and marked in the CSV (heating_cancellation.csv, or --output with .csv).

Colour is the heating channel, marker shape the background (g, K_p0). Error
bars are block errors of the window mean; the bar in (c) is that of the
residual divided by |Q_DCF| + |Q_ACR|. K_rho0 should be the main difference
between the runs: give runs with the same resolution, forcing and projection.

    python vis/plot_heating_cancellation.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_heating_cancellation.py "examples/outputs_aoraki_g01/*_e2.25" --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, ZERO_LINE, finalize_figure, import_pyplot
from vis.plot_net_heating import load_net_heating
from vis.run_quantities import (
    default_output_dir, describe_window, load_parameters, resolve_run_dirs, write_summary_csv,
)

MARKERS = "os^Dv<>P"
FLAGGED_COLOR = "0.6"


def cancellation(q_dcf, q_acr, q_ccr, min_fraction=0.05):
    """(eps_cancel, flagged) from window means; eps_cancel is NaN when both channels are zero."""
    size = abs(q_dcf) + abs(q_acr)
    if size == 0.0:
        return np.nan, True
    return abs(q_dcf + q_acr) / size, bool(size < min_fraction * abs(q_ccr))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run (default 0.4).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    parser.add_argument("--min-fraction", type=float, default=0.05,
                        help="Flag runs with |Q_DCF| + |Q_ACR| below this fraction of |Q_CCR| (default 0.05).")
    parser.add_argument("--linear", action="store_true", help="Linear heating axes in (a) and (b) instead of log/symlog.")
    parser.add_argument("--output", type=Path,
                        help="Image path (CSV goes next to it); default: heating_cancellation.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            _, means = load_net_heating(run_dir, tmin=args.tmin, tmax=args.tmax,
                                        tail_fraction=args.tail_fraction, n_blocks=args.blocks)
            p = load_parameters(run_dir)
            eps, flagged = cancellation(means["Q_DCF"], means["Q_ACR"], means["Q_CCR"], args.min_fraction)
            size = abs(means["Q_DCF"]) + abs(means["Q_ACR"])
            row = {name: means[name] for name in ("run", "t_start", "t_end", "K_rho0", "chi_A")}
            row.update(g=float(p.g), K_p0=float(p.K_p0))
            for name in ("Q_DCF", "Q_ACR", "Q_CCR"):
                row.update({name: means[name], name + "_err": means[name + "_err"]})
            row.update(Q_residual=means["Q_DCF_ACR"], Q_residual_err=means["Q_DCF_ACR_err"],
                       eps_cancel=eps, eps_cancel_err=means["Q_DCF_ACR_err"] / size if size else np.nan,
                       flagged=flagged)
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None

    output = (args.output or default_output_dir(run_dirs) / "heating_cancellation.png").expanduser().resolve()
    print(f"{'run':<44} {'K_rho0':>6} {'K_p0':>6} {'chi_A':>6} {'Q_DCF':>10} {'Q_ACR':>10} {'Q_CCR':>10} "
          f"{'residual':>10} {'eps':>6}")
    for row in rows:
        note = "  flagged: DCF and ACR too small" if row["flagged"] else ""
        print(f"{row['run']:<44} {row['K_rho0']:>6.3g} {row['K_p0']:>6.3g} {row['chi_A']:>6.2f} {row['Q_DCF']:>10.2e} "
              f"{row['Q_ACR']:>10.2e} {row['Q_CCR']:>10.2e} {row['Q_residual']:>10.2e} {row['eps_cancel']:>6.3f}{note}")
    write_summary_csv(rows, output.with_suffix(".csv"))

    # One marker per background; :.3g so that K_p0 = 1.6667 and 1.66667 are the same one.
    backgrounds = {}
    for row in rows:
        backgrounds.setdefault((f"{row['g']:.3g}", f"{row['K_p0']:.3g}"), []).append(row)
    if len(backgrounds) > len(MARKERS):
        raise SystemExit(f"Too many backgrounds (g, K_p0) for one figure: {len(backgrounds)}, at most {len(MARKERS)}.")

    plt = import_pyplot(show=args.show)
    fig, (ax_rates, ax_residual, ax_eps) = plt.subplots(1, 3, figsize=(17, 5.4))

    def draw(ax, name, color, group, marker, **style):
        errors = np.array([row[name + "_err"] for row in group])
        ax.errorbar([row["K_rho0"] for row in group], [row[name] for row in group],
                    yerr=errors if np.isfinite(errors).any() else None,
                    ls="none", marker=marker, ms=7, color=color, capsize=3, alpha=0.85, **style)

    ccr = ("Q_CCR", r"$Q_{\rm CCR}$", COLORS["dissipation"])
    channels = {
        ax_rates: [("Q_DCF", r"$Q_{\rm DCF}$", COLORS["buoyancy"]), ("Q_ACR", r"$Q_{\rm ACR}$", COLORS["total"]), ccr],
        ax_residual: [("Q_residual", r"$Q_{\rm residual} = Q_{\rm DCF} + Q_{\rm ACR}$", COLORS["dcf_acr"]), ccr],
    }
    hollow = {"Q_CCR": {"mfc": "none", "mew": 1.6}}  # Q_CCR is close to Q_DCF or Q_ACR; hollow shows both
    for ax, series in channels.items():
        for (_, group), marker in zip(backgrounds.items(), MARKERS):
            for name, _, color in series:
                draw(ax, name, color, group, marker, **hollow.get(name, {}))
        for name, label, color in series:  # legend: colour only, the shapes are explained in (c)
            ax.plot([], [], ls="none", marker="o", ms=7, color=color, label=label, **hollow.get(name, {}))
        values = np.array([row[name] for row in rows for name, _, _ in series])
        all_positive = np.all(values > 0.0)
        values = np.abs(values[np.isfinite(values) & (values != 0.0)])
        if all_positive and not args.linear:
            ax.set_yscale("log")
        elif values.size and not args.linear:
            # Linear only below the smallest rate drawn, so every point sits on a log part.
            ax.set_yscale("symlog", linthresh=10.0 ** np.floor(np.log10(values.min())))
        ax.set_ylabel(f"heating rate ({ax.get_yscale()} axis)")
        ax.legend()

    for ((g, K_p0), group), marker in zip(backgrounds.items(), MARKERS):
        draw(ax_eps, "eps_cancel", COLORS["measured"], [row for row in group if not row["flagged"]], marker)
        draw(ax_eps, "eps_cancel", FLAGGED_COLOR,
             [row for row in group if row["flagged"] and np.isfinite(row["eps_cancel"])], marker, mfc="none")
        ax_eps.plot([], [], ls="none", marker=marker, ms=7, color=COLORS["measured"], label=f"$g = {g}$, $K_{{p0}} = {K_p0}$")
    small = sum(row["flagged"] and np.isfinite(row["eps_cancel"]) for row in rows)
    undefined = sum(not np.isfinite(row["eps_cancel"]) for row in rows)
    if small:
        ax_eps.plot([], [], ls="none", marker="o", ms=7, color=FLAGGED_COLOR, mfc="none",
                    label=rf"flagged: $|Q_{{\rm DCF}}|+|Q_{{\rm ACR}}| < {args.min_fraction:g}\,|Q_{{\rm CCR}}|$")
    if undefined:
        ax_eps.plot([], [], ls="none", label=f"{undefined} run(s) not shown: both channels zero")
    largest = max((row["eps_cancel"] for row in rows if np.isfinite(row["eps_cancel"])), default=1.0)
    ax_eps.set_ylim(0.0, min(1.05, max(0.1, 1.25 * largest)))
    ax_eps.set_ylabel(r"$\epsilon_{\rm cancel}$   (0 = exact cancellation, 1 = none)")
    ax_eps.legend()

    for ax, title in ((ax_rates, "(a) Heating rates"), (ax_residual, "(b) Residual heating"),
                      (ax_eps, r"(c) $\epsilon_{\rm cancel} = |Q_{\rm DCF}+Q_{\rm ACR}|\,/\,"
                               r"(|Q_{\rm DCF}|+|Q_{\rm ACR}|)$")):
        if ax.get_yscale() != "log":
            ax.axhline(0.0, **ZERO_LINE)
        ax.axvline(0.0, **ZERO_LINE)
        ax.set(title=title, xlabel=r"$K_{\rho 0}$ (background density gradient)")

    fig.suptitle(f"DCF-ACR cancellation: {describe_window(args.tmin, args.tmax, args.tail_fraction)}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
