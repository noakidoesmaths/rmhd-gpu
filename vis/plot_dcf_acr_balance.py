"""Do Q_DCF and Q_ACR cancel at every moment? One run, against time and against each other.

    top left      Q_DCF(t) and -Q_ACR(t) on one axis: the curves coincide where they cancel
    bottom left   their residual Q_DCF + Q_ACR, on its own scale
    right         -Q_ACR against Q_DCF, one point per output interval, with the line y = x

The rates are defined in vis/plot_net_heating.py (`load_net_heating`). Each is
an average over its output interval; `--average N` merges every N intervals.
On the right a point lies below y = x by exactly the residual. Coloured points
are inside the averaging window (default: last 40% of the run), grey ones are
outside it. The correlation r in the legend uses the window points only.

The two rates are not independent measurements: Q_ACR contains Y_g = -Q_DCF +
(g/2)<drho z-_x>, so a small residual says that both the z- flux term and the
magnetic term -g V_psi_x are small, not that two unrelated rates happen to agree.

Window means and r go to dcf_acr_balance.csv (or --output with .csv).

    python vis/plot_dcf_acr_balance.py RUN_DIRECTORY --show
    python vis/plot_dcf_acr_balance.py RUN_DIRECTORY --tmin 100 --average 10 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, WINDOW_BAND, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.plot_heating_cancellation import cancellation
from vis.plot_net_heating import load_net_heating
from vis.run_quantities import merged_interval_ends, merged_rate, run_directory, write_summary_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Merge every N output intervals into one (default 1: as saved).")
    parser.add_argument("--output", type=Path,
                        help="Image path (CSV goes next to it); default: RUN_DIRECTORY/dcf_acr_balance.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "dcf_acr_balance.png").expanduser().resolve()
    try:
        series, means = load_net_heating(run_dir, tmin=args.tmin, tmax=args.tmax)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None

    time = series["time"]
    ends = merged_interval_ends(time, args.average)
    t_mid = 0.5 * (time[ends][1:] + time[ends][:-1])
    q_dcf = merged_rate(series["Q_DCF"], time, ends)
    minus_q_acr = -merged_rate(series["Q_ACR"], time, ends)
    residual = q_dcf - minus_q_acr

    window = (t_mid >= means["t_start"]) & (t_mid <= means["t_end"])
    varies = window.sum() > 2 and np.ptp(q_dcf[window]) > 0.0 and np.ptp(minus_q_acr[window]) > 0.0
    r = float(np.corrcoef(q_dcf[window], minus_q_acr[window])[0, 1]) if varies else np.nan
    eps, _ = cancellation(means["Q_DCF"], means["Q_ACR"], means["Q_CCR"])
    summary = {name: means[name] for name in ("run", "t_start", "t_end", "K_rho0", "Q_DCF", "Q_ACR")}
    summary.update(Q_residual=means["Q_DCF_ACR"], eps_cancel=eps, correlation=r, intervals_merged=args.average)
    print(", ".join(f"{name} = {value:.3g}" for name, value in summary.items() if name != "run"))
    write_summary_csv([summary], output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig = plt.figure(figsize=(14, 6.2))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1), height_ratios=(2, 1))
    ax_rates = fig.add_subplot(grid[0, 0])
    ax_residual = fig.add_subplot(grid[1, 0], sharex=ax_rates)
    ax_scatter = fig.add_subplot(grid[:, 1])

    # -Q_ACR is dashed and on top, so Q_DCF stays visible where the two coincide.
    ax_rates.plot(t_mid, q_dcf, color=COLORS["buoyancy"], lw=2.0,
                  label=rf"$Q_{{\rm DCF}}$, mean {means['Q_DCF']:.2e}")
    ax_rates.plot(t_mid, minus_q_acr, color=COLORS["total"], ls="--", lw=1.2,
                  label=rf"$-Q_{{\rm ACR}}$, mean {-means['Q_ACR']:.2e}")
    ax_rates.set(title="Heating rates", ylabel="heating rate")
    ax_rates.tick_params(labelbottom=False)
    ax_residual.plot(t_mid, residual, color=COLORS["dcf_acr"], lw=1.4,
                     label=rf"$Q_{{\rm DCF}} + Q_{{\rm ACR}}$, mean {means['Q_DCF_ACR']:.2e}")
    ax_residual.set(title="Residual (its own scale)", xlabel="time", ylabel="residual")
    for ax in (ax_rates, ax_residual):
        ax.axhline(0.0, **ZERO_LINE)
        ax.axvspan(means["t_start"], means["t_end"], **WINDOW_BAND)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        ax.legend()

    if not window.all():
        ax_scatter.plot(q_dcf[~window], minus_q_acr[~window], ls="none", marker="o", ms=3, color="0.75",
                        label="outside the window")
    r_note = f", $r$ = {r:.3f}" if np.isfinite(r) else ""
    points = ax_scatter.scatter(q_dcf[window], minus_q_acr[window], c=t_mid[window], s=14, zorder=3,
                                label=f"window{r_note}")
    fig.colorbar(points, ax=ax_scatter, label="time", shrink=0.8)
    values = np.concatenate([q_dcf, minus_q_acr, [0.0]])
    margin = 0.05 * (np.ptp(values) or 1.0)
    limits = (values.min() - margin, values.max() + margin)
    ax_scatter.plot(limits, limits, color="0.3", ls="--", lw=1.2, label="$y = x$ (exact cancellation)")
    ax_scatter.axhline(0.0, **ZERO_LINE)
    ax_scatter.axvline(0.0, **ZERO_LINE)
    ax_scatter.ticklabel_format(style="sci", scilimits=(-2, 3))
    ax_scatter.set(xlim=limits, ylim=limits, aspect="equal", title=r"$-Q_{\rm ACR}$ against $Q_{\rm DCF}$",
                   xlabel=r"$Q_{\rm DCF}$", ylabel=r"$-Q_{\rm ACR}$")
    ax_scatter.legend(loc="upper left")

    merged_note = f", every {args.average} output intervals merged" if args.average > 1 else ""
    fig.suptitle(f"{run_name(run_dir)}: DCF-ACR balance{merged_note} "
                 f"(window t = {means['t_start']:.3g} to {means['t_end']:.3g})")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
