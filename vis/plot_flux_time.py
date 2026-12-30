"""The density flux V_rho_x and magnetic flux V_psi_x against time, with their closure estimates.

Squire et al., arXiv:2607.08036, Eqs. (79), (80) and (85), for one
inhomogeneous run. Both are box averages at each saved time, in code units:

    V_rho_x = <(delta rho/rho_0) delta u_x>                              ~  eta_turb F_rho
    V_psi_x = <(delta B_par/B_0) delta u_x - delta u_par delta B_x/B_0>  ~  eta_turb F_psi

with eta_turb = l_perp z+_x^2 / (2 z+_rms), or the paper's z+_rms l_perp / 4 with
--eta-turb isotropic, and F_psi = F_u + (vS^2/vA^2) F_B.
All of these come from vis/run_quantities.py. Measured curves are solid and
estimates dashed, in the same colour. The estimates are order-of-magnitude and
meant for time averages, so compare the means in the legend, not single times.

The bottom panel splits V_psi_x into its two parts, which add up to it, each
with its own share of the estimate:

    <(delta B_par/B_0) delta u_x>             ~  eta_turb (vS^2/vA^2) F_B    (orange)
    -<(delta u_par/v_A) delta B_x/B_0>        ~  eta_turb F_u                (green)

Two large parts of opposite sign mean V_psi_x is small because they cancel.
Runs from before the parts were saved recover them from acr_th.

A flux with the sign of its drive F runs down the gradient, as the closure
assumes; the other sign is counter-gradient. The grey band is the averaging
window (the last 40% of the run, or [--tmin, --tmax]), the same window and mean
as vis/plot_flux_closure.py, which compares many runs.

Reads scalar_diagnostics.csv and input_copy.input.

    python vis/plot_flux_time.py RUN_DIRECTORY
    python vis/plot_flux_time.py RUN_DIRECTORY --average 50 --tmin 60 --show
    python vis/plot_flux_time.py RUN_DIRECTORY --eta-turb isotropic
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
from vis.run_quantities import (
    ETA_LABELS, LPERP_LABELS, add_eta_arg, add_lperp_arg, load_run, run_directory, run_window,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Average every N saved times into one plotted point (default 1: as saved).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/flux_time.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "flux_time.png").expanduser().resolve()
    try:
        run = load_run(run_dir, ["drho"], lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
        window = run_window(run, tmin=args.tmin, tmax=args.tmax)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    t_start, t_end = run.times[window][0], run.times[window][-1]

    # The fluxes are saved at each output time, not averaged over the output interval
    # like the budget terms, so groups of N saved times get a plain mean.
    # First row of each group; the last group may be shorter.
    starts = np.arange(0, run.times.size, args.average)
    counts = np.diff(np.append(starts, run.times.size))

    def averaged(values):
        return np.add.reduceat(values, starts) / counts

    time = averaged(run.times)

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_rho, ax_psi, ax_parts) = plt.subplots(3, 1, figsize=(11, 11.5), sharex=True)
    for ax, measured, estimate, drive, color, symbol, drive_symbol in (
        (ax_rho, run.v_rho_x, run.v_rho_x_predicted, run.drives["drho"], COLORS["drho"],
         r"V_{\rho,x}", r"F_\rho"),
        (ax_psi, run.v_psi_x, run.v_psi_x_predicted, run.f_psi, COLORS["total"],
         r"V_{\psi,x}", r"(F_u + v_S^2 F_B/v_A^2)"),
    ):
        ax.plot(time, averaged(measured), color=color, lw=1.2,
                label=f"measured, mean {measured[window].mean():.3g}")
        ax.plot(time, averaged(estimate), color=color, ls="--",
                label=rf"estimate $\eta_{{\rm turb}}{drive_symbol}$, mean {estimate[window].mean():.3g}")
        ax.axhline(0.0, **ZERO_LINE)
        ax.axvspan(t_start, t_end, **WINDOW_BAND)
        if not np.isfinite(measured).any():
            ax.text(0.5, 0.5, f"${symbol}$ was not saved by this run", transform=ax.transAxes, ha="center")
        ax.set(ylabel=f"${symbol}$", title=f"${symbol}$,  drive ${drive_symbol}$ = {drive:.4g}")
        ax.legend()

    # The two parts of V_psi_x, each in the colour of its compressive field.
    for name, measured, estimate, label, drive_symbol in (
        ("db_par", run.v_psi_x_db_par, run.v_psi_x_db_par_predicted,
         r"\langle(\delta B_\parallel/B_0)\,\delta u_x\rangle", r"v_S^2 F_B/v_A^2"),
        ("du_par", run.v_psi_x_du_par, run.v_psi_x_du_par_predicted,
         r"-\langle(\delta u_\parallel/v_A)\,\delta B_x/B_0\rangle", r"F_u"),
    ):
        ax_parts.plot(time, averaged(measured), color=COLORS[name], lw=1.2,
                      label=f"${label}$, mean {measured[window].mean():.3g}")
        ax_parts.plot(time, averaged(estimate), color=COLORS[name], ls="--",
                      label=rf"estimate $\eta_{{\rm turb}}{drive_symbol}$, mean {estimate[window].mean():.3g}")
    ax_parts.axhline(0.0, **ZERO_LINE)
    ax_parts.axvspan(t_start, t_end, **WINDOW_BAND)
    if not np.isfinite(run.v_psi_x_db_par).any():
        ax_parts.text(0.5, 0.5, "the parts were not saved and cannot be recovered",
                      transform=ax_parts.transAxes, ha="center")
    ax_parts.set(xlabel="time", ylabel=r"parts of $V_{\psi,x}$", title=r"The two parts of $V_{\psi,x}$")
    ax_parts.legend()

    note = f", every {args.average} saved times averaged" if args.average > 1 else ""
    fig.suptitle(
        f"{run_name(run_dir)}: fluxes across the background gradient{note}\n"
        rf"mean $\chi_A$ = {run.chi_a[window].mean():.3g},  $g$ = {run.p.g:.4g},  "
        rf"$K_{{\rho 0}}$ = {run.p.K_rho0:g},  ${LPERP_LABELS[args.lperp_mode]}$,  "
        rf"${ETA_LABELS[args.eta_mode]}$"
    )
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
