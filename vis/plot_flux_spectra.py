"""Which eddy sizes carry the density flux V_rho_x and the magnetic flux V_psi_x, for one run.

The closure of Squire et al. (arXiv:2607.08036, Eqs. 80 and 85) estimates both
fluxes from outer-scale fluctuations only, so it expects them to be carried
near k_perp ~ 1/l_perp. This figure splits the measured fluxes by k_perp.

    top      flux carried by each k_perp shell (either sign, so a linear axis)
    bottom   running total from k_perp = 0 up to K, plotted at K = the upper
             edge of each shell. V_rho_x is divided by its full value, so the
             curve ends at 1; where it gets there is the smallest eddy needed.

V_psi_x is the sum (black) of its db_par (orange) and du_par (green) parts. Its
running total is not divided by V_psi_x, which can nearly cancel to zero.
Vertical lines are 1/l_perp for the definitions `mean` and `integral` of
vis/run_quantities.py. Values are averages over the saved spectra inside the
averaging window (the last 40% of the run, or [--tmin, --tmax]).

Shells are one box mode wide, so if 1/l_perp is close to the box mode most of
the flux falls in one or two shells because of the box, not the closure.

Reads spectra.csv, scalar_diagnostics.csv and input_copy.input. Runs from
before the flux spectra were saved cannot be plotted.

    python vis/plot_flux_spectra.py RUN_DIRECTORY
    python vis/plot_flux_spectra.py RUN_DIRECTORY --tmin 60 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, LABELS, REFERENCE_LINE, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    KPERP_LABELS, load_run, read_spectra_csv, resolve_lperp, run_directory, run_window,
)

FLUXES = ("V_rho_x", "V_psi_x_db_par", "V_psi_x_du_par")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/flux_spectra.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "flux_spectra.png").expanduser().resolve()
    if not (run_dir / "spectra.csv").is_file():
        raise SystemExit(f"{run_dir / 'spectra.csv'} not found; it is written every t_out_spec when that is > 0.")
    try:
        run = load_run(run_dir, ["drho"])
        window = run_window(run, tmin=args.tmin, tmax=args.tmax)
        spectra = read_spectra_csv(run_dir / "spectra.csv")
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if any(name not in spectra for name in FLUXES):
        raise SystemExit(f"{run_dir / 'spectra.csv'} has no flux spectra; the run is from before they were saved.")

    # The saved spectra inside the same window as the scalar averages.
    t_start, t_end = run.times[window][0], run.times[window][-1]
    times = [time for time in sorted(spectra["V_rho_x"]) if t_start <= time <= t_end]
    if not times:
        raise SystemExit(f"No spectra saved in the window [{t_start:g}, {t_end:g}].")
    kperp = spectra["V_rho_x"][times[0]][0]
    flux = {name: np.mean([spectra[name][time][1] for time in times], axis=0) for name in FLUXES}
    flux["V_psi_x"] = flux["V_psi_x_db_par"] + flux["V_psi_x_du_par"]
    # Shell n holds n dk <= k_perp < (n + 1) dk and is labelled by its centre.
    upper_edge = kperp + kperp[0]

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    (ax_rho, ax_psi), (ax_rho_sum, ax_psi_sum) = axes

    v_rho = flux["V_rho_x"].sum()
    ax_rho.plot(kperp, flux["V_rho_x"], "o-", ms=3, color=COLORS["drho"])
    ax_rho.set(ylabel="flux per shell", title=f"{LABELS['V_rho_x']} = {v_rho:.3g}")
    if v_rho != 0.0:
        ax_rho_sum.plot(upper_edge, np.cumsum(flux["V_rho_x"]) / v_rho, "o-", ms=3, color=COLORS["drho"])
        ax_rho_sum.axhline(1.0, **REFERENCE_LINE)
    else:
        ax_rho_sum.text(0.5, 0.5, "no density flux", transform=ax_rho_sum.transAxes, ha="center")
    ax_rho_sum.set(xlabel=r"$k_\perp$", ylabel=r"share of $V_{\rho,x}$ from eddies below $k_\perp$")

    for name, color, label in (
        ("V_psi_x_db_par", COLORS["db_par"], r"$\langle(\delta B_\parallel/B_0)\,\delta u_x\rangle$"),
        ("V_psi_x_du_par", COLORS["du_par"], r"$-\langle(\delta u_\parallel/v_A)\,\delta B_x/B_0\rangle$"),
        ("V_psi_x", COLORS["total"], r"sum, $V_{\psi,x}$"),
    ):
        ax_psi.plot(kperp, flux[name], "o-", ms=3, color=color, label=f"{label}, total {flux[name].sum():.3g}")
        ax_psi_sum.plot(upper_edge, np.cumsum(flux[name]), "o-", ms=3, color=color)
    ax_psi.set(ylabel="flux per shell", title=r"$V_{\psi,x}$ and its two parts")
    ax_psi_sum.set(xlabel=r"$k_\perp$", ylabel=r"flux from eddies below $k_\perp$")

    for ax in axes.flat:
        ax.axhline(0.0, **ZERO_LINE)
        for mode, style in (("mean", "--"), ("integral", ":")):
            k_outer = resolve_lperp(run.columns, run_dir, mode=mode)[1][window].mean()
            if np.isfinite(k_outer):
                ax.axvline(k_outer, color="0.4", ls=style, lw=1.2,
                           label=rf"$1/\ell_\perp = {KPERP_LABELS[mode]}$ = {k_outer:.3g}")
    ax_rho.legend()
    ax_psi.legend()

    # Shells beyond the dealiasing cutoff hold nothing.
    filled = np.flatnonzero(flux["V_rho_x"] != 0.0)
    ax_rho.set_xscale("log")
    if filled.size:
        ax_rho.set_xlim(right=1.1 * upper_edge[filled[-1]])

    fig.suptitle(f"{run_name(run_dir)}: fluxes across the background gradient by eddy size\n"
                 rf"mean of {len(times)} spectra, t = {times[0]:.4g} to {times[-1]:.4g},  "
                 rf"mean $\chi_A$ = {run.chi_a[window].mean():.3g}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
