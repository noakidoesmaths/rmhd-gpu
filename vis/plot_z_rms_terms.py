"""How big each term of the local-in-z energy budgets is: the rms over z.

At each z every energy has its own budget (see `rmhdgpu/diagnostics/z_profiles.py`):

    d_t W+(z)      = -vA d_z W+(z) + buoyancy+(z) + dissipation+(z)
    d_t W-(z)      = +vA d_z W-(z) + buoyancy-(z) + dissipation-(z)
    d_t W_par^u(z) = drive_KB(z) + exchange_lin(z) + exchange_nl(z) + dissipation(z)
    d_t W_par^B(z) = drive_KBKp(z) + exchange_lin(z) + exchange_nl(z) + dissipation(z)
    d_t W^p(z)     = the W_par^B terms / chi
    d_t W_s(z)     = drive_Ks(z) + dissipation(z)

The transport terms (vA d_z W±) average to zero over z, so their box mean says
nothing about how big they are. Their rms over z does:

    rms  = sqrt( < f(z)^2 >_{z, t} )      how big the term is, mean and z-structure together
    mean = < f(z) >_{z, t}                the box-averaged term (0 for transport)

One panel per energy: the rms over z of each term against time. The legend
gives each term's share of the summed rms of that energy's terms over the
shaded window. The window means are written to a CSV next to the figure:
the rms and mean of each term, plus the saved d_t W(z) and the local
residual d_t W(z) - sum of the terms (not drawn; the residual is only the
small part of the nonlinear terms that the dealiasing truncation leaves at
each z, about 1% of d_t W in a 32^3 test run).

Reads `z_profiles.csv` (and, for older runs, the vA column of
`scalar_diagnostics.csv`, or `--vA`). Runs made before 2026-11-21 have no
`<energy>_dt` profiles. For those the script falls back to four budgets (W+,
W-, the three slow-mode energies together, W_s) without d_t W or residual.

    python vis/plot_z_rms_terms.py RUN_DIRECTORY
    python vis/plot_z_rms_terms.py RUN_DIRECTORY --tmin 5 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rmhdgpu.diagnostics.z_profiles import Z_PROFILE_LOCAL_BUDGETS
from vis._matplotlib import (
    COLORS, LABELS, WINDOW_BAND, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import read_z_profiles, run_directory, saved_alfven_speed, write_summary_csv

SLOW_LABEL = r"$W_\parallel^u + W_\parallel^B + W^p$"  # the older runs' combined slow-mode budget


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--vA", type=float, default=None,
                        help="Alfven speed (older runs only); default: the vA column of scalar_diagnostics.csv.")
    parser.add_argument("--output", type=Path,
                        help="Image path; default: RUN_DIRECTORY/z_rms_terms.png. The CSV goes next to it.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "z_rms_terms.png").expanduser().resolve()

    # Read the profiles into arrays of shape (time, z).
    try:
        times, z, profiles = read_z_profiles(run_dir)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    # Each budget: {term: (time, z) array}, plus its d_t W(z) when the run saved it.
    budgets, rates = {}, {}
    if "w_plus_dt" in profiles:
        for energy, terms in Z_PROFILE_LOCAL_BUDGETS.items():
            budgets[energy] = {term: profiles[f"{energy}_{term}"] for term in terms}
            rates[energy] = profiles[f"{energy}_dt"]
    else:
        # Older runs: transport from the W± profiles, slow-mode energies only together.
        vA = args.vA if args.vA is not None else saved_alfven_speed(run_dir)
        if vA is None:
            raise SystemExit(f"{run_dir} has no saved vA; give it with --vA.")
        k = 2.0 * np.pi * np.fft.rfftfreq(z.size, d=z[1] - z[0])

        def d_dz(profile):
            return np.fft.irfft(1j * k * np.fft.rfft(profile, axis=1), n=z.size, axis=1)

        budgets = {
            "w_plus": {"transport": -vA * d_dz(profiles["w_plus"]), "buoyancy": profiles["w_plus_buoyancy"],
                       "dissipation": profiles.get("w_plus_dissipation")},
            "w_minus": {"transport": vA * d_dz(profiles["w_minus"]), "buoyancy": profiles["w_minus_buoyancy"],
                        "dissipation": profiles.get("w_minus_dissipation")},
            "slow": {"transport": -d_dz(profiles["slow_flux"]), "drive_KB": profiles["w_par_u_drive_KB"],
                     "drive_KBKp": profiles["w_par_bp_drive_KBKp"], "dissipation": profiles.get("slow_dissipation")},
            "w_s": {"drive_Ks": profiles["w_s_drive_Ks"], "dissipation": profiles.get("w_s_dissipation")},
        }
        budgets = {name: {term: values for term, values in terms.items() if values is not None}
                   for name, terms in budgets.items()}

    # Saved profiles to average over: by default the last 40% of the run. Each
    # profile is a full sample on its own, so one profile is enough.
    start = args.tmin if args.tmin is not None else times[-1] - 0.4 * (times[-1] - times[0])
    end = args.tmax if args.tmax is not None else times[-1]
    window = (times >= start) & (times <= end)
    if not window.any():
        raise SystemExit(f"No saved profiles between t = {start:g} and {end:g}.")

    def rms(values):
        return float(np.sqrt(np.mean(values[window] ** 2)))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    ncols = 3
    nrows = -(-len(budgets) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(19, 4.8 * nrows), squeeze=False)
    t_start, t_end = times[window][0], times[window][-1]
    table = []  # one row per (budget, term), written to the CSV

    def table_row(budget, term, rms_value, mean_value, share):
        return {"budget": budget, "term": term, "rms_over_z": f"{rms_value:.10e}", "mean": f"{mean_value:.10e}",
                "rms_share": f"{share:.4f}", "t_start": t_start, "t_end": t_end}

    for ax, (budget, terms) in zip(axes.flat, budgets.items()):
        # A term that is exactly zero (e.g. the grad-B drive when K_b0 = 0) is not drawn.
        terms = {term: values for term, values in terms.items() if np.any(values != 0.0)}
        term_rms = {term: rms(values) for term, values in terms.items()}
        term_mean = {term: float(np.mean(values[window])) for term, values in terms.items()}
        total = sum(term_rms.values()) or 1.0
        for term in terms:
            table.append(table_row(budget, term, term_rms[term], term_mean[term], term_rms[term] / total))

        # The rms over z of every term against time; the legend gives each
        # term's share of the summed rms over the shaded window.
        for term, values in terms.items():
            ax.plot(times, np.sqrt(np.mean(values**2, axis=1)), color=COLORS.get(term),
                    label=f"{LABELS.get(term, term)} ({term_rms[term] / total:.0%})")
        if budget in rates:
            residual = rates[budget] - sum(terms.values())
            table.append(table_row(budget, "dt", rms(rates[budget]), float(np.mean(rates[budget][window])), np.nan))
            table.append(table_row(budget, "residual", rms(residual), float(np.mean(residual[window])), np.nan))
        ax.axvspan(t_start, t_end, **WINDOW_BAND)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        ax.set(title=f"{LABELS.get(budget, SLOW_LABEL)} budget", xlabel="time", ylabel="rms over z")
        ax.legend(title="share of summed rms in window")
    for ax in list(axes.flat)[len(budgets):]:
        ax.axis("off")

    write_summary_csv(table, output.with_suffix(".csv"))
    fig.suptitle(f"{run_name(run_dir)}: rms over z of each local budget term, "
                 f"window t = {t_start:.3g} to {t_end:.3g} ({window.sum()} profiles)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
