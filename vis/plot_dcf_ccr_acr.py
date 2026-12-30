"""The three heating channels of Squire et al. (arXiv:2607.08036) against time: DCF, CCR and ACR.

All are measured from the budget columns of `scalar_diagnostics.csv`, which
are averages over each output interval (so they integrate exactly to the
energy changes; see `rmhdgpu/diagnostics/compressive_channels.py`).

  Q_DCF (direct compressive feedback): buoyancy acting on the compressive
      fluctuations drains the launched wave z+.
          Q_DCF = -w_plus_rhs_buoyancy = -(g/2) <drho z+_x>         positive: z+ loses energy

  Q_CCR (compressively catalysed reflection): the z- made by the compressive
      fluctuations shears z+ apart; z+ cascades and dissipates at the rate
      W+ z-/l_perp (paper Eq. 75), so the heating is the W+ dissipation:
          Q_CCR = -w_plus_rhs_dissipation
      The dashed line is the reflection step that makes this possible, the
      rate buoyancy creates z-:  (g/2) <drho z-_x> = w_minus_rhs_buoyancy.
      It is not heating: z- acts as a catalyst, so a small z- source can
      enable a much larger Q_CCR. Reading -D+ as the cascade rate needs a
      (statistically) steady state and dissipation below the forcing scale;
      vis/plot_zplus_heating.py checks the second.

  Q_ACR (Alfven-catalysed relaxation), paper Eq. 78:
          Q_ACR = Y_U + Y_B + Y_g - div(p V~_psi)
      with p the background thermal pressure. In this box Y_U = 0 (no
      background flow) and the field is straight (curvature 0). The
      divergence term splits as
          div(p V~_psi) = p div(V~_psi) + V~_psi . grad(p)
      The first part is zero: V~_psi is a box average, one constant vector,
      and V~_psi = V_psi because u_perp has no k_perp = 0 mode (no mean flow
      U_perp2). The second part is NOT zero when K_p0 != 0. The solver's
      force balance, K_b0 = g/vA^2 - chi K_p0/gamma, makes it
          V~_psi . grad(p) = (g - vA^2 K_b0) V_psi_x = (chi vA^2 K_p0/gamma) V_psi_x
      so, with Y_B = acr_B = -vA^2 K_b0 V_psi_x and Y_g = acr_g = g V_rho_x,
          Q_ACR = Y_B + Y_g - (g - vA^2 K_b0) V_psi_x = g (V_rho_x - V_psi_x)
      which is the paper's second form of Eq. 78, rho (V_rho - V_psi) . g_eff.
      The pressure work -(g - vA^2 K_b0) V_psi_x is drawn with Y_B and Y_g;
      the three thin solid ACR lines add up to Q_ACR. V_psi_x is the interval
      average -acr_B/(vA^2 K_b0); only when K_b0 = 0 (and g != 0) is the
      instantaneous V_psi_x column used instead. g, vA and K_b0 come from the
      run's input_copy.input.
      The thermal part Y_th (acr_th) is drawn dashed for comparison but is
      NOT added to Q_ACR: the paper keeps it in the thermal budget, not in
      the heating, because what it powers is dissipated back into heat.
      Note Y_g = -Q_DCF + (z- source), so Q_ACR and Q_DCF can largely
      cancel (paper Sec. III.5).

Forcing is not drawn; in a steady state Q_DCF + Q_CCR equals the forcing
power into W+ (`w_plus_rhs_forcing`, see vis/plot_energy_budgets.py).
Each legend entry gives its mean over the shaded window (default: last 40% of
the run), and the same means go to a CSV next to the figure (dcf_ccr_acr.csv,
or the --output path with .csv). `--average N` merges every N output
intervals into one to smooth the curves.

    python vis/plot_dcf_ccr_acr.py RUN_DIRECTORY
    python vis/plot_dcf_ccr_acr.py RUN_DIRECTORY --tmin 100 --average 10 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, LABELS, WINDOW_BAND, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    budget_rows, interval_mean, load_parameters, merged_interval_ends, merged_rate, read_columns,
    run_directory, write_summary_csv,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Merge every N output intervals into one for plotting (default 1: as saved).")
    parser.add_argument("--output", type=Path,
                        help="Image path; default: RUN_DIRECTORY/dcf_ccr_acr.png. The CSV goes next to it.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "dcf_ccr_acr.png").expanduser().resolve()

    try:
        columns = read_columns(run_dir / "scalar_diagnostics.csv")
        p = load_parameters(run_dir)
        rows = budget_rows(columns["time"], tmin=args.tmin, tmax=args.tmax)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    needed = ["w_plus_rhs_buoyancy", "w_minus_rhs_buoyancy", "w_plus_rhs_dissipation",
              "total_energy_rhs_acr_B", "total_energy_rhs_acr_g", "total_energy_rhs_acr_th"]
    missing = [name for name in needed if name not in columns]
    if missing:
        raise SystemExit(f"{run_dir}/scalar_diagnostics.csv has no {', '.join(missing)} columns.")
    time = columns["time"]

    # Every channel as an interval-averaged rate (row i covers (t_{i-1}, t_i]).
    channels = {
        "Q_DCF": -columns["w_plus_rhs_buoyancy"],
        "Q_CCR": -columns["w_plus_rhs_dissipation"],
        "reflection_z_minus": columns["w_minus_rhs_buoyancy"],
        "Y_B": columns["total_energy_rhs_acr_B"],
        "Y_g": columns["total_energy_rhs_acr_g"],
        "Y_th": columns["total_energy_rhs_acr_th"],  # drawn only, not part of Q_ACR
    }
    # Y_U = 0 and p div(V~_psi) = 0 in this box, but V~_psi . grad(p) is not
    # (see the module docstring): Q_ACR = Y_B + Y_g - (g - vA^2 K_b0) V_psi_x.
    pressure_gradient = p.g - p.vA**2 * p.K_b0  # = chi vA^2 K_p0 / gamma by force balance
    # K_b0 = g/vA^2 - chi K_p0/gamma can come out as round-off (~1e-18) when the
    # input balances g against K_p0; dividing acr_B by that would amplify CSV rounding.
    if abs(p.vA**2 * p.K_b0) > 1e-10 * (abs(p.g) + abs(pressure_gradient)):
        v_psi_x = -channels["Y_B"] / (p.vA**2 * p.K_b0)  # interval average, like the budget columns
    elif pressure_gradient == 0.0:
        v_psi_x = np.zeros_like(time)  # g = K_p0 = 0: no pressure gradient, nothing to multiply
    elif "V_psi_x" in columns:
        print("K_b0 = 0: using the instantaneous V_psi_x column for the pressure work (not an interval average).")
        v_psi_x = columns["V_psi_x"]
    else:
        raise SystemExit(f"{run_dir}/scalar_diagnostics.csv has no V_psi_x column, needed when K_b0 = 0.")
    channels["pressure_work"] = -pressure_gradient * v_psi_x
    channels["Q_ACR"] = channels["Y_B"] + channels["Y_g"] + channels["pressure_work"]

    # Window means, each row weighted by its interval.
    means = {name: interval_mean(series, time, rows) for name, series in channels.items()}
    t_start, t_end = time[rows[0] - 1], time[rows[-1]]
    write_summary_csv([{"channel": name, "window_mean": f"{value:.10e}", "t_start": t_start, "t_end": t_end}
                       for name, value in means.items()], output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_dcf, ax_ccr, ax_acr) = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True)

    # Each heating channel is thick. Dashed lines are not heating: the z- source in the
    # CCR panel, and the thermal part of the ACR panel. Each legend entry has its window mean.
    ends = merged_interval_ends(time, args.average)
    t_mid = 0.5 * (time[ends][1:] + time[ends][:-1])
    for ax, name, label, color, style, width in (
        (ax_dcf, "Q_DCF", r"$Q_{DCF} = -\frac{g}{2}\langle\delta\rho\, z^+_x\rangle$", COLORS["buoyancy"], "-", 1.8),
        (ax_ccr, "Q_CCR", r"$Q_{CCR} = -D^+$ ($W^+$ dissipation)", COLORS["dissipation"], "-", 1.8),
        (ax_ccr, "reflection_z_minus", r"reflection: $z^-$ created, $\frac{g}{2}\langle\delta\rho\, z^-_x\rangle$",
         COLORS["z_minus"], "--", 1.0),
        (ax_acr, "Q_ACR", r"$Q_{ACR} = g\,(V_{\rho,x} - V_{\psi,x})$", COLORS["total"], "-", 1.8),
        (ax_acr, "Y_B", LABELS["acr_B"], COLORS["acr_B"], "-", 1.0),
        (ax_acr, "Y_g", LABELS["acr_g"], COLORS["acr_g"], "-", 1.0),
        (ax_acr, "pressure_work", LABELS["pressure_work"], COLORS["pressure_work"], "-", 1.0),
        (ax_acr, "Y_th", LABELS["acr_th"] + r" (not in $Q_{ACR}$)", COLORS["acr_th"], "--", 1.0),
    ):
        ax.plot(t_mid, merged_rate(channels[name], time, ends), color=color, ls=style, lw=width,
                label=f"{label}, mean {means[name]:.2e}")
    for ax, title in zip((ax_dcf, ax_ccr, ax_acr), ("DCF", "CCR", "ACR")):
        ax.axhline(0.0, **ZERO_LINE)
        ax.axvspan(t_start, t_end, **WINDOW_BAND)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        ax.set(title=title, xlabel="time", ylabel="rate")
        ax.legend()

    merged_note = f", every {args.average} output intervals merged" if args.average > 1 else ""
    fig.suptitle(f"{run_name(run_dir)}: DCF, CCR and ACR heating{merged_note} "
                 f"(window t = {t_start:.3g} to {t_end:.3g})")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
