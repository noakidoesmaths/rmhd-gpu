"""True net turbulent heating Q_net and its channel breakdown, for one run or a scan.

In inhomogeneous RMHD (Squire et al., arXiv:2607.08036), individual heating
channels can cancel or recycle thermal energy:

    Q_DCF  = -w_plus_rhs_buoyancy         buoyancy drain on z+; mostly cancels Y_g
    Q_CCR  = -w_plus_rhs_dissipation      z+ cascade dissipation (-D+); genuine heating
    Q_ACR  = Y_B + Y_g + pressure_work    background free-energy release = g(V_rho_x - V_psi_x)
    Y_th   = total_energy_rhs_acr_th      thermal free-energy exchange; NOT net heating

with pressure_work = -(g - vA^2 K_b0) V_psi_x (zero when K_p0 = 0). Summing the
three channels gives the true net heating rate:

    Q_net = Q_CCR + Q_DCF + Q_ACR
          = Q_CCR + (Q_DCF + Y_g) + (Y_B + pressure_work)

In a steady state without projection losses, Q_net matches the dissipation-side
cross-check:

    Q_net_diss = -total_energy_rhs_dissipation - Y_th + pressure_work

Panels available via --panels (choose any one or more):

    time   (1 run)     Q_net, Q_net_diss, Q_CCR, and Q_DCF + Q_ACR against time
    rates  (any runs)  window-averaged rates against chi_A (default) or K_rho0
    share  (any runs)  percentage split of Q_net into Q_CCR, magnetic/flux ACR,
                       and z- reflection

Defaults: `time` for 1 run, `rates share` for multiple runs. Window means are
also saved to a CSV next to the figure (net_heating.csv, or --output with .csv).
Every rate is a budget column averaged over its output interval, so window means
and merged intervals (--average) are weighted by the interval length.

Reads scalar_diagnostics.csv and input_copy.input of each run.

    python vis/plot_net_heating.py RUN_DIRECTORY --average 50 --show
    python vis/plot_net_heating.py "examples/outputs_aoraki_md_Krho02/project_false/ener_*" --show
    python vis/plot_net_heating.py RUN_1 RUN_2 --panels rates --show
    python vis/plot_net_heating.py RUN_1 RUN_2 --panels share --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, REFERENCE_LINE, WINDOW_BAND, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    block_error, budget_rows, default_output_dir, describe_window, elsasser_rms, interval_mean, load_parameters,
    merged_interval_ends, merged_rate, read_columns, resolve_run_dirs, run_labels, turbulence_strength,
    write_summary_csv,
)

PANELS = ("time", "rates", "share")
REQUIRED_COLUMNS = (
    "w_plus_rhs_buoyancy",
    "w_minus_rhs_buoyancy",
    "w_plus_rhs_dissipation",
    "total_energy_rhs_acr_B",
    "total_energy_rhs_acr_g",
    "total_energy_rhs_acr_th",
    "total_energy_rhs_dissipation",
)
Q_NET_LABEL = r"$Q_{\rm net} = Q_{\rm CCR} + Q_{\rm DCF} + Q_{\rm ACR}$"
Q_CCR_LABEL = r"$Q_{\rm CCR} = -D^+$"
Q_DCF_ACR_LABEL = r"$Q_{\rm DCF} + Q_{\rm ACR}$"


def load_net_heating(run_dir, *, tmin=None, tmax=None, tail_fraction=0.4, n_blocks=5, columns=None):
    """The net heating of one run: (time series by name, window means by name).

    The series are the interval-averaged rates of every saved row; the means
    are what is written to the summary CSV. Pass the `columns` of an already
    loaded run (`load_run(...).columns`) to avoid reading a large CSV twice.
    """
    csv_path = run_dir / "scalar_diagnostics.csv"
    if columns is None:
        columns = read_columns(csv_path)
    missing = [name for name in REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"{csv_path} is missing {', '.join(missing)}.")

    p = load_parameters(run_dir)
    time = columns["time"]
    rows = budget_rows(time, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    interval = time[rows] - time[rows - 1]

    q_ccr = -columns["w_plus_rhs_dissipation"]
    q_dcf = -columns["w_plus_rhs_buoyancy"]
    reflection = columns["w_minus_rhs_buoyancy"]
    y_b = columns["total_energy_rhs_acr_B"]
    y_g = columns["total_energy_rhs_acr_g"]
    y_th = columns["total_energy_rhs_acr_th"]
    d_tot = -columns["total_energy_rhs_dissipation"]

    # Pressure work -(g - vA^2 K_b0) V_psi_x, using the interval-averaged V_psi_x from Y_B when K_b0 != 0.
    pressure_gradient = p.g - p.vA**2 * p.K_b0
    if abs(p.vA**2 * p.K_b0) > 1e-10 * (abs(p.g) + abs(pressure_gradient)):
        v_psi_x = -y_b / (p.vA**2 * p.K_b0)
    elif pressure_gradient == 0.0:
        v_psi_x = np.zeros_like(time)
    elif "V_psi_x" in columns:
        print(f"{run_name(run_dir)}: K_b0 = 0; using instantaneous V_psi_x for pressure work.")
        v_psi_x = columns["V_psi_x"]
    else:
        raise ValueError(f"{csv_path} has no V_psi_x column, needed when K_b0 = 0 and K_p0 != 0.")

    pressure_work = -pressure_gradient * v_psi_x
    mag_acr = y_b + pressure_work   # = -g V_psi_x
    q_acr = y_g + mag_acr           # = g (V_rho_x - V_psi_x)
    q_dcf_acr = q_dcf + q_acr       # = g (V_rho_x^- - V_psi_x)
    q_net = q_ccr + q_dcf_acr
    q_net_diss = d_tot - y_th + pressure_work

    chi_a = np.nan
    if {"w_plus", "k_perp_plus", "k_prl_plus"} <= columns.keys():
        z_plus = elsasser_rms(columns["w_plus"])
        chi_a = float(np.nanmean(turbulence_strength(z_plus, columns["k_perp_plus"], columns["k_prl_plus"], p.vA)[rows]))

    means = {
        "run": run_name(run_dir),
        "t_start": float(time[rows[0] - 1]),
        "t_end": float(time[rows[-1]]),
        "K_rho0": float(p.K_rho0),
        "K_b0": float(p.K_b0),
        "chi_A": chi_a,
        "Q_net": interval_mean(q_net, time, rows),
        "Q_net_err": block_error(q_net[rows], n_blocks, weights=interval),
        "Q_net_diss": interval_mean(q_net_diss, time, rows),
        "Q_CCR": interval_mean(q_ccr, time, rows),
        "Q_CCR_err": block_error(q_ccr[rows], n_blocks, weights=interval),
        "Q_DCF": interval_mean(q_dcf, time, rows),
        "Q_DCF_err": block_error(q_dcf[rows], n_blocks, weights=interval),
        "Q_ACR": interval_mean(q_acr, time, rows),
        "Q_ACR_err": block_error(q_acr[rows], n_blocks, weights=interval),
        "Q_DCF_ACR": interval_mean(q_dcf_acr, time, rows),
        "Q_DCF_ACR_err": block_error(q_dcf_acr[rows], n_blocks, weights=interval),
        "pressure_work": interval_mean(pressure_work, time, rows),
        "D_tot": interval_mean(d_tot, time, rows),
        "Y_th": interval_mean(y_th, time, rows),
    }
    for name, part in (("share_CCR", q_ccr), ("share_mag_ACR", mag_acr), ("share_refl", reflection)):
        means[name] = interval_mean(part, time, rows) / means["Q_net"] if means["Q_net"] != 0.0 else np.nan
    series = {"time": time, "Q_net": q_net, "Q_net_diss": q_net_diss, "Q_CCR": q_ccr,
              "Q_DCF": q_dcf, "Q_ACR": q_acr, "Q_DCF_ACR": q_dcf_acr}
    return series, means


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--panels", nargs="+", choices=PANELS,
                        help="Panels to draw: time, rates, share. Default: `time` (1 run), `rates share` (many).")
    parser.add_argument("--x", dest="x_key", choices=("chi_A", "K_rho0"), default="chi_A",
                        help="Horizontal axis for `rates`: chi_A (default) or K_rho0.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run (default 0.4).")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Merge every N output intervals in the `time` panel (default 1).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    parser.add_argument("--no-labels", "--no-point-labels", action="store_true", help="Omit run labels on the `rates` panel.")
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: net_heating.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")


    try:
        run_dirs = resolve_run_dirs(args.paths)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    panels = list(dict.fromkeys(args.panels or (["time"] if len(run_dirs) == 1 else ["rates", "share"])))
    if len(run_dirs) > 1 and "time" in panels:
        parser.error(f"Panel `time` requires a single run directory (got {len(run_dirs)}).")
    output = (args.output or default_output_dir(run_dirs) / "net_heating.png").expanduser().resolve()

    all_series, means = [], []
    try:
        for run_dir in run_dirs:
            run_series, run_means = load_net_heating(run_dir, tmin=args.tmin, tmax=args.tmax,
                                                     tail_fraction=args.tail_fraction, n_blocks=args.blocks)
            all_series.append(run_series)
            means.append(run_means)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None

    print(f"{'run':<34} {'window':>11} {'chi_A':>6} {'Q_net':>10} {'Q_net_diss':>10} "
          f"{'Q_CCR':>10} {'DCF+ACR':>10} {'CCR%':>6} {'mag%':>6}")
    for row in means:
        window = f"{row['t_start']:.3g}-{row['t_end']:.3g}"
        print(f"{row['run']:<34} {window:>11} {row['chi_A']:>6.2f} {row['Q_net']:>10.2e} {row['Q_net_diss']:>10.2e} "
              f"{row['Q_CCR']:>10.2e} {row['Q_DCF_ACR']:>10.2e} {100 * row['share_CCR']:>5.1f}% "
              f"{100 * row['share_mag_ACR']:>5.1f}%")
    write_summary_csv(means, output.with_suffix(".csv"))

    # The dissipation-side check contains the pressure work only when there is some.
    has_pressure_work = any(abs(row["pressure_work"]) > 1e-12 * max(abs(row["Q_net"]), abs(row["D_tot"]), 1.0)
                            for row in means)
    q_net_diss_label = (r"$D_{\rm tot} - Y_{\rm th} - \tilde V_\psi\cdot\nabla p$" if has_pressure_work
                        else r"$D_{\rm tot} - Y_{\rm th}$")
    labels = run_labels(run_dirs)

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.4 if len(panels) == 1 else 6.6 * len(panels), 5.2),
                             squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        if panel == "time":
            # Net heating and its two surviving parts against time, for one run.
            series, mean = all_series[0], means[0]
            time = series["time"]
            ends = merged_interval_ends(time, args.average)
            t_mid = 0.5 * (time[ends][1:] + time[ends][:-1])
            for name, label, color, style, width in (
                ("Q_net", Q_NET_LABEL, COLORS["total"], "-", 2.0),
                ("Q_net_diss", q_net_diss_label, "0.45", "--", 1.4),
                ("Q_CCR", Q_CCR_LABEL, COLORS["dissipation"], "-", 1.4),
                ("Q_DCF_ACR", Q_DCF_ACR_LABEL, COLORS["dcf_acr"], "-", 1.4),
            ):
                ax.plot(t_mid, merged_rate(series[name], time, ends), color=color, ls=style, lw=width,
                        label=f"{label}, mean {mean[name]:.2e}")
            ax.axhline(0.0, **ZERO_LINE)
            ax.axvspan(mean["t_start"], mean["t_end"], **WINDOW_BAND)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
            note = f" ({args.average} intervals merged)" if args.average > 1 else ""
            ax.set(title=f"Net heating against time{note}", xlabel="time", ylabel="heating rate")
            ax.legend()

        elif panel == "rates":
            # Window means against chi_A or K_rho0, one point per run.
            x = np.array([row[args.x_key] for row in means])
            shown = []
            for name, label, color, marker, size in (
                ("Q_net", Q_NET_LABEL, COLORS["total"], "o", 7),
                ("Q_net_diss", q_net_diss_label, "0.35", "s", 8),
                ("Q_CCR", Q_CCR_LABEL, COLORS["dissipation"], "^", 6.5),
                ("Q_DCF_ACR", Q_DCF_ACR_LABEL, COLORS["dcf_acr"], "v", 6.5),
            ):
                values = np.array([row[name] for row in means])
                shown.append(values)
                if name == "Q_net_diss":  # hollow, so the Q_net point it should match shows inside
                    ax.plot(x, values, ls="none", marker=marker, ms=size, mfc="none", mec=color, mew=1.4, label=label)
                    continue
                errors = np.array([row[name + "_err"] for row in means])
                ax.errorbar(x, values, yerr=errors if np.isfinite(errors).any() else None, ls="none",
                            marker=marker, ms=size, color=color, capsize=3, label=label)
            if not (args.no_labels or args.thesis):
                for x_value, y_value, label in zip(x, shown[0], labels):
                    if np.isfinite(x_value) and np.isfinite(y_value):
                        ax.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(4, 4),
                                    fontsize="x-small", color="0.3")
                ax.margins(x=0.14)
            if args.x_key == "chi_A":
                ax.axvline(1.0, **REFERENCE_LINE)
                if np.all(x > 0):
                    ax.set_xscale("log")
                xlabel = r"$\chi_A = z^+_{\rm rms}\langle k_\perp\rangle/(v_A\langle k_\parallel\rangle)$"
            else:
                xlabel = r"$K_{\rho 0}$ (background density gradient)"
            # symlog only when something is not positive; otherwise plain log is cleaner.
            finite = np.concatenate(shown)
            finite = finite[np.isfinite(finite)]
            if np.any(finite <= 0.0):
                nonzero = np.abs(finite[finite != 0.0])
                ax.set_yscale("symlog", linthresh=10.0 ** np.floor(np.log10(nonzero.min())) if nonzero.size else 1e-4)
                ax.axhline(0.0, **ZERO_LINE)
            elif finite.size:
                ax.set_yscale("log")
            ax.grid(which="both")
            ax.set(xlabel=xlabel, ylabel="heating rate", title="Net heating and components")
            ax.legend()

        else:
            # Share of Q_net carried by each part. Negative shares are stacked below zero.
            x = np.arange(len(means), dtype=float)
            top, bottom = np.zeros(len(means)), np.zeros(len(means))
            for name, label, color, text_color in (
                ("share_CCR", r"$Q_{\rm CCR}$ ($-D^+$)", COLORS["dissipation"], "white"),
                ("share_mag_ACR", r"magnetic / flux ACR ($-g V_{\psi,x}$)", COLORS["acr_B"], "black"),
                ("share_refl", r"$z^-$ reflection ($g V_{\rho,x}^-$)", COLORS["z_minus"], "black"),
            ):
                percent = np.array([100.0 * row[name] for row in means])
                height = np.nan_to_num(percent)
                start = np.where(height >= 0.0, top, bottom)
                ax.bar(x, height, bottom=start, width=0.58, color=color, edgecolor="black", lw=0.6, alpha=0.88,
                       label=label)
                for index, value in enumerate(percent):
                    if abs(value) >= 7.0:  # a thinner bar has no room for its number
                        ax.text(x[index], start[index] + 0.5 * value, f"{value:.0f}%", ha="center", va="center",
                                color=text_color, fontweight="bold")
                top += np.maximum(height, 0.0)
                bottom += np.minimum(height, 0.0)
            ax.axhline(0.0, **ZERO_LINE)
            ax.axhline(100.0, **REFERENCE_LINE)
            ax.set_xticks(x, labels, rotation=20, ha="right")
            ax.set(ylabel=r"share of $Q_{\rm net}$ (%)", title=r"Composition of $Q_{\rm net}$")
            if np.all(bottom == 0.0):
                ax.set_ylim(0.0, max(108.0, 1.08 * top.max()))
            ax.legend()

    if len(run_dirs) == 1:
        title = (f"{run_name(run_dirs[0])}: net heating "
                 f"(window t = {means[0]['t_start']:.3g} to {means[0]['t_end']:.3g})")
    else:
        title = f"Net heating: {describe_window(args.tmin, args.tmax, args.tail_fraction)}"
    fig.suptitle(title)
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
