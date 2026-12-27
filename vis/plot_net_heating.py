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

from vis._matplotlib import COLORS, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    budget_rows,
    default_output_dir,
    describe_window,
    elsasser_rms,
    load_parameters,
    read_columns,
    resolve_run_dirs,
    turbulence_strength,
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


def weighted_mean(series, rows, dt):
    return float(np.sum(series[rows] * dt) / dt.sum())


def block_error(series, rows, dt, n_blocks):
    """Standard error of the interval-weighted mean across contiguous blocks."""
    if n_blocks < 2 or rows.size < 2 * n_blocks:
        return np.nan
    vals = series[rows]
    means = [np.sum(vals[i] * dt[i]) / dt[i].sum() for i in np.array_split(np.arange(rows.size), n_blocks)]
    return float(np.std(means, ddof=1) / np.sqrt(n_blocks))


def diss_check_label(has_pwork):
    if has_pwork:
        return r"$D_{\rm tot} - Y_{\rm th} - \tilde V_\psi\cdot\nabla p$"
    return r"$D_{\rm tot} - Y_{\rm th}$"


def load_net_heating(run_dir, *, tmin=None, tmax=None, tail_fraction=0.4, n_blocks=5):
    """Read one run and compute net heating time series and window-averaged summary."""
    csv_path = run_dir / "scalar_diagnostics.csv"
    cols = read_columns(csv_path)
    missing = [name for name in REQUIRED_COLUMNS if name not in cols]
    if missing:
        raise ValueError(f"{csv_path} is missing {', '.join(missing)}.")

    p = load_parameters(run_dir)
    time = cols["time"]
    rows = budget_rows(time, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    dt = time[rows] - time[rows - 1]
    t_start, t_end = float(time[rows[0] - 1]), float(time[rows[-1]])

    q_ccr = -cols["w_plus_rhs_dissipation"]
    q_dcf = -cols["w_plus_rhs_buoyancy"]
    refl = cols["w_minus_rhs_buoyancy"]
    y_b = cols["total_energy_rhs_acr_B"]
    y_g = cols["total_energy_rhs_acr_g"]
    y_th = cols["total_energy_rhs_acr_th"]
    d_tot = -cols["total_energy_rhs_dissipation"]

    # Pressure work -(g - vA^2 K_b0) V_psi_x, using the interval-averaged V_psi_x from Y_B when K_b0 != 0.
    pgrad = p.g - p.vA**2 * p.K_b0
    if abs(p.vA**2 * p.K_b0) > 1e-10 * (abs(p.g) + abs(pgrad)):
        v_psi_x = -y_b / (p.vA**2 * p.K_b0)
    elif pgrad == 0.0:
        v_psi_x = np.zeros_like(time)
    elif "V_psi_x" in cols:
        print(f"{run_name(run_dir)}: K_b0 = 0; using instantaneous V_psi_x for pressure work.")
        v_psi_x = cols["V_psi_x"]
    else:
        raise ValueError(f"{csv_path} has no V_psi_x column, needed when K_b0 = 0 and K_p0 != 0.")

    p_work = -pgrad * v_psi_x
    mag_acr = y_b + p_work          # = -g V_psi_x
    q_acr = y_g + mag_acr           # = g (V_rho_x - V_psi_x)
    q_dcf_acr = q_dcf + q_acr       # = g (V_rho_x^- - V_psi_x)
    q_net = q_ccr + q_dcf_acr
    q_net_diss = d_tot - y_th + p_work

    chi_a = np.nan
    if {"w_plus", "k_perp_plus", "k_prl_plus"} <= cols.keys():
        z_plus = elsasser_rms(cols["w_plus"])
        chi_a = float(np.nanmean(turbulence_strength(z_plus, cols["k_perp_plus"], cols["k_prl_plus"], p.vA)[rows]))

    mean = lambda arr: weighted_mean(arr, rows, dt)
    err = lambda arr: block_error(arr, rows, dt, n_blocks)
    q_net_m = mean(q_net)
    share = lambda val: (val / q_net_m) if abs(q_net_m) > 0.0 else np.nan

    summary = {
        "run": run_name(run_dir),
        "t_start": t_start,
        "t_end": t_end,
        "K_rho0": float(p.K_rho0),
        "K_b0": float(p.K_b0),
        "chi_A": chi_a,
        "Q_net": q_net_m,
        "Q_net_err": err(q_net),
        "Q_net_diss": mean(q_net_diss),
        "Q_CCR": mean(q_ccr),
        "Q_CCR_err": err(q_ccr),
        "Q_DCF": mean(q_dcf),
        "Q_ACR": mean(q_acr),
        "Q_DCF_ACR": mean(q_dcf_acr),
        "Q_DCF_ACR_err": err(q_dcf_acr),
        "pressure_work": mean(p_work),
        "D_tot": mean(d_tot),
        "Y_th": mean(y_th),
        "share_CCR": share(mean(q_ccr)),
        "share_mag_ACR": share(mean(mag_acr)),
        "share_refl": share(mean(refl)),
    }
    return {
        "time": time,
        "t_start": t_start,
        "t_end": t_end,
        "Q_net": q_net,
        "Q_net_diss": q_net_diss,
        "Q_CCR": q_ccr,
        "Q_DCF_ACR": q_dcf_acr,
        "summary": summary,
    }


def short_labels(run_dirs):
    """Shortest part of parent/run that distinguishes all runs."""
    if len(run_dirs) == 1 or len({d.parent for d in run_dirs}) == 1:
        return [d.name for d in run_dirs]
    if len({d.name for d in run_dirs}) == 1:
        return [d.parent.name for d in run_dirs]
    return [run_name(d) for d in run_dirs]


def draw_time(ax, run, *, average):
    """Net heating and its two surviving parts against time, for one run."""
    time = run["time"]
    step = max(average, 1)
    ends = np.arange(0, time.size, step)
    if ends[-1] != time.size - 1:
        ends = np.append(ends, time.size - 1)
    dt_rows = np.diff(time, prepend=time[0])
    t_mid = 0.5 * (time[ends][1:] + time[ends][:-1])

    def merged(arr):
        return np.diff(np.cumsum(arr * dt_rows)[ends]) / np.diff(time[ends])

    s = run["summary"]
    has_pwork = abs(s["pressure_work"]) > 1e-12 * max(abs(s["Q_net"]), abs(s["D_tot"]), 1.0)
    ax.plot(t_mid, merged(run["Q_net"]), color=COLORS["total"], lw=2.0,
            label=rf"$Q_{{\rm net}} = Q_{{\rm CCR}} + Q_{{\rm DCF}} + Q_{{\rm ACR}}$, mean {s['Q_net']:.2e}")
    ax.plot(t_mid, merged(run["Q_net_diss"]), color="0.45", ls="--", lw=1.4,
            label=f"{diss_check_label(has_pwork)}, mean {s['Q_net_diss']:.2e}")
    ax.plot(t_mid, merged(run["Q_CCR"]), color=COLORS["dissipation"], lw=1.4,
            label=rf"$Q_{{\rm CCR}} = -D^+$, mean {s['Q_CCR']:.2e}")
    ax.plot(t_mid, merged(run["Q_DCF_ACR"]), color=COLORS["db_par"], lw=1.4,
            label=rf"$Q_{{\rm DCF}} + Q_{{\rm ACR}}$, mean {s['Q_DCF_ACR']:.2e}")

    ax.axhline(0.0, color="black", lw=0.6)
    ax.axvspan(run["t_start"], run["t_end"], color="0.92", zorder=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    note = f" ({step} intervals merged)" if step > 1 else ""
    ax.set(title=f"Net heating against time{note}", xlabel="time", ylabel="heating rate")
    ax.legend()


def draw_rates(ax, runs, labels, *, x_key, show_labels):
    """Window-averaged net heating and components against chi_A or K_rho0."""
    summaries = [r["summary"] for r in runs]
    x = np.array([s[x_key] for s in summaries], float)
    col = lambda k: np.array([s[k] for s in summaries], float)
    yerr = lambda k: col(k) if np.isfinite(col(k)).any() else None

    q_net, q_diss, q_ccr, q_da = col("Q_net"), col("Q_net_diss"), col("Q_CCR"), col("Q_DCF_ACR")
    has_pwork = any(abs(s["pressure_work"]) > 1e-12 * max(abs(s["Q_net"]), abs(s["D_tot"]), 1.0) for s in summaries)

    ax.errorbar(x, q_net, yerr=yerr("Q_net_err"), ls="none", marker="o", ms=7, color=COLORS["total"], capsize=3,
                label=r"$Q_{\rm net} = Q_{\rm CCR} + Q_{\rm DCF} + Q_{\rm ACR}$")
    ax.plot(x, q_diss, ls="none", marker="s", ms=8, mfc="none", mec="0.35", mew=1.4,
            label=diss_check_label(has_pwork))
    ax.errorbar(x, q_ccr, yerr=yerr("Q_CCR_err"), ls="none", marker="^", ms=6.5, color=COLORS["dissipation"], capsize=3,
                label=r"$Q_{\rm CCR} = -D^+$")
    ax.errorbar(x, q_da, yerr=yerr("Q_DCF_ACR_err"), ls="none", marker="v", ms=6.5, color=COLORS["db_par"], capsize=3,
                label=r"$Q_{\rm DCF} + Q_{\rm ACR}$")

    if show_labels:
        for xv, yv, lab in zip(x, q_net, labels):
            if np.isfinite(xv) and np.isfinite(yv):
                ax.annotate(lab, (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize="x-small", color="0.3")
        ax.margins(x=0.14)

    if x_key == "chi_A":
        ax.axvline(1.0, color="0.5", ls=":", lw=1.0)
        if np.all(np.isfinite(x)) and np.all(x > 0):
            ax.set_xscale("log")
        xlabel = r"$\chi_A = z^+_{\rm rms}\langle k_\perp\rangle/(v_A\langle k_\parallel\rangle)$"
    else:
        xlabel = r"$K_{\rho 0}$ (background density gradient)"

    shown = np.concatenate([q_net, q_diss, q_ccr, q_da])
    finite = shown[np.isfinite(shown)]
    if finite.size and np.any(finite <= 0.0):
        nz = np.abs(finite[finite != 0.0])
        ax.set_yscale("symlog", linthresh=10.0 ** np.floor(np.log10(nz.min())) if nz.size else 1e-4)
        ax.axhline(0.0, color="0.3", lw=0.8)
    elif finite.size:
        ax.set_yscale("log")

    ax.grid(which="both")
    ax.set(xlabel=xlabel, ylabel="heating rate", title="Net heating and components")
    ax.legend(fontsize=8.5)


def draw_share(ax, runs, labels):
    """Percentage breakdown of Q_net into Q_CCR, magnetic/flux ACR, and z- reflection."""
    summaries = [r["summary"] for r in runs]
    x = np.arange(len(summaries), dtype=float)
    pos_bot = np.zeros(len(summaries))
    neg_bot = np.zeros(len(summaries))

    parts = (
        ("share_CCR", r"$Q_{\rm CCR}$ ($-D^+$)", COLORS["dissipation"]),
        ("share_mag_ACR", r"magnetic / flux ACR ($-g V_{\psi,x}$)", COLORS["db_par"]),
        ("share_refl", r"$z^-$ reflection ($g V_{\rho,x}^-$)", COLORS["z_minus"]),
    )
    for key, label, color in parts:
        pct = np.array([100.0 * s[key] for s in summaries], float)
        pos = np.where(np.isfinite(pct) & (pct >= 0.0), pct, 0.0)
        neg = np.where(np.isfinite(pct) & (pct < 0.0), pct, 0.0)
        ax.bar(x, pos, bottom=pos_bot, width=0.58, color=color, edgecolor="black", lw=0.6, alpha=0.88, label=label)
        if np.any(neg < 0.0):
            ax.bar(x, neg, bottom=neg_bot, width=0.58, color=color, edgecolor="black", lw=0.6, alpha=0.88)
        for i, val in enumerate(pct):
            if np.isfinite(val) and abs(val) >= 7.0:
                mid = (pos_bot[i] if val >= 0.0 else neg_bot[i]) + 0.5 * val
                ax.text(x[i], mid, f"{val:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color == COLORS["dissipation"] else "black", fontweight="bold")
        pos_bot += pos
        neg_bot += neg

    ax.axhline(0.0, color="black", lw=0.7)
    ax.axhline(100.0, color="0.45", ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set(ylabel=r"share of $Q_{\rm net}$ (%)", title=r"Composition of $Q_{\rm net}$")
    if np.all(neg_bot == 0.0) and pos_bot.size:
        ax.set_ylim(0.0, max(108.0, float(np.nanmax(pos_bot)) * 1.08))
    ax.legend(loc="best", fontsize=8.5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directory (or its CSV), or several runs / quoted wildcards.")
    parser.add_argument("--panels", nargs="+", choices=PANELS,
                        help="Panels to draw: time, rates, share. Default: `time` (1 run), `rates share` (many).")
    parser.add_argument("--x", dest="x_key", choices=("chi_A", "K_rho0"), default="chi_A",
                        help="Horizontal axis for `rates`: chi_A (default) or K_rho0.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window.")
    parser.add_argument("--tmax", type=float, help="End of the averaging window; default: end of the run.")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run; default 0.4.")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Merge every N output intervals in the `time` panel (default 1).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 to skip).")
    parser.add_argument("--no-labels", action="store_true", help="Omit run labels on the `rates` panel.")
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: net_heating.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")

    try:
        raw = [str(Path(p).expanduser().parent) if Path(p).expanduser().is_file() else p for p in args.paths]
        run_dirs = resolve_run_dirs(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    panels = list(dict.fromkeys(args.panels)) if args.panels else (["time"] if len(run_dirs) == 1 else ["rates", "share"])
    if len(run_dirs) > 1 and "time" in panels:
        parser.error(f"Panel `time` requires a single run directory (got {len(run_dirs)}).")

    try:
        runs = [load_net_heating(d, tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction,
                                 n_blocks=args.blocks) for d in run_dirs]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = (args.output or default_output_dir(run_dirs) / "net_heating.png").expanduser().resolve()
    print(f"{'run':<34} {'window':>11} {'chi_A':>6} {'Q_net':>10} {'Q_net_diss':>10} "
          f"{'Q_CCR':>10} {'DCF+ACR':>10} {'CCR%':>6} {'mag%':>6}")
    for r in runs:
        s = r["summary"]
        win = f"{s['t_start']:.3g}-{s['t_end']:.3g}"
        print(f"{s['run']:<34} {win:>11} {s['chi_A']:>6.2f} {s['Q_net']:>10.2e} {s['Q_net_diss']:>10.2e} "
              f"{s['Q_CCR']:>10.2e} {s['Q_DCF_ACR']:>10.2e} {100*s['share_CCR']:>5.1f}% {100*s['share_mag_ACR']:>5.1f}%")
    write_summary_csv([r["summary"] for r in runs], output.with_suffix(".csv"))

    labels = short_labels(run_dirs)
    plt = import_pyplot(show=args.show)
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7.4 if n == 1 else 6.6 * n, 5.2), squeeze=False, layout="constrained")
    for ax, panel in zip(axes.flat, panels):
        if panel == "time":
            draw_time(ax, runs[0], average=args.average)
        elif panel == "rates":
            draw_rates(ax, runs, labels, x_key=args.x_key, show_labels=not args.no_labels)
        elif panel == "share":
            draw_share(ax, runs, labels)

    if len(run_dirs) == 1:
        title = f"{run_name(run_dirs[0])}: net heating (window t = {runs[0]['t_start']:.3g} to {runs[0]['t_end']:.3g})"
    else:
        title = f"Net heating: {describe_window(args.tmin, args.tmax, args.tail_fraction)}"
    fig.suptitle(title)
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
