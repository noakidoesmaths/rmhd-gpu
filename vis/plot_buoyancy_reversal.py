"""Where the buoyancy work on z+ changes sign as the density gradient K_rho0 is varied.

Two figures, chosen with --figure:

    time   (2 to 4 runs)  one column per run, in the order given; rows are the three terms
                          of the W+ budget: buoyancy, dissipation and forcing power. Each
                          row has one common vertical scale and the averaging window is shaded.
    scan   (any runs)     window means, one point per run:
        (a) signed buoyancy power against K_rho0, with the predicted neutral gradient
        (b) |buoyancy power| / (|g| eta_turb) against the distance from the neutral gradient
        (c) forcing power and dissipation rate against K_rho0

Default: `time` for 2 runs, `scan` otherwise. The scan is also written to a CSV next
to the figure.

All three terms are contributions to d_t W+ as booked: positive adds energy to z+.
Buoyancy power is w_plus_rhs_buoyancy = (g/2) <drho z+_x> = -Q_DCF.

The expected reversal. The closure of Squire et al. (arXiv:2607.08036, Eq. 69) is

    buoyancy power ~ g eta_turb F_rho,    F_rho = g/(vA^2 + cs^2) - K_rho0,

so it changes sign at the neutral gradient K_neutral = g/(vA^2 + cs^2), not at
K_rho0 = 0. This is also where N^2 = -g F_rho = 0: for g > 0, K_rho0 > K_neutral is
stable and buoyancy drains z+, K_rho0 < K_neutral is unstable and buoyancy feeds z+.
K_neutral does not depend on K_p0.

How to read the scan:

    (a) Where is the reversal? The shaded band joins the two runs on either side of the
        sign change; the data say only that the reversal is inside it. Runs within
        two standard errors of zero are not used to place it.
    (b) Linear? Symmetric? Dividing by |g| eta_turb takes out the different z+ and l_perp
        of the runs. Linear dependence is a line of slope 1; the closure is y = x, but its
        coefficient is only an order of magnitude. Symmetry means that filled (stable) and
        hollow (unstable) points fall on one curve. It is symmetry about K_neutral.
        Grey points have the opposite sign to the closure, which the absolute value hides.
    (c) Does the forcing compensate? In a steady state forcing = dissipation - buoyancy.
        If the dissipation is flat, the forcing takes up the whole buoyancy term; if the
        forcing is flat, the dissipation does. The small remainder (k_par = 0 projection
        and d_t W+) is in the CSV.

A run is marked unsteady (black cross in (a) and (c), and in the CSV) when |d_t W+| over
the window exceeds 5% of its largest budget term; its means are not steady-state values.

K_rho0 should be the only difference between the runs: same resolution, forcing,
projection and z+ target.

    python vis/plot_buoyancy_reversal.py RUN_POSITIVE RUN_NEGATIVE --average 50 --show
    python vis/plot_buoyancy_reversal.py RUN_1 RUN_2 RUN_3 --figure scan --show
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
    add_eta_arg, add_lperp_arg, block_error, budget_rows, default_output_dir, describe_window, interval_mean,
    load_run, merged_interval_ends, merged_rate, resolve_run_dirs, write_summary_csv,
)

FIGURES = ("time", "scan")
TERMS = ("buoyancy", "dissipation", "forcing")
ROW_LABELS = {"buoyancy": "buoyancy power", "dissipation": "dissipation", "forcing": "forcing power"}
MARKERS = "os^Dv<>P"
WRONG_SIGN_COLOR = "0.6"
UNSTEADY_FRACTION = 0.05  # largest |d_t W+| / largest budget term of a steady run


def neutral_gradient(p):
    """K_rho0 at which F_rho = 0 and N^2 = 0, so the buoyancy power is predicted to change sign."""
    return float(p.g / (p.vA**2 * (1.0 + p.chi)))


def reversal_bracket(k_rho0, power, power_err):
    """The two gradients (k_low, k_high) on either side of the sign change of the buoyancy power.

    A run whose power is within two standard errors of zero has no known sign and
    is not used (runs without an error bar are). Returns None when the runs all have
    one sign, or when the signs overlap (no single K_rho0 separates them).
    """
    resolved = [(k, b) for k, b, err in zip(k_rho0, power, power_err) if not abs(b) <= 2.0 * err]
    positive = [k for k, b in resolved if b > 0.0]
    negative = [k for k, b in resolved if b < 0.0]
    if not positive or not negative:
        return None
    if max(positive) < min(negative):
        return max(positive), min(negative)
    if max(negative) < min(positive):
        return max(negative), min(positive)
    return None


def load_budget(run_dir, *, tmin, tmax, tail_fraction, n_blocks, lperp_mode, eta_mode):
    """One run's W+ budget terms: (time, {term: series}, window means for the summary CSV)."""
    run = load_run(run_dir, fields=(), lperp_mode=lperp_mode, eta_mode=eta_mode)
    columns, time = run.columns, run.times
    missing = [f"w_plus_rhs_{term}" for term in ("buoyancy", "dissipation") if f"w_plus_rhs_{term}" not in columns]
    if missing:
        raise ValueError(f"{run_dir}/scalar_diagnostics.csv is missing {', '.join(missing)}.")

    # An unforced or unprojected run has no such column, and the term is zero. Some older
    # forced runs saved w_plus_rhs_forcing as all zeros although the forcing did work on the
    # total energy; there it is unknown (NaN), not zero.
    series = {term: columns.get(f"w_plus_rhs_{term}", np.zeros_like(time)) for term in (*TERMS, "projection")}
    if not np.any(series["forcing"]) and np.any(columns.get("total_energy_rhs_forcing", 0.0)):
        print(f"{run_name(run_dir)}: forced, but w_plus_rhs_forcing is zero or missing; its forcing power is not drawn.")
        series["forcing"] = np.full_like(time, np.nan)
    rows = budget_rows(time, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    interval = time[rows] - time[rows - 1]

    means = {
        "run": run_name(run_dir),
        "t_start": float(time[rows[0] - 1]),
        "t_end": float(time[rows[-1]]),
        "g": float(run.p.g),
        "K_p0": float(run.p.K_p0),
        "K_rho0": float(run.p.K_rho0),
        "K_neutral": neutral_gradient(run.p),
        "z_plus": float(np.mean(run.z_plus[rows])),
        "chi_A": float(np.mean(run.chi_a[rows])),
        "eta_turb": float(np.mean(run.eta_turb[rows])),
    }
    for term in TERMS:
        means[term] = interval_mean(series[term], time, rows)
        means[term + "_err"] = block_error(series[term][rows], n_blocks, weights=interval)
    means["projection"] = interval_mean(series["projection"], time, rows)
    means["dW_plus_dt"] = float((columns["w_plus"][rows[-1]] - columns["w_plus"][rows[0] - 1]) / interval.sum())
    means["unsteady"] = bool(abs(means["dW_plus_dt"]) > UNSTEADY_FRACTION * np.nanmax([abs(means[term]) for term in TERMS]))
    return time, series, means


def draw_time(plt, runs, average):
    """Rows: buoyancy, dissipation, forcing. Columns: runs. One vertical scale per row."""
    fig, axes = plt.subplots(3, len(runs), figsize=(5.6 * len(runs), 8.5), sharex="col", sharey="row", squeeze=False)
    for col, (time, series, means) in enumerate(runs):
        ends = merged_interval_ends(time, average)
        t_mid = 0.5 * (time[ends][1:] + time[ends][:-1])
        for ax, term in zip(axes[:, col], TERMS):
            ax.axvspan(means["t_start"], means["t_end"], **WINDOW_BAND)
            ax.plot(t_mid, merged_rate(series[term], time, ends), color=COLORS[term], lw=1.0)
            ax.plot([means["t_start"], means["t_end"]], [means[term]] * 2, color="black", ls="--", lw=1.4,
                    label=f"window mean {means[term]:+.2e}")
            ax.axhline(0.0, **ZERO_LINE)
            ax.legend()
        side = ">" if means["K_rho0"] > means["K_neutral"] else "<"
        axes[0, col].set_title(rf"$K_{{\rho 0}} = {means['K_rho0']:.3g}$ (${side}\ K_{{\rm neutral}} = "
                               rf"{means['K_neutral']:.3g}$)" + f"\n{means['run']}")
        axes[-1, col].set_xlabel("time")
    for ax, term in zip(axes[:, 0], TERMS):
        ax.set_ylabel(ROW_LABELS[term])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    merged = f", every {average} output intervals merged" if average > 1 else ""
    fig.suptitle(rf"Terms of $d_t W^+$ (positive adds energy to $z^+$){merged}")
    return fig


def draw_scan(plt, rows, window):
    """Signed buoyancy power, its normalised size, and the forcing/dissipation response."""
    # One marker per background; :.3g so that K_p0 = 1.6667 and 1.66667 are the same one.
    backgrounds = {}
    for row in rows:
        backgrounds.setdefault((f"{row['g']:.3g}", f"{row['K_p0']:.3g}"), []).append(row)
    if len(backgrounds) > len(MARKERS):
        raise SystemExit(f"Too many backgrounds (g, K_p0) for one figure: {len(backgrounds)}, at most {len(MARKERS)}.")

    fig, (ax_power, ax_size, ax_response) = plt.subplots(1, 3, figsize=(17, 5.4))

    def draw(ax, x, y, err, marker, color, **style):
        ax.errorbar(x, y, yerr=err if np.isfinite(err).any() else None, ls="none", marker=marker, ms=7,
                    color=color, capsize=3, **style)

    wrong_sign = False
    for ((g, K_p0), group), marker in zip(backgrounds.items(), MARKERS):
        k, neutral, power, power_err = (np.array([row[name] for row in group])
                                        for name in ("K_rho0", "K_neutral", "buoyancy", "buoyancy_err"))
        draw(ax_power, k, power, power_err, marker, COLORS["buoyancy"], label=rf"$g = {g}$, $K_{{p0}} = {K_p0}$")
        for term, sign in (("dissipation", -1.0), ("forcing", 1.0)):
            draw(ax_response, k, sign * np.array([row[term] for row in group]),
                 np.array([row[term + "_err"] for row in group]), marker, COLORS[term], alpha=0.85)

        # (b) stable side filled, unstable side hollow. g = 0 has no buoyancy and is left out.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.array([abs(row["g"]) * row["eta_turb"] for row in group])
            size, size_err, distance = np.abs(power) / scale, power_err / scale, np.abs(k - neutral)
        g_sign = np.sign([row["g"] for row in group])
        drawable = np.isfinite(size) & (size > 0.0) & (distance > 0.0)
        stable = np.array([row["g"] * (row["K_rho0"] - row["K_neutral"]) > 0.0 for row in group])
        as_predicted = power * g_sign * (neutral - k) > 0.0
        for side, style in ((stable, {}), (~stable, {"mfc": "none", "mew": 1.6})):
            for sign_ok, color in ((as_predicted, COLORS["buoyancy"]), (~as_predicted, WRONG_SIGN_COLOR)):
                use = drawable & side & sign_ok
                if use.any():
                    draw(ax_size, distance[use], size[use], size_err[use], marker, color, **style)
        wrong_sign |= bool(np.any(drawable & ~as_predicted))

        bracket = reversal_bracket(k, power, power_err)
        if bracket is None:
            print(f"g = {g}, K_p0 = {K_p0}: no single sign change of the buoyancy power in these runs.")
        else:
            k_low, k_high = bracket
            inside = "inside" if k_low <= neutral[0] <= k_high else "OUTSIDE"
            print(f"g = {g}, K_p0 = {K_p0}: sign change between K_rho0 = {k_low:.3g} and {k_high:.3g}; "
                  f"predicted {neutral[0]:.3g} is {inside} this range.")
            ax_power.axvspan(k_low, k_high, color=COLORS["buoyancy"], alpha=0.10, lw=0, zorder=0)

    for neutral in sorted({round(row["K_neutral"], 10) for row in rows if row["g"] != 0.0}):
        ax_power.axvline(neutral, **{**REFERENCE_LINE, "color": "black"},
                         label=rf"$K_{{\rm neutral}} = g/(v_A^2+c_s^2) = {neutral:.3g}$")
    unsteady = [row for row in rows if row["unsteady"]]
    for ax, signs in ((ax_power, {"buoyancy": 1.0}), (ax_response, {"dissipation": -1.0, "forcing": 1.0})):
        for i, (term, sign) in enumerate(signs.items()):
            if unsteady:
                ax.plot([row["K_rho0"] for row in unsteady], [sign * row[term] for row in unsteady], ls="none",
                        marker="x", ms=11, color="black", zorder=5, label="unsteady run" if i == 0 else None)
        ax.axhline(0.0, **ZERO_LINE)
        ax.axvline(0.0, **ZERO_LINE)
        ax.set_xlabel(r"$K_{\rho 0}$ (background density gradient)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    ax_power.set(title="(a) Signed buoyancy power", ylabel=r"$\langle d_t W^+\rangle_{\rm buoyancy}$")
    ax_power.legend()

    if ax_size.has_data():
        ax_size.set(xscale="log", yscale="log")
        limits = np.array(ax_size.get_xlim())
        ax_size.plot(limits, limits, **REFERENCE_LINE, label="closure, $y = x$ (coefficient of order 1)")
        ax_size.set_xlim(limits)
    ax_size.plot([], [], ls="none", marker="o", ms=7, color=COLORS["buoyancy"], label="stable: drains $z^+$ expected")
    ax_size.plot([], [], ls="none", marker="o", ms=7, color=COLORS["buoyancy"], mfc="none", mew=1.6,
                 label="unstable: feeds $z^+$ expected")
    if wrong_sign:
        ax_size.plot([], [], ls="none", marker="o", ms=7, color=WRONG_SIGN_COLOR, label="grey: opposite sign to the closure")
    ax_size.set(title="(b) Linear and symmetric?", xlabel=r"$|K_{\rho 0} - K_{\rm neutral}|$",
                ylabel=r"|buoyancy power| $/\ (|g|\,\eta_{\rm turb})$")
    # Below the axes: the points can lie anywhere in this panel.
    ax_size.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    ax_response.plot([], [], ls="none", marker="o", ms=7, color=COLORS["forcing"], label="forcing power")
    ax_response.plot([], [], ls="none", marker="o", ms=7, color=COLORS["dissipation"], label="dissipation rate")
    ax_response.set(title="(c) Response: forcing = dissipation $-$ buoyancy", ylabel=r"rate in the $W^+$ budget")
    ax_response.legend()
    fig.suptitle(rf"Reversal of the buoyancy power on $z^+$: {window}")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--figure", choices=FIGURES, help="Default: `time` for 2 runs, `scan` otherwise.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run (default 0.4).")
    parser.add_argument("--average", type=int, default=1, metavar="N",
                        help="Merge every N output intervals in the `time` figure (default 1: as saved).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path (CSV goes next to it); default: buoyancy_reversal_<figure>.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if args.average < 1:
        parser.error("--average must be at least 1.")

    try:
        run_dirs = resolve_run_dirs(args.paths)
        figure = args.figure or ("time" if len(run_dirs) == 2 else "scan")
        if figure == "time" and not 2 <= len(run_dirs) <= 4:
            parser.error(f"--figure time compares 2 to 4 runs, not {len(run_dirs)}.")
        runs = [load_budget(run_dir, tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction,
                            n_blocks=args.blocks, lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
                for run_dir in run_dirs]
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    rows = [means for _, _, means in runs]
    output = args.output or default_output_dir(run_dirs) / f"buoyancy_reversal_{figure}.png"
    output = output.expanduser().resolve()

    print(f"{'run':<48} {'K_rho0':>7} {'z+':>6} {'chi_A':>6} {'buoyancy':>10} {'+-':>8} {'dissip.':>10} "
          f"{'forcing':>10} {'project.':>10} {'dW+/dt':>10}")
    for row in rows:
        print(f"{row['run']:<48} {row['K_rho0']:>7.3g} {row['z_plus']:>6.3g} {row['chi_A']:>6.2f} "
              f"{row['buoyancy']:>10.2e} {row['buoyancy_err']:>8.1e} {row['dissipation']:>10.2e} "
              f"{row['forcing']:>10.2e} {row['projection']:>10.2e} {row['dW_plus_dt']:>10.2e}"
              + ("  UNSTEADY" if row["unsteady"] else ""))
    write_summary_csv(rows, output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    if figure == "time":
        fig = draw_time(plt, runs, args.average)
    else:
        fig = draw_scan(plt, rows, describe_window(args.tmin, args.tmax, args.tail_fraction))
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
