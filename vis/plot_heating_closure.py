"""Measured against estimated heating, one point per run: (a) DCF, (b) CCR, (c) ACR.

    channel   measured                        closure estimate (Squire et al., arXiv:2607.08036)
    Q_DCF     -(d_t W+)|_buoyancy             -g F_rho eta_turb               Eq. (69)
    Q_CCR     W+ dissipation rate             |g F_rho| l_perp z+_x / 4       Eq. (75)
    Q_ACR     g (V_rho_x - V_psi_x)           g eta_turb (F_rho - F_psi)      Eqs. (78), (80), (85)

All are defined in vis/run_quantities.py and averaged over the same window.
Q_DCF and Q_ACR can have either sign, so their axes are signed (symlog: linear
only below the smallest value drawn). Q_CCR is positive and its axes are logarithmic.

Marker shape is the sign of K_rho0 (up: positive, down: negative) and colour is
chi_A. The dotted line is y = x. The closure's coefficients are of order one, so
a constant offset from y = x is agreement; a slope different from 1 is not.

Dashed lines are least-squares fits |measured| = C |estimated|^p in logarithms,
one for each sign of the estimate. Only runs whose measured sign agrees with the
estimate are fitted (the others are counted on the panel), and a side needs at
least 4 runs whose estimates span a factor of 3. The quoted error of p is the
scatter of the runs about the line; the runs are not a random sample.

An estimate can vanish although the measured rate does not: Q_ACR_estimated = 0 when
F_rho = F_psi and the two fluxes cancel (K_rho0 = 0.2 for g = 0.1, K_p0 = 0, chi = 0.1). Such
runs have no place on a logarithmic axis; they are counted on the panel and kept in the CSV.

The means and the fits are saved to heating_closure.csv and heating_closure_fits.csv.

    python vis/plot_heating_closure.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_heating_closure.py "examples/outputs_aoraki_g01/pem_*" --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from matplotlib.colors import LogNorm

from vis._matplotlib import REFERENCE_LINE, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    add_eta_arg, add_lperp_arg, block_error, budget_rows, default_output_dir, describe_window, interval_mean,
    load_run, resolve_run_dirs, run_window, write_summary_csv,
)

CHANNELS = ("Q_DCF", "Q_CCR", "Q_ACR")
MIN_FIT_RUNS, MIN_FIT_SPAN = 4, 3.0


def fit_power_law(estimated, measured):
    """Fit |measured| = C |estimated|^p in logarithms: (p, error of p, C), or None with too little data."""
    x, y = np.log(np.abs(estimated)), np.log(np.abs(measured))
    if x.size < MIN_FIT_RUNS or np.ptp(x) < np.log(MIN_FIT_SPAN):
        return None
    p, log_c = np.polyfit(x, y, 1)
    scatter = np.sum((y - p * x - log_c) ** 2) / (x.size - 2)
    return float(p), float(np.sqrt(scatter / np.sum((x - x.mean()) ** 2))), float(np.exp(log_c))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path (CSVs go next to it); default: heating_closure.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            run = load_run(run_dir, fields=(), lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
            window = run_window(run, tmin=args.tmin, tmax=args.tmax)
            budget = budget_rows(run.times, tmin=args.tmin, tmax=args.tmax)
            interval = run.times[budget] - run.times[budget - 1]
            row = {"run": run_name(run_dir), "g": float(run.p.g), "K_p0": float(run.p.K_p0),
                   "K_rho0": float(run.p.K_rho0), "chi_A": float(np.mean(run.chi_a[window])),
                   "Q_DCF": float(np.mean(run.q_dcf[window])), "Q_DCF_err": block_error(run.q_dcf[window], args.blocks),
                   # A budget column: an average over each output interval, so weighted by the interval.
                   "Q_CCR": interval_mean(run.q_ccr, run.times, budget),
                   "Q_CCR_err": block_error(run.q_ccr[budget], args.blocks, weights=interval),
                   "Q_ACR": float(np.mean(run.q_acr[window])), "Q_ACR_err": block_error(run.q_acr[window], args.blocks)}
            for name, series in (("Q_DCF", run.q_dcf_predicted), ("Q_CCR", run.q_ccr_predicted),
                                 ("Q_ACR", run.q_acr_predicted)):
                row[name + "_estimated"] = float(np.mean(series[window]))
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "heating_closure.png").expanduser().resolve()
    write_summary_csv(rows, output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.9))
    k_rho0, chi_a = (np.array([row[name] for row in rows]) for name in ("K_rho0", "chi_A"))
    chi_low, chi_high = np.nanmin(chi_a), np.nanmax(chi_a)
    norm = LogNorm(chi_low, chi_high if chi_high > chi_low else 1.01 * chi_low)
    fits = []
    for ax, name, letter in zip(axes, CHANNELS, "abc"):
        measured, error, estimated = (np.array([row[name + end] for row in rows]) for end in ("", "_err", "_estimated"))
        # Zero up to round-off: a cancelled drive leaves ~1e-17 of the individual terms.
        scale = np.max(np.abs([[row[channel + "_estimated"] for row in rows] for channel in CHANNELS]), axis=0)
        zero = np.isfinite(estimated) & (np.abs(estimated) <= 1e-10 * scale)
        drawn = np.isfinite(measured) & np.isfinite(estimated) & (measured != 0.0) & ~zero
        ax.set(title=f"({letter}) $Q_{{\\rm {name[2:]}}}$", xlabel="estimated", ylabel="measured")
        if not drawn.any():
            ax.text(0.5, 0.5, "no runs with this channel", transform=ax.transAxes, ha="center")
            continue
        sizes = np.abs(np.concatenate([measured[drawn], estimated[drawn]]))
        low, high = 10.0 ** np.floor(np.log10(sizes.min())), 1.6 * sizes.max()
        signed = np.any(measured[drawn] < 0.0) or np.any(estimated[drawn] < 0.0)
        if signed:
            ax.set_xscale("symlog", linthresh=low)
            ax.set_yscale("symlog", linthresh=low)
            ax.axhline(0.0, **ZERO_LINE)
            ax.axvline(0.0, **ZERO_LINE)
            line = np.concatenate([-np.geomspace(high, low, 50), np.geomspace(low, high, 50)])
        else:
            ax.set_xscale("log")
            ax.set_yscale("log")
            line = np.geomspace(0.6 * sizes.min(), high, 50)
        ax.plot(line, line, **{**REFERENCE_LINE, "color": "black"}, label="$y = x$")
        ax.set(xlim=line[[0, -1]], ylim=line[[0, -1]])

        if np.isfinite(error).any():
            ax.errorbar(estimated[drawn], measured[drawn], yerr=error[drawn], ls="none", ecolor="0.5", capsize=2, lw=1.0)
        for side, marker, label in ((k_rho0 > 0.0, "^", r"$K_{\rho 0} > 0$"), (k_rho0 < 0.0, "v", r"$K_{\rho 0} < 0$"),
                                    (k_rho0 == 0.0, "o", r"$K_{\rho 0} = 0$")):
            use = drawn & side
            if use.any():
                points = ax.scatter(estimated[use], measured[use], c=chi_a[use], norm=norm, marker=marker, s=60,
                                    edgecolors="black", linewidths=0.6, zorder=3, label=label)

        agree = drawn & (measured * estimated > 0.0)
        for sign, sign_label in ((1.0, "+"), (-1.0, "-")):
            use = agree & (sign * estimated > 0.0)
            fit = fit_power_law(estimated[use], measured[use])
            if fit is None:
                print(f"{name}, estimate {sign_label}: {use.sum()} runs, no fit (too few or too narrow a range).")
                continue
            p, p_err, c = fit
            x = np.geomspace(*np.sort(np.abs(estimated[use]))[[0, -1]], 50)
            side = rf", estimate ${sign_label}$" if signed else ""
            ax.plot(sign * x, sign * c * x**p, color="tab:red" if sign > 0.0 else "tab:blue", ls="--",
                    label=rf"$C={c:.2g}$, $p={p:.2f}\pm{p_err:.2f}$ (n={use.sum()}{side})")
            print(f"{name}, estimate {sign_label}: p = {p:.3f} +- {p_err:.3f}, C = {c:.3g}, {use.sum()} runs")
            fits.append({"channel": name, "sign": sign_label, "p": p, "p_err": p_err, "C": c, "runs": int(use.sum())})
        wrong = int(np.sum(drawn & ~agree))
        if zero.any():
            ax.plot([], [], ls="none", label=f"{zero.sum()} run(s) not drawn: estimate is zero")
            print(f"{name}: estimate is zero for {', '.join(row['run'] for row, z in zip(rows, zero) if z)}")
        if wrong:
            ax.plot([], [], ls="none", label=f"{wrong} run(s) with the wrong sign, not fitted")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)  # below the axes: points can lie anywhere
    if fits:
        write_summary_csv(fits, output.with_name(output.stem + "_fits.csv"))
    if any(ax.collections for ax in axes):
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=0.85, pad=0.01)
        bar.set_label(r"$\chi_A$ (of $z^+$)")
    fig.suptitle(f"Heating channels against their closure estimates: {describe_window(args.tmin, args.tmax)}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
