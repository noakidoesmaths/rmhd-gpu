"""Do the closure estimates fail as the entropy mode grows? Measured / estimated against W_s/W+.

One point per run, window means (Squire et al., arXiv:2607.08036; definitions in vis/run_quantities.py):

    (a) rms(drho)      / [ |F_rho| l_perp z+_x / z+ ]        Eq. (47)
    (b) z-             / [ l_perp |g| rms(drho) / z+ ]       Eq. (73), with the MEASURED drho
    (c) Q_DCF          / [ -g F_rho eta_turb ]               Eq. (69)

The closure assumes W_s << W+. Its coefficients are of order one, so what tests it is
whether a ratio drifts with W_s/W+, not whether it equals 1 (dotted line). A negative
ratio in (c) means the buoyancy power has the wrong sign. Since (b) uses the measured
drho, it tests the reflection step alone and not the density estimate of (a).

W_s is the entropy energy. It has no source when the background is isentropic
(K_s = K_p0/gamma - K_rho0 = 0), so such runs sit at W_s ~ 0 although drho is not small.
Below --floor (default 1e-4) a point is drawn on the left edge; its value is in the CSV.

Marker shape is the sign of K_rho0 (up: positive, down: negative), colour is chi_A.

An estimate is effectively zero, and the run is left out of that panel, when
    (a), (c)  |F_rho| < --min-drive (|K_neutral| + |K_rho0|), K_neutral = g/(vA^2 + cs^2):
              the two parts of F_rho = K_neutral - K_rho0 nearly cancel (default 0.1)
    (b), (c)  g = 0: there is no buoyancy
Excluded runs are printed and are NaN in closure_breakdown.csv.

    python vis/plot_closure_breakdown.py RUN_1 RUN_2 RUN_3 --show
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
    add_eta_arg, add_lperp_arg, block_error, default_output_dir, describe_window, load_run, resolve_run_dirs,
    run_window, write_summary_csv,
)

PANELS = {
    "drho_ratio": r"(a) $\delta\rho_{\rm rms}$, Eq. (47)",
    "z_minus_ratio": r"(b) $z^-$, Eq. (73) with measured $\delta\rho$",
    "dcf_ratio": r"(c) $Q_{\rm DCF}$, Eq. (69)",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    parser.add_argument("--min-drive", type=float, default=0.1,
                        help="Leave out (a) and (c) when |F_rho| is below this fraction of its two parts (default 0.1).")
    parser.add_argument("--floor", type=float, default=1e-4, help="Draw smaller W_s/W+ on this left edge (default 1e-4).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: closure_breakdown.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            run = load_run(run_dir, fields=("drho",), lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
            if "w_s" not in run.columns:
                raise ValueError(f"{run_dir}/scalar_diagnostics.csv has no w_s column.")
            window = run_window(run, tmin=args.tmin, tmax=args.tmax)
            p = run.p
            k_neutral = p.g / (p.vA**2 + p.cs2)
            drive_ok = abs(run.drives["drho"]) >= args.min_drive * (abs(k_neutral) + abs(p.K_rho0)) > 0.0
            row = {"run": run_name(run_dir), "g": float(p.g), "K_p0": float(p.K_p0), "K_rho0": float(p.K_rho0),
                   "chi_A": float(np.mean(run.chi_a[window])),
                   "Ws_over_Wplus": float(np.mean(run.columns["w_s"][window]) / np.mean(run.columns["w_plus"][window]))}
            for name, usable, measured, estimated in (
                ("drho_ratio", drive_ok, run.measured["drho"], run.predicted["drho"]),
                ("z_minus_ratio", p.g != 0.0, run.z_minus, run.z_ratio_predicted * run.z_plus),
                ("dcf_ratio", drive_ok and p.g != 0.0, run.q_dcf, run.q_dcf_predicted),
            ):
                row[name] = row[name + "_err"] = np.nan
                if usable:
                    row[name] = float(np.mean(measured[window]) / np.mean(estimated[window]))
                    row[name + "_err"] = block_error(measured[window], args.blocks, estimated[window])
                else:
                    print(f"{row['run']}: left out of {name}, its estimate is effectively zero.")
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "closure_breakdown.png").expanduser().resolve()
    write_summary_csv(rows, output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.0), sharex=True)
    x, k_rho0, chi_a = (np.array([row[name] for row in rows]) for name in ("Ws_over_Wplus", "K_rho0", "chi_A"))
    below, x = x < args.floor, np.maximum(x, args.floor)
    chi_low, chi_high = np.nanmin(chi_a), np.nanmax(chi_a)
    norm = LogNorm(chi_low, chi_high if chi_high > chi_low else 1.01 * chi_low)
    for ax, (name, title) in zip(axes, PANELS.items()):
        ratio, error = (np.array([row[name + end] for row in rows]) for end in ("", "_err"))
        drawn = np.isfinite(ratio)
        if np.isfinite(error[drawn]).any():
            ax.errorbar(x[drawn], ratio[drawn], yerr=error[drawn], ls="none", ecolor="0.5", capsize=2, lw=1.0)
        for side, marker, label in ((k_rho0 > 0.0, "^", r"$K_{\rho 0} > 0$"), (k_rho0 < 0.0, "v", r"$K_{\rho 0} < 0$"),
                                    (k_rho0 == 0.0, "o", r"$K_{\rho 0} = 0$")):
            if (drawn & side).any():
                ax.scatter(x[drawn & side], ratio[drawn & side], c=chi_a[drawn & side], norm=norm, marker=marker, s=60,
                           edgecolors="black", linewidths=0.6, zorder=3, label=label)
        ax.axhline(1.0, **{**REFERENCE_LINE, "color": "black"}, label="measured = estimated")
        ax.axvline(1.0, **REFERENCE_LINE)
        if np.any(ratio[drawn] <= 0.0):
            ax.axhline(0.0, **ZERO_LINE)
        elif drawn.any():
            ax.set_yscale("log")
        if (drawn & below).any():
            ax.plot([], [], ls="none", label=rf"{np.sum(drawn & below)} run(s) on the left edge: $W_s/W^+ < {args.floor:g}$")
        if not drawn.all():
            ax.plot([], [], ls="none", label=f"{np.sum(~drawn)} run(s) left out: estimate near zero")
        ax.set(xscale="log", title=title, xlabel=r"$W_s/W^+$", ylabel="measured / estimated")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)  # below: points can lie anywhere
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=0.9, pad=0.01)
    bar.set_label(r"$\chi_A$ (of $z^+$)")
    fig.suptitle(f"Closure accuracy against the entropy-mode energy: {describe_window(args.tmin, args.tmax)}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
