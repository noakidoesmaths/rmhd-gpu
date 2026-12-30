"""Measured compressive and reflected-wave amplitudes against their slaved estimates, over time.

Squire et al., arXiv:2607.08036, Eqs. (46)-(48) and (73), for
inhomogeneous_rmhd_rho runs, whose background gradients all point along x.
Every quantity (z+-, l_perp, the alignment rms(z+_x)/z+_rms, chi_A and the
estimates) comes from vis/run_quantities.py:

    Eq. (47): rms(f)          ~ |F_f| l_perp alignment        f = drho, du_par, db_par
    Eq. (73): z-_rms / z+_rms ~ l_perp |g| rms(drho) / z+_rms^2

Both are mixing-length estimates, so expect agreement up to an O(1) factor,
not a pointwise match. Measured curves are solid and estimates dashed, in the
quantity's colour. --panels picks any of the six panels, in the order given
(default: all):

    drho, du_par, db_par   compressive field against Eq. (47)
    z_ratio                z-_rms/z+_rms against Eq. (73)
    elsasser               z+_rms/vA and z-_rms/vA
    perp                   rms(delta u_perp)/vA and rms(delta B_perp)/B_0

The last two show whether z+ is still decaying. With one run the panels fill
rows of up to three, so two panels sit side by side. With several runs each run
is a column and each panel a row, with the same y range across the row.

A column an older CSV lacks reads as NaN: its curve is left empty and the
panel names it. CSVs written before 2026-09-23 have no w_plus_align, so they
plot without the Eq. (47) estimate.

Reads scalar_diagnostics.csv and input_copy.input.

    python vis/plot_slaved_projection.py RUN_DIRECTORY
    python vis/plot_slaved_projection.py RUN_DIRECTORY --panels drho z_ratio --show
    python vis/plot_slaved_projection.py RUN_1 RUN_2 --panels drho
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    AMPLITUDE_LABELS, FIELDS, LPERP_LABELS, add_lperp_arg, default_output_dir, load_run, resolve_run_dirs,
)

PANELS = (*FIELDS, "z_ratio", "elsasser", "perp")


def finite_mean(values, fmt):
    """Mean of the finite values, formatted, or "n/a" if there are none."""
    finite = values[np.isfinite(values)]
    return format(finite.mean(), fmt) if finite.size else "n/a"


def run_summary(run):
    """Two title lines: the run's background parameters, and its mean alignment and chi_A."""
    p = run.p
    return (
        rf"$g$ = {p.g:.4g}, $\chi$ = {p.chi:g}, $K_\rho$ = {p.K_rho0:g}, $N^2$ = {p.N_sq:.4g}" "\n"
        rf"mean rms$(z^+_x)/z^+_{{\rm rms}}$ = {finite_mean(run.alignment, '.3f')} "
        rf"(isotropic {1.0 / np.sqrt(2.0):.3f});  mean $\chi_A$ = {finite_mean(run.chi_a, '.3g')}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+",
                        help="One run, or several to compare: run directories, or any file inside one; "
                             "quoted wildcards are fine.")
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS,
                        help="Which panels to draw, in this order; default all six.")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path; default: RUN_DIRECTORY/slaved_projection.png, or with several runs "
                             "slaved_projection_compare.png in the folder holding them.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    panels = list(dict.fromkeys(args.panels))  # a panel named twice is drawn once
    fields = [name for name in panels if name in FIELDS]
    try:
        run_dirs = resolve_run_dirs(args.paths)
        runs = [load_run(run_dir, fields, lperp_mode=args.lperp_mode) for run_dir in run_dirs]
    except ValueError as error:
        raise SystemExit(str(error)) from None
    comparing = len(runs) > 1
    default_output = (default_output_dir(run_dirs) / "slaved_projection_compare.png" if comparing
                      else run_dirs[0] / "slaved_projection.png")
    output = (args.output or default_output).expanduser().resolve()

    # One run: rows of up to three panels. Several runs: one column per run, one row per panel.
    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    if comparing:
        rows, cols = len(panels), len(runs)
    else:
        cols = min(len(panels), 3)
        rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.7 * cols, 5.0 * rows), squeeze=False,
                             sharey="row" if comparing else False)
    for ax in axes.flat[len(panels) * len(runs):]:
        ax.set_visible(False)

    for i_run, run in enumerate(runs):
        time, v_a = run.times, run.p.vA
        run_axes = axes[:, i_run] if comparing else axes.flat
        for ax, name in zip(run_axes, panels):
            if name in FIELDS:  # measured rms against Eq. (47)
                color = COLORS[name]
                ax.plot(time, run.measured[name], color=color, label="measured")
                if run.drives[name] == 0.0:
                    ax.axhline(0.0, color=color, ls="--", label="estimate: zero drive")
                else:
                    ax.plot(time, run.predicted[name], color=color, ls="--", label="estimate (Eq. 47)")
                ax.set(ylabel=rf"rms$({AMPLITUDE_LABELS[name]})$", title=LABELS[name])
            elif name == "z_ratio":  # z-/z+ against Eq. (73)
                ax.plot(time, run.z_ratio, color=COLORS["z_minus"], label="measured")
                ax.plot(time, run.z_ratio_predicted, color=COLORS["z_minus"], ls="--",
                        label=r"estimate (Eq. 73): $\ell_\perp |g|\,{\rm rms}(\delta\rho/\rho_0)/(z^+_{\rm rms})^2$")
                ax.set(ylabel=r"$z^-_{\rm rms}/z^+_{\rm rms}$", title="Reflected over launched wave")
            elif name == "elsasser":
                ax.plot(time, run.z_plus / v_a, color=COLORS["z_plus"], label=r"$z^+_{\rm rms}/v_A$")
                ax.plot(time, run.z_minus / v_a, color=COLORS["z_minus"], label=r"$z^-_{\rm rms}/v_A$")
                ax.set(ylabel=r"$z^\pm_{\rm rms}/v_A$", title="Elsasser amplitudes")
            else:  # perp
                # b_perp is in Alfven units, so b_perp_rms/vA is delta B_perp/B_0. In a nearly pure
                # z+ run u_perp = -b_perp, so the thick light u_perp shows under the thin b_perp.
                ax.plot(time, run.u_perp / v_a, color="0.6", lw=2.5, label=r"$\delta u_{\perp,\rm rms}/v_A$")
                ax.plot(time, run.b_perp / v_a, color="black", lw=1.2, label=r"$\delta B_{\perp,\rm rms}/B_0$")
                ax.set(ylabel="rms amplitude", title="Perpendicular velocity and field")

            # Name the curves with no data, usually because an older CSV lacks their columns.
            empty = [line.get_label() for line in ax.lines if not np.isfinite(line.get_ydata()).any()]
            if empty:
                ax.text(0.5, 0.5, "No data in this CSV for:\n" + "\n".join(empty), transform=ax.transAxes,
                        ha="center", va="center", wrap=True, bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
            # No additive offset: a nearly flat curve (e.g. 1.732 +- 1e-5) would otherwise get
            # tiny tick labels plus an easily missed "+1.732", which looks like a tiny amplitude.
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.set_xlabel("time")
            ax.legend()

    l_perp_text = f"slaved amplitudes  (${LPERP_LABELS[args.lperp_mode]}$)"
    if comparing:
        fig.suptitle(f"Comparison of {l_perp_text}")
        for ax, run in zip(axes[0], runs):  # each column is headed by its run
            ax.set_title(f"{run_name(run.run_dir)}\n{run_summary(run)}\n\n{ax.get_title()}")
    else:
        gap = "\n" if cols == 1 else " "  # a single panel is too narrow for a long run name and the rest
        fig.suptitle(f"{run_name(run_dirs[0])}:{gap}{l_perp_text}\n{run_summary(runs[0])}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
