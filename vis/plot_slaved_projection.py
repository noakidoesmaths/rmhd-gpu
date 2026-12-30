"""Measured compressive and reflected-wave amplitudes against their slaved estimates, over time.

Squire et al., arXiv:2607.08036, Eqs. (46)-(48) and (73), for
inhomogeneous_rmhd_rho runs, whose background gradients all point along x.
Every quantity (z+-, l_perp, the alignment rms(z+_x)/z+_rms, chi_A and the
estimates) comes from vis/run_quantities.py:

    Eq. (47): rms(f)          ~ |F_f| l_perp alignment        f = drho, du_par, db_par
    Eq. (73): z-_rms / z+_rms ~ l_perp |g| rms(drho) / z+_rms^2

Both are mixing-length estimates, so expect agreement up to an O(1) factor,
not a pointwise match. Panels, three per row: one per compressive field
(--fields), then z-/z+, then z+_rms/vA and z-_rms/vA, then rms(delta u_perp)/vA
and rms(delta B_perp)/B_0. The last two show whether z+ is still decaying.
Measured curves are solid and estimates dashed, in the quantity's colour.

A column an older CSV lacks reads as NaN: its curve is left empty and the
panel names it. CSVs written before 2026-09-23 have no w_plus_align, so they
plot without the Eq. (47) estimate.

Reads scalar_diagnostics.csv and input_copy.input.

    python vis/plot_slaved_projection.py RUN_DIRECTORY
    python vis/plot_slaved_projection.py RUN_DIRECTORY --fields drho db_par --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, finalize_figure, import_pyplot, run_name
from vis.run_quantities import AMPLITUDE_LABELS, FIELDS, LPERP_LABELS, add_lperp_arg, load_run, run_directory


def finite_mean(values, fmt):
    """Mean of the finite values, formatted, or "n/a" if there are none."""
    finite = values[np.isfinite(values)]
    return format(finite.mean(), fmt) if finite.size else "n/a"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS),
                        help="Compressive panels to show; the z-/z+, z+- and u_perp/b_perp panels are always added.")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/slaved_projection.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "slaved_projection.png").expanduser().resolve()
    try:
        run = load_run(run_dir, args.fields, lperp_mode=args.lperp_mode)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    time, v_a = run.times, run.p.vA

    plt = import_pyplot(show=args.show)
    n_panels = len(args.fields) + 3
    rows = int(np.ceil(n_panels / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(17.0, 5.0 * rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n_panels:]:
        ax.set_visible(False)
    ax_ratio, ax_elsasser, ax_perp = axes[len(args.fields):n_panels]

    # One panel per compressive field: measured rms against Eq. (47).
    for ax, name in zip(axes, args.fields):
        color = COLORS[name]
        ax.plot(time, run.measured[name], color=color, label="measured")
        if run.drives[name] == 0.0:
            ax.axhline(0.0, color=color, ls="--", label="estimate: zero drive")
        else:
            ax.plot(time, run.predicted[name], color=color, ls="--", label="estimate (Eq. 47)")
        ax.set(ylabel=rf"rms$({AMPLITUDE_LABELS[name]})$", title=LABELS[name])

    # z-/z+ against Eq. (73).
    ax_ratio.plot(time, run.z_ratio, color=COLORS["z_minus"], label="measured")
    ax_ratio.plot(time, run.z_ratio_predicted, color=COLORS["z_minus"], ls="--",
                  label=r"estimate (Eq. 73): $\ell_\perp |g|\,{\rm rms}(\delta\rho/\rho_0)/(z^+_{\rm rms})^2$")
    ax_ratio.set(ylabel=r"$z^-_{\rm rms}/z^+_{\rm rms}$", title="Reflected over launched wave")

    # The two Elsasser amplitudes.
    ax_elsasser.plot(time, run.z_plus / v_a, color=COLORS["z_plus"], label=r"$z^+_{\rm rms}/v_A$")
    ax_elsasser.plot(time, run.z_minus / v_a, color=COLORS["z_minus"], label=r"$z^-_{\rm rms}/v_A$")
    ax_elsasser.set(ylabel=r"$z^\pm_{\rm rms}/v_A$", title="Elsasser amplitudes")

    # u_perp and b_perp; b_perp is in Alfven units, so b_perp_rms/vA is delta B_perp/B_0.
    # In a nearly pure z+ run u_perp = -b_perp, so the thick light u_perp shows under the thin b_perp.
    ax_perp.plot(time, run.u_perp / v_a, color="0.6", lw=2.5, label=r"$\delta u_{\perp,\rm rms}/v_A$")
    ax_perp.plot(time, run.b_perp / v_a, color="black", lw=1.2, label=r"$\delta B_{\perp,\rm rms}/B_0$")
    ax_perp.set(ylabel="rms amplitude", title="Perpendicular velocity and field")

    for ax in axes[:n_panels]:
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

    p = run.p
    fig.suptitle(
        f"{run_name(run_dir)}: slaved amplitudes  (${LPERP_LABELS[args.lperp_mode]}$)\n"
        rf"$g$ = {p.g:.4g}, $\chi$ = {p.chi:g}, $K_\rho$ = {p.K_rho0:g}, $N^2$ = {p.N_sq:.4g};  "
        rf"mean rms$(z^+_x)/z^+_{{\rm rms}}$ = {finite_mean(run.alignment, '.3f')} "
        rf"(isotropic {1.0 / np.sqrt(2.0):.3f});  mean $\chi_A$ = {finite_mean(run.chi_a, '.3g')}"
    )
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
