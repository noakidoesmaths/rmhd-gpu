"""Nonlinear-to-linear ratios of each Elsasser branch and of the entropy, against time.

Four panels sharing the time axis:

    z+ and z- panels: the measured RHS ratio chi_RMS = rms(nonlinear)/rms(linear)
        over the k_z != 0 modes (solid), and the chi_A proxy built from the
        opposite branch's amplitude and this branch's wavenumbers (dashed);
    ratio panel: chi_RMS / chi_A for each branch, on a log axis, with its mean
        over the last 40% of the run in the legend. 1 means the proxy matches
        the measured ratio; a steady O(1) factor is expected, since chi_A uses
        rms amplitudes and spectrum-weighted wavenumbers;
    entropy panel: chi_s_drive, advection {phi, s} over the background drive K_s d_y phi.

A curve is left blank where the field it describes is at roundoff.

Reads scalar_diagnostics.csv only (the rms_lin_*, chi_rhs_*_kzn0, chi_s_drive,
w_*, k_perp_* and k_prl_* columns).

    python vis/plot_chi_rhs.py RUN_DIRECTORY
    python vis/plot_chi_rhs.py RUN_DIRECTORY --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from matplotlib.ticker import FormatStrFormatter

from vis._matplotlib import COLORS, REFERENCE_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    LPERP_LABELS, add_lperp_arg, elsasser_rms, read_columns, resolve_lperp, run_directory, safe_divide,
    time_window, turbulence_strength,
)

ROUNDOFF = 1e-8
BASE_REQUIRED_COLUMNS = (
    "time", "vA", "w_plus", "w_minus",
    "k_prl_plus", "k_prl_minus",
    "rms_lin_z_plus", "rms_lin_z_minus", "chi_rhs_plus_kzn0",
    "chi_rhs_minus_kzn0", "chi_s_drive",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/chi_rhs.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "chi_rhs.png").expanduser().resolve()

    csv_path = run_dir / "scalar_diagnostics.csv"
    try:
        columns = read_columns(csv_path)
        late = time_window(columns["time"])  # last 40% of the run, for the mean ratio in the legend
    except ValueError as error:
        raise SystemExit(str(error)) from None
    required = BASE_REQUIRED_COLUMNS + (("k_perp_plus", "k_perp_minus") if args.lperp_mode == "mean" else ())
    missing = [name for name in required if name not in columns]
    if missing:
        raise SystemExit(f"{csv_path} is missing columns {', '.join(missing)}.")
    try:
        k_perp_by_branch = {
            branch: resolve_lperp(columns, run_dir, mode=args.lperp_mode, branch=branch)[1]
            for branch in ("plus", "minus")
        }
    except ValueError as error:
        raise SystemExit(f"{run_dir}: {error}") from None
    time = columns["time"]
    z = {branch: elsasser_rms(columns[f"w_{branch}"]) for branch in ("plus", "minus")}

    # Keep the RHS ratios blank when either propagation norm is at roundoff.
    lin_plus = columns["rms_lin_z_plus"]
    lin_minus = columns["rms_lin_z_minus"]
    both_resolved = (lin_plus > ROUNDOFF * lin_minus) & (lin_minus > ROUNDOFF * lin_plus)

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_plus, ax_minus, ax_ratio, ax_entropy) = plt.subplots(4, 1, sharex=True, figsize=(9.5, 11.0))
    for ax, branch, opposite, sign in ((ax_plus, "plus", "minus", "+"), (ax_minus, "minus", "plus", "-")):
        color = COLORS[f"z_{branch}"]
        chi_a = turbulence_strength(
            z[opposite], k_perp_by_branch[branch], columns[f"k_prl_{branch}"], columns["vA"],
        )
        target_resolved = z[branch] > ROUNDOFF * z[opposite]
        chi_rms = np.where(both_resolved, columns[f"chi_rhs_{branch}_kzn0"], np.nan)
        chi_a = np.where(target_resolved, chi_a, np.nan)
        ax.plot(time, chi_rms, color=color, label=rf"$\chi_{{\rm RMS}}^{sign}$ ($k_z\ne0$)")
        ax.plot(time, chi_a, color=color, ls="--", label=rf"$\chi_A^{sign}$ proxy")

        # Measured over proxy; NaN wherever either is blank or chi_A is zero.
        ratio = safe_divide(chi_rms, chi_a)
        late_ratio = ratio[late & np.isfinite(ratio)]
        mean_text = f"late mean {late_ratio.mean():.3g}" if late_ratio.size else "no late data"
        ax_ratio.plot(time, ratio, color=color,
                      label=rf"$\chi_{{\rm RMS}}^{sign}/\chi_A^{sign}$ ({mean_text})")
        ax.set_title(rf"$z^{sign}$ branch")
        if not both_resolved.any():
            ax.text(0.5, 0.5, "Elsasser RHS ratios unavailable at the saved times",
                    transform=ax.transAxes, ha="center", va="center")

    ax_entropy.plot(
        time, columns["chi_s_drive"], color=COLORS["drho"],
        label=r"$\chi_{\rm RMS,s} = \|\{\phi,s\}\|_{\rm rms}/\|K_s\partial_y\phi\|_{\rm rms}$",
    )
    ax_entropy.set_title("Entropy")

    # The ratio is a multiplicative factor, so it is shown on a log axis with 1 marked.
    ax_ratio.axhline(1.0, **REFERENCE_LINE)
    if any(np.isfinite(line.get_ydata()).any() for line in ax_ratio.lines[:2]):
        ax_ratio.set_yscale("log")
        # Plain decimals (0.4, 0.6) rather than 4x10^-1 on the log axis.
        ax_ratio.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax_ratio.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
    ax_ratio.set_title(r"Measured over proxy, $\chi_{\rm RMS}/\chi_A$")
    ax_ratio.legend()
    for ax in (ax_plus, ax_minus, ax_entropy):
        ax.set_ylim(bottom=0.0)
        if ax.get_ylim()[1] >= 1.0:
            ax.axhline(1.0, **REFERENCE_LINE)
        ax.legend()
    ax_entropy.set_xlabel("time")
    fig.supylabel(r"$\chi$")
    fig.suptitle(f"{run_name(run_dir)}: nonlinear-to-linear ratios  (${LPERP_LABELS[args.lperp_mode]}$)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
