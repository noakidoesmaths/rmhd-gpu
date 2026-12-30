"""The turbulence strength chi_A and its three factors against time, for one or more runs.

    chi_A = z+_rms k_perp_plus / (vA k_prl_plus)

chi_A is the nonlinear rate over the Alfven rate: chi_A << 1 is weak
turbulence, chi_A ~ 1 critical balance. The four panels are chi_A and its
factors z+_rms, k_perp_plus and k_prl_plus, which shows which one is still
changing when chi_A drifts. Code units: speeds in vA, wavenumbers in 2 pi / L.
The formulas (z+_rms = 2 sqrt(W+), chi_A) come from vis/run_quantities.py.

Reads the w_plus, k_perp_plus, k_prl_plus and vA columns of
scalar_diagnostics.csv, which the inhomogeneous equation sets save.

    python vis/plot_chi_a.py RUN_DIRECTORY
    python vis/plot_chi_a.py "examples/outputs_nokia_rmhd_5*_rho" --log --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vis._matplotlib import REFERENCE_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    KPERP_LABELS, LPERP_LABELS, add_lperp_arg, default_output_dir, elsasser_rms, read_columns, resolve_lperp,
    resolve_run_dirs, run_labels, turbulence_strength,
)

BASE_NEEDED_COLUMNS = ["time", "w_plus", "k_prl_plus", "vA"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--log", action="store_true", help="Use log y axes.")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path; default: chi_a.png in the run directory, or in the folder holding the runs.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    try:
        run_dirs = resolve_run_dirs(args.run_dirs)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "chi_a.png").expanduser().resolve()

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(2, 2, figsize=(11 if len(run_dirs) == 1 else 15, 7), sharex=True)
    ax_chi, ax_z, ax_kperp, ax_kprl = axes.flat

    needed = BASE_NEEDED_COLUMNS + (["k_perp_plus"] if args.lperp_mode == "mean" else [])
    for run_dir, label in zip(run_dirs, run_labels(run_dirs)):
        try:
            columns = read_columns(run_dir / "scalar_diagnostics.csv")
        except ValueError as error:
            raise SystemExit(str(error)) from None
        missing = [name for name in needed if name not in columns]
        if missing:
            raise SystemExit(f"{run_dir} is missing columns {missing}; chi_A cannot be computed for this run.")
        try:
            _, k_perp = resolve_lperp(columns, run_dir, mode=args.lperp_mode, branch="plus")
        except ValueError as error:
            raise SystemExit(f"{run_dir}: {error}") from None
        time = columns["time"]
        z_plus = elsasser_rms(columns["w_plus"])
        chi_a = turbulence_strength(z_plus, k_perp, columns["k_prl_plus"], columns["vA"])
        ax_chi.plot(time, chi_a, label=label)
        ax_z.plot(time, z_plus / columns["vA"], label=label)
        ax_kperp.plot(time, k_perp, label=label)
        ax_kprl.plot(time, columns["k_prl_plus"], label=label)

    k_label = KPERP_LABELS[args.lperp_mode]
    ax_chi.axhline(1.0, **REFERENCE_LINE, label=r"$\chi_A = 1$ (critical balance)")
    ax_chi.set(ylabel=r"$\chi_A$", title=rf"$\chi_A = z^+_{{\rm rms}}\,{k_label} / (v_A \langle k_\parallel\rangle)$")
    ax_z.set(ylabel=r"$z^+_{\rm rms} / v_A$", title=r"$z^+$ amplitude")
    ax_kperp.set(xlabel="time", ylabel=rf"${k_label}$ of $z^+$ ($2\pi/L$)", title="Perpendicular wavenumber")
    ax_kprl.set(xlabel="time", ylabel=r"$\langle k_\parallel\rangle^+$ ($2\pi/L$)", title="Parallel wavenumber")
    if args.log:
        for ax in axes.flat:
            ax.set_yscale("log")
    if len(run_dirs) == 1:
        ax_chi.legend()
    else:  # many runs: keep the legend off the data
        fig.legend(*ax_chi.get_legend_handles_labels(), loc="outside right center")

    l_label = LPERP_LABELS[args.lperp_mode]
    if len(run_dirs) == 1:
        fig.suptitle(rf"{run_name(run_dirs[0])}: turbulence strength $\chi_A$ and its factors  (${l_label}$)")
    else:
        fig.suptitle(rf"Turbulence strength $\chi_A$ and its factors  (${l_label}$)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
