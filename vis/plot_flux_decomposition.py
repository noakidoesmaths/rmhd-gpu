"""The magnetic flux V_psi_x and its two parts across a scan, measured and estimated, one point per run.

Squire et al., arXiv:2607.08036, Eqs. (79) and (85). V_psi_x is a sum of two
correlations, each with its own share of the closure estimate:

    (a) V_psi,1 = <(delta B_par/B_0) delta u_x>         ~  eta_turb (vS^2/vA^2) F_B
    (b) V_psi,2 = -<delta u_par delta B_x/B_0>          ~  eta_turb F_u
    (c) V_psi_x = V_psi,1 + V_psi,2                     ~  eta_turb (F_u + vS^2 F_B/vA^2)

Two large parts of opposite sign leave a small V_psi_x that no order-of-magnitude
estimate can get right, even if each part is estimated well. The three panels
share their y axis, so this shows as (a) and (b) far from zero but (c) near it.
The table also prints |V_psi_x| / (|V_psi,1| + |V_psi,2|): 1 is no cancellation, 0 complete.

Filled points are window means of the measured fluxes, with block errors; hollow
squares are the estimates, averaged over the same window. Everything comes from
vis/run_quantities.py (v_psi_x_parts recovers the parts for runs that did not
save them). For one run against time, use vis/plot_flux_time.py.

--x chooses the horizontal axis (vis/run_quantities.SCAN_LABELS, default K_rho0).
The fluxes are not normalised, and eta_turb grows with z+, so give runs with the
same z+, resolution, forcing and projection.

Reads scalar_diagnostics.csv and input_copy.input of each run.

    python vis/plot_flux_decomposition.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_flux_decomposition.py "examples/outputs_aoraki_g01/*_e2.25" --x f_B --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    ETA_LABELS, LPERP_LABELS, SCAN_LABELS, add_eta_arg, add_lperp_arg, block_error, default_output_dir,
    describe_window, load_run, resolve_run_dirs, run_window, safe_divide, scan_values, set_scan_xscale,
    write_summary_csv,
)

# CSV name: (colour, title, estimate).
PANELS = {
    "V_psi_1": (COLORS["db_par"], r"(a) $V_{\psi,1} = \langle(\delta B_\parallel/B_0)\,\delta u_x\rangle$",
                r"$\eta_{\rm turb}\,v_S^2 F_B/v_A^2$"),
    "V_psi_2": (COLORS["du_par"], r"(b) $V_{\psi,2} = -\langle\delta u_\parallel\,\delta B_x/B_0\rangle$",
                r"$\eta_{\rm turb}\,F_u$"),
    "V_psi": (COLORS["total"], r"(c) $V_{\psi,x} = V_{\psi,1} + V_{\psi,2}$",
              r"$\eta_{\rm turb}\,(F_u + v_S^2 F_B/v_A^2)$"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--x", dest="x_key", choices=tuple(SCAN_LABELS), default="K_rho0",
                        help="Horizontal axis (default K_rho0).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: flux_decomposition.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            run = load_run(run_dir, fields=(), lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
            window = run_window(run, tmin=args.tmin, tmax=args.tmax)
            row = {"run": run_name(run_dir), "g": float(run.p.g), **scan_values(run, window)}
            for name, measured, estimated in (
                ("V_psi_1", run.v_psi_x_db_par, run.v_psi_x_db_par_predicted),
                ("V_psi_2", run.v_psi_x_du_par, run.v_psi_x_du_par_predicted),
                ("V_psi", run.v_psi_x, run.v_psi_x_predicted),
            ):
                row[name] = float(np.mean(measured[window]))
                row[name + "_err"] = block_error(measured[window], args.blocks)
                row[name + "_estimated"] = float(np.mean(estimated[window]))
            row["remaining"] = float(safe_divide(abs(row["V_psi"]), abs(row["V_psi_1"]) + abs(row["V_psi_2"])))
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    if not any(np.isfinite(row["V_psi"]) for row in rows):
        raise SystemExit("No run saved V_psi_x, and it cannot be recovered from acr_B (K_b0 = 0); rerun to save it.")

    output = (args.output or default_output_dir(run_dirs) / "flux_decomposition.png").expanduser().resolve()
    print(f"{'run':<44} {args.x_key:>9} {'V_psi,1':>10} {'(est.)':>10} {'V_psi,2':>10} {'(est.)':>10} "
          f"{'V_psi':>10} {'(est.)':>10} {'remaining':>9}")
    for row in rows:
        values = " ".join(f"{row[name]:>10.2e} {row[name + '_estimated']:>10.2e}" for name in PANELS)
        print(f"{row['run']:<44} {row[args.x_key]:>9.3g} {values} {row['remaining']:>9.3f}")
        if np.isnan(row["V_psi_1"]):
            print(f"{row['run']}: the parts were not saved and cannot be recovered.")
    write_summary_csv(rows, output.with_suffix(".csv"))

    x = np.array([row[args.x_key] for row in rows])
    if not np.isfinite(x).all():
        print(f"{np.sum(~np.isfinite(x))} run(s) not drawn: {args.x_key} is undefined for them.")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=True, sharey=True)
    for ax, (name, (color, title, estimate)) in zip(axes, PANELS.items()):
        errors = np.array([row[name + "_err"] for row in rows])
        ax.errorbar(x, [row[name] for row in rows], yerr=errors if np.isfinite(errors).any() else None,
                    ls="none", marker="o", ms=6, color=color, capsize=3, label="measured")
        ax.plot(x, [row[name + "_estimated"] for row in rows], ls="none", marker="s", ms=9, mfc="none", mec=color,
                label=f"estimate {estimate}")
        ax.axhline(0.0, **ZERO_LINE)
        set_scan_xscale(ax, args.x_key, x)
        ax.set(title=title, xlabel=SCAN_LABELS[args.x_key])
        ax.legend()
    axes[0].set_ylabel("flux across the gradient (common axis)")
    fig.suptitle(rf"The two parts of $V_{{\psi,x}}$: {describe_window(args.tmin, args.tmax)}"
                 rf"  (${LPERP_LABELS[args.lperp_mode]}$,  ${ETA_LABELS[args.eta_mode]}$)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
