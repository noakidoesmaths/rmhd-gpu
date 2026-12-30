"""Every closure estimate at a glance: a heatmap of measured / estimated, one column per run.

    row                     measured                    estimate (Squire et al., arXiv:2607.08036)
    density rms             rms(drho)                   |F_rho| l_perp z+_x / z+          Eq. (47)
    parallel velocity rms   rms(du_par)/vA              |F_u|   l_perp z+_x / z+          Eq. (47)
    parallel magnetic rms   (vA^2/vS^2) rms(dB_par)     |F_B|   l_perp z+_x / z+          Eq. (47)
    reflected wave          z-_rms                      l_perp |g| rms(drho) / z+         Eq. (73), MEASURED drho
    density transport       V_rho_x                     eta_turb F_rho                    Eq. (80)
    magnetic transport      V_psi_x                     eta_turb F_psi                    Eq. (85)
    DCF                     -(d_t W+)|_buoyancy         -g F_rho eta_turb                 Eq. (69)
    CCR                     W+ dissipation rate         |g F_rho| l_perp z+_x / 4         Eq. (75)
    ACR                     g (V_rho_x - V_psi_x)       g eta_turb (F_rho - F_psi)        Eq. (78)

All are defined in vis/run_quantities.py. Both sides are averaged over the window
before dividing. The number in a cell is the signed ratio, the colour log10|ratio|:

    blue     the theory overpredicts            white    agreement
    red      the theory underpredicts           hatched  the measured sign is not the predicted one
    grey     no usable ratio: the estimate is negligible (0) or the data are missing (?)

The rows are not independent. DCF is -g V_rho_x apart from the small z- part, so
"DCF" and "density transport" nearly repeat each other, and ACR is their difference
with V_psi_x. The coefficients of the closure are of order one, so what matters is
whether a row keeps its colour across the scan, not whether it is white.

An estimate is negligible when its drive is the small difference of large terms,
|F| < --min-drive (sum of |terms|), default 0.1, or zero. For example F_u = -K_b0
vanishes in a pressure-supported equilibrium and F_rho at the neutral gradient
K_rho0 = g/(vA^2 + cs^2). Reflection and heating have no estimate without gravity.

Columns are sorted by --x (default K_rho0) and labelled with its value and the kind of
support (vis/plot_equilibrium_comparison.py). The colours saturate at --decades (default 1).
The CSV has one line per cell, with the measured and estimated values.

    python vis/plot_closure_summary.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_closure_summary.py "examples/outputs_aoraki_g01/pem_*" --x chi_A --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import (
    ETA_LABELS, LPERP_LABELS, SCAN_LABELS, add_eta_arg, add_lperp_arg, budget_rows, default_output_dir,
    describe_window, equilibrium_kind, interval_mean, load_run, resolve_run_dirs, run_window, scan_values,
    write_summary_csv,
)

ROWS = {
    "drho": r"Density RMS  $\delta\rho$",
    "du_par": r"Parallel velocity RMS  $\delta u_\parallel$",
    "db_par": r"Parallel magnetic RMS  $\delta B_\parallel$",
    "z_minus": r"Reflected wave  $z^-$",
    "V_rho": r"Density transport  $V_{\rho,x}$",
    "V_psi": r"Magnetic transport  $V_{\psi,x}$",
    "Q_DCF": r"DCF  $Q_{\rm DCF}$",
    "Q_CCR": r"CCR  $Q_{\rm CCR}$",
    "Q_ACR": r"ACR  $Q_{\rm ACR}$",
}
MISSING_COLOR = "0.8"


def drive_strength(p):
    """|F| over the sum of the sizes of its terms, for each row: 1 if nothing cancels, 0 if the drive vanishes.

    The terms are the gravity, pressure and density parts of the drives
    (`background_drives`, `psi_drive`) with K_b0 = g/vA^2 - chi K_p0/gamma inserted.
    """
    gravity, pressure = p.g / p.vA**2, p.K_p0 / p.gamma
    f_rho = (gravity / (1.0 + p.chi), -p.K_rho0)
    f_psi = (-(1.0 + p.alpha) * gravity, 2.0 * p.chi * pressure)  # alpha (1 + chi) = chi
    terms = {
        "drho": f_rho,
        "du_par": (-gravity, p.chi * pressure),
        "db_par": (-gravity, (1.0 + p.chi) * pressure),
        "V_rho": f_rho,
        "V_psi": f_psi,
        # The reflection and heating estimates are also proportional to g.
        "z_minus": (p.g,),
        "Q_DCF": f_rho if p.g != 0.0 else (0.0,),
        "Q_CCR": f_rho if p.g != 0.0 else (0.0,),
        "Q_ACR": (*f_rho, *(-term for term in f_psi)) if p.g != 0.0 else (0.0,),
    }
    return {name: abs(sum(parts)) / sum(abs(part) for part in parts) if any(parts) else 0.0
            for name, parts in terms.items()}


def closure_ratios(run, window, budget, min_drive):
    """One dict per heatmap row: measured, estimated, ratio and status (ok, wrong_sign, negligible, missing)."""
    strength = drive_strength(run.p)
    pairs = {name: (run.measured[name], run.predicted[name]) for name in ("drho", "du_par", "db_par")}
    pairs.update(
        z_minus=(run.z_minus, run.z_ratio_predicted * run.z_plus),
        V_rho=(run.v_rho_x, run.v_rho_x_predicted),
        V_psi=(run.v_psi_x, run.v_psi_x_predicted),
        Q_DCF=(run.q_dcf, run.q_dcf_predicted),
        Q_CCR=(run.q_ccr, run.q_ccr_predicted),
        Q_ACR=(run.q_acr, run.q_acr_predicted),
    )
    cells = []
    for name, (measured, estimated) in pairs.items():
        if name == "Q_CCR":  # a budget column: averaged over each output interval, so weighted by it
            measured_mean = interval_mean(measured, run.times, budget)
        else:
            measured_mean = float(np.mean(measured[window]))
        estimated_mean = float(np.mean(estimated[window]))
        ratio = np.nan
        if strength[name] < min_drive or estimated_mean == 0.0:
            status = "negligible"
        elif not np.isfinite(measured_mean / estimated_mean) or measured_mean == 0.0:
            status = "missing"
        else:
            ratio = measured_mean / estimated_mean
            status = "ok" if ratio > 0.0 else "wrong_sign"
        cells.append({"diagnostic": name, "measured": measured_mean, "estimated": estimated_mean, "ratio": ratio,
                      "log10_abs_ratio": float(np.log10(abs(ratio))) if np.isfinite(ratio) else np.nan,
                      "drive_strength": strength[name], "status": status})
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--x", dest="x_key", choices=tuple(SCAN_LABELS), default="K_rho0",
                        help="Quantity that orders and labels the columns (default K_rho0).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--min-drive", type=float, default=0.1,
                        help="Grey out estimates whose drive is below this fraction of its terms (default 0.1).")
    parser.add_argument("--decades", type=float, default=1.0,
                        help="Colours saturate at a ratio of 10^(+-DECADES) (default 1).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: closure_summary.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    if not args.decades > 0.0:
        parser.error("--decades must be positive.")

    columns = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            run = load_run(run_dir, lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
            window = run_window(run, tmin=args.tmin, tmax=args.tmax)
            budget = budget_rows(run.times, tmin=args.tmin, tmax=args.tmax)
            columns.append({"run": run_name(run_dir), "support": equilibrium_kind(run.p),
                            "x": scan_values(run, window)[args.x_key],
                            "cells": closure_ratios(run, window, budget, args.min_drive)})
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    columns.sort(key=lambda item: item["x"])  # equal values keep the order given

    output = (args.output or default_output_dir(run_dirs) / "closure_summary.png").expanduser().resolve()
    print(f"{'run':<44} {args.x_key:>9} " + " ".join(f"{name:>8}" for name in ROWS))
    for item in columns:
        print(f"{item['run']:<44} {item['x']:>9.3g} " + " ".join(f"{cell['ratio']:>8.2g}" for cell in item["cells"]))
    write_summary_csv([{"run": item["run"], "support": item["support"], args.x_key: item["x"], **cell}
                       for item in columns for cell in item["cells"]], output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    logs = np.array([[cell["log10_abs_ratio"] for cell in item["cells"]] for item in columns]).T
    fig, ax = plt.subplots(figsize=(4.8 + 1.15 * len(columns), 6.6))
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad=MISSING_COLOR)
    image = ax.imshow(np.ma.masked_invalid(logs), cmap=cmap, vmin=-args.decades, vmax=args.decades, aspect="auto")
    for i_column, item in enumerate(columns):
        for i_row, cell in enumerate(item["cells"]):
            if cell["status"] == "wrong_sign":
                ax.add_patch(plt.Rectangle((i_column - 0.5, i_row - 0.5), 1, 1, fill=False, hatch="///",
                                           edgecolor="0.35", lw=0.0))
            text = {"negligible": "0", "missing": "?"}.get(cell["status"], f"{cell['ratio']:.2g}")
            dark = np.isfinite(cell["ratio"]) and abs(cell["log10_abs_ratio"]) > 0.65 * args.decades
            box = {"facecolor": image.cmap(image.norm(cell["log10_abs_ratio"])), "edgecolor": "none", "pad": 1.5}
            ax.text(i_column, i_row, text, ha="center", va="center", fontsize="medium", color="white" if dark else "black",
                    bbox=box if cell["status"] == "wrong_sign" else None)
    ax.grid(False)
    ax.set_xticks(range(len(columns)), [f"{item['x']:.3g}\n{item['support']}" for item in columns])
    ax.set_yticks(range(len(ROWS)), ROWS.values())
    ax.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)  # white lines between the cells
    ax.set_yticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5, alpha=1.0)
    ax.tick_params(which="both", length=0)
    ax.set_xlabel(SCAN_LABELS[args.x_key] + "  and support")

    bar = fig.colorbar(image, ax=ax, extend="both", pad=0.02)
    bar.set_label(r"$\log_{10}|$measured / estimated$|$" + "\nblue: theory overpredicts,  red: underpredicts")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.35", hatch="///", lw=0.0,
                             label="wrong predicted sign"),
               plt.Rectangle((0, 0), 1, 1, color=MISSING_COLOR, label="grey: estimate negligible (0) or no data (?)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    fig.suptitle(f"Measured / estimated: {describe_window(args.tmin, args.tmax)}\n"
                 f"${LPERP_LABELS[args.lperp_mode]}$,  ${ETA_LABELS[args.eta_mode]}$")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
