"""Pressure-supported, magnetically supported and mixed equilibria on the same axes, one point per run.

Force balance is g = vA^2 K_b0 + cs^2 K_p0/gamma. The marker shows which term holds
the plasma up, from f_B = vA^2 K_b0 / g (vis/run_quantities.equilibrium_kind):

    circle    pressure supported        f_B = 0
    triangle  magnetically supported    f_B = 1
    square    mixed support             any other f_B
    diamond   no gravity                f_B undefined

f_B counts as 0 or 1 within --support-tolerance (default 0.02). Runs meant to have
equal pressure and magnetic GRADIENTS (K_p0 = K_b0) are mixed, but at low beta they are
almost magnetically supported: K_p0 = 0.0943, g = 0.1 and cs^2 = 0.1 vA^2 give f_B = 0.94.

--panels takes panel names or groups, in display order (default: all):

    density        rms(delta rho/rho_0)
    reflection     z-_rms / z+_rms
    energy         W_s / W+
    transport      = transport_rho, transport_psi:  V_rho_x / eta_turb and V_psi_x / eta_turb
    heating        = DCF, CCR, ACR:                 Q_DCF, Q_CCR and Q_ACR
    cancellation   eps_cancel = |Q_DCF + Q_ACR| / (|Q_DCF| + |Q_ACR|), hollow grey when both are
                   small against Q_CCR (as in vis/plot_heating_cancellation.py)

Nothing is defined here: fluxes and amplitudes come from vis/run_quantities.py, the
heating rates from vis/plot_net_heating.py and eps_cancel from
vis/plot_heating_cancellation.py. Ratios are ratios of window means and error bars
are block errors. Colour is the quantity, as in every vis plot.

The comparison is fair only between runs with the same z+, resolution, forcing and
projection; compare points at the same --x.

Reads scalar_diagnostics.csv and input_copy.input of each run.

    python vis/plot_equilibrium_comparison.py RUN_1 RUN_2 RUN_3 --show
    python vis/plot_equilibrium_comparison.py "examples/outputs_aoraki_g01/*_e2.25" --x K_rho0 \\
        --panels transport heating cancellation
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.plot_heating_cancellation import FLAGGED_COLOR, cancellation
from vis.plot_net_heating import load_net_heating
from vis.run_quantities import (
    ETA_LABELS, LPERP_LABELS, SCAN_LABELS, add_eta_arg, add_lperp_arg, block_error, column, default_output_dir,
    describe_window, equilibrium_kind, load_run, resolve_run_dirs, run_window, scan_values, set_scan_xscale,
    write_summary_csv,
)

# Panel name, also its CSV column: (colour, title, y label).
PANELS = {
    "density": (COLORS["drho"], "Density fluctuation", r"rms$(\delta\rho/\rho_0)$"),
    "reflection": (COLORS["z_minus"], "Reflected wave", r"$z^-_{\rm rms}/z^+_{\rm rms}$"),
    "energy": (COLORS["w_s"], "Entropy-mode energy", r"$W_s/W^+$"),
    "transport_rho": (COLORS["drho"], "Density transport", r"$V_{\rho,x}/\eta_{\rm turb}$"),
    "transport_psi": (COLORS["total"], "Magnetic transport", r"$V_{\psi,x}/\eta_{\rm turb}$"),
    "DCF": (COLORS["buoyancy"], "Direct compressive feedback", r"$Q_{\rm DCF}$"),
    "CCR": (COLORS["dissipation"], "Cascade heating", r"$Q_{\rm CCR}$"),
    "ACR": (COLORS["total"], "Background relaxation", r"$Q_{\rm ACR}$"),
    "cancellation": (COLORS["measured"], "DCF-ACR cancellation (0 = exact, 1 = none)", r"$\epsilon_{\rm cancel}$"),
}
GROUPS = {"transport": ("transport_rho", "transport_psi"), "heating": ("DCF", "CCR", "ACR")}
MARKERS = {
    "pressure": ("o", "pressure supported ($f_B = 0$)"),
    "magnetic": ("^", "magnetically supported ($f_B = 1$)"),
    "mixed": ("s", "mixed support (other $f_B$)"),
    "no gravity": ("D", "no gravity ($f_B$ undefined)"),
}


def read_run(run_dir, args):
    """Every panel's value and block error for one run, with its equilibrium and all --x values."""
    run = load_run(run_dir, ["drho"], lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
    window = run_window(run, tmin=args.tmin, tmax=args.tmax)
    _, heating = load_net_heating(run_dir, tmin=args.tmin, tmax=args.tmax, n_blocks=args.blocks, columns=run.columns)
    row = {"run": run_name(run_dir), "equilibrium": equilibrium_kind(run.p, args.support_tolerance),
           "g": float(run.p.g), **scan_values(run, window)}

    ones = np.ones_like(run.times)
    for name, numerator, denominator in (
        ("density", run.measured["drho"], ones),
        ("reflection", run.z_minus, run.z_plus),
        ("energy", column(run.columns, "w_s"), column(run.columns, "w_plus")),
        ("transport_rho", run.v_rho_x, run.eta_turb),
        ("transport_psi", run.v_psi_x, run.eta_turb),
    ):
        bottom = np.mean(denominator[window])
        row[name] = float(np.mean(numerator[window]) / bottom) if bottom > 0.0 else np.nan
        row[name + "_err"] = block_error(numerator[window], args.blocks, denominator[window])

    for name in ("DCF", "CCR", "ACR"):
        row[name], row[name + "_err"] = heating[f"Q_{name}"], heating[f"Q_{name}_err"]
    size = abs(row["DCF"]) + abs(row["ACR"])
    row["cancellation"], row["flagged"] = cancellation(row["DCF"], row["ACR"], row["CCR"])
    row["cancellation_err"] = heating["Q_DCF_ACR_err"] / size if size else np.nan
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--x", dest="x_key", choices=tuple(SCAN_LABELS), default="K_rho0",
                        help="Horizontal axis (default K_rho0).")
    parser.add_argument("--panels", nargs="+", choices=(*GROUPS, *PANELS), default=tuple(PANELS),
                        help="Panels or groups of panels, in display order (default: all).")
    parser.add_argument("--support-tolerance", type=float, default=0.02,
                        help="f_B this close to 0 or 1 counts as pressure or magnetically supported (default 0.02).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path (CSV goes next to it); default: equilibrium_comparison.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    panels = list(dict.fromkeys(name for choice in args.panels for name in GROUPS.get(choice, (choice,))))

    try:
        run_dirs = resolve_run_dirs(args.paths)
        rows = [read_run(run_dir, args) for run_dir in run_dirs]
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "equilibrium_comparison.png").expanduser().resolve()

    print(f"{'run':<44} {'support':>10} {'f_B':>7} {args.x_key:>9} " + " ".join(f"{name:>13}" for name in panels))
    for row in rows:
        print(f"{row['run']:<44} {row['equilibrium']:>10} {row['f_B']:>7.3f} {row[args.x_key]:>9.3g} "
              + " ".join(f"{row[name]:>13.3g}" for name in panels))
    write_summary_csv(rows, output.with_suffix(".csv"))
    x = np.array([row[args.x_key] for row in rows])
    if not np.isfinite(x).all():
        print(f"{np.sum(~np.isfinite(x))} run(s) not drawn: {args.x_key} is undefined for them.")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    cols = 2 if len(panels) == 4 else min(3, len(panels))
    n_rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(max(5.2 * cols, 8.0), 4.2 * n_rows + 0.6), squeeze=False)
    for unused in axes.flat[len(panels):]:
        fig.delaxes(unused)

    kinds = [kind for kind in MARKERS if any(row["equilibrium"] == kind for row in rows)]
    for ax, name in zip(axes.flat, panels):
        color, title, ylabel = PANELS[name]
        for kind in kinds:
            for flagged in (False, True):
                group = [row for row in rows if row["equilibrium"] == kind
                         and (name == "cancellation" and row["flagged"]) == flagged]
                if not group:
                    continue
                errors = np.array([row[name + "_err"] for row in group])
                ax.errorbar([row[args.x_key] for row in group], [row[name] for row in group],
                            yerr=errors if np.isfinite(errors).any() else None, ls="none", marker=MARKERS[kind][0],
                            ms=7, capsize=3, alpha=0.85, color=FLAGGED_COLOR if flagged else color,
                            mfc="none" if flagged else None)
        if not any(np.isfinite(row[name]) for row in rows):
            ax.text(0.5, 0.5, "not saved by these runs", transform=ax.transAxes, ha="center")
        ax.axhline(0.0, **ZERO_LINE)
        set_scan_xscale(ax, args.x_key, x)
        ax.set(title=title, xlabel=SCAN_LABELS[args.x_key], ylabel=ylabel)

    handles = [plt.Line2D([], [], ls="none", marker=MARKERS[kind][0], ms=8, color="0.3", label=MARKERS[kind][1])
               for kind in kinds]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    fig.suptitle(f"Equilibria compared: {describe_window(args.tmin, args.tmax)}\n"
                 f"${LPERP_LABELS[args.lperp_mode]}$,  ${ETA_LABELS[args.eta_mode]}$")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
