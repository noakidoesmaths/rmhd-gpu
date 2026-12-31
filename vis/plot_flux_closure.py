"""The dimensionless density and psi fluxes across the gradient against chi_A, one point per run.

Squire et al., arXiv:2607.08036, Eqs. (79), (80) and (85). The closure says the
fluxes across the background gradient are diffusive, with one eddy-scale
diffusivity eta_turb = l_perp z+_x^2 / (2 z+_rms) (vis/run_quantities.py):

    V_rho_x = <(delta rho/rho_0) delta u_x>                              ~  eta_turb F_rho   (Eq. 80)
    V_psi_x = <(delta B_par/B_0) delta u_x - delta u_par delta B_x/B_0>  ~  eta_turb F_psi   (Eq. 85)

with F_psi = F_u + (vS^2/vA^2) F_B. --panels picks the panels, left to right
(default: all except raw drho):

    V_rho:  mean(V_rho_x) / mean(l_perp F_rho rms(z+_x)^2 / z+_rms)    estimate: 1/2 (dashed line)
    V_psi:  mean of V_psi_x / (F_psi z+_rms l_perp)                     estimate: z+_x^2/(2 z+^2) per run (hollow squares)
    V_rho_A: mean(V_rho_x) / mean(F_rho rms(z+_x)^2 / (vA k_prl_plus))
    A_rho: mean(drho_rms) / mean(|F_rho| l_perp rms(z+_x)/z+_rms)
    A_rho_over_chi_A: plotted A_rho divided by the window mean of chi_A
    r_rho_u: mean of signed V_rho_x / (drho_rms u_x_rms), on a linear axis
    T_rho:  density lifetime in eddy times l_perp/z+_rms                estimate: 1 (dashed line)
    drho:   rms(delta rho/rho_0)                                        no estimate
    V_psi_normalized: mean(V_psi_x) / mean(l_perp F_psi rms(z+_x)^2 / z+_rms)   estimate: 1/2 (dashed line)
    V_rho_over_eta: mean(V_rho_x) / mean(eta_turb)                      estimate: F_rho per run (hollow squares)
    V_psi_over_eta: mean(V_psi_x) / mean(eta_turb)                      estimate: F_psi per run (hollow squares)

V_psi_normalized is V_psi in the form of the V_rho panel: the measured z+_x is in the
denominator, so the estimate is the same 1/2 for every run and the two fluxes compare directly.
F_psi is one number for the sum of two parts that can cancel (vis/plot_flux_decomposition.py),
so a value far from 1/2, or negative, need not mean that eta_turb is wrong.

The last two do not divide by the drive, so they stay finite where F_rho or F_psi
passes through zero and show on a linear axis whether the flux reverses with it.

T_rho is how long a density fluctuation survives. The gradient produces density
variance <drho^2>/2 at the rate V_rho_x F_rho, so in a steady state (neglecting
the exchange with the slow modes) it is removed after

    lifetime = mean(drho_rms^2) / (2 F_rho mean(V_rho_x)),   T_rho = lifetime / mean(l_perp/z+_rms)

Eqs. (47) and (80) together assume T_rho = 1: mixed away in one eddy time. A
larger T_rho means drho accumulates over many eddy times, so rms(drho) exceeds
Eq. (47) even where the flux agrees. Without a down-gradient flux
(V_rho_x F_rho > 0) nothing is produced and T_rho is left blank.

Without u_x_rms, use rms(z+_x)/2 only for one-way waves (z- rms at
most 1e-8 times rms(z+_x)). Mixed waves need the x-component covariance.

The density panel divides window means (not the mean of the ratio), which makes
its estimate exactly 1/2 without an isotropy assumption. The grey dotted line in
the psi panel is the isotropic value 1/4; the vertical dotted line is
chi_A = 1 (the closure assumes chi_A >~ 1). Measured points are filled, blue
for density and black for V_psi; the y axis is symlog when a value is negative, else log.
--eta-turb isotropic uses the paper's eta_turb = z+_rms l_perp / 4 instead of the
measured z+_x: rms(z+_x)^2 becomes z+_rms^2/2 in the V_rho, V_psi and V_rho_A
panels, and the V_psi estimate is 1/4. The amplitude and lifetime panels do not
contain eta_turb and stay the same.

--x plots against a background parameter instead of chi_A (for a scan at fixed
forcing, where chi_A barely changes): K_rho0, K_b0, K_p0, the drives F_rho and
F_psi, the magnetic share of the support f_B = vA^2 K_b0/g (undefined without
gravity), or any other axis of vis/run_quantities.SCAN_LABELS. Error bars are block-averaged standard errors over the window (--blocks blocks).

The window is the last --tail-fraction of each run (0.4 by default), or
[--tmin, --tmax]. The window means, including the dimensional ones, are printed
and saved to a CSV next to the image.

Reads scalar_diagnostics.csv and input_copy.input of each run.

    python vis/plot_flux_closure.py "examples/rho_Kp0_grad_3.0/energy_*" --tmin 36 --tmax 60
    python vis/plot_flux_closure.py RUN_1 RUN_2 --panels V_rho V_psi drho --show
    python vis/plot_flux_closure.py RUN_1 RUN_2 --x F_rho --panels V_rho_over_eta V_psi_over_eta --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, REFERENCE_LINE, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    DEFAULT_ETA_MODE, DEFAULT_LPERP_MODE, ETA_LABELS, KPERP_LABELS, LPERP_LABELS, SCAN_LABELS, add_eta_arg,
    add_lperp_arg, block_error, default_output_dir, describe_window, load_run, resolve_run_dirs, run_labels,
    run_window, safe_divide, scan_values, set_scan_xscale, write_summary_csv,
)

DEFAULT_PANELS = ("V_rho", "V_psi", "V_rho_A", "A_rho", "r_rho_u", "A_rho_over_chi_A", "T_rho")
PANELS = DEFAULT_PANELS + ("drho", "V_psi_normalized", "V_rho_over_eta", "V_psi_over_eta")
ISOTROPIC_CLOSURE = 0.25  # z+_x^2 / (2 z+^2) with z+_x^2 = z+^2/2


def flux_ratio(flux, drive, run):
    """V / (F z+_rms l_perp) at every saved time; NaN when the drive is zero."""
    if drive == 0.0:
        return np.full_like(run.times, np.nan)
    return flux / (drive * run.z_plus * run.l_perp)


def read_run(run_dir, *, tmin=None, tmax=None, tail_fraction=0.4, n_blocks=5, lperp_mode=DEFAULT_LPERP_MODE,
             eta_mode=DEFAULT_ETA_MODE):
    """Window means of chi_A, the dimensionless fluxes and their estimate for one run."""
    run = load_run(run_dir, ["drho"], lperp_mode=lperp_mode, eta_mode=eta_mode)
    window = run_window(run, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    f_rho, f_psi = run.drives["drho"], run.f_psi

    def mean(values):
        """Plain window mean: a NaN in the window (missing column, zero drive) makes it NaN."""
        return float(np.asarray(values)[window].mean())

    # Spatial averaging gives <z+_x z+_x> = rms(z+_x)^2. The density ratio averages
    # numerator and denominator in time before dividing (not mean(V/D)).
    # rho_normalization is 2 F_rho eta_turb, so its estimate is 1/2 for both eta modes.
    z_x_squared = run.z_plus**2 / 2.0 if eta_mode == "isotropic" else run.z_plus_x**2
    rho_normalization = f_rho * run.l_perp * safe_divide(z_x_squared, run.z_plus)
    point = {
        "run": run_name(run.run_dir),
        "lperp_mode": lperp_mode,
        "eta_mode": eta_mode,
        "K_rho0": float(run.p.K_rho0),
        "t_start": float(run.times[window][0]),
        "t_end": float(run.times[window][-1]),
        "F_rho": float(f_rho),
        "F_psi": float(f_psi),
        "chi_A": mean(run.chi_a),
        "z_plus_rms": mean(run.z_plus),
        "k_perp_effective": mean(run.k_perp),
        "k_prl_plus": mean(run.k_prl),
        "V_rho_normalization": mean(rho_normalization),
        "V_psi_over_F_z_l": mean(flux_ratio(run.v_psi_x, f_psi, run)),
        # The estimate of V_psi_x/(F_psi z+ l_perp): eta_turb / (z+ l_perp) = z+_x^2 / (2 z+^2), or 1/4.
        "closure": mean(safe_divide(run.eta_turb, run.z_plus * run.l_perp)),
        "z_plus_x_over_z_plus": mean(run.alignment),
        # Dimensional means, for reference.
        "V_rho_x": mean(run.v_rho_x),
        "V_rho_x_predicted": mean(run.v_rho_x_predicted),
        "V_psi_x": mean(run.v_psi_x),
        "V_psi_x_predicted": mean(run.v_psi_x_predicted),
        "eta_turb": mean(run.eta_turb),
        "drho_rms": mean(run.measured["drho"]),
    }
    point.update(scan_values(run, window))  # every --x axis
    # Without the drive in the denominator: finite, and signed, where F_rho or F_psi crosses zero.
    for key, flux in (("V_rho_over_eta", run.v_rho_x), ("V_psi_over_eta", run.v_psi_x)):
        point[key] = mean(flux) / point["eta_turb"] if point["eta_turb"] > 0.0 else np.nan
        point[key + "_err"] = block_error(flux[window], n_blocks, run.eta_turb[window])

    # F_rho may be negative, so the signed denominator is kept (safe_divide would
    # blank it: it is meant for positive rms quantities).
    normalization = point["V_rho_normalization"]
    point["V_rho_normalized"] = point["V_rho_x"] / normalization if abs(normalization) > 0.0 else np.nan
    point["V_rho_normalized_err"] = block_error(run.v_rho_x[window], n_blocks, rho_normalization[window])
    psi_normalization = f_psi * run.l_perp * safe_divide(z_x_squared, run.z_plus)  # 2 F_psi eta_turb
    normalization = mean(psi_normalization)
    point["V_psi_normalized"] = point["V_psi_x"] / normalization if abs(normalization) > 0.0 else np.nan
    point["V_psi_normalized_err"] = block_error(run.v_psi_x[window], n_blocks, psi_normalization[window])
    point["V_psi_over_F_z_l_err"] = block_error(flux_ratio(run.v_psi_x, f_psi, run)[window], n_blocks)
    point["drho_rms_err"] = block_error(run.measured["drho"][window], n_blocks)

    # Average each denominator over the same window, including the changing
    # parallel wavenumber. Dividing the first panel by mean(chi_A) can differ.
    alfven_norm = f_rho * safe_divide(z_x_squared, run.p.vA * run.k_prl)
    for key, numerator, denominator in (
        ("V_rho_A", run.v_rho_x, alfven_norm),
        ("A_rho", run.measured["drho"], run.predicted["drho"]),
    ):
        den = mean(denominator)
        point[key] = mean(numerator) / den if abs(den) > 0 else np.nan
        point[key + "_err"] = block_error(numerator[window], n_blocks, denominator[window])

    # Use the same two window statistics as the A_rho panel and horizontal axis.
    chi = point["chi_A"]
    point["A_rho_over_chi_A"] = point["A_rho"] / chi if chi > 0 else np.nan
    point["A_rho_over_chi_A_err"] = block_error(
        run.measured["drho"][window], n_blocks, run.predicted["drho"][window],
        extra_divisor=run.chi_a[window],
    )

    # Density lifetime in eddy times: variance <drho^2> over its production 2 F_rho V_rho_x.
    variance = run.measured["drho"] ** 2
    production = 2.0 * f_rho * run.v_rho_x
    eddy_time = safe_divide(run.l_perp, run.z_plus)
    point["T_rho"] = point["T_rho_err"] = np.nan
    if mean(production) > 0.0:
        point["T_rho"] = mean(variance) / mean(production) / mean(eddy_time)
        point["T_rho_err"] = block_error(variance[window], n_blocks, production[window],
                                         extra_divisor=eddy_time[window])

    # The two Elsasser rms values alone omit the cross term in <u_x^2>.
    name = point["run"]
    if "u_x_rms" in run.columns:
        ux = run.columns["u_x_rms"]
        point["ux_source"] = "u_x_rms"
    elif np.all(run.z_minus[window] <= 1e-8 * run.z_plus_x[window]):
        ux = run.z_plus_x / 2
        point["ux_source"] = "z_plus_x/2"
    else:
        ux = np.full_like(run.times, np.nan)
        point["ux_source"] = "unavailable"
        print(f"{name}: cannot infer r_rho_u without u_x_rms or negligible z-.")
    correlation = safe_divide(run.v_rho_x, run.measured["drho"] * ux)
    point["r_rho_u"] = mean(correlation)
    point["r_rho_u_err"] = block_error(correlation[window], n_blocks)
    if f_rho == 0.0:
        print(f"{name}: F_rho = 0, so the density normalization is zero; no V_rho point.")
    elif np.isnan(point["V_rho_x"]):
        print(f"{name}: no V_rho_x (no column, and g = 0 so acr_g/g cannot stand in); rerun to save it.")
    elif not point["V_rho_x"] * f_rho > 0.0:
        print(f"{name}: the mean density flux is not down the gradient, so there is no lifetime (T_rho) point.")
    if f_psi == 0.0:
        print(f"{name}: F_psi = F_u + vS^2/vA^2 F_B = 0, so V_psi_x/(F_psi z+ l_perp) is undefined; "
              "no V_psi point.")
    elif np.isnan(point["V_psi_x"]):
        print(f"{name}: no V_psi_x (no column, and -acr_B/(vA^2 K_b0) cannot stand in); rerun to save it.")
    return point


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=DEFAULT_PANELS,
                        help="Panels in display order. Default: " + " ".join(DEFAULT_PANELS))
    parser.add_argument("--x", dest="x_key", choices=tuple(SCAN_LABELS), default="chi_A",
                        help="Horizontal axis: chi_A (default), a background gradient, a drive, f_B, ...")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run (default 0.4).")
    parser.add_argument("--blocks", type=int, default=5,
                        help="Blocks for the error bars on the window means; default 5 (0 for none).")
    parser.add_argument("--no-labels", "--no-point-labels", action="store_true", help="Do not label points with their run.")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path (the CSV goes next to it); default: flux_closure.png in the run "
                             "directory, or in the folder holding the runs.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    try:
        run_dirs = resolve_run_dirs(args.paths)
        points = [read_run(run_dir, tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction,
                           n_blocks=args.blocks, lperp_mode=args.lperp_mode, eta_mode=args.eta_mode) for run_dir in run_dirs]
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "flux_closure.png").expanduser().resolve()

    # Console table, and a warning when the runs are averaged over very different windows.
    print(f"{'run':<36} {'window':>12} {'K_rho0':>6} {'chi_A':>6} {'Vrho/norm':>17} "
          f"{'Vpsi/(F z+ l)':>19} {'estimate':>8} {'z+_x/z+':>7}")
    for pt in points:
        window = f"{pt['t_start']:.3g}-{pt['t_end']:.3g}"
        vrho = f"{pt['V_rho_normalized']:.3g}+-{pt['V_rho_normalized_err']:.2g}"
        vpsi = f"{pt['V_psi_over_F_z_l']:.3g}+-{pt['V_psi_over_F_z_l_err']:.2g}"
        print(f"{pt['run']:<36} {window:>12} {pt['K_rho0']:>6.3g} {pt['chi_A']:>6.3g} {vrho:>17} "
              f"{vpsi:>19} {pt['closure']:>8.3g} {pt['z_plus_x_over_z_plus']:>7.3g}")
    lengths = np.array([pt["t_end"] - pt["t_start"] for pt in points])
    starts = np.array([pt["t_start"] for pt in points])
    if len(points) > 1 and (lengths.max() > 2.0 * lengths.min() or starts.max() > 2.0 * starts.min()):
        print("Warning: the averaging windows differ a lot between runs; a short or early window "
              "(a run still in its transient) is not comparable. Consider a common --tmin/--tmax.")
    write_summary_csv(points, output.with_suffix(".csv"))

    point_labels = run_labels(run_dirs)
    x = np.array([pt[args.x_key] for pt in points])

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    isotropic = args.eta_mode == "isotropic"
    z_x_squared = r"(z^+_{\rm rms})^2/2" if isotropic else r"(z^+_{x,\rm rms})^2"
    panels = list(dict.fromkeys(args.panels))  # drop repeats, keep the order given
    cols = 2 if len(panels) == 4 else min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 4.8 * rows), squeeze=False)
    for unused in axes.flat[len(panels):]:
        fig.delaxes(unused)
    if args.x_key == "chi_A":
        xlabel = rf"$\chi_A = z^+_{{\rm rms}}\,{KPERP_LABELS[args.lperp_mode]}/(v_A\langle k_\parallel\rangle)$"
    else:
        xlabel = SCAN_LABELS[args.x_key]
        if not np.isfinite(x).all():
            print(f"{np.sum(~np.isfinite(x))} run(s) not drawn: {args.x_key} is undefined for them.")
    for ax, panel in zip(axes.flat, panels):
        # The column of the summary CSV each panel shows, its title and its y label.
        if panel == "V_rho":
            key, title = "V_rho_normalized", r"Density flux $V_{\rho,x}$"
            normalization = r"z^+_{\rm rms}/2" if isotropic else r"(z^+_{x,\rm rms})^2/z^+_{\rm rms}"
            ylabel = rf"$\langle V_{{\rho,x}}\rangle_t\,/\,\langle\ell_\perp F_\rho {normalization}\rangle_t$"
        elif panel == "V_psi":
            key, title = "V_psi_over_F_z_l", r"Magnetic flux $V_{\psi,x}$"
            ylabel = r"$V_{\psi,x}\,/\,[(F_u + v_S^2 F_B/v_A^2)\, z^+_{\rm rms}\,\ell_\perp]$"
        elif panel == "V_psi_normalized":
            key, title = panel, r"Magnetic flux $V_{\psi,x}$"
            normalization = r"z^+_{\rm rms}/2" if isotropic else r"(z^+_{x,\rm rms})^2/z^+_{\rm rms}"
            ylabel = rf"$\langle V_{{\psi,x}}\rangle_t\,/\,\langle\ell_\perp F_\psi {normalization}\rangle_t$"
        elif panel == "V_rho_A":
            key, title = panel, "Density flux with Alfvén time"
            ylabel = (rf"$\langle V_{{\rho,x}}\rangle_t / \langle F_\rho {z_x_squared}"
                      r"/(v_A\langle k_\parallel\rangle)\rangle_t$")
        elif panel == "A_rho":
            key, title = panel, "Normalized density amplitude"
            ylabel = (r"$\langle \mathrm{rms}(\delta\rho/\rho_0)\rangle_t / "
                      r"\langle |F_\rho|\ell_\perp z^+_{x,\rm rms}/z^+_{\rm rms}\rangle_t$")
        elif panel == "A_rho_over_chi_A":
            key, title = panel, r"Density amplitude divided by $\chi_A$"
            ylabel = r"$A_\rho / \langle\chi_A\rangle_t$"
        elif panel == "T_rho":
            key, title = panel, "Density lifetime in eddy times"
            ylabel = (r"$[\langle \mathrm{rms}(\delta\rho/\rho_0)^2\rangle_t / (2F_\rho\langle V_{\rho,x}\rangle_t)]"
                      r"\,/\,\langle\ell_\perp/z^+_{\rm rms}\rangle_t$")
        elif panel == "r_rho_u":
            key, title = panel, "Density–velocity correlation"
            ylabel = r"$\langle V_{\rho,x}/[\mathrm{rms}(\delta\rho/\rho_0)\,u_{x,\rm rms}]\rangle_t$"
        elif panel == "V_rho_over_eta":
            key, title = panel, r"Density flux over $\eta_{\rm turb}$"
            ylabel = r"$\langle V_{\rho,x}\rangle_t\,/\,\langle\eta_{\rm turb}\rangle_t$"
        elif panel == "V_psi_over_eta":
            key, title = panel, r"Magnetic flux over $\eta_{\rm turb}$"
            ylabel = r"$\langle V_{\psi,x}\rangle_t\,/\,\langle\eta_{\rm turb}\rangle_t$"
        else:
            key, title = "drho_rms", "Density fluctuation"
            ylabel = r"rms$(\delta\rho/\rho_0)$"
        values = np.array([pt[key] for pt in points])
        errors = np.array([pt[key + "_err"] for pt in points])
        shown = list(values)

        # Measured: filled circles, blue for the density panels and black for V_psi, as in
        # vis/plot_flux_time.py. Estimate: dashed line or hollow squares, same colour.
        color = COLORS["total"] if panel.startswith("V_psi") else COLORS["drho"]
        ax.errorbar(x, values, yerr=errors if np.isfinite(errors).any() else None, ls="none", marker="o",
                    color=color, capsize=3, label="measured")
        if panel in ("V_rho", "V_psi_normalized"):
            ax.axhline(0.5, color=color, ls="--", label="estimate: 1/2")
        if panel in ("A_rho", "T_rho"):
            ax.axhline(1, color=color, ls="--", label="estimate: 1")
        if panel == "V_psi":
            estimate = [pt["closure"] for pt in points]
            shown += estimate
            ax.plot(x, estimate, ls="none", marker="s", ms=8, mfc="none", mec=color,
                    label="estimate: 1/4" if isotropic else r"estimate $(z^+_x)^2/(2 (z^+_{\rm rms})^2)$")
            if not isotropic:
                ax.axhline(ISOTROPIC_CLOSURE, **REFERENCE_LINE, label="isotropic: 1/4")
        if panel in ("V_rho_over_eta", "V_psi_over_eta"):
            drive, symbol = ("F_rho", r"F_\rho") if panel == "V_rho_over_eta" else ("F_psi", r"F_\psi")
            ax.plot(x, [pt[drive] for pt in points], ls="none", marker="s", ms=8, mfc="none", mec=color,
                    label=f"estimate: ${symbol}$")
        if args.x_key == "chi_A":
            ax.axvline(1.0, **REFERENCE_LINE)  # the closure assumes chi_A >~ 1
        if not (args.no_labels or args.thesis):
            for x_value, y_value, label in zip(x, values, point_labels):
                if np.isfinite(y_value):
                    ax.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(4, 4),
                                fontsize="x-small", color="0.3")

        if args.x_key == "K_rho0" and np.all(x > 0):
            ax.set_xscale("log")
        else:
            set_scan_xscale(ax, args.x_key, x)
        # symlog only when something is negative; otherwise plain log is cleaner.
        finite = np.array([value for value in shown if np.isfinite(value)])
        if not finite.size:
            ax.text(0.5, 0.6, "No valid data", transform=ax.transAxes, ha="center")
        if panel == "r_rho_u":
            ax.axhline(0.0, **ZERO_LINE)
            ax.set_ylim(-1.05, 1.05)
        elif panel in ("V_rho_over_eta", "V_psi_over_eta"):
            ax.axhline(0.0, **ZERO_LINE)  # linear, so a reversal is a plain zero crossing
        elif np.any(finite <= 0.0):
            nonzero = np.abs(finite[finite != 0.0])
            ax.set_yscale("symlog", linthresh=10 ** np.floor(np.log10(nonzero.min())) if nonzero.size else 1e-3)
            ax.axhline(0.0, **ZERO_LINE)
        elif finite.size:
            ax.set_yscale("log")
        ax.grid(which="both")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend()

    fig.suptitle(
        f"Flux closure: window means, {describe_window(args.tmin, args.tmax, args.tail_fraction)}"
        f"  (${LPERP_LABELS[args.lperp_mode]}$,  ${ETA_LABELS[args.eta_mode]}$)"
    )
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
