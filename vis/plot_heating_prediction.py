"""Test one heating channel in three steps, each replacing one more measured quantity by its closure estimate.

One figure per --channel, one point per run, window means (Squire et al., arXiv:2607.08036; code units, rho = 1).
The vertical axis is the measured rate and is the same in the three panels.

    CCR, measured: D+ = -w_plus_rhs_dissipation, the dissipation rate of W+
      (a) W+ z-_rms / l_perp                    z-.grad z+ ~ (z-/l_perp) z+                  Eq. (74)
      (b) z+ |g drho_rms| / 4                   and z- ~ (l_perp/z+) |g drho|                Eq. (73)
      (c) (z+ l_perp / 2) |g F_rho / 2|         and drho ~ |F_rho| l_perp                    Eq. (75)

    DCF, measured: q_dcf = -(d_t W+)|_buoyancy = -(g/2) <drho z+_x>
      (a) -g V_rho_x                            u_x ~ z+_x/2: the z- part of the flux is neglected
      (b) -g sign(F_rho) drho_rms z+/(2 sqrt2)  and drho perfectly correlated with an isotropic z+_x
      (c) -(z+ l_perp / 2) g F_rho / 2          and drho_rms ~ |F_rho| l_perp/sqrt2          Eq. (69)

    ACR, measured: g (V_rho_x - V_psi_x)                                                     Eq. (78)
      (a) g (<drho z+_x>/2 - V_psi_x)           u_x ~ z+_x/2 in V_rho_x (V_psi_x stays exact, because
                                                its z+ part is not saved)
      (b) the same fluxes from the measured rms drho, db_par and du_par, each perfectly correlated
          with an isotropic z+_x and with the sign of its drive F
      (c) g eta_turb (F_rho - F_psi), eta_turb = z+ l_perp / 4                               Eqs. (80), (85)

(b) and (c) use the paper's isotropic z+_x = z+/sqrt2, not the measured z+_x of plot_heating_closure.py.
From (b) to (c) only the amplitudes change. In DCF and ACR the ratio measured/(b) is a correlation
coefficient (times the anisotropy of z+); for ACR this holds as far as one flux dominates.

D+ is the CCR heating only in a steady state in which z- is produced by z+: runs that force z- are
named on the console. DCF and ACR can have either sign. Sizes are drawn, on logarithmic axes; a
run whose measured and predicted signs differ is hollow and is left out of the fit and the ratio.
The signs are in the CSV.

The dotted line is y = x. The closure's coefficients are of order one, so a constant offset from it
is agreement; a slope different from 1 is not. Dashed: least-squares fit |measured| = C |predicted|^p
in logarithms (at least 4 runs over a factor of 3); the error of p is the scatter about the line. The
legend also gives the geometric mean of measured/predicted and its spread, as a factor. A run whose
prediction is zero (g = 0, or F_rho = F_psi for ACR) is not drawn in that panel.

Marker shape is the sign of K_rho0 (up: positive, down: negative) and colour is chi_A. The means go to
<channel>_prediction.csv and the fits to <channel>_prediction_fits.csv.

    python vis/plot_heating_prediction.py RUN_1 RUN_2 RUN_3 --channel DCF --show
    python vis/plot_heating_prediction.py "examples/outputs_aoraki_g01/pem_*" --channel ACR --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from matplotlib.colors import LogNorm

from vis._matplotlib import REFERENCE_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.plot_heating_closure import fit_power_law
from vis.run_quantities import (
    add_lperp_arg, block_error, budget_rows, ccr_heating_estimate, column, dcf_heating_estimate, default_output_dir,
    describe_window, interval_mean, load_run, resolve_run_dirs, run_window, turbulent_diffusivity, write_summary_csv,
)

# For each channel: label of the measured rate, then (CSV column, title, axis label) of each panel.
CHANNELS = {
    "CCR": (r"measured $W^+$ dissipation rate", (
        ("Q_z_minus", r"(a) measured $z^-$", r"$\frac{1}{4}\rho\,(z^+)^2\, z^-_{\rm rms}/\ell_\perp$"),
        ("Q_drho", r"(b) $z^-$ estimated from measured $\delta\rho$",
         r"$\frac{W^+}{\ell_\perp}\,\frac{\ell_\perp}{z^+}\,|g\,\delta\rho_{\rm rms}/\rho|$"),
        ("Q_gradient", r"(c) $z^-$ and $\delta\rho$ estimated from the gradient",
         r"$\frac{1}{2}\rho\, z^+\ell_\perp\,|\frac{1}{2} g\mathcal{F}_\rho|$"))),
    "DCF": (r"measured $|Q_{\rm DCF}| = \frac{1}{2}|g\langle\delta\rho\, z^+_x\rangle|$", (
        ("Q_flux", r"(a) measured flux, $u_x \simeq z^+_x/2$", r"$\rho\,|g\,V_{\rho,x}|$"),
        ("Q_amplitude", r"(b) measured $\delta\rho_{\rm rms}$, perfect correlation",
         r"$\frac{1}{2}\rho\,\frac{z^+}{\sqrt{2}}\,|g\,\delta\rho_{\rm rms}/\rho|$"),
        ("Q_gradient", r"(c) $\delta\rho$ estimated from the gradient",
         r"$\frac{1}{2}\rho\, z^+\ell_\perp\,|\frac{1}{2} g\mathcal{F}_\rho|$"))),
    "ACR": (r"measured $|Q_{\rm ACR}| = \rho\,|g\,(V_{\rho,x} - V_{\psi,x})|$", (
        ("Q_flux", r"(a) measured fluxes, $u_x \simeq z^+_x/2$ in $V_\rho$",
         r"$\rho\,|g\,(\frac{1}{2}\langle\delta\rho\, z^+_x\rangle/\rho - V_{\psi,x})|$"),
        ("Q_amplitude", r"(b) measured rms amplitudes, perfect correlation",
         r"$\rho\,|g\,(V_{\rho,x} - V_{\psi,x})|$ from $\delta\rho,\ \delta B_\parallel,\ \delta u_\parallel$ rms"),
        ("Q_gradient", r"(c) amplitudes estimated from the gradients",
         r"$\frac{1}{4}\rho\, z^+\ell_\perp\,|g\,(\mathcal{F}_\rho - \mathcal{F}_\psi)|$"))),
}


def channel_series(run, channel):
    """The measured rate of one channel and its three predictions (a), (b), (c), at every saved time."""
    p, g, f_rho = run.p, run.p.g, run.drives["drho"]
    if channel == "CCR":
        z_minus_from_drho = run.z_ratio_predicted * run.z_plus  # Eq. (73) with the measured drho
        return run.q_ccr, (
            run.q_ccr_from_z_minus,
            run.columns["w_plus"] * z_minus_from_drho / run.l_perp,
            ccr_heating_estimate(g, f_rho, run.z_plus, run.l_perp),  # z+_rms in place of z+_x: the paper's form
        )
    eta_turb = turbulent_diffusivity(run.z_plus, None, run.l_perp, mode="isotropic")  # z+ l_perp / 4
    u_x = run.z_plus / (2.0 * np.sqrt(2.0))  # rms of z+_x/2 for isotropic z+, Eq. (48)
    v_rho_amplitude = np.sign(f_rho) * column(run.columns, "drho_rms") * u_x
    if channel == "DCF":
        return run.q_dcf, (-g * run.v_rho_x, -g * v_rho_amplitude, dcf_heating_estimate(g, f_rho, eta_turb))
    # V_psi_x = <db_par u_x> - <du_par b_x>/vA, where z+ has b_x = -u_x.
    v_psi_amplitude = u_x * (np.sign(run.drives["db_par"]) * column(run.columns, "db_par_rms")
                             + np.sign(run.drives["du_par"]) * column(run.columns, "du_par_rms") / p.vA)
    return run.q_acr, (
        -run.q_dcf - g * run.v_psi_x,  # -q_dcf = g <drho z+_x>/2
        g * (v_rho_amplitude - v_psi_amplitude),
        g * eta_turb * (f_rho - run.f_psi),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--channel", choices=tuple(CHANNELS), default="CCR", help="Heating channel (default CCR).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for error bars; default 5 (0 for none).")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Image path (CSVs go next to it); default: <channel>_prediction.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)
    ylabel, panels = CHANNELS[args.channel]

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            run = load_run(run_dir, fields=(), lperp_mode=args.lperp_mode)
            window = run_window(run, tmin=args.tmin, tmax=args.tmax)
            measured, predictions = channel_series(run, args.channel)
            row = {"run": run_name(run_dir), "g": float(run.p.g), "K_p0": float(run.p.K_p0),
                   "K_rho0": float(run.p.K_rho0)}
            for name, series in (("chi_A", run.chi_a), ("z_plus", run.z_plus), ("z_minus", run.z_minus),
                                 ("l_perp", run.l_perp), ("drho_rms", column(run.columns, "drho_rms"))):
                row[name] = float(np.mean(series[window]))
            if args.channel == "CCR":  # a budget column: averaged over each output interval, so weighted by it
                budget = budget_rows(run.times, tmin=args.tmin, tmax=args.tmax)
                row["measured"] = interval_mean(measured, run.times, budget)
                row["measured_err"] = block_error(measured[budget], args.blocks,
                                                  weights=run.times[budget] - run.times[budget - 1])
                if np.any(np.nan_to_num(column(run.columns, "w_minus_rhs_forcing")[budget]) != 0.0):
                    print(f"{run_name(run_dir)}: z- is forced, so it is not only the z- produced by z+.")
            else:
                row["measured"] = float(np.mean(measured[window]))
                row["measured_err"] = block_error(measured[window], args.blocks)
            for (name, _, _), series in zip(panels, predictions):
                row[name] = float(np.mean(series[window]))
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None

    measured, error, k_rho0, chi_a = (np.array([row[name] for row in rows])
                                      for name in ("measured", "measured_err", "K_rho0", "chi_A"))
    predicted = {name: np.array([row[name] for row in rows]) for name, _, _ in panels}
    # Zero up to round-off: a cancelled drive leaves ~1e-17 of the individual terms. NaN is not drawn either.
    drawn = {name: (np.abs(measured) > 0.0) & (np.abs(x) > 1e-10 * np.abs(measured)) for name, x in predicted.items()}
    if not any(use.any() for use in drawn.values()):
        raise SystemExit(f"No run has both a measured Q_{args.channel} and a prediction; nothing to plot.")
    default_name = f"{args.channel.lower()}_prediction.png"
    output = (args.output or default_output_dir(run_dirs) / default_name).expanduser().resolve()
    write_summary_csv(rows, output.with_suffix(".csv"))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.0), sharex=True, sharey=True)
    norm_values = chi_a[np.isfinite(chi_a) & (chi_a > 0.0)]
    chi_low, chi_high = (norm_values.min(), norm_values.max()) if norm_values.size else (1.0, 1.0)
    norm = LogNorm(chi_low, chi_high if chi_high > chi_low else 1.01 * chi_low)
    colour = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    sizes = np.abs(np.concatenate([v[use] for name, use in drawn.items() for v in (predicted[name], measured)]))
    line = np.array([0.6 * sizes.min(), 1.6 * sizes.max()])
    fits = []
    for ax, (name, title, xlabel) in zip(axes, panels):
        use, x, y = drawn[name], np.abs(predicted[name]), np.abs(measured)
        agree = use & (predicted[name] * measured > 0.0)
        wrong = use & ~agree
        ax.set(xscale="log", yscale="log", xlim=line, ylim=line, title=title, xlabel=xlabel)
        ax.plot(line, line, **{**REFERENCE_LINE, "color": "black"}, label="$y = x$")
        bars = use & np.isfinite(error)
        if bars.any():
            ax.errorbar(x[bars], y[bars], yerr=error[bars], ls="none", ecolor="0.5", capsize=2, lw=1.0)
        for side, marker, label in ((k_rho0 > 0.0, "^", r"$K_{\rho 0} > 0$"), (k_rho0 < 0.0, "v", r"$K_{\rho 0} < 0$"),
                                    (k_rho0 == 0.0, "o", r"$K_{\rho 0} = 0$")):
            if (agree & side).any():
                ax.scatter(x[agree & side], y[agree & side], c=chi_a[agree & side], norm=norm, marker=marker,
                           s=60, edgecolors="black", linewidths=0.6, zorder=3, label=label)
            if (wrong & side).any():
                ax.scatter(x[wrong & side], y[wrong & side], facecolors="white", marker=marker, s=60, zorder=3,
                           edgecolors=colour.to_rgba(chi_a[wrong & side]), linewidths=1.6)
        if wrong.any():
            ax.plot([], [], ls="none", label=f"hollow: {wrong.sum()} run(s) with the wrong sign, not fitted")
            print(f"{name}: wrong sign for {', '.join(row['run'] for row, w in zip(rows, wrong) if w)}")
        if not use.all():
            ax.plot([], [], ls="none", label=f"{np.sum(~use)} run(s) not drawn: zero or missing")
            print(f"{name}: zero or missing for {', '.join(row['run'] for row, u in zip(rows, use) if not u)}")
        if agree.any():
            log_ratio = np.log(y[agree] / x[agree])
            ratio = float(np.exp(log_ratio.mean()))
            spread = float(np.exp(log_ratio.std(ddof=1))) if agree.sum() > 1 else np.nan
            fit = fit_power_law(x[agree], y[agree])
            p, p_err, c = fit if fit is not None else (np.nan,) * 3
            if fit is not None:
                fit_x = np.geomspace(x[agree].min(), x[agree].max(), 50)
                ax.plot(fit_x, c * fit_x**p, color="tab:red", ls="--",
                        label=rf"fit: $C={c:.2g}$, $p={p:.2f}\pm{p_err:.2f}$")
            ax.plot([], [], ls="none", label=rf"measured/predicted: {ratio:.2g} $\times\!/\!\div$ {spread:.2f}")
            print(f"{name}: measured/predicted = {ratio:.3g} (spread: factor {spread:.3g}), "
                  f"p = {p:.3f} +- {p_err:.3f}, C = {c:.3g}, {agree.sum()} runs")
            fits.append({"prediction": name, "runs": int(agree.sum()), "wrong_sign": int(wrong.sum()), "ratio": ratio,
                         "spread_factor": spread, "p": p, "p_err": p_err, "C": c})
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)  # below the axes: points can lie anywhere
    axes[0].set_ylabel(ylabel)
    if fits:
        write_summary_csv(fits, output.with_name(output.stem + "_fits.csv"))
    fig.colorbar(colour, ax=axes, shrink=0.8, pad=0.01).set_label(r"$\chi_A$ (of $z^+$)")
    fig.suptitle(rf"$Q_{{\rm {args.channel}}}$ against its closure, fewer measured inputs left to right: "
                 + describe_window(args.tmin, args.tmax))
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
