"""The two measured heating channels of z+ against their closure estimates, over time.

z+ = delta u_perp - delta B_perp/sqrt(4 pi rho) is the forced (or launched)
wave. In the inhomogeneous RMHD sets it loses energy in two ways, so in a
steady state the forcing input is DCF + CCR (Squire et al., arXiv:2607.08036):

  DCF, left panel:  buoyancy acting on the slaved density drains z+.
      measured:  q_dcf = -(d_t W+)|_buoyancy
      estimate:  -g F_rho eta_turb,   eta_turb = l_perp z+_x^2 / (2 z+_rms)     (Eq. 69)
  CCR, right panel: the z- made by the compressive fields shears z+.
      measured:  D+ = -w_plus_rhs_dissipation
      estimate:  |g F_rho| l_perp z+_x / 4                                      (Eq. 75)

z+_x = rms(z+_x) is the part of z+ along the background gradient. Every
quantity comes from vis/run_quantities.py, which explains the estimates.
--eta-turb isotropic uses the paper's eta_turb = z+_rms l_perp / 4 in Eq. (69);
Eq. (75) does not contain eta_turb and is unchanged.
Measured curves are solid and estimates dashed, DCF in the buoyancy colour and
CCR in the dissipation colour. The shaded band is the averaging window: the
last --tail-fraction of the run (0.4 by default), or [--tmin, --tmax].

The console summary gives the window means (D+ weighted by the output
intervals it is averaged over), their ratio (measured/estimate, a
fitted prefactor rather than a pass/fail test), each channel's share of the
measured z+ loss, and W+ z-_rms / l_perp, the CCR rate with the measured z-
instead of the slaved one.

D+ is only the CCR heating in a steady state with z+-only forcing and
dissipation well below the outer scale. The script warns when z- is forced
too, or when more than 10% of D+ is in the forced shell or below (from
spectra.csv and resolved_config.toml, when both exist).

Reads scalar_diagnostics.csv and input_copy.input (and, for the check,
spectra.csv and resolved_config.toml).

    python vis/plot_zplus_heating.py RUN_DIRECTORY
    python vis/plot_zplus_heating.py RUN_DIRECTORY --tmin 100 --show
"""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, WINDOW_BAND, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    LPERP_LABELS, LPERP_PLAIN_LABELS, add_eta_arg, add_lperp_arg, budget_rows, interval_mean, load_run,
    read_resolved_config, run_directory, time_window,
)

# Above this share of D+ in the forced shell or below, D+ is not mostly cascade.
FORCED_SHELL_WARNING = 0.1


# ---------------------------------------------------------------------------
# When the measured CCR is not CCR: z- forced, or D+ in the forced shell
# ---------------------------------------------------------------------------

def forced_shell(config):
    """The controlled-shell forcing table, or None if the run is not forced that way."""
    forcing = config.get("forcing", {})
    if not forcing.get("use_forcing", False) or forcing.get("type") != "controlled_shell":
        return None
    return forcing.get("controlled_shell")


def hyperviscosity_order(config):
    """n_perp of the z+ damping, or None unless psi and omega share one k_perp-only hyperviscosity.

    Auto mode applies one common nu_perp k_perp^(2 n_perp) to every field.
    Manual mode sets each field separately, so psi and omega must match.
    """
    dissipation = config.get("dissipation", {})
    if dissipation.get("mode") == "auto":
        return None if dissipation.get("nu_par", 0.0) else dissipation.get("n_perp")
    psi, omega = dissipation.get("psi"), dissipation.get("omega")
    if psi is None or omega is None or psi.get("nu_par") or omega.get("nu_par"):
        return None
    if (psi.get("nu_perp"), psi.get("n_perp")) != (omega.get("nu_perp"), omega.get("n_perp")):
        return None
    return psi.get("n_perp")


def mean_spectrum(run_dir, quantity, t_start, t_end):
    """Mean shell spectrum of one quantity in spectra.csv over t_start <= time <= t_end, or None."""
    path = Path(run_dir) / "spectra.csv"
    if not path.is_file():
        return None
    sums, counts = {}, {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["quantity"] != quantity or not t_start <= float(row["time"]) <= t_end:
                continue
            k = float(row["kperp"])
            sums[k] = sums.get(k, 0.0) + float(row["value"])
            counts[k] = counts.get(k, 0) + 1
    if not sums:
        return None
    k = np.array(sorted(sums))
    return k, np.array([sums[key] / counts[key] for key in k])


def forced_shell_dissipation_share(run_dir, config, t_start, t_end):
    """Return (share of D+ in shells centred below the top of the forced shell, None), or (None, why not).

    Each shell loses 2 nu k^(2n) E+(k). nu is common to all shells, so it
    cancels in the share. Shell centres stand in for each mode's k_perp.
    """
    shell = forced_shell(config)
    if shell is None or shell.get("k_sigma_max") is None:
        return None, "the run has no controlled-shell forcing"
    order = hyperviscosity_order(config)
    if order is None:
        return None, "it needs one k_perp-only hyperviscosity on psi and omega"
    spectrum = mean_spectrum(run_dir, "z_plus", t_start, t_end)
    if spectrum is None:
        return None, "spectra.csv has no z_plus spectra in the window"
    k, energy = spectrum
    damping = k ** (2 * order) * energy
    if not damping.sum() > 0.0:
        return None, "the z+ spectrum is empty"
    return float(damping[k < shell["k_sigma_max"]].sum() / damping.sum()), None


def check_ccr_reading(run_dir, config, t_start, t_end):
    """Print whether D+ can be read as the CCR heating of this run."""
    shell = forced_shell(config)
    if shell is not None and "minus" in shell.get("branches", []):
        print("  Warning: z- is forced too, so part of D+ is a cascade that is not CCR.")
    share, reason = forced_shell_dissipation_share(run_dir, config, t_start, t_end)
    if share is None:
        print(f"  Forced-shell check skipped: {reason}.")
        return
    print(f"  D+ in the forced shell and below: {100 * share:.1f}%")
    if share > FORCED_SHELL_WARNING:
        print("  Warning: hyperviscosity damps the forced modes directly, so D+ overstates the CCR cascade.")


# ---------------------------------------------------------------------------
# The plot
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of the run (default 0.4).")
    add_lperp_arg(parser)
    add_eta_arg(parser)
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/zplus_heating.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "zplus_heating.png").expanduser().resolve()
    try:
        run = load_run(run_dir, fields=(), lperp_mode=args.lperp_mode, eta_mode=args.eta_mode)
        window = time_window(run.times, tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    needed = ("w_plus", "k_perp_plus", "w_plus_align") if args.lperp_mode == "mean" else ("w_plus", "w_plus_align")
    missing = [name for name in needed if name not in run.columns]
    if missing:
        raise SystemExit(f"Scalar diagnostics are missing {missing}, so there are no estimates.")
    t_start, t_end = run.times[window][0], run.times[window][-1]

    dcf_formula = (r"z^+_{\rm rms}\ell_\perp/4" if args.eta_mode == "isotropic"
                   else r"\ell_\perp (z^+_x)^2/(2z^+_{\rm rms})")
    # Window means over the samples where measured and estimate are both finite. q_dcf
    # is saved at each output time, so it gets a plain mean; D+ is a budget term
    # averaged over each output interval, so it is weighted by the intervals.
    dcf_rows = np.flatnonzero(window & np.isfinite(run.q_dcf) & np.isfinite(run.q_dcf_predicted))
    ccr_finite = np.isfinite(run.q_ccr) & np.isfinite(run.q_ccr_predicted)
    ccr_rows = np.flatnonzero(window & ccr_finite)
    ccr_intervals = budget_rows(run.times, tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction)
    ccr_intervals = ccr_intervals[ccr_finite[ccr_intervals]]
    dcf_measured = float(run.q_dcf[dcf_rows].mean()) if dcf_rows.size else np.nan
    dcf_estimate = float(run.q_dcf_predicted[dcf_rows].mean()) if dcf_rows.size else np.nan
    ccr_measured = interval_mean(run.q_ccr, run.times, ccr_intervals) if ccr_intervals.size else np.nan
    ccr_estimate = float(run.q_ccr_predicted[ccr_rows].mean()) if ccr_rows.size else np.nan

    # Measured over estimate, and each channel's share of the measured z+ loss DCF + D+.
    dcf_ratio = dcf_measured / dcf_estimate if dcf_estimate != 0.0 else np.nan
    ccr_ratio = ccr_measured / ccr_estimate if ccr_estimate != 0.0 else np.nan
    total_loss = dcf_measured + ccr_measured
    shares_text = ""
    if total_loss > 0.0:
        shares_text = f"DCF {100 * dcf_measured / total_loss:.0f}%, CCR {100 * ccr_measured / total_loss:.0f}%"

    print(f"{run_name(run_dir)}: window t = {t_start:g} to {t_end:g} (l_perp = {LPERP_PLAIN_LABELS[args.lperp_mode]})")
    print(f"  DCF  measured {dcf_measured:.4g}  estimate {dcf_estimate:.4g}  ratio {dcf_ratio:.3g}")
    print(f"  CCR  measured {ccr_measured:.4g}  estimate {ccr_estimate:.4g}  ratio {ccr_ratio:.3g}")
    if shares_text:
        print(f"  share of the measured z+ loss: {shares_text}")
    from_z_minus = run.q_ccr_from_z_minus[window]
    if np.isfinite(from_z_minus).any():
        print(f"  CCR with the measured z- instead, W+ z-_rms / l_perp: {np.nanmean(from_z_minus):.4g}")
    check_ccr_reading(run_dir, read_resolved_config(run_dir), t_start, t_end)

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    for ax, name, measured, estimate, ratio, color, measured_label, estimate_label in (
        (axes[0], "DCF", run.q_dcf, run.q_dcf_predicted, dcf_ratio, COLORS["buoyancy"],
         r"measured $q_{\rm dcf}$", rf"Eq. (69): $-gF_\rho\,{dcf_formula}$"),
        (axes[1], "CCR", run.q_ccr, run.q_ccr_predicted, ccr_ratio, COLORS["dissipation"],
         r"measured $D^+$", r"Eq. (75): $|gF_\rho|\,\ell_\perp z^+_x/4$"),
    ):
        ax.plot(run.times, measured, color=color, label=measured_label)
        ax.plot(run.times, estimate, color=color, ls="--", label=estimate_label)
        ax.axvspan(t_start, t_end, **WINDOW_BAND)
        ax.axhline(0.0, **ZERO_LINE)
        title = f"{name} heating of $z^+$"
        if np.isfinite(ratio):
            title += f": measured/estimate = {ratio:.3g}"
        ax.set(xlabel="time", ylabel="heating rate", title=title)
        ax.legend()

    suptitle = (
        f"{run_name(run_dir)}: heating of $z^+$, window t = {t_start:.4g} to {t_end:.4g}"
        f"  (${LPERP_LABELS[args.lperp_mode]}$)"
    )
    if shares_text:
        suptitle += f"\nshare of the measured $z^+$ loss: {shares_text}"
    fig.suptitle(suptitle)
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
