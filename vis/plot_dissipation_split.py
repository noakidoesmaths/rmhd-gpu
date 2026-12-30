"""How much energy k_perp and k_par dissipation remove, against time.

Every field is damped by the same diagonal operator (in auto mode always; in
manual mode this script checks that every field has the same coefficients)

    D(k) = nu_perp k_perp^(2 n_perp) + nu_par k_par^(2 n_par),

so each Fourier mode loses energy at the rate 2 D(k) e(k), and the total
dissipation splits exactly into a k_perp part and a k_par part:

    eps_par  = 2 nu_par  sum_kz      k_par^(2 n_par)   E(k_par)
    eps_perp = 2 nu_perp sum_k_perp  k_perp^(2 n_perp) E(k_perp)

with E the total energy spectrum (the sum of the field spectra; z+ and z- are
left out because they repeat u_perp + b_perp). Each k_z of the rFFT is its own
parallel shell, so eps_par from `spectra_prl.csv` is exact. The perpendicular
shells of `spectra.csv` are 1 wide, and using the shell centre for k_perp
overestimates a steep k_perp^6 sum (by ~15% on a 32^3 grid). So the time
panels use

    eps_perp = eps - eps_par,   eps = -total_energy_rhs_dissipation

(scalar_diagnostics.csv, interpolated to the spectrum times), and only the
dissipation-spectrum panel uses the shell centres.

Panels:

    1. eps, eps_perp and eps_par against time
    2. the k_par share eps_par / eps against time
    3. the dissipation spectra 2 D_perp(k_perp) E(k_perp) and
       2 D_par(k_par) E(k_par), averaged over the time window, showing at
       which scales each part acts

`--nu-par X` also draws (dashed) the k_par dissipation a coefficient X would
give on the same spectra, e.g. to choose nu_par for a run that had none. It
is an estimate: a real run with X would have a different spectrum.

Reads scalar_diagnostics.csv, spectra.csv, spectra_prl.csv and
resolved_config.toml, and writes RUN_DIRECTORY/dissipation_split.png.

    python vis/plot_dissipation_split.py RUN_DIRECTORY
    python vis/plot_dissipation_split.py RUN_DIRECTORY --nu-par 1e-7 --tmin 100 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, LABELS, WINDOW_BAND, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import read_columns, read_resolved_config, read_spectra_csv, run_directory, time_window

ELSASSER = ("z_plus", "z_minus")  # repeat u_perp + b_perp, so left out of the total
FIELD_BLOCKS = ("psi", "omega", "du_par", "db_par", "drho")  # per-field [dissipation.*] blocks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--nu-par", type=float,
                        help="Also draw the k_par dissipation this nu_par would give on the same spectra (estimate).")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of the run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/dissipation_split.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "dissipation_split.png").expanduser().resolve()

    try:
        columns = read_columns(run_dir / "scalar_diagnostics.csv")
        perp = read_spectra_csv(run_dir / "spectra.csv")
        prl = read_spectra_csv(run_dir / "spectra_prl.csv", k_column="kprl")
    except ValueError as error:
        raise SystemExit(str(error)) from None

    # The dissipation operator, from the resolved configuration.
    config = read_resolved_config(run_dir)
    if not config:
        raise SystemExit(f"Missing {run_dir / 'resolved_config.toml'}; the dissipation coefficients are read from it.")
    dissipation = config["dissipation"]
    if dissipation.get("mode") == "auto":
        # One operator for every field; nu_perp changes in time and is saved in the CSV.
        nu_par, n_par, n_perp = float(dissipation["nu_par"]), int(dissipation["n_par"]), int(dissipation["n_perp"])
        nu_perp_csv = columns["auto_dissipation_nu_perp"]
    else:
        coefficients = {name: tuple(dissipation[name][key] for key in ("nu_perp", "nu_par", "n_perp", "n_par"))
                        for name in FIELD_BLOCKS if name in dissipation}
        if len(set(coefficients.values())) != 1:
            raise SystemExit(f"The fields have different dissipation coefficients {coefficients}; "
                             "the k_perp / k_par split needs one common operator.")
        nu_perp, nu_par, n_perp, n_par = next(iter(coefficients.values()))
        nu_perp_csv = np.full(columns["time"].size, float(nu_perp))

    # Total energy spectra, one row per saved time.
    fields = sorted(name for name in prl if name not in ELSASSER)
    times = np.array(sorted(set.intersection(*(set(perp[name]) for name in fields),
                                             *(set(prl[name]) for name in fields))))
    kperp = perp[fields[0]][times[0]][0]
    kprl = prl[fields[0]][times[0]][0]
    e_perp = np.array([sum(perp[name][time][1] for name in fields) for time in times])
    e_prl = np.array([sum(prl[name][time][1] for name in fields) for time in times])

    # The field spectra must add up to the saved total energy, or this is not the dissipated energy.
    energy_csv = np.interp(times, columns["time"], columns["total_energy"])
    mismatch = np.max(np.abs(e_prl.sum(axis=1) - energy_csv) / np.maximum(energy_csv, 1e-300))
    if mismatch > 1e-2:
        raise SystemExit(f"The spectra {fields} add up to a total energy {100 * mismatch:.1f}% away from "
                         "total_energy in scalar_diagnostics.csv; this equation set needs other weights.")

    # Dissipation rates at the spectrum times.
    eps = np.interp(times, columns["time"], -columns["total_energy_rhs_dissipation"])
    damping_par = 2.0 * nu_par * kprl ** (2 * n_par)
    eps_par = e_prl @ damping_par  # exact: each k_z is its own shell
    eps_perp = eps - eps_par
    share_par = np.divide(eps_par, eps, out=np.full_like(eps, np.nan), where=eps > 0.0)
    nu_perp = np.interp(times, columns["time"], nu_perp_csv)
    if args.nu_par is not None:
        eps_par_trial = e_prl @ (2.0 * args.nu_par * kprl ** (2 * n_par))
        share_trial = np.divide(eps_par_trial, eps_perp + eps_par_trial, out=np.full_like(eps, np.nan),
                                where=eps > 0.0)  # NaN at t = 0, where nothing is dissipated yet

    # Window averages of the rates and the dissipation spectra.
    try:
        window = time_window(times, tmin=args.tmin, tmax=args.tmax)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    t_start, t_end = times[window][0], times[window][-1]
    spectrum_perp = np.mean(2.0 * nu_perp[window, None] * kperp ** (2 * n_perp) * e_perp[window], axis=0)
    spectrum_par = np.mean(damping_par * e_prl[window], axis=0)
    binned_ratio = spectrum_perp.sum() / np.mean(eps_perp[window]) if np.mean(eps_perp[window]) > 0 else np.nan

    kz_max = float(np.max(kprl[e_prl.max(axis=0) > 1e-14 * e_prl.max()]))
    kperp_max = float(np.max(kperp[e_perp.max(axis=0) > 1e-14 * e_perp.max()]))
    print(f"Window t = {t_start:.4g}..{t_end:.4g}: eps = {np.mean(eps[window]):.4g}, "
          f"eps_perp = {np.mean(eps_perp[window]):.4g}, eps_par = {np.mean(eps_par[window]):.4g} "
          f"({100 * np.mean(eps_par[window]) / np.mean(eps[window]):.3g}% of eps).")
    print(f"Damping rates at the largest occupied k: nu_par k_par^{2 * n_par} = {nu_par * kz_max ** (2 * n_par):.3g} "
          f"(nu_par = {nu_par:.3g}, k_par = {kz_max:g}); nu_perp k_perp^{2 * n_perp} = "
          f"{np.mean(nu_perp[window]) * kperp_max ** (2 * n_perp):.3g} (mean nu_perp = {np.mean(nu_perp[window]):.3g}, "
          f"k_perp shell centre = {kperp_max:g}).")
    print(f"Shell-centre k_perp sum / exact eps_perp = {binned_ratio:.3f} (the k_perp dissipation spectrum is this much high).")
    if args.nu_par is not None:
        print(f"Estimate with nu_par = {args.nu_par:.3g}: eps_par = {np.mean(eps_par_trial[window]):.4g} "
              f"({100 * np.mean(eps_par_trial[window]) / np.mean((eps_perp + eps_par_trial)[window]):.3g}% of the total).")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_rate, ax_share, ax_spectrum) = plt.subplots(1, 3, figsize=(17, 5))

    # Panel 1: the two parts of the dissipation against time.
    ax_rate.plot(columns["time"], -columns["total_energy_rhs_dissipation"], color=COLORS["total"], lw=1.0,
                 label=r"total $\varepsilon$")
    ax_rate.plot(times, eps_perp, "o-", ms=3, color=COLORS["dissipation_perp"], label=LABELS["dissipation_perp"])
    ax_rate.plot(times, eps_par, "o-", ms=3, color=COLORS["dissipation_par"],
                 label=LABELS["dissipation_par"] + rf", $\nu_\parallel$ = {nu_par:.3g}")
    if args.nu_par is not None:
        ax_rate.plot(times, eps_par_trial, "--", color=COLORS["dissipation_par"],
                     label=rf"estimate with $\nu_\parallel$ = {args.nu_par:.3g}")
    ax_rate.set(xlabel="time", ylabel="dissipation rate", title="dissipation rate")
    ax_rate.legend()

    # Panel 2: the k_par share.
    ax_share.plot(times, share_par, "o-", ms=3, color=COLORS["dissipation_par"],
                  label=rf"$\nu_\parallel$ = {nu_par:.3g}: mean {100 * np.nanmean(share_par[window]):.3g}%")
    if args.nu_par is not None:
        ax_share.plot(times, share_trial, "--", color=COLORS["dissipation_par"],
                      label=rf"estimate, $\nu_\parallel$ = {args.nu_par:.3g}: mean "
                            rf"{100 * np.nanmean(share_trial[window]):.3g}%")
    ax_share.axvspan(t_start, t_end, **WINDOW_BAND, label="averaging window")
    shares = np.concatenate([share_par] + ([share_trial] if args.nu_par is not None else []))
    if np.any(shares > 0.0):  # the share is usually orders of magnitude below 1
        ax_share.set_yscale("log")
    ax_share.set(xlabel="time", ylabel=r"$\varepsilon_\parallel / \varepsilon$", title=r"$k_\parallel$ share of the dissipation")
    ax_share.legend()

    # Panel 3: where in k each part dissipates.
    shown = (kperp > 0.0) & (spectrum_perp > 0.0)
    ax_spectrum.loglog(kperp[shown], spectrum_perp[shown], "o-", ms=3, color=COLORS["dissipation_perp"],
                       label=r"$2\nu_\perp k_\perp^{2n_\perp} E(k_\perp)$ (shell centres)")
    shown = (kprl > 0.0) & (spectrum_par > 0.0)
    if np.any(shown):
        ax_spectrum.loglog(kprl[shown], spectrum_par[shown], "o-", ms=3, color=COLORS["dissipation_par"],
                           label=r"$2\nu_\parallel k_\parallel^{2n_\parallel} E(k_\parallel)$")
    if args.nu_par is not None:
        trial = np.mean(2.0 * args.nu_par * kprl ** (2 * n_par) * e_prl[window], axis=0)
        shown = (kprl > 0.0) & (trial > 0.0)
        ax_spectrum.loglog(kprl[shown], trial[shown], "--", color=COLORS["dissipation_par"],
                           label=rf"estimate, $\nu_\parallel$ = {args.nu_par:.3g}")
    ax_spectrum.set(xlabel=r"$k_\perp$ or $k_\parallel$", ylabel="dissipation per shell",
                    title=f"dissipation spectra, t = {t_start:.3g}..{t_end:.3g}")
    ax_spectrum.legend()

    fig.suptitle(f"{run_name(run_dir)}: $k_\\perp$ against $k_\\parallel$ dissipation")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
