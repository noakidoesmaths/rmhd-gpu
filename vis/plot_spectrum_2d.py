"""The two-dimensional energy spectrum E(k_perp, k_par), averaged over a time window.

Two panels, for one energy partition (z_plus by default), both over k_par > 0
(the k_par = 0 plane is left out; it cannot go on a log axis):

    1. log10 E(k_perp, k_par): where the energy is. Each cell is the energy in
       one (k_perp shell, k_par) cell, so the colour is dominated by the large,
       energetic scales and the small scales fade out.
    2. The fraction E(k_perp, k_par) / E(k_perp), with E(k_perp) = sum_k_par
       E(k_perp, k_par): each k_perp column divided by its own total, so every
       column sums to 1. It is a fraction per k_par cell, not a density (it is
       not divided by the k_par spacing 2 pi / Lz). This
       removes the drop of energy with k_perp and shows, at every scale, which
       k_par that scale's energy sits at. Strong RMHD turbulence fills a cone
       that widens with k_perp along the critical-balance curve
       k_par ~ k_perp^(2/3); weak turbulence stays in the forced k_par rows at
       every k_perp; an isotropic cascade would follow k_par ~ k_perp. The line is
       the energy-weighted rms  k_par(k_perp) = sqrt(sum_k_par k_par^2 E / sum_k_par E)
       over k_par > 0, i.e. the rms k_par with the fractions as weights, with a
       k_perp^(2/3) guide through its first point (a slope reference only).

Reads `spectra_2d.csv`, written every `t_out_spec2d` (see
`rmhdgpu/diagnostics/spectra_2d.py`). k_par is kz, the wavenumber along the
mean field, not the local one.

    python vis/plot_spectrum_2d.py RUN_DIRECTORY
    python vis/plot_spectrum_2d.py RUN_DIRECTORY --quantity drho --tmin 50 --tmax 100 --show
"""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import run_directory


def time_averaged_spectrum_2d(csv_path, quantity, tmin=-np.inf, tmax=np.inf):
    """Mean of E(k_perp, k_par) over the outputs with tmin <= time <= tmax.

    Returns (kperp, kprl, spectrum, times), spectrum of shape (kperp.size, kprl.size).
    """
    by_time = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["quantity"] != quantity:
                continue
            time = float(row["time"])
            if tmin <= time <= tmax:
                by_time.setdefault(time, []).append((float(row["kperp"]), float(row["kprl"]), float(row["value"])))
    if not by_time:
        raise SystemExit(f"{csv_path} has no '{quantity}' rows with {tmin} <= time <= {tmax}.")

    times = np.array(sorted(by_time))
    cells = np.array(by_time[times[0]])
    kperp, kprl = np.unique(cells[:, 0]), np.unique(cells[:, 1])
    spectrum = np.zeros((kperp.size, kprl.size))
    for time in times:
        cells = np.array(by_time[time])
        spectrum[np.searchsorted(kperp, cells[:, 0]), np.searchsorted(kprl, cells[:, 1])] += cells[:, 2]
    return kperp, kprl, spectrum / times.size, times


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--quantity", default="z_plus",
                        help="Energy partition to plot (default z_plus; 'total' exists for every equation set).")
    parser.add_argument("--tmin", type=float, default=-np.inf, help="Start of the averaging window (default: all saved times).")
    parser.add_argument("--tmax", type=float, default=np.inf, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--decades", type=float, default=6.0, help="Colour range of panel 1 below its maximum (default 6).")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/spectrum_2d_<quantity>.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    csv_path = run_dir / "spectra_2d.csv"
    if not csv_path.is_file():
        raise SystemExit(f"{csv_path} not found; it is written every t_out_spec2d when that is > 0.")
    output = (args.output or run_dir / f"spectrum_2d_{args.quantity}.png").expanduser().resolve()

    kperp, kprl, spectrum, times = time_averaged_spectrum_2d(csv_path, args.quantity, args.tmin, args.tmax)
    dk_perp = kperp[1] - kperp[0] if kperp.size > 1 else 2.0 * kperp[0]

    # Log axes: leave out the k_par = 0 plane and shell 0 (0 <= k_perp < dk, which
    # holds only the k_perp = 0 modes). Then crop to the cells that hold energy:
    # everything beyond the dealiasing cutoff is exactly zero.
    keep_perp, keep_prl = kperp >= dk_perp, kprl > 0.0
    kperp, kprl, spectrum = kperp[keep_perp], kprl[keep_prl], spectrum[np.ix_(keep_perp, keep_prl)]
    if not np.any(spectrum > 0.0):
        raise SystemExit(f"'{args.quantity}' has no energy at k_par > 0 in this window; nothing to map.")
    last_perp = np.flatnonzero(spectrum.sum(axis=1) > 0.0)[-1] + 1
    last_prl = np.flatnonzero(spectrum.sum(axis=0) > 0.0)[-1] + 1
    kperp, kprl, spectrum = kperp[:last_perp], kprl[:last_prl], spectrum[:last_perp, :last_prl]

    # Cell edges: shell n covers n dk <= k_perp < (n + 1) dk; each k_par = m dkz gets (m -/+ 1/2) dkz.
    dk_prl = kprl[0]
    kperp_edges = np.append(kperp - 0.5 * dk_perp, kperp[-1] + 0.5 * dk_perp)
    kprl_edges = np.append(kprl - 0.5 * dk_prl, kprl[-1] + 0.5 * dk_prl)

    # Fraction of each k_perp shell's energy at each k_par, and the rms k_par of
    # each column: sqrt(sum k_par^2 E / sum E) = sqrt(sum k_par^2 * fraction).
    shell_total = spectrum.sum(axis=1)
    has_energy = shell_total > 0.0
    safe_total = np.where(has_energy, shell_total, 1.0)
    fraction = spectrum / safe_total[:, None]
    rms_kprl = np.sqrt((fraction * kprl**2).sum(axis=1))

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_raw, ax_cond) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: log10 E(k_perp, k_par), clipped `--decades` below the maximum.
    log_e = np.log10(np.where(spectrum > 0.0, spectrum, np.nan)).T
    vmax = np.nanmax(log_e)
    mesh = ax_raw.pcolormesh(kperp_edges, kprl_edges, log_e, shading="flat", cmap="viridis",
                             vmin=vmax - args.decades, vmax=vmax)
    fig.colorbar(mesh, ax=ax_raw, label=r"$\log_{10} E(k_\perp, k_\parallel)$")
    ax_raw.set(xscale="log", yscale="log", xlabel=r"$k_\perp$", ylabel=r"$k_\parallel$",
               title=r"Energy $E(k_\perp, k_\parallel)$")

    # Panel 2: E(k_perp, k_par) / E(k_perp), with the rms k_par(k_perp) and a k_perp^(2/3) guide.
    mesh = ax_cond.pcolormesh(kperp_edges, kprl_edges, fraction.T, shading="flat", cmap="magma")
    fig.colorbar(mesh, ax=ax_cond, label=r"share of the $k_\perp$ shell's energy")
    ax_cond.plot(kperp[has_energy], rms_kprl[has_energy], color="white", lw=2, label=r"rms $k_\parallel(k_\perp)$")
    anchor = np.flatnonzero(has_energy)[0]
    ax_cond.plot(kperp[has_energy], rms_kprl[anchor] * (kperp[has_energy] / kperp[anchor]) ** (2.0 / 3.0),
                 color="white", ls="--", label=r"$\propto k_\perp^{2/3}$ (critical balance)")
    ax_cond.set(xscale="log", yscale="log", xlabel=r"$k_\perp$", ylabel=r"$k_\parallel$",
                xlim=(kperp_edges[0], kperp_edges[-1]), ylim=(kprl_edges[0], kprl_edges[-1]),
                title=r"Fraction of each shell's energy: $E(k_\perp, k_\parallel) / E(k_\perp)$")
    ax_cond.legend(loc="lower right")
    for ax in (ax_raw, ax_cond):
        ax.grid(False)  # no grid over a colour map

    window = f"t = {times[0]:g}" if times.size == 1 else f"mean of {times.size} outputs, t = {times[0]:g}-{times[-1]:g}"
    fig.suptitle(f"{run_name(run_dir)}: 2D spectrum of {LABELS.get(args.quantity, args.quantity)}, {window}")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
