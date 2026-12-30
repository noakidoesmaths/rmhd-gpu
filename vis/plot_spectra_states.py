"""Perpendicular spectra E(k_perp) split into large- and small-amplitude states.

When the energy of a run oscillates (bursts), the spectra of plot_spectra.py
pile up in two bands that are hard to tell apart. This script sorts every
saved snapshot into one of two states by the total energy of its spectrum,

    E_tot(t) = sum over k_perp of E(k_perp, t),

    large state : E_tot(t) >= threshold
    small state : E_tot(t) <  threshold,

with the threshold the median of E_tot over the time window unless
`--threshold` is given (the median puts half the snapshots in each state).
By default each quantity is classified by its own E_tot; `--state-quantity`
classifies every figure by one quantity instead (e.g. `--state-quantity
z_minus` to see what drho does during the z- bursts).

Each figure has three panels:

    top          : E_tot(t) of the classifying quantity, the threshold, and
                   which state each snapshot is in
    bottom left  : the large-state spectra (thin, coloured by time) and their
                   time average (thick black)
    bottom right : the same for the small state

Each bottom panel also shows the other state's average (dashed grey), so the
shapes can be compared, and a k_perp^(-5/3) guide.

The initial condition (the earliest saved time) is left out unless `--tmin`
is given, since it is not one of the states. If the energy also grows during
the run, a median split mostly separates early from late times: check the
top panel and use `--tmin` / `--tmax` to pick the saturated stretch.

Reads `spectra.csv` and writes RUN_DIRECTORY/spectra_states_plots/<quantity>.png
unless `--output-dir` is given.

    python vis/plot_spectra_states.py RUN_DIRECTORY
    python vis/plot_spectra_states.py RUN_DIRECTORY --quantities z_minus drho --state-quantity z_minus --tmin 50 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.plot_spectra import guide_line
from vis.run_quantities import read_spectra_csv, run_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--quantities", nargs="+", metavar="QUANTITY",
                        help="Quantities to plot (default: every quantity in the file).")
    parser.add_argument("--state-quantity", metavar="QUANTITY",
                        help="Classify every figure by this quantity's total energy "
                             "(default: each quantity by its own).")
    parser.add_argument("--threshold", type=float,
                        help="Total spectrum energy separating the states (default: the median over the window).")
    parser.add_argument("--tmin", type=float,
                        help="Earliest time used (default: every time after the initial condition).")
    parser.add_argument("--tmax", type=float, help="Latest time used (default: the last saved time).")
    parser.add_argument("--y-span-decades", type=float, default=7.0,
                        help="Show at most this many decades below the maximum (default 7; 0 for no limit).")
    parser.add_argument("--output-dir", type=Path, help="Folder for the figures; default: RUNDIR/spectra_states_plots.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output_dir = (args.output_dir or run_dir / "spectra_states_plots").expanduser().resolve()

    try:
        spectra = read_spectra_csv(run_dir / "spectra.csv")
    except ValueError as error:
        raise SystemExit(str(error)) from None
    quantities = args.quantities or sorted(spectra)
    missing = [name for name in quantities + [args.state_quantity] if name is not None and name not in spectra]
    if missing:
        raise SystemExit(f"Unknown spectra quantities requested: {missing}.")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    saved = []
    for quantity in quantities:
        state_quantity = args.state_quantity or quantity

        # Snapshots in the time window that both quantities have.
        times = np.array(sorted(set(spectra[quantity]) & set(spectra[state_quantity])))
        tmin = times[0] if args.tmin is None else args.tmin
        in_window = (times >= tmin) & (times <= (np.inf if args.tmax is None else args.tmax))
        if args.tmin is None:
            in_window &= times > times[0]  # leave out the initial condition
        times = times[in_window]
        if times.size < 2:
            raise SystemExit(f"{quantity}: fewer than 2 snapshots in the time window; nothing to split.")

        # Total energy of the classifying spectrum, and the state of each snapshot.
        state_total = np.array([np.sum(spectra[state_quantity][time][1]) for time in times])
        threshold = float(np.median(state_total)) if args.threshold is None else args.threshold
        large = state_total >= threshold
        if large.all() or not large.any():
            raise SystemExit(f"{quantity}: every snapshot is in one state with threshold {threshold:.4g}; "
                             f"E_tot({state_quantity}) spans [{state_total.min():.4g}, {state_total.max():.4g}].")

        # Spectra of the plotted quantity, one row per snapshot, and each state's time average.
        kperp = spectra[quantity][times[0]][0]
        values = np.array([spectra[quantity][time][1] for time in times])
        mean_large = values[large].mean(axis=0)
        mean_small = values[~large].mean(axis=0)
        print(f"{quantity}: classified by E_tot({state_quantity}), threshold {threshold:.4g}; "
              f"large state {np.count_nonzero(large)} snapshots, mean E_tot = {np.sum(mean_large):.4g}; "
              f"small state {np.count_nonzero(~large)} snapshots, mean E_tot = {np.sum(mean_small):.4g}.")

        fig, axes = plt.subplot_mosaic([["time", "time"], ["large", "small"]], figsize=(11, 8),
                                       height_ratios=[1, 2])

        # Top: the classifying total against time.
        ax = axes["time"]
        ax.plot(times, state_total, color="0.6", lw=1.0)
        ax.plot(times[large], state_total[large], "o", color="black", ms=4, label="large state")
        ax.plot(times[~large], state_total[~large], "o", mfc="white", mec="black", ms=4, label="small state")
        ax.axhline(threshold, color="0.4", ls="--", lw=1.0, label=f"threshold {threshold:.3g}")
        if np.all(state_total > 0.0) and state_total.max() > 10.0 * state_total.min():
            ax.set_yscale("log")
        ax.set(xlabel="time", ylabel=rf"$\sum_{{k_\perp}} E(k_\perp)$ of {LABELS.get(state_quantity, state_quantity)}")
        ax.legend(ncols=3)

        # Bottom: each state's spectra, its average, and the other state's average.
        time_norm = Normalize(vmin=times[0], vmax=times[-1])
        cmap = plt.get_cmap()
        positive_k = kperp > 0.0
        ymax = float(np.max(values[:, positive_k], initial=0.0))
        for name, in_state, mean, other_mean in (("large", large, mean_large, mean_small),
                                                 ("small", ~large, mean_small, mean_large)):
            ax = axes[name]
            for time, spectrum in zip(times[in_state], values[in_state]):
                shown = positive_k & (spectrum > 0.0)
                ax.loglog(kperp[shown], spectrum[shown], color=cmap(time_norm(time)), lw=0.8, alpha=0.6)
            shown = positive_k & (mean > 0.0)
            ax.loglog(kperp[shown], mean[shown], color="black", lw=2.4,
                      label=f"{name}-state average ({np.count_nonzero(in_state)} snapshots)")
            shown = positive_k & (other_mean > 0.0)
            ax.loglog(kperp[shown], other_mean[shown], color="0.5", ls="--", lw=1.6,
                      label=f"{'small' if name == 'large' else 'large'}-state average")
            guide = guide_line(kperp, mean, slope=-5.0 / 3.0)
            if guide is not None:
                ax.loglog(*guide, color="0.55", ls=":", label=r"$k_\perp^{-5/3}$")
            if args.y_span_decades > 0.0 and ymax > 0.0:
                ax.set_ylim(ymax / 10.0 ** args.y_span_decades, ymax * 2.0)
            ax.set(xlabel=r"$k_\perp$", ylabel=r"$E(k_\perp)$", title=f"{name} state")
            ax.legend()
        fig.colorbar(ScalarMappable(norm=time_norm, cmap=cmap), ax=[axes["large"], axes["small"]], label="time")

        fig.suptitle(f"{run_name(run_dir)}: spectrum of {LABELS.get(quantity, quantity)}, "
                     f"split by the total energy of {LABELS.get(state_quantity, state_quantity)}")
        output = output_dir / f"{quantity}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
