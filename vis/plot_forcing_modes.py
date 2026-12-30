"""Diagnose single-mode pile-up inside the controlled forcing shell and low-k disk.

Panels:

1. How much of the forced-shell energy sits in the single largest forced mode
   (`modal_max_mean / mode_count`, where `1 / mode_count` is uniform and `1.0`
   means 100% of the shell collapsed into one mode), alongside `shell_fraction`
   and their product (fraction of total branch energy in that single mode).
2. The shell energy-weighted wavenumber `k_f` over time, with the discrete
   lattice radii of the forced shell marked as reference lines.
3. A 2D `(nx, ny)` peak-mode map: how often each mode was the largest one. When
   `lowk_max_nx/ny/nz` are present (default `--map-scope auto`, or
   `--map-scope low_k`), it covers all modes in the low-k disk
   `0 < k_perp <= k_sigma_max` across all `k_z` (visually separating the
   unforced inner `k_perp < k_sigma_min` modes from the forced ring). Use
   `--map-scope shell` to plot the forced-shell peak map instead; older runs
   without `lowk_max_*` fall back to `shell` automatically, and runs without any
   mode numbers have no map.

Reads `forcing_events.csv` of a controlled-forcing run, or the `forcing_<branch>_*`
columns of `scalar_diagnostics.csv` if that file was not kept, and
`forcing_modes.csv` (the forced modes) when present.

    python vis/plot_forcing_modes.py RUN_DIRECTORY
    python vis/plot_forcing_modes.py RUN_DIRECTORY --branch plus --map-scope low_k --show
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, LABELS, REFERENCE_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import run_directory

REQUIRED = ("time", "modal_max_mean", "mode_count", "shell_fraction", "k_f")
OPTIONAL = ("modal_max_nx", "modal_max_ny", "modal_max_nz",
            "lowk_max_nx", "lowk_max_ny", "lowk_max_nz", "lowk_max_energy_f")
MAX_RADII_SHOWN = 10    # with more lattice radii than this, panel 2 leaves the reference lines out
MIN_LABELLED = 0.05     # modes on the map get a label if they hold the peak in this share of the events


def read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_forcing_events(run_dir, branch=None):
    """The forced branch ("plus" or "minus") and its events as {quantity: array}.

    `total_energy_f` is the branch's total energy just before the event. The mode
    numbers and the low-k columns are left out if the run did not save them.
    """
    events_path = run_dir / "forcing_events.csv"
    if events_path.is_file():
        # One row per event and branch.
        path, prefix, total_name = events_path, "", "total_pre_f"
        rows = read_rows(path)
        branches = list(dict.fromkeys(row["branch"] for row in rows if row.get("branch")))
        if not branches:
            raise SystemExit(f"{path} has no forcing events.")
        branch = branch or branches[0]
        rows = [row for row in rows if row.get("branch") == branch]
        if not rows:
            raise SystemExit(f"Branch {branch!r} not found in {path}; available: {branches}.")
    else:
        # The scalar diagnostics repeat the latest event of each branch.
        path = run_dir / "scalar_diagnostics.csv"
        if not path.is_file():
            raise SystemExit(f"Neither forcing_events.csv nor scalar_diagnostics.csv found in {run_dir}.")
        rows = read_rows(path)
        branches = [name for name in ("plus", "minus") if rows and f"forcing_{name}_modal_max_mean" in rows[0]]
        if not branches or (branch is not None and branch not in branches):
            raise SystemExit(f"No controlled-forcing columns found in {path}.")
        branch = branch or branches[0]
        prefix, total_name = f"forcing_{branch}_", "total_energy_f"
        rows = [row for row in rows if float(row.get("forcing_event_count", 0.0)) > 0]
        if not rows:
            raise SystemExit(f"No completed forcing events recorded in {path}.")

    # Quantity name here -> column name in the file.
    names = {name: prefix + name for name in REQUIRED + OPTIONAL}
    names["time"] = "time"
    names["total_energy_f"] = prefix + total_name
    events = {}
    for name, column_name in names.items():
        if rows[0].get(column_name):  # neither missing nor left empty
            events[name] = np.array([float(row[column_name]) for row in rows])
        elif name in REQUIRED:
            raise SystemExit(f"{path} has no {column_name}.")
    return branch, events


def read_forced_modes(run_dir, branch):
    """(nx, ny, k_sigma) of every forced mode, from forcing_modes.csv; empty if the run has none."""
    path = run_dir / "forcing_modes.csv"
    if not path.is_file():
        return []
    return [(int(row["nx"]), int(row["ny"]), float(row["k_sigma"]))
            for row in read_rows(path) if row.get("branch", branch) == branch]


def summarize_dominant_modes(events, *, scope="shell"):
    """One dict per mode that was ever the largest, the most frequent one first.

    scope="shell" takes the largest forced mode, and `mean_share` is its mean share
    of the forced-shell energy. scope="low_k" takes the largest mode of the low-k
    disk, and `mean_share` is its mean share of the total branch energy (NaN if the
    run did not save the energies). Empty if the run did not save the mode numbers.
    """
    prefix = "lowk_max" if scope == "low_k" else "modal_max"
    if f"{prefix}_nx" not in events:
        return []
    if scope == "shell":
        share = events["modal_max_mean"] / events["mode_count"]
    elif "lowk_max_energy_f" in events and "total_energy_f" in events:
        share = events["lowk_max_energy_f"] / np.where(events["total_energy_f"] > 0.0, events["total_energy_f"], np.nan)
    else:
        share = np.full(events["time"].size, np.nan)

    peak_modes = np.column_stack([events[f"{prefix}_{axis}"] for axis in ("nx", "ny", "nz")]).astype(int)
    summary = []
    for (nx, ny, nz), count in Counter(map(tuple, peak_modes.tolist())).most_common():
        shares = share[np.all(peak_modes == (nx, ny, nz), axis=1)]
        shares = shares[np.isfinite(shares)]
        summary.append({
            "nx": nx, "ny": ny, "nz": nz,
            "sector": "ky=0" if ny == 0 else "kx=0" if nx == 0 else "oblique",
            "events": count,
            "event_fraction": count / len(peak_modes),
            "mean_share": float(shares.mean()) if shares.size else np.nan,
        })
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--branch", choices=("plus", "minus"), help="Forced branch to inspect (default: the first one saved).")
    parser.add_argument("--map-scope", choices=("auto", "low_k", "shell"), default="auto",
                        help="Panel 3 peak-mode map: 'low_k' (0 < k_perp <= k_max, all kz), 'shell' (forced ring only), "
                             "or 'auto' (default: low_k if the run saved it, else shell).")
    parser.add_argument("--tmin", type=float, help="First event time to include (default: all events).")
    parser.add_argument("--tmax", type=float, help="Last event time to include (default: end of the run).")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/forcing_modes.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    output = (args.output or run_dir / "forcing_modes.png").expanduser().resolve()

    branch, events = read_forcing_events(run_dir, args.branch)
    forced_modes = read_forced_modes(run_dir, branch)
    window = np.ones(events["time"].size, dtype=bool)
    if args.tmin is not None:
        window &= events["time"] >= args.tmin
    if args.tmax is not None:
        window &= events["time"] <= args.tmax
    if not window.any():
        raise SystemExit("No forcing events fall inside the requested [tmin, tmax] window.")
    events = {name: values[window] for name, values in events.items()}

    # modal_max_mean is the largest mode's energy over the mean energy per forced
    # mode, so dividing by the number of modes gives its share of the shell.
    time = events["time"]
    mode_count = int(events["mode_count"][-1])
    k_f = events["k_f"]
    shell_fraction = events["shell_fraction"]
    peak_share = events["modal_max_mean"] / events["mode_count"]
    peak_total_share = peak_share * shell_fraction

    shell_summary = summarize_dominant_modes(events, scope="shell")
    lowk_summary = summarize_dominant_modes(events, scope="low_k")
    if args.map_scope == "low_k" and not lowk_summary:
        raise SystemExit("Requested --map-scope low_k, but lowk_max_nx/ny/nz are not present in this run.")
    low_k_map = bool(lowk_summary) and args.map_scope != "shell"
    map_summary = lowk_summary if low_k_map else shell_summary

    print(f"Forcing shell pile-up summary ({run_name(run_dir)}, branch={branch}, events={time.size}, modes={mode_count}):")
    print(f"  peak mode share of shell: mean={100 * peak_share.mean():.1f}%, final={100 * peak_share[-1]:.1f}% "
          f"(uniform={100 / mode_count:.1f}%)")
    print(f"  shell share of branch:    mean={100 * shell_fraction.mean():.1f}%, final={100 * shell_fraction[-1]:.1f}% "
          f"(single forced mode share of branch: final={100 * peak_total_share[-1]:.1f}%)")
    print(f"  k_f:                      mean={k_f.mean():.3f}, final={k_f[-1]:.3f}")
    for title, summary, share_name in (
        ("top forced-shell peak modes (nx, ny, nz):", shell_summary, "shell"),
        ("top low-k peak modes (0 < k_perp <= k_max, all kz):", lowk_summary, "branch"),
    ):
        if summary:
            print(f"  {title}")
        for mode in summary[:6]:
            share_text = f", mean {share_name} share={100 * mode['mean_share']:5.1f}%" if np.isfinite(mode["mean_share"]) else ""
            print(f"    ({mode['nx']:+d}, {mode['ny']:+d}, {mode['nz']:d}) [{mode['sector']:7s}]: "
                  f"{100 * mode['event_fraction']:5.1f}% of events ({mode['events']}){share_text}")
    if not shell_summary and not lowk_summary:
        print("  (modal_max_nx/ny/nz not present in this run; re-run to record exact winning mode indices)")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    n_panels = 3 if map_summary else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.8))
    branch_color, branch_label = COLORS[f"z_{branch}"], LABELS[f"z_{branch}"]

    # Panel 1: single-mode share of the forced shell and of the total branch.
    ax = axes[0]
    ax.plot(time, peak_share, color=branch_color, label="max mode / shell")
    ax.plot(time, shell_fraction, color="tab:blue", alpha=0.85, label=f"shell / total {branch_label}")
    ax.plot(time, peak_total_share, color="black", ls="--", label=f"max mode / total {branch_label}")
    ax.axhline(1.0 / mode_count, **REFERENCE_LINE, label=f"uniform shell (1/{mode_count})")
    ax.set(xlabel="time", ylabel="energy fraction", ylim=(0.0, 1.03), title="Single-mode pile-up in forced shell")
    ax.legend()

    # Panel 2: shell-weighted k_f against time, with the discrete lattice radii.
    ax = axes[1]
    radii = sorted({round(k_sigma, 4) for _, _, k_sigma in forced_modes})
    if len(radii) <= MAX_RADII_SHOWN:
        for radius in radii:
            ax.axhline(radius, color="0.75", ls="--", lw=0.9)
    ax.plot(time, k_f, color=branch_color, label=r"$k_f$ (shell energy-weighted)")
    ax.set(xlabel="time", ylabel=r"$k_\sigma$", title="Effective forcing wavenumber")
    if shell_summary:
        top = shell_summary[0]
        ax.text(0.03, 0.96, f"Top shell mode: ({top['nx']},{top['ny']},{top['nz']}) [{top['sector']}]\n"
                            f"{100 * top['event_fraction']:.1f}% of events",
                transform=ax.transAxes, va="top",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"})
    ax.legend(loc="lower right")

    # Panel 3: map in (nx, ny) of which mode held the peak.
    if map_summary:
        ax = axes[2]
        ax.axhline(0.0, color="0.75", ls="--", lw=0.9)
        ax.axvline(0.0, color="0.75", ls="--", lw=0.9)

        # The forced modes and, for the low-k map, the unforced modes inside the disk.
        forced = {(nx, ny) for nx, ny, _ in forced_modes}
        unforced = set()
        if low_k_map:
            k_max = max(np.hypot(nx, ny) for nx, ny in forced or {(mode["nx"], mode["ny"]) for mode in map_summary})
            k_max += 1e-9  # keep modes exactly on the edge
            n = np.arange(-int(k_max), int(k_max) + 1)
            unforced = {(int(nx), int(ny)) for nx in n for ny in n if 0.0 < np.hypot(nx, ny) <= k_max} - forced
        if unforced:
            ax.scatter(*zip(*sorted(unforced)), s=45, marker="s", facecolors="none", edgecolors="0.72", linewidths=0.9,
                       label=r"unforced low-$k$")
        if forced:
            ax.scatter(*zip(*sorted(forced)), s=55, facecolors="none", edgecolors="0.45", linewidths=1.0,
                       label="forced ring")

        # Share of the events in which each (nx, ny) held the peak, summed over nz.
        event_share = {}
        for mode in map_summary:
            key = (mode["nx"], mode["ny"])
            event_share[key] = event_share.get(key, 0.0) + mode["event_fraction"]
        shares = np.array(list(event_share.values()))
        points = ax.scatter(*zip(*event_share), c=100.0 * shares, s=90.0 + 360.0 * shares, cmap="inferno_r",
                            vmin=0.0, vmax=max(100.0 * shares.max(), 1.0), edgecolors="black", linewidths=0.8, zorder=4)
        fig.colorbar(points, ax=ax, label="% of events as peak mode")
        for mode in map_summary[:3]:
            if mode["event_fraction"] < MIN_LABELLED:
                continue
            text = f"({mode['nx']},{mode['ny']},{mode['nz']}) {100 * mode['event_fraction']:.0f}%"
            if low_k_map and np.isfinite(mode["mean_share"]):
                text += f"\n({100 * mode['mean_share']:.0f}% of {branch_label})"
            ax.annotate(text, (mode["nx"], mode["ny"]), textcoords="offset points", xytext=(7, 5),
                        fontsize="small", fontweight="bold", zorder=5)

        limit = 1 + max(max(abs(nx), abs(ny)) for nx, ny in [*event_share, *forced, *unforced])
        ax.set(xlabel=r"$n_x$", ylabel=r"$n_y$", xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
               title=r"Peak mode in $0 < k_\perp \leq k_{\max}$ (all $k_z$)" if low_k_map
               else "Which forced mode holds the peak")
        if unforced or forced:
            ax.legend(loc="lower left")

    fig.suptitle(f"{run_name(run_dir)}: controlled-forcing mode pile-up ({branch_label})")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
