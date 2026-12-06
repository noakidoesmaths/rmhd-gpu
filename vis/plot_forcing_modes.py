"""Diagnose single-mode pile-up inside the controlled forcing shell and low-k disk.

Reads `forcing_events.csv` (plus `forcing_modes.csv` when present) from a
controlled-forcing run and shows:

1. How much of the forced-shell energy sits in the single largest forced mode
   (`modal_max_mean / mode_count`, where `1 / mode_count` is uniform and `1.0`
   means 100% of the shell collapsed into one mode), alongside `shell_fraction`
   and their product (fraction of total branch energy in that single mode).
2. The shell energy-weighted wavenumber `k_f` over time, with the discrete
   lattice radii of the forced shell marked as reference lines.
3. A 2D `(nx, ny)` peak-mode map. When `lowk_max_nx/ny/nz` are present
   (default `--map-scope auto`, or `--map-scope low_k`), Panel 3 shows all
   modes in the low-k disk `0 < k_perp <= k_sigma_max` across all `k_z`
   (visually separating the unforced inner `k_perp < k_sigma_min` modes from
   the forced ring). Use `--map-scope shell` to plot the forced-shell peak map
   instead; older runs without `lowk_max_*` fall back to `shell` automatically.

Usage:
    python vis/plot_forcing_modes.py RUN_DIRECTORY
    python vis/plot_forcing_modes.py RUN_DIRECTORY --branch plus --map-scope low_k --show
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vis._matplotlib import COLORS, finalize_figure, import_pyplot, run_name


def _resolve_run_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    return resolved.parent if resolved.is_file() else resolved


def _load_forcing_modes(run_dir: Path, branch: str) -> list[dict[str, float | int]]:
    modes_path = run_dir / "forcing_modes.csv"
    if not modes_path.is_file():
        return []
    modes: list[dict[str, float | int]] = []
    with modes_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("branch", branch) != branch:
                continue
            modes.append(
                {
                    "nx": int(row["nx"]),
                    "ny": int(row["ny"]),
                    "nz": int(row["nz"]),
                    "k_sigma": float(row["k_sigma"]),
                }
            )
    return modes


def _load_forcing_events(run_dir: Path, branch: str | None) -> tuple[str, dict[str, np.ndarray]]:
    events_path = run_dir / "forcing_events.csv"
    if events_path.is_file():
        with events_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise SystemExit(f"{events_path} has no forcing events.")
        branches = list(dict.fromkeys(row["branch"] for row in rows if row.get("branch")))
        chosen = branch or branches[0]
        selected = [row for row in rows if row.get("branch") == chosen]
        if not selected:
            raise SystemExit(f"Branch {chosen!r} not found in {events_path}; available: {branches}.")
        data: dict[str, np.ndarray] = {
            "time": np.array([float(r["time"]) for r in selected], dtype=np.float64),
            "modal_max_mean": np.array([float(r["modal_max_mean"]) for r in selected], dtype=np.float64),
            "mode_count": np.array([float(r["mode_count"]) for r in selected], dtype=np.float64),
            "shell_fraction": np.array([float(r["shell_fraction"]) for r in selected], dtype=np.float64),
            "k_f": np.array([float(r["k_f"]) for r in selected], dtype=np.float64),
        }
        if "total_pre_f" in selected[0] and selected[0]["total_pre_f"] != "":
            data["total_pre_f"] = np.array([float(r["total_pre_f"]) for r in selected], dtype=np.float64)
        if all(col in selected[0] and selected[0][col] != "" for col in ("modal_max_nx", "modal_max_ny", "modal_max_nz")):
            data["modal_max_nx"] = np.array([int(float(r["modal_max_nx"])) for r in selected], dtype=np.int64)
            data["modal_max_ny"] = np.array([int(float(r["modal_max_ny"])) for r in selected], dtype=np.int64)
            data["modal_max_nz"] = np.array([int(float(r["modal_max_nz"])) for r in selected], dtype=np.int64)
        if all(col in selected[0] and selected[0][col] != "" for col in ("lowk_max_nx", "lowk_max_ny", "lowk_max_nz")):
            data["lowk_max_nx"] = np.array([int(float(r["lowk_max_nx"])) for r in selected], dtype=np.int64)
            data["lowk_max_ny"] = np.array([int(float(r["lowk_max_ny"])) for r in selected], dtype=np.int64)
            data["lowk_max_nz"] = np.array([int(float(r["lowk_max_nz"])) for r in selected], dtype=np.int64)
            if "lowk_max_energy_f" in selected[0] and selected[0]["lowk_max_energy_f"] != "":
                data["lowk_max_energy_f"] = np.array([float(r["lowk_max_energy_f"]) for r in selected], dtype=np.float64)
        return chosen, data

    # Fall back to scalar_diagnostics.csv if forcing_events.csv was not kept.
    csv_path = run_dir / "scalar_diagnostics.csv"
    if not csv_path.is_file():
        raise SystemExit(f"Neither forcing_events.csv nor scalar_diagnostics.csv found in {run_dir}.")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        chosen = branch
        if chosen is None:
            for candidate in ("plus", "minus"):
                if f"forcing_{candidate}_modal_max_mean" in fields:
                    chosen = candidate
                    break
        if chosen is None or f"forcing_{chosen}_modal_max_mean" not in fields:
            raise SystemExit(f"No controlled-forcing columns found in {csv_path}.")
        rows = [row for row in reader if float(row.get("forcing_event_count", 0.0)) > 0]
    if not rows:
        raise SystemExit(f"No completed forcing events recorded in {csv_path}.")
    prefix = f"forcing_{chosen}_"
    data = {
        "time": np.array([float(r["time"]) for r in rows], dtype=np.float64),
        "modal_max_mean": np.array([float(r[prefix + "modal_max_mean"]) for r in rows], dtype=np.float64),
        "mode_count": np.array([float(r[prefix + "mode_count"]) for r in rows], dtype=np.float64),
        "shell_fraction": np.array([float(r[prefix + "shell_fraction"]) for r in rows], dtype=np.float64),
        "k_f": np.array([float(r[prefix + "k_f"]) for r in rows], dtype=np.float64),
    }
    if prefix + "total_energy_f" in rows[0]:
        data["total_pre_f"] = np.array([float(r[prefix + "total_energy_f"]) for r in rows], dtype=np.float64)
    if all(prefix + col in rows[0] for col in ("modal_max_nx", "modal_max_ny", "modal_max_nz")):
        data["modal_max_nx"] = np.array([int(float(r[prefix + "modal_max_nx"])) for r in rows], dtype=np.int64)
        data["modal_max_ny"] = np.array([int(float(r[prefix + "modal_max_ny"])) for r in rows], dtype=np.int64)
        data["modal_max_nz"] = np.array([int(float(r[prefix + "modal_max_nz"])) for r in rows], dtype=np.int64)
    if all(prefix + col in rows[0] for col in ("lowk_max_nx", "lowk_max_ny", "lowk_max_nz")):
        data["lowk_max_nx"] = np.array([int(float(r[prefix + "lowk_max_nx"])) for r in rows], dtype=np.int64)
        data["lowk_max_ny"] = np.array([int(float(r[prefix + "lowk_max_ny"])) for r in rows], dtype=np.int64)
        data["lowk_max_nz"] = np.array([int(float(r[prefix + "lowk_max_nz"])) for r in rows], dtype=np.int64)
        if prefix + "lowk_max_energy_f" in rows[0]:
            data["lowk_max_energy_f"] = np.array([float(r[prefix + "lowk_max_energy_f"]) for r in rows], dtype=np.float64)
    return chosen, data


def _mode_sector(nx: int, ny: int) -> str:
    if ny == 0:
        return "ky=0"
    if nx == 0:
        return "kx=0"
    return "oblique"


def summarize_dominant_modes(data: dict[str, np.ndarray], *, scope: str = "shell") -> list[dict[str, Any]]:
    """Return dominant-mode statistics sorted by event share (descending).

    `scope = "shell"` summarizes `modal_max_nx/ny/nz` (energy share relative to
    the forced shell); `scope = "low_k"` summarizes `lowk_max_nx/ny/nz` (energy
    share relative to total branch energy when `lowk_max_energy_f` and
    `total_pre_f` are present).
    """

    prefix = "lowk_max" if scope == "low_k" else "modal_max"
    if f"{prefix}_nx" not in data:
        return []
    n_events = len(data["time"])
    if n_events == 0:
        return []
    if scope == "low_k":
        if "lowk_max_energy_f" in data and "total_pre_f" in data:
            total = np.where(data["total_pre_f"] > 0.0, data["total_pre_f"], np.nan)
            share = data["lowk_max_energy_f"] / total
        else:
            share = np.full(n_events, np.nan, dtype=np.float64)
    else:
        share = data["modal_max_mean"] / data["mode_count"]
    triples = list(
        zip(
            data[f"{prefix}_nx"].tolist(),
            data[f"{prefix}_ny"].tolist(),
            data[f"{prefix}_nz"].tolist(),
        )
    )
    counts = Counter(triples)
    summary: list[dict[str, Any]] = []
    for mode, count in counts.most_common():
        mask = np.array([t == mode for t in triples], dtype=bool)
        nx, ny, nz = mode
        vals = share[mask]
        mean_share = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
        max_share = float(np.nanmax(vals)) if np.any(np.isfinite(vals)) else float("nan")
        summary.append(
            {
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "sector": _mode_sector(nx, ny),
                "events": count,
                "event_fraction": count / n_events,
                "mean_shell_share": mean_share,
                "max_shell_share": max_share,
            }
        )
    return summary


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or its forcing_events.csv / scalar_diagnostics.csv.")
    parser.add_argument("--branch", choices=("plus", "minus"), default=None, help="Forced branch to inspect (default: auto).")
    parser.add_argument(
        "--map-scope",
        choices=("auto", "low_k", "shell"),
        default="auto",
        help="Panel 3 peak-mode map scope: 'low_k' (0 < k_perp <= k_max, all kz), 'shell' (forced ring only), or 'auto' (default).",
    )
    parser.add_argument("--tmin", type=float, default=None, help="Only include events with time >= tmin.")
    parser.add_argument("--tmax", type=float, default=None, help="Only include events with time <= tmax.")
    parser.add_argument("--output", type=Path, default=None, help="Image path; default: RUN_DIRECTORY/forcing_modes_pileup.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    args = parser.parse_args(argv)

    run_dir = _resolve_run_dir(args.run_dir)
    branch, raw = _load_forcing_events(run_dir, args.branch)
    modes = _load_forcing_modes(run_dir, branch)

    time = raw["time"]
    window = np.ones(len(time), dtype=bool)
    if args.tmin is not None:
        window &= time >= args.tmin
    if args.tmax is not None:
        window &= time <= args.tmax
    if not np.any(window):
        raise SystemExit("No forcing events fall inside the requested [tmin, tmax] window.")
    data = {k: v[window] for k, v in raw.items()}

    time = data["time"]
    mode_count = float(data["mode_count"][-1])
    peak_share = data["modal_max_mean"] / data["mode_count"]
    shell_fraction = data["shell_fraction"]
    single_mode_total_share = peak_share * shell_fraction
    kf = data["k_f"]

    has_shell_ids = "modal_max_nx" in data
    has_lowk_ids = "lowk_max_nx" in data
    if args.map_scope == "low_k":
        if not has_lowk_ids:
            raise SystemExit("Requested --map-scope low_k, but lowk_max_nx/ny/nz are not present in this run.")
        map_scope: str | None = "low_k"
    elif args.map_scope == "shell":
        map_scope = "shell" if has_shell_ids else None
    else:
        map_scope = "low_k" if has_lowk_ids else ("shell" if has_shell_ids else None)

    shell_summary = summarize_dominant_modes(data, scope="shell")
    lowk_summary = summarize_dominant_modes(data, scope="low_k")

    print(f"Forcing shell pile-up summary ({run_name(run_dir)}, branch={branch}, events={len(time)}, modes={int(mode_count)}):")
    print(
        f"  peak mode share of shell: mean={100*peak_share.mean():.1f}%, final={100*peak_share[-1]:.1f}% "
        f"(uniform={100/mode_count:.1f}%)"
    )
    print(
        f"  shell share of branch:    mean={100*shell_fraction.mean():.1f}%, final={100*shell_fraction[-1]:.1f}% "
        f"(single forced mode share of branch: final={100*single_mode_total_share[-1]:.1f}%)"
    )
    print(f"  k_f:                      mean={kf.mean():.3f}, final={kf[-1]:.3f}")
    if shell_summary:
        print("  top forced-shell peak modes (nx, ny, nz):")
        for entry in shell_summary[:6]:
            print(
                f"    ({entry['nx']:+d}, {entry['ny']:+d}, {entry['nz']:d}) [{entry['sector']:7s}]: "
                f"{100*entry['event_fraction']:5.1f}% of events ({entry['events']}), "
                f"mean shell share={100*entry['mean_shell_share']:5.1f}%"
            )
    if lowk_summary:
        print("  top low-k peak modes (0 < k_perp <= k_max, all kz):")
        for entry in lowk_summary[:6]:
            share_text = (
                f", mean branch share={100*entry['mean_shell_share']:5.1f}%"
                if math.isfinite(entry["mean_shell_share"])
                else ""
            )
            print(
                f"    ({entry['nx']:+d}, {entry['ny']:+d}, {entry['nz']:d}) [{entry['sector']:7s}]: "
                f"{100*entry['event_fraction']:5.1f}% of events ({entry['events']}){share_text}"
            )
    if not shell_summary and not lowk_summary:
        print("  (modal_max_nx/ny/nz not present in this run; re-run to record exact winning mode indices)")

    output = args.output or run_dir / "forcing_modes_pileup.png"
    plt = import_pyplot(show=args.show)
    n_panels = 3 if map_scope is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.8))

    branch_color = COLORS["z_plus"] if branch == "plus" else COLORS["z_minus"]
    branch_label = r"$z^+$" if branch == "plus" else r"$z^-$"

    # Panel 1: single-mode share of the forced shell and of the total branch.
    ax_conc = axes[0]
    ax_conc.plot(time, peak_share, color=branch_color, label="max mode / shell")
    ax_conc.plot(time, shell_fraction, color="tab:blue", alpha=0.85, label=f"shell / total {branch_label}")
    ax_conc.plot(time, single_mode_total_share, color="black", linestyle="--", label=f"max mode / total {branch_label}")
    ax_conc.axhline(1.0 / mode_count, color="0.45", linestyle=":", label=f"uniform shell (1/{int(mode_count)})")
    ax_conc.set(
        xlabel="time",
        ylabel="energy fraction",
        ylim=(0.0, 1.03),
        title="Single-mode pile-up in forced shell",
    )
    ax_conc.legend(loc="best")

    # Panel 2: shell-weighted k_f vs time with discrete lattice radii.
    ax_kf = axes[1]
    if modes:
        unique_radii = sorted({round(float(m["k_sigma"]), 4) for m in modes})
        if len(unique_radii) <= 10:
            for radius in unique_radii:
                ax_kf.axhline(radius, color="0.75", linestyle="--", linewidth=0.9)
    ax_kf.plot(time, kf, color=branch_color, label=r"$k_f$ (shell energy-weighted)")
    ax_kf.set(xlabel="time", ylabel=r"$k_\sigma$", title="Effective forcing wavenumber")
    if shell_summary:
        top = shell_summary[0]
        ax_kf.text(
            0.03,
            0.96,
            f"Top shell mode: ({top['nx']},{top['ny']},{top['nz']}) [{top['sector']}]\n"
            f"{100*top['event_fraction']:.1f}% of events",
            transform=ax_kf.transAxes,
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
        )
    ax_kf.legend(loc="lower right")

    # Panel 3: 2D (nx, ny) map of which mode held the peak.
    if map_scope is not None:
        ax_map = axes[2]
        map_summary = lowk_summary if map_scope == "low_k" else shell_summary
        ax_map.axhline(0, color="0.65", linestyle="--", linewidth=0.9)
        ax_map.axvline(0, color="0.65", linestyle="--", linewidth=0.9)

        forced_xy = sorted({(int(m["nx"]), int(m["ny"])) for m in modes}) if modes else []
        forced_set = set(forced_xy)
        inner_xy: list[tuple[int, int]] = []
        if map_scope == "low_k":
            if modes:
                k_max = max(math.hypot(nx_i, ny_i) for nx_i, ny_i in forced_xy)
            else:
                k_max = max((math.hypot(e["nx"], e["ny"]) for e in map_summary), default=3.0)
            n_lim = int(math.floor(k_max + 1e-9))
            for nx_i in range(-n_lim, n_lim + 1):
                for ny_i in range(-n_lim, n_lim + 1):
                    if nx_i == 0 and ny_i == 0:
                        continue
                    if math.hypot(nx_i, ny_i) <= k_max + 1e-9 and (nx_i, ny_i) not in forced_set:
                        inner_xy.append((nx_i, ny_i))
        if inner_xy:
            ax_map.scatter(
                [p[0] for p in inner_xy],
                [p[1] for p in inner_xy],
                s=45,
                marker="s",
                facecolors="none",
                edgecolors="0.72",
                linewidths=0.9,
                label=r"unforced low-$k$",
            )
        if forced_xy:
            ax_map.scatter(
                [p[0] for p in forced_xy],
                [p[1] for p in forced_xy],
                s=55,
                facecolors="none",
                edgecolors="0.45",
                linewidths=1.0,
                label="forced ring",
            )

        # Aggregate winner fraction per (nx, ny) across nz planes for the 2D map.
        xy_frac: dict[tuple[int, int], float] = {}
        for entry in map_summary:
            key = (entry["nx"], entry["ny"])
            xy_frac[key] = xy_frac.get(key, 0.0) + entry["event_fraction"]
        pts = list(xy_frac.keys())
        fracs = np.array([xy_frac[p] for p in pts], dtype=np.float64)
        sc = ax_map.scatter(
            [p[0] for p in pts],
            [p[1] for p in pts],
            c=100.0 * fracs,
            s=90.0 + 360.0 * fracs,
            cmap="inferno_r",
            vmin=0.0,
            vmax=max(100.0 * float(fracs.max()), 1.0),
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )
        cbar = fig.colorbar(sc, ax=ax_map, pad=0.02)
        cbar.set_label("% of events as peak mode")
        for entry in map_summary[:3]:
            if entry["event_fraction"] < 0.05:
                continue
            label_lines = [f"({entry['nx']},{entry['ny']},{entry['nz']}) {100*entry['event_fraction']:.0f}%"]
            if map_scope == "low_k" and math.isfinite(entry["mean_shell_share"]):
                label_lines.append(f"({100*entry['mean_shell_share']:.0f}% of {branch_label})")
            ax_map.annotate(
                "\n".join(label_lines),
                (entry["nx"], entry["ny"]),
                textcoords="offset points",
                xytext=(7, 5),
                fontsize=8.2,
                fontweight="bold",
                zorder=5,
            )
        all_coords = [p[0] for p in pts] + [p[1] for p in pts]
        for p in forced_xy + inner_xy:
            all_coords.extend(p)
        lim = max(abs(c) for c in all_coords) + 1
        title_map = (
            r"Peak mode in $0 < k_\perp \leq k_{\max}$ (all $k_z$)"
            if map_scope == "low_k"
            else "Which forced mode holds the peak"
        )
        ax_map.set(
            xlabel=r"$n_x$",
            ylabel=r"$n_y$",
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            aspect="equal",
            title=title_map,
        )
        if inner_xy or forced_xy:
            ax_map.legend(loc="lower left", fontsize=8.0)

    fig.suptitle(f"{run_name(run_dir)}: controlled-forcing mode pile-up ({branch_label})")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
