"""Is z+ energetically dominant? The other free energies over W+, against K_rho0, one point per run.

The closure of Squire et al. (arXiv:2607.08036) assumes W+ >> W-, W_s, W_par^±.
The dotted line is unity: a point on or above it breaks that ordering.

    W_s / W+                  entropy mode
    W- / W+                   reflected Alfven wave
    (W_par^+ + W_par^-) / W+  both slow modes together

The two slow modes cannot be drawn separately. With W_par^± = |du_par ± V~_par|^2/4
and V~_par = (vA^2/vS) dB_par/B, their sum is the saved w_par_u + w_par_b + w_p, but
their difference, <du_par V~_par>, is not saved. The sum still
bounds them: the larger of W_par^+ and W_par^- lies between half the sum and the sum,
which is the vertical bar drawn below each point. If the sum is << W+, both are.

W_s is the entropy energy, not the density energy. It has no source when the background
is isentropic (K_s = K_p0/gamma - K_rho0 = 0), however large drho is. A ratio below
--floor (default 1e-5) is drawn as a hollow marker on the floor; its value is in the CSV.

Each ratio is the ratio of the window means. Runs that differ in z+ amplitude, g or
K_p0 are different curves; marker shape is K_p0, and the runs should share the rest.
The values are saved to energy_ordering.csv.

    python vis/plot_energy_ordering.py RUN_1 RUN_2 RUN_3 --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import (
    COLORS, LABELS, REFERENCE_LINE, ZERO_LINE, add_thesis_args, finalize_figure, import_pyplot, run_name,
)
from vis.run_quantities import (
    block_error, default_output_dir, describe_window, load_parameters, read_columns, resolve_run_dirs,
    time_window, write_summary_csv,
)

MARKERS = "os^Dv<>P"
RATIOS = {
    "W_s": (COLORS["w_s"], LABELS["w_s"] + r"$/W^+$"),
    "W_minus": (COLORS["w_minus"], LABELS["w_minus"] + r"$/W^+$"),
    "W_par": (COLORS["w_par_u"], r"$(W_\parallel^+ + W_\parallel^-)/W^+$; bar: range of the larger one"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--blocks", type=int, default=5, help="Blocks for the errors in the CSV; default 5 (0 for none).")
    parser.add_argument("--floor", type=float, default=1e-5, help="Draw smaller ratios here, hollow (default 1e-5).")
    parser.add_argument("--output", type=Path, help="Image path (CSV goes next to it); default: energy_ordering.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    rows = []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            p = load_parameters(run_dir)
            columns = read_columns(run_dir / "scalar_diagnostics.csv")
            missing = [name for name in ("w_plus", "w_minus", "w_s", "w_par_u", "w_par_b", "w_p") if name not in columns]
            if missing:
                raise ValueError(f"{run_dir}/scalar_diagnostics.csv is missing {', '.join(missing)}.")
            window = time_window(columns["time"], tmin=args.tmin, tmax=args.tmax)
            w_plus = columns["w_plus"][window]
            row = {"run": run_name(run_dir), "g": float(p.g), "K_p0": float(p.K_p0), "K_rho0": float(p.K_rho0),
                   "z_plus": float(np.mean(2.0 * np.sqrt(w_plus)))}
            for name, energy in (("W_s", columns["w_s"]), ("W_minus", columns["w_minus"]),
                                 ("W_par", columns["w_par_u"] + columns["w_par_b"] + columns["w_p"])):
                row[name] = float(np.mean(energy[window]) / np.mean(w_plus))
                row[name + "_err"] = block_error(energy[window], args.blocks, w_plus)
            rows.append(row)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    rows.sort(key=lambda row: row["K_rho0"])
    output = (args.output or default_output_dir(run_dirs) / "energy_ordering.png").expanduser().resolve()

    print(f"{'run':<48} {'K_rho0':>7} {'K_p0':>6} {'z+':>6} {'W_s/W+':>8} {'W-/W+':>8} {'W_par/W+':>8}")
    for row in rows:
        broken = [name for name in RATIOS if row[name] >= 1.0]
        print(f"{row['run']:<48} {row['K_rho0']:>7.3g} {row['K_p0']:>6.3g} {row['z_plus']:>6.3g} {row['W_s']:>8.3g} "
              f"{row['W_minus']:>8.3g} {row['W_par']:>8.3g}" + (f"  >= 1: {', '.join(broken)}" if broken else ""))
    write_summary_csv(rows, output.with_suffix(".csv"))

    pressures = list(dict.fromkeys(f"{row['K_p0']:.3g}" for row in rows))
    if len(pressures) > len(MARKERS):
        raise SystemExit(f"Too many values of K_p0 for one figure: {len(pressures)}, at most {len(MARKERS)}.")

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, (color, label) in RATIOS.items():
        for K_p0, marker in zip(pressures, MARKERS):
            group = [row for row in rows if f"{row['K_p0']:.3g}" == K_p0]
            for low, style in ((False, {"mec": "white", "mew": 0.8}), (True, {"mfc": "none", "mew": 1.6})):
                points = [row for row in group if (row[name] < args.floor) == low]
                ax.plot([row["K_rho0"] for row in points], [max(row[name], args.floor) for row in points],
                        ls="none", marker=marker, ms=8, color=color, zorder=3, **style)
        ax.plot([], [], ls="none", marker="o", ms=8, color=color, label=label)
    ax.vlines([row["K_rho0"] for row in rows], [0.5 * row["W_par"] for row in rows], [row["W_par"] for row in rows],
              color=COLORS["w_par_u"], lw=2.0)
    for K_p0, marker in zip(pressures, MARKERS):
        ax.plot([], [], ls="none", marker=marker, ms=8, color="0.4", label=rf"$K_{{p0}} = {K_p0}$")
    if any(row[name] < args.floor for row in rows for name in RATIOS):
        ax.plot([], [], ls="none", marker="o", ms=8, color="0.4", mfc="none", mew=1.6, label=f"hollow: below {args.floor:g}")
    ax.axhline(1.0, **{**REFERENCE_LINE, "color": "black", "lw": 1.4}, label="unity: ordering broken above")
    ax.axvline(0.0, **ZERO_LINE)
    ax.set(yscale="log", xlabel=r"$K_{\rho 0}$ (background density gradient)", ylabel=r"energy / $W^+$",
           title=f"Free energies relative to $W^+$: {describe_window(args.tmin, args.tmax)}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
