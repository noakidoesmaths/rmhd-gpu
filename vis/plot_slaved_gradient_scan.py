"""Saturated rms of each compressive field against its background drive, one point per run.

For a scan over a background gradient (g, K_p0 or K_rho0): log10 of the
window-mean rms against log10 |F|, the field's drive (Eq. 46 of Squire et al.,
arXiv:2607.08036). Each field is its own figure. The measured rms is drawn as
filled circles; the slaved estimate of Eq. (47), |F| l_perp rms(z+_x)/z+_rms
averaged over the same window, as hollow squares, both in the field's colour.
Each series gets a least-squares line (solid for measured, dashed for the
estimate), so the slope in the legend is the power-law exponent: 1 when the
amplitude is proportional to its drive. A line needs two different drives.

The logarithm is taken after averaging the rms. Units: delta rho/rho_0,
delta u_par/vA and (vA^2/vS^2) delta B_par/B_0 (compressive_channels.slaved_field_units).
A CSV without k_perp_plus and w_plus_align (written before 2026-09-23) gives
only the measured point. The window is the last --tail-fraction of each run
(0.4 by default), or [--tmin, --tmax]; the script does not check that the runs
have saturated.

--zminus also draws measured z-/z+ against the Eq. (73) estimate
l_perp |g| rms(drho)/z+_rms^2 (both window means of the instantaneous ratio),
with y = x and a fitted power law. It tests Eq. (73) alone, with the measured
rms(drho); a run with a missing or invalid sample in the window is left out.

Reads scalar_diagnostics.csv and input_copy.input of each run. With --output
scan.png the figures are scan_drho.png, scan_du_par.png, scan_db_par.png (and
scan_zminus.png), and the window means go to scan.csv (and scan_zminus.csv).

    python vis/plot_slaved_gradient_scan.py RUN_1 RUN_2 RUN_3 --tmin 120
    python vis/plot_slaved_gradient_scan.py "examples/outputs_*_rho" --fields drho --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import COLORS, LABELS, REFERENCE_LINE, add_thesis_args, finalize_figure, import_pyplot
from vis.run_quantities import (
    AMPLITUDE_LABELS, DEFAULT_LPERP_MODE, FIELDS, LPERP_LABELS, add_lperp_arg,
    default_output_dir, load_run, resolve_run_dirs, run_window, write_summary_csv,
)

DRIVE_LABELS = {"drho": r"F_\rho", "du_par": r"F_u", "db_par": r"F_b"}
MEASURED_LABEL = "measured rms"
SLAVED_LABEL = "slaved estimate (Eq. 47)"


def read_run(run_dir, fields, *, tmin=None, tmax=None, tail_fraction=0.4, lperp_mode=DEFAULT_LPERP_MODE):
    """Each field's drive, window-mean normalised rms and window-mean slaved estimate for one run."""
    run = load_run(run_dir, fields, lperp_mode=lperp_mode)
    window = run_window(run, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    points = []
    for name in fields:
        rms = run.measured[name][window]
        if not np.isfinite(rms).all() or np.any(rms < 0):
            raise ValueError(f"{run.run_dir.name}: invalid {name}_rms in the averaging window.")
        # Same samples and same mean as the measured rms. NaN where the CSV lacks the
        # z+ columns it needs; such a run still gives its measured point.
        estimate = run.predicted[name][window]
        slaved = float(estimate.mean()) if np.isfinite(estimate).all() else float("nan")
        if np.isnan(slaved):
            print(f"{run.run_dir.name}: no finite slaved {name} estimate in the window; omitted.")
        points.append({
            "run_dir": str(run.run_dir),
            "lperp_mode": lperp_mode,
            "field": name,
            "forcing": run.drives[name],
            "saturated_rms": float(rms.mean()),
            "slaved_rms": slaved,
            "t_start": float(run.times[window][0]),
            "t_end": float(run.times[window][-1]),
            "n_samples": int(window.sum()),
        })
    return points


def read_zminus_run(run_dir, *, tmin=None, tmax=None, tail_fraction=0.4, lperp_mode=DEFAULT_LPERP_MODE):
    """Window means of the measured z-/z+ and its Eq. (73) estimate, over the same window as read_run."""
    run = load_run(run_dir, fields=(), lperp_mode=lperp_mode)
    window = run_window(run, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    measured = run.z_ratio[window]
    predicted = run.z_ratio_predicted[window]
    usable = bool((np.isfinite(measured) & (measured >= 0) & np.isfinite(predicted) & (predicted >= 0)).all())
    if not usable:
        print(f"{run.run_dir.name}: invalid or missing ratio samples; omitted from the zminus plot.")
    return {
        "run_dir": str(run.run_dir),
        "lperp_mode": lperp_mode,
        "measured_ratio": float(measured.mean()) if usable else float("nan"),
        "predicted_ratio": float(predicted.mean()) if usable else float("nan"),
        "t_start": float(run.times[window][0]),
        "t_end": float(run.times[window][-1]),
        "n_samples": int(window.sum()),
    }


def log10_points(points, key):
    """log10|F| and log10 of one amplitude, for the points where both logarithms exist."""
    kept = [point for point in points if abs(point["forcing"]) > 0 and np.isfinite(point[key]) and point[key] > 0]
    return np.log10([abs(point["forcing"]) for point in kept]), np.log10([point[key] for point in kept])


def fit_line(x, y):
    """Least-squares line y = slope * x + intercept, or None without two different x."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2 or np.ptp(x) < 1e-12:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Run directories, or any file inside one; quoted wildcards are fine.")
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS),
                        help="Which figures to draw, one per field; default all three.")
    parser.add_argument("--zminus", action="store_true",
                        help="Also draw measured against estimated z-/z+ (Eq. 73).")
    parser.add_argument("--parameter", choices=("g", "K_p0", "K_rho0"), help="The scanned parameter, for the titles.")
    parser.add_argument("--tmin", type=float, help="Start of the averaging window (default: last 40%% of each run).")
    parser.add_argument("--tmax", type=float, help="End of the averaging window (default: end of the run).")
    parser.add_argument("--tail-fraction", type=float, default=0.4,
                        help="Without --tmin, average this final fraction of each run (default 0.4).")
    add_lperp_arg(parser)
    parser.add_argument("--output", type=Path,
                        help="Base image path; each figure adds _<field> to its name and the CSV takes its "
                             ".csv suffix. Default: slaved_gradient_scan.png in the folder holding the runs.")
    parser.add_argument("--show", action="store_true", help="Show each figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    window_args = dict(tmin=args.tmin, tmax=args.tmax, tail_fraction=args.tail_fraction, lperp_mode=args.lperp_mode)
    points, zminus_points = [], []
    try:
        run_dirs = resolve_run_dirs(args.paths)
        for run_dir in run_dirs:
            points.extend(read_run(run_dir, args.fields, **window_args))
            if args.zminus:
                zminus_points.append(read_zminus_run(run_dir, **window_args))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    output = (args.output or default_output_dir(run_dirs) / "slaved_gradient_scan.png").expanduser().resolve()
    write_summary_csv(points, output.with_suffix(".csv"))

    starts = [point["t_start"] for point in points]
    window_text = f"mean over t >= {starts[0]:g}" if min(starts) == max(starts) else "mean over a window chosen per run"
    scanned = f" (scanned {args.parameter})" if args.parameter else ""
    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    outputs = []

    # One figure per field: measured (filled circles, solid fit) and slaved estimate
    # (hollow squares, dashed fit), both in the field's colour.
    for name in args.fields:
        color = COLORS[name]
        field_points = [point for point in points if point["field"] == name]
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        title = window_text
        series = (
            ("measured", "saturated_rms", MEASURED_LABEL, dict(marker="o", color=color), "-"),
            ("estimate", "slaved_rms", SLAVED_LABEL, dict(marker="s", facecolors="none", edgecolors=color), "--"),
        )
        for kind, key, label, marker_style, line_style in series:
            x, y = log10_points(field_points, key)
            if not x.size:
                continue
            ax.scatter(x, y, s=45, zorder=3, label=label, **marker_style)
            fit = fit_line(x, y)
            if fit is not None:
                slope, intercept = fit
                ends = np.array([x.min(), x.max()])  # only across the drives that were fitted
                ax.plot(ends, slope * ends + intercept, color=color, ls=line_style, label=f"{kind} fit: slope {slope:.2f}")
                print(f"{name} {kind} fit: slope {slope:.3f}, intercept {intercept:.3f} (log10 units)")
        x_measured = log10_points(field_points, "saturated_rms")[0]
        if x_measured.size > 1 and np.ptp(x_measured) == 0:
            title += "\n(same drive in every run)"
        omitted = len(field_points) - x_measured.size
        if omitted:
            print(f"{name}: omitted {omitted} point(s) with zero drive or rms (log undefined).")
        if ax.collections:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No points with positive |F| and rms", transform=ax.transAxes, ha="center", va="center")
        ax.set(xlabel=rf"$\log_{{10}} |{DRIVE_LABELS[name]}|$",
               ylabel=rf"$\log_{{10}}\langle\mathrm{{rms}}({AMPLITUDE_LABELS[name]})\rangle_t$", title=title)
        fig.suptitle(f"Saturated {LABELS[name]} against its drive{scanned}  (${LPERP_LABELS[args.lperp_mode]}$)")
        outputs.append(output.with_name(f"{output.stem}_{name}{output.suffix}"))
        finalize_figure(fig, output_path=outputs[-1], show=args.show, plt=plt)

    # Measured z-/z+ against its Eq. (73) estimate, on log axes with y = x.
    if args.zminus:
        zminus_output = output.with_name(f"{output.stem}_zminus{output.suffix}")
        write_summary_csv(zminus_points, zminus_output.with_suffix(".csv"))
        kept = [p for p in zminus_points if p["predicted_ratio"] > 0 and p["measured_ratio"] > 0]  # NaN fails too
        if len(kept) < len(zminus_points):
            print(f"zminus: omitted {len(zminus_points) - len(kept)} run(s) with invalid or zero ratios.")
        color = COLORS["z_minus"]
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        ax.set(xscale="log", yscale="log")
        if kept:
            x = np.array([p["predicted_ratio"] for p in kept])
            y = np.array([p["measured_ratio"] for p in kept])
            ax.scatter(x, y, color=color, s=45, zorder=3, label="runs")
            bounds = np.array([min(x.min(), y.min()) / 1.5, max(x.max(), y.max()) * 1.5])
            ax.plot(bounds, bounds, **REFERENCE_LINE, label=r"$y = x$")
            fit = fit_line(np.log10(x), np.log10(y))
            if fit is not None:
                slope, intercept = fit
                ends = np.array([x.min(), x.max()])
                ax.plot(ends, 10.0**intercept * ends**slope, color=color,
                        label=f"fit: slope {slope:.2f}, C = {10.0**intercept:.2g}")
                print(f"zminus fit: slope {slope:.3f}, C = {10.0**intercept:.3g} (y = C x^slope)")
            ax.set(xlim=bounds, ylim=bounds, aspect="equal")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No finite positive ratio pairs", transform=ax.transAxes, ha="center", va="center")
        ax.grid(which="both")
        ax.set(xlabel=r"estimate $\langle\ell_\perp |g|\,\mathrm{rms}(\delta\rho/\rho_0)/(z^+_{\rm rms})^2\rangle_t$",
               ylabel=r"measured $\langle z^-_{\rm rms}/z^+_{\rm rms}\rangle_t$", title=window_text)
        fig.suptitle(f"Reflected wave $z^-/z^+$ against Eq. (73){scanned}  (${LPERP_LABELS[args.lperp_mode]}$)")
        outputs.append(zminus_output)
        finalize_figure(fig, output_path=zminus_output, show=args.show, plt=plt)
    return outputs


if __name__ == "__main__":
    main()
