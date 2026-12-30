"""Energy at k = 0 along one wavenumber axis, against energy at k != 0, in time.

`--axis` picks the split. Every Fourier mode is counted, whatever its other
wavenumbers (in particular every k_par):

    kx     kx = 0 means no variation along x, the direction of the background
           gradients.
    ky     ky = 0 counts every k_par, so a forced ky = 0 wave such as mode
           (kx, ky, kz) = (2, 0, 1) is part of ky = 0. (For the split inside
           the k_par = 0 plane only, use `plot_kpar0_energy.py`.)
    kperp  k_perp = 0 means kx = ky = 0: the part of a field that depends on
           z only, i.e. its (x, y)-averaged profile <f>(z). z+ and z- have no
           energy there, because their energy is k_perp^2 |phi -+ psi|^2, so
           the right panel shows only du_par, db_par and drho.

Left panel: the share of the total energy at k = 0 and at k != 0.
Right panel: the share of each field's own energy that sits at k = 0.

Reads the `E_<axis>0_*` and `E_<axis>n0_*` columns of `scalar_diagnostics.csv`
(e.g. `E_kx0_drho`, `E_kxn0_drho`; see `rmhdgpu/diagnostics/kz0_sectors.py`).
Runs made before those columns existed are summed from their `fullfields/`
snapshots instead, which is slower and only has one point per snapshot;
`--every` then skips snapshots.

    python vis/plot_k0_energy.py RUN_DIRECTORY --axis ky
    python vis/plot_k0_energy.py RUN_DIRECTORY --axis kx --exclude-fields z_plus --show
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vis._matplotlib import COLORS, LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis._snapshots import sector_columns_from_snapshots
from vis.run_quantities import read_columns, run_directory, safe_divide

FIELDS = ("z_plus", "z_minus", "du_par", "db_par", "drho")
COMPRESSIVE_FIELDS = ("du_par", "db_par", "drho")  # the only fields with energy at k_perp = 0
SYMBOLS = {"kx": r"k_x", "ky": r"k_y", "kperp": r"k_\perp"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory, or any file inside it.")
    parser.add_argument("--axis", choices=SYMBOLS, required=True, help="Split at kx = 0, ky = 0 or k_perp = 0.")
    parser.add_argument("--exclude-fields", nargs="+", choices=FIELDS, default=[], metavar="FIELD",
                        help="Leave these fields out of the total in the left panel, e.g. the forced z_plus.")
    parser.add_argument("--every", type=int, default=1,
                        help="For runs without the CSV columns: use every Nth snapshot (default: all).")
    parser.add_argument("--output", type=Path, help="Image path; default: RUN_DIRECTORY/<axis>0_energy.png.")
    parser.add_argument("--show", action="store_true", help="Show the figure after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir = run_directory(args.run_dir)
    axis, k = args.axis, SYMBOLS[args.axis]
    output = (args.output or run_dir / f"{axis}0_energy.png").expanduser().resolve()

    # Read the k = 0 and k != 0 energies: from the CSV if it has them, else from the snapshots.
    csv_path = run_dir / "scalar_diagnostics.csv"
    try:
        columns = read_columns(csv_path) if csv_path.is_file() else {}
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if f"E_{axis}0_drho" not in columns:
        if not any((run_dir / "fullfields").glob("fullfield_*.h5")):
            raise SystemExit(f"{run_dir} has no E_{axis}0_* columns in scalar_diagnostics.csv and no "
                             "fullfield snapshots to sum instead; nothing to plot.")
        columns = sector_columns_from_snapshots(run_dir, every=max(1, args.every))
    time = columns["time"]

    # Total energy at k = 0 and at k != 0. z+ and z- together are the Alfvenic
    # energy (u_perp + b_perp), so the five fields add up to total_energy.
    kept = [field for field in FIELDS if field not in args.exclude_fields]
    if not kept:
        raise SystemExit("--exclude-fields removed every field; nothing left to total.")
    at_zero = sum(columns[f"E_{axis}0_{field}"] for field in kept)
    not_zero = sum(columns[f"E_{axis}n0_{field}"] for field in kept)
    total = at_zero + not_zero

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    fig, (ax_total, ax_share) = plt.subplots(1, 2, figsize=(12.5, 5))

    # Left: share of the total energy at k != 0 and at k = 0.
    ax_total.stackplot(time, safe_divide(not_zero, total), safe_divide(at_zero, total),
                       labels=[rf"${k} \neq 0$", rf"${k} = 0$"], colors=["0.65", "tab:blue"])
    excluded = ", ".join(LABELS[field] for field in args.exclude_fields)
    ax_total.set(xlabel="time", ylabel="fraction of total energy", ylim=(0, 1),
                 title="Where the total energy sits" + (f" (without {excluded})" if excluded else ""))
    ax_total.legend(loc="lower left")

    # Right: share of each field's own energy at k = 0 (z± have none at k_perp = 0).
    for field in COMPRESSIVE_FIELDS if axis == "kperp" else FIELDS:
        field_zero = columns[f"E_{axis}0_{field}"]
        field_not_zero = columns[f"E_{axis}n0_{field}"]
        ax_share.plot(time, safe_divide(field_zero, field_zero + field_not_zero),
                      color=COLORS[field], label=LABELS[field])
    ax_share.set(xlabel="time", ylabel="fraction of the field's energy", title=rf"Share of each field at ${k} = 0$")
    if axis == "kperp":
        ax_share.set_ylim(bottom=0)  # the k_perp = 0 shares are small; let them fill the panel
    else:
        ax_share.set_ylim(0, 1.02)
    ax_share.legend()

    fig.suptitle(rf"{run_name(run_dir)}: energy at ${k} = 0$ and ${k} \neq 0$ (all $k_\parallel$)")
    finalize_figure(fig, output_path=output, show=args.show, plt=plt)
    return output


if __name__ == "__main__":
    main()
