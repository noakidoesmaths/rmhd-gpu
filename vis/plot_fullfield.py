"""2D slices of one field from the full-field snapshots, one figure per snapshot.

The slice is the plane through the middle of the box normal to `--slice-dir`
(or the plane `--slice-index` / nearest to `--slice-coordinate`). All figures
share one symmetric colour scale, so snapshots can be compared directly.

Reads `fullfields/fullfield_*.h5` and writes
RUN_DIRECTORY/fullfield_<field>_<slice-dir>/<field>_<slice-dir>_<snapshot>.png
unless `--output-dir` is given. The path can be the run directory, its
`fullfields/` folder or one snapshot file.

    python vis/plot_fullfield.py RUN_DIRECTORY --field omega --slice-dir z
    python vis/plot_fullfield.py RUN_DIRECTORY --field drho --slice-dir y --indices 12 120 --show

`find_snapshots` and `read_slices` are also used by vis/movie_fullfield.py.
"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, add_thesis_args, finalize_figure, import_pyplot, run_name
from vis.run_quantities import run_directory

AXES = {"x": 0, "y": 1, "z": 2}


def find_snapshots(path, indices=None):
    """The run directory and its snapshot files.

    `path` is one .h5 snapshot, or else the run directory, its fullfields/ or any
    other file inside it, which all give every snapshot of the run. `indices`
    keeps only the snapshots with these numbers (fullfield_0012.h5 is 12).
    """
    path = Path(path).expanduser().resolve()
    if path.suffix == ".h5" and path.is_file():
        snapshots = [path]
        folder = path.parent
    else:
        path = run_directory(path)
        folder = path / "fullfields" if (path / "fullfields").is_dir() else path
        snapshots = sorted(folder.glob("fullfield_*.h5"))
        if not snapshots:
            raise SystemExit(f"No full-field snapshot files were found in {folder}.")
    run_dir = folder.parent if folder.name == "fullfields" else folder

    if indices is not None:
        wanted = {f"fullfield_{index:04d}.h5" for index in indices}
        snapshots = [snapshot for snapshot in snapshots if snapshot.name in wanted]
        if not snapshots:
            raise SystemExit(f"Requested snapshot numbers were not present in {folder}.")
    return run_dir, snapshots


def read_slices(snapshots, field, slice_dir, slice_index=None, slice_coordinate=None):
    """One 2D slice of `field` from each snapshot.

    The plane is `slice_index`, else the one nearest `slice_coordinate`, else the
    middle of the box. Returns (frames, plane, extent): frames is a list of
    (snapshot number, time, step, slice) with the slice indexed (horizontal,
    vertical); plane is (index, coordinate) of the slice; extent is the imshow
    extent of the two remaining axes, in order. imshow draws one cell per grid
    point, so the extent reaches half a cell beyond the first and last points.
    """
    import h5py

    frames = []
    for snapshot in snapshots:
        with h5py.File(snapshot, "r") as handle:
            output = handle["output"]
            if field not in output:
                available = ", ".join(name for name in output if name not in ("time", "step"))
                raise SystemExit(f"Field {field!r} is not present in {snapshot}. Available: {available}.")
            if not frames:  # the grid is the same in every snapshot
                coords = {name: np.asarray(handle["metadata"][name]) for name in AXES}
                normal = coords[slice_dir]
                if slice_coordinate is not None:
                    index = int(np.argmin(np.abs(normal - slice_coordinate)))
                elif slice_index is not None:
                    if not 0 <= slice_index < len(normal):
                        raise SystemExit(f"slice index {slice_index} is out of range for axis of length {len(normal)}.")
                    index = slice_index
                else:
                    index = len(normal) // 2
            data = np.take(np.asarray(output[field]), index, axis=AXES[slice_dir])
            frames.append((snapshot.stem.split("_")[-1], float(np.asarray(output["time"])),
                           int(np.asarray(output["step"])), data))

    horizontal, vertical = [coords[name] for name in AXES if name != slice_dir]
    extent = []
    for points in (horizontal, vertical):
        half_cell = 0.5 * (points[1] - points[0]) if len(points) > 1 else 0.5
        extent += [float(points[0] - half_cell), float(points[-1] + half_cell)]
    return frames, (index, float(normal[index])), extent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory or any file inside it; one snapshot .h5 file gives only that snapshot.")
    parser.add_argument("--field", default="psi", help="Field to plot (e.g. psi, omega, z_plus, du_par, drho).")
    parser.add_argument("--slice-dir", choices=list(AXES), default="z", help="Axis normal to the slice.")
    parser.add_argument("--slice-index", type=int, help="Grid index of the slice (default: the middle).")
    parser.add_argument("--slice-coordinate", type=float, help="Slice at the grid plane nearest this coordinate.")
    parser.add_argument("--indices", nargs="+", type=int, metavar="N",
                        help="Only these snapshot numbers (fullfield_0012.h5 is 12).")
    parser.add_argument("--cmap", default="RdBu_r", help="Colour map (default: RdBu_r).")
    parser.add_argument("--output-dir", type=Path,
                        help="Folder for the figures; default: RUN_DIRECTORY/fullfield_<field>_<slice-dir>.")
    parser.add_argument("--show", action="store_true", help="Show the figures after saving (e.g. in Spyder).")
    add_thesis_args(parser)
    args = parser.parse_args(argv)

    run_dir, snapshots = find_snapshots(args.run_dir, args.indices)
    output_dir = (args.output_dir or run_dir / f"fullfield_{args.field}_{args.slice_dir}").expanduser().resolve()
    frames, (slice_index, slice_coordinate), extent = read_slices(
        snapshots, args.field, args.slice_dir, args.slice_index, args.slice_coordinate)
    xlabel, ylabel = [name for name in AXES if name != args.slice_dir]

    # One symmetric colour scale for every snapshot.
    vmax = max(float(np.max(np.abs(data))) for *_, data in frames) or 1.0
    field_label = LABELS.get(args.field, args.field)

    plt = import_pyplot(show=args.show, thesis=args.thesis, title=args.title)
    saved = []
    for number, time, step, data in frames:
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        image = ax.imshow(data.T, origin="lower", cmap=args.cmap, vmin=-vmax, vmax=vmax, extent=extent, aspect="auto")
        fig.colorbar(image, ax=ax, label=field_label)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(False)  # no grid over a colour map
        fig.suptitle(f"{run_name(run_dir)}: {field_label} at {args.slice_dir} = {slice_coordinate:.3g} "
                     f"(index {slice_index}), t = {time:.3f}, step {step}")
        output = output_dir / f"{args.field}_{args.slice_dir}_{number}.png"
        finalize_figure(fig, output_path=output, show=args.show, plt=plt)
        saved.append(output)
    return saved


if __name__ == "__main__":
    main()
