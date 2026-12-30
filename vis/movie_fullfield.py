"""Movie of a 2D slice of one field through all the full-field snapshots.

The slice is chosen as in vis/plot_fullfield.py (the middle plane normal to
`--slice-dir` by default). The colour scale is fixed over all frames, so
frames can be compared; it is symmetric about zero unless `--no-symmetric`.

Reads `fullfields/fullfield_*.h5` in snapshot order and writes
RUN_DIRECTORY/movie_fullfield_<field>_<slice-dir>.mp4 unless `--output` is
given. The path can be the run directory, its `fullfields/` folder or one
snapshot file.

    python vis/movie_fullfield.py RUN_DIRECTORY --field psi
    python vis/movie_fullfield.py RUN_DIRECTORY --field omega --slice-dir z --fps 15 --output omega.mp4

The format follows the `--output` extension: `.mp4` or `.gif` (matplotlib's
Pillow writer). MP4 needs ffmpeg: `ffmpeg` on PATH if there is one, else the
static binary of the `imageio-ffmpeg` pip package. On clusters without a
system ffmpeg (e.g. Aoraki) install that once into the env:

    python -m pip install imageio-ffmpeg

Without `--output`, a `.gif` is written instead (with a warning) when no
ffmpeg can be found. An explicit `--output something.mp4` never silently turns
into a GIF.
"""

import argparse
import shutil
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vis._matplotlib import LABELS, import_pyplot, run_name
from vis.plot_fullfield import AXES, find_snapshots, read_slices

FFMPEG_HINT = ("Install one with `python -m pip install imageio-ffmpeg` (or "
               "`conda install -c conda-forge ffmpeg`) in the active environment.")


def _find_ffmpeg():
    """A usable ffmpeg executable, or None.

    First matplotlib's `animation.ffmpeg_path` or `ffmpeg` on PATH, then the
    static binary of the optional `imageio-ffmpeg` package.
    """
    import matplotlib

    found = shutil.which(matplotlib.rcParams["animation.ffmpeg_path"]) or shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # not installed, or a broken install
        return None


def _freeze_layout(fig, title, title_texts):
    """Lock the axes and colour bar in place so they do not jiggle between frames.

    Constrained layout re-solves on every draw, and the frame title (t, step)
    changes width from frame to frame. Lay the figure out once with the widest
    title, then switch the layout engine off.
    """
    title.set_text(max(title_texts, key=len))
    fig.canvas.draw()
    fig.set_layout_engine("none")
    title.set_text("")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory or any file inside it; one snapshot .h5 file gives only that snapshot.")
    parser.add_argument("--field", default="psi", help="Field to animate (e.g. psi, omega, z_plus, du_par, drho).")
    parser.add_argument("--slice-dir", choices=list(AXES), default="z", help="Axis normal to the slice.")
    parser.add_argument("--slice-index", type=int, help="Grid index of the slice (default: the middle).")
    parser.add_argument("--slice-coordinate", type=float, help="Slice at the grid plane nearest this coordinate.")
    parser.add_argument("--indices", nargs="+", type=int, metavar="N",
                        help="Only these snapshot numbers (fullfield_0012.h5 is 12).")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second (default: 12).")
    parser.add_argument("--dpi", type=int, default=140, help="Resolution in dots per inch (default: 140).")
    parser.add_argument("--cmap", default="RdBu_r", help="Colour map (default: RdBu_r).")
    parser.add_argument("--symmetric", action="store_true", default=True,
                        help="Colour scale symmetric about zero (the default).")
    parser.add_argument("--no-symmetric", dest="symmetric", action="store_false",
                        help="Colour scale from the data minimum to maximum instead.")
    parser.add_argument("--output", type=Path,
                        help="Movie path, .mp4 or .gif; default: RUN_DIRECTORY/movie_fullfield_<field>_<slice-dir>.mp4.")
    parser.add_argument("--show", action="store_true", help="Show the animation after saving.")
    args = parser.parse_args(argv)

    run_dir, snapshots = find_snapshots(args.run_dir, args.indices)
    output = (args.output or run_dir / f"movie_fullfield_{args.field}_{args.slice_dir}.mp4").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    plt = import_pyplot(show=args.show)
    import matplotlib
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    # The writer: Pillow for a GIF, ffmpeg for anything else. Without ffmpeg the
    # default output falls back to a GIF, but an explicit --output is an error.
    ffmpeg = None if output.suffix.lower() == ".gif" else _find_ffmpeg()
    if output.suffix.lower() != ".gif" and ffmpeg is None:
        if args.output is not None:
            raise SystemExit(f"Cannot write {output.name}: no ffmpeg executable found. {FFMPEG_HINT}")
        output = output.with_suffix(".gif")
        print(f"WARNING: no ffmpeg found; writing an animated GIF instead. {FFMPEG_HINT}")
    if ffmpeg is None:
        writer = PillowWriter(fps=args.fps)
    else:
        matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg
        writer = FFMpegWriter(fps=args.fps, bitrate=-1)

    frames, (slice_index, slice_coordinate), extent = read_slices(
        snapshots, args.field, args.slice_dir, args.slice_index, args.slice_coordinate)
    xlabel, ylabel = [name for name in AXES if name != args.slice_dir]

    # One colour scale for all frames.
    if args.symmetric:
        vmax = max(float(np.max(np.abs(data))) for *_, data in frames) or 1.0
        vmin = -vmax
    else:
        vmin = min(float(np.min(data)) for *_, data in frames)
        vmax = max(float(np.max(data)) for *_, data in frames)
        if vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0

    field_label = LABELS.get(args.field, args.field)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    image = ax.imshow(frames[0][3].T, origin="lower", cmap=args.cmap, vmin=vmin, vmax=vmax,
                      extent=extent, aspect="auto")
    fig.colorbar(image, ax=ax, label=field_label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(False)  # no grid over a colour map
    fig.suptitle(f"{run_name(run_dir)}: {field_label} at {args.slice_dir} = {slice_coordinate:.3g} (index {slice_index})")
    title = ax.set_title("")
    title_texts = [f"t = {time:.3f}, step {step}" for _, time, step, _ in frames]
    _freeze_layout(fig, title, title_texts)

    def update(frame_index):
        image.set_data(frames[frame_index][3].T)
        title.set_text(title_texts[frame_index])
        return image, title

    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / args.fps, blit=False)
    animation.save(str(output), writer=writer, dpi=args.dpi)
    print(f"Saved {output} ({len(frames)} frames)")
    if args.show:
        plt.show()
    plt.close(fig)
    return output


if __name__ == "__main__":
    main()
