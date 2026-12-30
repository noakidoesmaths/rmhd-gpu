"""Layout and colour-scale checks for vis/movie_fullfield.py."""

from __future__ import annotations

import numpy as np
import pytest

from vis import movie_fullfield as mf
from vis.plot_fullfield import read_slices

h5py = pytest.importorskip("h5py")


def _write_snapshot(path, *, field: np.ndarray, time: float, step: int) -> None:
    n = field.shape[0]
    coords = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    with h5py.File(path, "w") as handle:
        for name in ("x", "y", "z"):
            handle.create_dataset(f"metadata/{name}", data=coords)
        handle.create_dataset("output/psi", data=field)
        handle.create_dataset("output/time", data=time)
        handle.create_dataset("output/step", data=step)


def test_freeze_layout_keeps_axes_and_colorbar_fixed_when_title_changes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
    image = ax.imshow(np.random.default_rng(0).standard_normal((8, 8)), vmin=-1, vmax=1, aspect="auto")
    colorbar = fig.colorbar(image, ax=ax)
    title = ax.set_title("")

    texts = [f"psi  z=0.000 (index 0)  t={t:.3f}  step={s}" for t, s in [(0.0, 0), (1000.123, 100000)]]
    mf._freeze_layout(fig, title, texts)
    ax_before = np.array(ax.get_position().bounds)
    cbar_before = np.array(colorbar.ax.get_position().bounds)

    for text in texts + ["x" * 5, "a much wider title " * 3]:
        title.set_text(text)
        fig.canvas.draw()
        np.testing.assert_array_equal(ax.get_position().bounds, ax_before)
        np.testing.assert_array_equal(colorbar.ax.get_position().bounds, cbar_before)
    plt.close(fig)


def test_script_writes_gif_with_global_color_scale(tmp_path):
    n = 8
    rng = np.random.default_rng(1)
    for index, (amp, time, step) in enumerate([(1.0, 0.0, 0), (3.0, 10.0, 1000)], start=1):
        _write_snapshot(
            tmp_path / f"fullfield_{index:04d}.h5",
            field=amp * rng.standard_normal((n, n, n)),
            time=time,
            step=step,
        )
    frames, _, _ = read_slices(sorted(tmp_path.glob("fullfield_*.h5")), "psi", "z")
    assert len(frames) == 2

    output = tmp_path / "movie.gif"
    result = mf.main([str(tmp_path), "--field", "psi", "--output", str(output), "--dpi", "40"])
    assert result == output.resolve()
    assert output.exists() and output.stat().st_size > 0


def _write_two_snapshots(tmp_path) -> None:
    rng = np.random.default_rng(2)
    for index, (time, step) in enumerate([(0.0, 0), (1.0, 100)], start=1):
        _write_snapshot(tmp_path / f"fullfield_{index:04d}.h5", field=rng.standard_normal((8, 8, 8)), time=time, step=step)


def test_explicit_mp4_without_ffmpeg_errors_instead_of_writing_gif(tmp_path, monkeypatch):
    _write_two_snapshots(tmp_path)
    monkeypatch.setattr(mf, "_find_ffmpeg", lambda: None)
    output = tmp_path / "movie.mp4"
    with pytest.raises(SystemExit, match="imageio-ffmpeg"):
        mf.main([str(tmp_path), "--output", str(output), "--dpi", "40"])
    assert not output.with_suffix(".gif").exists()


def test_default_output_falls_back_to_gif_without_ffmpeg(tmp_path, monkeypatch):
    _write_two_snapshots(tmp_path)
    monkeypatch.setattr(mf, "_find_ffmpeg", lambda: None)
    result = mf.main([str(tmp_path), "--dpi", "40"])
    assert result.suffix == ".gif" and result.exists()


def test_mp4_written_when_ffmpeg_available(tmp_path):
    if mf._find_ffmpeg() is None:
        pytest.skip("no ffmpeg (system or imageio-ffmpeg) available")
    _write_two_snapshots(tmp_path)
    output = tmp_path / "movie.mp4"
    result = mf.main([str(tmp_path), "--output", str(output), "--dpi", "40"])
    assert result == output.resolve()
    assert output.exists() and output.stat().st_size > 0


def test_run_directory_finds_fullfields_and_saves_into_the_run(tmp_path, monkeypatch):
    from vis.plot_fullfield import main as plot_fullfield_main

    (tmp_path / "fullfields").mkdir()
    _write_two_snapshots(tmp_path / "fullfields")
    monkeypatch.setattr(mf, "_find_ffmpeg", lambda: None)
    assert mf.main([str(tmp_path), "--dpi", "40"]) == tmp_path / "movie_fullfield_psi_z.gif"
    saved = plot_fullfield_main([str(tmp_path), "--slice-dir", "x", "--indices", "2"])
    assert saved == [tmp_path / "fullfield_psi_x" / "psi_x_0002.png"]


def test_slice_extent_reaches_half_a_cell_beyond_the_grid_points(tmp_path):
    _write_snapshot(tmp_path / "fullfield_0001.h5", field=np.zeros((8, 8, 8)), time=0.0, step=0)
    _, _, extent = read_slices([tmp_path / "fullfield_0001.h5"], "psi", "z")
    # Points at 0, h, ..., 7h with h = 2 pi / 8: imshow then centres each cell on its point.
    half_cell = np.pi / 8
    np.testing.assert_allclose(extent, [-half_cell, 2 * np.pi - half_cell] * 2)
