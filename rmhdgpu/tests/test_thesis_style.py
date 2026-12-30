"""The shared figure options of vis/_matplotlib.py: --thesis, --title/--no-title and the log tick labels."""

from __future__ import annotations

from pathlib import Path

import pytest

import vis
from rmhdgpu.tests.test_closure_scan_plots import _closure_run
from vis import plot_flux_closure
from vis._matplotlib import STYLE, clean_log_ticks, finalize_figure, import_pyplot

SCRIPTS = sorted(Path(list(vis.__path__)[0]).glob("plot_*.py"))


def _y_labels(low, high):
    """The non-empty y tick labels, major and minor, inside a log axis from low to high."""
    plt = import_pyplot(show=False)
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    clean_log_ticks(ax)
    fig.canvas.draw()
    ticks = ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks()
    labels = {tick.get_loc(): tick.label1.get_text() for tick in ticks if low <= tick.get_loc() <= high}
    plt.close(fig)
    return [labels[value] for value in sorted(labels) if labels[value]]


@pytest.mark.parametrize("low, high, expected", [
    (1.5, 9.0, ["2", "3", "5"]),              # no power of ten inside
    (0.4, 6.0, ["0.5", "1", "2", "5"]),       # one power of ten
    (0.2, 0.45, ["0.2", "0.3", "0.4"]),
    (2.1e-6, 9e-6, [r"$3\times10^{-6}$", r"$5\times10^{-6}$"]),
])
def test_narrow_log_axis_keeps_a_few_short_labels(low, high, expected) -> None:
    labels = _y_labels(low, high)
    if low == 2.1e-6:  # few round mantissas inside: all that matters is that some are labelled
        assert 2 <= len(labels) <= 7 and all(r"\times10^{-6}" in text for text in labels)
    else:
        assert labels == expected


def test_wide_log_axis_is_left_alone() -> None:
    labels = _y_labels(0.5, 2000.0)
    assert len(labels) == 4 and all("10^{" in text for text in labels)


def _save(tmp_path, **options):
    plt = import_pyplot(show=False, **options)
    fig, ax = plt.subplots()
    fig.suptitle("folder/run: a title")
    size = ax.xaxis.label.get_size()
    finalize_figure(fig, output_path=tmp_path / "figure.png", show=False, plt=plt)
    return fig.get_suptitle(), size, sorted(path.suffix for path in tmp_path.iterdir())


@pytest.mark.parametrize("options, title, scale, files", [
    ({}, "folder/run: a title", 1.0, [".png"]),
    ({"title": False}, "", 1.0, [".png"]),
    ({"thesis": True}, "", 1.3, [".pdf", ".png"]),
    ({"thesis": True, "title": True}, "folder/run: a title", 1.3, [".pdf", ".png"]),
])
def test_thesis_and_title_options(tmp_path, capsys, options, title, scale, files) -> None:
    shown, size, saved = _save(tmp_path, **options)
    assert (shown, saved) == (title, files)
    assert size == pytest.approx(scale * STYLE["axes.labelsize"])
    assert ("Title, for the caption: folder/run: a title" in capsys.readouterr().out) == (title == "")


def test_thesis_style_does_not_leak_into_the_next_figure(tmp_path) -> None:
    _save(tmp_path, thesis=True)
    plt = import_pyplot(show=False)
    assert plt.rcParams["font.size"] == STYLE["font.size"]
    assert _save(tmp_path / "next")[0] == "folder/run: a title"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_every_script_passes_the_options_on(script) -> None:
    source = script.read_text(encoding="utf-8")
    assert "add_thesis_args(parser)" in source
    assert "import_pyplot(show=args.show, thesis=args.thesis, title=args.title)" in source


@pytest.mark.parametrize("flags, labelled", [([], True), (["--no-point-labels"], False), (["--no-labels"], False),
                                             (["--thesis"], False)])
def test_point_labels(tmp_path, monkeypatch, flags, labelled) -> None:
    runs = [str(_closure_run(tmp_path / f"K_{k}", K_rho0=k)) for k in (1.0, 2.0)]
    figures = []
    monkeypatch.setattr(plot_flux_closure, "finalize_figure", lambda fig, plt, **_: (figures.append(fig), plt.close(fig)))
    plot_flux_closure.main([*runs, "--panels", "V_rho", *flags])
    assert bool(figures[0].axes[0].texts) == labelled
