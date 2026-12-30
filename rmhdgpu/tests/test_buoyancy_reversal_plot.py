"""The sign reversal of the buoyancy power: vis/plot_buoyancy_reversal.py."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from rmhdgpu.diagnostics.compressive_channels import background_drives
from rmhdgpu.tests.test_net_heating_plot import _write_synthetic_run
from vis import plot_buoyancy_reversal
from vis.plot_buoyancy_reversal import neutral_gradient, reversal_bracket
from vis.run_quantities import load_parameters

NEUTRAL = 0.1 / 1.1  # g / (vA^2 + cs^2) of the synthetic runs


def _runs(tmp_path, gradients):
    """Runs whose buoyancy power is exactly linear in K_rho0 and zero at the neutral gradient."""
    return [str(_write_synthetic_run(tmp_path / f"K_{k}", K_rho0=k, q_dcf=0.01 * (k - NEUTRAL))) for k in gradients]


@pytest.mark.parametrize("K_p0", [0.0, 1.0])
def test_neutral_gradient_is_where_the_density_drive_vanishes(tmp_path, K_p0) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=NEUTRAL, K_p0=K_p0)
    p = load_parameters(run_dir)
    assert neutral_gradient(p) == pytest.approx(NEUTRAL)
    assert background_drives(p)["drho"] == pytest.approx(0.0, abs=1e-14)


def test_reversal_bracket() -> None:
    err = [0.1, 0.1, 0.1]
    assert reversal_bracket([2.0, -2.0, 0.5], [-1.5, 2.5, 1.0], err) == (0.5, 2.0)
    assert reversal_bracket([2.0, -2.0, 0.5], [-1.5, 2.5, 0.15], err) == (-2.0, 2.0)  # 0.15 +- 0.1 has no known sign
    assert reversal_bracket([-1.0, 1.0], [-1.0, 1.0], [np.nan] * 2) == (-1.0, 1.0)    # g < 0, no error bars
    assert reversal_bracket([1.0, 2.0], [-1.0, -2.0], err) is None                    # one sign only
    assert reversal_bracket([0.0, 1.0, 2.0], [1.0, -1.0, 1.0], err) is None           # signs overlap


def test_scan_finds_the_neutral_gradient(tmp_path, monkeypatch, capsys) -> None:
    figures = []
    monkeypatch.setattr(plot_buoyancy_reversal, "finalize_figure", lambda fig, **_: figures.append(fig))
    output = plot_buoyancy_reversal.main(_runs(tmp_path, [-2.0, -0.5, 0.5, 2.0]))
    assert output == (tmp_path / "buoyancy_reversal_scan.png").resolve()
    assert "between K_rho0 = -0.5 and 0.5; predicted 0.0909 is inside" in capsys.readouterr().out

    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        assert float(row["buoyancy"]) == pytest.approx(-0.01 * (float(row["K_rho0"]) - NEUTRAL))
        assert float(row["dissipation"]) == pytest.approx(-0.015)
        assert row["unsteady"] == "False"
        assert float(row["forcing"]) == 0.0  # no forcing column: an unforced run

    # Panel (b): a linear, symmetric dependence puts both sides on one line of slope 1.
    ax_size = figures[0].axes[1]
    points = np.concatenate([np.column_stack(c.lines[0].get_data()) for c in ax_size.containers])
    assert len(points) == 4
    ratio = points[:, 1] / points[:, 0]
    np.testing.assert_allclose(ratio, ratio[0])


def test_two_runs_give_columns_with_common_scales(tmp_path, monkeypatch) -> None:
    figures = []
    monkeypatch.setattr(plot_buoyancy_reversal, "finalize_figure", lambda fig, **_: figures.append(fig))
    output = plot_buoyancy_reversal.main([*_runs(tmp_path, [2.0, -2.0]), "--average", "4"])
    assert output.name == "buoyancy_reversal_time.png"
    axes = np.array(figures[0].axes).reshape(3, 2)
    for left, right in axes:
        assert left.get_ylim() == right.get_ylim()
    np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), -0.01 * (2.0 - NEUTRAL))
    np.testing.assert_allclose(axes[0, 1].lines[0].get_ydata(), 0.01 * (2.0 + NEUTRAL))


def test_scan_without_gravity_or_with_too_few_runs(tmp_path) -> None:
    run = str(_write_synthetic_run(tmp_path / "g0", g=0.0, K_rho0=1.0, q_dcf=0.0, refl_z_minus=0.0))
    assert plot_buoyancy_reversal.main([run]).is_file()
    with pytest.raises(SystemExit):
        plot_buoyancy_reversal.main([run, "--figure", "time"])


def test_drifting_run_is_marked_unsteady(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "drift", K_rho0=1.0)
    path = run_dir / "scalar_diagnostics.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["w_plus"] = 1.0 + 0.01 * float(row["time"])  # d_t W+ = 0.01, dissipation = 0.015
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = plot_buoyancy_reversal.main([str(run_dir)])
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert float(row["dW_plus_dt"]) == pytest.approx(0.01)
    assert row["unsteady"] == "True"


@pytest.mark.parametrize("name, value", [("", ""), (",w_plus_rhs_forcing", ",0.0")])  # missing, or saved as zeros
def test_unsaved_forcing_of_a_forced_run_is_unknown_not_zero(tmp_path, name, value) -> None:
    run_dir = _write_synthetic_run(tmp_path / "old", K_rho0=1.0)
    path = run_dir / "scalar_diagnostics.csv"
    header, *lines = path.read_text(encoding="utf-8").split()
    path.write_text("\n".join([header + ",total_energy_rhs_forcing" + name, *(line + ",0.02" + value for line in lines)]) + "\n",
                    encoding="utf-8")
    output = plot_buoyancy_reversal.main([str(run_dir)])
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert row["forcing"] == "nan"
    assert row["unsteady"] == "False"


def test_wrong_sign_is_drawn_grey(tmp_path, monkeypatch) -> None:
    figures = []
    monkeypatch.setattr(plot_buoyancy_reversal, "finalize_figure", lambda fig, **_: figures.append(fig))
    good = _write_synthetic_run(tmp_path / "good", K_rho0=2.0, q_dcf=0.01)   # stable, drains z+
    wrong = _write_synthetic_run(tmp_path / "wrong", K_rho0=1.0, q_dcf=-0.01)  # stable, but feeds z+
    plot_buoyancy_reversal.main([str(good), str(wrong), "--figure", "scan"])
    colors = {c.lines[0].get_xdata()[0]: c.lines[0].get_color() for c in figures[0].axes[1].containers}
    assert colors[2.0 - NEUTRAL] == plot_buoyancy_reversal.COLORS["buoyancy"]
    assert colors[1.0 - NEUTRAL] == plot_buoyancy_reversal.WRONG_SIGN_COLOR
