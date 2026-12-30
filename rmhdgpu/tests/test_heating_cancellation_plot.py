"""The DCF-ACR cancellation plots: vis/plot_heating_cancellation.py and vis/plot_dcf_acr_balance.py."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from rmhdgpu.tests.test_net_heating_plot import _write_synthetic_run
from vis import plot_dcf_acr_balance, plot_heating_cancellation
from vis.plot_heating_cancellation import cancellation


def test_cancellation_limits() -> None:
    assert cancellation(2.0, -2.0, 1.0) == (0.0, False)   # exact cancellation
    assert cancellation(2.0, 0.0, 1.0) == (1.0, False)    # one channel only
    assert cancellation(-2.0, -1.0, 1.0) == (1.0, False)  # same sign
    assert cancellation(-3.0, 1.0, 1.0) == (0.5, False)   # the sign of the gradient does not matter
    assert cancellation(0.02, -0.01, 1.0)[1]              # both small against Q_CCR
    assert not cancellation(0.02, -0.01, 1.0, min_fraction=0.01)[1]
    eps, flagged = cancellation(0.0, 0.0, 1.0)
    assert np.isnan(eps) and flagged


def test_scan_over_both_gradient_signs(tmp_path) -> None:
    runs = [
        _write_synthetic_run(tmp_path / "positive", K_rho0=1.0),
        _write_synthetic_run(tmp_path / "negative", K_rho0=-1.0, q_dcf=-0.008, v_psi_x=-0.04),
        _write_synthetic_run(tmp_path / "small", K_rho0=0.1, q_ccr=1.0),
        _write_synthetic_run(tmp_path / "no_gravity", K_rho0=3.0, g=0.0, q_dcf=0.0, refl_z_minus=0.0),
    ]
    output = plot_heating_cancellation.main([str(run) for run in runs])
    assert output == (tmp_path / "heating_cancellation.png").resolve()
    assert output.is_file()

    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        positive, negative, small, no_gravity = csv.DictReader(handle)
    # Q_ACR = Y_B + Y_g = 0.004 + (-Q_DCF + 0.0005), so the residual is 0.0045 for either sign.
    assert float(positive["Q_ACR"]) == pytest.approx(-0.0035)
    assert float(positive["eps_cancel"]) == pytest.approx(0.0045 / 0.0115)
    assert float(negative["Q_ACR"]) == pytest.approx(0.0125)
    assert float(negative["Q_residual"]) == pytest.approx(0.0045)
    assert float(negative["eps_cancel"]) == pytest.approx(0.0045 / 0.0205)
    assert [run["flagged"] for run in (positive, negative, small, no_gravity)] == ["False", "False", "True", "True"]
    assert no_gravity["eps_cancel"] == "nan"


@pytest.mark.parametrize("average", [1, 4])
def test_balance_of_one_run(tmp_path, monkeypatch, average) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run")
    figures = []
    monkeypatch.setattr(plot_dcf_acr_balance, "finalize_figure", lambda fig, **_: figures.append(fig))
    output = plot_dcf_acr_balance.main([str(run_dir), "--average", str(average)])

    # Constant rates: Q_DCF = 0.008 and Q_ACR = -0.0035, whatever the merging.
    ax_rates, ax_residual, ax_scatter = figures[0].axes[:3]
    np.testing.assert_allclose(ax_rates.lines[0].get_ydata(), 0.008)
    np.testing.assert_allclose(ax_rates.lines[1].get_ydata(), 0.0035)
    np.testing.assert_allclose(ax_residual.lines[0].get_ydata(), 0.0045)
    np.testing.assert_allclose(ax_scatter.collections[0].get_offsets()[0], [0.008, 0.0035])
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert float(row["eps_cancel"]) == pytest.approx(0.0045 / 0.0115)
    assert row["correlation"] == "nan"  # constant rates have no correlation
