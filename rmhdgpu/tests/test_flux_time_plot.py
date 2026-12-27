"""Small analytic checks for vis/plot_flux_time.py, on the run used in test_flux_closure_plot."""

import numpy as np
import pytest

from rmhdgpu.tests.test_flux_closure_plot import BASE_COLUMNS, F_PSI, F_RHO, write_run
from vis import plot_flux_time


@pytest.fixture
def figures(monkeypatch):
    """Keep the figures that main() would save."""
    kept = []
    monkeypatch.setattr(plot_flux_time, "finalize_figure", lambda fig, **kwargs: kept.append(fig))
    return kept


def test_curves_estimates_and_window_means(tmp_path, figures):
    v_rho, v_psi = [-0.01, -0.02, -0.03, -0.05], [0.0, 0.01, -0.01, 0.03]
    run_dir = write_run(tmp_path / "run", {**BASE_COLUMNS, "V_rho_x": v_rho, "V_psi_x": v_psi})
    output = plot_flux_time.main([str(run_dir / "scalar_diagnostics.csv"), "--tmin", "2"])
    assert output == run_dir.resolve() / "flux_time.png"

    ax_rho, ax_psi, _ = figures[0].axes
    for ax, measured, drive, mean in ((ax_rho, v_rho, F_RHO, "-0.04"), (ax_psi, v_psi, F_PSI, "0.01")):
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 1, 2, 3])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), measured)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), 0.125 * drive)  # eta_turb = 1/8
        assert ax.lines[0].get_label() == f"measured, mean {mean}"  # t = 2 and 3 only


def test_average_groups_saved_times(tmp_path, figures):
    run_dir = write_run(tmp_path / "run", {**BASE_COLUMNS, "V_rho_x": [1, 3, 5, 9], "V_psi_x": [0] * 4})
    plot_flux_time.main([str(run_dir), "--average", "3"])
    line = figures[0].axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), [1, 3])  # The last group has one time.
    np.testing.assert_allclose(line.get_ydata(), [3, 9])


def test_parts_of_v_psi_have_their_own_panel_and_estimates(tmp_path, figures):
    parts = {"V_psi_x_db_par": [3, 4, 5, 6], "V_psi_x_du_par": [-2, -3, -4, -5]}
    run_dir = write_run(tmp_path / "run", {**BASE_COLUMNS, "V_rho_x": [0] * 4, "V_psi_x": [1] * 4, **parts})
    plot_flux_time.main([str(run_dir)])
    lines = figures[0].axes[2].lines
    np.testing.assert_allclose(lines[0].get_ydata(), parts["V_psi_x_db_par"])
    np.testing.assert_allclose(lines[1].get_ydata(), 0.125 * 0.75 * 0.2)  # eta_turb alpha F_B
    np.testing.assert_allclose(lines[2].get_ydata(), parts["V_psi_x_du_par"])
    np.testing.assert_allclose(lines[3].get_ydata(), 0.125 * -0.1)  # eta_turb F_u


def test_missing_flux_is_named(tmp_path, figures):
    run_dir = write_run(tmp_path / "run", BASE_COLUMNS, g=0.0)
    plot_flux_time.main([str(run_dir)])
    ax_rho, ax_psi, ax_parts = figures[0].axes
    assert all("was not saved" in ax.texts[0].get_text() for ax in (ax_rho, ax_psi))
    assert "cannot be recovered" in ax_parts.texts[0].get_text()


def test_isotropic_eta_turb_option(tmp_path, figures):
    run_dir = write_run(tmp_path / "run", {**BASE_COLUMNS, "V_rho_x": [0] * 4, "V_psi_x": [0] * 4})
    plot_flux_time.main([str(run_dir), "--eta-turb", "isotropic"])
    # z+ l_perp / 4 = 1/4, against 1/8 with the measured z+_x.
    np.testing.assert_allclose(figures[0].axes[0].lines[1].get_ydata(), 0.25 * F_RHO)
