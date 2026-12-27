"""Small analytic checks for vis/plot_flux_spectra.py and the flux figures of vis/plot_spectra.py."""

import csv

import numpy as np
import pytest

from rmhdgpu.tests.test_flux_closure_plot import BASE_COLUMNS, write_run
from vis import plot_flux_spectra, plot_spectra

KPERP = [0.5, 1.5, 2.5, 3.5]
# One factor per saved time: the window is t = 2, 3, so the mean factor is 2.
FACTORS = {0.0: 100.0, 1.0: 100.0, 2.0: 1.0, 3.0: 3.0}
SPECTRA = {"V_rho_x": [0, -3, -1, 0], "V_psi_x_db_par": [0, 2, 1, 0], "V_psi_x_du_par": [0, -2, 1, 0]}


def write_flux_run(run_dir, spectra=SPECTRA):
    write_run(run_dir, {**BASE_COLUMNS, "l_perp_plus": [0.25] * 4})
    with (run_dir / "spectra.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "step", "quantity", "kperp", "value"])
        for time, factor in FACTORS.items():
            for name, values in spectra.items():
                writer.writerows([time, 0, name, k, factor * value] for k, value in zip(KPERP, values))
    return run_dir


@pytest.fixture
def figures(monkeypatch):
    """Keep the figures that main() would save."""
    kept = []
    for script in (plot_flux_spectra, plot_spectra):
        monkeypatch.setattr(script, "finalize_figure", lambda fig, **kwargs: kept.append(fig))
    return kept


def test_window_mean_and_running_totals(tmp_path, figures):
    run_dir = write_flux_run(tmp_path / "run")
    output = plot_flux_spectra.main([str(run_dir / "spectra.csv")])
    assert output == run_dir.resolve() / "flux_spectra.png"

    ax_rho, ax_psi, ax_rho_sum, ax_psi_sum = figures[0].axes
    np.testing.assert_allclose(ax_rho.lines[0].get_ydata(), [0, -6, -2, 0])
    np.testing.assert_allclose(ax_rho_sum.lines[0].get_xdata(), [1, 2, 3, 4])  # upper shell edges
    np.testing.assert_allclose(ax_rho_sum.lines[0].get_ydata(), [0, 0.75, 1, 1])
    np.testing.assert_allclose(ax_psi.lines[2].get_ydata(), [0, 0, 4, 0])  # the parts cancel at 1.5
    np.testing.assert_allclose(ax_psi_sum.lines[0].get_ydata(), [0, 4, 6, 6])
    # 1/l_perp: <k_perp> = 2 and 1/<1/k_perp> = 4.
    vertical = [line.get_xdata()[0] for line in ax_rho.lines if len(set(line.get_xdata())) == 1]
    np.testing.assert_allclose(vertical, [2, 4])


def test_run_without_flux_spectra_is_an_error(tmp_path, capsys):
    run_dir = write_flux_run(tmp_path / "run", {"z_plus": [0, 1, 1, 0]})
    with pytest.raises(SystemExit):
        plot_flux_spectra.main([str(run_dir)])
    assert "no flux spectra" in capsys.readouterr().err


def test_plot_spectra_keeps_negative_fluxes(tmp_path, figures):
    run_dir = write_flux_run(tmp_path / "run")
    plot_spectra.main([str(run_dir), "--quantities", "V_rho_x"])
    ax = figures[0].axes[0]
    assert ax.get_yscale() == "linear"
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [0, -9, -3, 0])
