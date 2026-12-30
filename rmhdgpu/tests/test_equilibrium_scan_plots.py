"""Scan axes shared by the multi-run plots, and the plots built on them.

vis/run_quantities.scan_values, and plot_flux_closure (--x, V/eta_turb panels), plot_heating_cancellation
(--x, --relative-residual), plot_flux_decomposition, plot_equilibrium_comparison and plot_closure_summary.
"""

from __future__ import annotations

import numpy as np
import pytest

from rmhdgpu.tests.test_closure_scan_plots import NEUTRAL, _closure_run, _read, _set_columns
from rmhdgpu.tests.test_net_heating_plot import _write_synthetic_run
from vis import (
    plot_closure_summary, plot_equilibrium_comparison, plot_flux_closure, plot_flux_decomposition,
    plot_heating_cancellation,
)
from vis.run_quantities import SCAN_LABELS, equilibrium_kind, load_parameters, load_run, scan_values

PRESSURE_K_P0 = 5.0 / 3.0  # g = vA^2 chi K_p0/gamma with g = 0.1, chi = 0.1: K_b0 = 0


@pytest.fixture
def keep_figures(monkeypatch):
    """Keep each script's figure instead of saving it."""
    figures = []
    for module in (plot_flux_closure, plot_heating_cancellation, plot_flux_decomposition,
                   plot_equilibrium_comparison, plot_closure_summary):
        monkeypatch.setattr(module, "finalize_figure", lambda fig, plt, **_: (figures.append(fig), plt.close(fig)))
    return figures


def _scan_run(run_dir, *, factor=1.0, v1=0.03, v2=-0.02, **kwargs):
    """A run at `factor` times its closure, with every column the scan plots read and a chosen V_psi split."""
    _closure_run(run_dir, factor=factor, **kwargs)
    return _set_columns(run_dir, V_psi_x=v1 + v2, V_psi_x_db_par=v1, V_psi_x_du_par=v2, du_par_rms=1.0, db_par_rms=1.0)


@pytest.mark.parametrize("K_p0, f_b, kind", [
    (0.0, 1.0, "magnetic"), (PRESSURE_K_P0, 0.0, "pressure"), (0.09434, 0.94340, "mixed"), (0.8, 0.52, "mixed")])
def test_support_classes(tmp_path, K_p0, f_b, kind) -> None:
    run = load_run(_closure_run(tmp_path / "run", K_p0=K_p0, K_rho0=2.0), fields=())
    values = scan_values(run, np.ones(run.times.size, dtype=bool))
    assert set(values) == set(SCAN_LABELS)
    assert values["f_B"] == pytest.approx(f_b, abs=1e-4)
    assert equilibrium_kind(run.p) == kind
    assert values["N2"] == pytest.approx(-0.1 * values["F_rho"]) == pytest.approx(0.1 * (2.0 - NEUTRAL))
    assert values["Ws_over_Wplus"] == pytest.approx(0.5)
    assert values["zminus_over_zplus"] == pytest.approx(run.z_ratio[0])


def test_support_is_undefined_without_gravity(tmp_path) -> None:
    p = load_parameters(_write_synthetic_run(tmp_path / "g0", g=0.0))
    assert equilibrium_kind(p) == "no gravity"


def test_flux_over_eta_stays_finite_through_a_reversal(tmp_path, keep_figures) -> None:
    gradients = (NEUTRAL + 1.0, NEUTRAL, NEUTRAL - 1.0)  # F_rho = -1, 0, 1
    runs = [str(_scan_run(tmp_path / f"run_{i}", factor=1.5, K_rho0=k)) for i, k in enumerate(gradients)]
    output = plot_flux_closure.main([*runs, "--x", "F_rho", "--blocks", "2",
                                     "--panels", "V_rho_over_eta", "V_psi_over_eta"])
    ax_rho, ax_psi = keep_figures[0].axes
    np.testing.assert_allclose(ax_rho.lines[0].get_xdata(), [-1.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(ax_rho.lines[0].get_ydata(), [-1.5, 0.0, 1.5], atol=1e-12)
    np.testing.assert_allclose(ax_rho.collections[0].get_segments()[0][:, 1], -1.5)  # steady: no error
    assert ax_rho.get_yscale() == ax_rho.get_xscale() == ax_psi.get_yscale() == "linear"
    estimates = [line for line in ax_rho.lines if line.get_marker() == "s"]
    np.testing.assert_allclose(estimates[0].get_ydata(), [-1.0, 0.0, 1.0], atol=1e-12)
    eta = float(_read(output.with_suffix(".csv"))[0]["eta_turb"])
    np.testing.assert_allclose(ax_psi.lines[0].get_ydata(), 0.01 / eta)


@pytest.mark.parametrize("x_key", list(SCAN_LABELS))
def test_every_scan_axis_draws(tmp_path, keep_figures, x_key) -> None:
    runs = [str(_scan_run(tmp_path / f"K_{k}", K_rho0=k)) for k in (1.0, 2.0)]
    plot_flux_closure.main([*runs, "--x", x_key, "--panels", "V_rho"])
    plot_heating_cancellation.main([*runs, "--x", x_key, "--relative-residual"])
    plot_flux_decomposition.main([*runs, "--x", x_key])
    assert [len(fig.axes) for fig in keep_figures] == [1, 4, 3]
    for fig in keep_figures:
        assert fig.axes[0].get_xlabel()


def test_relative_residual(tmp_path, keep_figures) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=1.0)
    output = plot_heating_cancellation.main([str(run_dir), "--relative-residual", "--blocks", "2"])
    (row,) = _read(output.with_suffix(".csv"))
    assert float(row["R_residual"]) == pytest.approx(0.0045 / 0.015)  # residual over Q_CCR
    assert float(row["R_residual_err"]) == pytest.approx(0.0, abs=1e-12)
    plot_heating_cancellation.main([str(run_dir)])
    assert [len(fig.axes) for fig in keep_figures] == [4, 3]


def test_support_scan_keeps_one_marker_per_density_gradient(tmp_path, keep_figures) -> None:
    runs = [str(_write_synthetic_run(tmp_path / f"p_{k}", K_p0=k, K_rho0=1.0)) for k in np.linspace(0.0, 1.6, 9)]
    plot_heating_cancellation.main([*runs, "--x", "f_B"])  # nine K_p0 values, more than there are markers
    with pytest.raises(SystemExit, match="Too many backgrounds"):
        plot_heating_cancellation.main(runs)


def test_flux_decomposition(tmp_path, keep_figures) -> None:
    run_dir = _scan_run(tmp_path / "run", K_rho0=1.0, K_p0=0.8, v1=0.03, v2=-0.02)
    output = plot_flux_decomposition.main([str(run_dir)])
    (row,) = _read(output.with_suffix(".csv"))
    assert float(row["V_psi"]) == pytest.approx(float(row["V_psi_1"]) + float(row["V_psi_2"])) == pytest.approx(0.01)
    assert float(row["remaining"]) == pytest.approx(0.01 / 0.05)
    assert float(row["V_psi_estimated"]) == pytest.approx(
        float(row["V_psi_1_estimated"]) + float(row["V_psi_2_estimated"]))
    run = load_run(run_dir)
    assert float(row["V_psi_2_estimated"]) == pytest.approx(-run.p.K_b0 * run.eta_turb[0])
    axes = keep_figures[0].axes
    assert axes[0].get_ylim() == axes[2].get_ylim()


def test_flux_decomposition_without_any_flux(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_p0=PRESSURE_K_P0)
    _set_columns(run_dir, V_psi_x="nan")
    with pytest.raises(SystemExit, match="No run saved V_psi_x"):
        plot_flux_decomposition.main([str(run_dir)])


def test_equilibrium_comparison_groups_markers_and_values(tmp_path, keep_figures) -> None:
    supports = {"magnetic": 0.0, "pressure": PRESSURE_K_P0, "mixed": 0.8}
    runs = [str(_scan_run(tmp_path / kind, K_rho0=2.0, K_p0=K_p0, factor=1.5)) for kind, K_p0 in supports.items()]
    output = plot_equilibrium_comparison.main([*runs, "--panels", "transport", "heating", "cancellation", "DCF"])
    rows = _read(output.with_suffix(".csv"))
    assert [row["equilibrium"] for row in rows] == list(supports)
    fig = keep_figures[0]
    assert len(fig.axes) == 6  # groups expanded, the repeated DCF dropped
    assert len(fig.legends[0].get_texts()) == 3
    markers = {line.get_marker() for line in fig.axes[0].lines} & {"o", "^", "s", "D"}
    assert markers == {"o", "^", "s"}
    run = load_run(tmp_path / "magnetic")
    assert float(rows[0]["transport_rho"]) == pytest.approx(1.5 * run.drives["drho"])
    assert float(rows[0]["energy"]) == pytest.approx(0.5)
    # The heating is the same as in the script it is taken from.
    reference = _read(plot_heating_cancellation.main(runs).with_suffix(".csv"))
    for row, other in zip(rows, reference):
        for ours, theirs in (("DCF", "Q_DCF"), ("CCR", "Q_CCR"), ("ACR", "Q_ACR"), ("cancellation", "eps_cancel")):
            assert float(row[ours]) == pytest.approx(float(other[theirs]))


def _cells(output):
    return {(row["run"].split("/")[-1], row["diagnostic"]): row for row in _read(output.with_suffix(".csv"))}


def test_closure_summary_cells(tmp_path, keep_figures) -> None:
    good = _closure_run(tmp_path / "good", factor=1.5, K_rho0=2.0, K_p0=0.4)
    run = load_run(good, fields=("drho",))
    _set_columns(good, du_par_rms=0.5 * abs(run.drives["du_par"]) * run.l_perp[0] * 0.6, db_par_rms="nan",
                 V_psi_x=-2.0 * run.v_psi_x_predicted[0])
    neutral = _scan_run(tmp_path / "neutral", K_rho0=1.02 * NEUTRAL, K_p0=PRESSURE_K_P0)
    output = plot_closure_summary.main([str(good), str(neutral)])
    cells = _cells(output)
    for name in ("drho", "z_minus", "V_rho", "Q_DCF", "Q_CCR"):
        assert float(cells["good", name]["ratio"]) == pytest.approx(1.5)
        assert cells["good", name]["status"] == "ok"
    assert float(cells["good", "du_par"]["ratio"]) == pytest.approx(0.5)
    assert cells["good", "db_par"]["status"] == "missing"
    assert cells["good", "V_psi"]["status"] == "wrong_sign"
    assert float(cells["good", "V_psi"]["ratio"]) == pytest.approx(-2.0)
    # Neutral density gradient in a pressure-supported box: neither F_rho nor F_u drives anything.
    for name in ("drho", "du_par", "V_rho", "Q_DCF", "Q_CCR"):
        assert cells["neutral", name]["status"] == "negligible"

    ax = keep_figures[0].axes[0]
    assert ax.images[0].get_array().shape == (9, 2)
    assert [text.get_text().split("\n")[1] for text in ax.get_xticklabels()] == ["pressure", "mixed"]  # sorted by K_rho0
    hatched = [patch.get_xy() for patch in ax.patches if patch.get_hatch()]
    assert hatched == [(0.5, 4.5)]  # column 1 (good), row 5 (V_psi)
    # Red (more red than blue) where the theory underpredicts.
    red, _, blue, _ = ax.images[0].cmap(ax.images[0].norm(np.log10(1.5)))
    assert red > blue


def test_closure_summary_without_gravity(tmp_path, keep_figures) -> None:
    run_dir = _write_synthetic_run(tmp_path / "g0", g=0.0, K_rho0=1.0, q_dcf=0.0, refl_z_minus=0.0)
    _set_columns(run_dir, V_rho_x=-0.01, q_dcf=0.0, drho_rms=1.0, du_par_rms=0.0, db_par_rms=0.0, w_minus=0.0, w_s=0.5)
    cells = _cells(plot_closure_summary.main([str(run_dir)]))
    assert {name for (_, name), cell in cells.items() if cell["status"] == "ok"} == {"drho", "V_rho"}


def test_drive_strength_uses_the_solver_drives(tmp_path) -> None:
    """The terms in drive_strength must add up to the drives the estimates use."""
    p = load_parameters(_write_synthetic_run(tmp_path / "run", K_rho0=0.7, K_p0=0.8))
    run = load_run(_scan_run(tmp_path / "scan", K_rho0=0.7, K_p0=0.8))
    gravity, pressure = p.g / p.vA**2, p.K_p0 / p.gamma
    strength = plot_closure_summary.drive_strength(p)
    assert strength["V_rho"] * (gravity / (1 + p.chi) + 0.7) == pytest.approx(abs(run.drives["drho"]))
    assert strength["du_par"] * (gravity + p.chi * pressure) == pytest.approx(abs(run.drives["du_par"]))
    assert strength["db_par"] * (gravity + (1 + p.chi) * pressure) == pytest.approx(abs(run.drives["db_par"]))
    assert strength["V_psi"] * ((1 + p.alpha) * gravity + 2 * p.chi * pressure) == pytest.approx(abs(run.f_psi))
