"""The multi-run closure plots: plot_heating_closure, plot_energy_ordering, plot_closure_breakdown, plot_forcing_reversal."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from rmhdgpu.tests.test_net_heating_plot import _write_synthetic_run
from vis import plot_closure_breakdown, plot_energy_ordering, plot_forcing_reversal, plot_heating_closure
from vis.run_quantities import load_run

NEUTRAL = 0.1 / 1.1  # g / (vA^2 + cs^2) of the synthetic runs


def _set_columns(run_dir, **values):
    """Overwrite or add columns of a synthetic run, constant in time."""
    path = run_dir / "scalar_diagnostics.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [{**row, **values} for row in csv.DictReader(handle)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return run_dir


def _read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _closure_run(run_dir, *, factor=1.0, **kwargs):
    """A run whose measured fluxes and heating are `factor` times their closure estimates."""
    _write_synthetic_run(run_dir, **kwargs)
    _set_columns(run_dir, V_rho_x=0.0, q_dcf=0.0, drho_rms=1.0)
    run = load_run(run_dir, fields=("drho",))
    eta = run.eta_turb[0]
    drho = factor * run.predicted["drho"][0]
    z_minus = factor * run.l_perp[0] * run.p.g * drho / run.z_plus[0]
    return _set_columns(
        run_dir, V_rho_x=factor * eta * run.drives["drho"], V_psi_x=factor * eta * run.f_psi,
        q_dcf=factor * run.q_dcf_predicted[0], w_plus_rhs_dissipation=-factor * run.q_ccr_predicted[0],
        drho_rms=drho, w_minus=z_minus**2 / 4.0, w_s=0.5,
    )


def test_acr_estimate_is_the_difference_of_the_flux_closures(tmp_path) -> None:
    run = load_run(_closure_run(tmp_path / "run", factor=2.0, K_rho0=2.0, K_p0=1.0), fields=())
    f_rho, f_psi = run.drives["drho"], run.f_psi
    np.testing.assert_allclose(run.q_acr_predicted, 0.1 * run.eta_turb * (f_rho - f_psi))
    np.testing.assert_allclose(run.q_acr, 2.0 * run.q_acr_predicted)


def test_power_law_fit() -> None:
    x = np.array([1.0, 2.0, 5.0, 10.0])
    p, p_err, c = plot_heating_closure.fit_power_law(-x, 3.0 * x**0.7)
    assert (p, c) == (pytest.approx(0.7), pytest.approx(3.0))
    assert p_err == pytest.approx(0.0, abs=1e-6)
    assert plot_heating_closure.fit_power_law(x[:3], x[:3]) is None              # too few runs
    assert plot_heating_closure.fit_power_law(1.0 + 0.1 * x, 1.0 + x) is None    # too narrow a range


def test_heating_closure_recovers_the_coefficient_for_each_sign(tmp_path) -> None:
    gradients = [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]
    runs = [_closure_run(tmp_path / f"K_{k}", factor=1.5, K_rho0=k) for k in gradients]
    output = plot_heating_closure.main([str(run) for run in runs])
    assert output == (tmp_path / "heating_closure.png").resolve()
    for row in _read(output.with_suffix(".csv")):
        for channel in ("Q_DCF", "Q_CCR", "Q_ACR"):
            assert float(row[channel]) == pytest.approx(1.5 * float(row[channel + "_estimated"]))
        assert (float(row["Q_DCF"]) > 0.0) == (float(row["K_rho0"]) > NEUTRAL)
    fits = _read(output.with_name("heating_closure_fits.csv"))
    assert {(fit["channel"], fit["sign"]) for fit in fits} == {
        ("Q_DCF", "+"), ("Q_DCF", "-"), ("Q_CCR", "+"), ("Q_ACR", "+"), ("Q_ACR", "-")}
    for fit in fits:
        assert (float(fit["p"]), float(fit["C"])) == (pytest.approx(1.0), pytest.approx(1.5))


def test_heating_closure_reports_a_zero_estimate(tmp_path, capsys) -> None:
    # F_rho = F_psi at K_rho0 = 0.2 (g = 0.1, K_p0 = 0, chi = 0.1): the ACR estimate cancels exactly.
    runs = [_closure_run(tmp_path / "zero", K_rho0=0.2), _closure_run(tmp_path / "other", K_rho0=2.0)]
    plot_heating_closure.main([str(run) for run in runs])
    out = capsys.readouterr().out
    assert "Q_ACR: estimate is zero for" in out
    assert "Q_DCF: estimate is zero for" not in out


def test_energy_ordering_ratios(tmp_path, monkeypatch, capsys) -> None:
    figures = []
    monkeypatch.setattr(plot_energy_ordering, "finalize_figure", lambda fig, **_: figures.append(fig))
    energies = {"w_minus": 0.02, "w_par_u": 0.1, "w_par_b": 0.02, "w_p": 0.2}
    stable = _set_columns(_write_synthetic_run(tmp_path / "stable", K_rho0=2.0, w_plus=2.0), w_s=1e-12, **energies)
    unstable = _set_columns(_write_synthetic_run(tmp_path / "unstable", K_rho0=-2.0, w_plus=2.0), w_s=3.0, **energies)
    output = plot_energy_ordering.main([str(stable), str(unstable)])
    first, second = _read(output.with_suffix(".csv"))
    assert (float(first["K_rho0"]), float(first["W_s"])) == (-2.0, pytest.approx(1.5))
    assert float(second["W_s"]) == pytest.approx(5e-13)
    assert float(first["W_minus"]) == pytest.approx(0.01)
    assert float(first["W_par"]) == pytest.approx(0.16)  # both slow modes: u + B + p
    assert capsys.readouterr().out.count(">= 1: W_s") == 1
    (bars,) = figures[0].axes[0].collections  # the larger slow mode lies between half the sum and the sum
    np.testing.assert_allclose(bars.get_segments()[0][:, 1], [0.08, 0.16])


def test_energy_ordering_needs_the_reservoirs(tmp_path) -> None:
    with pytest.raises(SystemExit, match="w_s"):
        plot_energy_ordering.main([str(_write_synthetic_run(tmp_path / "run"))])


def test_closure_breakdown_ratios_and_exclusions(tmp_path) -> None:
    good = _closure_run(tmp_path / "good", factor=1.5, K_rho0=2.0)
    neutral = _closure_run(tmp_path / "neutral", factor=1.5, K_rho0=1.02 * NEUTRAL)
    output = plot_closure_breakdown.main([str(good), str(neutral)])
    row, excluded = _read(output.with_suffix(".csv"))
    assert float(row["Ws_over_Wplus"]) == pytest.approx(0.5)
    for name in plot_closure_breakdown.PANELS:
        assert float(row[name]) == pytest.approx(1.5)
    assert excluded["drho_ratio"] == excluded["dcf_ratio"] == "nan"
    assert float(excluded["z_minus_ratio"]) == pytest.approx(1.5)  # does not contain F_rho

    kept = _read(plot_closure_breakdown.main([str(neutral), "--min-drive", "0.001"]).with_suffix(".csv"))
    assert float(kept[0]["drho_ratio"]) == pytest.approx(1.5)


def test_closure_breakdown_without_gravity(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "g0", g=0.0, K_rho0=1.0, q_dcf=0.0, refl_z_minus=0.0)
    _set_columns(run_dir, V_rho_x=0.0, q_dcf=0.0, drho_rms=1.0, w_minus=0.0, w_s=0.5)
    (row,) = _read(plot_closure_breakdown.main([str(run_dir)]).with_suffix(".csv"))
    assert np.isfinite(float(row["drho_ratio"]))
    assert row["z_minus_ratio"] == row["dcf_ratio"] == "nan"


@pytest.mark.parametrize("x_key, edges", [("K_rho0", (-2.0, -0.5)), ("N_sq", (0.1 * (-2.0 - NEUTRAL), 0.1 * (-0.5 - NEUTRAL)))])
def test_forcing_reversal_regimes(tmp_path, capsys, x_key, edges) -> None:
    runs = []
    for k, buoyancy in ((2.0, -0.01), (-0.5, 0.01), (-2.0, 0.03)):  # dissipation is 0.02 in each
        run_dir = _write_synthetic_run(tmp_path / f"K_{k}", K_rho0=k, q_dcf=-buoyancy, q_ccr=0.02)
        runs.append(str(_set_columns(run_dir, w_plus_rhs_forcing=0.02 - buoyancy)))
    output = plot_forcing_reversal.main([*runs, "--x", x_key])
    assert output.is_file()
    rows = _read(output.with_suffix(".csv"))
    assert [row["regime"] for row in rows] == ["3", "2", "1"]
    for row in rows:
        assert float(row["sum"]) == pytest.approx(0.0, abs=1e-12)
        assert float(row["N_sq"]) == pytest.approx(0.1 * (float(row["K_rho0"]) - NEUTRAL))
    assert f"forcing: changes sign between {x_key} = {edges[0]:.3g} and {edges[1]:.3g}." in capsys.readouterr().out


def test_unresolved_or_unknown_forcing_has_no_regime() -> None:
    row = {"buoyancy": 1.0, "buoyancy_err": 0.1, "forcing": 0.1, "forcing_err": 0.1}
    assert plot_forcing_reversal.regime(row) == 0
    assert plot_forcing_reversal.regime({**row, "forcing": np.nan}) == 0
    assert plot_forcing_reversal.regime({**row, "forcing": 0.3}) == 2
