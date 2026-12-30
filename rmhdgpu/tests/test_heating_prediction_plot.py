"""vis/plot_heating_prediction.py: each heating channel against its three successively closed predictions."""

from __future__ import annotations

import numpy as np
import pytest

from rmhdgpu.tests.test_closure_scan_plots import _closure_run, _read, _set_columns
from rmhdgpu.tests.test_net_heating_plot import _write_synthetic_run
from vis import plot_heating_prediction
from vis.run_quantities import load_run

# Synthetic run: W+ = 1 (z+ = 2), z+_x = 0.6 z+, l_perp = 1/3, g = 0.1, vA = 1, chi = 0.1, K_p0 = 0.
Z_PLUS, L_PERP, G = 2.0, 1.0 / 3.0, 0.1
F_RHO = 0.1 / 1.1 - 2.0  # for K_rho0 = 2


def _row(run_dir, channel):
    output = plot_heating_prediction.main([str(run_dir), "--channel", channel])
    assert output.name == f"{channel.lower()}_prediction.png"
    (row,) = _read(output.with_suffix(".csv"))
    return {name: float(value) for name, value in row.items() if name != "run"}


def test_ccr_predictions(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=2.0, q_ccr=0.015)
    row = _row(_set_columns(run_dir, w_minus=0.01, drho_rms=0.5), "CCR")  # z- = 0.2
    assert row["measured"] == pytest.approx(0.015)
    assert row["Q_z_minus"] == pytest.approx(Z_PLUS**2 * 0.2 / L_PERP / 4.0)
    assert row["Q_drho"] == pytest.approx((1.0 / L_PERP) * (L_PERP / Z_PLUS) * G * 0.5)
    assert row["Q_gradient"] == pytest.approx((Z_PLUS * L_PERP / 2.0) * abs(0.5 * G * F_RHO))


def test_dcf_predictions(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=2.0, q_dcf=0.008)
    row = _row(_set_columns(run_dir, q_dcf=0.008, V_rho_x=-0.07, drho_rms=0.5), "DCF")
    assert row["measured"] == pytest.approx(0.008)
    assert row["Q_flux"] == pytest.approx(0.007)
    assert row["Q_amplitude"] == pytest.approx(0.5 * G * 0.5 * Z_PLUS / np.sqrt(2.0))  # stable: positive
    assert row["Q_gradient"] == pytest.approx(-(Z_PLUS * L_PERP / 2.0) * 0.5 * G * F_RHO)


def test_acr_predictions(tmp_path) -> None:
    # K_b0 = g = 0.1, so F_u = F_B = -0.1 and F_psi = -0.1 (1 + 0.1/1.1).
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=2.0, v_psi_x=-0.04)
    row = _row(_set_columns(run_dir, q_dcf=0.008, V_rho_x=-0.07, drho_rms=0.5, db_par_rms=0.02, du_par_rms=0.1), "ACR")
    assert row["measured"] == pytest.approx(G * (-0.07 + 0.04))
    assert row["Q_flux"] == pytest.approx(-0.008 + G * 0.04)
    assert row["Q_amplitude"] == pytest.approx(G * Z_PLUS / np.sqrt(8.0) * (-0.5 + 0.02 + 0.1))
    f_psi = -0.1 * (1.0 + 0.1 / 1.1)
    assert row["Q_gradient"] == pytest.approx(G * Z_PLUS * L_PERP / 4.0 * (F_RHO - f_psi))


@pytest.mark.parametrize("channel", ["DCF", "ACR"])
def test_b_equals_c_when_the_amplitudes_are_the_estimates(tmp_path, channel) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run", K_rho0=2.0, K_p0=1.0)
    _set_columns(run_dir, q_dcf=0.008, V_rho_x=-0.07)
    run = load_run(run_dir, fields=())
    shift = L_PERP / np.sqrt(2.0)  # displacement along x of isotropic z+
    amplitudes = {"drho_rms": 1.0, "du_par_rms": run.p.vA, "db_par_rms": run.p.alpha}
    _set_columns(run_dir, **{name: unit * abs(run.drives[name[:-4]]) * shift for name, unit in amplitudes.items()})
    row = _row(run_dir, channel)
    assert row["Q_amplitude"] == pytest.approx(row["Q_gradient"])


def test_ccr_fits_recover_a_constant_offset(tmp_path) -> None:
    # _closure_run builds D+, drho and z- as 1.5 times estimates that contain z+_x = 0.6 z+. So D+ is
    # 1.5 * 0.6 times (c), drho makes up exactly that factor in (b), and z- is another 1.5 larger in (a).
    runs = [_closure_run(tmp_path / f"K_{k}", factor=1.5, K_rho0=k) for k in (-4.0, -1.0, 0.5, 1.0, 2.0, 4.0)]
    output = plot_heating_prediction.main([str(run) for run in runs])
    fits = _read(output.with_name("ccr_prediction_fits.csv"))
    assert [fit["prediction"] for fit in fits] == ["Q_z_minus", "Q_drho", "Q_gradient"]
    for fit, ratio in zip(fits, (1.0 / 1.5, 1.0, 1.5 * 0.6)):
        assert (float(fit["p"]), float(fit["C"])) == (pytest.approx(1.0), pytest.approx(ratio))
        assert (float(fit["ratio"]), float(fit["spread_factor"])) == (pytest.approx(ratio), pytest.approx(1.0))


def test_wrong_sign_is_not_fitted(tmp_path, capsys) -> None:
    runs = [_closure_run(tmp_path / f"K_{k}", K_rho0=k) for k in (-2.0, 2.0)]
    _set_columns(runs[1], q_dcf=-0.01)  # stable background, but buoyancy feeds z+
    output = plot_heating_prediction.main([*map(str, runs), "--channel", "DCF"])
    assert "Q_gradient: wrong sign for" in capsys.readouterr().out
    for fit in _read(output.with_name("dcf_prediction_fits.csv")):
        assert (fit["runs"], fit["wrong_sign"]) == ("1", "1")


def test_cancelled_acr_drive_is_not_drawn(tmp_path, capsys) -> None:
    run_dir = _closure_run(tmp_path / "zero", K_rho0=0.2)  # F_rho = F_psi
    _set_columns(run_dir, db_par_rms=0.02, du_par_rms=0.1, V_psi_x=0.01)
    plot_heating_prediction.main([str(run_dir), "--channel", "ACR"])
    assert "Q_gradient: zero or missing for" in capsys.readouterr().out


def test_no_gravity_is_left_out_of_the_estimates(tmp_path) -> None:
    run_dir = _set_columns(_write_synthetic_run(tmp_path / "g0", g=0.0, K_rho0=1.0), w_minus=0.01, drho_rms=0.5)
    fits = _read(plot_heating_prediction.main([str(run_dir)]).with_name("ccr_prediction_fits.csv"))
    assert [fit["prediction"] for fit in fits] == ["Q_z_minus"]
    with pytest.raises(SystemExit, match="nothing to plot"):
        plot_heating_prediction.main([str(run_dir), "--channel", "DCF"])


def test_forced_z_minus_is_reported(tmp_path, capsys) -> None:
    run_dir = _set_columns(_write_synthetic_run(tmp_path / "pm"), w_minus=0.01, w_minus_rhs_forcing=0.002)
    plot_heating_prediction.main([str(run_dir)])
    assert "z- is forced" in capsys.readouterr().out
