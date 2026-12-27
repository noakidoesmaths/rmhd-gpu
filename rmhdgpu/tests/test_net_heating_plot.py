"""Analytic and CLI checks for vis/plot_net_heating.py."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from vis import plot_net_heating


def _write_synthetic_run(
    run_dir: Path,
    *,
    g: float = 0.1,
    K_rho0: float = 0.2,
    K_p0: float = 0.0,
    q_ccr: float = 0.015,
    q_dcf: float = 0.008,
    refl_z_minus: float = 0.0005,
    v_psi_x: float = -0.04,
    y_th: float = 0.003,
    w_plus: float = 1.0,
    n_rows: int = 12,
    include_reservoirs: bool = True,
) -> Path:
    """Create a steady-state synthetic run whose channel and dissipation budgets close exactly."""
    run_dir.mkdir(parents=True, exist_ok=True)
    vA = 1.0
    chi = 0.1
    gamma = 5.0 / 3.0
    K_b0 = g / vA**2 - chi * K_p0 / gamma

    # Exact algebraic relations in a steady state (zero projection):
    #   Y_g = -Q_DCF + refl_z_minus
    #   Y_B = -vA^2 * K_b0 * V_psi_x
    #   p_work = -(g - vA^2 K_b0) * V_psi_x
    #   Q_net = Q_CCR + Q_DCF + Y_g + Y_B + p_work
    #   D_tot = Q_CCR + Q_DCF + Y_g + Y_B + Y_th = Q_net + Y_th - p_work
    y_g = -q_dcf + refl_z_minus
    y_b = -(vA**2) * K_b0 * v_psi_x
    d_tot = q_ccr + q_dcf + y_g + y_b + y_th

    (run_dir / "input_copy.input").write_text(
        "[physics]\n"
        f"vA = {vA}\n"
        f"cs2_over_vA2 = {chi}\n"
        f"g = {g}\n"
        f"K_p0 = {K_p0}\n"
        f"K_rho0 = {K_rho0}\n",
        encoding="utf-8",
    )

    times = np.linspace(0.0, 10.0, n_rows)
    base_row = {
        "w_plus": w_plus,
        "w_plus_align": 0.6,
        "k_perp_plus": 3.0,
        "k_prl_plus": 1.5,
        "V_psi_x": v_psi_x,
        "w_plus_rhs_buoyancy": -q_dcf,
        "w_minus_rhs_buoyancy": refl_z_minus,
        "w_plus_rhs_dissipation": -q_ccr,
        "total_energy_rhs_acr_B": y_b,
        "total_energy_rhs_acr_g": y_g,
        "total_energy_rhs_acr_th": y_th,
        "total_energy_rhs_dissipation": -d_tot,
    }
    if include_reservoirs:
        d_slow = max(d_tot - q_ccr - refl_z_minus - y_th, 0.0)
        base_row.update({
            "w_minus_rhs_dissipation": -refl_z_minus,
            "w_par_u_rhs_dissipation": -0.8 * d_slow,
            "w_par_b_rhs_dissipation": -0.05 * d_slow,
            "w_p_rhs_dissipation": -0.15 * d_slow,
            "w_s_rhs_dissipation": -y_th,
        })

    fieldnames = ["time", *base_row]
    with (run_dir / "scalar_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for t in times:
            writer.writerow({"time": float(t), **base_row})
    return run_dir


def test_single_run_default_and_single_panels(tmp_path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "md_run")

    # Default for 1 run: time panel + CSV summary.
    out_both = plot_net_heating.main([str(run_dir)])
    assert out_both == (run_dir / "net_heating.png").resolve()
    assert out_both.is_file()
    csv_path = out_both.with_suffix(".csv")
    assert csv_path.is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    # Q_net = Q_CCR (0.015) + refl (0.0005) + Y_B (0.1 * 0.04 = 0.004) = 0.0195
    assert float(row["Q_net"]) == pytest.approx(0.0195, rel=1e-12)
    assert float(row["Q_net_diss"]) == pytest.approx(0.0195, rel=1e-12)
    assert float(row["Q_DCF_ACR"]) == pytest.approx(0.0045, rel=1e-12)
    assert float(row["share_CCR"]) == pytest.approx(0.015 / 0.0195, rel=1e-12)
    assert float(row["share_mag_ACR"]) == pytest.approx(0.004 / 0.0195, rel=1e-12)
    assert float(row["share_refl"]) == pytest.approx(0.0005 / 0.0195, rel=1e-12)

    # Single-panel selection for every panel type works cleanly.
    for panel in ("time", "rates", "share"):
        out = tmp_path / f"single_{panel}.png"
        result = plot_net_heating.main([str(run_dir), "--panels", panel, "--output", str(out)])
        assert result == out.resolve()
        assert out.is_file()


def test_pressure_dominant_k_b0_zero_uses_v_psi_x_for_pressure_work(tmp_path) -> None:
    # K_p0 = 5/3 with g = 0.1, chi = 0.1 => K_b0 = 0 exactly.
    run_dir = _write_synthetic_run(
        tmp_path / "pd_run",
        g=0.1,
        K_rho0=1.0,
        K_p0=5.0 / 3.0,
        q_ccr=0.05,
        q_dcf=0.04,
        refl_z_minus=0.001,
        v_psi_x=-0.002,
        y_th=0.03,
        include_reservoirs=False,
    )
    out = tmp_path / "pd_time.png"
    plot_net_heating.main([str(run_dir / "scalar_diagnostics.csv"), "--panels", "time", "--output", str(out)])
    with out.with_suffix(".csv").open("r", encoding="utf-8", newline="") as handle:
        row = list(csv.DictReader(handle))[0]
    # pressure_work = -g * V_psi_x = -0.1 * (-0.002) = +0.0002
    # Q_net = 0.05 + 0.001 + 0.0002 = 0.0512
    assert float(row["pressure_work"]) == pytest.approx(0.0002, rel=1e-12)
    assert float(row["Q_net"]) == pytest.approx(0.0512, rel=1e-12)
    assert float(row["Q_net_diss"]) == pytest.approx(0.0512, rel=1e-12)


def test_multi_run_scan_and_single_panel_options(tmp_path) -> None:
    r1 = _write_synthetic_run(tmp_path / "ener_1.0", w_plus=1.0, q_ccr=0.004, v_psi_x=-0.012)
    r2 = _write_synthetic_run(tmp_path / "ener_4.0", w_plus=4.0, q_ccr=0.012, v_psi_x=-0.036)

    out = tmp_path / "scan.png"
    plot_net_heating.main([str(r1), str(r2), "--output", str(out)])
    assert out.is_file()
    with out.with_suffix(".csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2

    # Choosing only one panel on a multi-run scan.
    for panel in ("rates", "share"):
        p_out = tmp_path / f"scan_{panel}.png"
        plot_net_heating.main([str(r1), str(r2), "--panels", panel, "--output", str(p_out)])
        assert p_out.is_file()

    # Single-run-only panels rejected cleanly when multiple runs are passed.
    with pytest.raises(SystemExit):
        plot_net_heating.main([str(r1), str(r2), "--panels", "time"])
