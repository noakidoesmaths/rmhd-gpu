"""Checks for vis/run_quantities.py, the one place derived run quantities are defined."""

import csv
import importlib

import numpy as np
import pytest

from vis import run_quantities as rq


# vA = 2, chi = 3, g = 4, K_p0 = 0.5, K_rho0 = 0.3: alpha = 3/4 and F = (-0.05, -0.1, 0.2).
PHYSICS = "[physics]\nvA = 2.0\ncs2_over_vA2 = 3.0\ng = 4.0\nK_p0 = 0.5\nK_rho0 = 0.3\n"


def write_run(run_dir, columns, physics=PHYSICS):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "input_copy.input").write_text(physics, encoding="utf-8")
    with (run_dir / "scalar_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    return run_dir


def test_every_formula_on_one_row(tmp_path):
    run = rq.load_run(write_run(tmp_path / "run", {
        "time": [0.0], "w_plus": [4.0], "w_minus": [1.0],
        "k_perp_plus": [2.0], "k_prl_plus": [0.5], "w_plus_align": [0.6],
        "drho_rms": [0.3], "du_par_rms": [0.4], "db_par_rms": [0.6], "V_rho_x": [-0.01],
        "V_psi_x": [0.02], "acr_B": [9.0],
    }))
    assert run.z_plus[0] == pytest.approx(4.0)  # 2 sqrt(W+)
    assert run.z_minus[0] == pytest.approx(2.0)
    assert run.l_perp[0] == pytest.approx(0.5)  # 1 / k_perp_plus
    assert run.chi_a[0] == pytest.approx(4.0 * 2.0 / (2.0 * 0.5))  # z+ k_perp / (vA k_prl)
    assert run.eta_turb[0] == pytest.approx(0.5 * 2.4**2 / (2 * 4.0))  # l_perp z+_x^2 / (2 z+)
    assert run.v_rho_x[0] == pytest.approx(-0.01)
    assert run.v_psi_x[0] == pytest.approx(0.02)  # The column wins over -acr_B / (vA^2 K_b0).
    assert run.drives == pytest.approx({"drho": -0.05, "du_par": -0.1, "db_par": 0.2})
    assert run.f_psi == pytest.approx(-0.1 + 0.75 * 0.2)  # F_u + (vS^2/vA^2) F_B
    # Eq. (47) units: du_par / vA and db_par / alpha.
    assert [run.measured[name][0] for name in rq.FIELDS] == pytest.approx([0.3, 0.2, 0.8])
    # Eq. (47): |F| l_perp alignment = |F| * 0.3.
    assert [run.predicted[name][0] for name in rq.FIELDS] == pytest.approx([0.015, 0.03, 0.06])
    assert run.z_ratio[0] == pytest.approx(0.5)
    # Eq. (73): l_perp |g| rms(drho) / z+^2 = 0.5 * 4 * 0.3 / 16.
    assert run.z_ratio_predicted[0] == pytest.approx(0.0375)
    # Eq. (69): -g F_rho eta_turb = -4 * (-0.05) * 0.36; no q_dcf column to compare.
    assert run.q_dcf_predicted[0] == pytest.approx(0.072)
    assert np.isnan(run.q_dcf[0])
    # No w_plus_rhs_dissipation column, so the measured CCR heating is missing.
    assert np.isnan(run.q_ccr[0])
    # Eq. (75) with the slaved z-: |g F_rho| l_perp z+_x / 4 = 0.2 * 0.5 * 2.4 / 4.
    assert run.q_ccr_predicted[0] == pytest.approx(0.06)
    # Eq. (75) with the measured z-: W+ z-_rms / l_perp = 4 * 2 * 2.
    assert run.q_ccr_from_z_minus[0] == pytest.approx(16.0)
    # z+_x = alignment z+ = 2.4; eta_turb = l_perp z+_x^2 / (2 z+) = 0.5 * 5.76 / 8 = 0.36.
    assert run.z_plus_x[0] == pytest.approx(2.4)
    assert run.alignment[0] == pytest.approx(0.6)
    # Eqs. (80) and (85): eta_turb F_rho and eta_turb F_psi, with F_psi = 0.05.
    assert run.v_rho_x_predicted[0] == pytest.approx(0.36 * -0.05)
    assert run.v_psi_x_predicted[0] == pytest.approx(0.36 * 0.05)


def test_measured_ccr_heating_is_the_w_plus_dissipation_with_the_heating_sign(tmp_path):
    run = rq.load_run(write_run(tmp_path / "run", {
        "time": [0.0, 1.0], "w_plus": [1.0, 1.0], "w_minus": [0.04, 0.09],
        "k_perp_plus": [3.0, 3.0], "w_plus_align": [0.5, 0.5], "w_plus_rhs_dissipation": [-0.25, -0.5],
        "q_ccr_source": [7.0, 7.0],  # The W- buoyancy source; it must not be read as Q_CCR.
    }), fields=())
    np.testing.assert_allclose(run.q_ccr, [0.25, 0.5])
    # Slaved z-: |g F_rho| l_perp z+_x / 4 = 0.2 * (1/3) * 1 / 4, the same in both rows.
    np.testing.assert_allclose(run.q_ccr_predicted, [1 / 60, 1 / 60])
    np.testing.assert_allclose(run.q_ccr_from_z_minus, [1.0 * 0.4 * 3.0, 1.0 * 0.6 * 3.0])


def test_old_column_names_are_renamed(tmp_path):
    columns = rq.read_columns(write_run(tmp_path / "old", {
        "t": [0, 1], "w_plus_kperp": [2, 3], "w_minus_kperp": [4, 5],
        "w_plus_kprl": [6, 7], "w_minus_kprl": [8, 9],
    }) / "scalar_diagnostics.csv")
    assert set(columns) == {"time", "k_perp_plus", "k_perp_minus", "k_prl_plus", "k_prl_minus"}
    np.testing.assert_array_equal(columns["k_prl_minus"], [8, 9])


def test_missing_columns_read_as_nan_and_acr_columns_stand_in_for_the_fluxes(tmp_path):
    run = rq.load_run(write_run(tmp_path / "run", {
        "time": [0, 1], "drho_rms": [1, 2], "acr_g": [0.4, -0.8], "acr_B": [0.04, -0.08],
    }), ["drho"])
    assert set(run.measured) == {"drho"}
    np.testing.assert_allclose(run.v_rho_x, [0.1, -0.2])  # acr_g / g, with g = 4
    np.testing.assert_allclose(run.v_psi_x, [-0.1, 0.2])  # -acr_B / (vA^2 K_b0), with vA^2 K_b0 = 0.4
    for curve in (run.z_plus, run.l_perp, run.chi_a, run.eta_turb, run.predicted["drho"]):
        assert np.isnan(curve).all()


def test_g_zero_has_no_flux_without_the_column(tmp_path):
    run = rq.load_run(write_run(tmp_path / "run", {"time": [0, 1], "drho_rms": [1, 2], "acr_g": [0, 0]},
                                physics=PHYSICS.replace("g = 4.0", "g = 0.0")), ["drho"])
    assert np.isnan(run.v_rho_x).all()


def test_k_b0_zero_has_no_psi_flux_without_the_column(tmp_path):
    """With g = K_p0 = 0, K_b0 = 0, so acr_B is identically zero and so is F_psi."""
    physics = PHYSICS.replace("g = 4.0", "g = 0.0").replace("K_p0 = 0.5", "K_p0 = 0.0")
    run = rq.load_run(write_run(tmp_path / "run", {"time": [0, 1], "drho_rms": [1, 2], "acr_B": [0, 0]},
                                physics=physics), ["drho"])
    assert run.p.K_b0 == 0.0 and run.f_psi == 0.0
    assert np.isnan(run.v_psi_x).all()


def test_parts_of_v_psi_are_read_or_recovered_from_acr_th(tmp_path):
    """gamma = 5/3, cs^2 = 12 and K_s = K_p0 - gamma K_rho0 = 0 here, so acr_th = (vA^2 K_p0/gamma) <db_par u_x>.

    K_rho0 = 0.9 gives K_s = -1 and w_s = -10.8, so acr_th = -2.4 <db_par u_x> - 10.8 V_rho_x.
    """
    base = {"time": [0, 1], "drho_rms": [1, 2], "V_rho_x": [0.1, 0.2], "V_psi_x": [0.5, 0.7]}
    saved = rq.load_run(write_run(tmp_path / "saved", {
        **base, "V_psi_x_db_par": [2, 3], "V_psi_x_du_par": [-1.5, -2.3], "acr_th": [9, 9]}), ["drho"])
    np.testing.assert_allclose(saved.v_psi_x_db_par, [2, 3])
    np.testing.assert_allclose(saved.v_psi_x_du_par, [-1.5, -2.3])

    acr_th = [1.2 * 2, 1.2 * 3]
    old = rq.load_run(write_run(tmp_path / "old", {**base, "acr_th": acr_th}), ["drho"])
    np.testing.assert_allclose(old.v_psi_x_db_par, [2, 3])
    np.testing.assert_allclose(old.v_psi_x_du_par, [-1.5, -2.3])

    acr_th = [-2.4 * 2 - 10.8 * 0.1, -2.4 * 3 - 10.8 * 0.2]
    old = rq.load_run(write_run(tmp_path / "old_K_s", {**base, "acr_th": acr_th},
                                physics=PHYSICS.replace("K_rho0 = 0.3", "K_rho0 = 0.9")), ["drho"])
    np.testing.assert_allclose(old.v_psi_x_db_par, [2, 3])

    lost = rq.load_run(write_run(tmp_path / "lost", {**base, "acr_th": acr_th},
                                 physics=PHYSICS.replace("K_rho0 = 0.3", "K_rho0 = 0.5")), ["drho"])
    assert np.isnan(lost.v_psi_x_db_par).all()  # K_p0 = K_rho0


def test_missing_files_and_columns_raise_value_errors(tmp_path):
    with pytest.raises(ValueError, match="input_copy.input"):
        rq.load_run(tmp_path)
    run_dir = write_run(tmp_path / "run", {"time": [0, 1], "drho_rms": [1, 2]})
    with pytest.raises(ValueError, match="db_par_rms"):
        rq.load_run(run_dir, ["db_par"])


def test_time_window_defaults_and_errors():
    times = np.linspace(0.0, 10.0, 11)
    np.testing.assert_array_equal(rq.time_window(times), times >= 6.0)
    np.testing.assert_array_equal(rq.time_window(times, tmin=2.0, tmax=4.0),
                                  (times >= 2.0) & (times <= 4.0))
    with pytest.raises(ValueError, match="fewer than two"):
        rq.time_window(times, tmin=2.5, tmax=2.9)
    with pytest.raises(ValueError, match="tail_fraction"):
        rq.time_window(times, tail_fraction=0.0)
    with pytest.raises(ValueError, match="tmax"):
        rq.time_window(times, tmax=np.nan)
    with pytest.raises(ValueError, match="strictly increasing"):
        rq.time_window([0.0, 1.0, 1.0, 2.0])


def test_resolve_run_dirs(tmp_path):
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
    found = rq.resolve_run_dirs([str(tmp_path / "*"), str(tmp_path / "a")])
    assert found == [(tmp_path / "a").resolve(), (tmp_path / "b").resolve()]
    with pytest.raises(ValueError, match="No matching"):
        rq.resolve_run_dirs([str(tmp_path / "missing_*")])


def test_default_output_dir_is_never_the_working_directory(tmp_path):
    one, two, three = tmp_path / "a" / "run_1", tmp_path / "a" / "run_2", tmp_path / "b" / "run_3"
    assert rq.default_output_dir([one]) == one  # one run: inside it
    assert rq.default_output_dir([one, two]) == (tmp_path / "a").resolve()  # the folder holding them
    assert rq.default_output_dir([one, three]) == tmp_path.resolve()  # different folders: common parent


def test_lperp_modes_update_all_derived_quantities(tmp_path):
    run_dir = write_run(tmp_path / "run", {
        "time": [0.0, 1.0], "w_plus": [4.0, 4.0], "w_minus": [1.0, 1.0],
        "k_perp_plus": [4.0, 4.0], "l_perp_plus": [0.5, 0.5], "forcing_plus_k_f": [2.5, 2.5],
        "k_prl_plus": [0.5, 0.5], "w_plus_align": [0.6, 0.6],
        "drho_rms": [0.3, 0.3], "du_par_rms": [0.4, 0.4], "db_par_rms": [0.6, 0.6],
        "V_rho_x": [-0.01, -0.01], "V_psi_x": [0.02, 0.02],
    })
    expected_lperp = {"mean": 0.25, "integral": 0.5, "forcing": 0.4}
    for mode, l_exp in expected_lperp.items():
        run = rq.load_run(run_dir, lperp_mode=mode)
        k_exp = 1.0 / l_exp
        assert run.lperp_mode == mode
        np.testing.assert_allclose(run.l_perp, [l_exp, l_exp])
        np.testing.assert_allclose(run.k_perp, [k_exp, k_exp])
        np.testing.assert_allclose(run.chi_a, [4.0 * k_exp / (2.0 * 0.5)] * 2)
        np.testing.assert_allclose(run.eta_turb, [l_exp * 2.4**2 / (2.0 * 4.0)] * 2)
        np.testing.assert_allclose(run.predicted["drho"], [0.05 * l_exp * 0.6] * 2)
        np.testing.assert_allclose(run.z_ratio_predicted, [l_exp * 4.0 * 0.3 / 16.0] * 2)
        np.testing.assert_allclose(run.q_ccr_from_z_minus, [4.0 * 2.0 * k_exp] * 2)


def test_integral_lperp_falls_back_to_spectra_csv(tmp_path):
    run_dir = write_run(tmp_path / "old_run", {
        "time": [0.0, 1.0, 2.0], "w_plus": [1.0, 1.0, 1.0], "w_minus": [0.25, 0.25, 0.25],
        "k_perp_plus": [3.0, 3.0, 3.0], "k_prl_plus": [1.0, 1.0, 1.0], "w_plus_align": [0.5, 0.5, 0.5],
        "drho_rms": [0.1, 0.1, 0.1], "du_par_rms": [0.1, 0.1, 0.1], "db_par_rms": [0.1, 0.1, 0.1],
    })
    # Two spectrum times t=0 (k=2 only -> l=0.5) and t=2 (equal energy at k=2,4 -> l=0.375).
    with (run_dir / "spectra.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "step", "quantity", "kperp", "value"])
        writer.writerow([0.0, 0, "z_plus", 2.0, 1.0])
        writer.writerow([2.0, 10, "z_plus", 2.0, 1.0])
        writer.writerow([2.0, 10, "z_plus", 4.0, 1.0])
        writer.writerow([2.0, 10, "z_minus", 8.0, 5.0])  # other branch must not mix into z_plus
    run = rq.load_run(run_dir, lperp_mode="integral")
    np.testing.assert_allclose(run.l_perp, [0.5, 0.4375, 0.375])
    np.testing.assert_allclose(run.k_perp, [2.0, 1.0 / 0.4375, 1.0 / 0.375])


def test_lperp_mode_errors_and_empty_field(tmp_path):
    run_dir = write_run(tmp_path / "unforced", {
        "time": [0.0, 1.0], "w_plus": [0.0, 1.0], "w_minus": [0.0, 0.0],
        "k_perp_plus": [0.0, 2.0], "l_perp_plus": [0.0, 0.5],
        "k_prl_plus": [1.0, 1.0], "w_plus_align": [0.0, 0.5], "drho_rms": [0.0, 0.1],
    })
    # Empty field row (l_perp_plus == 0) becomes NaN just like k_perp_plus == 0 in mean mode.
    run = rq.load_run(run_dir, ["drho"], lperp_mode="integral")
    assert np.isnan(run.l_perp[0]) and run.l_perp[1] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="forcing_plus_k_f"):
        rq.load_run(run_dir, ["drho"], lperp_mode="forcing")
    with pytest.raises(ValueError, match="Unknown lperp mode"):
        rq.load_run(run_dir, ["drho"], lperp_mode="bogus")

    no_integral = write_run(tmp_path / "no_integral", {
        "time": [0.0, 1.0], "w_plus": [1.0, 1.0], "k_perp_plus": [2.0, 2.0], "drho_rms": [0.1, 0.1],
    })
    with pytest.raises(ValueError, match="l_perp_plus"):
        rq.load_run(no_integral, ["drho"], lperp_mode="integral")


@pytest.mark.parametrize("mode", ["mean", "integral", "forcing"])
def test_vis_scripts_accept_lperp_cli_flag(tmp_path, mode):
    from vis import (
        plot_buoyancy_mechanism, plot_chi_a, plot_chi_rhs, plot_flux_closure,
        plot_slaved_gradient_scan, plot_slaved_projection, plot_zplus_heating,
    )

    n = 6
    run_dir = write_run(tmp_path / f"run_{mode}", {
        "time": list(np.linspace(0.0, 5.0, n)),
        "vA": [2.0] * n,
        "w_plus": [4.0] * n,
        "w_minus": [0.25] * n,
        "k_perp_plus": [4.0] * n,
        "k_perp_minus": [4.0] * n,
        "l_perp_plus": [0.5] * n,
        "l_perp_minus": [0.5] * n,
        "forcing_plus_k_f": [2.5] * n,
        "forcing_minus_k_f": [2.5] * n,
        "k_prl_plus": [1.0] * n,
        "k_prl_minus": [1.0] * n,
        "w_plus_align": [0.6] * n,
        "u_perp_rms": [2.0] * n,
        "b_perp_rms": [2.0] * n,
        "drho_rms": [0.3] * n,
        "du_par_rms": [0.4] * n,
        "db_par_rms": [0.6] * n,
        "V_rho_x": [-0.02] * n,
        "V_psi_x": [0.02] * n,
        "q_dcf": [0.05] * n,
        "q_ccr_source": [-0.01] * n,
        "acr_g": [-0.08] * n,
        "w_plus_rhs_forcing": [0.1] * n,
        "w_plus_rhs_dissipation": [-0.04] * n,
        "w_minus_rhs_dissipation": [-0.01] * n,
        "rms_lin_z_plus": [1.0] * n,
        "rms_lin_z_minus": [0.2] * n,
        "chi_rhs_plus_kzn0": [0.5] * n,
        "chi_rhs_minus_kzn0": [1.5] * n,
        "chi_s_drive": [0.8] * n,
    })

    out_flux = plot_flux_closure.main([str(run_dir), "--lperp", mode, "--blocks", "0"])
    assert out_flux.is_file()
    out_slaved = plot_slaved_projection.main([str(run_dir), "--lperp", mode])
    assert out_slaved.is_file()
    out_scan = plot_slaved_gradient_scan.main([str(run_dir), "--fields", "drho", "--zminus", "--lperp", mode])
    assert all(p.is_file() for p in out_scan)
    out_heat = plot_zplus_heating.main([str(run_dir), "--lperp", mode])
    assert out_heat.is_file()
    out_chia = plot_chi_a.main([str(run_dir), "--lperp", mode])
    assert out_chia.is_file()
    out_chirhs = plot_chi_rhs.main([str(run_dir), "--lperp", mode])
    assert out_chirhs.is_file()
    out_buoy = plot_buoyancy_mechanism.main([str(run_dir), "--lperp", mode])
    assert out_buoy.is_file()


def test_isotropic_eta_turb_changes_only_the_estimates_containing_it(tmp_path):
    """eta_mode="isotropic" is the paper's z+ l_perp/4 = 4 * 0.5 / 4, against 0.36 with the measured z+_x."""
    run_dir = write_run(tmp_path / "run", {
        "time": [0, 1], "w_plus": [4, 4], "w_minus": [1, 1], "k_perp_plus": [2, 2], "k_prl_plus": [1, 1],
        "w_plus_align": [0.6, 0.6], "drho_rms": [1, 1],
    })
    measured = rq.load_run(run_dir, ["drho"])
    isotropic = rq.load_run(run_dir, ["drho"], eta_mode="isotropic")
    np.testing.assert_allclose(measured.eta_turb, 0.36)
    np.testing.assert_allclose(isotropic.eta_turb, 0.5)
    for name in ("v_rho_x_predicted", "v_psi_x_predicted", "v_psi_x_db_par_predicted",
                 "v_psi_x_du_par_predicted", "q_dcf_predicted"):
        np.testing.assert_allclose(getattr(isotropic, name), getattr(measured, name) * 0.5 / 0.36)
    np.testing.assert_allclose(isotropic.predicted["drho"], measured.predicted["drho"])  # Eq. (47)
    np.testing.assert_allclose(isotropic.q_ccr_predicted, measured.q_ccr_predicted)  # Eq. (75)
    with pytest.raises(ValueError, match="Unknown eta_turb mode"):
        rq.load_run(run_dir, ["drho"], eta_mode="bogus")


def test_run_directory_accepts_any_file_inside_a_run(tmp_path):
    (tmp_path / "fullfields").mkdir()
    for name in ("spectra.csv", "fullfields/fullfield_0001.h5"):
        (tmp_path / name).touch()
        assert rq.run_directory(tmp_path / name) == tmp_path.resolve()
    assert rq.run_directory(tmp_path) == tmp_path.resolve()
    assert rq.resolve_run_dirs([str(tmp_path / "spectra.csv"), str(tmp_path)]) == [tmp_path.resolve()]


def test_merging_keeps_the_leftover_interval_and_the_integral():
    time = np.array([0.0, 1.0, 3.0, 4.0, 6.0, 7.0])
    rate = np.array([99.0, 1.0, 2.0, 3.0, 4.0, 5.0])  # row 0 has no interval, so 99 must not enter
    ends = rq.merged_interval_ends(time, 2)
    np.testing.assert_array_equal(ends, [0, 2, 4, 5])
    merged = rq.merged_rate(rate, time, ends)
    np.testing.assert_allclose(merged, [5 / 3, 11 / 3, 5])
    # The merged rates carry the same total as the saved ones, 1 + 4 + 3 + 8 + 5.
    assert np.sum(merged * np.diff(time[ends])) == pytest.approx(21.0)
    np.testing.assert_array_equal(rq.merged_interval_ends(time, 5), [0, 5])  # nothing left over


def test_interval_mean_and_block_error_weights():
    time = np.array([0.0, 1.0, 4.0, 5.0, 8.0])
    rate = np.array([99.0, 1.0, 5.0, 2.0, 6.0])
    rows = np.arange(1, 5)
    interval = np.diff(time)
    assert rq.interval_mean(rate, time, rows) == pytest.approx((1 + 15 + 2 + 18) / 8)
    # Block means: weighted (4, 5) and plain (3, 4), so the same scatter of 1 between the blocks.
    assert rq.block_error(rate[rows], 2, weights=interval) == pytest.approx(0.5)
    assert rq.block_error([1.0, 1.0, 5.0, 1.0], 2, weights=[1, 1, 3, 1]) == pytest.approx(1.5)
    assert rq.block_error([1.0, 1.0, 5.0, 1.0], 2) == pytest.approx(1.0)
    assert np.isnan(rq.block_error(rate[rows], 0)) and np.isnan(rq.block_error(rate[rows], 3))


def test_read_z_profiles_selects_the_window(tmp_path):
    with pytest.raises(ValueError, match="z_profiles.csv not found"):
        rq.read_z_profiles(tmp_path)
    lines = ["time,z,quantity,value"] + [f"{t},{z},w_plus,{10 * t + z}" for t in (0, 1, 2) for z in (0, 0.5)]
    (tmp_path / "z_profiles.csv").write_text("\n".join(lines), encoding="utf-8")
    times, z, profiles = rq.read_z_profiles(tmp_path, tmin=1)
    np.testing.assert_array_equal(times, [1, 2])
    np.testing.assert_array_equal(z, [0, 0.5])
    np.testing.assert_array_equal(profiles["w_plus"], [[10, 10.5], [20, 20.5]])


SINGLE_RUN_SCRIPTS = [
    "budget", "buoyancy_mechanism", "chi_a", "chi_rhs", "closure_summary", "dcf_acr_balance", "dcf_ccr_acr", "dissipation_split", "energy_budgets",
    "energy_flux", "energy_reservoirs", "energy_terms", "equilibrium_comparison", "flux_closure", "flux_decomposition", "flux_spectra", "flux_time",
    "forcing_modes", "fullfield", "heating_cancellation", "kpar0_energy", "kpar0_maps", "local_budget_signs", "net_heating", "scalars",
    "slaved_gradient_scan", "slaved_projection", "spectra", "spectra_prl", "spectra_states", "spectrum_2d",
    "stationarity", "z_profiles", "z_rms_terms", "zplus_heating",
]


@pytest.mark.parametrize("name", SINGLE_RUN_SCRIPTS)
def test_missing_run_data_gives_a_message_not_a_traceback(tmp_path, name):
    module = importlib.import_module(f"vis.plot_{name}")
    with pytest.raises(SystemExit) as error:
        module.main([str(tmp_path)])
    assert isinstance(error.value.code, str)  # a message; argparse errors have code 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["dcf_acr_balance", "dcf_ccr_acr", "energy_budgets", "flux_time", "net_heating"])
def test_average_must_be_positive(tmp_path, name, capsys):
    module = importlib.import_module(f"vis.plot_{name}")
    with pytest.raises(SystemExit):
        module.main([str(tmp_path), "--average", "0"])
    assert "--average must be at least 1" in capsys.readouterr().err
