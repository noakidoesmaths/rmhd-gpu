"""Tests for modal_max_nx/ny/nz logging and vis/plot_forcing_modes.py."""

from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

from rmhdgpu import forcing_control as core
from rmhdgpu.forcing_increment import apply as apply_increment
from rmhdgpu.run import run_simulation
from rmhdgpu.runfile import dump_toml, resolve_run_settings
from rmhdgpu.tests.controlled_forcing_helpers import configuration, context
from vis.plot_forcing_modes import main as plot_forcing_modes_main
from vis.plot_forcing_modes import summarize_dominant_modes


@pytest.mark.parametrize("planes", [None, [1, 2]])
def test_modal_max_indices_identify_the_planted_dominant_mode(planes, production_backend):
    config = configuration(backend=production_backend, planes=planes, both=False)
    state, control = context(config)
    eq = control.equation
    backend = state.backend

    # Boost one known mode inside the forced shell so it uniquely dominates density.
    target_pos = len(control.mode_nx) // 3
    expected_nx = int(control.mode_nx[target_pos])
    expected_ny = int(control.mode_ny[target_pos])
    expected_nz = int(control.mode_nz[target_pos])

    before = backend.to_numpy(eq.forcing_branch_values(control, state, "plus", control.indices)).copy()
    before[target_pos] *= 20.0
    eq.forcing_seed_branch(control, state, "plus", backend.asarray(before))

    event, = core.advance(control, state, 0.01, 0.01)
    assert event["modal_max_nx"] == expected_nx
    assert event["modal_max_ny"] == expected_ny
    assert event["modal_max_nz"] == expected_nz
    assert event["modal_max_mean"] > 0.5 * control.mode_count

    diag = core.diagnostics(control, state)
    assert diag["forcing_plus_modal_max_nx"] == expected_nx
    assert diag["forcing_plus_modal_max_ny"] == expected_ny
    assert diag["forcing_plus_modal_max_nz"] == expected_nz


def test_forcing_events_csv_and_plot_script_end_to_end(tmp_path):
    run_dir = tmp_path / "controlled_run"
    doc = {
        "output_dir": str(run_dir),
        "equations": {"type": "inhomogeneous_rmhd_rho"},
        "grid": {"Nx": 16, "Ny": 16, "Nz": 16},
        "backend": {"backend": "numpy"},
        "time": {"tmax": 0.04, "dt_init": 0.005, "use_variable_dt": False},
        "output": {"t_out_scal": 0.02, "t_out_spec": 0.0, "t_out_full": 0.0},
        "runtime": {"progress_output_every": 100, "project_kpar0": True},
        "physics": {"vA": 1.0, "cs2_over_vA2": 0.1, "K_rho0": 1.5, "g": 0.06, "K_p0": 1.0},
        "initial_condition": {
            "type": "random_spectrum_one_wave",
            "parameters": {"n_min_perp": 2.0, "n_max_perp": 3.0, "n_min_prl": 1.0, "n_max_prl": 2.0, "init_energy": 0.64, "seed": 1},
        },
        "forcing": {
            "use_forcing": True,
            "type": "controlled_shell",
            "forcing_seed": 20260904,
            "controlled_shell": {
                "k_sigma_min": 2.0,
                "k_sigma_max": 3.0,
                "kz_index": 1,
                "branches": ["plus"],
                "interval_max": 0.01,
                "phase_model": "random_increment_phase",
                "plus": {
                    "control": "target",
                    "target_scope": "branch_total",
                    "target_basis": "elsasser",
                    "target_quantity": "rms",
                    "target_value": 1.6,
                    "tau_F": 0.1,
                    "startup_energy_fraction": 1.0,
                },
            },
        },
    }
    input_path = tmp_path / "case.input"
    input_path.write_text(dump_toml(doc), encoding="utf-8")
    settings = resolve_run_settings(runfile_path=input_path)
    run_simulation(settings)

    events_path = run_dir / "forcing_events.csv"
    with events_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 3
    for col in ("modal_max_nx", "modal_max_ny", "modal_max_nz"):
        assert col in rows[0]
        assert all(row[col] != "" for row in rows)

    with (run_dir / "scalar_diagnostics.csv").open("r", encoding="utf-8", newline="") as handle:
        scal_rows = list(csv.DictReader(handle))
    for col in ("forcing_plus_modal_max_nx", "forcing_plus_modal_max_ny", "forcing_plus_modal_max_nz"):
        assert col in scal_rows[-1]

    out_png = plot_forcing_modes_main([str(run_dir)])
    assert out_png == run_dir / "forcing_modes_pileup.png"
    assert out_png.is_file() and out_png.stat().st_size > 0

    # Fallback path when forcing_events.csv is absent (reads scalar_diagnostics.csv).
    events_path.unlink()
    fallback_png = run_dir / "from_scalar.png"
    assert plot_forcing_modes_main([str(run_dir), "--output", str(fallback_png)]) == fallback_png
    assert fallback_png.is_file() and fallback_png.stat().st_size > 0


def test_plot_forcing_modes_handles_legacy_csv_without_mode_indices(tmp_path):
    legacy_dir = tmp_path / "legacy_run"
    legacy_dir.mkdir()
    with (legacy_dir / "forcing_events.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "branch", "modal_max_mean", "mode_count", "shell_fraction", "k_f"])
        for i in range(5):
            writer.writerow([0.5 * (i + 1), "plus", 4.0 + 3.0 * i, 20, 0.25 + 0.05 * i, 2.3 - 0.05 * i])

    out_png = plot_forcing_modes_main([str(legacy_dir)])
    assert out_png.is_file() and out_png.stat().st_size > 0
    assert summarize_dominant_modes({"time": np.array([1.0]), "modal_max_mean": np.array([5.0]), "mode_count": np.array([20.0])}) == []


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("branch", ["plus", "minus"])
def test_orthogonal_template_phase_exact_work_zero_overlap_and_isolation(precision, branch, production_backend):
    config = configuration(
        backend=production_backend,
        precision=precision,
        model="orthogonal_template_phase",
        power=True,
    )
    state, control = context(config)
    backend, eq = state.backend, control.equation
    eps = np.finfo(precision).eps
    opposite = "minus" if branch == "plus" else "plus"

    other_before = backend.to_numpy(eq.forcing_branch_values(control, state, opposite, control.indices)).copy()
    before = eq.forcing_branch_values(control, state, branch, control.indices).copy()
    old = backend.to_numpy(before).astype(np.complex128)
    weights = backend.to_numpy(control.weights).astype(np.float64)
    pre = math.fsum(weights * abs(old) ** 2)

    report = apply_increment(control, state, branch, dict(log_gain=0.02), before)
    after = backend.to_numpy(eq.forcing_branch_values(control, state, branch, control.indices)).astype(np.complex128)
    post = math.fsum(weights * abs(after) ** 2)

    assert post == pytest.approx(pre * math.exp(0.04), rel=32 * eps)
    assert report["phase_actual_work_f"] == pytest.approx(post - pre, abs=32 * np.finfo(float).eps * pre)
    assert abs(report["phase_overlap"]) < 64 * eps
    assert abs(report["phase_linear_work_f"]) < 64 * eps * pre
    assert report["phase_quadratic_work_f"] == pytest.approx(report["phase_actual_work_f"], rel=1e-4 if precision == "float32" else 1e-12)
    np.testing.assert_allclose(
        backend.to_numpy(eq.forcing_branch_values(control, state, opposite, control.indices)),
        other_before,
        rtol=32 * eps,
        atol=32 * eps * np.max(abs(other_before)),
    )


@pytest.mark.parametrize("empty_plane", [False, True])
def test_orthogonal_template_phase_multiplane_equal_norm_and_revival(empty_plane, production_backend):
    config = configuration(
        backend=production_backend,
        model="orthogonal_template_phase",
        planes=[1, 2, 3],
        report=True,
        both=False,
    )
    state, control = context(config)
    backend, eq = state.backend, control.equation
    eps = np.finfo(np.float64).eps

    before = eq.forcing_branch_values(control, state, "plus", control.indices).copy()
    scales = np.repeat([0.0 if empty_plane else 0.2, 1.0, 2.5], control.perpendicular_mode_count)
    before *= backend.asarray(scales, dtype=state.grid.real_dtype)
    eq.forcing_seed_branch(control, state, "plus", before)

    before = eq.forcing_branch_values(control, state, "plus", control.indices).copy()
    old = backend.to_numpy(before).astype(np.complex128)
    weights = backend.to_numpy(control.weights).astype(np.float64)
    pre = math.fsum(weights * abs(old) ** 2)

    report = apply_increment(control, state, "plus", dict(log_gain=0.02), before)
    after = backend.to_numpy(eq.forcing_branch_values(control, state, "plus", control.indices)).astype(np.complex128)
    post = math.fsum(weights * abs(after) ** 2)

    assert post == pytest.approx(pre * math.exp(0.04), rel=32 * eps)
    assert abs(report["phase_overlap"]) < 64 * eps
    np.testing.assert_allclose([report[f"nz{nz}_direction_norm2_f"] for nz in control.kz_indices], pre / 3.0, rtol=32 * eps)
    if empty_plane:
        assert report["nz1_actuator_post_f"] > 0.0


def test_orthogonal_template_phase_heals_single_mode_pileup_and_revives_zero_mode():
    config = configuration(model="orthogonal_template_phase", both=False)
    state, control = context(config)
    backend, eq = state.backend, control.equation

    # Plant an extreme pile-up: mode 0 holds >95% of shell energy and mode 1 is zero.
    planted = backend.to_numpy(eq.forcing_branch_values(control, state, "plus", control.indices)).copy()
    planted *= 0.1
    planted[0] *= 200.0
    planted[1] = 0.0
    eq.forcing_seed_branch(control, state, "plus", backend.asarray(planted))

    initial_density = backend.to_numpy(core.shell_density(control, state, "plus"))
    initial_max_mean = float(initial_density.max() * control.mode_count / initial_density.sum())
    assert initial_max_mean > 0.9 * control.mode_count
    assert initial_density[1] == 0.0

    # Simulate 40 steady-state cycles: slight uniform damping followed by positive kick.
    for _ in range(40):
        eq.forcing_apply_gain(control, state, "plus", math.exp(-0.02))
        before = eq.forcing_branch_values(control, state, "plus", control.indices).copy()
        apply_increment(control, state, "plus", dict(log_gain=0.02), before)

    final_density = backend.to_numpy(core.shell_density(control, state, "plus"))
    final_max_mean = float(final_density.max() * control.mode_count / final_density.sum())
    assert final_max_mean < 0.4 * initial_max_mean
    assert final_density[1] > 0.0


def test_orthogonal_template_phase_roundtrip_metadata_and_history(tmp_path):
    doc = {
        "equations": {"type": "inhomogeneous_rmhd_rho"},
        "grid": {"Nx": 16, "Ny": 16, "Nz": 16},
        "forcing": {
            "type": "controlled_shell",
            "use_forcing": True,
            "forcing_seed": 41,
            "controlled_shell": {
                "k_sigma_min": 2.0,
                "k_sigma_max": 3.0,
                "branches": ["plus"],
                "phase_model": "orthogonal_template_phase",
                "plus": {
                    "control": "target",
                    "target_scope": "branch_total",
                    "target_basis": "elsasser",
                    "target_quantity": "rms",
                    "target_value": 1.0,
                    "tau_F": 0.1,
                },
            },
        },
    }
    path = tmp_path / "orth.input"
    path.write_text(dump_toml(doc), encoding="utf-8")
    settings = resolve_run_settings(runfile_path=path)
    path.write_text(dump_toml(settings.resolved_document), encoding="utf-8")
    restored_settings = resolve_run_settings(runfile_path=path)
    assert restored_settings.config.controlled_shell == settings.config.controlled_shell

    state, control = context(configuration(model="orthogonal_template_phase", both=False))
    core.advance(control, state, 0.01, 0.01)
    core.write_metadata(control, tmp_path)
    meta = json.loads((tmp_path / "forcing_metadata.json").read_text(encoding="utf-8"))
    assert "orthogonal_template_phase" in meta

    saved = json.loads(json.dumps(core.forcing_history(control)))
    other, restored = context(configuration(model="orthogonal_template_phase", both=False), initialize=False)
    for name in state.field_names:
        other[name][...] = state[name]
    core.restore_forcing_history(restored, saved)
    assert core.advance(control, state, 0.01, 0.02) == core.advance(restored, other, 0.01, 0.02)
    for name in state.field_names:
        assert state.backend.to_numpy(state[name]).tobytes() == other.backend.to_numpy(other[name]).tobytes()


@pytest.mark.parametrize("damping_scope", ["low_k", "branch"])
@pytest.mark.parametrize("equation", ["alfvenic", "s09", "inhomogeneous_rmhd_rho"])
def test_wide_damping_scope_exact_work_branch_and_highk_isolation(damping_scope, equation, production_backend):
    config = configuration(
        backend=production_backend,
        equation=equation,
        model="orthogonal_template_phase",
        scope="branch_total",
        both=False,
    )
    config.controlled_shell.plus.damping_scope = damping_scope
    state, control = context(config)
    backend, eq = state.backend, control.equation
    grid = state.grid
    xp = backend.xp

    # Populate k_perp = 1 (below shell) and k_perp = 4 (above shell) in z+,
    # plus a nonzero z- field to verify exact branch isolation.
    def _add_branch_mode(nx_i, ny_i, nz_i, branch_name, amp):
        k2 = float(grid.kperp2[nx_i, ny_i, 0])
        vel_name = control.fields["velocity"]
        mag_name = control.fields["magnetic"]
        psi_sign = 0.5 if branch_name == "plus" else -0.5
        state[mag_name][nx_i, ny_i, nz_i] += psi_sign * amp / k2
        if vel_name == "phi":
            state[vel_name][nx_i, ny_i, nz_i] += (-0.5) * amp / k2
        else:
            state[vel_name][nx_i, ny_i, nz_i] += 0.5 * amp

    _add_branch_mode(1, 0, 1, "plus", 1e4)   # large overshoot at k_perp = 1 (below shell)
    _add_branch_mode(4, 0, 1, "plus", 5e3)   # high-k mode above k_sigma_max = 3
    _add_branch_mode(1, 1, 1, "minus", 4e3)  # opposite branch must stay untouched

    z_minus_before = backend.to_numpy(eq.forcing_branch_values(control, state, "minus", (slice(None), slice(None), slice(None)))).copy()
    high_k_before = complex(backend.to_numpy(eq.forcing_branch_values(control, state, "plus", (4, 0, 1))))
    total_before = core.branch_energy(control, state, "plus")
    assert total_before > control.native["plus"]["target_f"]

    event, = core.advance(control, state, 0.05, 0.05)
    total_after = core.branch_energy(control, state, "plus")

    assert event["log_gain"] < 0.0
    assert event["damping_scope"] == damping_scope
    assert event["floor_active"] == 0
    assert event["work_f"] == pytest.approx(total_after - total_before, rel=1e-12)
    assert event["work_f"] == pytest.approx(event["work_f_formula"], rel=1e-12)
    assert total_after < total_before

    # Opposite branch is untouched everywhere.
    z_minus_after = backend.to_numpy(eq.forcing_branch_values(control, state, "minus", (slice(None), slice(None), slice(None))))
    np.testing.assert_allclose(z_minus_after, z_minus_before, rtol=1e-12, atol=1e-12 * np.max(abs(z_minus_before)))

    # High-k mode above k_sigma_max is untouched for low_k, damped for branch.
    high_k_after = complex(backend.to_numpy(eq.forcing_branch_values(control, state, "plus", (4, 0, 1))))
    if damping_scope == "low_k":
        assert high_k_after == pytest.approx(high_k_before, rel=1e-13)
    else:
        assert abs(high_k_after) == pytest.approx(abs(high_k_before) * math.exp(event["log_gain"]), rel=1e-12)


def test_damping_scope_validation_and_unstable_stratification_budget_closure(tmp_path):
    with pytest.raises(ValueError, match="damping_scope"):
        core.ControlledBranchSettings(
            control="target", target_scope="branch_total", target_basis="elsasser",
            target_quantity="rms", target_value=1.0, damping_scope="invalid",
        )
    with pytest.raises(ValueError, match="damping_scope must be 'shell'"):
        core.ControlledBranchSettings(
            control="target", target_scope="shell", target_basis="elsasser",
            target_quantity="rms", target_value=1.0, damping_scope="low_k",
        )
    with pytest.raises(ValueError, match="damping_scope is incompatible"):
        core.ControlledBranchSettings(
            control="constant_power", power_basis="elsasser", epsilon=0.01, damping_scope="low_k",
        )

    # Short end-to-end unstable K_rho0 = -2.0 run with low_k damping: verify W+ budget closes
    # and W+ is pulled down when initialized above target_value (mostly at k_perp = 1).
    run_dir = tmp_path / "unstable_lowk"
    doc = {
        "output_dir": str(run_dir),
        "equations": {"type": "inhomogeneous_rmhd_rho"},
        "grid": {"Nx": 16, "Ny": 16, "Nz": 16},
        "backend": {"backend": "numpy"},
        "time": {"tmax": 0.4, "dt_init": 0.005, "use_variable_dt": False},
        "output": {"t_out_scal": 0.1, "t_out_spec": 0.0, "t_out_full": 0.0},
        "runtime": {"progress_output_every": 100, "project_kpar0": True},
        "physics": {"vA": 1.0, "cs2_over_vA2": 0.1, "K_rho0": -2.0, "g": 0.1, "K_p0": 0.0},
        "initial_condition": {
            "type": "random_spectrum_one_wave",
            "parameters": {"n_min_perp": 1.0, "n_max_perp": 3.0, "n_min_prl": 1.0, "n_max_prl": 2.0, "alpha": 4.67, "init_energy": 2.8, "seed": 1},
        },
        "forcing": {
            "use_forcing": True,
            "type": "controlled_shell",
            "forcing_seed": 20260904,
            "controlled_shell": {
                "k_sigma_min": 2.0,
                "k_sigma_max": 3.0,
                "kz_index": 1,
                "branches": ["plus"],
                "interval_max": 0.05,
                "phase_model": "orthogonal_template_phase",
                "plus": {
                    "control": "target",
                    "target_scope": "branch_total",
                    "target_basis": "elsasser",
                    "target_quantity": "rms",
                    "target_value": 3.0,
                    "tau_F": 0.1,
                    "startup_energy_fraction": 1.0,
                    "damping_scope": "low_k",
                },
            },
        },
    }
    input_path = tmp_path / "unstable.input"
    input_path.write_text(dump_toml(doc), encoding="utf-8")
    settings = resolve_run_settings(runfile_path=input_path)
    run_simulation(settings)

    with (run_dir / "scalar_diagnostics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    w_plus = np.array([float(r["w_plus"]) for r in rows])
    times = np.array([float(r["time"]) for r in rows])
    rhs_total = np.array([float(r["w_plus_rhs_total"]) for r in rows[1:]])
    # Starting at 2.8 (above target 2.25) with most energy at k_perp=1, low_k damping pulls W+ down near 2.25.
    assert w_plus[-1] < 2.35
    assert all(int(float(r["forcing_plus_floor_active"])) == 0 for r in rows)
    # W+ budget closes accurately including the wide low_k damping work.
    measured_dt = np.diff(w_plus) / np.diff(times)
    np.testing.assert_allclose(measured_dt, rhs_total, rtol=2e-2, atol=1e-3)


def test_lowk_peak_mode_detects_inner_kperp1_mode_separately_from_forced_shell(tmp_path, production_backend):
    config = configuration(backend=production_backend, model="orthogonal_template_phase", both=False)
    state, control = context(config)
    backend, eq = state.backend, control.equation
    grid = state.grid

    # Plant one dominant mode inside the forced shell (2 <= k_perp <= 3, kz = 1)
    # and a much larger unforced mode below the shell at (nx=0, ny=-1, nz=2).
    shell_pos = 2
    shell_nx = int(control.mode_nx[shell_pos])
    shell_ny = int(control.mode_ny[shell_pos])
    shell_nz = int(control.mode_nz[shell_pos])
    before = backend.to_numpy(eq.forcing_branch_values(control, state, "plus", control.indices)).copy()
    before[shell_pos] *= 15.0
    eq.forcing_seed_branch(control, state, "plus", backend.asarray(before))

    iy_neg1 = grid.Ny - 1
    k2_inner = float(grid.kperp2[0, iy_neg1, 0])
    amp_inner = 1e5
    state[control.fields["magnetic"]][0, iy_neg1, 2] += 0.5 * amp_inner / k2_inner
    if control.fields["velocity"] == "phi":
        state[control.fields["velocity"]][0, iy_neg1, 2] += -0.5 * amp_inner / k2_inner
    else:
        state[control.fields["velocity"]][0, iy_neg1, 2] += 0.5 * amp_inner

    event, = core.advance(control, state, 0.01, 0.01)
    assert (event["modal_max_nx"], event["modal_max_ny"], event["modal_max_nz"]) == (shell_nx, shell_ny, shell_nz)
    assert (event["lowk_max_nx"], event["lowk_max_ny"], event["lowk_max_nz"]) == (0, -1, 2)
    assert event["lowk_max_energy_f"] > event["modal_max_energy_f"]

    diag = core.diagnostics(control, state)
    assert (diag["forcing_plus_lowk_max_nx"], diag["forcing_plus_lowk_max_ny"], diag["forcing_plus_lowk_max_nz"]) == (0, -1, 2)

    # Verify vis/plot_forcing_modes.py renders both --map-scope low_k (auto) and --map-scope shell.
    run_dir = tmp_path / "lowk_plot_run"
    run_dir.mkdir()
    core.write_metadata(control, run_dir)
    with (run_dir / "forcing_events.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(event.keys()))
        writer.writeheader()
        writer.writerow(event)

    auto_png = run_dir / "auto_lowk.png"
    shell_png = run_dir / "shell_only.png"
    assert plot_forcing_modes_main([str(run_dir), "--output", str(auto_png)]) == auto_png
    assert plot_forcing_modes_main([str(run_dir), "--map-scope", "shell", "--output", str(shell_png)]) == shell_png
    assert auto_png.is_file() and auto_png.stat().st_size > 0
    assert shell_png.is_file() and shell_png.stat().st_size > 0
