"""Two-dimensional spectra E(k_perp, k_par) (`rmhdgpu.diagnostics.spectra_2d`)."""

from __future__ import annotations

import csv
from typing import Any

import numpy as np
import pytest

from rmhdgpu.backend import build_backend
from rmhdgpu.config import Config
from rmhdgpu.diagnostics.spectra import parallel_shell_spectrum, perpendicular_shell_spectrum
from rmhdgpu.diagnostics.spectra_2d import perp_prl_energy_spectra_from_state, perp_prl_shell_spectrum
from rmhdgpu.equations import available_equation_sets, get_equation_module
from rmhdgpu.fft import FFTManager
from rmhdgpu.grid import build_grid
from rmhdgpu.masks import build_dealias_mask
from rmhdgpu.output import Spectra2DDiagnosticsWriter
from rmhdgpu.run import main as run_main
from rmhdgpu.run import run_simulation
from rmhdgpu.runfile import dump_toml, resolve_run_settings
from rmhdgpu.state import State
from vis.plot_spectrum_2d import main as plot_spectrum_2d_main
from vis.plot_spectrum_2d import time_averaged_spectrum_2d

# vA = 1: the drho energy weight of the rho set is only exact there (see its derived_parameters).
PHYSICS = {"vA": 1.0, "cs2_over_vA2": 0.4, "g": 0.35, "K_p0": 0.9, "K_rho0": 2.1}
NOKIA_SETS = ("inhomogeneous_rmhd_rho", "inhomogeneous_rmhd_s")
# A cubic-ish 2 pi box, and a non-cubic, non-2 pi box (Config requires even Nz).
GRIDS = (
    dict(Nx=12, Ny=10, Nz=8),
    dict(Nx=8, Ny=12, Nz=6, Lx=3.0, Ly=5.0, Lz=7.0),
)


def _setup(backend_name: str = "numpy", **config_values: Any):
    if backend_name == "cupy":
        cupy = pytest.importorskip("cupy")
        try:
            cupy.zeros(1)
        except Exception as exc:  # pragma: no cover - depends on the machine
            pytest.skip(f"GPU unavailable: {exc}")
    config = Config(backend=backend_name, **config_values)
    backend = build_backend(config)
    return config, backend, build_grid(config, backend)


def _random_state(module: Any, config: Config, backend: Any, grid: Any, seed: int = 20261201) -> State:
    """Dealiased random fields of order one in every evolved variable."""
    fft = FFTManager(grid, backend)
    mask = build_dealias_mask(grid, backend)
    rng = np.random.default_rng(seed)
    state = State(grid, backend, field_names=module.FIELD_NAMES)
    for name in module.FIELD_NAMES:
        real = rng.standard_normal(grid.real_shape).astype(grid.real_dtype)
        state[name][...] = fft.r2c(backend.xp.asarray(real)) * mask
    return state


@pytest.mark.parametrize("shape", GRIDS)
@pytest.mark.parametrize("bin_scale", (1.0, 0.5))
def test_marginals_are_the_1d_spectra(shape, bin_scale):
    """Summing over k_par gives E(k_perp); summing over k_perp gives E(k_par)."""
    _, backend, grid = _setup(**shape)
    density = backend.xp.asarray(np.random.default_rng(1).random(grid.fourier_shape))
    bin_width = bin_scale * min(2 * np.pi / grid.Lx, 2 * np.pi / grid.Ly)

    kperp, kprl, spectrum = perp_prl_shell_spectrum(density, grid, backend, bin_width=bin_width)
    kperp_1d, e_perp = perpendicular_shell_spectrum(density, grid, backend, bin_width=bin_width)
    kprl_1d, e_prl = parallel_shell_spectrum(density, grid, backend)

    assert spectrum.shape == (kperp.size, kprl.size)
    np.testing.assert_array_equal(kperp, kperp_1d)
    np.testing.assert_array_equal(kprl, kprl_1d)
    np.testing.assert_allclose(spectrum.sum(axis=1), e_perp, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(spectrum.sum(axis=0), e_prl, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("iz", (0, 3, 4))  # kz = 0, interior, Nyquist (Nz = 8)
def test_single_mode_lands_in_one_bin_with_the_rfft_weight(iz):
    _, backend, grid = _setup(Nx=12, Ny=10, Nz=8)
    ix, iy = 2, 9  # ky index 9 is the negative ky = -1 mode
    density = np.zeros(grid.fourier_shape)
    density[ix, iy, iz] = 1.0

    kperp, kprl, spectrum = perp_prl_shell_spectrum(backend.xp.asarray(density), grid, backend)

    weight = 1.0 if iz in (0, grid.Nz // 2) else 2.0  # the omitted negative-kz half
    expected = weight / float(np.prod(grid.real_shape)) ** 2
    kperp_mode = float(np.sqrt(backend.to_numpy(grid.kperp2)[ix, iy, iz]))
    shell = int(np.floor(kperp_mode / (kperp[1] - kperp[0])))
    assert spectrum[shell, iz] == pytest.approx(expected, rel=1e-14)
    assert spectrum.sum() == pytest.approx(expected, rel=1e-14)
    assert kprl[iz] == pytest.approx(2 * np.pi * iz / grid.Lz)


@pytest.mark.parametrize("equation_set", available_equation_sets())
def test_total_sums_to_the_total_energy(equation_set):
    """Parseval: the 'total' map adds up to the solver's total_energy."""
    module = get_equation_module(equation_set)
    config, backend, grid = _setup(equation_set=equation_set, Nx=12, Ny=10, Nz=8, **PHYSICS)
    state = _random_state(module, config, backend, grid)

    spectra = perp_prl_energy_spectra_from_state(state, grid, backend, equation_module=module, params=config)

    assert {"kperp", "kprl", "total", "z_plus", "z_minus"} <= set(spectra)
    total = module.total_energy(state, grid, backend, config)
    assert spectra["total"].sum() == pytest.approx(total, rel=1e-10)


@pytest.mark.parametrize("equation_set", available_equation_sets())
def test_marginals_match_the_saved_1d_spectra(equation_set):
    """Nokia sets: every partition matches spectra.csv / spectra_prl.csv exactly.

    The older sets write z_plus/z_minus to spectra.csv with a (1/2) weight, so
    there the k_par-sum of the 2D z_plus is half of it (see the spectra_2d docstring).
    """
    module = get_equation_module(equation_set)
    config, backend, grid = _setup(equation_set=equation_set, Nx=12, Ny=10, Nz=8, **PHYSICS)
    state = _random_state(module, config, backend, grid)

    spectra = perp_prl_energy_spectra_from_state(state, grid, backend, equation_module=module, params=config)
    perp = module.perpendicular_energy_spectra(state, grid, backend, params=config)

    if equation_set in NOKIA_SETS:
        prl = module.parallel_energy_spectra(state, grid, backend, params=config)
        partitions = [name for name in spectra if name not in ("kperp", "kprl", "total")]
        assert set(partitions) == set(perp) - {"kperp"}
        for name in partitions:
            np.testing.assert_allclose(spectra[name].sum(axis=1), perp[name], rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(spectra[name].sum(axis=0), prl[name], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(spectra["z_plus"] + spectra["z_minus"], spectra["u_perp"] + spectra["b_perp"],
                                   rtol=1e-12, atol=1e-15 * spectra["u_perp"].max())
    else:
        for name in ("z_plus", "z_minus"):
            np.testing.assert_allclose(2.0 * spectra[name].sum(axis=1), perp[name], rtol=1e-12, atol=0.0)


def test_cupy_matches_numpy():
    shape = dict(equation_set="inhomogeneous_rmhd_rho", Nx=12, Ny=10, Nz=8, **PHYSICS)
    module = get_equation_module("inhomogeneous_rmhd_rho")
    results = []
    for backend_name in ("numpy", "cupy"):
        config, backend, grid = _setup(backend_name, **shape)
        state = _random_state(module, config, backend, grid)
        results.append(perp_prl_energy_spectra_from_state(state, grid, backend, equation_module=module, params=config))
    for key, values in results[0].items():
        np.testing.assert_allclose(results[1][key], values, rtol=1e-10, atol=1e-14 * np.max(np.abs(values)))


def test_writer_round_trips_through_the_vis_reader(tmp_path):
    """The CSV pivots back to the arrays, and the vis script averages over the time window."""
    kperp, kprl = np.array([0.5, 1.5, 2.5]), np.array([0.0, 1.0])
    first = np.arange(6.0).reshape(3, 2) + 1.0
    second = 3.0 * first
    writer = Spectra2DDiagnosticsWriter(tmp_path / "spectra_2d.csv")
    writer.write_spectra(time=0.0, step=0, spectra={"kperp": kperp, "kprl": kprl, "z_plus": first, "total": first})
    writer.write_spectra(time=1.0, step=4, spectra={"kperp": kperp, "kprl": kprl, "z_plus": second, "total": first})
    writer.close()

    k1, k2, mean, times = time_averaged_spectrum_2d(tmp_path / "spectra_2d.csv", "z_plus")
    np.testing.assert_array_equal(k1, kperp)
    np.testing.assert_array_equal(k2, kprl)
    np.testing.assert_allclose(mean, 2.0 * first)
    np.testing.assert_array_equal(times, [0.0, 1.0])
    _, _, late, _ = time_averaged_spectrum_2d(tmp_path / "spectra_2d.csv", "z_plus", tmin=0.5)
    np.testing.assert_allclose(late, second)

    output = plot_spectrum_2d_main([str(tmp_path), "--output", str(tmp_path / "map.png")])
    assert output.exists()

    with pytest.raises(ValueError):
        writer = Spectra2DDiagnosticsWriter(tmp_path / "bad.csv")
        try:
            writer.write_spectra(time=0.0, step=0, spectra={"kperp": kperp, "kprl": kprl, "z_plus": first.T})
        finally:
            writer.close()


DT = 1.0 / 1024


def _run(tmp_path, output):
    """A tiny rho-set run with the given [output] section; returns (settings, summary)."""
    module = get_equation_module("inhomogeneous_rmhd_rho")
    document = dict(
        output_dir="outputs",
        equations=dict(type="inhomogeneous_rmhd_rho"),
        grid=dict(Nx=12, Ny=12, Nz=8),
        backend=dict(backend="numpy"),
        physics=PHYSICS,
        time=dict(tmax=8 * DT, dt_init=DT, use_variable_dt=False),
        output=output,
        initial_condition=dict(type="random_spectrum", parameters=dict(init_energy=0.5, seed=3)),
        dissipation={name: dict(nu_perp=2e-3, nu_par=0.0, n_perp=1, n_par=1) for name in module.FIELD_NAMES},
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "spec2d.input"
    path.write_text(dump_toml(document))
    settings = resolve_run_settings(runfile_path=path)
    return settings, run_simulation(settings)


def _rows(csv_path):
    with open(csv_path, newline="") as handle:
        return list(csv.DictReader(handle))


def test_run_writes_spectra_2d_csv(tmp_path):
    settings, summary = _run(tmp_path, dict(t_out_scal=4 * DT, t_out_spec=0.0, t_out_spec2d=4 * DT, t_out_full=0.0))

    rows = _rows(summary["spectra_2d_csv"])
    assert list(rows[0]) == ["time", "step", "quantity", "kperp", "kprl", "value"]
    times = sorted({float(row["time"]) for row in rows})
    assert len(times) == 3  # t = 0, 4 dt, 8 dt
    assert {"total", "z_plus", "z_minus", "u_perp", "b_perp", "du_par", "db_par", "drho"} == {
        row["quantity"] for row in rows}
    # The last output is the final state, so its 'total' map adds up to the final energy.
    final_total = sum(float(row["value"]) for row in rows
                      if row["quantity"] == "total" and float(row["time"]) == times[-1])
    assert final_total == pytest.approx(summary["total_energy_final"], rel=1e-10)
    assert "t_out_spec2d = " in (settings.output_dir / "resolved_config.toml").read_text()


def test_spectra_2d_is_off_by_default(tmp_path):
    settings, summary = _run(tmp_path, dict(t_out_scal=4 * DT, t_out_spec=4 * DT, t_out_full=0.0))
    assert "spectra_2d_csv" not in summary
    assert not (settings.output_dir / "spectra_2d.csv").exists()


def test_spectra_2d_cadence_cli_override(tmp_path):
    """`--t-out-spec2d` on the command line overrides the input file."""
    _run(tmp_path / "base", dict(t_out_scal=4 * DT, t_out_spec=0.0, t_out_full=0.0))  # writes spec2d.input
    run_main([str(tmp_path / "base" / "spec2d.input"), "--t-out-spec2d", str(8 * DT),
              "--output-dir", str(tmp_path / "cli")])
    times = sorted({float(row["time"]) for row in _rows(tmp_path / "cli" / "spectra_2d.csv")})
    assert len(times) == 2  # t = 0, 8 dt
