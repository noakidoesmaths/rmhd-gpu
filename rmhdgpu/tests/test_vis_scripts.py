from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from vis.plot_chi_a import main as plot_chi_a_main
from vis.plot_chi_rhs import main as plot_chi_rhs_main
from vis.plot_fullfield import main as plot_fullfield_main
from vis.plot_scalars import main as plot_scalars_main
from vis.plot_spectra import main as plot_spectra_main


def test_plot_scalars_smoke(tmp_path) -> None:
    csv_path = tmp_path / "scalar_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "step", "alfvenic_energy", "total_energy_proxy"],
        )
        writer.writeheader()
        writer.writerow({"time": 0.0, "step": 0, "alfvenic_energy": 1.0, "total_energy_proxy": 1.2})
        writer.writerow({"time": 0.1, "step": 1, "alfvenic_energy": 0.9, "total_energy_proxy": 1.1})

    output_path = tmp_path / "scalars.png"
    result = plot_scalars_main([str(csv_path), "--output", str(output_path)])

    assert result == output_path.resolve()
    assert output_path.exists()


def test_plot_scalars_log_smoke_skips_nonpositive_columns(tmp_path) -> None:
    csv_path = tmp_path / "scalar_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "step", "positive_energy", "signed_budget"],
        )
        writer.writeheader()
        writer.writerow({"time": 0.0, "step": 0, "positive_energy": 1.0, "signed_budget": 0.1})
        writer.writerow({"time": 0.1, "step": 1, "positive_energy": 0.9, "signed_budget": -0.2})

    output_path = tmp_path / "scalars_log.png"
    result = plot_scalars_main(
        [str(csv_path), "--output", str(output_path), "--columns", "positive_energy", "signed_budget", "--log"]
    )

    assert result == output_path.resolve()
    assert output_path.exists()


@pytest.mark.parametrize("extra_args", [[], ["--log"]])
def test_plot_chi_a_smoke(tmp_path, extra_args) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with (run_dir / "scalar_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "w_plus", "k_perp_plus", "k_prl_plus", "vA"])
        writer.writeheader()
        writer.writerow({"time": 0.0, "w_plus": 0.04, "k_perp_plus": 2.0, "k_prl_plus": 1.0, "vA": 1.0})
        writer.writerow({"time": 0.1, "w_plus": 0.04, "k_perp_plus": 2.2, "k_prl_plus": 1.0, "vA": 1.0})

    result = plot_chi_a_main([str(run_dir), *extra_args])

    assert result == run_dir / "chi_a.png"
    assert result.exists()


@pytest.mark.parametrize("w_minus", [0.01, 0.0])
def test_plot_chi_rhs_smoke_with_ratio_panel(tmp_path, w_minus) -> None:
    """The chi_RMS/chi_A panel draws, and an all-blank ratio (z- = 0) does not break its log axis."""
    columns = {
        "vA": 1.0, "w_plus": 0.04, "w_minus": w_minus,
        "k_perp_plus": 2.0, "k_perp_minus": 2.0, "k_prl_plus": 1.0, "k_prl_minus": 1.0,
        "rms_lin_z_plus": 1.0, "rms_lin_z_minus": 0.5 if w_minus else 0.0,
        "chi_rhs_plus_kzn0": 0.2, "chi_rhs_minus_kzn0": 0.3, "chi_s_drive": 1.0,
    }
    with (tmp_path / "scalar_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", *columns])
        writer.writeheader()
        for time in np.linspace(0.0, 1.0, 5):
            writer.writerow({"time": time, **columns})

    assert plot_chi_rhs_main([str(tmp_path)]).is_file()


def test_plot_scalars_log_requires_positive_columns(tmp_path) -> None:
    csv_path = tmp_path / "scalar_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "step", "signed_budget"],
        )
        writer.writeheader()
        writer.writerow({"time": 0.0, "step": 0, "signed_budget": 0.1})
        writer.writerow({"time": 0.1, "step": 1, "signed_budget": -0.2})

    with pytest.raises(SystemExit, match="No strictly positive scalar columns"):
        plot_scalars_main([str(csv_path), "--columns", "signed_budget", "--log"])


def test_plot_spectra_smoke(tmp_path) -> None:
    csv_path = tmp_path / "spectra.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "step", "quantity", "kperp", "value"])
        writer.writeheader()
        for time_value in (0.0, 0.1):
            for quantity in ("u_perp", "b_perp"):
                for kperp, value in ((1.0, 1.0), (2.0, 0.5), (3.0, 0.25)):
                    writer.writerow(
                        {
                            "time": time_value,
                            "step": int(time_value * 10),
                            "quantity": quantity,
                            "kperp": kperp,
                            "value": value,
                        }
                    )

    output_dir = tmp_path / "spectra_plots"
    result = plot_spectra_main([str(csv_path), "--output-dir", str(output_dir)])

    assert result
    assert (output_dir / "u_perp.png").exists()
    assert (output_dir / "b_perp.png").exists()


@pytest.mark.parametrize("values", [(1., .5, .25), (1., -.5, 0.)])
def test_heating_plot_keeps_sign_and_omits_energy_slope(tmp_path, monkeypatch, values):
    from vis import plot_spectra

    path = tmp_path / "spectra.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "step", "quantity", "kperp", "value"])
        for kperp, value in enumerate(values, 1):
            writer.writerow([0., 0, "heating_total", kperp, value])

    def inspect(fig, *, output_path, show, plt):
        ax = fig.axes[0]
        assert len(ax.lines) == 1  # no k^-5/3 energy guide
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), values)
        assert ax.get_yscale() == ("symlog" if min(values) < 0 else "log")
        assert "loss" in ax.get_ylabel()
        plt.close(fig)

    monkeypatch.setattr(plot_spectra, "finalize_figure", inspect)
    plot_spectra.main([str(path), "--quantities", "heating_total"])


def test_plot_fullfield_smoke(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    snapshot_dir = tmp_path / "fullfields"
    snapshot_dir.mkdir()
    h5_path = snapshot_dir / "fullfield_0001.h5"
    with h5py.File(h5_path, "w") as handle:
        metadata = handle.create_group("metadata")
        metadata.create_dataset("x", data=np.linspace(0.0, 1.0, 4))
        metadata.create_dataset("y", data=np.linspace(0.0, 1.0, 4))
        metadata.create_dataset("z", data=np.linspace(0.0, 1.0, 4))
        metadata.create_dataset("field_names", data=np.asarray(["psi"], dtype=h5py.string_dtype()))
        group = handle.create_group("output")
        group.create_dataset("time", data=np.asarray(0.0))
        group.create_dataset("step", data=np.asarray(0))
        group.create_dataset("psi", data=np.arange(64, dtype=np.float64).reshape(4, 4, 4))

    output_dir = tmp_path / "fullfield_plots"
    result = plot_fullfield_main(
        [str(snapshot_dir), "--field", "psi", "--slice-dir", "z", "--output-dir", str(output_dir)]
    )

    assert result
    assert (output_dir / "psi_z_0001.png").exists()


def _write_long_spectra(path, k_column) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "step", "quantity", k_column, "value"])
        writer.writeheader()
        for time_value in (0.0, 0.1):
            for k_value in (0.0, 1.0, 2.0, 3.0, 4.0):
                value = 0.0 if k_value == 0.0 else k_value**-2.0
                writer.writerow({"time": time_value, "step": 0, "quantity": "z_plus", k_column: k_value, "value": value})


def test_scripts_take_the_run_directory_and_save_into_it(tmp_path) -> None:
    from vis.plot_budget import main as plot_budget_main
    from vis.plot_spectra_prl import main as plot_spectra_prl_main

    with (tmp_path / "scalar_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "step", "total_energy", "total_energy_rhs_acr_B", "total_energy_rhs_acr_g",
                         "total_energy_rhs_dissipation", "total_energy_rhs_total"])
        writer.writerow([0.0, 0, 1.0, 0.0, 0.0, 0.0, 0.0])
        writer.writerow([0.1, 1, 0.99, 0.01, -0.01, -0.1, -0.1])
    _write_long_spectra(tmp_path / "spectra.csv", "kperp")
    _write_long_spectra(tmp_path / "spectra_prl.csv", "kprl")

    assert plot_scalars_main([str(tmp_path)]) == tmp_path / "scalars.png"
    assert plot_budget_main([str(tmp_path)]) == tmp_path / "total_energy_budget.png"
    assert plot_budget_main([str(tmp_path), "--split-acr"]).is_file()
    assert plot_spectra_main([str(tmp_path)]) == [tmp_path / "spectra_plots" / "z_plus.png"]
    prl = plot_spectra_prl_main([str(tmp_path / "spectra_prl.csv"), "--alpha-prl", "2"])
    assert prl == [tmp_path / "spectra_prl_plots" / "z_plus.png"]
    assert all(path.is_file() for path in prl)


def test_plot_spectra_prl_fit_recovers_the_slope() -> None:
    from vis.plot_spectra_prl import fit_slope

    k = np.arange(1.0, 9.0)
    slope, stderr, k_fit, y_fit = fit_slope(k, 3.0 * k**-1.5)
    assert slope == pytest.approx(-1.5)
    assert stderr == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(y_fit, 3.0 * k_fit**-1.5)
    assert fit_slope(k, 3.0 * k**-1.5, fit_range=(7.5, 8.0)) is None  # fewer than 3 points


def test_plot_spectra_fits_the_time_averaged_slope(tmp_path, monkeypatch, capsys) -> None:
    """The window (t >= 6) holds (1 + a) k^-2 and (1 - a) k^-2, so only its mean is k^-2; earlier times are k^-4."""
    from vis import plot_spectra

    with (tmp_path / "spectra.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "step", "quantity", "kperp", "value"])
        for time in range(11):
            for k in np.arange(0.5, 10.0):
                wiggle = 0.0 if time == 10 else 0.5 * (-1) ** time * np.sin(k)
                value = k**-4.0 if time < 6 else (1.0 + wiggle) * k**-2.0
                value *= 1.0 if 2.0 < k < 7.0 else 50.0  # shells outside the fit range must not matter
                writer.writerow([time, time, "z_plus", k, value])
                writer.writerow([time, time, "V_rho_x", k, -value])

    legends = []

    def inspect(fig, *, output_path, show, plt):
        legend = fig.axes[0].get_legend()
        legends.append([] if legend is None else [text.get_text() for text in legend.get_texts()])
        plt.close(fig)

    monkeypatch.setattr(plot_spectra, "finalize_figure", inspect)
    plot_spectra.main([str(tmp_path), "--fit-range", "2", "7"])
    output = capsys.readouterr().out
    assert "z_plus: slope s=-2.0000 +/- 0.0000 (mean over t in [6, 10], 5 shells, k_perp in [2.5, 6.5])" in output
    assert "V_rho_x" not in output  # signed flux: no fit
    assert legends[0] == [] and any("slope $-2.00" in text for text in legends[1])

    plot_spectra.main([str(tmp_path), "--quantities", "z_plus", "--fit-range", "2", "3"])
    assert "no slope" in capsys.readouterr().out
    plot_spectra.main([str(tmp_path), "--quantities", "z_plus"])
    assert "slope" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        plot_spectra.main([str(tmp_path), "--tmin", "2"])


def test_plot_spectra_states_splits_alternating_amplitudes(tmp_path, capsys) -> None:
    """Snapshots alternate between E = 10 k^-2 and E = k^-2; the t = 0 snapshot (E = 100 k^-2) is left out."""
    from vis.plot_spectra_states import main as plot_spectra_states_main

    k_values = (0.0, 1.0, 2.0, 3.0, 4.0)
    with (tmp_path / "spectra.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "step", "quantity", "kperp", "value"])
        writer.writeheader()
        for step in range(9):
            amplitude = 100.0 if step == 0 else (10.0 if step % 2 else 1.0)
            for quantity, scale in (("z_minus", amplitude), ("drho", 1.0 / amplitude)):
                for k_value in k_values:
                    value = 0.0 if k_value == 0.0 else scale * k_value**-2.0
                    writer.writerow({"time": 0.5 * step, "step": step, "quantity": quantity,
                                     "kperp": k_value, "value": value})

    saved = plot_spectra_states_main([str(tmp_path), "--quantities", "z_minus", "drho",
                                      "--state-quantity", "z_minus"])
    assert saved == [tmp_path / "spectra_states_plots" / "z_minus.png",
                     tmp_path / "spectra_states_plots" / "drho.png"]
    assert all(path.is_file() for path in saved)

    # Each state holds 4 snapshots. drho is classified by z_minus, so its large
    # state is where drho itself is small.
    shape = sum(k**-2.0 for k in k_values[1:])
    lines = capsys.readouterr().out.splitlines()
    z_minus_line = next(line for line in lines if line.startswith("z_minus:"))
    drho_line = next(line for line in lines if line.startswith("drho:"))
    assert f"large state 4 snapshots, mean E_tot = {10.0 * shape:.4g}" in z_minus_line
    assert f"small state 4 snapshots, mean E_tot = {shape:.4g}" in z_minus_line
    assert f"large state 4 snapshots, mean E_tot = {0.1 * shape:.4g}" in drho_line

    with pytest.raises(SystemExit):  # a threshold above every snapshot leaves one state empty
        plot_spectra_states_main([str(tmp_path), "--quantities", "z_minus", "--threshold", "1e3"])


def _write_dissipation_run(run_dir, dissipation_toml) -> None:
    """Four snapshots of one field with E = 1 in each k shell, and total dissipation 1."""
    (run_dir / "resolved_config.toml").write_text(dissipation_toml, encoding="utf-8")
    with (run_dir / "scalar_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "total_energy", "total_energy_rhs_dissipation", "auto_dissipation_nu_perp"])
        for time in range(4):
            writer.writerow([float(time), 4.0, -1.0, 1.0e-3])
    for name, k_column, k_values in (("spectra.csv", "kperp", (0.5, 1.5, 2.5, 3.5)),
                                     ("spectra_prl.csv", "kprl", (0.0, 1.0, 2.0, 3.0))):
        with (run_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time", "step", "quantity", k_column, "value"])
            for time in range(4):
                for quantity in ("du_par", "z_plus"):  # z_plus must be left out of the total
                    for k_value in k_values:
                        writer.writerow([float(time), time, quantity, k_value, 1.0])


def test_plot_dissipation_split_takes_k_par_part_from_spectra_prl(tmp_path, capsys) -> None:
    from vis.plot_dissipation_split import main as plot_dissipation_split_main

    # eps_par = 2 nu_par sum k_par^2 E(k_par) = 2 * 0.01 * (0 + 1 + 4 + 9) = 0.28 of eps = 1.
    _write_dissipation_run(tmp_path, '[dissipation]\nmode = "auto"\nn_perp = 3\nn_par = 1\nnu_par = 0.01\n')
    output = plot_dissipation_split_main([str(tmp_path), "--nu-par", "0.02", "--tmin", "0"])
    assert output == tmp_path / "dissipation_split.png" and output.is_file()
    out = capsys.readouterr().out
    assert "eps = 1, eps_perp = 0.72, eps_par = 0.28 (28% of eps)" in out
    assert "Estimate with nu_par = 0.02: eps_par = 0.56" in out

    # Manual mode with different coefficients per field cannot be split.
    fields = "".join(f'[dissipation.{name}]\nnu_perp = 1e-3\nnu_par = {nu}\nn_perp = 3\nn_par = 1\n'
                     for name, nu in (("psi", 0.01), ("omega", 0.02)))
    _write_dissipation_run(tmp_path, '[dissipation]\nmode = "manual"\n' + fields)
    with pytest.raises(SystemExit, match="different dissipation coefficients"):
        plot_dissipation_split_main([str(tmp_path)])


@pytest.mark.parametrize("script, filename, k_column", [
    ("plot_spectra", "spectra.csv", "kperp"), ("plot_spectra_prl", "spectra_prl.csv", "kprl"),
])
def test_spectra_of_two_runs_share_axes_and_time_colours(tmp_path, monkeypatch, capsys, script, filename, k_column):
    import importlib

    module = importlib.import_module(f"vis.{script}")
    runs = [tmp_path / "first", tmp_path / "second"]
    # The second run is 100 times larger, ends later, and saved one more quantity.
    for path, scale, tmax, names in zip(runs, (1.0, 100.0), (1, 2), (["z_plus"], ["z_plus", "drho"])):
        path.mkdir()
        rows = [f"{t},0,{name},{k},{scale * k ** -2.0}" for t in (0, tmax) for name in names for k in (1, 2, 4, 8)]
        (path / filename).write_text("\n".join([f"time,step,quantity,{k_column},value", *rows]), encoding="utf-8")

    def inspect(fig, *, output_path, show, plt):
        first, second = fig.axes[:2]
        assert [ax.get_title().split("/")[-1] for ax in (first, second)] == ["first", "second"]
        for ax, scale in ((first, 1.0), (second, 100.0)):
            np.testing.assert_allclose(ax.lines[0].get_ydata(), scale * np.array([1, 2, 4, 8]) ** -2.0)
            assert ax.get_xscale() == ax.get_yscale() == "log"
        assert first.get_ylim() == second.get_ylim() and first.get_ylim()[1] >= 100.0
        assert first.get_xlim() == second.get_xlim()
        # The same colour means the same time: t = 0 agrees, the two last times (1 and 2) differ.
        assert first.lines[0].get_color() == second.lines[0].get_color()
        assert first.lines[1].get_color() != second.lines[1].get_color()
        plt.close(fig)

    monkeypatch.setattr(module, "finalize_figure", inspect)
    saved = module.main([str(path) for path in runs])
    assert saved == [tmp_path / f"{filename[:-4]}_plots_compare" / "z_plus.png"]
    assert "not compared: drho" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="first"):  # names the run that lacks it
        module.main([*map(str, runs), "--quantities", "drho"])


@pytest.mark.parametrize("script, filename, k_column", [
    ("plot_spectra", "spectra.csv", "kperp"), ("plot_spectra_prl", "spectra_prl.csv", "kprl"),
])
def test_two_quantities_side_by_side(tmp_path, monkeypatch, capsys, script, filename, k_column):
    import importlib

    module = importlib.import_module(f"vis.{script}")
    k = np.array([1, 2, 4, 8])
    slopes = {"drho": -1.0, "z_plus": -2.0}
    runs = [tmp_path / "first", tmp_path / "second"]
    for path in runs:
        path.mkdir()
        rows = [f"{t},0,{name},{ki},{100.0 ** slope * ki ** slope}"
                for t in (0, 1) for name, slope in slopes.items() for ki in k]
        (path / filename).write_text("\n".join([f"time,step,quantity,{k_column},value", *rows]), encoding="utf-8")
    panels = []

    def inspect(fig, *, output_path, show, plt):
        axes = fig.axes[:-1]  # the last one is the colour bar
        panels.append((axes[0].get_gridspec().get_geometry(), [ax.get_title() for ax in axes]))
        decades = [np.log10(ax.get_ylim()[1] / ax.get_ylim()[0]) for ax in axes]
        np.testing.assert_allclose(decades, decades[0])  # equal spans, so slopes compare by eye
        assert len({ax.get_xlim() for ax in axes}) == 1
        plt.close(fig)

    monkeypatch.setattr(module, "finalize_figure", inspect)
    chosen = ["--quantities", "z_plus", "drho", "--side-by-side"]
    z_plus, drho = module.LABELS["z_plus"], module.LABELS["drho"]
    folder = f"{filename[:-4]}_plots"
    assert module.main([str(runs[0]), *chosen]) == [runs[0] / folder / "z_plus_drho.png"]
    assert panels[0] == ((1, 2), [z_plus, drho])  # in the order given
    assert module.main([*map(str, runs), *chosen]) == [tmp_path / f"{folder}_compare" / "z_plus_drho.png"]
    assert panels[1][0] == (2, 2)
    assert [title.split("/")[-1] for title in panels[1][1]] == [
        f"first: {z_plus}", f"second: {z_plus}", f"first: {drho}", f"second: {drho}"]
    with pytest.raises(SystemExit):
        module.main([str(runs[0]), "--side-by-side"])
    assert "--side-by-side needs --quantities" in capsys.readouterr().err


def test_plot_spectra_guide_can_be_left_out(tmp_path, monkeypatch) -> None:
    from vis import plot_spectra

    rows = [f"0,0,z_plus,{k},{k ** -2.0}" for k in (1, 2, 4, 8)]
    (tmp_path / "spectra.csv").write_text("\n".join(["time,step,quantity,kperp,value", *rows]), encoding="utf-8")
    drawn = []

    def inspect(fig, *, output_path, show, plt):
        drawn.append((len(fig.axes[0].lines), fig.axes[0].get_legend() is not None))
        plt.close(fig)

    monkeypatch.setattr(plot_spectra, "finalize_figure", inspect)
    plot_spectra.main([str(tmp_path)])
    plot_spectra.main([str(tmp_path), "--no-guide"])
    assert drawn == [(2, True), (1, False)]  # the spectrum with its guide, then the spectrum alone
