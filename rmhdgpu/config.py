"""Configuration helpers for the rmhdgpu package."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from rmhdgpu.forcing_control import ControlledShellSettings


DEFAULT_EQUATION_SET = "s09"
DEFAULT_EQUATION_MODE = "nonlinear"


def _default_dissipation_for_fields(field_names: list[str]) -> dict[str, dict[str, float | int]]:
    template = {
        "nu_perp": 0.0,
        "nu_par": 0.0,
        "n_perp": 3,
        "n_par": 3,
    }
    return {name: deepcopy(template) for name in field_names}


def _default_field_energy_injection_rates(field_names: list[str]) -> dict[str, float]:
    return {name: 0.0 for name in field_names}


def _normalize_output_cadence(name: str, value: float | int | None) -> float:
    """Normalize output cadences so nonpositive values cleanly disable output."""

    if value is None:
        return 0.0
    cadence = float(value)
    if not np.isfinite(cadence):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    if cadence <= 0.0:
        return 0.0
    return cadence


@dataclass(slots=True)
class AutoDissipationSettings:
    """Controls the optional common auto-hyperdissipation mode.

    In manual mode the existing per-field dissipation dictionary is used
    unchanged. In auto mode, the perpendicular coefficient is adapted from a
    shell-energy measurement near the chosen dissipation scale and then applied
    uniformly to every evolved field.
    """

    mode: str = "manual"
    n_perp: int = 3
    n_par: int = 3
    nu_par: float = 0.0
    kd_fraction: float = 0.6
    shell_half_width: float = 0.5
    update_every: int = 10
    smooth_factor: float = 0.2
    nu_min: float = 1.0e-12
    nu_max: float = 1.0e2
    max_update_factor: float = 2.0
    # Which energy the controller measures in the k_d shell: "total" (every
    # evolved field, the solver's total_energy) or "alfvenic" (u_perp + b_perp
    # only). "alfvenic" keeps a passive scalar such as drho at g = 0, whose size
    # is set by the arbitrary K_rho0, from changing nu.
    shell_energy: str = "total"

    def __post_init__(self) -> None:
        if self.mode not in {"manual", "auto"}:
            raise ValueError(
                f"auto_dissipation.mode must be 'manual' or 'auto'; got {self.mode!r}."
            )
        if self.shell_energy not in {"total", "alfvenic"}:
            raise ValueError(
                f"auto_dissipation.shell_energy must be 'total' or 'alfvenic'; got {self.shell_energy!r}."
            )

        for name in ("n_perp", "n_par", "update_every"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or int(value) <= 0:
                raise ValueError(f"auto_dissipation.{name} must be a positive integer; got {value!r}.")
            setattr(self, name, int(value))

        for name in ("nu_par", "kd_fraction", "shell_half_width", "smooth_factor", "nu_min", "nu_max"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"auto_dissipation.{name} must be finite; got {value!r}.")
            setattr(self, name, value)

        if self.nu_par < 0.0:
            raise ValueError(f"auto_dissipation.nu_par must be nonnegative; got {self.nu_par!r}.")
        if self.kd_fraction <= 0.0 or self.kd_fraction > 1.0:
            raise ValueError(
                f"auto_dissipation.kd_fraction must lie in (0, 1]; got {self.kd_fraction!r}."
            )
        if self.shell_half_width < 0.0:
            raise ValueError(
                f"auto_dissipation.shell_half_width must be nonnegative; got {self.shell_half_width!r}."
            )
        if self.smooth_factor < 0.0 or self.smooth_factor > 1.0:
            raise ValueError(
                f"auto_dissipation.smooth_factor must lie in [0, 1]; got {self.smooth_factor!r}."
            )
        if self.nu_min < 0.0:
            raise ValueError(f"auto_dissipation.nu_min must be nonnegative; got {self.nu_min!r}.")
        if self.nu_max <= 0.0:
            raise ValueError(f"auto_dissipation.nu_max must be positive; got {self.nu_max!r}.")
        if self.nu_min > self.nu_max:
            raise ValueError(
                f"auto_dissipation.nu_min must be <= nu_max; got nu_min={self.nu_min}, nu_max={self.nu_max}."
            )

        self.max_update_factor = float(self.max_update_factor)
        if not np.isfinite(self.max_update_factor) or self.max_update_factor < 1.0:
            raise ValueError(
                "auto_dissipation.max_update_factor must be finite and >= 1.0; "
                f"got {self.max_update_factor!r}."
            )

    @property
    def enabled(self) -> bool:
        return self.mode == "auto"


@dataclass(slots=True)
class Config:
    """Container for simulation-wide parameters.

    The configuration is intentionally explicit. Forcing values named
    ``epsilon`` are mean quadratic-energy injection rates; they are not raw
    potential or field amplitudes. Dtypes are normalized to NumPy dtype objects
    so they can be reused consistently by NumPy and CuPy backends.
    """

    equation_set: str = DEFAULT_EQUATION_SET
    equation_mode: str = DEFAULT_EQUATION_MODE
    Nx: int = 16
    Ny: int = 16
    Nz: int = 16
    Lx: float = 2.0 * np.pi
    Ly: float = 2.0 * np.pi
    Lz: float = 2.0 * np.pi
    backend: str = "numpy"
    fft_workers: int | None = None
    real_dtype: Any = np.float64
    complex_dtype: Any = np.complex128
    tmax: float = 1.0
    dt_init: float = 1.0e-2
    cfl_number: float = 0.3
    dt_min: float | None = None
    dt_max: float | None = None
    use_variable_dt: bool = True
    runtime_check_every: int = 10
    progress_output_every: int | None = 100
    fail_on_nonfinite: bool = True
    project_kpar0: bool = False
    project_ky0: bool = False
    project_kx0: bool = False
    t_out_scal: float = 0.1
    t_out_spec: float = 0.0
    # Cadence of z_profiles.csv (equation sets with a `z_profiles` hook).
    # None means "same as t_out_spec"; a separate value lets the profiles be
    # saved finely without crowding the spectra.
    t_out_prof: float | None = None
    # Cadence of energy_flux.csv (shell-by-shell energy transfer, see
    # rmhdgpu/diagnostics/energy_flux.py). None means "same as t_out_spec".
    t_out_flux: float | None = None
    # Cadence of spectra_2d.csv, E(k_perp, k_par) (see
    # rmhdgpu/diagnostics/spectra_2d.py). Off by default and independent of
    # t_out_spec, since each output is Nshell x Nkz rows per quantity.
    t_out_spec2d: float = 0.0
    t_out_full: float = 0.0
    dealias: bool = True
    dealias_mode: str = "two_thirds"
    vA: float = 1.0
    cs2_over_vA2: float = 1.0
    N2: float = 1.0
    g: float = 0.0
    K_p0: float = 0.0
    K_rho0: float = 0.0
    use_forcing: bool = False
    forcing_type: str = "stochastic"
    controlled_shell: ControlledShellSettings | dict[str, Any] | None = None
    forcing_mode: str = "field"
    n_min_force: float = 1.0
    n_max_force: float = 3.0
    alpha_force: float = 0.0
    field_energy_injection_rates: dict[str, float] | None = None
    epsilon_plus: float = 0.0
    epsilon_minus: float = 0.0
    forcing_seed: int | None = None
    field_names: list[str] | None = None
    dissipation: dict[str, dict[str, float | int]] | None = None
    auto_dissipation: AutoDissipationSettings | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        from rmhdgpu.equations import get_equation_module

        self.equation_set = str(self.equation_set)
        self.equation_mode = str(self.equation_mode)
        if self.equation_mode not in {"nonlinear", "linear"}:
            raise ValueError(
                f"equation_mode must be 'nonlinear' or 'linear'; got {self.equation_mode!r}."
            )
        try:
            equation_module = get_equation_module(self.equation_set)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if self.field_names is None:
            self.field_names = list(equation_module.FIELD_NAMES)
        else:
            self.field_names = list(self.field_names)

        for name in ("Nx", "Ny", "Nz"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}.")

        if self.Nz % 2 != 0:
            raise ValueError(f"Nz must be even for the rFFT layout; got Nz={self.Nz}.")

        for name in ("Lx", "Ly", "Lz"):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive; got {value!r}.")
            setattr(self, name, value)

        for name in ("tmax", "dt_init", "cfl_number"):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive; got {value!r}.")
            setattr(self, name, value)

        for name in ("t_out_scal", "t_out_spec", "t_out_spec2d", "t_out_full"):
            setattr(self, name, _normalize_output_cadence(name, getattr(self, name)))
        if self.t_out_prof is None:
            self.t_out_prof = self.t_out_spec
        self.t_out_prof = _normalize_output_cadence("t_out_prof", self.t_out_prof)
        if self.t_out_flux is None:
            self.t_out_flux = self.t_out_spec
        self.t_out_flux = _normalize_output_cadence("t_out_flux", self.t_out_flux)

        if self.dt_min is not None:
            self.dt_min = float(self.dt_min)
            if self.dt_min <= 0.0:
                raise ValueError(f"dt_min must be positive when provided; got {self.dt_min!r}.")

        if self.dt_max is not None:
            self.dt_max = float(self.dt_max)
            if self.dt_max <= 0.0:
                raise ValueError(f"dt_max must be positive when provided; got {self.dt_max!r}.")

        if self.dt_min is not None and self.dt_max is not None and self.dt_min > self.dt_max:
            raise ValueError(
                f"dt_min must be <= dt_max; got dt_min={self.dt_min}, dt_max={self.dt_max}."
            )

        if self.backend not in {"numpy", "scipy_cpu", "cupy"}:
            raise ValueError(
                f"backend must be 'numpy', 'scipy_cpu', or 'cupy'; got {self.backend!r}."
            )

        if self.fft_workers is not None:
            if not isinstance(self.fft_workers, (int, np.integer)) or self.fft_workers <= 0:
                raise ValueError(
                    f"fft_workers must be a positive integer when provided; got {self.fft_workers!r}."
                )
            self.fft_workers = int(self.fft_workers)

        if not isinstance(self.use_variable_dt, bool):
            raise ValueError(f"use_variable_dt must be bool; got {self.use_variable_dt!r}.")
        if not isinstance(self.fail_on_nonfinite, bool):
            raise ValueError(f"fail_on_nonfinite must be bool; got {self.fail_on_nonfinite!r}.")
        if not isinstance(self.project_kpar0, bool):
            raise ValueError(f"project_kpar0 must be bool; got {self.project_kpar0!r}.")
        if not isinstance(self.project_ky0, bool):
            raise ValueError(f"project_ky0 must be bool; got {self.project_ky0!r}.")
        if not isinstance(self.project_kx0, bool):
            raise ValueError(f"project_kx0 must be bool; got {self.project_kx0!r}.")
        if not isinstance(self.use_forcing, bool):
            raise ValueError(f"use_forcing must be bool; got {self.use_forcing!r}.")
        self.forcing_mode = str(self.forcing_mode)
        if self.forcing_mode not in {"field", "elsasser"}:
            raise ValueError(
                "forcing_mode must be 'field' or 'elsasser'; "
                f"got {self.forcing_mode!r}."
            )
        if not isinstance(self.runtime_check_every, (int, np.integer)) or self.runtime_check_every <= 0:
            raise ValueError(
                f"runtime_check_every must be a positive integer; got {self.runtime_check_every!r}."
            )
        self.runtime_check_every = int(self.runtime_check_every)
        if self.progress_output_every is not None:
            if not isinstance(self.progress_output_every, (int, np.integer)) or self.progress_output_every <= 0:
                raise ValueError(
                    f"progress_output_every must be a positive integer when provided; "
                    f"got {self.progress_output_every!r}."
                )
            self.progress_output_every = int(self.progress_output_every)

        self.real_dtype = np.dtype(self.real_dtype)
        self.complex_dtype = np.dtype(self.complex_dtype)

        if self.real_dtype.kind != "f":
            raise ValueError(
                f"real_dtype must be a real floating dtype; got {self.real_dtype}."
            )
        if self.complex_dtype.kind != "c":
            raise ValueError(
                f"complex_dtype must be a complex dtype; got {self.complex_dtype}."
            )

        if len(self.field_names) == 0:
            raise ValueError("field_names must contain at least one field.")
        if len(set(self.field_names)) != len(self.field_names):
            raise ValueError(f"field_names must be unique; got {self.field_names!r}.")

        self.n_min_force = float(self.n_min_force)
        self.n_max_force = float(self.n_max_force)
        self.alpha_force = float(self.alpha_force)
        if self.n_min_force < 0.0:
            raise ValueError(f"n_min_force must be nonnegative; got {self.n_min_force!r}.")
        if self.n_max_force <= self.n_min_force:
            raise ValueError(
                f"n_max_force must be greater than n_min_force; got "
                f"n_min_force={self.n_min_force}, n_max_force={self.n_max_force}."
            )
        if self.alpha_force < 0.0:
            raise ValueError(f"alpha_force must be nonnegative; got {self.alpha_force!r}.")
        self.vA = float(self.vA)
        self.cs2_over_vA2 = float(self.cs2_over_vA2)
        self.N2 = float(self.N2)
        self.g = float(self.g)
        self.K_p0 = float(self.K_p0)
        self.K_rho0 = float(self.K_rho0)
        if not np.isfinite(self.N2):
            raise ValueError(f"N2 must be finite; got {self.N2!r}.")
        if self.N2 == 0.0:
            raise ValueError(f"N2 must be nonzero; got {self.N2!r}.")
        if self.forcing_seed is not None:
            if not isinstance(self.forcing_seed, (int, np.integer)):
                raise ValueError(
                    f"forcing_seed must be an integer when provided; got {self.forcing_seed!r}."
                )
            self.forcing_seed = int(self.forcing_seed)

        if self.field_energy_injection_rates is None:
            self.field_energy_injection_rates = _default_field_energy_injection_rates(
                self.field_names
            )
        else:
            self.field_energy_injection_rates = deepcopy(
                self.field_energy_injection_rates
            )

        force_keys = set(self.field_energy_injection_rates)
        valid_keys = set(self.field_names)
        extra_force_keys = sorted(force_keys - valid_keys)
        if extra_force_keys:
            raise ValueError(
                "field_energy_injection_rates keys must be a subset of field_names; "
                f"unexpected keys: {extra_force_keys}."
            )

        cleaned_injection_rates = _default_field_energy_injection_rates(self.field_names)
        for field_name, rate in self.field_energy_injection_rates.items():
            rate_value = float(rate)
            if not np.isfinite(rate_value) or rate_value < 0.0:
                raise ValueError(
                    "field_energy_injection_rates"
                    f"[{field_name!r}] must be finite and nonnegative; got {rate_value!r}."
                )
            cleaned_injection_rates[field_name] = rate_value
        self.field_energy_injection_rates = cleaned_injection_rates

        self.epsilon_plus = float(self.epsilon_plus)
        self.epsilon_minus = float(self.epsilon_minus)
        for name in ("epsilon_plus", "epsilon_minus"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative; got {value!r}.")

        if self.forcing_mode == "field" and (
            self.epsilon_plus != 0.0 or self.epsilon_minus != 0.0
        ):
            raise ValueError(
                "epsilon_plus and epsilon_minus must be zero when forcing_mode='field'."
            )

        if self.forcing_mode == "elsasser":
            if "psi" not in valid_keys or not ({"phi", "omega"} & valid_keys):
                raise ValueError(
                    "forcing_mode='elsasser' requires a 'psi' field and either a 'phi' "
                    "or 'omega' field."
                )
            alfvenic_storage = {"psi", "phi", "omega"} & valid_keys
            duplicate_rates = {
                name: self.field_energy_injection_rates[name]
                for name in sorted(alfvenic_storage)
                if self.field_energy_injection_rates[name] != 0.0
            }
            if duplicate_rates:
                raise ValueError(
                    "Alfvenic fields cannot also have field_energy_injection_rates when "
                    "forcing_mode='elsasser'; use epsilon_plus and epsilon_minus instead. "
                    f"Nonzero conflicting rates: {duplicate_rates}."
                )

        if self.dissipation is None:
            self.dissipation = _default_dissipation_for_fields(self.field_names)
        else:
            self.dissipation = deepcopy(self.dissipation)

        if self.auto_dissipation is None:
            self.auto_dissipation = AutoDissipationSettings()
        elif isinstance(self.auto_dissipation, dict):
            self.auto_dissipation = AutoDissipationSettings(**deepcopy(self.auto_dissipation))
        elif not isinstance(self.auto_dissipation, AutoDissipationSettings):
            raise ValueError(
                "auto_dissipation must be an AutoDissipationSettings instance, a dict, or None; "
                f"got {type(self.auto_dissipation).__name__}."
            )

        dissipation_keys = set(self.dissipation)
        expected_keys = set(self.field_names)
        if dissipation_keys != expected_keys:
            missing = sorted(expected_keys - dissipation_keys)
            extra = sorted(dissipation_keys - expected_keys)
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys: {missing}")
            if extra:
                parts.append(f"unexpected keys: {extra}")
            detail = ", ".join(parts)
            raise ValueError(
                "dissipation keys must match field_names exactly; " + detail + "."
            )

        cleaned_dissipation: dict[str, dict[str, float | int]] = {}
        for field_name in self.field_names:
            entry = deepcopy(self.dissipation[field_name])
            for coeff_name in ("nu_perp", "nu_par"):
                if coeff_name not in entry:
                    raise ValueError(
                        f"dissipation[{field_name!r}] is missing coefficient {coeff_name!r}."
                    )
                entry[coeff_name] = float(entry[coeff_name])
                if entry[coeff_name] < 0.0:
                    raise ValueError(
                        f"dissipation[{field_name!r}][{coeff_name!r}] must be nonnegative; "
                        f"got {entry[coeff_name]!r}."
                    )

            for order_name in ("n_perp", "n_par"):
                if order_name not in entry:
                    raise ValueError(
                        f"dissipation[{field_name!r}] is missing order {order_name!r}."
                    )
                order = entry[order_name]
                if not isinstance(order, (int, np.integer)) or order < 0:
                    raise ValueError(
                        f"dissipation[{field_name!r}][{order_name!r}] must be a nonnegative integer; "
                        f"got {order!r}."
                    )
            cleaned_dissipation[field_name] = entry

        self.dissipation = cleaned_dissipation

        if self.forcing_type not in {"stochastic", "controlled_shell"}:
            raise ValueError("forcing_type must be 'stochastic' or 'controlled_shell'.")
        if self.forcing_type == "stochastic":
            if self.controlled_shell is not None:
                raise ValueError("controlled_shell settings require forcing_type='controlled_shell'.")
        else:
            if not callable(getattr(equation_module, "forcing_fields", None)):
                raise ValueError("controlled_shell forcing only supports equations with declared forcing hooks.")
            equation_module.forcing_fields(self)
            if isinstance(self.controlled_shell, dict):
                try:
                    self.controlled_shell = ControlledShellSettings(**deepcopy(self.controlled_shell))
                except TypeError as exc:
                    raise ValueError(f"Invalid controlled_shell settings: {exc}") from exc
            elif not isinstance(self.controlled_shell, ControlledShellSettings):
                raise ValueError("controlled_shell forcing requires an explicit settings table.")
            else:
                self.controlled_shell = deepcopy(self.controlled_shell)
            if (any(self.field_energy_injection_rates.values()) or self.forcing_mode != "field" or self.epsilon_plus or self.epsilon_minus) or (self.n_min_force, self.n_max_force, self.alpha_force) != (1.0, 3.0, 0.0):
                raise ValueError("Stochastic forcing settings are incompatible with controlled_shell forcing.")
            if not 1 <= self.controlled_shell.kz_index < self.Nz//2:
                raise ValueError("kz_index must exclude zero and Nyquist: 1 <= kz_index < Nz/2.")
            if self.forcing_seed is None:
                self.forcing_seed = 0
            if self.forcing_seed < 0:
                raise ValueError("Controlled forcing_seed must be nonnegative.")
            for branch in self.controlled_shell.branches:
                spec = getattr(self.controlled_shell, branch)
                native = equation_module.forcing_native_parameters(spec, self, branch)
                spec.gamma_max = native["gamma_max"]
                if spec.control == "target":
                    spec.tau_F = native["tau_F"]
            if self.controlled_shell.interval_max is None:
                self.controlled_shell.interval_max = 0.1/(2*np.pi*self.controlled_shell.kz_index/self.Lz*self.vA)


def config_to_dict(config: Config) -> dict[str, Any]:
    """Return a deep-copied plain-Python representation of a `Config`."""

    data = asdict(config)
    data["real_dtype"] = str(np.dtype(config.real_dtype))
    data["complex_dtype"] = str(np.dtype(config.complex_dtype))
    return data


def default_config_dict() -> dict[str, Any]:
    """Return the fully resolved default configuration as a plain dict."""

    return config_to_dict(Config())


def default_config_dict_for_equation(equation_set: str) -> dict[str, Any]:
    """Return resolved default configuration values for one equation set."""

    values = config_to_dict(Config(equation_set=equation_set))
    # Unset means "follow t_out_spec"; keep it unset here so an input file that
    # only sets t_out_spec still gets z-profiles at that cadence.
    values["t_out_prof"] = None
    values["t_out_flux"] = None
    return values
