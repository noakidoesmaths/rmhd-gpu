"""Derived quantities and closure estimates of an inhomogeneous RMHD run, from its saved outputs.

This is the one place where the measured quantities and the closure estimates
of Squire et al. (arXiv:2607.08036) are defined. The plot scripts in vis/ only
draw what `load_run` returns, so a definition cannot differ between plots.
Only scalar_diagnostics.csv and input_copy.input are read. Every quantity is
one value per saved time, in code units.

Elsasser convention, as in the paper and the solver:

    z^± = delta u_perp ∓ delta B_perp/sqrt(4 pi rho_0)

z+ is the launched (or forced) wave and z- the wave it reflects into. Every
scale is taken from z+:

    z±_rms    = 2 sqrt(W±)                  the solver saves W± = <|z±|^2>/4
    z+_x      = rms(z+_x) = w_plus_align z+_rms,   the part of z+ along the gradient x
    l_perp    = 1 / k_perp_plus  (mode="mean", default),
                <1/k_perp>       (mode="integral", from l_perp_plus or spectra.csv fallback), or
                1 / k_f          (mode="forcing", from forcing_plus_k_f)
    chi_A     = z+_rms / (l_perp vA k_prl_plus)

The closure (slaving) estimates. A fluid element moves a distance
xi_x ~ (l_perp/z+_rms) z+_x along the background gradient in one eddy time,
with u_x ~ z+_x/2, and each compressive field picks up f ~ F_f xi_x. The paper
assumes isotropy, z+_x = z+_rms/sqrt(2) (Eq. 48); here the measured z+_x is
used instead, because stratification (g != 0) suppresses motion along x.

    measured                          estimate
    rms(f), f = drho, du_par, db_par  |F_f| l_perp z+_x / z+_rms                    Eq. (47)
    z-_rms / z+_rms                   l_perp |g| rms(drho) / z+_rms^2               Eq. (73)
    V_rho_x = <drho u_x>              eta_turb F_rho                                Eq. (80)
    V_psi_x                           eta_turb F_psi,  F_psi = F_u + vS^2/vA^2 F_B  Eq. (85)
    q_dcf  (DCF heating of z+)        -g F_rho eta_turb                             Eq. (69)
    q_ccr  (CCR heating of z+)        |g F_rho| l_perp z+_x / 4                     Eq. (75)
    q_acr  = g (V_rho_x - V_psi_x)    g eta_turb (F_rho - F_psi)                    Eq. (78)

V_psi_x is the sum of two parts, each with its own share of the Eq. (85) estimate:

    V_psi_x_db_par = <db_par u_x>          eta_turb (vS^2/vA^2) F_B
    V_psi_x_du_par = -<du_par b_x>/vA      eta_turb F_u

with the turbulent diffusivity eta_turb = <xi_x u_x> = l_perp z+_x^2 / (2 z+_rms)
(eta_mode="measured", the default), or the paper's isotropic z+_rms l_perp / 4
(eta_mode="isotropic"; --eta-turb in the scripts). The choice changes only the
estimates containing eta_turb: V_rho_x, V_psi_x and q_dcf. Eqs. (47) and (75)
always use the measured z+_x.
The ACR channels are the fluxes times constants, acr_g = g V_rho_x and
acr_B = -vA^2 K_b0 V_psi_x, so the V estimates are also their estimates.
F_f are the background drives (Eq. 46) from compressive_channels.

The measured CCR heating is the W+ dissipation rate, -w_plus_rhs_dissipation:
z-.grad z+ moves no net W+, it only carries it to small scales where the
hyperviscosity removes it. That reading holds in a steady state with z+-only
forcing; it is not the saved q_ccr_source column (the W- buoyancy source).

Older CSVs: columns renamed on 2026-10-08 are renamed on reading. A column a
CSV lacks reads as NaN, and whatever depends on it is NaN and does not plot;
in particular a CSV without w_plus_align has no estimates. Before V_rho_x and
V_psi_x were saved they are taken from acr_g / g and -acr_B / (vA^2 K_b0).
Before the parts of V_psi_x were saved they are recovered from acr_th
(see v_psi_x_parts).

In Spyder:
    from vis.run_quantities import load_run, time_window
    run = load_run("examples/outputs_nokia_rmhd_52_rho")
    window = time_window(run.times, tmin=2, tmax=10)
    run.q_dcf[window].mean(), run.q_dcf_predicted[window].mean()
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import numpy as np

from rmhdgpu.diagnostics.compressive_channels import background_drives, psi_drive, slaved_field_units
from rmhdgpu.equations.rmhd_by_nokia_rho import derived_parameters


FIELDS = ("drho", "du_par", "db_par")

# Outer-scale definitions supported across vis/ scripts. Change DEFAULT_LPERP_MODE
# here to flip every vis/ script at once (e.g. in Spyder); --lperp overrides it on CLI.
LPERP_MODES = ("mean", "integral", "forcing")
DEFAULT_LPERP_MODE = "mean"

LPERP_LABELS = {
    "mean": r"\ell_\perp = 1/\langle k_\perp\rangle",
    "integral": r"\ell_\perp = \langle 1/k_\perp\rangle",
    "forcing": r"\ell_\perp = 1/k_f",
}
LPERP_PLAIN_LABELS = {
    "mean": "1/<k_perp>",
    "integral": "<1/k_perp>",
    "forcing": "1/k_f",
}
KPERP_LABELS = {
    "mean": r"\langle k_\perp\rangle",
    "integral": r"\langle 1/k_\perp\rangle^{-1}",
    "forcing": r"k_f",
}

# Turbulent diffusivity definitions: with the measured z+_x, or the paper's isotropic form.
ETA_MODES = ("measured", "isotropic")
DEFAULT_ETA_MODE = "measured"

ETA_LABELS = {
    "measured": r"\eta_{\rm turb} = \ell_\perp (z^+_x)^2/(2z^+_{\rm rms})",
    "isotropic": r"\eta_{\rm turb} = z^+_{\rm rms}\ell_\perp/4",
}

# The compressive fields in the normalised units of `slaved_field_units`, as
# mathtext without the $ signs (for axis labels such as rms(...)). Colours and
# the plain field labels live in vis/_matplotlib.py.
AMPLITUDE_LABELS = {
    "drho": r"\delta\rho/\rho_0",
    "du_par": r"\delta u_\parallel/v_A",
    "db_par": r"(v_A^2/v_S^2)\,\delta B_\parallel/B_0",
}

# Current column name -> name used in CSVs written before 2026-10-08.
OLD_COLUMN_NAMES = {
    "time": "t",
    "k_perp_plus": "w_plus_kperp",
    "k_prl_plus": "w_plus_kprl",
    "k_perp_minus": "w_minus_kperp",
    "k_prl_minus": "w_minus_kprl",
}


# ---------------------------------------------------------------------------
# Reading the saved files
# ---------------------------------------------------------------------------

def run_directory(path):
    """The run directory, given either itself or any file inside it (also inside its fullfields/)."""
    path = Path(path).expanduser().resolve()
    if path.is_file():
        path = path.parent
        if path.name == "fullfields":
            path = path.parent
    return path


def resolve_run_dirs(patterns):
    """Run directories from paths (or a file inside a run) or quoted wildcards, in order, without duplicates."""
    run_dirs = []
    for pattern in patterns:
        candidate = Path(pattern).expanduser()
        if candidate.is_file():
            candidate = run_directory(candidate)
        matches = [candidate] if candidate.is_dir() else sorted(Path(path) for path in glob(str(candidate)))
        if not matches or any(not path.is_dir() for path in matches):
            raise ValueError(f"No matching run directories: {pattern}")
        for path in matches:
            if path.resolve() not in run_dirs:
                run_dirs.append(path.resolve())
    return run_dirs


def load_parameters(run_dir):
    """Physics scalars from the run's saved input, via the solver's own derived_parameters."""
    input_path = Path(run_dir) / "input_copy.input"
    if not input_path.is_file():
        raise ValueError(f"Missing {input_path}; the estimates need its [physics] block.")
    with input_path.open("rb") as handle:
        physics = tomllib.load(handle).get("physics", {})
    missing = [key for key in ("vA", "cs2_over_vA2", "g", "K_p0", "K_rho0") if key not in physics]
    if missing:
        raise ValueError(f"{input_path} [physics] is missing {missing}.")
    return derived_parameters(physics)


def read_resolved_config(run_dir):
    """The run's resolved_config.toml as a dict, or {} if it was not saved."""
    path = Path(run_dir) / "resolved_config.toml"
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def read_columns(csv_path):
    """Every column of a scalar CSV as a float array, with old column names renamed."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise ValueError(f"Missing {csv_path}.")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{csv_path} contains no data rows.")
    columns = {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}
    for name, old_name in OLD_COLUMN_NAMES.items():
        if name not in columns and old_name in columns:
            columns[name] = columns.pop(old_name)
    return columns


def column(columns, name):
    """One column, or all NaN if the CSV predates it (NaN then propagates through every formula)."""
    if name in columns:
        return columns[name]
    return np.full(len(columns["time"]), np.nan)


def safe_divide(numerator, denominator):
    """numerator / denominator, with NaN wherever the denominator is not positive."""
    numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    return np.divide(numerator, denominator, out=out, where=denominator > 0.0)


def read_spectra_csv(path, k_column="kperp"):
    """A long-format spectra CSV as {quantity: {time: (k, value)}}, k sorted increasing.

    Also reads `spectra_prl.csv` with k_column="kprl".
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing {path}.")
    grouped = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or k_column not in reader.fieldnames:
            raise ValueError(f"Spectra file {path} has no '{k_column}' column.")
        for row in reader:
            pairs = grouped.setdefault(row["quantity"], {}).setdefault(float(row["time"]), [])
            pairs.append((float(row[k_column]), float(row["value"])))
    if not grouped:
        raise ValueError(f"Spectra file {path} contains no data rows.")

    spectra = {}
    for quantity, by_time in grouped.items():
        spectra[quantity] = {}
        for time, pairs in by_time.items():
            data = np.asarray(sorted(pairs), dtype=np.float64)
            spectra[quantity][time] = (data[:, 0], data[:, 1])
    return spectra


def read_z_profiles(run_dir, *, tmin=-np.inf, tmax=np.inf):
    """The saved z_profiles.csv as (times, z, {quantity: array of shape (time, z)}), for tmin <= time <= tmax."""
    path = Path(run_dir) / "z_profiles.csv"
    if not path.is_file():
        raise ValueError(f"{path} not found; it is written every t_out_prof (default: t_out_spec) when that is > 0.")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if tmin <= float(row["time"]) <= tmax]
    if not rows:
        raise ValueError(f"{path} has no saved profiles in the time window.")
    times = np.unique([float(row["time"]) for row in rows])
    z = np.unique([float(row["z"]) for row in rows])
    profiles = {}
    for row in rows:
        values = profiles.setdefault(row["quantity"], np.full((times.size, z.size), np.nan))
        values[np.searchsorted(times, float(row["time"])), np.searchsorted(z, float(row["z"]))] = float(row["value"])
    return times, z, profiles


def saved_alfven_speed(run_dir):
    """vA from the first row of scalar_diagnostics.csv, or None if it was not saved."""
    path = Path(run_dir) / "scalar_diagnostics.csv"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        first_row = next(csv.DictReader(handle), {})
    return float(first_row["vA"]) if first_row.get("vA") else None


def _integral_lperp_from_spectra(run_dir, times, branch="plus"):
    """Approximate <1/k_perp> from shell-binned spectra.csv, interpolated onto `times`.

    Used as a fallback when an older run's scalar_diagnostics.csv predates the
    exact modal `l_perp_plus` / `l_perp_minus` columns. Returns None if no
    usable `z_<branch>` spectra exist.
    """
    if run_dir is None:
        return None
    spectra_path = Path(run_dir) / "spectra.csv"
    if not spectra_path.is_file():
        return None
    quantity = f"z_{branch}"
    inv_weighted, energy_sum = {}, {}
    with spectra_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("quantity") != quantity:
                continue
            k = float(row["kperp"])
            if not k > 0.0:
                continue
            val = float(row["value"])
            t = float(row["time"])
            energy_sum[t] = energy_sum.get(t, 0.0) + val
            inv_weighted[t] = inv_weighted.get(t, 0.0) + val / k
    if not energy_sum:
        return None
    spec_times = np.array(sorted(energy_sum), dtype=float)
    spec_lperp = np.array(
        [inv_weighted[t] / energy_sum[t] if energy_sum[t] > 0.0 else np.nan for t in spec_times],
        dtype=float,
    )
    finite = np.isfinite(spec_lperp) & (spec_lperp > 0.0)
    if not np.any(finite):
        return np.full(len(times), np.nan)
    return np.interp(np.asarray(times, dtype=float), spec_times[finite], spec_lperp[finite])


def resolve_lperp(columns, run_dir=None, *, mode=DEFAULT_LPERP_MODE, branch="plus"):
    """Return `(l_perp, k_perp_eff)` for the chosen outer-scale definition.

    Modes:
      - "mean":     k_perp_eff = k_perp_<branch>, l_perp = 1 / k_perp_eff
      - "integral": l_perp = l_perp_<branch> (or <1/k_perp> from spectra.csv for older runs),
                    k_perp_eff = 1 / l_perp
      - "forcing":  k_perp_eff = forcing_<branch>_k_f (forced runs only), l_perp = 1 / k_perp_eff
    """
    if mode not in LPERP_MODES:
        raise ValueError(f"Unknown lperp mode {mode!r}; expected one of {LPERP_MODES}.")
    if mode == "mean":
        k_perp = column(columns, f"k_perp_{branch}")
        return safe_divide(1.0, k_perp), k_perp
    if mode == "integral":
        col_name = f"l_perp_{branch}"
        if col_name in columns:
            raw = np.asarray(columns[col_name], dtype=float)
            l_perp = np.where(raw > 0.0, raw, np.nan)
        else:
            l_perp = _integral_lperp_from_spectra(run_dir, columns["time"], branch=branch)
            if l_perp is None:
                raise ValueError(
                    f"lperp='integral' needs '{col_name}' in scalar_diagnostics.csv "
                    f"or 'z_{branch}' rows in spectra.csv."
                )
        return l_perp, safe_divide(1.0, l_perp)
    # mode == "forcing"
    col_name = f"forcing_{branch}_k_f"
    if col_name not in columns:
        raise ValueError(
            f"lperp='forcing' needs '{col_name}' in scalar_diagnostics.csv "
            f"(not available for unforced runs)."
        )
    k_perp = np.asarray(columns[col_name], dtype=float)
    if not np.any(np.isfinite(k_perp) & (k_perp > 0.0)):
        raise ValueError(f"lperp='forcing' found no positive values in '{col_name}'.")
    return safe_divide(1.0, k_perp), k_perp


def add_lperp_arg(parser):
    """Add the shared --lperp CLI option to a vis/ script's ArgumentParser."""
    parser.add_argument(
        "--lperp",
        dest="lperp_mode",
        choices=LPERP_MODES,
        default=DEFAULT_LPERP_MODE,
        help=(
            "Perpendicular outer-scale definition: 'mean' (1/<k_perp>, default), "
            "'integral' (<1/k_perp>, from l_perp_plus or spectra.csv fallback), "
            "or 'forcing' (1/k_f, forced runs only)."
        ),
    )


def add_eta_arg(parser):
    """Add the shared --eta-turb CLI option to a vis/ script's ArgumentParser."""
    parser.add_argument(
        "--eta-turb",
        dest="eta_mode",
        choices=ETA_MODES,
        default=DEFAULT_ETA_MODE,
        help=(
            "Turbulent diffusivity: 'measured' (l_perp z+_x^2/(2 z+), default) "
            "or 'isotropic' (the paper's z+ l_perp/4)."
        ),
    )


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------

def elsasser_rms(w):
    """z_rms = 2 sqrt(W), since the solver saves W = <|z|^2>/4."""
    return 2.0 * np.sqrt(w)


def turbulence_strength(z_rms, k_perp, k_prl, v_a):
    """chi_A = z_rms k_perp / (vA k_par): nonlinear rate over Alfven rate. NaN where k_par = 0."""
    return safe_divide(z_rms * k_perp, v_a * k_prl)


def turbulent_diffusivity(z_plus, z_plus_x, l_perp, *, mode=DEFAULT_ETA_MODE):
    """eta_turb = <xi_x u_x> = l_perp z+_x^2 / (2 z+_rms), or z+_rms l_perp / 4 for mode="isotropic".

    xi_x ~ (l_perp/z+_rms) z+_x and u_x ~ z+_x/2. Isotropic z+ (z+_x^2 = z+^2/2)
    gives the paper's z+_rms l_perp / 4, which does not need the measured z+_x.
    """
    if mode not in ETA_MODES:
        raise ValueError(f"Unknown eta_turb mode {mode!r}; expected one of {ETA_MODES}.")
    if mode == "isotropic":
        return z_plus * l_perp / 4.0
    return safe_divide(l_perp * z_plus_x**2, 2.0 * z_plus)


def v_psi_x_parts(columns, p, v_rho_x, v_psi_x):
    """The two parts of V_psi_x: (<db_par u_x>, -<du_par b_x>/vA), which add up to V_psi_x.

    CSVs without the V_psi_x_db_par / V_psi_x_du_par columns still hold the
    first part inside the thermal ACR channel (compressive_channels):

        acr_th = (vA^2 K_p0/gamma + w_s/chi) <db_par u_x> + w_s V_rho_x,   w_s = cs^2 K_s/(gamma (gamma-1))

    so <db_par u_x> follows by inverting it, and the second part is the rest of
    V_psi_x. The bracket is vA^2 (K_p0 - K_rho0)/(gamma-1), so this is
    impossible (NaN) when K_p0 = K_rho0.
    """
    if "V_psi_x_db_par" in columns:
        return columns["V_psi_x_db_par"], column(columns, "V_psi_x_du_par")
    w_s = p.cs2 * p.K_s / (p.gamma * (p.gamma - 1.0))
    bracket = p.vA**2 * p.K_p0 / p.gamma + w_s / p.chi
    if abs(bracket) <= 1e-10 * p.vA**2 * (abs(p.K_p0) + abs(p.K_rho0)):
        db_part = np.full_like(v_psi_x, np.nan)
    else:
        db_part = (column(columns, "acr_th") - w_s * v_rho_x) / bracket
    return db_part, v_psi_x - db_part


def dcf_heating_estimate(g, f_rho, eta_turb):
    """Eq. (69): Q_DCF = -g V_rho_x ~ -g F_rho eta_turb. Positive (drains z+) when stable, -g F_rho > 0."""
    return -g * f_rho * eta_turb


def ccr_heating_estimate(g, f_rho, z_plus_x, l_perp):
    """Eq. (75) with the slaved z-: Q_CCR ~ W+ z-_rms / l_perp ~ |g F_rho| l_perp z+_x / 4.

    W+ = z+^2/4, the slaved z- ~ (l_perp/z+) |g| rms(drho) (Eq. 73) and the
    slaved rms(drho) ~ |F_rho| l_perp z+_x / z+ (Eq. 47). For isotropic z+ this
    is 1/sqrt(2) times the paper's (z+_rms l_perp / 2) |g F_rho / 2|, which
    takes rms(drho) ~ |F_rho| l_perp without the projection onto x.
    """
    return abs(g * f_rho) * l_perp * z_plus_x / 4.0


# ---------------------------------------------------------------------------
# A whole run
# ---------------------------------------------------------------------------

@dataclass
class Run:
    """One run's measured quantities and closure estimates, one value per saved time. NaN where unavailable."""

    run_dir: Path
    p: Any  # derived_parameters of the run
    columns: dict[str, np.ndarray]  # every saved column, old names renamed
    times: np.ndarray
    # Scales of the turbulence.
    z_plus: np.ndarray  # z+_rms
    z_minus: np.ndarray  # z-_rms
    z_plus_x: np.ndarray  # rms(z+_x)
    u_perp: np.ndarray  # rms(delta u_perp)
    b_perp: np.ndarray  # rms(delta B_perp/sqrt(4 pi rho_0)), Alfven units
    k_perp: np.ndarray  # effective k_perp = 1 / l_perp for the chosen lperp_mode
    k_prl: np.ndarray  # k_prl_plus
    l_perp: np.ndarray  # chosen outer scale (1/<k_perp>, <1/k_perp>, or 1/k_f)
    chi_a: np.ndarray  # of z+
    eta_turb: np.ndarray  # l_perp z+_x^2 / (2 z+_rms), or z+_rms l_perp / 4 (eta_mode)
    drives: dict[str, float]  # F_f of each compressive field (Eq. 46)
    f_psi: float  # F_u + (vS^2/vA^2) F_B, the drive of V_psi (Eq. 85)
    # Measured quantities and their estimates, in pairs.
    measured: dict[str, np.ndarray]  # rms of each requested field, in Eq. (47) units
    predicted: dict[str, np.ndarray]  # Eq. (47)
    z_ratio: np.ndarray  # z-_rms / z+_rms
    z_ratio_predicted: np.ndarray  # Eq. (73)
    v_rho_x: np.ndarray  # <drho u_x>
    v_rho_x_predicted: np.ndarray  # Eq. (80)
    v_psi_x: np.ndarray  # <db_par u_x> - <du_par b_x>/vA
    v_psi_x_predicted: np.ndarray  # Eq. (85)
    v_psi_x_db_par: np.ndarray  # <db_par u_x>, first part of v_psi_x
    v_psi_x_db_par_predicted: np.ndarray  # eta_turb (vS^2/vA^2) F_B
    v_psi_x_du_par: np.ndarray  # -<du_par b_x>/vA, second part
    v_psi_x_du_par_predicted: np.ndarray  # eta_turb F_u
    q_dcf: np.ndarray  # -(d_t W+)|_buoyancy
    q_dcf_predicted: np.ndarray  # Eq. (69)
    q_ccr: np.ndarray  # -w_plus_rhs_dissipation
    q_ccr_predicted: np.ndarray  # Eq. (75) with the slaved z-
    q_ccr_from_z_minus: np.ndarray  # Eq. (75) with the measured z-: W+ z-_rms / l_perp
    lperp_mode: str = DEFAULT_LPERP_MODE
    eta_mode: str = DEFAULT_ETA_MODE

    @property
    def alignment(self):
        """rms(z+_x) / z+_rms, the saved w_plus_align: 1/sqrt(2) for isotropic z+, 0 for an empty z+."""
        return column(self.columns, "w_plus_align")

    @property
    def q_acr(self):
        """Q_ACR = g (V_rho_x - V_psi_x), Eq. (78) in this box: gravity, magnetic part and pressure work."""
        return self.p.g * (self.v_rho_x - self.v_psi_x)

    @property
    def q_acr_predicted(self):
        """Eq. (78) with the flux closures, Eqs. (80) and (85): g eta_turb (F_rho - F_psi)."""
        return self.p.g * (self.v_rho_x_predicted - self.v_psi_x_predicted)


def load_run(run_dir, fields=FIELDS, *, lperp_mode=DEFAULT_LPERP_MODE, eta_mode=DEFAULT_ETA_MODE):
    """Read one run directory and compute every measured quantity and estimate.

    `fields` are the compressive fields whose `<name>_rms` columns must exist;
    `measured` and `predicted` hold those fields only. `lperp_mode` selects
    which perpendicular outer scale (`mean`, `integral`, or `forcing`) is used,
    and `eta_mode` which turbulent diffusivity (`measured` or `isotropic`).
    """
    run_dir = Path(run_dir)
    p = load_parameters(run_dir)
    csv_path = run_dir / "scalar_diagnostics.csv"
    columns = read_columns(csv_path)
    missing = [name for name in ["time"] + [f"{name}_rms" for name in fields] if name not in columns]
    if missing:
        raise ValueError(f"{csv_path} is missing {missing}; is this an inhomogeneous_rmhd_rho run?")

    z_plus = elsasser_rms(column(columns, "w_plus"))
    z_minus = elsasser_rms(column(columns, "w_minus"))
    if z_minus[0] > z_plus[0]:
        print(f"{run_dir.name}: W- > W+ at the first saved time. The estimates assume "
              "z+ = u_perp - b_perp is the driving wave, so they do not describe this run.")
    z_plus_x = column(columns, "w_plus_align") * z_plus  # rms(z+_x), from the saved rms(z+_x)/z+_rms
    l_perp, k_perp = resolve_lperp(columns, run_dir, mode=lperp_mode, branch="plus")
    eta_turb = turbulent_diffusivity(z_plus, z_plus_x, l_perp, mode=eta_mode)
    drives, f_psi = background_drives(p), psi_drive(p)
    f_rho = drives["drho"]

    # Eq. (47): rms(f) ~ |F_f| xi_x with xi_x ~ l_perp z+_x / z+_rms. z+_x / z+_rms is the
    # saved w_plus_align itself, so this needs no w_plus column. An empty z+ (saved with
    # w_plus_align = 0) gives 0, although l_perp is then undefined.
    units = slaved_field_units(p)
    alignment = column(columns, "w_plus_align")
    displacement = np.where(alignment == 0.0, 0.0, l_perp * alignment)
    measured = {name: columns[f"{name}_rms"] / units[name] for name in fields}
    predicted = {name: abs(drives[name]) * displacement for name in fields}

    # Eqs. (79)-(80) and (85). Older CSVs: V_rho_x = acr_g / g and V_psi_x = -acr_B / (vA^2 K_b0).
    if "V_rho_x" in columns or p.g == 0.0:
        v_rho_x = column(columns, "V_rho_x")
    else:
        v_rho_x = column(columns, "acr_g") / p.g
    if "V_psi_x" in columns or p.K_b0 == 0.0:
        v_psi_x = column(columns, "V_psi_x")
    else:
        v_psi_x = -column(columns, "acr_B") / (p.vA**2 * p.K_b0)
    v_psi_x_db_par, v_psi_x_du_par = v_psi_x_parts(columns, p, v_rho_x, v_psi_x)

    return Run(
        run_dir=run_dir,
        p=p,
        columns=columns,
        times=columns["time"],
        z_plus=z_plus,
        z_minus=z_minus,
        z_plus_x=z_plus_x,
        u_perp=column(columns, "u_perp_rms"),
        b_perp=column(columns, "b_perp_rms"),
        k_perp=k_perp,
        k_prl=column(columns, "k_prl_plus"),
        l_perp=l_perp,
        chi_a=turbulence_strength(z_plus, k_perp, column(columns, "k_prl_plus"), p.vA),
        eta_turb=eta_turb,
        drives=drives,
        f_psi=f_psi,
        measured=measured,
        predicted=predicted,
        z_ratio=safe_divide(z_minus, z_plus),
        # Eq. (73): buoyancy |g| drho acting for one eddy time l_perp/z+ drives z- ~ (l_perp/z+) |g| rms(drho).
        z_ratio_predicted=safe_divide(l_perp * abs(p.g) * column(columns, "drho_rms"), z_plus**2),
        v_rho_x=v_rho_x,
        v_rho_x_predicted=eta_turb * f_rho,
        v_psi_x=v_psi_x,
        v_psi_x_predicted=eta_turb * f_psi,
        v_psi_x_db_par=v_psi_x_db_par,
        v_psi_x_db_par_predicted=eta_turb * p.alpha * drives["db_par"],  # alpha = vS^2/vA^2
        v_psi_x_du_par=v_psi_x_du_par,
        v_psi_x_du_par_predicted=eta_turb * drives["du_par"],
        q_dcf=column(columns, "q_dcf"),
        q_dcf_predicted=dcf_heating_estimate(p.g, f_rho, eta_turb),
        q_ccr=-column(columns, "w_plus_rhs_dissipation"),
        q_ccr_predicted=ccr_heating_estimate(p.g, f_rho, z_plus_x, l_perp),
        q_ccr_from_z_minus=column(columns, "w_plus") * z_minus * k_perp,
        lperp_mode=lperp_mode,
        eta_mode=eta_mode,
    )


# ---------------------------------------------------------------------------
# Helpers shared by the plot scripts
# ---------------------------------------------------------------------------

def time_window(times, *, tmin=None, tmax=None, tail_fraction=0.4):
    """Boolean mask of the saved times to average over.

    By default the last `tail_fraction` of the run's time span; `tmin` and
    `tmax` set the start and end instead. The window is chosen by time, not by
    number of rows, so unevenly spaced output does not shift it. A window with
    fewer than two saved times is an error.
    """
    times = np.asarray(times, dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times must be finite and strictly increasing.")
    if not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction must be between 0 (exclusive) and 1.")
    for name, value in (("tmin", tmin), ("tmax", tmax)):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    start = tmin if tmin is not None else times[-1] - tail_fraction * (times[-1] - times[0])
    end = tmax if tmax is not None else times[-1]
    window = (times >= start) & (times <= end)
    if window.sum() < 2:
        raise ValueError(f"fewer than two saved times in the window [{start:g}, {end:g}].")
    return window


def run_window(run, *, tmin=None, tmax=None, tail_fraction=0.4):
    """time_window for one run, with the run's name in the error message."""
    try:
        return time_window(run.times, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    except ValueError as error:
        raise ValueError(f"{run.run_dir.name}: {error}") from None


# The six energy reservoirs of the inhomogeneous sets. Their labels and colours,
# and those of their budget terms, live in vis/_matplotlib.py.
RESERVOIRS = ("w_plus", "w_minus", "w_par_u", "w_par_b", "w_p", "w_s")


def budget_rows(times, *, tmin=None, tmax=None, tail_fraction=0.4):
    """Indices of the scalar-CSV rows whose budget interval lies inside the window.

    Row i saves each `Q_rhs_*` term averaged over (t_{i-1}, t_i], so a row is
    used when both ends of its interval are in `time_window`.
    """
    window = time_window(times, tmin=tmin, tmax=tmax, tail_fraction=tail_fraction)
    return np.flatnonzero(window[1:] & window[:-1]) + 1


def interval_mean(series, time, rows):
    """Window mean of an interval-averaged budget term: each row weighted by its interval t_i - t_{i-1}.

    `rows` come from `budget_rows`. Instantaneous columns (rms values, q_dcf,
    V_rho_x, ...) are averaged with a plain mean over `time_window` instead.
    """
    interval = time[rows] - time[rows - 1]
    return float(np.sum(series[rows] * interval) / interval.sum())


def merged_interval_ends(time, every):
    """Rows that end each group of `every` merged output intervals, starting from row 0.

    When the intervals do not divide evenly the last group is shorter, so no
    saved interval is dropped.
    """
    ends = np.arange(0, time.size, every)
    if ends[-1] != time.size - 1:
        ends = np.append(ends, time.size - 1)
    return ends


def merged_rate(series, time, ends):
    """Interval-averaged budget term merged onto the groups of `merged_interval_ends`.

    The merged rate is the integral sum(rate_i dt_i) over the group divided by
    its length, so merging does not change the energy the term adds.
    """
    integral = np.cumsum(series * np.diff(time, prepend=time[0]))  # row 0 has no interval
    return np.diff(integral[ends]) / np.diff(time[ends])


def block_error(values, n_blocks, denominator=None, *, extra_divisor=None, weights=None):
    """Standard error of a window mean from `n_blocks` contiguous block means.

    Saved times are strongly correlated, so the plain standard error is far too
    small; block means of long blocks are close to independent. With a
    `denominator`, the error is that of mean(values)/mean(denominator), taken
    from the block-by-block ratios. Each block is also divided by its own mean
    of `extra_divisor` when supplied, so variations in e.g. chi_A are included.
    Budget terms are interval averages and need `weights` = their intervals.
    NaN with fewer than 2 blocks or fewer than 2 values per block.
    """
    values = np.asarray(values, dtype=float)
    if n_blocks < 2 or values.size < 2 * n_blocks:
        return np.nan
    blocks = np.array_split(np.arange(values.size), n_blocks)

    def block_means(series):
        if weights is None:
            return np.array([series[block].mean() for block in blocks])
        block_weights = [np.asarray(weights, dtype=float)[block] for block in blocks]
        return np.array([np.sum(series[block] * w) / w.sum() for block, w in zip(blocks, block_weights)])

    means = block_means(values)
    if denominator is not None:
        denominator_means = block_means(np.asarray(denominator, dtype=float))
        if np.any(denominator_means == 0.0):
            return np.nan
        means = means / denominator_means
    if extra_divisor is not None:
        means = safe_divide(means, block_means(np.asarray(extra_divisor, dtype=float)))
    return float(means.std(ddof=1) / np.sqrt(n_blocks))


def budget_rates(columns, quantity, rows):
    """Time-averaged rate of every saved budget term of `quantity` over `rows`.

    Returns {term: rate} for each `<quantity>_rhs_<term>` column (not `_total`),
    plus `measured_dt`, the change of `quantity` over the rows divided by their
    span, and `residual = measured_dt - sum(terms)`. Each row is weighted by its
    interval, so the average is exact for the interval-averaged terms and the
    residual is the budget's integration error. `rows` must be consecutive.
    """
    times = columns["time"]
    rows = np.asarray(rows)
    span = (times[rows] - times[rows - 1]).sum()
    prefix = f"{quantity}_rhs_"
    terms = sorted(name[len(prefix):] for name in columns
                   if name.startswith(prefix) and name != prefix + "total")
    rates = {term: interval_mean(columns[prefix + term], times, rows) for term in terms}
    measured = float((columns[quantity][rows[-1]] - columns[quantity][rows[0] - 1]) / span)
    rates["measured_dt"] = measured
    rates["residual"] = measured - sum(rates[term] for term in terms)
    return rates


def describe_window(tmin=None, tmax=None, tail_fraction=0.4):
    """The averaging window as requested on the command line, for a figure title."""
    if tmin is None and tmax is None:
        return f"last {100 * tail_fraction:g}% of each run"
    if tmin is None:
        return f"last {100 * tail_fraction:g}% of each run, up to t = {tmax:g}"
    end = f"{tmax:g}" if tmax is not None else "end"
    return f"t in [{tmin:g}, {end}]"


def run_labels(run_dirs):
    """One short label per run: the part of parent/run that differs between the runs."""
    if len({run_dir.parent for run_dir in run_dirs}) == 1:
        return [run_dir.name for run_dir in run_dirs]
    if len({run_dir.name for run_dir in run_dirs}) == 1:
        return [run_dir.parent.name for run_dir in run_dirs]
    return [f"{run_dir.parent.name}/{run_dir.name}" for run_dir in run_dirs]


def default_output_dir(run_dirs):
    """Where a plot of these runs goes: inside the run for one run, else the folder holding them all.

    Runs in different folders give their deepest common folder, never the
    current working directory, so a plot cannot land in the repository root.
    """
    if len(run_dirs) == 1:
        return Path(run_dirs[0])
    return Path(os.path.commonpath([Path(path).resolve().parent for path in run_dirs]))


# ---------------------------------------------------------------------------
# Horizontal axes and equilibria of a multi-run scan
# ---------------------------------------------------------------------------

# Every quantity a scan can be plotted against (--x), computed by `scan_values`.
SCAN_LABELS = {
    "chi_A": r"$\chi_A$ (of $z^+$)",
    "K_rho0": r"$K_{\rho 0}$ (background density gradient)",
    "K_b0": r"$K_{B0}$ (background magnetic gradient)",
    "K_p0": r"$K_{p0}$ (background pressure gradient)",
    "F_rho": r"$F_\rho$ (drive of $V_{\rho,x}$)",
    "F_psi": r"$F_\psi = F_u + v_S^2 F_B/v_A^2$ (drive of $V_{\psi,x}$)",
    "f_B": r"$f_B = v_A^2 K_{B0}/g$ (magnetic share of the support)",
    "N2": r"$N^2$ (stable when positive)",
    "Ws_over_Wplus": r"$W_s/W^+$",
    "zminus_over_zplus": r"$z^-_{\rm rms}/z^+_{\rm rms}$",
}
SCAN_LOG_AXES = ("chi_A", "Ws_over_Wplus", "zminus_over_zplus")  # positive, and can span decades


def magnetic_support(p):
    """f_B = vA^2 K_b0 / g, the share of gravity balanced by the magnetic pressure gradient.

    Force balance is g = vA^2 K_b0 + cs^2 K_p0/gamma, so f_B = 0 is pressure
    supported and f_B = 1 magnetically supported. NaN without gravity.
    """
    return float(p.vA**2 * p.K_b0 / p.g) if p.g != 0.0 else np.nan


def equilibrium_kind(p, tolerance=0.02):
    """"pressure" (f_B = 0), "magnetic" (f_B = 1), "mixed" (any other f_B) or "no gravity"."""
    f_b = magnetic_support(p)
    if np.isnan(f_b):
        return "no gravity"
    if abs(f_b) <= tolerance:
        return "pressure"
    return "magnetic" if abs(f_b - 1.0) <= tolerance else "mixed"


def scan_values(run, window):
    """One value per run of every quantity in SCAN_LABELS. The last two are ratios of window means."""
    p = run.p

    def mean(values):
        return float(np.mean(values[window]))

    return {
        "chi_A": mean(run.chi_a),
        "K_rho0": float(p.K_rho0),
        "K_b0": float(p.K_b0),
        "K_p0": float(p.K_p0),
        "F_rho": float(run.drives["drho"]),
        "F_psi": float(run.f_psi),
        "f_B": magnetic_support(p),
        "N2": float(p.N_sq),
        "Ws_over_Wplus": float(safe_divide(mean(column(run.columns, "w_s")), mean(column(run.columns, "w_plus")))),
        "zminus_over_zplus": float(safe_divide(mean(run.z_minus), mean(run.z_plus))),
    }


def set_scan_xscale(ax, key, x):
    """Logarithmic x axis for SCAN_LOG_AXES, unless a value is zero or negligible (W_s of an isentropic run)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if key in SCAN_LOG_AXES and x.size and x.min() > 1e-6 * x.max():
        ax.set_xscale("log")


def write_summary_csv(rows, path):
    """Save a list of dicts (one per run or point) as a CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")
