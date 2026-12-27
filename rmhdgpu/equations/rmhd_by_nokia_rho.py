"""Inhomogeneous five-field equation set.

This module is intended to be the main physics-facing file for this equation
set. Generic solver bookkeeping should live elsewhere; the functions here
define the evolved fields, derived parameters, derived fields, ideal RHS,
linear representation, dissipation operators, energy, and budget terms.

Fourier conventions used throughout the solver:

- `z` is the parallel direction
- real arrays have shape `(Nx, Ny, Nz)`
- Fourier arrays have shape `(Nx, Ny, Nz//2 + 1)` from `rfftn`
- `lap_perp(f_hat) = -k_perp^2 f_hat`
- `inv_lap_perp(f_hat) = -inv_kperp2 f_hat`

The evolved fields are `[psi, omega, du_par, db_par, drho]`, with
`phi = inv_lap_perp(omega)`. The inhomogeneous ideal equations are


- `psi_t = vA * dz(phi) - {phi, psi}`
- `omega_t = vA * dz(lap_perp psi) - {phi, omega} + {psi, lap_perp psi} 
    - g dy(delta rho/rho_0)`
- ` (db_par)_t = alpha * dz(du_par) + alpha/vA{psi, du_par} - {Phi, db_par} 
      - alpha*K_B0 * dy(phi) + alpha*K_p0/gamma *dy(phi) `
- `(du_par)_t = vA^2 dz(db_par) + vA{psi, db_par} - {Phi, du_par} + vA*K_B0 dy(psi) `
-  (delta rho/rho0)_t = -alpha/chi * dz(du_par) -alpha/vA*chi * {psi, du_par}
    -alpha/chi * K_B0 dy(phi) + K_rho0 dy(phi) - alpha/chi * K_p0 dy(phi) - {phi, delta rho/rho0}
- 



note we use the convention db_par = delta B / B_0, drho = delta rho/rho_0
alpha = chi/(1+chi)   chi = cs^2/vA^2 
the background gradients K_B and K_p as well as the gravity g
can be considered a constant. 

we choose g and K_p then set
K_B = 2chi/gamma K_p_0 + 2g/vA^2

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from rmhdgpu.diagnostics import compressive_channels as channels
from rmhdgpu.diagnostics import kz0_sectors
from rmhdgpu.diagnostics import rhs_ratios
from rmhdgpu.diagnostics.z_profiles import energy_z_profiles
from rmhdgpu.diagnostics.budget import flatten_conserved_quantity_budgets
from rmhdgpu.diagnostics.scalar import STANDARD_ENERGY_SCALAR_DIAGNOSTIC_INFO
from rmhdgpu.fourier_diagnostics import modal_average, modal_inner_product_average
from rmhdgpu.operators import dx, dy, dz, inv_lap_perp, lap_perp, poisson_bracket
from rmhdgpu.diagnostics.spectra import parallel_shell_spectrum, perpendicular_shell_spectrum
from rmhdgpu.state import State


EQUATION_SET_NAME = "inhomo_rmhd"
FIELD_NAMES = ["psi", "omega", "du_par", "db_par", "drho"]
DEFAULT_INITIAL_CONDITION = "alfven_mode"
DIAGNOSTIC_GAMMA = 5.0 / 3.0

# Scalar diagnostic names provided by this equation module. The standard
# `total_energy*` names are what budget plotting tools expect. Additional
# entries are S09-specific energy partitions useful for quick run inspection.
# Fields whose modal energies partition `total_energy` (z+ + z- = u_perp + b_perp);
# used for the k_z = 0 / k_y = 0 sector columns.
KZ0_SECTOR_FIELDS = ("z_plus", "z_minus", "du_par", "db_par", "drho")

SCALAR_DIAGNOSTIC_INFO = {
    **STANDARD_ENERGY_SCALAR_DIAGNOSTIC_INFO,
    **channels.CHANNEL_SCALAR_DIAGNOSTIC_INFO,
    **channels.RESERVOIR_SCALAR_DIAGNOSTIC_INFO,
    **kz0_sectors.kz0_sector_column_info(KZ0_SECTOR_FIELDS),
    **rhs_ratios.RHS_RATIO_SCALAR_DIAGNOSTIC_INFO,
    "alfvenic_energy": "Alfvenic part of the S09 energy: 0.5 <|grad phi|^2 + |grad psi|^2>.",
    "dupar_energy": "Unweighted kinetic parallel energy proxy: 0.5 <dupar^2>.",
    "dbpar_energy": "Unweighted magnetic-compressive energy proxy: 0.5 <dbpar^2>.",
    "total_energy_proxy": "Legacy unweighted sum of alfvenic_energy, dupar_energy, and dbpar_energy.",
}


@dataclass(frozen=True, slots=True)
class inhomo_rmhd_parameters:
    """Scalar parameters and diagnostic weights used by this equation set."""

    vA: float
    chi: float
    alpha: float
    gamma: float
    g: float
    K_p0: float
    K_b0: float
    K_rho0: float
    dbpar_energy_weight: float
    entropy_energy_weight: float
    N_sq: float
    K_s: float 
    cs2: float

def _param_float(params: Any, name: str) -> float:
    if isinstance(params, Mapping):
        return float(params[name])
    return float(getattr(params, name))



def derived_parameters(params: Any) -> inhomo_rmhd_parameters:
    """Return the compact set of scalars used by the RMHD equations.

    This is the first place to edit if a new parameter enters the physics.
    `gamma` is currently fixed to `5/3` for the diagnostic entropy
    normalization.
    """

    vA = _param_float(params, "vA")
    chi = _param_float(params, "cs2_over_vA2")
    g = _param_float(params, "g")
    K_p0 = _param_float(params, "K_p0")
    K_rho0 = _param_float(params, "K_rho0")

    gamma = DIAGNOSTIC_GAMMA

    alpha = chi / (1.0 + chi)
    K_b0 = (g / vA**2) - (chi * K_p0) / gamma 

    cs2 = chi * vA**2
    vS2 = alpha * vA**2
    
    # Brunt-Vaisala frequency squared, written directly in terms of K_rho0.
    # `K_b0 + chi*K_p0/gamma` is identically `g/vA^2` by the definition of K_b0
    # above, and `vS2/cs2` is `1/(1+chi)`, so the equivalent closed form is
    #
    #     N^2 = -g * (g/(vA^2 (1+chi)) - K_rho0) = g*K_rho0 - g^2/(vA^2 (1+chi)).
    #
    # Negative N^2 is unstable stratification. K_p0 cancels out entirely.
    N_sq = g * K_rho0 - g**2 / (vA**2 * (1.0 + chi))
    
    
    dbpar_energy_weight = 1 / alpha
    entropy_energy_weight = cs2/(gamma**2 * (gamma - 1))

    K_s = K_p0 - gamma * K_rho0
    return inhomo_rmhd_parameters(
        vA=vA,
        chi=chi,
        alpha=alpha,
        gamma=gamma,
        g=g,
        K_p0=K_p0,
        K_b0=K_b0,
        K_rho0=K_rho0,
        dbpar_energy_weight = dbpar_energy_weight,
        entropy_energy_weight = entropy_energy_weight,
        N_sq=N_sq,
        K_s=K_s,
        cs2=cs2
    )


def derive_phi_hat(omega_hat: Any, grid: Any) -> Any:
    """Return `phi_hat = inv_lap_perp(omega_hat)`."""

    return inv_lap_perp(omega_hat, grid)


def derive_j_hat(psi_hat: Any, grid: Any) -> Any:
    """Return `j_hat = -lap_perp(psi_hat) = +k_perp^2 psi_hat`."""

    return -lap_perp(psi_hat, grid)

def derive_s_hat(drho_hat: Any, dbpar_hat: Any, params: Any) -> Any:
    """Derives drho using s and db_par."""

    p = derived_parameters(params)
    return - dbpar_hat * p.gamma / p.chi  - p.gamma * drho_hat


def channel_fields(state: State, grid: Any, params: Any) -> channels.ChannelFields:
    """Return the fields the DCF/ACR channel diagnostics are built from.

    This set evolves `drho` directly, so it is passed straight through; the `s`
    equation set derives the same quantity from `s` and `db_par`.
    """

    return channels.ChannelFields(
        phi_hat=derive_phi_hat(state["omega"], grid),
        psi_hat=state["psi"],
        du_par_hat=state["du_par"],
        db_par_hat=state["db_par"],
        drho_hat=state["drho"],
        s_hat=derive_s_hat(state["drho"], state["db_par"], params),
    )


def derived_output_fields(state: State, grid: Any, fft: Any, backend: Any) -> dict[str, Any]:
    """Return extra real-space fields to store in full-field snapshots.

    `z_plus = |z^+|` and `z_minus = |z^-|` are the Elsasser field magnitudes,
    where `z^± = u_perp ∓ b_perp/sqrt(4 pi rho0) = b_hat x grad_perp(phi ∓ psi)`
    so

        `|z^±| = |grad_perp(f)| = sqrt((d_x f)^2 + (d_y f)^2)`

    with `f = phi ∓ psi` and `phi = inv_lap_perp(omega)`. The magnitude is a
    pointwise nonlinear quantity, so it is formed in real space rather than
    stored as a single Fourier field. This matches the Elsasser convention used
    by `energy_modal_densities` (where the `z_plus`/`z_minus` energies carry the
    same `kperp2 |phi ∓ psi|^2 = |grad_perp(phi ∓ psi)|^2` weighting).
    """

    xp = backend.xp
    phi_hat = derive_phi_hat(state["omega"], grid)
    psi_hat = state["psi"]
    fields: dict[str, Any] = {}
    for name, f_hat in (("z_plus", phi_hat - psi_hat), ("z_minus", phi_hat + psi_hat)):
        dxf = fft.c2r(dx(f_hat, grid))
        dyf = fft.c2r(dy(f_hat, grid))
        fields[name] = backend.to_numpy(xp.sqrt(dxf ** 2 + dyf ** 2))
    return fields


def z_profiles(
    state: State,
    grid: Any,
    fft: Any,
    backend: Any,
    params: Any,
    linear_ops: dict[str, Any] | None = None,
    workspace: Any | None = None,
    dealias_mask: Any | None = None,
) -> dict[str, np.ndarray]:
    """Return the perpendicular-average energy profiles written to z_profiles.csv.

    With `linear_ops` the local dissipation profiles are included. With
    `linear_ops` and `workspace` as well, the right-hand side is evaluated
    once more so every energy also gets a closed local budget, d_t W(z) and
    its terms (see `rmhdgpu.diagnostics.z_profiles`).
    """

    fields = channel_fields(state, grid, params)
    damping_rates = rates = brackets = None
    if linear_ops is not None:
        damping_rates = {
            **_reservoir_damping_rates(state, linear_ops, params),
            "phi": -linear_ops["omega"] * fields.phi_hat,
            "psi": -linear_ops["psi"] * fields.psi_hat,
        }
    if linear_ops is not None and workspace is not None:
        # Full rate of change without forcing: the ideal right-hand side plus damping.
        rate = ideal_rhs(state, grid, fft, workspace, params, dealias_mask=dealias_mask)
        for name in FIELD_NAMES:
            rate[name][...] -= linear_ops[name] * state[name]
        rates = {
            "phi": derive_phi_hat(rate["omega"], grid),
            "psi": rate["psi"],
            "du_par": rate["du_par"],
            "db_par": rate["db_par"],
            "s": derive_s_hat(rate["drho"], rate["db_par"], params),
        }
        # poisson_bracket returns a shared workspace buffer, so copy each result.
        brackets = {
            "psi_db": poisson_bracket(fields.psi_hat, fields.db_par_hat, grid, fft, workspace, mask=dealias_mask).copy(),
            "psi_du": poisson_bracket(fields.psi_hat, fields.du_par_hat, grid, fft, workspace, mask=dealias_mask).copy(),
        }
    return energy_z_profiles(
        fields, grid, fft, backend, derived_parameters(params),
        damping_rates=damping_rates, rates=rates, brackets=brackets,
    )


def characteristic_speeds(params: Any) -> list[float]:
    """Return parallel linear speeds relevant to the CFL estimate."""

    p = derived_parameters(params)
    return [p.vA, p.vA * np.sqrt(p.alpha)]
    

def ideal_rhs(
    state: State,
    grid: Any,
    fft: Any,
    workspace: Any,
    params: Any,
    dealias_mask: Any | None = None,
    out: State | None = None,
) -> State:
    """Return the Fourier-space ideal RHS of the inhomogeneous four-field system."""

    p = derived_parameters(params)

    psi_hat = state["psi"]
    omega_hat = state["omega"]
    du_par_hat = state["du_par"]
    dbpar_hat = state["db_par"]
    drho_hat = state["drho"]

    phi_hat = derive_phi_hat(omega_hat, grid)
    lap_psi_hat = lap_perp(psi_hat, grid)

    rhs_state = state.zeros_like() if out is None else out
    rhs_state.fill_zero()

    "psi_t = vA * dz(phi) - {phi, psi}"
    rhs_psi = rhs_state["psi"]
    rhs_psi[...] = p.vA * dz(phi_hat, grid)
    rhs_psi[...] -= poisson_bracket(
        phi_hat,
        psi_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )

    """
    `omega_t = vA * dz(lap_perp psi) - {phi, omega} + {psi, lap_perp psi} 
    - g dy(delta rho/rho_0)` 
    """
    rhs_omega = rhs_state["omega"]
    rhs_omega[...] = p.vA * dz(lap_psi_hat, grid)
    rhs_omega[...] -= poisson_bracket(
        phi_hat,
        omega_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_omega[...] += poisson_bracket(
        psi_hat,
        lap_psi_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_omega[...] -= p.g * dy(drho_hat, grid)

    "(du_par)_t = vA^2 dz(db_par) + vA{psi, db_par} - {Phi, du_par} - vA*K_B0 dy(psi) "

    rhs_dupar = rhs_state["du_par"]
    rhs_dupar[...] = (p.vA**2) * dz(dbpar_hat, grid)
    rhs_dupar[...] += (p.vA) * poisson_bracket(
        psi_hat,
        dbpar_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_dupar[...] -= poisson_bracket(
        phi_hat,
        du_par_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_dupar[...] -= p.vA * p.K_b0 * dy(psi_hat, grid)

    """
    (db_par)_t = alpha * dz(du_par) + alpha/vA * {psi, du_par} - {Phi, db_par} 
      - alpha*K_B0 * dy(phi) + alpha*K_p0/gamma *dy(phi) 
    """

    rhs_dbpar = rhs_state["db_par"]
    rhs_dbpar[...] = p.alpha * dz(du_par_hat, grid)
    rhs_dbpar[...] += p.alpha/p.vA * poisson_bracket(
        psi_hat,
        du_par_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_dbpar[...] -= poisson_bracket(
        phi_hat,
        dbpar_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_dbpar[...] += p.alpha * p.K_b0 * dy(phi_hat, grid)
    rhs_dbpar[...] -= p.alpha * p.K_p0/p.gamma * dy(phi_hat, grid)

    """
    (delta rho/rho0)_t = -alpha/chi * dz(du_par) - alpha/(vA*chi) * {psi, du_par}
    -alpha/chi * K_B0 dy(phi) + K_rho0 dy(phi) 
    - alpha/chi * K_p0 dy(phi) - {phi, delta rho/rho0}
    """
    rhs_drho = rhs_state["drho"]
    rhs_drho[...] = -p.alpha/p.chi * dz(du_par_hat, grid)
    rhs_drho[...] -= p.alpha/(p.vA * p.chi) * poisson_bracket(
        psi_hat,
        du_par_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )
    rhs_drho[...] -= p.alpha /  p.chi * p.K_b0 * dy(phi_hat, grid)
    rhs_drho[...] += p.K_rho0 * dy(phi_hat, grid)
    rhs_drho[...] -= p.alpha / p.gamma * p.K_p0* dy(phi_hat, grid)
    rhs_drho[...] -= poisson_bracket(
        phi_hat,
        drho_hat,
        grid,
        fft,
        workspace,
        mask=dealias_mask,
    )



    return rhs_state


def linear_matrix(kx: float, ky: float, kz: float, params: Any) -> np.ndarray:
    """Return the 5x5 linear matrix for one Fourier mode.

    The field order is `[psi, omega, upar, dbpar, drho]`. For `k_perp = 0`, the
    `psi/omega` Alfvénic block is set to zero because the inverse perpendicular
    Laplacian is not meaningful there in the RMHD subspace.
    """

    p = derived_parameters(params)
    matrix = np.zeros((5, 5), dtype=np.complex128)
    ikz = 1j * float(kz)
    iky = 1j * float(ky)
    kperp2 = float(kx) ** 2 + float(ky) ** 2

    if kperp2 > 0.0:
        matrix[0, 1] = -p.vA * ikz / kperp2
        matrix[1, 0] = -p.vA * ikz * kperp2
        matrix[2, 1] = -iky * p.alpha * (p.K_b0 - p.K_p0 / p.gamma)/kperp2
        matrix[4, 1] = iky * (p.alpha * p.K_b0/p.chi - p.K_rho0 + p.alpha * p.K_p0/p.gamma)/kperp2
        
    matrix[1, 4] = -iky * p.g
    matrix[2, 3] = p.alpha * ikz
    matrix[3, 0] = -iky * p.vA * p.K_b0
    matrix[3, 2] = ikz * p.vA ** 2
    matrix[4, 3] = -p.alpha * ikz/p.chi
    return matrix


def _dissipation_spec_for_field(
    params: Any,
    field_name: str,
    dissipation_spec: Mapping[str, Mapping[str, float | int]] | None,
) -> Mapping[str, float | int]:
    if dissipation_spec is not None:
        return dissipation_spec[field_name]
    if isinstance(params, Mapping):
        return params["dissipation"][field_name]
    return getattr(params, "dissipation")[field_name]


def dissipation_operator(
    grid: Any,
    params: Any,
    field_name: str,
    dissipation_spec: Mapping[str, Mapping[str, float | int]] | None = None,
) -> Any:
    """Return the nonnegative diagonal damping operator `D_i(k)` for one field."""

    spec = _dissipation_spec_for_field(params, field_name, dissipation_spec)
    nu_perp = float(spec["nu_perp"])
    nu_par = float(spec["nu_par"])
    n_perp = int(spec["n_perp"])
    n_par = int(spec["n_par"])

    operator = 0.0
    if nu_perp > 0.0:
        operator = operator + nu_perp * (grid.kperp2**n_perp)
    if nu_par > 0.0:
        operator = operator + nu_par * (grid.kpar2**n_par)
    if isinstance(operator, float):
        operator = grid.kperp2 * 0.0
    return operator


def build_dissipation_operators(
    grid: Any,
    params: Any,
    field_names: list[str] | None = None,
    dissipation_spec: Mapping[str, Mapping[str, float | int]] | None = None,
) -> dict[str, Any]:
    """Build the diagonal damping operators for all evolved fields."""

    names = FIELD_NAMES if field_names is None else field_names
    return {
        name: dissipation_operator(grid, params, name, dissipation_spec=dissipation_spec)
        for name in names
    }


def energy_modal_densities(
    state: State,
    grid: Any,
    backend: Any,
    params: Any | None,
) -> dict[str, Any]:
    """Return the modal energy densities binned into the shell spectra."""

    xp = backend.xp
    p = derived_parameters(params)
    phi_hat = derive_phi_hat(state["omega"], grid)
    s_hat = derive_s_hat(state["drho"], state["db_par"], params)
    kperp2 = grid.kperp2

    # Elsasser fields z± = u_perp ∓ b_perp/sqrt(4 pi rho0) = z_hat x grad_perp(phi ∓ psi).
    # The 1/4 weight is the standard pseudo-energy normalization, so that
    # z_plus + z_minus = u_perp + b_perp shell by shell. `phi - psi` is the
    # branch obeying `d_t f + vA d_z f = 0`, so it is the one propagating along
    # `+b_hat`; this matches `derived_output_fields` and the `s` equation set.
    return {
        "u_perp": 0.5 * kperp2 * (xp.abs(phi_hat) ** 2),
        "b_perp": 0.5 * kperp2 * (xp.abs(state["psi"]) ** 2),
        "du_par": 0.5 * (xp.abs(state["du_par"]) ** 2),
        "db_par": 0.5 * p.dbpar_energy_weight * (xp.abs(state["db_par"]) ** 2),
        "drho": 0.5 * p.entropy_energy_weight * (xp.abs(s_hat) ** 2),
        "z_plus": 0.25 * kperp2 * (xp.abs(phi_hat - state["psi"]) ** 2),
        "z_minus": 0.25 * kperp2 * (xp.abs(phi_hat + state["psi"]) ** 2),
    }


def perpendicular_energy_spectra(
    state: State,
    grid: Any,
    backend: Any,
    *,
    bin_width: float | None = None,
    params: Any | None = None,
) -> dict[str, np.ndarray]:
    """Return the inhomogeneous rmhd shell spectra."""

    spectra: dict[str, np.ndarray] = {}
    for name, density in energy_modal_densities(state, grid, backend, params).items():
        kperp, spectrum = perpendicular_shell_spectrum(density, grid, backend, bin_width=bin_width)
        spectra.setdefault("kperp", kperp)
        spectra[name] = spectrum
    return spectra


def perpendicular_flux_spectra(
    state: State,
    grid: Any,
    backend: Any,
    *,
    bin_width: float | None = None,
    params: Any,
) -> dict[str, np.ndarray]:
    """Return the shell spectra of V_rho_x and the two parts of V_psi_x (see compressive_channels)."""

    return channels.perpendicular_flux_spectra(
        channel_fields(state, grid, params), grid, backend, derived_parameters(params), bin_width=bin_width
    )


def parallel_energy_spectra(
    state: State,
    grid: Any,
    backend: Any,
    *,
    bin_width: float | None = None,
    params: Any | None = None,
) -> dict[str, np.ndarray]:
    """Return the inhomogeneous rmhd parallel (kz) shell spectra."""

    spectra: dict[str, np.ndarray] = {}
    for name, density in energy_modal_densities(state, grid, backend, params).items():
        kprl, spectrum = parallel_shell_spectrum(density, grid, backend, bin_width=bin_width)
        spectra.setdefault("kprl", kprl)
        spectra[name] = spectrum
    return spectra


def total_energy_modal_density(state: State, grid: Any, backend: Any, params: Any) -> Any:
    """Return the modal quadratic density for the S09 total energy.

    The Alfvénic fields are measured as physical perpendicular amplitudes:
    `u_perp ~ grad_perp phi` and `b_perp ~ grad_perp psi`. Therefore the modal
    density uses `k_perp^2 |phi_hat|^2` and `k_perp^2 |psi_hat|^2`, not raw
    potential amplitudes.

    In code variables:

    `E = 0.5 * (|grad_perp phi|^2 + |grad_perp psi|^2 + |upar|^2`
    `           +  |dbpar|^2 + 
                |s|^2 `)`

    with `gamma = 5/3`.
    """

    xp = backend.xp
    p = derived_parameters(params)
    phi_hat = derive_phi_hat(state["omega"], grid)
    s_hat = derive_s_hat(state["drho"], state["db_par"], params)
    return (
        0.5 * grid.kperp2 * (xp.abs(phi_hat) ** 2 + xp.abs(state["psi"]) ** 2)
        + 0.5 * xp.abs(state["du_par"]) ** 2
        + 0.5 * p.dbpar_energy_weight * xp.abs(state["db_par"]) ** 2
        + 0.5 * p.entropy_energy_weight * xp.abs(s_hat) ** 2
    )


def total_energy(state: State, grid: Any, backend: Any, params: Any) -> float:
    """Return the volume-averaged total energy for this equation set."""

    density_hat = total_energy_modal_density(state, grid, backend, params)
    return modal_average(density_hat, grid, backend)


def alfvenic_energy(state: State, grid: Any, backend: Any) -> float:
    """Return the inhomogeneous RMHD Alfvenic energy partition."""

    xp = backend.xp
    phi_hat = derive_phi_hat(state["omega"], grid)
    density_hat = 0.5 * grid.kperp2 * (xp.abs(phi_hat) ** 2 + xp.abs(state["psi"]) ** 2)
    return modal_average(density_hat, grid, backend)


def _unweighted_field_energy(field_hat: Any, grid: Any, backend: Any) -> float:
    return modal_average(0.5 * backend.xp.abs(field_hat) ** 2, grid, backend)


def total_energy_stratification_rhs(state: State, grid: Any, backend: Any, params: Any) -> float:
    """
    Return the source term of the energy (Y)
    
    Y = 
    (KB * vA^2 -  vA^2 * Kp/gamma - vA^2 * Ks/(gamma*(gamma - 1)))<db_par dy(phi)> 
    (-vA * KB)<du_par dy(psi)>
    ( -g - (cs^2 * Ks)/(gamma(gamma - 1)) )< drho dy(phi)>
    """

    p = derived_parameters(params)

    phi_hat = derive_phi_hat(state["omega"], grid)
    dyphi_hat = dy(phi_hat, grid)
    psi_hat = state["psi"]
    dypsi_hat = dy(psi_hat, grid)
    
    du_prl_avg = modal_inner_product_average(dypsi_hat, state["du_par"], grid, backend)
    du_prl_weight = -p.vA * p.K_b0
    
    db_prl_avg = modal_inner_product_average(dyphi_hat, state["db_par"], grid, backend)
    db_prl_weight = p.K_b0 * p.vA**2 - p.vA**2 * p.K_p0 / p.gamma - p.vA**2 * p.K_s /(p.gamma * (p.gamma - 1))

    drho_avg = modal_inner_product_average(dyphi_hat, state["drho"], grid, backend)
    drho_weight = -p.g - p.cs2 * p.K_s/(p.gamma * (p.gamma - 1))

    return db_prl_avg * db_prl_weight + du_prl_avg * du_prl_weight + drho_avg * drho_weight

def total_energy_dissipation_modal_density(
    state: State,
    grid: Any,
    backend: Any,
    linear_ops: dict[str, Any],
    params: Any,
) -> Any:
    """
    Return the signed modal dissipative `d_t E`, from the active operators.

    Shared by the scalar budget term and the `heating_total` spectrum, before
    rFFT weights and volume normalization. Sign convention:

    `d_t E = forcing + other_terms + dissipation`

    so this term is negative when diagonal damping removes energy. The weights
    match :func:`total_energy_modal_density` exactly.
    """

    xp = backend.xp
    p = derived_parameters(params)
    phi_hat = derive_phi_hat(state["omega"], grid)
    s_hat = derive_s_hat(state["drho"], state["db_par"], params)
    # s is diagnostic here: damping drho and db_par induces
    # `s_t = -D_rho s + (gamma/chi)(D_b - D_rho) db_par`, so the entropy part
    # of the budget carries a cross term that vanishes only when the drho and
    # db_par operators are identical (e.g. auto-dissipation mode).
    density_hat = (
        -linear_ops["omega"] * grid.kperp2 * (xp.abs(phi_hat) ** 2)
        - linear_ops["psi"] * grid.kperp2 * (xp.abs(state["psi"]) ** 2)
        - linear_ops["du_par"] * xp.abs(state["du_par"]) ** 2
        - p.dbpar_energy_weight * linear_ops["db_par"] * xp.abs(state["db_par"]) ** 2
        - p.entropy_energy_weight * linear_ops["drho"] * xp.abs(s_hat) ** 2
        + p.entropy_energy_weight
        * (p.gamma / p.chi)
        * (linear_ops["db_par"] - linear_ops["drho"])
        * xp.real(xp.conj(s_hat) * state["db_par"])
    )
    return density_hat


def total_energy_dissipation_rhs(
    state: State,
    grid: Any,
    backend: Any,
    linear_ops: dict[str, Any],
    params: Any,
) -> float:
    """Return the signed dissipative contribution to `d_t E`."""

    density_hat = total_energy_dissipation_modal_density(state, grid, backend, linear_ops, params)
    return modal_average(density_hat, grid, backend)


def _reservoir_damping_rates(state: State, linear_ops: dict[str, Any], params: Any) -> dict[str, Any]:
    """Return the rate each reservoir field changes at under damping alone.

    s is derived, `s = -(gamma/chi) db_par - gamma drho`, so damping db_par
    and drho gives `s_t = (gamma/chi) D_b db_par + gamma D_rho drho`.
    """

    p = derived_parameters(params)
    return {
        "du_par": -linear_ops["du_par"] * state["du_par"],
        "db_par": -linear_ops["db_par"] * state["db_par"],
        "s": (p.gamma / p.chi) * linear_ops["db_par"] * state["db_par"]
        + p.gamma * linear_ops["drho"] * state["drho"],
    }


def compute_conserved_quantity_budgets(
    state: State,
    *,
    grid: Any,
    backend: Any,
    params: Any,
    linear_ops: dict[str, Any] | None = None,
    extra_rhs_terms: dict[str, dict[str, float]] | None = None,
    fft: Any | None = None,
    workspace: Any | None = None,
    dealias_mask: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return conserved-quantity values plus named signed RHS contributions.

    Always returns `total_energy`, `w_plus` and `w_minus`. With `fft` and
    `workspace` it also returns the compressive reservoirs `w_par_u`,
    `w_par_b`, `w_p` and `w_s` (see `channels.reservoir_budgets`), whose
    nonlinear exchange term needs one Poisson bracket.

    Caveat: the reservoirs use the physical db_par weight vA^2/alpha, but this
    module's `total_energy` weights db_par by 1/alpha, so the six reservoirs
    add up to `total_energy` only when vA = 1.
    """

    p = derived_parameters(params)
    fields = channel_fields(state, grid, params)
    fluxes = channels.fluxes_and_channels(fields, grid, backend, p)

    # The three ACR channels replace the single `stratification` term: they sum
    # to it exactly, so `total_energy_rhs_total` is unchanged.
    rhs_terms: dict[str, float] = {name: fluxes[name] for name in channels.ACR_CHANNELS}
    if linear_ops is not None:
        rhs_terms["dissipation"] = total_energy_dissipation_rhs(
            state,
            grid,
            backend,
            linear_ops,
            params,
        )
    if extra_rhs_terms is not None:
        rhs_terms.update(
            {
                name: float(value)
                for name, value in extra_rhs_terms.get("total_energy", {}).items()
            }
        )

    budgets: dict[str, dict[str, Any]] = {
        "total_energy": {
            "value": total_energy(state, grid, backend, params),
            "rhs_terms": rhs_terms,
        }
    }
    budgets.update(channels.elsasser_budgets(fields, fluxes, grid, backend, linear_ops=linear_ops))
    if fft is not None and workspace is not None:
        budgets.update(
            channels.reservoir_budgets(
                fields,
                grid,
                backend,
                p,
                fft=fft,
                workspace=workspace,
                dealias_mask=dealias_mask,
                damping_rates=None if linear_ops is None else _reservoir_damping_rates(state, linear_ops, params),
            )
        )
    if extra_rhs_terms is not None:
        for quantity_name, payload in budgets.items():
            if quantity_name == "total_energy":
                continue
            payload["rhs_terms"].update(
                {
                    name: float(value)
                    for name, value in extra_rhs_terms.get(quantity_name, {}).items()
                }
            )
    return budgets


def conserved_quantity_values(
    state: State,
    *,
    grid: Any,
    backend: Any,
    params: Any,
) -> dict[str, float]:
    """Return the current value of each tracked conserved quantity.

    The run driver uses this to book forcing and projection kicks against every
    conserved quantity, not just `total_energy`. It deliberately skips the
    fluxes and dissipation terms, which are not needed for a kick.
    """

    fields = channel_fields(state, grid, params)
    z_plus_hat, z_minus_hat = channels.elsasser_potentials(fields.phi_hat, fields.psi_hat)
    return {
        "total_energy": total_energy(state, grid, backend, params),
        "w_plus": channels.elsasser_energy(z_plus_hat, grid, backend),
        "w_minus": channels.elsasser_energy(z_minus_hat, grid, backend),
        **channels.reservoir_values(fields, grid, backend, derived_parameters(params)),
    }


def compute_equation_scalar_diagnostics(
    state: State,
    *,
    grid: Any,
    fft: Any,
    backend: Any,
    params: Any,
    workspace: Any | None = None,
    linear_ops: dict[str, Any] | None = None,
    budget_rhs_terms: dict[str, dict[str, float]] | None = None,
    extra_rhs_terms: dict[str, dict[str, float]] | None = None,
    dealias_mask: Any | None = None,
) -> dict[str, float]:
    """Return S09-specific scalar diagnostics.

    Equation modules own scientifically meaningful scalar diagnostics. For a
    new equation set, provide this function and include the standard
    `total_energy` / `total_energy_rhs_*` names so generic budget plotting
    tools can operate without knowing equation-specific details.

    With `fft` and `workspace` the rms sizes of the RHS terms and the
    `chi_rhs_*` / `chi_s_*` ratios are added (`rhs_ratios`); pass the solver's
    `dealias_mask` so their nonlinear terms match the time stepper's.
    """

    alfvenic = alfvenic_energy(state, grid, backend)
    du_par = _unweighted_field_energy(state["du_par"], grid, backend)
    db_par = _unweighted_field_energy(state["db_par"], grid, backend)
    diagnostics = {
        "alfvenic_energy": alfvenic,
        "du_par_energy": du_par,
        "db_par_energy": db_par,
        "total_energy_proxy": alfvenic + du_par + db_par,
    }
    diagnostics.update(
        channels.channel_scalar_diagnostics(
            channel_fields(state, grid, params),
            grid,
            backend,
            derived_parameters(params),
        )
    )
    # Energy at k_z = 0, split into k_y = 0 (mean profiles <f>(x)) and k_y != 0.
    diagnostics.update(
        kz0_sectors.kz0_sector_energies(
            energy_modal_densities(state, grid, backend, params), KZ0_SECTOR_FIELDS, grid, backend,
        )
    )
    if fft is not None and workspace is not None:
        diagnostics.update(
            rhs_ratios.rhs_ratio_diagnostics(
                channel_fields(state, grid, params),
                grid,
                fft,
                backend,
                workspace,
                derived_parameters(params),
                dealias_mask=dealias_mask,
            )
        )
    # Instantaneous dissipative loss from the active operators; it must match
    # the sum of the `heating_total` spectrum, so take it before any
    # interval-mean or extra RHS terms replace the budget's dissipation entry.
    if linear_ops is not None:
        diagnostics["heating_total"] = -total_energy_dissipation_rhs(state, grid, backend, linear_ops, params)

    budgets = compute_conserved_quantity_budgets(
        state,
        grid=grid,
        backend=backend,
        params=params,
        linear_ops=linear_ops,
        extra_rhs_terms=extra_rhs_terms,
        fft=fft,
        workspace=workspace,
    )
    for quantity_name, payload in budgets.items():
        rhs_terms = payload.setdefault("rhs_terms", {})
        if budget_rhs_terms is not None and quantity_name in budget_rhs_terms:
            rhs_terms.clear()
            rhs_terms.update(
                {name: float(value) for name, value in budget_rhs_terms[quantity_name].items()}
            )
        rhs_terms.setdefault("dissipation", 0.0)
        rhs_terms.setdefault("forcing", 0.0)
    diagnostics.update(flatten_conserved_quantity_budgets(budgets))
    return diagnostics


# Controlled forcing acts on the Alfvénic pair only, exactly as in s09. The
# shared standard hooks apply unchanged because this module has the same
# Alfvénic sector as s09:
#   - omega = lap_perp(phi), so zeta+/- = phi -/+ psi gives the native branch
#     vorticities W+/- = omega +/- k_perp^2 psi;
#   - the Alfvénic energy is the unweighted 0.5 * k_perp^2 (|phi|^2 + |psi|^2)
#     with no psi/omega cross terms against the other fields, so the work done
#     on a branch is exactly the change in total_energy;
#   - the psi/omega block of linear_matrix is the s09 one, so z+ travels at +vA.
# With nonzero background gradients (K_rho0, K_p0, g) z+/- are not linear
# eigenmodes: the controller sets z+ itself, but energy put into z+ also
# leaks linearly into z- and the compressive fields.
from rmhdgpu.forcing_fields import (
    standard_metric as forcing_metric,
    standard_native_parameters as forcing_native_parameters,
    standard_energy_factors as forcing_energy_factors,
    standard_branch_values as forcing_branch_values,
    standard_apply_gain as forcing_apply_gain,
    standard_seed_branch as forcing_seed_branch,
    standard_characteristic_speed as forcing_characteristic_speed,
    vorticity_shell_density as forcing_shell_density,
    vorticity_perpendicular_energy as forcing_perpendicular_energy,
    vorticity_perpendicular_shell_energy as forcing_perpendicular_shell_energy,
    vorticity_measurement as forcing_measurement,
)


def forcing_budget_work(event):
    """Book one controlled-forcing kick against every tracked energy it changes.

    The controller adds to exactly one branch potential, phi - psi for `plus`
    or phi + psi for `minus` (see `forcing_fields.add_potential_increment`),
    so its work `work_z` changes that branch's W± and the total energy, and
    nothing else: the other branch and the compressive fields are untouched.
    """

    return {"total_energy": event["work_z"], f"w_{event['branch']}": event["work_z"]}


def forcing_fields(config):
    """Map controlled Elsasser branches to this module's evolved fields."""
    from rmhdgpu.forcing_fields import alfvenic_fields
    return alfvenic_fields(config, velocity="omega", magnetic="psi")
