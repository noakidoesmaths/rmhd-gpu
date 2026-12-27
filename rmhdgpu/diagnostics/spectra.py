"""Simple perpendicular shell spectra."""

from __future__ import annotations

from typing import Any

import numpy as np

PERPENDICULAR_SPECTRUM_KEYS = ("u_perp", "b_perp", "upar", "dbpar", "s")
_SPECTRUM_GRID_CACHE: dict[tuple[int, int, int, float, float, float], tuple[np.ndarray, np.ndarray]] = {}


def _rfft_weights(grid: Any) -> np.ndarray:
    weights = np.ones(grid.fourier_shape, dtype=np.float64)
    if grid.Nz % 2 == 0:
        weights[..., 1:-1] = 2.0
    else:
        weights[..., 1:] = 2.0
    return weights


def _cached_spectrum_grid_arrays(grid: Any, backend: Any) -> tuple[np.ndarray, np.ndarray]:
    cache_key = (grid.Nx, grid.Ny, grid.Nz, float(grid.Lx), float(grid.Ly), float(grid.Lz))
    cached = _SPECTRUM_GRID_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kperp_np = np.sqrt(backend.to_numpy(grid.kperp2))
    weights = _rfft_weights(grid)
    _SPECTRUM_GRID_CACHE[cache_key] = (kperp_np, weights)
    return kperp_np, weights


_SHELL_INDEX_CACHE: dict[tuple, tuple[Any, Any, np.ndarray]] = {}


def _cached_shell_index(grid: Any, backend: Any, bin_width: float) -> tuple[Any, Any, np.ndarray]:
    """Per-mode k_perp shell index and rfft weights (on the backend's device), and the shell centres.

    Shell n holds the modes with n * bin_width <= k_perp < (n + 1) * bin_width.
    Built once per grid, bin width and array library, then reused.
    """

    cache_key = (grid.Nx, grid.Ny, grid.Nz, float(grid.Lx), float(grid.Ly), float(grid.Lz), bin_width,
                 backend.xp.__name__)
    cached = _SHELL_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kperp_np, weights_np = _cached_spectrum_grid_arrays(grid, backend)
    edges = np.arange(0.0, float(kperp_np.max()) + 1.5 * bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_index_np = np.floor(kperp_np.ravel() / bin_width).astype(np.int64)
    cached = (backend.xp.asarray(shell_index_np), backend.xp.asarray(weights_np), centers)
    _SHELL_INDEX_CACHE[cache_key] = cached
    return cached


def perpendicular_shell_spectrum(
    density_hat: Any,
    grid: Any,
    backend: Any,
    bin_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin a Fourier-space modal density into perpendicular shells.

    The shell spectrum is the sum of the supplied modal density over shells in
    `k_perp = sqrt(kx^2 + ky^2)`, with the omitted negative-`kz` half of the
    real FFT accounted for by the standard one-sided rFFT weights.

    The returned normalization is a volume average: shell values sum to the
    total weighted modal density divided by `N^2`, where
    `N = Nx * Ny * Nz`.
    """

    if bin_width is None:
        bin_width = min(2.0 * np.pi / grid.Lx, 2.0 * np.pi / grid.Ly)
    shell_index, weights, centers = _cached_shell_index(grid, backend, float(bin_width))
    normalization = float(np.prod(grid.real_shape) ** 2)
    modal_density = weights * density_hat / normalization

    # Sum each shell on the device (bincount adds the weights of every mode
    # with the same shell index) and copy back only the shell totals.
    xp = backend.xp
    spectrum = xp.bincount(shell_index, weights=modal_density.ravel(), minlength=centers.size)[: centers.size]
    return centers, backend.to_numpy(spectrum).astype(np.float64)


def parallel_shell_spectrum(
    density_hat: Any,
    grid: Any,
    backend: Any,
    bin_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin a Fourier-space modal density into parallel (kz) shells.

    The rFFT axis is z, so every last-axis index already holds a single
    `|kz|` value: the shell spectrum is just the modal density summed over
    `(kx, ky)` per kz index, with the omitted negative-`kz` half of the real
    FFT accounted for by the standard one-sided rFFT weights. `bin_width` is
    accepted for signature symmetry with `perpendicular_shell_spectrum` and
    ignored.

    The returned normalization matches `perpendicular_shell_spectrum`: shell
    values sum to the total weighted modal density divided by `N^2`, where
    `N = Nx * Ny * Nz`.
    """

    density_np = backend.to_numpy(density_hat)
    _, weights = _cached_spectrum_grid_arrays(grid, backend)
    normalization = float(np.prod(grid.real_shape) ** 2)
    modal_density = weights * density_np / normalization

    kprl = backend.to_numpy(grid.kz).ravel().astype(np.float64)
    spectrum = modal_density.sum(axis=(0, 1))
    return kprl, spectrum


def perpendicular_energy_spectrum_from_state(
    state: Any,
    grid: Any,
    backend: Any | None = None,
    bin_width: float | None = None,
    equation_module: Any | None = None,
    params: Any | None = None,
    linear_ops: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Return energy spectra, plus instantaneous heating if operators are supplied.

    The inhomogeneous sets also get the spectra of their fluxes across the
    background gradient (`V_rho_x` and the two parts of `V_psi_x`), which need
    `params` and can be negative.

    Use the actual runtime operators: rebuilding from params would silently use
    stale manual coefficients during auto dissipation. Existing callers that
    omit linear_ops still receive only energy spectra.
    """

    backend_obj = state.backend if backend is None else backend
    if equation_module is not None and hasattr(equation_module, "perpendicular_energy_spectra"):
        spectra = equation_module.perpendicular_energy_spectra(
            state,
            grid,
            backend_obj,
            bin_width=bin_width,
            params=params,
        )
    else:
        xp = backend_obj.xp
        spectra: dict[str, np.ndarray] = {}
        for index, field_name in enumerate(state.field_names):
            kperp, spectrum = perpendicular_shell_spectrum(
                0.5 * xp.abs(state[field_name]) ** 2,
                grid,
                backend_obj,
                bin_width=bin_width,
            )
            if index == 0:
                spectra["kperp"] = kperp
            spectra[field_name] = spectrum

    flux_spectra = getattr(equation_module, "perpendicular_flux_spectra", None)
    if flux_spectra is not None and params is not None:
        spectra.update(flux_spectra(state, grid, backend_obj, bin_width=bin_width, params=params))

    if linear_ops is not None:
        modal_loss = getattr(equation_module, "total_energy_dissipation_modal_density", None)
        if modal_loss is None:
            raise ValueError("Heating spectra require the equation's dissipation modal density.")
        # This is minus the signed dE/dt density, with the same physical field
        # weights as the scalar budget. Bin actual modal damping before summing
        # over kz; a bin-center multiplier loses both within-bin and kz detail.
        density_hat = -modal_loss(state, grid, backend_obj, linear_ops, params)
        _, spectra["heating_total"] = perpendicular_shell_spectrum(
            density_hat, grid, backend_obj, bin_width=bin_width,
        )
    return spectra


def parallel_energy_spectrum_from_state(
    state: Any,
    grid: Any,
    backend: Any | None = None,
    bin_width: float | None = None,
    equation_module: Any | None = None,
    params: Any | None = None,
) -> dict[str, np.ndarray]:
    """Return parallel (kz) shell spectra for the selected equation set."""

    backend_obj = state.backend if backend is None else backend
    if equation_module is not None and hasattr(equation_module, "parallel_energy_spectra"):
        return equation_module.parallel_energy_spectra(
            state,
            grid,
            backend_obj,
            bin_width=bin_width,
            params=params,
        )

    xp = backend_obj.xp
    spectra: dict[str, np.ndarray] = {}
    for index, field_name in enumerate(state.field_names):
        kprl, spectrum = parallel_shell_spectrum(
            0.5 * xp.abs(state[field_name]) ** 2,
            grid,
            backend_obj,
            bin_width=bin_width,
        )
        if index == 0:
            spectra["kprl"] = kprl
        spectra[field_name] = spectrum
    return spectra
def elsasser_perpendicular_spectra(
    state: Any,
    grid: Any,
    backend: Any | None = None,
    *,
    bin_width: float | None = None,
    equation_module: Any | None = None,
) -> dict[str, np.ndarray]:
    """Return ``E_plus(k_perp)`` and ``E_minus(k_perp)`` shell spectra.

    The convention matches :func:`rmhdgpu.diagnostics.alfvenic.elsasser_energies`:
    ``zeta_plus = phi - psi``, ``zeta_minus = phi + psi``, and each modal
    density is ``0.5 * k_perp^2 * |zeta|^2``.
    """

    from rmhdgpu.diagnostics.alfvenic import alfvenic_phi_hat

    if "psi" not in state.field_names:
        raise ValueError("Elsasser spectra require an evolved 'psi' field.")
    backend_obj = state.backend if backend is None else backend
    xp = backend_obj.xp
    phi_hat = alfvenic_phi_hat(state, grid, equation_module)
    kperp, energy_plus = perpendicular_shell_spectrum(
        0.5 * grid.kperp2 * xp.abs(phi_hat - state["psi"]) ** 2,
        grid,
        backend_obj,
        bin_width=bin_width,
    )
    _, energy_minus = perpendicular_shell_spectrum(
        0.5 * grid.kperp2 * xp.abs(phi_hat + state["psi"]) ** 2,
        grid,
        backend_obj,
        bin_width=bin_width,
    )
    return {"kperp": kperp, "z_plus": energy_plus, "z_minus": energy_minus}


def compute_placeholder_spectra(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Return an empty placeholder spectral diagnostics payload."""

    return {}
