"""Two-dimensional energy spectra E(k_perp, k_par).

Each output bins a modal energy density into (k_perp shell, |k_z|) cells:

    E(k_perp, k_par) = sum over modes with k_perp in shell n and |kz| = k_par
                       of  w(kz) * e(k) / N^2,        N = Nx * Ny * Nz.

- The k_perp shells are exactly those of the 1D perpendicular spectrum
  (`spectra.perpendicular_shell_spectrum`): shell n holds
  n * dk <= k_perp < (n + 1) * dk, centred at (n + 1/2) dk.
- z is the real-FFT axis, so every last-axis index already holds a single
  k_par = |kz| >= 0. No parallel binning is needed: k_par takes the values
  2 pi m / Lz, m = 0 .. Nz/2, the same as the 1D parallel spectrum.
- w(kz) are the one-sided rFFT weights (2 for the interior kz planes, which
  stand in for the omitted negative-kz half, 1 for kz = 0 and the Nyquist
  plane), so the normalization is a volume average.

Hence, for every quantity,

    sum over k_par  of E(k_perp, k_par) = E(k_perp)   (spectra.csv)
    sum over k_perp of E(k_perp, k_par) = E(k_par)    (spectra_prl.csv)
    sum over both                       = the volume-averaged energy.

The modal densities are the energy partitions of
`rmhdgpu.diagnostics.energy_flux.energy_densities`, the same ones as in
energy_flux.csv: always "total" (the equation set's
`total_energy_modal_density`) plus z_plus and z_minus with the
(1/4) k_perp^2 |phi -/+ psi|^2 weight, so z_plus + z_minus = u_perp + b_perp.
Sets with an `energy_modal_densities` hook (the inhomogeneous nokia sets) add
their own per-field partitions (u_perp, b_perp, du_par, db_par, drho, ...).

For the nokia sets these are exactly the densities of spectra.csv and
spectra_prl.csv, so the marginals match those files column by column. The
alfvenic, s09 and low_beta_stratified sets write z_plus/z_minus to
spectra.csv with the (1/2) k_perp^2 |zeta|^2 weight of
`diagnostics.alfvenic.elsasser_energies`, so there their spectra.csv z_plus
is twice the k_par-sum of this file's z_plus.

k_par here is kz, the wavenumber along the *mean* field. With large
field-line wandering it overestimates the wavenumber along the local field.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rmhdgpu.diagnostics.energy_flux import energy_densities
from rmhdgpu.diagnostics.spectra import _cached_shell_index

_PERP_PRL_INDEX_CACHE: dict[tuple, tuple[Any, Any, np.ndarray, np.ndarray]] = {}


def _cached_perp_prl_index(grid: Any, backend: Any, bin_width: float) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """Per-mode flat (k_perp shell, kz) bin index and rfft weights on the device, and the bin coordinates.

    In C order the last (kz) axis varies fastest, so flat mode i has kz index
    i % Nkz. The bin of a mode is `shell * Nkz + kz_index`, so a bincount
    reshaped to (Nshell, Nkz) is the 2D spectrum.
    """

    cache_key = (grid.Nx, grid.Ny, grid.Nz, float(grid.Lx), float(grid.Ly), float(grid.Lz), bin_width,
                 backend.xp.__name__)
    cached = _PERP_PRL_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    xp = backend.xp
    shell_index, weights, kperp = _cached_shell_index(grid, backend, bin_width)
    nkz = grid.fourier_shape[-1]
    kz_index = xp.arange(shell_index.size, dtype=shell_index.dtype) % nkz
    flat_bin = shell_index * nkz + kz_index
    kprl = np.abs(backend.to_numpy(grid.kz).ravel().astype(np.float64))
    cached = (flat_bin, weights, kperp, kprl)
    _PERP_PRL_INDEX_CACHE[cache_key] = cached
    return cached


def perp_prl_shell_spectrum(
    density_hat: Any,
    grid: Any,
    backend: Any,
    bin_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin a Fourier-space modal density into (k_perp shell, k_par) cells.

    Returns `(kperp, kprl, spectrum)` with `spectrum.shape == (kperp.size, kprl.size)`.
    The normalization matches the 1D spectra (see the module docstring), so
    the two marginal sums reproduce `perpendicular_shell_spectrum` and
    `parallel_shell_spectrum` for the same density and bin width.
    """

    if bin_width is None:
        bin_width = min(2.0 * np.pi / grid.Lx, 2.0 * np.pi / grid.Ly)
    flat_bin, weights, kperp, kprl = _cached_perp_prl_index(grid, backend, float(bin_width))
    normalization = float(np.prod(grid.real_shape) ** 2)
    modal_density = weights * density_hat / normalization

    # One bincount on the device; only the Nshell x Nkz totals are copied back.
    nbins = kperp.size * kprl.size
    spectrum = backend.xp.bincount(flat_bin, weights=modal_density.ravel(), minlength=nbins)[:nbins]
    spectrum = backend.to_numpy(spectrum).astype(np.float64).reshape(kperp.size, kprl.size)
    return kperp, kprl, spectrum


def perp_prl_energy_spectra_from_state(
    state: Any,
    grid: Any,
    backend: Any,
    *,
    equation_module: Any,
    params: Any,
    bin_width: float | None = None,
) -> dict[str, np.ndarray]:
    """Return {"kperp": ..., "kprl": ..., <partition>: E(k_perp, k_par), ...} for every energy partition."""

    spectra: dict[str, np.ndarray] = {}
    for name, density in energy_densities(state, grid, backend, params, equation_module).items():
        kperp, kprl, spectrum = perp_prl_shell_spectrum(density, grid, backend, bin_width=bin_width)
        spectra.setdefault("kperp", kperp)
        spectra.setdefault("kprl", kprl)
        spectra[name] = spectrum
    return spectra
