# rmhdgpu

`rmhdgpu` is a single-node Fourier pseudo-spectral RMHD-style solver with three backend modes:

- `numpy`: baseline CPU path using `numpy.fft`
- `scipy_cpu`: CPU path using `scipy.fft`
- `cupy`: single-GPU path using `cupy.fft`

Current solver scope includes:

- multiple equation sets selected from `.input` files
- ideal homogeneous S09 five-field equations
- low-beta stratified three-field RMHD equations with a non-conservative energy budget
- anisotropic dissipation with integrating-factor time stepping
- optional auto-dissipation with one common adaptive perpendicular coefficient
- variable timestep support
- stochastic forcing and controlled Alfvénic shell forcing
- persistent scalar, spectral, and full-field diagnostics
- NumPy, SciPy CPU, and CuPy backends
- tests plus lightweight profiling utilities

## Installation

The package supports Python 3.10+.

From the repository root, install the package in editable mode:

```bash
python -m pip install -e .
```

On Python 3.10, `pip` will also install `tomli` automatically so `.input` files
continue to parse the same way.

After that, `python -m rmhdgpu.run ...` works from any folder, not just from inside the repository checkout. That is the most convenient setup for case-directory workflows and for running on a remote cluster.

## Running Simulations

Use `--initial-seed 42` to override `[initial_condition.parameters] seed` for
an initializer that supports a seed (for example, `random_spectrum`):

```bash
python -m rmhdgpu.run input.input --initial-seed 42
```

This is independent of `--forcing-seed`. If omitted, the initial-condition
seed from the input file (or the initializer default) is preserved.


There are two normal run modes:

- input-file mode: `python -m rmhdgpu.run filename.input`
- CLI-only mode: `python -m rmhdgpu.run --options ...`

The usual workflow for real runs is a case directory with a commented `.input` file:

```bash
python -m rmhdgpu.run cases/my_forced_case/input.input
python -m rmhdgpu.run cases/my_forced_case/input.input --tmax 20.0 --backend cupy
python -m rmhdgpu.run --backend numpy --nx 64 --ny 64 --nz 64 --tmax 0.1
```

Recommended case layout:

```text
my_case/
    input.input
    outputs/
        resolved_config.toml
        run.log
        scalar_diagnostics.csv
        spectra.csv
        energy_flux.csv
        fullfields/
            fullfield_0001.h5
            fullfield_0002.h5
            ...
```

`.input` files use TOML syntax internally.

If `output_dir` is omitted in a `.input` file, the driver writes to `outputs` relative to the input-file location. In CLI-only mode, the default is `./outputs` relative to the current working directory.

Equation sets are selected in the input file:

```toml
[equations]
type = "s09"
# Optional: use "linear" to omit nonlinear RHS terms while keeping the same
# timestepper, dissipation, forcing, diagnostics, and outputs.
mode = "nonlinear"
```

Available equation sets are:

- `alfvenic`: lightweight two-field Alfvénic system with fields `psi`, `omega`
- `s09`: homogeneous five-field system with fields `psi`, `omega`, `upar`, `dbpar`, `s`
- `low_beta_stratified`: three-field system with fields `psi`, `omega`, `a`

The selected equation set determines the evolved field list, so manual dissipation and per-field forcing-rate settings must use the matching field names.

Use `alfvenic` when you only want the Alfvénic turbulence dynamics and do not
need the slow/entropy sector from `s09`; it reduces memory use and the amount
of work per timestep. Its equation implementation is intentionally more direct
and less readable than the other equation sets because this is the performance
path for large two-field GPU runs.

The optional `[equations] mode = "linear"` switch is useful for tests and
teaching examples. It runs the same solver workflow and still calls
`ideal_rhs`, but replaces the Poisson-bracket operator by zero so nonlinear
terms are omitted. If `mode` is omitted, the default is `"nonlinear"`.

## Diagnostics Output

Diagnostics are controlled independently through the `[output]` section:

- `t_out_scal`: scalar diagnostics cadence
- `t_out_spec`: spectra cadence
- `t_out_prof`: `z_profiles.csv` cadence (inhomogeneous sets); defaults to `t_out_spec`, so set it on its own to save profiles finely without crowding the spectra
- `t_out_flux`: `energy_flux.csv` cadence; defaults to `t_out_spec`. Set it on its own for finer flux statistics (e.g. to separate bursts from quiet phases). Each output costs about as much as one time step (two right-hand-side evaluations plus the energy densities) and writes roughly 24 rows per `k_perp` shell (~130 kB at 128^3), so mind the disk: over `t = 1400`, `t_out_flux = 1` is ~200 MB but `0.02` would be ~9 GB. A cadence well below the correlation time adds little new information
- `t_out_spec2d`: `spectra_2d.csv` cadence; off (`0.0`) by default and independent of `t_out_spec`. Each output writes every (`k_perp` shell, `k_par`) cell for each energy partition, about 50k rows (~2.5 MB) at 128^3 and four times that at 256^3, so use a coarse cadence and average over a window
- `t_out_full`: full-field cadence

Cadences are in simulation time units:

- positive value: enable that output category
- `0` or negative: disable that output category

Outputs are:

- `scalar_diagnostics.csv`: one row per output time, with `time`, `step`, scalar quantities, and saved budget terms
- `spectra.csv`: tidy/long CSV with columns `time`, `step`, `quantity`, `kperp`, `value`. The inhomogeneous sets also save the fluxes across the background gradient split by eddy size: `V_rho_x`, `V_psi_x_db_par` and `V_psi_x_du_par`. These can be negative, and each sums over `kperp` to the column of the same name in `scalar_diagnostics.csv`
- `energy_flux.csv` (written every `t_out_flux`, same long format as the spectra): the scale-by-scale energy budget. For each energy partition (`total`, `z_plus`, `z_minus`, and per-field energies such as `drho` in the inhomogeneous sets), it saves the rate each kind of term changes that energy in each `k_perp` shell: `nonlinear_<partition>` (the transfer `T(k)` by the Poisson brackets, which sums to zero over `k`), `linear_<partition>` (background gradients, gravity and `d_z` terms) and `dissipation_<partition>`. Forcing kicks and the `project_*` mode projections are not included (their totals are in `scalar_diagnostics.csv`). The energy flux through `k_perp = K` is `Pi(K) = -sum_{k<K} T(k)`; `vis/plot_energy_flux.py` plots it. How it is computed is explained in `rmhdgpu/diagnostics/energy_flux.py`
- `spectra_2d.csv` (written every `t_out_spec2d`): the two-dimensional energy spectrum `E(k_perp, k_par)`, long format with columns `time`, `step`, `quantity`, `kperp`, `kprl`, `value`. `k_perp` shells are those of `spectra.csv` and `k_par = |kz|` takes the values of `spectra_prl.csv`, so summing over `kprl` gives `E(k_perp)` and summing over `kperp` gives `E(k_par)`. The quantities are the energy partitions of `energy_flux.csv`: `total` and `z_plus`/`z_minus` (weight `(1/4) k_perp^2 |phi -/+ psi|^2`, so `z_plus + z_minus = u_perp + b_perp`) for every equation set, plus the per-field energies in the inhomogeneous sets. In the `alfvenic`, `s09` and `low_beta_stratified` sets `spectra.csv` uses a `1/2` weight for `z_plus`/`z_minus`, twice this file's. `vis/plot_spectrum_2d.py` plots it. Details are in `rmhdgpu/diagnostics/spectra_2d.py`
- `z_profiles.csv` (inhomogeneous sets only, written every `t_out_prof`): the same long format with a `z` column, holding perpendicular averages `<.>_perp(z)` of the energy reservoirs and their local budget terms. For each of the six energies it also has `<energy>_dt`, the instantaneous `d_t W(z)` from the right-hand side, and `<energy>_<term>` for every term (including `w_plus_transport = -vA d_z W+`), so each local budget can be checked at every z
- `fullfields/fullfield_0001.h5`, `fullfield_0002.h5`, ...: one HDF5 snapshot per output time

Scalar diagnostics are split into generic per-field columns such as
`psi_rms`, `psi_mean`, and `psi_max_abs`, plus equation-specific quantities
defined by the selected equation module.

The inhomogeneous (`inhomogeneous_rmhd_rho` / `_s`) equation sets also write
the energy in the `k_z = 0` plane: `E_kz0_ky0_<field>` (the `k_y = 0` mean
profiles `<f>(x)`), `E_kz0_kyn0_<field>` and `E_kzn0_<field>` for `z_plus`,
`z_minus`, `du_par`, `db_par` and the entropy field, plus the totals
`E_kz0_ky0 + E_kz0_kyn0 + E_kzn0 = total_energy`.
They also write the split by `k_y` alone, counting every `k_z`:
`E_ky0_<field>` and `E_kyn0_<field>`, with totals `E_ky0 + E_kyn0 = total_energy`.
Likewise by `k_x` alone: `E_kx0_<field>` and `E_kxn0_<field>`, with totals
`E_kx0 + E_kxn0 = total_energy`.
The same is written for `k_perp = 0` (`k_x = k_y = 0`, the z-only profiles):
`E_kperp0_<field>` and `E_kperpn0_<field>`, with totals `E_kperp0 + E_kperpn0 = total_energy`.
`z_plus` and `z_minus` have no energy at `k_perp = 0`.

The inhomogeneous sets also split the energy into six reservoirs, each with
its own budget (`<name>`, `<name>_rhs_<term>`, `<name>_rhs_total`):

| Column | Reservoir | Budget terms |
|---|---|---|
| `w_plus`, `w_minus` | `W± = <\|z±\|^2>/4` | `buoyancy` = `(g/2)<drho z±_x>`, `dissipation`, `forcing` |
| `w_par_u` | `<du_par^2>/2` | `drive_KB`, `exchange_lin`, `exchange_nl`, `dissipation`, `forcing` |
| `w_par_b` | `vA^2 <db_par^2>/2` (magnetic pressure) | `drive_KBKp`, `exchange_lin`, `exchange_nl`, `dissipation`, `forcing` |
| `w_p` | `w_par_b / chi` (thermal pressure) | the `w_par_b` terms times `1/chi` |
| `w_s` | `cs^2/(gamma^2(gamma-1)) <s^2>/2` (entropy) | `drive_Ks`, `dissipation`, `forcing` |

The six add up to `total_energy`. The
`exchange_*` terms move energy between `w_par_u` and `w_par_b + w_p` and cancel
in their sum; the `drive_*` and `buoyancy` terms add up to the `acr_*` channels.
The box averages lose the `vA d_z W±` transport terms, which average to zero
in a periodic box; `z_profiles.csv` keeps them. `k_prl_rms_plus` is the rms
`k_par` of `z+`, so `vA k_prl_rms_plus w_plus` is the size of that term. The
exact definitions are in `rmhdgpu/diagnostics/compressive_channels.py` and
`rmhdgpu/diagnostics/z_profiles.py`.

They also write the rms size of each term on the right-hand side, so the
nonlinearity can be measured without full-field output (`||f|| = <|f|^2>^(1/2)`,
z± terms in z units):

| Column | Meaning |
|---|---|
| `rms_nl_z_minus`, `rms_lin_z_minus` | `\|\|P[z+ . grad z-]\|\|` and `\|\|vA d_z z-\|\|` in the z- equation |
| `chi_rhs_minus` | their ratio: chi for z- being distorted by z+ (`_kzn0`: `k_z != 0` part of the nonlinear term only) |
| `..._plus` | the same for z+, which is distorted only by z- |
| `rms_buoy_z` | rms of the buoyancy term, the same in both Elsasser equations |
| `rms_nl_s`, `rms_drive_s`, `rms_prl_s` | `\|\|{phi, s}\|\|`, `\|\|K_s dy phi\|\|`, `\|\|vA d_z s\|\|` for `s = delta s/c_v` |
| `chi_s_drive`, `chi_s_prl` | `rms_nl_s` over `rms_drive_s` (a mixing-length ratio) and over `rms_prl_s` |

`P` drops the part of the advection that the pressure cancels. Ratios with a
zero denominator are NaN. They are written every `t_out_scal` and cost about
one extra RHS evaluation. Details are in `rmhdgpu/diagnostics/rhs_ratios.py`;
`python vis/plot_chi_rhs.py RUN_DIRECTORY` plots them against time.

The scalar CSV also carries saved conserved-quantity budget columns. For the
current total-energy budget these include:

- `total_energy`: the conserved quadratic energy used for the budget check
- `total_energy_rhs_dissipation`: signed contribution to `d_t E` from dissipation, so it is negative when energy is removed
- `total_energy_rhs_forcing`: signed contribution to `d_t E` from forcing, based on the actual kick-induced energy change over the preceding scalar-output interval
- `total_energy_rhs_total`: sum of the saved signed RHS terms

The sign convention is:

- `d_t E = total_energy_rhs_total`
- individual RHS terms are stored with their physical sign

If auto dissipation is enabled, the scalar CSV also includes:

- `auto_dissipation_enabled`
- `auto_dissipation_nu_perp`
- `auto_dissipation_nu_par`
- `auto_dissipation_kd`
- `auto_dissipation_ud`
- `auto_dissipation_Ed`

With spectra enabled (`[output] t_out_spec > 0`), `spectra.csv` also contains
`heating_total`: the instantaneous loss of the equation-set total energy to
dissipation, binned in perpendicular wavenumber. It uses the **active runtime
damping operators**, including current automatic coefficients or unequal
manual per-field coefficients and parallel damping. No extra input switch is
needed. The existing energy spectra and output cadence are unchanged.

For diagonal damping `d_t f_k = -D_f(k,t) f_k`, each field contributes
`2 D_f(k,t) E_f(k,t)` before binning, with the same physical energy weights,
one-sided rFFT accounting and volume normalization as the scalar budget.
The values are **shell sums**, not densities per unit wavenumber:

```text
sum(spectral heating_total bins) = scalar heating_total
```

This equality applies at matching saved **time and step**. The new scalar
`heating_total` uses the instantaneous state and operators. The existing
`total_energy_rhs_dissipation` column remains the signed **preceding-interval
mean** used for budget accounting (zero at the initial output), so its negative
need not equal an instantaneous spectrum. Heating includes both perpendicular
and parallel loss, not forcing or stratification work. The signed `a`-energy
weight for `low_beta_stratified` with `N2 < 0` is preserved: in that case
`heating_total` can be negative and is a signed quadratic-energy loss rather
than positive thermodynamic heating.

Plot the saved heating with:

```bash
python vis/plot_spectra.py outputs/spectra.csv --quantities heating_total
```

That plot has no inertial-range slope guide and uses a symmetric-log y-axis
when values are negative. Existing spectra without heating remain readable.
Exact heating generally cannot be reconstructed from old binned energy
spectra alone: damping varies inside each bin and across its parallel modes.

The full-field snapshots are self-contained. Each file stores:

- `/metadata` with grid size, box size, backend, dtypes, and `x`, `y`, `z`
- `/output/time`
- `/output/step`
- `/output/<field_name>` for each saved real-space field

## `.input` File Format

The driver accepts TOML-based `.input` files with sections such as:

```toml
title = "Small forced turbulence test"
output_dir = "outputs"

[equations]
type = "s09"
# mode defaults to "nonlinear"; set mode = "linear" for linearized runs.

[grid]
Nx = 128
Ny = 128
Nz = 128

[time]
tmax = 10.0
dt_init = 1e-3
dt_max = 1e-2
cfl_number = 0.3

[output]
t_out_scal = 0.1
t_out_spec = 0.5
t_out_full = 0.0

[backend]
backend = "cupy"
fft_workers = 8

[forcing]
use_forcing = true
forcing_mode = "elsasser"
forcing_seed = 1234
epsilon_plus = 0.8
epsilon_minus = 0.2

[forcing.field_energy_injection_rates]
upar = 0.01

[initial_condition]
type = "zero"

[dissipation.psi]
nu_perp = 5e-3
nu_par = 0.0
n_perp = 3
n_par = 3
```

Supported sections are:

- top level: `title`, `output_dir`
- `[equations]`: `type`
- `[grid]`: `Nx`, `Ny`, `Nz`, `Lx`, `Ly`, `Lz`
- `[time]`: `tmax`, `dt_init`, `dt_min`, `dt_max`, `cfl_number`, `use_variable_dt`
- `[output]`: `t_out_scal`, `t_out_spec`, `t_out_full`
- `[backend]`: `backend`, `fft_workers`, `real_dtype`, `complex_dtype`
- `[runtime]`: `runtime_check_every`, `progress_output_every`, `fail_on_nonfinite`, `dealias`, `dealias_mode`, `project_kpar0`, `project_ky0`, `project_kx0`
  - `project_kpar0 = true` zeroes every `k_z = 0` mode (the z-average of each field) at startup and after every step; `project_ky0 = true` does the same for every `k_y = 0` mode (the y-average, at all `k_z`) and `project_kx0 = true` for every `k_x = 0` mode (the x-average). Any combination can be switched on. They are control options for testing what depends on those modes, not physical requirements. For `random_spectrum` and `random_spectrum_one_wave`, these projections are applied before normalizing to `init_energy`, so the requested energy belongs to the surviving modes. The energy removed each step is saved as the `projection` budget term; startup cleanup is not booked. On the command line use `--project-kpar0`, `--project-ky0`, `--project-kx0` (or `--no-project-kx0` etc. to switch off one that the input file turns on).
- `[physics]`: `vA`, `cs2_over_vA2`, `N2`
- `[forcing]`, `[forcing.field_energy_injection_rates]`, and `[forcing.controlled_shell]`
- `[dissipation]` for optional auto-dissipation control
- `[dissipation.<field>]` for manual per-field dissipation
- `[initial_condition]`

### Forcing

Choose `type = "stochastic"` (the default) for prescribed mean injection rates,
or `type = "controlled_shell"` for target-amplitude or constant-power control
of selected Alfvénic branches. These are separate forcing modes.

#### Stochastic forcing

Stochastic forcing is additive Gaussian noise refreshed every timestep. It is built
from a real, unit-variance Gaussian field, filtered to the integer-mode shell
`n_min_force <= sqrt(nx^2 + ny^2 + nz^2) <= n_max_force`, and shaped in
Fourier amplitude as `n^(-alpha_force)`. Here `alpha_force` controls only the
shape within the forcing band; it is unrelated to the imbalance-response
exponent discussed below.

The filtered realization is **not** normalized from its measured RMS or
energy. Instead, the code computes one fixed ensemble normalization for the
chosen grid, forcing band, and energy definition. A fresh unnormalized
realization is multiplied by `sqrt(dt)` on every step. Individual energy
increments therefore fluctuate naturally, while the configured `epsilon`
values set their ensemble means.

For `forcing_mode = "field"`, each entry in
`[forcing.field_energy_injection_rates]` applies to one evolved field. If
`xi_i` is the filtered Gaussian for field `i` and

```text
C_i = ensemble mean of total_energy(state with only q_i = xi_i),
```

then the kick is

```text
delta q_i = sqrt(epsilon_i * dt / C_i) * xi_i.
```

Thus `mean[total_energy(delta q_i)] = epsilon_i * dt`. The normalization uses
the selected equation module's `total_energy`, so the same input convention
works for potentials, vorticity, and weighted compressive fields such as
`upar`, `dbpar`, and `s`. Independently forced fields have independent random
realizations.

For `forcing_mode = "elsasser"`, the code independently forces

```text
zeta_plus  = phi - psi
zeta_minus = phi + psi
E_plus/minus = 0.5 * mean(|grad_perp zeta_plus/minus|^2).
```

`epsilon_plus` and `epsilon_minus` satisfy
`mean[E_plus/minus(delta zeta_plus/minus)] = epsilon_plus/minus * dt`. The
kicks are transformed back to `psi` and either `phi` or
`omega = lap_perp(phi)`, so this mode can be used by any equation set with
that Alfvénic storage convention. In the diagnostics used here,
`E_A = 0.5 * (E_plus + E_minus)`, so the mean injection into `E_A` is
`0.5 * (epsilon_plus + epsilon_minus)`.

Balanced forcing is selected with `epsilon_plus = epsilon_minus`. For an
injection imbalance `R_epsilon = epsilon_plus / epsilon_minus`, a useful 32^3
starting point that gives `u_perp,rms` of order one is:

```toml
[forcing]
use_forcing = true
forcing_mode = "elsasser"
n_min_force = 1.0
n_max_force = 3.0
alpha_force = 0.0
epsilon_plus = 0.35
epsilon_minus = 0.35
forcing_seed = 1234

[dissipation]
mode = "auto"
n_perp = 3
n_par = 1
nu_par = 0.0
kd_fraction = 0.6
update_every = 10
smooth_factor = 0.4
```

In the 32^3 sanity run, this balanced choice gave approximately
`u_perp,rms = 0.94` at `t = 32`. These values are practical starting points,
not resolution-independent calibrations. To increase imbalance while keeping
the overall fluctuation amplitude roughly comparable, the current sanity scan
uses

```text
epsilon_sum   = 0.7 * R_epsilon^(-2/3)
epsilon_plus  = epsilon_sum * R_epsilon / (1 + R_epsilon)
epsilon_minus = epsilon_sum / (1 + R_epsilon).
```

Previous work suggests, and the small 32^3 scan is consistent with,
`E_plus / E_minus ~ R_epsilon^2`. The measured imbalanced-only exponent was
about `2.04` for `R_epsilon = 2, 4, 8`. Strongly imbalanced cases equilibrate
more slowly, so production measurements should use longer runs, adequate
resolution, and preferably multiple seeds. Reproduce or modify this check with:

```bash
python -m rmhdgpu.examples.sanity_imbalanced_forcing
```

`[forcing.force_amplitudes]` and the removed `--force-sigma` option are rejected.
Specify `[forcing.field_energy_injection_rates]` or the Elsasser `epsilon_plus`
and `epsilon_minus` settings explicitly. Old amplitude values are not silently
reinterpreted as powers; historical stochastic runs require their pinned source.

#### Controlled shell forcing

Controlled forcing acts on a branch in a perpendicular Fourier band at selected
nonzero parallel harmonics (one by default). It supports the `alfvenic`, `s09`,
`low_beta_stratified`, `inhomogeneous_rmhd_rho`, and `inhomogeneous_rmhd_s`
equations. With nonzero background gradients in the inhomogeneous sets, z± are
not linear eigenmodes, so energy put into one branch also leaks linearly into
the other branch and the compressive fields. A plus-only control changes `phi - psi` while
preserving `phi + psi` to roundoff, including an already nonzero minus branch.

For example, control the physical plus RMS towards 0.2:

```toml
[forcing]
type = "controlled_shell"
use_forcing = true
forcing_seed = 53

[forcing.controlled_shell]
k_sigma_min = 2.0
k_sigma_max = 3.0
kz_index = 1
branches = ["plus"]

[forcing.controlled_shell.plus]
control = "target"
target_basis = "elsasser"
target_quantity = "rms"
target_scope = "perpendicular_shell"
target_value = 0.2
tau_F = 1.0
```

The target is a relaxation reference, not an exact amplitude constraint.
`perpendicular_shell` measures the band across all retained parallel modes;
only the selected parallel harmonics receive forcing. Use `branch_total`,
`branch_nonzero_kz`, or `shell` for the other measurement scopes.

Controlled branch energy is `mean(|z±|²)/4`, half the existing stochastic
Elsasser-energy convention. Controlled constant-power values therefore need
that factor of two when compared with stochastic `epsilon_plus/minus`.

Runnable examples:

```bash
python -m rmhdgpu.run examples/controlled_target_s09.input
python -m rmhdgpu.run examples/controlled_power_alfvenic.input
python -m rmhdgpu.run examples/controlled_target_nokia_rho.input
```

To drive modes with a fixed template, set `phase_model` in the existing
`[forcing.controlled_shell]` table. Both target and constant-power control
support this model. The defaults remain `phase_model = "none"`, one actuator
at `kz_index = 1` and no per-plane reporting.

```toml
[forcing.controlled_shell]
# Retain the existing shell bounds, branches and branch target tables.
phase_model = "template_increment_phase"
kz_indices = [1, 2, 3, 4, 5]  # Optional; omitting it uses [kz_index].
report_parallel_planes = true  # Optional diagnostic output; default false.
```

The three additive phase models differ in how they supply positive work.

- `template_increment_phase` gives every driven mode the same energy in the
  raw direction, with fresh independent full-circle phases. This lets depleted
  modes refill even if their current amplitudes vanish. The controller projects
  out the real energy overlap with the branch field once across all selected
  planes. One nonnegative amplitude then supplies the requested work. The
  projection and update can give different work to each mode.
- `orthogonal_template_phase` also builds increments from the equal-energy
  shell template (`|T_k| exp(i theta_k)`) and projects out the real
  energy-inner-product component along the current shell field
  (`Re<a, u_orth> = 0`). With several parallel harmonics, each plane is
  projected separately and rescaled to an equal share of the shell energy.
  It shares the RNG streams of `random_increment_phase`.
- `random_increment_phase` scales the raw direction by each mode's current
  amplitude, with equal direction energy across planes for multiple harmonics.
  One signed amplitude accounts for the cross term with the existing field.
  An empty mode in a populated plane stays empty under this kick.

The two template models avoid the multiplicative amplitude scaling that lets
`random_increment_phase` condense energy into a single mode of the forced
shell. Use `python vis/plot_forcing_modes.py RUN_DIRECTORY` to inspect
`modal_max_mean` and the winning mode `(modal_max_nx, modal_max_ny,
modal_max_nz)` over time.

All additive models require positive total actuator energy after startup.
Negative gains apply real damping and zero gain leaves the fields unchanged.
`phase_angle_max` only controls `fixed_gain_angle`. The random angles describe
the raw direction. Energy control correlates the applied increments.

Under `[forcing.controlled_shell.<branch>]` (when `control = "target"`),
`damping_scope` controls which modes are damped on overshoot (`g < 0`) events:
`"shell"` (default, only the forced ring), `"low_k"` (all modes with
`0 < k_sigma <= k_sigma_max` across `k_z`, leaving the high-`k` inertial range
untouched — useful for unstably stratified `K_rho0 < 0` runs where convection
grows energy at `k_perp = 1`), or `"branch"` (uniform multiplicative damping
across all modes of the controlled branch). Positive kicks always act on the
forced shell only.

The seed determines independent startup and phase streams.
`template_increment_phase` uses its own phase streams. Each forcing event draws one angle per mode,
including damping and zero-gain events. Pending intervals consume no draws.
The event CSV records draw hashes, phase statistics and actual linear and
quadratic work. For template increments, `phase_overlap` measures the residual
after projection. Its sign never selects the kick. Use `forcing_history` and
`restore_forcing_history` with the same fields and configuration to reproduce
the RNG state, phase history and pending interval.

`kz_indices` must be sorted, unique positive integers below the Nyquist plane and
inside the dealias mask. They share **one branch target or power**. Startup
template energy is divided equally across planes. Individual planes can lose
energy during a positive branch kick.
Perpendicular-shell feedback still counts every transverse mode and retained
parallel plane only once. Positive rFFT harmonics include their negative
conjugates through the usual factor of two.

`kz_index` remains the reference for the controller's default timescale/rate
settings. For example, `kz_index = 1, kz_indices = [5]` forces only harmonic 5
without changing those reference defaults. `report_parallel_planes` adds
zero-plane and actuator-plane energies and, for both additive models, per-plane
work. For template increments the reported direction norms include the
projection. Turning on reporting leaves feedback and actuation unchanged.

### Dissipation

For the low-beta stratified system, `N2` may be positive or negative. With the
sign convention used here, `N2 > 0` allows unstable/decaying linear branches,
while `N2 < 0` gives oscillatory stable branches. `N2 = 0` is still rejected.

Manual dissipation remains the default. In that mode, set per-field blocks such
as `[dissipation.psi]` and `[dissipation.omega]` exactly as before. The valid
field names come from `[equations].type`; for example `low_beta_stratified`
accepts `[dissipation.psi]`, `[dissipation.omega]`, and `[dissipation.a]`.

Auto dissipation is useful when you want one common hyperdissipation
coefficient chosen automatically from the fluctuation amplitude near a target
dissipation scale. In auto mode, the solver ignores per-field coefficients and
applies one common `(nu_perp, nu_par, n_perp, n_par)` choice to all evolved
fields.

Practical auto-dissipation example:

```toml
[dissipation]
mode = "auto"
n_perp = 3
n_par = 1
nu_par = 0.0
kd_fraction = 0.6
shell_half_width = 0.5
update_every = 10
smooth_factor = 0.2
nu_min = 1e-12
nu_max = 1e-2
max_update_factor = 2.0
```

Meaning of the main settings:

- `mode = "auto"`: enable one common adaptive perpendicular coefficient for all fields
- `kd_fraction`: choose `k_d` as this fraction of the maximum retained perpendicular wavenumber
- `update_every`: recompute the coefficient every this many timesteps, not every step
- `smooth_factor`: log-space smoothing strength; larger values react faster
- `nu_par`: fixed common parallel coefficient used in auto mode
- `n_perp`, `n_par`: common perpendicular and parallel hyper-orders used for every field
- `shell_energy`: what the controller measures in the `k_d` shell. `"total"` (the default) is the full `total_energy`, every field included; `"alfvenic"` counts only `u_perp + b_perp`. Use `"alfvenic"` when a field is a passive scalar, e.g. `drho` with `g = 0`: its size is set by the arbitrary `K_rho0`, so under `"total"` it would change how hard the flow is damped. The chosen coefficient is still applied to every field

### Initial Conditions

Currently supported initial conditions are:

- `initial_condition.type` selects a registered builder in `rmhdgpu.initconds`
- put initializer-specific options under `[initial_condition.parameters]` (flat keys under `[initial_condition]` still work for compatibility)
- `type = "alfven_mode"` with `k_indices = [kx, ky, kz]`, `amplitude`, and `branch = "z_plus"` (the default) or `"z_minus"`; `amplitude` rescales the mode so `total_energy ~ amplitude^2`. The branch names the Elsasser wave, `z± = δu⊥ ∓ δB⊥/√(4πρ)`: `z_plus` sets `phi = -psi` and travels along `+B0`, `z_minus` sets `phi = +psi`. The old names `"plus"`/`"minus"` meant the opposite waves and are now rejected
- `type = "zero"`
- `type = "aw_packet"`, a pure z- packet (`psi = phi`)
- `type = "random_spectrum_one_wave"` with `n_min_perp`, `n_max_perp`, `n_min_prl`, `n_max_prl`, `alpha`, `alpha_prl`, `init_energy`, `seed`, and `exclude_kpar0`; a band-limited random pure z+ state (`phi = -psi`) with the compressive fields zero, rescaled so `total_energy` matches `init_energy`
- `type = "random_spectrum"` with `n_min`, `n_max`, `alpha`, `init_energy`, and `seed`; it fills every evolved field with an independent band-limited random spectrum, then rescales the full state so the equation-module `total_energy` matches `init_energy`
- `type = "single_fourier_mode"` with `k_indices = [kx, ky, kz]`, `amplitude`, and `seed`; it puts independent random coefficients into the same Fourier mode for every evolved field
- `type = "low_beta_stratified_mode"` for the low-beta stratified linear eigensystem; for `N2 > 0`, `amplitude` rescales the mode so `total_energy ~ amplitude^2`

### Matching random initial fields across GPUs

Both `random_spectrum` and `random_spectrum_one_wave` accept
`initialization_backend = "numpy"` under `[initial_condition.parameters]`:

```toml
[initial_condition]
type = "random_spectrum_one_wave"

[initial_condition.parameters]
seed = 1234
initialization_backend = "numpy"
init_energy = 0.64
```

Add the option to your existing parameters, preserving your spectral bands and
other settings. This builds the complete initial state on the CPU (random draws,
FFTs, filtering, wave relations, and energy normalization), then copies the
Fourier coefficients to the chosen evolution backend. Thus H100, A100, and L40
receive identical initializer coefficients with the same seed, grid, mask,
precision, physical parameters, code, and NumPy environment. It also works with
the NumPy and SciPy CPU evolution backends. The default `"native"` preserves the
previous backend-local initialization. The option is recorded in resolved config.

This costs CPU initialization time and host memory for a full initial state and
scratch arrays, once at startup. It does not change subsequent forcing, startup
forcing adjustments, or time integration, which can still differ through GPU
roundoff and nonlinear amplification. It does not promise identical results
across NumPy versions or different CPU numerical environments; for archival
reproducibility, preserve the initial arrays and software environment as well.

Adding a new initial condition means adding and registering a builder in
`rmhdgpu.initconds`. For equation-specific eigenmodes, keep the reusable
eigenvector construction in a small module such as
`rmhdgpu/initconds/eigenmodes_<equation>.py`, and keep `builtin.py` as the
thin registry layer for input-file selectable names.

Small low-beta stratified example:

```toml
[equations]
type = "low_beta_stratified"

[physics]
vA = 1.0
N2 = 0.25

[initial_condition]
type = "low_beta_stratified_mode"

[initial_condition.parameters]
k_indices = [0, 1, 0]
mode = "unstable_growing"
amplitude = 0.02

[dissipation.a]
nu_perp = 1e-4
nu_par = 0.0
n_perp = 2
n_par = 1
```

For this equation set, scalar diagnostics include `total_energy_rhs_stratification` in addition to the usual dissipation, forcing, and total RHS budget columns.

## Example Inputs

The repository root includes ready-to-run example inputs:

- [`examples/aw_packet.input`](examples/aw_packet.input)
- [`examples/decay_spectra.input`](examples/decay_spectra.input)
- [`examples/decay_spectra_auto.input`](examples/decay_spectra_auto.input)
- [`examples/forced_turbulence.input`](examples/forced_turbulence.input)
- [`examples/forced_turb_auto.input`](examples/forced_turb_auto.input)
- [`examples/controlled_power_alfvenic.input`](examples/controlled_power_alfvenic.input)
- [`examples/single_wave.input`](examples/single_wave.input)
- [`examples/low_beta_stratified.input`](examples/low_beta_stratified.input)
- [`examples/low_beta_stratified_linear.input`](examples/low_beta_stratified_linear.input)
- [`examples/nokia_rho_with_forcing.input`](examples/nokia_rho_with_forcing.input) and [`examples/Kp0.input`](examples/Kp0.input) (inhomogeneous `rho` set)

For example:

```bash
python -m rmhdgpu.run examples/decay_spectra.input
python -m rmhdgpu.run examples/decay_spectra_auto.input --backend cupy
python -m rmhdgpu.run examples/low_beta_stratified.input
```

Run outputs (`outputs*/` directories, CSVs, PNGs, HDF5 snapshots, `input_copy.input`,
`resolved_config.toml`) are ignored by git, so case directories under `examples/` can
hold real runs without cluttering the repository.

## Plotting Saved Output

The post-processing scripts live under [`vis/`](vis). They only read saved outputs, and they
all work the same way:

```bash
python vis/plot_scalars.py RUN_DIRECTORY                 # saves RUN_DIRECTORY/scalars.png
python vis/plot_budget.py RUN_DIRECTORY --show           # also opens the figure
python vis/plot_energy_terms.py RUN_DIRECTORY --tmin 200 --output figs/terms.png
```

- the run directory (the folder holding `scalar_diagnostics.csv`) is the first argument; any file
  inside it, such as `scalar_diagnostics.csv` or `spectra.csv`, also works
- the figure is saved into the run directory as `<script name without plot_>.png`; `--output`
  puts it elsewhere, and any summary CSV the script writes goes next to the figure. A few names
  also carry an option: `<quantity>_budget.png`, `<axis>0_energy.png`,
  `spectrum_2d_<quantity>.png`, `slaved_gradient_scan_<field>.png`. Scripts that make one figure
  per quantity or snapshot save them in a folder (given in the table) and take `--output-dir`
- scripts that compare several runs save into the folder holding the runs
- `--show` also displays the figure, so the scripts work from Spyder (`main([...])`) as well
- `--thesis` makes a figure for LaTeX: larger fonts, no figure title (it is printed instead, for the
  caption), no run names on the points, and a vector `.pdf` next to the `.png`. `--no-title` drops only
  the title, and `--thesis --title` keeps it. `plot_flux_closure.py` and `plot_net_heating.py` also take
  `--no-point-labels` on its own
- `--tmin` / `--tmax` choose the averaging window where a script averages over time (default: the
  last 40% of the run). `plot_spectrum_2d.py` averages all saved times by default, and
  `plot_spectra_states.py` all times after the initial condition. In `plot_energy_budgets.py`,
  `plot_local_budget_signs.py` and `plot_forcing_modes.py` they choose the times or events used
  (default: all)
- error bars come from the means of `--blocks` blocks of the window (default 5); `--average N`
  merges every N output intervals of a time series, and the last point may cover fewer
- every quantity has one colour and one label in every plot (z+ red, z- cyan, `du_par` green,
  `db_par` orange, `drho` blue, total black); they are defined once in
  [`vis/_matplotlib.py`](vis/_matplotlib.py)
- each script's docstring (`--help`) explains what it plots and how to read it

| Script | What it shows | Reads |
| --- | --- | --- |
| **Any equation set** | | |
| `plot_scalars.py` | energy-like scalars against time (`--columns`, `--log`) | `scalar_diagnostics.csv` |
| `plot_budget.py` | `Q(t)`, measured `d_t Q` and every saved `Q_rhs_*` term, with the residual (`--quantity`, default `total_energy`) | `scalar_diagnostics.csv` |
| `plot_stationarity.py` | whether a window is statistically steady: half-window means against their error, and the window-averaged budget | `scalar_diagnostics.csv` |
| `plot_spectra.py` | one log-log `E(k_perp)` figure per quantity, coloured by time, into `spectra_plots/`; `--fit-range KMIN KMAX` measures the slope of the time-averaged spectrum; `--quantities drho z_plus --side-by-side` puts them in one figure; `--no-guide` drops the `k^(-5/3)` line; several runs are compared side by side, into `spectra_plots_compare/` | `spectra.csv` |
| `plot_spectra_prl.py` | the same for `E(k_par)`, with a slope fit, into `spectra_prl_plots/` (several runs: `spectra_prl_plots_compare/`) | `spectra_prl.csv` |
| `plot_dissipation_split.py` | total dissipation split into its `nu_perp k_perp^(2n)` and `nu_par k_par^(2n)` parts against time, the k_par share, and both dissipation spectra; `--nu-par X` estimates the k_par part another coefficient would give | `scalar_diagnostics.csv`, `spectra.csv`, `spectra_prl.csv`, `resolved_config.toml` |
| `plot_spectra_states.py` | `E(k_perp)` split into large- and small-amplitude snapshots (above/below the median total energy), with each state's average, into `spectra_states_plots/` | `spectra.csv` |
| `plot_spectrum_2d.py` | `E(k_perp, k_par)` and the fraction of each `k_perp` shell's energy at each `k_par`, averaged over a window, with the rms `k_par(k_perp)` and a critical-balance guide | `spectra_2d.csv` |
| `plot_fullfield.py` | 2D slices of one field from each snapshot, into `fullfield_<field>_<dir>/` | `fullfields/*.h5` |
| `movie_fullfield.py` | the same slices as an mp4 (gif without ffmpeg) | `fullfields/*.h5` |
| `plot_forcing_modes.py` | controlled-shell forcing: share of the forced energy in the largest mode, `k_f`, and which mode is largest (`--branch`, `--map-scope`) | `forcing_events.csv` (or `scalar_diagnostics.csv`), `forcing_modes.csv` |
| **Inhomogeneous runs: energy and budgets** | | |
| `plot_energy_reservoirs.py` | the six reservoirs `W+`, `W-`, `W_par^u`, `W_par^B`, `W^p`, `W_s` and their shares | `scalar_diagnostics.csv` |
| `plot_energy_budgets.py` | each reservoir's budget term by term against time, with the residual (`--average`, `--hide`, `--separate`) | `scalar_diagnostics.csv` |
| `plot_energy_terms.py` | window-averaged size of each budget term, as bars with block errors | `scalar_diagnostics.csv` |
| `plot_energy_flux.py` | the nonlinear flux `Pi(K)/eps`, to test for a cascade | `energy_flux.csv` |
| `plot_dcf_ccr_acr.py` | the DCF, CCR and ACR heating channels against time (`--average`) | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_net_heating.py` | true net heating `Q_net = Q_CCR + Q_DCF + Q_ACR` against `D_tot - Y_th` (time series, multi-run rates, and channel shares; `--panels`) | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_dcf_acr_balance.py` | whether `Q_DCF` and `Q_ACR` cancel at every moment of one run: `Q_DCF` and `-Q_ACR` against time, their residual, and one against the other with `y = x` (`--average`) | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_heating_cancellation.py` | how far `Q_DCF` and `Q_ACR` cancel across a scan (`--x`, default `K_rho0`): the three rates, the residual next to `Q_CCR`, and the normalised residual (`--min-fraction` flags runs where both are too small); `--relative-residual` adds the residual over `Q_CCR` | several runs |
| `plot_buoyancy_reversal.py` | where the buoyancy power on `z+` changes sign with `K_rho0`: 2-4 runs side by side (buoyancy, dissipation and forcing against time, common scales), or a scan against the predicted neutral gradient `g/(vA^2 + cs^2)` (`--figure time`/`scan`) | several runs |
| `plot_forcing_reversal.py` | where the forcing power on `z+` changes sign with `K_rho0` or `N^2` (`--x`): buoyancy, forcing, dissipation and their sum, with the regime of each run (buoyancy removes / both supply / forcing extracts) | several runs |
| `plot_heating_closure.py` | measured against estimated `Q_DCF`, `Q_CCR` and `Q_ACR` with `y = x` and a power-law fit for each sign | several runs |
| `plot_heating_prediction.py --channel CCR\|DCF\|ACR` | one heating channel against three predictions, each replacing one more measured quantity (`z-`, the fluxes, the compressive amplitudes) by its closure estimate | several runs |
| `plot_energy_ordering.py` | whether `W+` dominates: `W_s`, `W-` and `W_par^+ + W_par^-` over `W+` against `K_rho0` (the two slow modes are not saved separately) | several runs |
| `plot_closure_breakdown.py` | measured / estimated `drho`, `z-` and `Q_DCF` against `W_s/W+`, without the runs whose estimate is near zero (`--min-drive`) | several runs |
| `plot_z_profiles.py` | `(t, z)` maps of the perpendicular averages | `z_profiles.csv` |
| `plot_z_rms_terms.py` | size (rms over `z`) of each term of the local-in-z budgets | `z_profiles.csv` |
| `plot_local_budget_signs.py` | gain and loss of each local budget term, one figure per energy (`--energy`) in `local_budget_signs/`, with `N^2` in the title | `z_profiles.csv` |
| **Inhomogeneous runs: where the energy sits in k** | | |
| `plot_kpar0_energy.py` | energy share in waves, 2D structures and mean profiles at `k_par = 0` | `scalar_diagnostics.csv` (or snapshots) |
| `plot_k0_energy.py --axis kx\|ky\|kperp` | energy at `kx = 0`, `ky = 0` or `k_perp = 0` against the rest | `scalar_diagnostics.csv` (or snapshots) |
| `plot_kpar0_maps.py` | `drho` energy in the `(kx, ky)` plane at one snapshot (`--index`) | `fullfields/*.h5` |
| **Inhomogeneous runs: turbulence and closures** | | |
| `plot_chi_a.py` | `chi_A` and its factors against time, for one or more runs | `scalar_diagnostics.csv` |
| `plot_chi_rhs.py` | nonlinear-to-linear RHS ratios of each Elsasser branch and of the entropy, with `chi_RMS/chi_A` per branch | `scalar_diagnostics.csv` |
| `plot_slaved_projection.py` | measured compressive amplitudes and `z-/z+` against their slaving estimates (Eqs. 47, 73); choose panels with `--panels`, give several runs to compare them side by side | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_zplus_heating.py` | DCF and CCR loss of `z+` against their closure estimates (Eqs. 69, 75) | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_buoyancy_mechanism.py` | sketch and measured rates of the buoyancy mechanism | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_flux_time.py` | the fluxes `V_rho_x` and `V_psi_x` against time with their closure estimates (Eqs. 80, 85), and `V_psi_x` split into its `db_par` and `du_par` parts, for one run (`--average`) | `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_flux_spectra.py` | which `k_perp` carry `V_rho_x` and the two parts of `V_psi_x`: time-averaged flux per shell and its running total, against both `1/l_perp` definitions | `spectra.csv`, `scalar_diagnostics.csv`, `input_copy.input` |
| `plot_flux_closure.py` | window-averaged flux closures and density lifetime (`T_rho`) against `chi_A` or another `--x`, one point per run (`--panels`); `V_psi_normalized` puts `V_psi` in the form of the `V_rho` panel (estimate 1/2); `V_rho_over_eta` and `V_psi_over_eta` do not divide by the drive, so they show flux reversals | several runs |
| `plot_flux_decomposition.py` | the `db_par` and `du_par` parts of `V_psi_x` and their sum against their estimates across a scan (`--x`), on a common axis | several runs |
| `plot_equilibrium_comparison.py` | pressure-supported, magnetically supported and mixed equilibria (marker, from `f_B = vA^2 K_b0/g`) on the same axes: amplitudes, transport, heating and cancellation (`--panels`, `--x`) | several runs |
| `plot_closure_summary.py` | heatmap of measured / estimated for every closure estimate, one column per run: red underpredicted, blue overpredicted, hatched wrong sign, grey no usable estimate | several runs |
| `plot_slaved_gradient_scan.py` | saturated rms against background drive across a scan, one figure per field (`--fields`) | several runs |

[`vis/run_quantities.py`](vis/run_quantities.py) is not a plot: it is the one place the
inhomogeneous plots get their measured quantities and closure estimates (Squire et al.,
arXiv:2607.08036) from. In Spyder:

```python
from vis.run_quantities import load_run
run = load_run("RUN_DIRECTORY")
run.q_dcf, run.q_dcf_predicted
```

The multi-run plots `plot_flux_closure.py`, `plot_heating_cancellation.py`, `plot_flux_decomposition.py`,
`plot_equilibrium_comparison.py` and `plot_closure_summary.py` share one set of `--x` axes: `chi_A`, `K_rho0`,
`K_b0`, `K_p0`, `F_rho`, `F_psi`, `f_B`, `N2`, `Ws_over_Wplus` and `zminus_over_zplus`.

`plot_flux_time.py`, `plot_zplus_heating.py` and the multi-run flux and closure plots take
`--eta-turb isotropic` to use the paper's `eta_turb = z+ l_perp/4` in the flux and DCF
estimates. The default, `--eta-turb measured`, is `l_perp z+_x^2/(2 z+)` with the
measured `z+_x`; the two agree when `z+` is isotropic. From Python:
`load_run(..., eta_mode="isotropic")`.

Example budget check:

```bash
python -m rmhdgpu.run examples/decay_spectra.input --tmax 0.2
python vis/plot_budget.py examples/outputs
```

## Tests and Profiling

CPU-focused tests live under [`rmhdgpu/tests`](rmhdgpu/tests). GPU-focused tests skip cleanly when CuPy or a usable CUDA device is unavailable.

Typical commands:

```bash
python -m pytest
python -m pytest rmhdgpu/tests/test_cupy_backend.py rmhdgpu/tests/test_gpu_consistency.py rmhdgpu/tests/test_gpu_runtime_checks.py rmhdgpu/tests/test_gpu_benchmarks.py
```

Profiling utilities live under [`rmhdgpu/profiling`](rmhdgpu/profiling):

- [`benchmark_backends.py`](rmhdgpu/profiling/benchmark_backends.py)
- [`profile_timestep.py`](rmhdgpu/profiling/profile_timestep.py)
- [`gpu_sanity.py`](rmhdgpu/profiling/gpu_sanity.py)

Typical commands:

```bash
python -m rmhdgpu.profiling.benchmark_backends --backend numpy --backend scipy_cpu --backend cupy --nx 64 --nx 96 --steps 10
python -m rmhdgpu.profiling.profile_timestep --backend cupy --nx 64 --repeats 2
python -m rmhdgpu.profiling.gpu_sanity --nx 32 --steps 6
```

The `sanity_*` scripts under [`rmhdgpu/examples`](rmhdgpu/examples) are kept only as lightweight developer checks. They are not the recommended workflow for normal runs.

## Running on Aoraki GPUs

For this project, the most reliable setup on Aoraki is a user-local Conda environment. This avoids relying on the cluster system Python and makes the setup reproducible for students.

Important:

Do not use `module load python` for this project.

That can override the Conda environment and leave you running `/opt/spack/.../python` even after activation.

### Create the environment

Any Python 3.10+ Conda environment is fine. The example below uses Python 3.10,
which is the minimum supported version.

It's best to setup the environment from a compute node on Aoraki.

```bash
srun --partition=aoraki_gpu_H100 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash
mkdir -p ~/conda-envs
conda create -y -p ~/conda-envs/curmpy python=3.10
conda activate ~/conda-envs/curmpy
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib pytest h5py cupy imageio-ffmpeg
cd ~/path/to/rmhd-gpu
python -m pip install -e .
```

Check that the environment is really active:

```bash
which python
python -V
python -c "import sys; print(sys.executable)"
python -c "import numpy, scipy, matplotlib, h5py, cupy; print('Environment OK')"
```

The Python path should point to something like:

```text
/home/<username>/conda-envs/curmpy/bin/python
```

not `/opt/spack/...`.

### Optional activation helper

```bash
mkdir -p ~/bin
cat > ~/bin/activate-curmpy <<'EOF'
#!/usr/bin/env bash
source ~/.bashrc
export PYTHONNOUSERSITE=1
conda activate ~/conda-envs/curmpy
EOF
chmod +x ~/bin/activate-curmpy
```

Optional alias in `~/.bashrc`:

```bash
alias activate-curmpy="source ~/bin/activate-curmpy"
```

### Interactive workflow

Load an explicit CUDA 12.x module rather than the cluster default if the
default is newer than the installed NVIDIA driver supports. On the current
Aoraki H100 nodes checked for this repository, the default `cuda` module points
to CUDA 13.1 while the driver reports CUDA 12.5 support, so use an available
CUDA 12.x module such as `cuda/12.5.1-b6iqzzi`. Use `module avail cuda` and
`nvidia-smi` to check the current names and driver support.

```bash
srun --partition=aoraki_gpu_H100 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash
module purge
module load cuda/12.5.1-b6iqzzi
activate-curmpy
cd ~/cases/my_forced_case
python -m pytest ~/path/to/rmhd-gpu/rmhdgpu/tests/test_cupy_backend.py ~/path/to/rmhd-gpu/rmhdgpu/tests/test_gpu_consistency.py
python -m rmhdgpu.run input.input --backend cupy --tmax 1.0
```

If your account uses a different GPU partition, replace `aoraki_gpu_H100` with the appropriate one.

### Batch / Slurm jobs

Minimal job script:

```bash
#!/bin/bash
#SBATCH --job-name=rmhdgpu
#SBATCH --partition=aoraki_gpu_H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

module purge
module load cuda/12.5.1-b6iqzzi
source ~/.bashrc
export PYTHONNOUSERSITE=1
conda activate ~/conda-envs/curmpy

cd ~/cases/my_forced_case
python -m rmhdgpu.run input.input --backend cupy
```

Make sure you're loading the correct version of cuda, if the default does not work.
Submit with:

```bash
sbatch run_rmhdgpu.slurm
```

### Quick diagnostics

If something seems wrong:

```bash
module list
nvidia-smi
which python
python -V
python -c "import sys; print(sys.executable)"
python -c "import numpy, cupy; print(numpy.__version__, cupy.__version__)"
python -c "import cupy; cupy.show_config()"
```

If `which python` points to `/opt/spack/...`, the wrong Python is active.

### Codex on Aoraki

Codex CLI can be run from an interactive Aoraki session like any other terminal tool. Run it only after the environment is activated so imports, CuPy detection, and tests match the actual cluster environment.

Start any AI coding agent inside a Slurm allocation (`srun --pty` or VS Code Remote), not on the login node, and stay with it while it works. See the [Otago guidance on AI coding agents](https://researchcomputing.otago.ac.nz/general/guidelines/ai_agents/) and the agent rules in `AGENTS.md`.
