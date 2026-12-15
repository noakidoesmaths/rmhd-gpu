"""Projected increments on the public Alfvénic fields and a shell with prescribed losses."""
import hashlib
import math

import numpy as np
import pytest

from rmhdgpu import forcing_control as core
from rmhdgpu.tests.controlled_forcing_helpers import configuration, context

TEMPLATE_MODEL = "template_increment_phase"
RANDOM_MODEL = "random_increment_phase"


@pytest.mark.parametrize("planes", [None, [1, 3, 5]])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_projection_refill_and_work(planes, precision, production_backend):
    cfg = configuration(model=TEMPLATE_MODEL, planes=planes, report=True,
                        backend=production_backend, precision=precision, both=False)
    state, c = context(cfg)
    host = state.backend.to_numpy
    indices = host(c.indices)
    # Empty one mode or one whole plane. Vary the populated modes so that
    # an unweighted projection or separate projections per plane would fail.
    empty = c.perpendicular_mode_count if planes else 1
    factors = np.linspace(0., 1.5, c.mode_count, dtype=precision)
    factors[:empty] = 0.
    for name in ("omega", "psi"):
        state[name].reshape(-1)[c.indices] *= state.backend.asarray(factors)

    # Reconstruct W+ from evolved coefficients and count both rFFT partners.
    grid = state.grid
    k2 = np.broadcast_to(host(grid.kperp2), grid.fourier_shape).ravel()[indices].astype(float)
    weights = 2 / (4 * k2 * (grid.Nx * grid.Ny * grid.Nz)**2)

    def plus():
        omega = host(state["omega"]).ravel()[indices].astype(complex)
        psi = host(state["psi"]).ravel()[indices].astype(complex)
        return omega + k2 * psi

    old = plus()
    event, = core.advance(c, state, .01, .01)
    new = plus()
    assert event["log_gain"] > 0
    assert np.all(old[:empty] == 0) and np.all(new[:empty] != 0)
    assert event["phase_valid_modes"] == c.mode_count - empty

    # Independently draw the plus stream and compute the real projection in FP64.
    rng = np.random.default_rng(np.random.SeedSequence(cfg.forcing_seed).spawn(6)[4])
    theta = rng.uniform(-np.pi, np.pi, c.mode_count)
    assert event["phase_raw_sha256"] == hashlib.sha256(theta.tobytes()).hexdigest()
    startup = c.native["plus"]["startup_f"]
    raw = math.sqrt(startup) * host(c.templates["plus"]).astype(complex) * np.exp(1j * theta)
    pre = np.dot(weights, abs(old)**2)
    direction = raw - old * (np.vdot(weights * old, raw).real / pre)
    work = pre * math.expm1(2 * event["log_gain"])
    norm = np.dot(weights, abs(direction)**2)
    expected = old + math.sqrt(work / norm) * direction
    eps = np.finfo(precision).eps
    np.testing.assert_allclose(new, expected, atol=32 * eps * max(abs(expected)), rtol=0)
    assert event["phase_signed_amplitude"] > 0
    assert abs(event["phase_overlap"]) < 16 * eps * math.sqrt(startup / pre)
    actual = np.dot(weights, abs(new)**2 - abs(old)**2)
    assert abs(work - actual) < 32 * eps * pre
    assert abs(event["phase_linear_work_f"]) < 32 * eps * pre
    for key in ("work_f", "work_f_formula", "phase_actual_work_f", "phase_quadratic_work_f", "plane_work_sum_f"):
        assert abs(event[key] - actual) < 32 * eps * pre

    harmonics = np.unravel_index(indices, grid.fourier_shape)[2]
    for nz in c.kz_indices:
        rows = harmonics == nz
        w = weights[rows]
        # Equal raw template energy, but a shared projection and work solve.
        raw_power = np.dot(w, abs(raw[rows])**2)
        assert raw_power == pytest.approx(startup / len(c.kz_indices), rel=8 * eps, abs=0.)
        norm2 = np.dot(w, abs(direction[rows])**2)
        delta = np.dot(w, abs(new[rows])**2 - abs(old[rows])**2)
        assert abs(event[f"nz{nz}_direction_norm2_f"] - norm2) < 32 * eps * startup
        assert abs(event[f"nz{nz}_work_f"] - delta) < 32 * eps * pre


@pytest.mark.parametrize("value", [0., np.nan])
def test_invalid_projected_norm_leaves_fields_unchanged(value):
    state, c = context(configuration(model=TEMPLATE_MODEL, both=False))
    before = {name: state[name].tobytes() for name in state.field_names}
    c.templates["plus"][:] = value
    with pytest.raises(ValueError, match="Projected template direction"):
        core.advance(c, state, .01, .01)
    for name in state.field_names:
        assert state[name].tobytes() == before[name]


def test_amplitude_overflow_leaves_fields_unchanged():
    # A tiny startup energy on an already populated shell can require b > FLT_MAX.
    cfg = configuration(model=TEMPLATE_MODEL, both=False, precision="float32", scope="shell")
    cfg.controlled_shell.plus.startup_energy_fraction = 1e-82
    state, c = context(cfg, initialize=False)
    c.equation.forcing_seed_branch(c, state, "plus", .1 * c.templates["plus"])
    core.initialize(c, state)
    before = {name: state[name].tobytes() for name in state.field_names}
    with pytest.raises(ValueError, match="template amplitude.*float32"):
        core.advance(c, state, .01, .01)
    for name in state.field_names:
        assert state[name].tobytes() == before[name]


def test_small_positive_gain_uses_nonnegative_root():
    # For fixed injected power and the same initial field, b scales as sqrt(dt).
    for dt in (1e-2, 1e-12, 1e-30):
        state, c = context(configuration(model=TEMPLATE_MODEL, both=False, power=True))
        event, = core.advance(c, state, dt, dt, final=True)
        amplitude = event["phase_signed_amplitude"]
        if dt == 1e-2:
            reference = amplitude / math.sqrt(dt)
        assert amplitude > 0
        assert amplitude / math.sqrt(dt) == pytest.approx(reference, rel=8*np.finfo(float).eps)


def unequal_loss_statistics(model, gain, seed, planes=None):
    # Relax to the shell target after each loss with no time integration.
    cfg = configuration(model=model, both=False, planes=planes, scope="shell")
    cfg.Nx, cfg.Ny, cfg.Nz = 20, 20, 8
    cfg.forcing_seed = seed
    shell = cfg.controlled_shell
    shell.k_sigma_min, shell.k_sigma_max = (2., 3.) if planes else (5.5, 6.5)
    shell.plus.startup_energy_fraction = 1.
    shell.plus.tau_F, shell.plus.gamma_max = 1e-4, 3.
    state, c = context(cfg)
    assert c.mode_count == 40
    if planes:
        nz = np.unravel_index(c.indices, state.grid.fourier_shape)[2]
        slow = nz == 1
        assert slow.sum() == 20 and np.all(nz[~slow] == 2)
        rates = np.where(slow, 1., 2.)
        # Move all startup energy to the fast plane without changing the total.
        c.equation.forcing_apply_gain(c, state, "plus", np.where(slow, 0., math.sqrt(2.)))
    else:
        rates = np.linspace(1., 2., c.mode_count)
        slow = rates < rates.mean()
    loss = np.exp(-gain * rates / rates.mean())
    # A log-amplitude loss g costs about 2g of the shell energy per event.
    count = round(10 / (2 * gain))
    shares = []
    maximum = 0.
    for i in range(count):
        c.equation.forcing_apply_gain(c, state, "plus", loss)
        event, = core.advance(c, state, .01, (i + 1) * .01)
        assert event["log_gain"] > 0 and not event["rate_cap_active"]
        if i >= count // 2:
            energy = core.shell_density(c, state, "plus")
            shares.append(energy[slow].sum() / energy.sum())
            maximum += event["modal_max_mean"]
    return np.mean(shares), maximum / len(shares), np.ptp(shares)


@pytest.mark.parametrize("model", [TEMPLATE_MODEL, "none", RANDOM_MODEL])
@pytest.mark.parametrize("gain", [1e-3, 1e-2])
def test_unequal_loss_equilibrium(model, gain):
    share, maximum, _ = np.mean([unequal_loss_statistics(model, gain, seed)
                                 for seed in range(3)], axis=0)
    n = 40
    if model == "none":
        assert share > .9
    elif model == RANDOM_MODEL:
        assert maximum > n / 2
    else:
        # Equal additive power balances losses at E_k proportional to 1/gamma_k.
        # Allow for the projection and sampling scatter over ten replacements.
        equilibrium = 1 / np.linspace(1., 2., n)
        assert abs(share - equilibrium[:n // 2].sum() / equilibrium.sum()) < .07
        assert maximum <= 2 * math.fsum(1 / i for i in range(1, n + 1))


@pytest.mark.parametrize("gain", [1e-3, 1e-2])
def test_empty_slow_plane_recovers_under_unequal_losses(gain):
    share, maximum, span = np.mean([unequal_loss_statistics(TEMPLATE_MODEL, gain, seed, [1, 2])
                                    for seed in range(3)], axis=0)
    # With equal mean additive work the two planes lose equal energy.
    # The log-amplitude losses 2g/3 and 4g/3 give these energy loss fractions.
    slow, fast = -np.expm1(-gain * np.array([4., 8.]) / 3)
    expected = fast / (slow + fast)
    # Allow for projection and finite sampling, while excluding equal energies.
    assert abs(share - expected) < .07
    # Splitting work equally at each kick would shrink the share error by
    # a factor 1 - (slow + fast)/2 per event, giving a late range below .005.
    assert span > .03
    assert maximum <= 2 * math.fsum(1 / i for i in range(1, 41))
