"""Rig v6 Phase 6 P6.4 + P6.5 tests (headless; no Blender render).

P6.4: ensemble base-rate pre-screen with stability jitter, horizon
capture sink with dual counters, tidal breach trigger with t^-5/3
fallback, Doppler + GR sonification. P6.5: PREM g(r) vector field
with crossing planes and the Card 5 source note. The four proof
films load under the current schema; their Phase 6 declarations
ride in the raw spec until schema wiring lands.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
FILMS = (
    "three-body-bh-ns-wd-tidal-stream",
    "ton618-vs-1000-pulsars",
    "tde-jet-from-earth-night-sky",
    "gravity-no-down-prem-earth",
)


def _raw(slug: str) -> dict:
    return yaml.safe_load(
        (REPO / f"films/{slug}/spec.yaml").read_text(encoding="utf-8"))


def _script(slug: str) -> str:
    return (REPO / f"films/{slug}/SCRIPT.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ P6.4
# ensemble base rate

def test_ensemble_ledger_base_rate_and_stability() -> None:
    from sim_core.ensemble import load_ledger

    path = REPO / "films/three-body-bh-ns-wd-tidal-stream/ensemble_ledger.json"
    assert path.stat().st_size < 12_000  # committable, per plan
    ledger = load_ledger(path)
    assert ledger.ensemble_n == 246
    assert sum(ledger.counts.values()) == 246
    assert ledger.ensemble_k == ledger.counts["wd_tidal_disruption"] == 20
    assert ledger.base_rate_text == "20 in 246 random starts"
    assert ledger.selected_seed == 6103
    # Stability margin: outcome invariant under +/-1e-11 jitter.
    assert ledger.stability_jitter == 1e-11
    assert ledger.stability_outcomes == ["wd_tidal_disruption"] * 2
    assert ledger.stable
    assert ledger.config["pn_disclosure"] == "1PN"
    assert len(ledger.trials) == 246
    # The base rate is stated where a viewer can see it.
    assert "20 in 246" in _script(FILMS[0])
    raw = _raw(FILMS[0])
    assert raw["actors"][0]["ensemble"]["selected_seed"] == 6103
    assert raw["actors"][0]["ensemble"]["pn_order"] == "1PN"


def test_ensemble_trials_deterministic_and_config_guards() -> None:
    from sim_core.ensemble import EnsembleConfig, run_trials

    with pytest.raises(ValueError, match="100..500"):
        EnsembleConfig(n_trials=50)
    config = EnsembleConfig(duration=4.0)
    first = run_trials(config, [6103, 6104, 6105])
    second = run_trials(config, [6103, 6104, 6105])
    assert [t.outcome for t in first] == [t.outcome for t in second]
    assert [t.min_separations for t in first] == \
        [t.min_separations for t in second]
    # Tidal radius in sim units follows the physical donor.
    assert config.tidal_radius_units == pytest.approx(0.01788, abs=1e-4)
    assert EnsembleConfig(gw_25pn=True).pn_disclosure == "1PN + 2.5PN"


def test_selected_seed_jitter_stability_live() -> None:
    """Re-run the selected seed at +/-1e-11 in one batch."""
    from sim_core.ensemble import (
        EnsembleConfig, classify, initial_conditions, integrate_batch)

    config = EnsembleConfig()
    pos, vel = initial_conditions(config, [6103, 6103])
    vel[0] += 1e-11
    vel[1] -= 1e-11
    result = integrate_batch(config, pos, vel)
    outcomes = [
        classify(config, result["min_separations"][row],
                 result["pos"][row], result["vel"][row])
        for row in range(2)]
    assert outcomes == ["wd_tidal_disruption"] * 2


def test_ensemble_1pn_conserves_linear_momentum() -> None:
    """C3: pairwise 1PN (and 2.5PN) forces sum to zero."""
    from sim_core.ensemble import (
        EnsembleConfig, _accelerations, initial_conditions)

    for gw in (False, True):
        config = EnsembleConfig(gw_25pn=gw)
        pos, vel = initial_conditions(config, [6100, 6103, 6112])
        # Move one trial into a close unequal-mass passage, where
        # the old asymmetric term's net force was largest.
        pos[1, 2] = pos[1, 0] + np.array([0.05, 0.01, 0.0])
        vel[1, 2] = vel[1, 0] + np.array([0.0, 20.0, 0.0])
        acc = _accelerations(pos, vel, config)
        masses = np.asarray(config.masses_msun)
        net = np.einsum("j,nji->ni", masses, acc)
        scale = np.max(np.abs(acc)) * masses.max()
        assert np.max(np.abs(net)) < 1e-12 * max(scale, 1.0)


def test_ensemble_periapsis_filter_is_inward_only() -> None:
    """C3: an outbound radial leg must not fake a disruption."""
    from sim_core.ensemble import (
        EnsembleConfig, _effective_min_separations)

    config = EnsembleConfig()
    # WD at r=0.4 from BH, moving radially outward fast: osculating
    # periapsis ~0 lies in the past. Effective min stays ~0.4.
    pos = np.zeros((2, 3, 3))
    vel = np.zeros((2, 3, 3))
    pos[:, 1] = [5.0, 0.0, 0.0]
    pos[0, 2] = [0.4, 0.0, 0.0]
    vel[0, 2] = [8.0, 0.0, 0.0]           # outbound
    pos[1, 2] = [0.4, 0.0, 0.0]
    vel[1, 2] = [-8.0, 0.0, 0.0]          # inbound, same geometry
    mins = _effective_min_separations(pos, vel, config)
    assert mins[0, 1] == pytest.approx(0.4)
    assert mins[0, 1] > config.tidal_radius_units
    assert mins[1, 1] < config.tidal_radius_units


def test_ensemble_ejection_requires_unbound_energy() -> None:
    """C3: bound outbound excursion is survival, not ejection."""
    from sim_core.ensemble import EnsembleConfig, classify

    config = EnsembleConfig()
    mins = np.array([1.0, 1.0, 1.0])  # no disruption / plunge
    pos = np.zeros((3, 3))
    vel = np.zeros((3, 3))
    pos[1] = [0.5, 0.0, 0.0]
    vel[1] = [0.0, 3.0, 0.0]
    # WD beyond start radius, moving outward, but slow: bound.
    pos[2] = [10.0, 0.0, 0.0]
    vel[2] = [0.5, 0.0, 0.0]
    assert classify(config, mins, pos, vel) == "hierarchical_survival"
    # Same geometry, escape speed: genuine ejection.
    vel[2] = [3.0, 0.0, 0.0]
    assert classify(config, mins, pos, vel) == "wd_ejection"


def test_ensemble_ledger_counts_match_rebuilt_physics() -> None:
    """Rebuilt ledger: composition under fixed physics (C3)."""
    from sim_core.ensemble import load_ledger

    ledger = load_ledger(
        REPO / "films/three-body-bh-ns-wd-tidal-stream"
        / "ensemble_ledger.json")
    assert ledger.counts == {
        "wd_tidal_disruption": 20,
        "bh_direct_plunge": 0,
        "ns_ejection": 0,
        "wd_ejection": 136,
        "bh_ejection": 0,
        "hierarchical_survival": 90,
    }
    assert ledger.config["integrator"] == "rk4_adaptive_close_passage"


# capture counters

def test_capture_sink_counters_freeze_and_hide() -> None:
    from sim_core.capture import SHADOW_RADIUS_RS, CaptureSink

    sink = CaptureSink(capture_radius_rs=SHADOW_RADIUS_RS)
    assert "2.598" in sink.declaration
    assert "capture cross-section" in sink.declaration
    times = np.arange(6, dtype=float)
    # Particle 0 falls straight in; particle 1 stays out.
    pos = np.zeros((6, 2, 3))
    pos[:, 0, 0] = [10.0, 7.0, 4.0, 2.0, 1.0, 0.5]
    pos[:, 1, 0] = 10.0
    result = sink.apply(times, pos)
    result.check_conservation()
    assert result.swallowed_count.tolist() == [0, 0, 0, 1, 1, 1]
    assert result.survived_count.tolist() == [2, 2, 2, 1, 1, 1]
    # Crossing interpolated between frames 2 (r=4) and 3 (r=2).
    assert 2.0 < result.capture_time[0] < 3.0
    assert np.isnan(result.capture_time[1])
    # Frozen exactly on the capture sphere, hidden afterwards.
    assert np.linalg.norm(result.frozen_pos[3, 0]) == \
        pytest.approx(SHADOW_RADIUS_RS)
    assert result.visible[3, 0] and not result.visible[4, 0]
    assert result.visible[:, 1].all()


def test_capture_ensemble_film_numbers() -> None:
    """The TON 618 film counters are the seeded ensemble's own."""
    from sim_core.capture import simulate_capture_ensemble

    run = simulate_capture_ensemble()
    result = run["capture"]
    result.check_conservation()
    assert run["swallowed_final"] == 243
    assert run["survived_final"] == 757
    assert result.swallowed_count[0] == 0
    assert np.all(np.diff(result.swallowed_count) >= 0)
    raw = _raw(FILMS[1])
    capture = raw["actors"][1]["capture"]
    assert capture["capture_radius_rs"] == pytest.approx(2.598)
    assert capture["counter_keys"] == ["swallowed_count", "survived_count"]
    assert "243 swallowed" in _script(FILMS[1])
    assert "a* = 0 assumed" in _script(FILMS[1])


# tidal trigger and fallback

def test_tidal_radius_breach_and_fallback_exponent() -> None:
    from sim_core.tidal_disruption import (
        FALLBACK_EXPONENT, fallback_rate, find_breach, jet_power,
        tidal_radius)

    # Sun-like donor, million-solar-mass hole: r_t = 100 R_sun.
    assert tidal_radius(1.0, 1e6, 1.0) == pytest.approx(100.0)
    # White dwarf donor in the three-body film.
    assert tidal_radius(7000.0, 10.0, 0.6) == pytest.approx(17881, abs=2)

    times = np.array([0.0, 1.0, 2.0, 3.0])
    breach = find_breach(times, np.array([5.0, 3.0, 1.0, 0.5]), r_t=2.0)
    assert breach is not None
    assert breach.t_breach == pytest.approx(1.5)
    assert breach.index == 2
    assert find_breach(times, np.array([5.0, 4.0, 3.0, 2.5]), 2.0) is None

    t0 = 41.0
    rates = fallback_rate(np.array([-1.0, t0, 2 * t0, 8 * t0]), t0)
    assert rates[0] == 0.0
    assert rates[1] == pytest.approx(1.0)
    assert rates[2] == pytest.approx(2.0 ** FALLBACK_EXPONENT)
    assert rates[3] == pytest.approx(8.0 ** (-5.0 / 3.0))
    # Jet power tracks the same curve.
    assert jet_power(8 * t0, t0, efficiency=0.1) == \
        pytest.approx(0.1 * rates[3])


def test_tidal_stream_spawn_half_bound() -> None:
    from sim_core.tidal_disruption import (
        energy_spread, most_bound_return_time, spawn_tidal_stream)

    # Parabolic donor at r_t: frozen-in spread gives half bound.
    g, bh_mass, donor_r, r_t = 1.0, 1e6, 1.0, 100.0
    speed = math.sqrt(2.0 * g * bh_mass / r_t)
    rng = np.random.default_rng(1644)
    stream = spawn_tidal_stream(
        rng, 40000,
        donor_pos=np.array([r_t, 0.0, 0.0]),
        donor_vel=np.array([0.0, speed, 0.0]),
        bh_pos=np.zeros(3), bh_vel=np.zeros(3),
        g=g, bh_mass=bh_mass, donor_radius=donor_r, r_t=r_t)
    assert 0.44 < stream.bound_fraction < 0.56
    delta_eps = energy_spread(g, bh_mass, donor_r, r_t)
    assert np.max(np.abs(stream.specific_energy)) < 1.6 * delta_eps
    # TDE film numbers from the same formulas in SI.
    g_si, m_sun, r_sun = 6.67430e-11, 1.98847e30, 6.957e8
    de = energy_spread(g_si, 1e6 * m_sun, r_sun, 100.0 * r_sun)
    t_fb_days = most_bound_return_time(g_si, 1e6 * m_sun, de) / 86400.0
    # Full orbital period (pi/sqrt(2)) G M / Delta_eps^1.5 = 41 d.
    # The dropped-sqrt(2) form gave 29 d (C2).
    assert t_fb_days == pytest.approx(41.0, abs=0.2)
    assert "41 days" in _script(FILMS[2])
    assert "29 days" not in _script(FILMS[2])
    assert "Swift J1644+57" in _script(FILMS[2])


def test_parabolic_donor_velocity_half_bound() -> None:
    from sim_core.tidal_disruption import (
        parabolic_donor_velocity, spawn_tidal_stream)

    # Regression: a display-orbit donor speed (order 10 in these
    # units) about a million-solar-mass hole binds the whole
    # stream. The declared near-parabolic donor keeps the approach
    # direction, takes escape speed, and splits about half bound.
    g, bh_mass, donor_r, r_t = 1.0, 1e6, 1.0, 100.0
    donor_pos = np.array([r_t, 0.0, 0.0])
    display_vel = np.array([-11.0, 5.0, 0.0])
    rng = np.random.default_rng(1644)
    slow = spawn_tidal_stream(
        rng, 40000, donor_pos, display_vel,
        np.zeros(3), np.zeros(3), g, bh_mass, donor_r, r_t)
    assert slow.bound_fraction == pytest.approx(1.0)

    vel = parabolic_donor_velocity(
        donor_pos, display_vel, np.zeros(3), np.zeros(3),
        g, bh_mass)
    energy = 0.5 * float(vel @ vel) - g * bh_mass / r_t
    assert energy == pytest.approx(0.0, abs=1e-6)
    assert vel @ display_vel > 0  # approach direction kept
    rng = np.random.default_rng(1644)
    stream = spawn_tidal_stream(
        rng, 40000, donor_pos, vel,
        np.zeros(3), np.zeros(3), g, bh_mass, donor_r, r_t)
    assert 0.44 < stream.bound_fraction < 0.56


# sonification

def test_sonification_doppler_gr_and_true_pitch() -> None:
    from audio_kit.sonification import (
        SonificationSpec, choose_transpose_octaves, doppler_factor,
        gr_redshift_factor, gw_frequency_hz, pulsar_observed_hz)

    # GR factor: zero at the horizon, near one far away.
    assert gr_redshift_factor(1.0) == 0.0
    assert gr_redshift_factor(100.0) == pytest.approx(0.995, abs=0.001)
    # Approaching pitches up, receding pitches down.
    assert doppler_factor(0.5, 0.5) > 1.0
    assert doppler_factor(-0.5, 0.5) < 1.0
    # A falling pulsar redshifts down as r shrinks.
    far = pulsar_observed_hz(0.01, 50.0)
    near = pulsar_observed_hz(0.01, 1.5)
    assert near < far
    assert pulsar_observed_hz(0.01, 1.0) == 0.0
    # True pitch when audible: no transpose inside [24, 1400] Hz.
    assert choose_transpose_octaves(391.0) == 0
    assert choose_transpose_octaves(0.16) == 8
    assert gw_frequency_hz(2.0 * math.pi) == pytest.approx(2.0)
    spec = SonificationSpec(mode="pulsar_doppler_gr",
                            pitch_transpose_octaves=2)
    assert "transposed +2 octaves" in spec.disclosure
    with pytest.raises(ValueError, match="mode"):
        SonificationSpec(mode="loud")


def test_sonification_stems_peak_limited() -> None:
    from audio_kit.sonification import (
        synthesize_orbital_stem, synthesize_pulsar_stem)

    times = np.linspace(0.0, 4.0, 81)
    omega = np.linspace(200.0, 1200.0, 81)  # f_GW 64 to 382 Hz
    stem = synthesize_orbital_stem(times, omega, duration_sec=4.0,
                                   sample_rate=8000)
    assert stem.mode == "orbital_true_pitch"
    assert stem.transpose_octaves == 0  # true pitch, audible band
    assert stem.peak_dbtp <= -1.0 + 1e-9
    assert np.max(np.abs(stem.samples)) > 0.05

    frames, n = 41, 40
    radii = np.tile(np.linspace(40.0, 1.2, n), (frames, 1))
    pulsar = synthesize_pulsar_stem(
        np.linspace(0.0, 2.0, frames),
        periods_s=np.full(n, 0.01),
        radii_over_rs=radii,
        beta_dot_n=np.zeros((frames, n)),
        beta=np.full((frames, n), 0.3),
        duration_sec=2.0, sample_rate=8000, transpose_octaves=0)
    assert pulsar.mode == "pulsar_doppler_gr"
    assert pulsar.peak_dbtp <= -1.0 + 1e-9
    assert np.all(np.isfinite(pulsar.samples))


# ------------------------------------------------------------------ P6.5

def test_prem_gravity_profile_numbers() -> None:
    from sim_core.vector_field import (
        EARTH_MASS_KG, enclosed_mass_kg, gravity_ms2, peak_gravity)

    assert gravity_ms2(6371.0) == pytest.approx(9.82, abs=0.01)
    assert gravity_ms2(3480.0) == pytest.approx(10.68, abs=0.01)
    assert gravity_ms2(0.0) == 0.0
    # Mantle stays near 10, unlike a uniform-density Earth.
    assert gravity_ms2(5000.0) > 9.8
    # Outside: inverse square.
    assert gravity_ms2(2.8 * 6371.0) == pytest.approx(9.82 / 2.8 ** 2,
                                                      abs=0.01)
    peak_r, peak_g = peak_gravity()
    assert peak_r == pytest.approx(3480.0, abs=2.0)
    assert peak_g == pytest.approx(10.68, abs=0.01)
    assert enclosed_mass_kg(6371.0) == pytest.approx(EARTH_MASS_KG,
                                                     rel=1e-3)


def test_vector_field_arrows_and_crossing_planes() -> None:
    from sim_core.vector_field import (
        SOURCE_NOTE, arrow_field, crossing_planes, gravity_vector)

    # g points at the centre from every direction: no down.
    for point in ([6371.0, 0, 0], [0, 0, -6371.0], [0, 9000.0, 0]):
        vec = gravity_vector(np.array(point, dtype=float))
        assert np.dot(vec, point) < 0
        assert abs(np.dot(vec, point)) == pytest.approx(
            np.linalg.norm(vec) * np.linalg.norm(point), rel=1e-9)

    field = arrow_field()
    # Exterior shells plus cutaway rings; CMB arrows are longest.
    assert len(field.tails_km) == 4 * 160 + 2 * 5 * 24
    longest = field.radii_km[int(np.argmax(field.lengths))]
    assert longest == pytest.approx(3480.0)
    assert np.all(field.magnitudes > 0)

    planes = crossing_planes()
    assert [p.name for p in planes] == ["xy", "xz", "yz"]
    for plane in planes:
        # Centre point: g cancels, potential is deepest.
        centre = int(np.argmin(np.linalg.norm(plane.points_km, axis=1)))
        assert np.linalg.norm(plane.gravity[centre]) == pytest.approx(0.0)
        assert plane.potential[centre] == np.min(plane.potential)
        # Every off-centre g vector points back at the centre.
        dots = np.sum(plane.gravity * plane.points_km, axis=1)
        assert np.all(dots <= 1e-9)
    assert SOURCE_NOTE == "Source: Dziewonski & Anderson 1981 (PREM)"


def test_gravity_film_source_note_and_sparkline() -> None:
    raw = _raw(FILMS[3])
    vector_field = raw["actors"][0]["vector_field"]
    assert vector_field["crossing_planes"] == ["xy", "xz", "yz"]
    assert vector_field["source_note"] == \
        "Source: Dziewonski & Anderson 1981 (PREM)"
    card5 = raw["hud"]["cards"][4]
    assert any("Dziewonski & Anderson 1981 (PREM)" in note
               for note in card5["notes"])
    assert raw["hud"]["sparkline"]["truth_key"] == "prem_gravity_ms2"
    assert "Source: Dziewonski & Anderson 1981 (PREM)" in _script(FILMS[3])
    assert "10.68" in _script(FILMS[3])


# ------------------------------------------------------------------ films

def test_phase6_proof_films_load_and_declare() -> None:
    from sim_core.spec_schema import load_spec

    expected = {
        # No sonification: orbital/pulsar stem modes have no baked
        # series producer, so the proofs do not claim stems.
        FILMS[0]: (54.0, "periapsis_skim_to_system_reveal", None),
        FILMS[1]: (48.0, "periapsis_skim_to_system_reveal", None),
        FILMS[2]: (48.0, "home_anchor_horizon_widening", None),
        FILMS[3]: (48.0, "oblique_cutaway_orbit", None),
    }
    for slug, (duration, preset, sonification) in expected.items():
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        assert spec.duration_sec == duration
        assert spec.camera.shot is not None
        assert spec.camera.shot.preset == preset
        assert spec.packaging.script_contract == "v6"
        assert len(spec.hud.cards) == 5
        raw = _raw(slug)
        if sonification is not None:
            assert raw["score"]["sonification"]["mode"] == sonification
            assert raw["score"]["sonification"]["gain_db_below_score"] == 8.0
        else:
            assert "sonification" not in raw["score"]
        # Staged encounters say Hypothetical on Card 1; gravity does not.
        headline = " ".join(raw["hud"]["cards"][0]["headline"])
        if slug == FILMS[3]:
            assert spec.packaging.hypothetical is False
        else:
            assert spec.packaging.hypothetical is True
            assert spec.packaging.hypothetical_basis.strip()
            assert "Hypothetical" in headline
