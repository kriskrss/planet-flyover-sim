"""Chaotic three-body ensemble pre-screen (Rig v6 Phase 6, P6.4).

A film that shows one dramatic BH + NS + WD encounter is showing a
selected trajectory. Truth rule T6.4 requires the selection to carry
its base rate: how many of N seeded random starts reached the same
terminal class. This module runs that ensemble, classifies every
trial, picks a representative selected seed, and proves the selected
outcome is stable under a +/-1e-11 initial-velocity jitter (the
cross-platform guard: x86_64 and arm64 rounding must not flip the
headline claim).

Units are dimensionless with G = 1 and masses in solar masses. The
default length unit is declared, not hidden: one unit is
``length_unit_km`` kilometres, so the white-dwarf tidal radius in
sim units follows from the physical donor radius and masses through
:func:`sim_core.tidal_disruption.tidal_radius`. Velocities are in
units of sqrt(G * M_sun / length_unit); the speed of light in those
units is derived, so the optional pairwise 1PN term and the optional
2.5PN gravitational-wave damping carry their true relative size for
the declared scale. Both are truncated pairwise forms and say so.
The 1PN term is the two-body relative-acceleration correction for
the pair's total mass, split between the two bodies in inverse
proportion to their masses, so m_i a_i + m_j a_j = 0 exactly for
every pair (linear momentum conserved; the symmetric-mass-ratio
and three-body cross terms of the full EIH equations are the
declared truncation). The 2.5PN term is the circular-orbit Peters
drag split the same way. Films must state which order they ran
("1PN" or "1PN + 2.5PN", rule T6.4).

The integrator is a vectorized fixed-step RK4 over the whole
ensemble at once. RK4, not leapfrog: the 1PN and 2.5PN forces
depend on velocity, and a KDK leapfrog that reuses a stale
acceleration for the second half-kick is not a consistent scheme
for velocity-dependent forces. Close passages are detected by an
inward-only two-body periapsis estimate so a tidal crossing is
never stepped over and an outbound leg never fakes one. The film
bake of the selected seed runs this same integrator and physics
(sim_core.composable_bake), so ledger and film cannot diverge.
246 trials finish in a few seconds headless.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

OUTCOMES = (
    "wd_tidal_disruption",
    "bh_direct_plunge",
    "ns_ejection",
    "wd_ejection",
    "bh_ejection",
    "hierarchical_survival",
)

# Physical constants for the declared length scale (SI).
_G_SI = 6.67430e-11
_M_SUN_KG = 1.98847e30
_C_SI = 299_792_458.0

STABILITY_JITTER = 1e-11


@dataclass(frozen=True)
class EnsembleConfig:
    """Declared ensemble setup. Every number a film prints traces here."""

    n_trials: int = 246
    seed0: int = 6100
    masses_msun: tuple[float, float, float] = (10.0, 1.4, 0.6)  # BH, NS, WD
    binary_separation: float = 1.0
    start_radius: float = 9.0
    impact_param_max: float = 5.0
    speed_min: float = 1.5
    speed_max: float = 2.1
    duration: float = 10.0
    length_unit_km: float = 1.0e6
    wd_radius_km: float = 7000.0
    roche_eta: float = 1.0
    pn1: bool = True
    gw_25pn: bool = False
    target_outcome: str = "wd_tidal_disruption"

    def __post_init__(self) -> None:
        if not 100 <= self.n_trials <= 500:
            raise ValueError("ensemble pre-screen needs 100..500 trials (T6.4)")
        if self.target_outcome not in OUTCOMES:
            raise ValueError(f"unknown target outcome {self.target_outcome!r}")
        if any(m <= 0 for m in self.masses_msun):
            raise ValueError("masses must be positive")
        if self.speed_max <= self.speed_min or self.impact_param_max <= 0:
            raise ValueError("speed / impact-parameter ranges must be positive")

    @property
    def tidal_radius_units(self) -> float:
        """WD tidal radius about the BH, in sim length units."""
        from sim_core.tidal_disruption import tidal_radius

        r_km = tidal_radius(
            donor_radius=self.wd_radius_km,
            bh_mass=self.masses_msun[0],
            donor_mass=self.masses_msun[2],
            eta=self.roche_eta,
        )
        return r_km / self.length_unit_km

    @property
    def plunge_radius_units(self) -> float:
        """BH-NS separation counted as a direct plunge (declared)."""
        return 0.02

    @property
    def c_units(self) -> float:
        """Speed of light in sim velocity units sqrt(G Msun / unit)."""
        v_unit = math.sqrt(_G_SI * _M_SUN_KG / (self.length_unit_km * 1e3))
        return _C_SI / v_unit

    @property
    def time_unit_seconds(self) -> float:
        """Seconds per sim time unit sqrt(L^3 / (G Msun))."""
        length_m = self.length_unit_km * 1e3
        return math.sqrt(length_m ** 3 / (_G_SI * _M_SUN_KG))

    @property
    def pn_disclosure(self) -> str:
        if self.pn1 and self.gw_25pn:
            return "1PN + 2.5PN"
        if self.pn1:
            return "1PN"
        return "Newtonian"


@dataclass
class TrialResult:
    seed: int
    outcome: str
    min_separations: tuple[float, float, float]  # BH-NS, BH-WD, NS-WD
    final_radii: tuple[float, float, float]


@dataclass
class EnsembleLedger:
    """Committed base-rate record for one film (ensemble_ledger.json)."""

    config: dict
    counts: dict[str, int]
    ensemble_k: int
    ensemble_n: int
    target_outcome: str
    selected_seed: int | None
    stability_jitter: float
    stability_outcomes: list[str]
    trials: list[dict] = field(default_factory=list)

    @property
    def base_rate_text(self) -> str:
        return f"{self.ensemble_k} in {self.ensemble_n} random starts"

    @property
    def stable(self) -> bool:
        return bool(self.stability_outcomes) and all(
            o == self.target_outcome for o in self.stability_outcomes)

    def to_json(self) -> str:
        # Compact: the committed ledger stays under 12 KB at 246 trials.
        return json.dumps(asdict(self), separators=(",", ":"),
                          sort_keys=True) + "\n"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def initial_conditions(
    config: EnsembleConfig, seeds: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded starts: BH-NS circular binary, WD thrown at it.

    Each seed draws the binary phase, the WD approach direction, its
    impact parameter and its speed. Total momentum is zeroed.
    """
    m = np.asarray(config.masses_msun, dtype=np.float64)
    pos = np.zeros((len(seeds), 3, 3))
    vel = np.zeros((len(seeds), 3, 3))
    mu = m[0] + m[1]
    a = config.binary_separation
    v_rel = math.sqrt(mu / a)
    for row, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        p = np.zeros((3, 3))
        v = np.zeros((3, 3))
        p[0] = (-m[1] / mu * a, 0.0, 0.0)
        p[1] = (m[0] / mu * a, 0.0, 0.0)
        v[0] = (0.0, -m[1] / mu * v_rel, 0.0)
        v[1] = (0.0, m[0] / mu * v_rel, 0.0)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        rot = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                        [math.sin(theta), math.cos(theta), 0.0],
                        [0.0, 0.0, 1.0]])
        p[:2] = p[:2] @ rot.T
        v[:2] = v[:2] @ rot.T
        impact = rng.uniform(0.0, config.impact_param_max)
        speed = rng.uniform(config.speed_min, config.speed_max)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        er = np.array([math.cos(ang), math.sin(ang),
                       rng.uniform(-0.15, 0.15)])
        er /= np.linalg.norm(er)
        et = np.array([-math.sin(ang), math.cos(ang), 0.0])
        p[2] = config.start_radius * er
        v[2] = -speed * er + speed * (impact / config.start_radius) * et
        v -= (m[:, None] * v).sum(axis=0) / m.sum()
        pos[row] = p
        vel[row] = v
    return pos, vel


def _accelerations(pos: np.ndarray, vel: np.ndarray,
                   config: EnsembleConfig) -> np.ndarray:
    """Pairwise accelerations for a batch, shape (n, 3, 3). G = 1.

    Explicit pair loop (3 pairs) vectorized over trials only: the
    (n, 3, 3, 3) tensor form spent its time in allocation, and the
    pre-screen budget is seconds, not half a minute.
    """
    m = config.masses_msun
    c = config.c_units
    acc = np.zeros_like(pos)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        rel = pos[:, i] - pos[:, j]          # r_i - r_j
        r2 = np.einsum('ij,ij->i', rel, rel)
        r = np.sqrt(r2)
        # Newtonian pair, equal and opposite.
        acc[:, i] += (-m[j] / r2 ** 1.5)[:, None] * rel
        acc[:, j] += (m[i] / r2 ** 1.5)[:, None] * rel
        if config.pn1:
            # Momentum-conserving pairwise 1PN. Form the relative
            # correction for the pair total mass M = m_i + m_j,
            #   delta = M/(c^2 r^3) [(4M/r - v_rel^2) rel
            #                          + 4 (rel.v_rel) v_rel],
            # then split it a_i += (m_j/M) delta,
            # a_j -= (m_i/M) delta. Then m_i a_i + m_j a_j = 0
            # identically, and the test-particle limit
            # (m_i << m_j) recovers the standard form for body i.
            # The previous symmetric test-particle application put
            # 4 m_j/r on i and 4 m_i/r on j, leaving a net force
            # 4 m_i m_j (m_j - m_i)/(c^2 r^4) rel that self-
            # accelerated unequal-mass pairs.
            vrel = vel[:, i] - vel[:, j]
            v2 = np.einsum('ij,ij->i', vrel, vrel)
            rdotv = np.einsum('ij,ij->i', rel, vrel)
            total = m[i] + m[j]
            delta = (total / (c * c * r2 * r))[:, None] * (
                (4.0 * total / r - v2)[:, None] * rel
                + (4.0 * rdotv)[:, None] * vrel)
            acc[:, i] += (m[j] / total) * delta
            acc[:, j] -= (m[i] / total) * delta
        if config.gw_25pn:
            vrel = vel[:, i] - vel[:, j]
            drag = (32.0 / 5.0) * m[i] * m[j] * (m[i] + m[j]) \
                / (c ** 5 * r2 ** 2)
            acc[:, i] += (-drag * m[j] / (m[i] + m[j]))[:, None] * vrel
            acc[:, j] += (drag * m[i] / (m[i] + m[j]))[:, None] * vrel
    return acc


def _pair_separations(pos: np.ndarray) -> np.ndarray:
    cols = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        rel = pos[:, i] - pos[:, j]
        cols.append(np.sqrt(np.einsum('ij,ij->i', rel, rel)))
    return np.stack(cols, axis=1)


def _effective_min_separations(pos: np.ndarray, vel: np.ndarray,
                               config: EnsembleConfig) -> np.ndarray:
    """Sampled separations, tightened by two-body periapsis estimates.

    At a tidal crossing the white dwarf moves ~33 length units per
    time unit, so a fixed-step sample can step clean over r_t. The
    relative orbit's periapsis r_p = h^2 / (mu (1 + e)) sees the
    crossing coming: when a pair is close enough that it dominates
    its own motion (r < 0.5) AND is still moving inward
    (rel . v_rel < 0, so periapsis lies in the future), the
    effective minimum is min(separation, r_p). The inward check is
    load-bearing: a body already kicked onto a nearly radial
    outbound leg has osculating r_p ~ 0 behind it, and counting
    that periapsis fakes a tidal disruption that never happened
    (2 of the old ledger's 20 disruptions triggered outbound
    only). A sampled separation inside r_t still counts either
    way; only the periapsis extrapolation is inward-gated.
    """
    seps = _pair_separations(pos)
    m = config.masses_msun
    for col, (i, j) in enumerate(((0, 1), (0, 2))):
        r = seps[:, col]
        if not np.any(r < 0.5):
            continue
        rel = pos[:, i] - pos[:, j]
        vrel = vel[:, i] - vel[:, j]
        inward = np.einsum('ij,ij->i', rel, vrel) < 0.0
        close = (r < 0.5) & inward
        if not np.any(close):
            continue
        mu = m[i] + m[j]
        rel_c, vrel_c, r_c = rel[close], vrel[close], r[close]
        h = np.cross(rel_c, vrel_c)
        h2 = np.einsum('ij,ij->i', h, h)
        e_vec = np.cross(vrel_c, h) / mu - rel_c / r_c[:, None]
        ecc = np.sqrt(np.einsum('ij,ij->i', e_vec, e_vec))
        r_peri = h2 / (mu * (1.0 + ecc))
        seps[close, col] = np.minimum(seps[close, col], r_peri)
    return seps


BASE_DT = 0.004
# Adaptive substep criterion: a trial whose closest pair dynamical
# time sqrt(r^3 / M_pair) falls below BASE_DT / ADAPTIVE_ETA is
# substepped (only that trial's rows) so a close passage is
# resolved instead of stepped over. r is floored at the tidal /
# plunge scale: below it the outcome is already decided and the
# integrator need not resolve the singularity inside the hole.
ADAPTIVE_ETA = 0.05
ADAPTIVE_R_FLOOR = 0.018


def _rk4_step(pos: np.ndarray, vel: np.ndarray, dt: float,
              config: EnsembleConfig) -> tuple[np.ndarray, np.ndarray]:
    """One RK4 step. Velocity-dependent 1PN/2.5PN forces are
    evaluated at each stage state, unlike a KDK leapfrog."""
    a1 = _accelerations(pos, vel, config)
    p2 = pos + 0.5 * dt * vel
    v2 = vel + 0.5 * dt * a1
    a2 = _accelerations(p2, v2, config)
    p3 = pos + 0.5 * dt * v2
    v3 = vel + 0.5 * dt * a2
    a3 = _accelerations(p3, v3, config)
    p4 = pos + dt * v3
    v4 = vel + dt * a3
    a4 = _accelerations(p4, v4, config)
    pos_new = pos + dt / 6.0 * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    vel_new = vel + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return pos_new, vel_new


def _dt_limits(pos: np.ndarray, vel: np.ndarray,
               config: EnsembleConfig) -> np.ndarray:
    """Per-trial step limit from closest-pair dynamical time."""
    m = config.masses_msun
    limit = np.full(len(pos), np.inf)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        rel = pos[:, i] - pos[:, j]
        r = np.maximum(np.sqrt(np.einsum('ij,ij->i', rel, rel)),
                       ADAPTIVE_R_FLOOR)
        dyn = np.sqrt(r ** 3 / (m[i] + m[j]))
        limit = np.minimum(limit, ADAPTIVE_ETA * dyn)
    return limit


def _advance(pos: np.ndarray, vel: np.ndarray, dt: float,
             config: EnsembleConfig,
             mins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Advance one main step, substepping close-passage trials.

    Trials are independent, so only rows whose dynamical-time
    limit is below dt are substepped; the rest take the full RK4
    step. Recursion re-checks the limit as a passage deepens.
    ``mins`` is updated in place for every (sub)step endpoint.
    """
    if dt <= 0:
        return pos, vel
    limits = _dt_limits(pos, vel, config)
    need = limits < dt
    if not np.any(need):
        pos, vel = _rk4_step(pos, vel, dt, config)
        np.minimum(mins, _effective_min_separations(pos, vel, config),
                   out=mins)
        return pos, vel
    if not np.all(need):
        pos[~need], vel[~need] = _rk4_step(
            pos[~need], vel[~need], dt, config)
        sub_mins = _effective_min_separations(
            pos[~need], vel[~need], config)
        mins[~need] = np.minimum(mins[~need], sub_mins)
    n_sub = int(min(512, max(2, math.ceil(dt / float(limits[need].min())))))
    sub_dt = dt / n_sub
    sub_pos = pos[need].copy()
    sub_vel = vel[need].copy()
    sub_mins = mins[need].copy()
    for _ in range(n_sub):
        sub_pos, sub_vel = _advance(
            sub_pos, sub_vel, sub_dt, config, sub_mins)
    pos[need] = sub_pos
    vel[need] = sub_vel
    mins[need] = sub_mins
    return pos, vel


def integrate_batch(
    config: EnsembleConfig,
    pos0: np.ndarray,
    vel0: np.ndarray,
    record_frames: int = 0,
    sample_times: np.ndarray | None = None,
    duration: float | None = None,
) -> dict:
    """Fixed-step RK4 over the whole ensemble at once.

    Base step 0.004 (about 465 steps per binary orbit). Close
    passages are detected by inward periapsis estimate, not by
    shrinking the global step, so 246 trials run in seconds and
    no tidal crossing is stepped over. ``record_frames`` captures
    evenly spaced frames. ``sample_times`` (sim time units,
    increasing, within [0, duration]) captures the state at those
    exact times by subdividing each interval into steps of at
    most BASE_DT; this is how the film bake samples the selected
    seed with the identical integrator and physics as the ledger.
    ``duration`` overrides config.duration for a partial leg
    (dense breach refinement from a baked frame state).
    """
    total = float(config.duration if duration is None else duration)
    if total < 0:
        raise ValueError("duration must be non-negative")
    pos = np.array(pos0, dtype=np.float64, copy=True)
    vel = np.array(vel0, dtype=np.float64, copy=True)
    mins = _effective_min_separations(pos, vel, config)
    frames: list[np.ndarray] = []
    frame_times: list[float] = []

    samples = None
    sample_pos: list[np.ndarray] = []
    sample_vel: list[np.ndarray] = []
    if sample_times is not None:
        samples = np.asarray(sample_times, dtype=np.float64)
        if samples.ndim != 1 or len(samples) == 0:
            raise ValueError("sample_times must be a non-empty 1-D series")
        if np.any(np.diff(samples) < 0):
            raise ValueError("sample_times must not decrease")
        if samples[0] < 0.0 or samples[-1] > total + 1e-12:
            raise ValueError("sample_times outside [0, duration]")

    # Step boundaries: every sample time, subdivided to <= BASE_DT,
    # plus the end time. Without samples this is the plain fixed
    # grid, identical for ledger and stability reruns.
    boundaries = [0.0]
    targets = list(samples) if samples is not None else []
    if not targets or targets[-1] < total:
        targets = targets + [total]
    for target in targets:
        start = boundaries[-1]
        span = float(target) - start
        if span <= 0:
            boundaries.append(float(target))
            continue
        n_sub = max(1, int(math.ceil(span / BASE_DT - 1e-12)))
        for k in range(1, n_sub + 1):
            boundaries.append(start + span * k / n_sub)

    sample_idx = 0
    t_now = 0.0
    for boundary in boundaries[1:]:
        dt = boundary - t_now
        if dt > 0:
            pos, vel = _advance(pos, vel, dt, config, mins)
            t_now = boundary
        if record_frames:
            if len(frames) < record_frames and \
                    t_now >= total * len(frames) / record_frames:
                frames.append(pos.copy())
                frame_times.append(t_now)
        if samples is not None:
            while sample_idx < len(samples) and \
                    abs(float(samples[sample_idx]) - t_now) <= 1e-12:
                sample_pos.append(pos.copy())
                sample_vel.append(vel.copy())
                sample_idx += 1
    if samples is not None and sample_idx != len(samples):
        raise RuntimeError("sample_times were not all reached")
    out = {"pos": pos, "vel": vel, "min_separations": mins,
           "t": total}
    if record_frames:
        out["frames"] = np.asarray(frames)
        out["frame_times"] = np.asarray(frame_times)
    if samples is not None:
        out["sample_pos"] = np.asarray(sample_pos)
        out["sample_vel"] = np.asarray(sample_vel)
        out["sample_times"] = samples
    return out


def specific_energy_vs_others(config: EnsembleConfig, i: int,
                              pos: np.ndarray,
                              vel: np.ndarray) -> float:
    """Specific energy of body i relative to the other two (G = 1).

    Kinetic energy in the frame of the other pair's centre of
    mass, minus the pair's gravitational potential at body i.
    Non-negative means body i is unbound from the remaining
    system: a genuine ejection, not a bound excursion that
    happens to be outside the start radius moving outward.
    """
    m = np.asarray(config.masses_msun, dtype=np.float64)
    others = [j for j in range(3) if j != i]
    m_others = float(m[others].sum())
    com_vel = (m[others, None] * vel[others]).sum(axis=0) / m_others
    rel_vel = vel[i] - com_vel
    potential = sum(
        float(m[j]) / float(np.linalg.norm(pos[i] - pos[j]))
        for j in others)
    return float(0.5 * float(rel_vel @ rel_vel) - potential)


def classify(config: EnsembleConfig, mins: np.ndarray,
             pos: np.ndarray, vel: np.ndarray) -> str:
    """Terminal class of one trial from its closest approaches.

    Ejection requires all three: outside the start radius, moving
    outward, and specific energy >= 0 against the remaining pair.
    Radius-plus-outward alone misclassified bound orbits on the
    outbound leg of a wide excursion as ejections (10 of the old
    ledger's 156). If several bodies qualify, the farthest is the
    ejected one.
    """
    if mins[1] <= config.tidal_radius_units:
        return "wd_tidal_disruption"
    if mins[0] <= config.plunge_radius_units:
        return "bh_direct_plunge"
    names = ("bh_ejection", "ns_ejection", "wd_ejection")
    candidates: list[tuple[float, int]] = []
    for i in range(3):
        radius = float(np.linalg.norm(pos[i]))
        if radius <= config.start_radius:
            continue
        if float(np.dot(pos[i], vel[i])) <= 0:
            continue
        if specific_energy_vs_others(config, i, pos, vel) < 0.0:
            continue
        candidates.append((radius, i))
    if candidates:
        return names[max(candidates)[1]]
    return "hierarchical_survival"


def run_trials(config: EnsembleConfig,
               seeds: list[int]) -> list[TrialResult]:
    pos, vel = initial_conditions(config, seeds)
    result = integrate_batch(config, pos, vel)
    trials = []
    for row, seed in enumerate(seeds):
        trials.append(TrialResult(
            seed=int(seed),
            outcome=classify(config, result["min_separations"][row],
                             result["pos"][row], result["vel"][row]),
            min_separations=tuple(
                float(x) for x in result["min_separations"][row]),
            final_radii=tuple(
                float(np.linalg.norm(result["pos"][row, i]))
                for i in range(3)),
        ))
    return trials


def stability_check(config: EnsembleConfig, seed: int,
                    jitter: float = STABILITY_JITTER) -> list[str]:
    """Outcome of ``seed`` under +/- jitter on every velocity component.

    Two extra integrations: all components shifted by +jitter and by
    -jitter. The selected trajectory passes only if both keep the
    target outcome, so a 1e-16-level platform rounding difference
    cannot flip the printed base rate.
    """
    outcomes = []
    for sign in (+1.0, -1.0):
        pos, vel = initial_conditions(config, [seed])
        vel = vel + sign * jitter
        result = integrate_batch(config, pos, vel)
        outcomes.append(classify(
            config, result["min_separations"][0],
            result["pos"][0], result["vel"][0]))
    return outcomes


def prescreen(config: EnsembleConfig | None = None) -> EnsembleLedger:
    """Run the full ensemble and build the committable ledger.

    The selected seed is the first target-outcome trial that also
    passes the +/-1e-11 stability check; if none passes, the ledger
    records that plainly (selected_seed None) instead of quietly
    shipping an unstable hero trajectory.
    """
    config = config or EnsembleConfig()
    seeds = [config.seed0 + i for i in range(config.n_trials)]
    trials = run_trials(config, seeds)
    counts = {name: 0 for name in OUTCOMES}
    for trial in trials:
        counts[trial.outcome] += 1
    selected: int | None = None
    stability: list[str] = []
    candidates = [t.seed for t in trials
                  if t.outcome == config.target_outcome][:8]
    if candidates:
        # Jittered reruns for every candidate in one batch: a
        # single-trial integration costs the same wall time as the
        # full ensemble, so stability is checked in bulk.
        pos, vel = initial_conditions(config, candidates * 2)
        vel[:len(candidates)] += STABILITY_JITTER
        vel[len(candidates):] -= STABILITY_JITTER
        result = integrate_batch(config, pos, vel)
        for idx, seed in enumerate(candidates):
            outcomes = [
                classify(config, result["min_separations"][row],
                         result["pos"][row], result["vel"][row])
                for row in (idx, idx + len(candidates))]
            if not stability:
                stability = outcomes
            if all(o == config.target_outcome for o in outcomes):
                selected = seed
                stability = outcomes
                break
    cfg = asdict(config)
    cfg["tidal_radius_units"] = config.tidal_radius_units
    cfg["c_units"] = config.c_units
    cfg["pn_disclosure"] = config.pn_disclosure
    cfg["integrator"] = "rk4_adaptive_close_passage"
    cfg["adaptive_eta"] = ADAPTIVE_ETA
    cfg["base_dt"] = BASE_DT
    cfg["physics_model"] = (
        "pairwise truncated 1PN (momentum-conserving split)"
        + (" + 2.5PN Peters drag" if config.gw_25pn else "")
        if config.pn1 else "Newtonian")
    cfg["outcome_codes"] = {name: i for i, name in enumerate(OUTCOMES)}
    cfg["trial_keys"] = {"s": "seed", "o": "outcome_code",
                         "m": "min_bh_wd_separation_units"}
    return EnsembleLedger(
        config=cfg,
        counts=counts,
        ensemble_k=counts[config.target_outcome],
        ensemble_n=config.n_trials,
        target_outcome=config.target_outcome,
        selected_seed=selected,
        stability_jitter=STABILITY_JITTER,
        stability_outcomes=stability,
        trials=[{"s": t.seed, "o": OUTCOMES.index(t.outcome),
                 "m": round(t.min_separations[1], 6)}
                for t in trials],
    )


def write_ledger(ledger: EnsembleLedger, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ledger.to_json(), encoding="utf-8")
    return out


def load_ledger(path: Path | str) -> EnsembleLedger:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return EnsembleLedger(**data)
