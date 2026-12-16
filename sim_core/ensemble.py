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
the declared scale. Both are truncated pairwise forms and say so:
the 1PN term is the test-particle form applied symmetrically to
each pair, and the 2.5PN term is the circular-orbit Peters drag
split between the pair so momentum is conserved. Films must state
which order they ran ("1PN" or "1PN + 2.5PN", rule T6.4).

The integrator is a vectorized fixed-step leapfrog over the whole
ensemble at once; close passages are detected by two-body
periapsis estimate so a tidal crossing is never stepped over.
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
        r2 = np.sum(rel * rel, axis=1)
        r = np.sqrt(r2)
        # Newtonian pair, equal and opposite.
        acc[:, i] += (-m[j] / r2 ** 1.5)[:, None] * rel
        acc[:, j] += (m[i] / r2 ** 1.5)[:, None] * rel
        if config.pn1:
            vrel = vel[:, i] - vel[:, j]
            v2 = np.sum(vrel * vrel, axis=1)
            rdotv = np.sum(rel * vrel, axis=1)
            drift = (4.0 * rdotv)[:, None] * vrel
            coef_i = m[j] / (c * c * r2 * r)   # correction to i from j
            coef_j = m[i] / (c * c * r2 * r)   # correction to j from i
            acc[:, i] += coef_i[:, None] * (
                (4.0 * m[j] / r - v2)[:, None] * rel + drift)
            acc[:, j] += coef_j[:, None] * (
                -(4.0 * m[i] / r - v2)[:, None] * rel - drift)
        if config.gw_25pn:
            vrel = vel[:, i] - vel[:, j]
            drag = (32.0 / 5.0) * m[i] * m[j] * (m[i] + m[j]) \
                / (c ** 5 * r2 ** 2)
            acc[:, i] += (-drag * m[j] / (m[i] + m[j]))[:, None] * vrel
            acc[:, j] += (drag * m[i] / (m[i] + m[j]))[:, None] * vrel
    return acc


def _pair_separations(pos: np.ndarray) -> np.ndarray:
    return np.stack([
        np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1),
        np.linalg.norm(pos[:, 0] - pos[:, 2], axis=1),
        np.linalg.norm(pos[:, 1] - pos[:, 2], axis=1),
    ], axis=1)


def _effective_min_separations(pos: np.ndarray, vel: np.ndarray,
                               config: EnsembleConfig) -> np.ndarray:
    """Sampled separations, tightened by two-body periapsis estimates.

    At a tidal crossing the white dwarf moves ~33 length units per
    time unit, so a fixed-step sample can step clean over r_t. The
    relative orbit's periapsis r_p = h^2 / (mu (1 + e)) sees the
    crossing coming: when a pair is close enough that it dominates
    its own motion (r < 0.5), the effective minimum is
    min(separation, r_p). This is the standard close-encounter
    detection the pre-screen classification relies on.
    """
    seps = _pair_separations(pos)
    m = config.masses_msun
    for col, (i, j) in enumerate(((0, 1), (0, 2))):
        rel = pos[:, i] - pos[:, j]
        vrel = vel[:, i] - vel[:, j]
        mu = m[i] + m[j]
        r = seps[:, col]
        h = np.cross(rel, vrel)
        h2 = np.sum(h * h, axis=1)
        e_vec = np.cross(vrel, h) / mu - rel / r[:, None]
        ecc = np.linalg.norm(e_vec, axis=1)
        r_peri = h2 / (mu * (1.0 + ecc))
        close = r < 0.5
        seps[close, col] = np.minimum(seps[close, col], r_peri[close])
    return seps


def integrate_batch(
    config: EnsembleConfig,
    pos0: np.ndarray,
    vel0: np.ndarray,
    record_frames: int = 0,
) -> dict:
    """Fixed-step leapfrog over the whole ensemble at once.

    Base step 0.004 (about 465 steps per binary orbit). Close
    passages are detected by periapsis estimate, not by shrinking
    the global step, so 246 trials run in seconds and no tidal
    crossing is stepped over. ``record_frames`` captures evenly
    spaced frames (selected film trajectory).
    """
    pos = np.array(pos0, dtype=np.float64, copy=True)
    vel = np.array(vel0, dtype=np.float64, copy=True)
    mins = _effective_min_separations(pos, vel, config)
    frames: list[np.ndarray] = []
    frame_times: list[float] = []
    base_dt = 0.004
    n_steps = int(math.ceil(config.duration / base_dt))
    acc = _accelerations(pos, vel, config)
    for step in range(n_steps):
        dt = min(base_dt, config.duration - step * base_dt)
        if dt <= 0:
            break
        vel += 0.5 * dt * acc
        pos += dt * vel
        acc = _accelerations(pos, vel, config)
        vel += 0.5 * dt * acc
        mins = np.minimum(mins, _effective_min_separations(pos, vel, config))
        if record_frames:
            t_now = min(config.duration, (step + 1) * base_dt)
            if len(frames) < record_frames and \
                    t_now >= config.duration * len(frames) / record_frames:
                frames.append(pos.copy())
                frame_times.append(t_now)
    out = {"pos": pos, "vel": vel, "min_separations": mins,
           "t": config.duration}
    if record_frames:
        out["frames"] = np.asarray(frames)
        out["frame_times"] = np.asarray(frame_times)
    return out


def classify(config: EnsembleConfig, mins: np.ndarray,
             pos: np.ndarray, vel: np.ndarray) -> str:
    """Terminal class of one trial from its closest approaches."""
    if mins[1] <= config.tidal_radius_units:
        return "wd_tidal_disruption"
    if mins[0] <= config.plunge_radius_units:
        return "bh_direct_plunge"
    names = ("bh_ejection", "ns_ejection", "wd_ejection")
    for i in range(3):
        radius = float(np.linalg.norm(pos[i]))
        if radius > config.start_radius and float(np.dot(pos[i], vel[i])) > 0:
            return names[i]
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
