"""Orbit-event trigger actor: phase crossings drive audio and visual.

Rig v6 sonification unit. One tempo schedule maps film time to
simulated time through a speedup factor S(t) (simulated seconds per
film second). Each body carries a true orbital period, so its phase
in cycles is

    phi(t) = phi0 + integral_0^t S(tau) d tau / period_seconds

and its instantaneous repetition rate is S(t) / period_seconds. A
phase crossing (phi passing an integer plus the declared trigger
phase) is one orbit event. The bake emits every crossing while the
rate is in the drum regime as a single event list with one film
timestamp per event. The audio stem stamps a drum burst on that
timestamp and the runner blinks the beat-marker line on the frame
that contains it, so sound and picture share the same clock by
construction, not by later alignment. The marker is one radial
line in the orbital plane at the trigger phase, crossing every
orbit at the point where that body's beat is generated; the
segment centred on a body's orbit blinks slightly when the body
reaches the line. There is no whole-ring flash.

As S(t) ramps up, the same phase integral becomes the tone: the
audio voice is sin(2 pi phi(t)) with phi from this module, so drum
rate and final pitch are the same quantity at two speeds. Nothing
is retuned to a musical scale. If the periods are not exact integer
ratios, the final frequencies are not exact octaves, and the truth
summary states the cents offset instead of hiding it.

Tempo shape: hold at speedup_start, then a smoothstep blend in
log speedup to speedup_final, then hold. The smoothstep-log shape
matches sim_core.time_curves, so a timeline clock schedule with the
same knots (rate_yr_per_sec = speedup / seconds per year) and the
actor tempo describe the same film clock.

Display honesty: body sizes and orbit radii are display units
declared in the spec. Periods, phase, event times, rates and final
frequencies are the true values from the declared periods. When a
body's orbital rate passes what 30 fps can sample, the baked
dot_alpha fades the moon dot out and the orbit ring plus the
Lissajous figure carry the ratio; the phase itself never slows
down for the camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

SECONDS_PER_DAY = 86400.0

# Full-precision Galilean periods (JPL satellite ephemeris mean
# orbital periods, days). Specs must use these, not 3-decimal
# roundings: 1.769/3.551/7.155 d breaks the Laplace lock by
# -56.9 deg over a ~9,578-day film, while the full values hold it
# to ~5e-4 deg. Display cards may round; the bake may not.
GALILEAN_PERIODS_DAYS = {
    "Io": 1.769137786,
    "Europa": 3.551181041,
    "Ganymede": 7.15455296,
}

# 16-point Gauss-Legendre nodes/weights on [-1, 1] for the tempo
# integral. The integrand is smooth (smoothstep in log space), so
# one panel per tempo segment is accurate far below a millisecond
# of event time.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def _smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class TempoSchedule:
    """Speedup S(t): hold, smoothstep-log ramp, hold."""

    speedup_start: float
    speedup_final: float
    hold_until_sec: float
    ramp_end_sec: float

    def __post_init__(self) -> None:
        if self.speedup_start <= 0 or self.speedup_final <= 0:
            raise ValueError("tempo speedups must be positive")
        if self.hold_until_sec < 0:
            raise ValueError("tempo hold_until_sec must be >= 0")
        if self.ramp_end_sec <= self.hold_until_sec:
            raise ValueError(
                "tempo ramp_end_sec must exceed hold_until_sec")

    def speedup(self, t_sec: np.ndarray | float) -> np.ndarray:
        """Instantaneous speedup at film time(s) t_sec."""
        t = np.asarray(t_sec, dtype=np.float64)
        log_s = np.empty_like(t)
        log0 = math.log(self.speedup_start)
        log1 = math.log(self.speedup_final)
        hold = t <= self.hold_until_sec
        done = t >= self.ramp_end_sec
        mid = ~(hold | done)
        log_s[hold] = log0
        log_s[done] = log1
        if np.any(mid):
            u = ((t[mid] - self.hold_until_sec)
                 / (self.ramp_end_sec - self.hold_until_sec))
            log_s[mid] = log0 + (log1 - log0) * _smoothstep(u)
        return np.exp(log_s)

    def _integrate_segment(self, a: float, b: float) -> float:
        if b <= a:
            return 0.0
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        nodes = mid + half * _GL_NODES
        return float(half * np.dot(_GL_WEIGHTS, self.speedup(nodes)))

    def sim_seconds(self, t_sec: float) -> float:
        """Simulated seconds elapsed by film time t_sec.

        Hold segments integrate exactly; the ramp segment uses one
        Gauss panel (subdivided for long ramps). The full-ramp
        integral is cached on the instance.
        """
        t = float(t_sec)
        if t <= 0.0:
            return 0.0
        if t <= self.hold_until_sec:
            return self.speedup_start * t
        total = self.speedup_start * self.hold_until_sec
        if t <= self.ramp_end_sec:
            return total + self._integrate_ramp(
                self.hold_until_sec, t)
        ramp_total = getattr(self, "_ramp_integral", None)
        if ramp_total is None:
            ramp_total = self._integrate_ramp(
                self.hold_until_sec, self.ramp_end_sec)
            object.__setattr__(self, "_ramp_integral", ramp_total)
        return (total + ramp_total
                + self.speedup_final * (t - self.ramp_end_sec))

    def _integrate_ramp(self, a: float, b: float) -> float:
        # Subdivide so each Gauss panel spans at most 5 s of the
        # smoothstep-log ramp; accuracy is far below event-time
        # resolution at that panel size.
        n = max(1, int(math.ceil((b - a) / 5.0)))
        edges = np.linspace(a, b, n + 1)
        return sum(self._integrate_segment(float(x), float(y))
                   for x, y in zip(edges, edges[1:]))

    def sim_seconds_array(self, t_sec: np.ndarray) -> np.ndarray:
        """Vectorised sim_seconds over sorted film times.

        One Gauss panel per interval between consecutive times,
        with the tempo knots inserted as extra edges so no panel
        straddles a knot. Cumulative sum gives the integral at
        each requested time.
        """
        t = np.asarray(t_sec, dtype=np.float64)
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
        edges = list(t)
        for knot in (self.hold_until_sec, self.ramp_end_sec):
            if t[0] < knot < t[-1]:
                edges.append(float(knot))
        edges = np.unique(np.array(sorted(edges), dtype=np.float64))
        a, b = edges[:-1], edges[1:]
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        nodes = mid[:, None] + half[:, None] * _GL_NODES[None, :]
        panel = half * (self.speedup(nodes) @ _GL_WEIGHTS)
        cumulative = np.concatenate(
            [[self.sim_seconds(float(edges[0]))],
             self.sim_seconds(float(edges[0]))
             + np.cumsum(panel)])
        index = {float(v): i for i, v in enumerate(edges)}
        return np.array([cumulative[index[float(v)]] for v in t],
                        dtype=np.float64)

    def film_time_for_sim_seconds(self, target: float,
                                  duration_sec: float) -> float | None:
        """Invert sim_seconds by bisection. None past the film end."""
        if target < 0.0:
            return None
        if self.sim_seconds(duration_sec) < target:
            return None
        lo, hi = 0.0, float(duration_sec)
        # Newton steps on sim_seconds (derivative is speedup),
        # bracketed by bisection bounds so it cannot diverge.
        t = min(max(target / max(self.speedup_start, 1.0), lo), hi)
        for _ in range(60):
            value = self.sim_seconds(t)
            if abs(value - target) < 1e-3:
                break
            if value < target:
                lo = t
            else:
                hi = t
            step = (target - value) / float(self.speedup(t))
            candidate = t + step
            if not lo < candidate < hi:
                candidate = 0.5 * (lo + hi)
            if abs(candidate - t) < 1e-10:
                t = candidate
                break
            t = candidate
        return t


@dataclass(frozen=True)
class OrbitEventBody:
    name: str
    period_days: float
    orbit_radius_units: float
    radius_units: float
    color_hex: str
    phase0_cycles: float = 0.0
    mass_ratio_to_primary: float = 0.0

    @property
    def period_seconds(self) -> float:
        return float(self.period_days) * SECONDS_PER_DAY

    def rate_hz(self, tempo: TempoSchedule,
                t_sec: np.ndarray | float) -> np.ndarray:
        """Repetition rate (orbits per film second) at t_sec."""
        return tempo.speedup(t_sec) / self.period_seconds

    def phase_cycles(self, tempo: TempoSchedule,
                     t_sec: np.ndarray) -> np.ndarray:
        sim = tempo.sim_seconds_array(np.asarray(t_sec, dtype=float))
        return self.phase0_cycles + sim / self.period_seconds

    def final_freq_hz(self, tempo: TempoSchedule) -> float:
        return float(tempo.speedup_final) / self.period_seconds


@dataclass
class OrbitEvent:
    body: str
    body_index: int
    t_sec: float
    cycle: int
    rate_hz: float
    frame: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "orbit_phase_crossing",
            "body": self.body,
            "body_index": int(self.body_index),
            "t_sec": float(self.t_sec),
            "cycle": int(self.cycle),
            "rate_hz": float(self.rate_hz),
            "frame": int(self.frame),
        }


def find_phase_crossings(
    bodies: Sequence[OrbitEventBody],
    tempo: TempoSchedule,
    duration_sec: float,
    fps: int,
    trigger_phase_cycles: float = 0.0,
    drum_max_rate_hz: float = 24.0,
) -> list[OrbitEvent]:
    """Every phase crossing in the drum regime, one timestamp each.

    A crossing counts while the body's instantaneous rate is at or
    below drum_max_rate_hz. Past that rate the events merge into
    pitch and the tone voice carries them; stamping thousands of
    drum bursts would be noise, not information. The cutoff rate is
    declared in the spec and recorded in the truth summary.
    """
    events: list[OrbitEvent] = []
    sim_total = tempo.sim_seconds(duration_sec)
    for idx, body in enumerate(bodies):
        # phi(t) = phase0 + sim/period crosses trigger + n.
        first = math.floor(body.phase0_cycles - trigger_phase_cycles) + 1
        last = math.floor(
            body.phase0_cycles + sim_total / body.period_seconds
            - trigger_phase_cycles)
        for n in range(first, last + 1):
            target_sim = ((trigger_phase_cycles + n
                           - body.phase0_cycles)
                          * body.period_seconds)
            t_ev = tempo.film_time_for_sim_seconds(
                target_sim, duration_sec)
            if t_ev is None:
                continue
            rate = float(body.rate_hz(tempo, t_ev))
            if rate > drum_max_rate_hz:
                continue
            events.append(OrbitEvent(
                body=body.name, body_index=idx, t_sec=float(t_ev),
                cycle=int(n), rate_hz=rate,
                frame=int(math.floor(t_ev * fps))))
    events.sort(key=lambda ev: (ev.t_sec, ev.body_index))
    return events


def cents_offset(freq_hz: float, reference_hz: float) -> float:
    """Signed cents from reference to freq. 100 cents = semitone."""
    return 1200.0 * math.log2(float(freq_hz) / float(reference_hz))


def lissajous_points(
    body_x: OrbitEventBody,
    body_y: OrbitEventBody,
    tempo: TempoSchedule,
    n_points: int = 720,
) -> np.ndarray:
    """Lissajous figure for a body pair at the final tempo.

    x follows body_x phase, y follows body_y phase, parametrised
    over one period of the slower body at the final speedup. The
    frequency ratio is the true period ratio, so a near-2:1 pair
    draws a near-closed figure and the small gap is the same
    sharpness the ear hears. Points are unit-box [-1, 1] pairs;
    the HUD inset scales them.
    """
    slow = max(body_x.period_seconds, body_y.period_seconds)
    # Film-time span of one slow orbit at final speedup.
    span = slow / float(tempo.speedup_final)
    t = np.linspace(0.0, span, int(n_points), endpoint=False)
    # Phase from the pair's own phase0 so the figure's orientation
    # matches the bodies at the trigger direction.
    sim = tempo.speedup_final * t
    phi_x = body_x.phase0_cycles + sim / body_x.period_seconds
    phi_y = body_y.phase0_cycles + sim / body_y.period_seconds
    return np.column_stack([
        np.cos(2.0 * np.pi * phi_x),
        np.sin(2.0 * np.pi * phi_y),
    ])


@dataclass
class OrbitEventBake:
    names: list[str]                 # primary first, then bodies
    scene_xyz: np.ndarray            # (frames, bodies+1, 3)
    phase_cycles: np.ndarray         # (frames, bodies)
    rate_hz: np.ndarray              # (frames, bodies)
    speedup: np.ndarray              # (frames,)
    hit_strength: np.ndarray         # (frames, bodies) 0..1
    marker_line_xyz: np.ndarray      # (bodies, 2, 3) radial segments
    marker_blink: np.ndarray         # (frames, bodies) 0..1
    dot_alpha: np.ndarray            # (frames, bodies) 0..1
    lissajous_alpha: np.ndarray      # (frames,) 0..1
    events: list[OrbitEvent] = field(default_factory=list)
    truth: dict[str, Any] = field(default_factory=dict)


def _slug(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def bake_orbit_events(
    *,
    primary_name: str,
    bodies: Sequence[OrbitEventBody],
    tempo: TempoSchedule,
    t_sec: np.ndarray,
    fps: int,
    duration_sec: float,
    trigger_phase_cycles: float = 0.0,
    drum_max_rate_hz: float = 24.0,
    hit_decay_sec: float = 0.35,
    lissajous_pairs: Sequence[Sequence[str]] = (),
    lissajous_fade_start_sec: float | None = None,
    lissajous_fade_end_sec: float | None = None,
) -> OrbitEventBake:
    """Bake positions, phase, events and the beat-marker line.

    The primary sits at the barycenter offset of the declared mass
    ratios: primary_pos = -sum(m_i r_i) / (1 + sum m_i) in display
    units, moons at primary_pos + r_i. With real moon mass ratios
    the offset is sub-pixel; it is baked anyway so the camera lock
    target (the primary anchor) and the barycenter (origin) are
    both honest, and the truth summary states the offset size.
    """
    t_sec = np.asarray(t_sec, dtype=np.float64)
    n_frames = len(t_sec)
    if tempo.ramp_end_sec > duration_sec:
        raise ValueError(
            f"orbit tempo ramp_end_sec {tempo.ramp_end_sec:g} exceeds "
            f"film duration {duration_sec:g}")
    speedup = tempo.speedup(t_sec)
    sim = tempo.sim_seconds_array(t_sec)

    phase = np.empty((n_frames, len(bodies)), dtype=np.float64)
    rate = np.empty_like(phase)
    orbit_vec = np.zeros((n_frames, len(bodies), 3), dtype=np.float64)
    for i, body in enumerate(bodies):
        phase[:, i] = (body.phase0_cycles
                       + sim / body.period_seconds)
        rate[:, i] = speedup / body.period_seconds
        ang = 2.0 * np.pi * phase[:, i]
        orbit_vec[:, i, 0] = body.orbit_radius_units * np.cos(ang)
        orbit_vec[:, i, 1] = body.orbit_radius_units * np.sin(ang)

    mass = np.array([b.mass_ratio_to_primary for b in bodies],
                    dtype=np.float64)
    primary_pos = -(orbit_vec * mass[None, :, None]).sum(axis=1) \
        / (1.0 + float(mass.sum()))
    scene_xyz = np.empty((n_frames, len(bodies) + 1, 3),
                         dtype=np.float64)
    scene_xyz[:, 0, :] = primary_pos
    scene_xyz[:, 1:, :] = primary_pos[:, None, :] + orbit_vec

    events = find_phase_crossings(
        bodies, tempo, duration_sec, fps,
        trigger_phase_cycles=trigger_phase_cycles,
        drum_max_rate_hz=drum_max_rate_hz)

    # Hit / marker-blink strength: exponential decay from the most
    # recent event of the same body. The frame containing the event
    # reads near 1, so the line blink and the drum burst share a
    # timestamp. The runner maps this 0..1 envelope to a slight
    # alpha lift over the line's resting alpha, never a full flash.
    hit = np.zeros((n_frames, len(bodies)), dtype=np.float64)
    # A frame displays over [t, t + 1/fps), so age is measured to
    # the frame end: the frame containing the event flashes, even
    # though the event lands after that frame's start time.
    frame_end = t_sec + 1.0 / float(fps)
    for ev in events:
        age = frame_end - ev.t_sec
        live = (age > 0.0) & (age <= 4.0 * hit_decay_sec)
        if np.any(live):
            hit[live, ev.body_index] = np.maximum(
                hit[live, ev.body_index],
                np.exp(-age[live] / hit_decay_sec))

    # Beat-marker line: one radial line at the trigger phase. Each
    # body gets the collinear segment centred on its own orbit
    # crossing (the point where its beat is generated), so the
    # runner can blink only that segment while the segments still
    # read as a single line across all orbits. Slight z lift keeps
    # the line clear of the orbit-ring tubes.
    marker_angle = 2.0 * math.pi * float(trigger_phase_cycles)
    marker_dir = np.array([math.cos(marker_angle),
                           math.sin(marker_angle), 0.0])
    marker_line = np.empty((len(bodies), 2, 3), dtype=np.float64)
    for i, body in enumerate(bodies):
        half = min(0.45, max(0.28, 2.2 * body.radius_units))
        inner = max(0.05, body.orbit_radius_units - half)
        outer = body.orbit_radius_units + half
        marker_line[i, 0] = inner * marker_dir + [0.0, 0.0, 0.03]
        marker_line[i, 1] = outer * marker_dir + [0.0, 0.0, 0.03]
    marker_blink = hit.copy()

    # Dot alpha: full while the orbit rate is sampleable at fps,
    # fading to 0 as the rate passes fps/2 (Nyquist for the dot).
    # The ring stays; the dot would only strobe.
    log_rate = np.log(np.maximum(rate, 1e-9))
    lo, hi = math.log(max(fps / 8.0, 1.0)), math.log(fps / 2.0)
    dot_alpha = 1.0 - _smoothstep((log_rate - lo) / (hi - lo))

    fade_start = (tempo.hold_until_sec
                  if lissajous_fade_start_sec is None
                  else float(lissajous_fade_start_sec))
    fade_end = (tempo.ramp_end_sec
                if lissajous_fade_end_sec is None
                else float(lissajous_fade_end_sec))
    if fade_end <= fade_start:
        raise ValueError("lissajous fade end must exceed fade start")
    lissajous_alpha = _smoothstep(
        (t_sec - fade_start) / (fade_end - fade_start))

    # Truth summary: periods, final frequencies, ratios, cents
    # sharp against exact octaves of the slowest body, event
    # counts, Laplace angle at frame 0 when three bodies allow it.
    truth: dict[str, Any] = {
        "orbit_speedup_start": float(tempo.speedup_start),
        "orbit_speedup_final": float(tempo.speedup_final),
        "orbit_drum_max_rate_hz": float(drum_max_rate_hz),
        "orbit_drum_event_count": len(events),
        "orbit_marker_trigger_phase_cycles": float(
            trigger_phase_cycles),
        "orbit_marker_line_angle_deg": float(
            math.degrees(marker_angle) % 360.0),
        "orbit_barycenter_offset_units_max": float(
            np.max(np.linalg.norm(primary_pos, axis=1))),
        "orbit_sim_days_total": float(sim[-1] / SECONDS_PER_DAY)
        if n_frames else 0.0,
    }
    slowest = max(bodies, key=lambda b: b.period_days)
    f_slow = slowest.final_freq_hz(tempo)
    for body in bodies:
        key = _slug(body.name)
        freq = body.final_freq_hz(tempo)
        truth[f"{key}_period_days"] = float(body.period_days)
        truth[f"{key}_final_freq_hz"] = float(freq)
        truth[f"{key}_start_rate_hz"] = float(
            tempo.speedup_start / body.period_seconds)
        truth[f"{key}_drum_event_count"] = sum(
            1 for ev in events if ev.body == body.name)
        # Octave multiple nearest the true ratio to the slowest.
        ratio = freq / f_slow
        octave_mult = 2.0 ** round(math.log2(ratio)) if ratio > 0 else 1.0
        truth[f"{key}_freq_ratio_to_{_slug(slowest.name)}"] = float(ratio)
        truth[f"{key}_cents_sharp_vs_octave"] = float(
            cents_offset(freq, f_slow * octave_mult))
    if len(bodies) == 3:
        # Laplace angle lambda1 - 3 lambda2 + 2 lambda3 for bodies
        # ordered inner to outer; the resonance holds it near 180.
        # Evaluated on EVERY baked frame from the phase array, not
        # only at t=0: rounded periods (1.769/3.551/7.155 d) hold
        # 180 deg at frame 0 yet drift -56.9 deg over the Jupiter
        # film's ~9,578 simulated days, so a t=0-only check certifies
        # a lock the bake does not keep. Full-precision periods keep
        # the drift at the 1e-3 deg level; the truth record carries
        # start, end, drift and worst deviation so Gate A2 can claim
        # the lock across the whole film.
        order = sorted(range(len(bodies)),
                       key=lambda i: bodies[i].period_days)
        lap_cycles = (phase[:, order[0]]
                      - 3.0 * phase[:, order[1]]
                      + 2.0 * phase[:, order[2]])
        lap_deg = (lap_cycles % 1.0) * 360.0
        # Wrapped deviation from the 180 deg lock, in (-180, 180].
        deviation = (lap_deg - 180.0 + 180.0) % 360.0 - 180.0
        truth["laplace_angle_deg"] = float(lap_deg[0]) \
            if n_frames else 0.0
        truth["laplace_angle_deg_final"] = float(lap_deg[-1]) \
            if n_frames else 0.0
        truth["laplace_angle_drift_deg"] = float(
            deviation[-1] - deviation[0]) if n_frames else 0.0
        truth["laplace_angle_max_deviation_deg"] = float(
            np.max(np.abs(deviation))) if n_frames else 0.0
    by_name = {b.name: b for b in bodies}
    for pair in lissajous_pairs:
        if len(pair) != 2 or pair[0] not in by_name \
                or pair[1] not in by_name:
            raise ValueError(
                f"lissajous pair {list(pair)!r} must name two "
                f"bodies of the actor {sorted(by_name)}")
        bx, by = by_name[pair[0]], by_name[pair[1]]
        truth[f"lissajous_{_slug(pair[0])}_{_slug(pair[1])}_ratio"] = \
            float(by.period_seconds / bx.period_seconds)

    return OrbitEventBake(
        names=[primary_name] + [b.name for b in bodies],
        scene_xyz=scene_xyz,
        phase_cycles=phase,
        rate_hz=rate,
        speedup=speedup,
        hit_strength=hit,
        marker_line_xyz=marker_line,
        marker_blink=marker_blink,
        dot_alpha=np.asarray(dot_alpha, dtype=np.float64),
        lissajous_alpha=np.asarray(lissajous_alpha, dtype=np.float64),
        events=events,
        truth=truth,
    )


def bodies_from_decl(decl_bodies: Sequence[Mapping[str, Any]],
                     ) -> list[OrbitEventBody]:
    return [OrbitEventBody(
        name=str(b["name"]),
        period_days=float(b["period_days"]),
        orbit_radius_units=float(b["orbit_radius_units"]),
        radius_units=float(b["radius_units"]),
        color_hex=str(b["color_hex"]),
        phase0_cycles=float(b.get("phase0_cycles", 0.0)),
        mass_ratio_to_primary=float(
            b.get("mass_ratio_to_primary", 0.0)),
    ) for b in decl_bodies]


def tempo_from_decl(decl: Mapping[str, Any]) -> TempoSchedule:
    return TempoSchedule(
        speedup_start=float(decl["speedup_start"]),
        speedup_final=float(decl["speedup_final"]),
        hold_until_sec=float(decl["hold_until_sec"]),
        ramp_end_sec=float(decl["ramp_end_sec"]),
    )
