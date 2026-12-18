"""Rig v6 Phase 1 camera shot design: named shots compile to keyframes.

Authors name a shot, a hero, and how large the hero should be on screen
(fill_frac, the hero extent diameter as a fraction of frame width). This
module solves camera distance from that size and compiles the shot into
5 to 9 ContinuousOrbitRig keyframes. Raw keyframes stay valid in the
schema. They just stop being the language new films are written in.

Numbers come from the Carbon v6 plan Phase 1, the camera brainstorm, and
the Phase 1 synthesis. Where they conflict, the synthesis wins, then the
proof films. Two conflicts worth naming:

- Hero size is a fraction of frame width, 0.38 to 0.72 at frame 0. The
  brainstorm sized heroes by frame height. On a 1080x1920 frame that
  overflows the card safe window, so width is the unit here.
- home_anchor_horizon_widening zoom floor is 4.0x, not the Carbon table
  4.5x. The Carbon proof film for that shot pulls back 4.2x. A floor the
  proof fails is a wrong floor.

screen_uv follows the rig convention: u and v are fractions of frame
width and height measured from the top left. Card 1 sits at the top
(v 0.10 to 0.24). Cards 2 to 5 sit at the bottom (v 0.61 to 0.79). The
open window between them is v 0.19 to 0.60, and the Reels icon stack
takes x above 0.824 for v above 0.48. Framing targets a rule of thirds
point, then clamps so the hero disc stays clear of the cards and the
icon stack. Card clearance beats thirds when both cannot hold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

# Card safe window, fractions of the 1080x1920 frame.
CARD1_BOTTOM_V = 460.0 / 1920.0
OPEN_TOP_V = 360.0 / 1920.0
OPEN_BOTTOM_V = 1160.0 / 1920.0
ICON_STACK_LEFT_U = 890.0 / 1080.0
ICON_STACK_TOP_V = 920.0 / 1920.0

HERO_FILL_MIN = 0.38
HERO_FILL_MAX = 0.72
CRUISE_DEX_CAP = 0.55
CARD_DEX_CAP = 0.08
ANGULAR_CAP_DEG_S = 12.0
DRIFT_FLOOR_DEG_S = 1.5
DWELL_MIN_SEC = 1.5
DWELL_MAX_SEC = 2.5
TOP_DOWN_DEG = 60.0

CARD_BOUNDARY_U = (0.0, 0.16, 0.21, 0.36, 0.41, 0.56, 0.61, 0.76, 0.82, 0.98, 1.0)
# Five-card read windows in u (fraction of duration). The card-read dex
# cap binds every keyframe segment that overlaps one of these windows,
# not only the hook/Card 5 dwell segments: a cruise segment runs under
# Cards 2 to 4 while the viewer is reading them. Segments that sit
# wholly in a card gap (for example the compiled u 0.76 to 0.82 knot
# segment) keep the cruise cap.
CARD_WINDOWS_U = ((0.0, 0.16), (0.21, 0.36), (0.41, 0.56), (0.61, 0.76), (0.82, 0.98))
KNOT_U = (0.0, None, 0.36, 0.56, 0.76, 0.82, 1.0)  # None is the dwell end

# Foreground edge rule: these hero/awe presets must declare a
# foreground_element (the ring edge, horizon, trail or other element
# crossing the frame edge) or a foreground_none_reason. A bare hero on
# empty space is the flat look the rule exists to stop.
FOREGROUND_REQUIRED_PRESETS = frozenset(
    {
        "periapsis_skim_to_system_reveal",
        "home_anchor_horizon_widening",
        "observer_sky_to_space_handoff",
    }
)


def _declared(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def segment_overlaps_card_window(u_start: float, u_end: float) -> bool:
    """True when the u segment [u_start, u_end] overlaps a card window.

    Touching a boundary does not count: the compiled u 0.76 to 0.82
    segment sits in the Card 4 to Card 5 gap and stays cruise-capped.
    """
    eps = 1e-9
    return any(u_start < w_end - eps and u_end > w_start + eps for w_start, w_end in CARD_WINDOWS_U)


@dataclass(frozen=True)
class ShotPreset:
    name: str
    zoom_curve: str
    zoom_floor: float
    zoom_default: float
    fill_default: float
    fill_band: tuple[float, float]
    elev_start: float
    elev_mid: float
    elev_end: float
    elev_band: tuple[float, float]
    lens_mm: float
    lens_band: tuple[float, float]
    orbit_deg: float
    azim_start_deg: float
    direction: str  # pullback, push_pull, loop, stepped
    symmetric: bool = False
    orbit_floor_deg: float = 0.0


SHOT_PRESETS: dict[str, ShotPreset] = {
    p.name: p
    for p in (
        ShotPreset(
            name="periapsis_skim_to_system_reveal",
            zoom_curve="periapsis_hyperbolic",
            zoom_floor=4.0,
            zoom_default=4.8,
            fill_default=0.58,
            fill_band=(0.50, 0.66),
            elev_start=15.0,
            elev_mid=28.0,
            elev_end=32.0,
            elev_band=(10.0, 36.0),
            lens_mm=35.0,
            lens_band=(28.0, 45.0),
            orbit_deg=90.0,
            azim_start_deg=-45.0,
            direction="pullback",
        ),
        ShotPreset(
            name="scale_engulf_pullback",
            zoom_curve="stepped_rung_log",
            zoom_floor=6.0,
            zoom_default=12.0,
            fill_default=0.58,
            fill_band=(0.52, 0.65),
            elev_start=20.0,
            elev_mid=22.0,
            elev_end=24.0,
            elev_band=(12.0, 30.0),
            lens_mm=70.0,
            lens_band=(55.0, 100.0),
            orbit_deg=70.0,
            azim_start_deg=-35.0,
            direction="stepped",
            symmetric=True,
        ),
        ShotPreset(
            name="home_anchor_horizon_widening",
            zoom_curve="log_exp_cruise",
            zoom_floor=4.0,
            zoom_default=5.0,
            fill_default=0.60,
            fill_band=(0.54, 0.68),
            elev_start=28.0,
            elev_mid=32.0,
            elev_end=34.0,
            elev_band=(20.0, 40.0),
            lens_mm=28.0,
            lens_band=(24.0, 35.0),
            orbit_deg=80.0,
            azim_start_deg=-70.0,
            direction="pullback",
        ),
        ShotPreset(
            name="oblique_cutaway_orbit",
            zoom_curve="log_exp_cruise",
            zoom_floor=1.55,
            zoom_default=1.65,
            fill_default=0.63,
            fill_band=(0.58, 0.68),
            elev_start=28.0,
            elev_mid=32.0,
            elev_end=30.0,
            elev_band=(18.0, 45.0),
            lens_mm=50.0,
            lens_band=(40.0, 60.0),
            orbit_deg=75.0,
            azim_start_deg=40.0,
            direction="push_pull",
            symmetric=True,
            orbit_floor_deg=65.0,
        ),
        ShotPreset(
            name="impact_corotating_lock",
            zoom_curve="log_exp_cruise",
            zoom_floor=1.8,
            zoom_default=2.2,
            fill_default=0.55,
            fill_band=(0.46, 0.64),
            elev_start=20.0,
            elev_mid=24.0,
            elev_end=20.0,
            elev_band=(12.0, 32.0),
            lens_mm=45.0,
            lens_band=(35.0, 55.0),
            orbit_deg=70.0,
            azim_start_deg=-50.0,
            direction="loop",
        ),
        # Sonification unit: the camera starts over the orbital
        # plane (82 deg, the whole system readable as rings and
        # phase), then tilts down to a side view (8 deg, circular
        # motion reading as a wave) while tracking the locked
        # primary/barycentre anchor. Push-pull distance keeps the
        # system large through the tilt. Elevation over 60 deg
        # still needs the spec's top_down_reason: the preset names
        # the move, the film states why the plane view opens it.
        ShotPreset(
            name="top_down_to_side_tracking",
            zoom_curve="log_exp_cruise",
            zoom_floor=1.5,
            zoom_default=1.7,
            fill_default=0.62,
            fill_band=(0.56, 0.68),
            elev_start=82.0,
            elev_mid=30.0,
            elev_end=8.0,
            elev_band=(5.0, 86.0),
            lens_mm=40.0,
            lens_band=(32.0, 55.0),
            orbit_deg=72.0,
            azim_start_deg=-40.0,
            direction="push_pull",
            symmetric=True,
            orbit_floor_deg=60.0,
        ),
        ShotPreset(
            name="observer_sky_to_space_handoff",
            zoom_curve="log_exp_cruise",
            zoom_floor=3.2,
            zoom_default=4.2,
            fill_default=0.64,
            fill_band=(0.58, 0.70),
            elev_start=18.0,
            elev_mid=20.0,
            elev_end=22.0,
            elev_band=(10.0, 32.0),
            lens_mm=40.0,
            lens_band=(32.0, 55.0),
            orbit_deg=65.0,
            azim_start_deg=-60.0,
            direction="pullback",
        ),
    )
}

SHOT_NAMES = tuple(SHOT_PRESETS)
ZOOM_CURVES = ("log_exp_cruise", "periapsis_hyperbolic", "stepped_rung_log")


def fov_x_deg_from_lens(lens_mm: float, sensor_width_mm: float = 36.0) -> float:
    """Horizontal field of view for a lens on the 36 mm sensor, HORIZONTAL fit."""
    return math.degrees(2.0 * math.atan((sensor_width_mm * 0.5) / float(lens_mm)))


def solve_distance(hero_radius_units: float, fill_frac: float, fov_x_deg: float) -> float:
    """Distance so the hero extent diameter fills fill_frac of frame width.

    hero_radius_units is the extent radius, rings included where the film
    draws rings. Diameter on screen is 2R / (2 * dist * tan(fov_x / 2)).
    """
    if hero_radius_units <= 0.0:
        raise ValueError("hero_radius_units must be positive")
    if not 0.0 < fill_frac <= 1.0:
        raise ValueError(f"fill_frac must be in (0, 1], got {fill_frac}")
    return float(hero_radius_units) / (float(fill_frac) * math.tan(math.radians(fov_x_deg) * 0.5))


def fill_frac_at(hero_radius_units: float, dist: float, fov_x_deg: float) -> float:
    """Hero extent diameter as a fraction of frame width at a distance."""
    return float(hero_radius_units) / (float(dist) * math.tan(math.radians(fov_x_deg) * 0.5))


def group_span_framing(
    subjects: list[tuple[float, float, float]],
    fill_frac: float,
    fov_x_deg: float,
    resolution: tuple[int, int] = (1080, 1920),
) -> dict[str, Any]:
    """Frame a group of subjects as one span (render polish, Dec 17).

    subjects are (x, y, radius) in scene units in the plane facing
    the camera at the target depth, x right and y up from the shot
    target. Four stacked moon systems are the proof case: no single
    hero disc describes the framing, the span of all four does.

    Returns the solved distance so the group span (the larger of
    the width span as a fraction of frame width and the height span
    as a fraction of frame height, each at fill_frac) fits, plus
    the centroid offset and span radii. The caller shifts screen_uv
    by the centroid so the group, not the target point, lands on
    the framing point. Height binds first on portrait frames for a
    vertical stack, which is the four-systems layout.
    """
    if len(subjects) < 2:
        raise ValueError("group_span_framing needs at least two subjects")
    if not 0.0 < fill_frac <= 1.0:
        raise ValueError(f"fill_frac must be in (0, 1], got {fill_frac}")
    width, height = float(resolution[0]), float(resolution[1])
    x_lo = min(x - r for x, _y, r in subjects)
    x_hi = max(x + r for x, _y, r in subjects)
    y_lo = min(y - r for _x, y, r in subjects)
    y_hi = max(y + r for _x, y, r in subjects)
    span_x = x_hi - x_lo
    span_y = y_hi - y_lo
    if span_x <= 0.0 or span_y <= 0.0:
        raise ValueError("group span must be positive on both axes")
    tan_hx = math.tan(math.radians(float(fov_x_deg)) * 0.5)
    tan_hy = tan_hx * height / width
    # Span fraction of frame width is span_x / (2 * dist * tan_hx);
    # of frame height, span_y / (2 * dist * tan_hy). Solve both,
    # take the farther distance so neither axis overflows.
    dist_x = span_x / (2.0 * fill_frac * tan_hx)
    dist_y = span_y / (2.0 * fill_frac * tan_hy)
    dist = max(dist_x, dist_y)
    return {
        "dist": dist,
        "centroid": ((x_lo + x_hi) * 0.5, (y_lo + y_hi) * 0.5),
        "span_x": span_x,
        "span_y": span_y,
        "span_radius_units": max(span_x, span_y * width / height) * 0.5,
        "binding_axis": "x" if dist_x >= dist_y else "y",
        "fill_x": span_x / (2.0 * dist * tan_hx),
        "fill_y": span_y / (2.0 * dist * tan_hy),
    }


def card_aware_screen_uv(
    fill_frac: float,
    phase: str,
    handedness: str = "left",
    symmetric: bool = False,
    resolution: tuple[int, int] = (1080, 1920),
) -> tuple[float, float]:
    """Thirds placement clamped clear of cards and the Reels icon stack.

    phase is "hook" at frame 0 (Card 1 on top, no bottom card yet) or
    "open" after that (bottom cards up, subject in the open window).
    A hero too large to fit the window, such as a cutaway push-in that
    crops the globe on purpose, centers on the window instead.
    """
    width, height = float(resolution[0]), float(resolution[1])
    r_u = float(fill_frac) * 0.5
    r_v = float(fill_frac) * width / (2.0 * height)
    if symmetric:
        target_u = 0.47
    elif handedness == "right":
        target_u = 0.62
    else:
        target_u = 0.38
    if phase == "hook":
        target_v = 0.44
        v_lo, v_hi = CARD1_BOTTOM_V + 0.02 + r_v, 0.96 - r_v
    else:
        target_v = 0.46
        v_lo, v_hi = OPEN_TOP_V + r_v, OPEN_BOTTOM_V - r_v
    v = target_v if v_lo > v_hi else min(max(target_v, v_lo), v_hi)
    if phase == "hook":
        # The icon stack only bites where the disc reaches its rows.
        u_hi = 0.98 - r_u
        if v + r_v > ICON_STACK_TOP_V:
            u_hi = min(u_hi, ICON_STACK_LEFT_U - r_u)
    else:
        u_hi = ICON_STACK_LEFT_U - r_u
    u_lo = 0.02 + r_u
    if u_lo > u_hi:
        # Disc too wide to clear the icon stack and the left edge at
        # once (fill over about 0.80 in the open window, as at a
        # periapsis dip). The thirds target then clips the disc at
        # the frame edge (spin-race Jupiter r=410 px at u=410 px on
        # the Mac). Centre the disc in the frame instead: icon-stack
        # overlap is the lesser fault, and a disc up to fill 1.0
        # stays inside both frame edges.
        u = min(max(0.5, r_u), 1.0 - r_u) if r_u < 0.5 else 0.5
    else:
        u = min(max(target_u, u_lo), u_hi)
    return (round(u, 4), round(v, 4))


def log_exp_cruise_g(u: float, dwell_u: float) -> float:
    """Fraction of total log zoom done at u. Holds, cruises, holds.

    Distance holds through the hook dwell and the final Card 5 window
    (u 0.82 to 1.0). Between them the log distance rate is constant.
    Azimuth keeps drifting during the holds, so frames never freeze.
    """
    if u <= dwell_u:
        return 0.0
    if u >= 0.82:
        return 1.0
    return (u - dwell_u) / (0.82 - dwell_u)


def periapsis_hyperbolic_dist(
    t_sec: float,
    dist_start: float,
    zoom_ratio: float,
    duration_sec: float,
    periapsis_u: float = 0.08,
) -> float:
    """D(t) = Dmin * sqrt(1 + ((t - tp) / tau)^2), pinned at both ends.

    D(0) is dist_start and D(duration) is dist_start * zoom_ratio. Tau
    and Dmin follow from those two pins. Closest approach tp must sit
    early enough for the widening leg to reach the zoom: tp under
    duration / (zoom_ratio + 1). The dip depth is whatever the pins
    give, about 1.1x at the default tp.
    """
    tp = float(periapsis_u) * float(duration_sec)
    span = float(duration_sec) - tp
    denom = span * span - zoom_ratio * zoom_ratio * tp * tp
    if denom <= 0.0:
        raise ValueError(
            f"periapsis_u {periapsis_u} too late for zoom {zoom_ratio}x: "
            f"want periapsis_u under {1.0 / (zoom_ratio + 1.0):.3f}"
        )
    inv_tau2 = (zoom_ratio * zoom_ratio - 1.0) / denom
    d_min = float(dist_start) / math.sqrt(1.0 + tp * tp * inv_tau2)
    return d_min * math.sqrt(1.0 + (float(t_sec) - tp) ** 2 * inv_tau2)


def stepped_rung_distances(
    rung_radii: list[float], fill_frac: float, fov_x_deg: float
) -> list[float]:
    """Per-rung camera distance so each rung fills fill_frac of frame width."""
    return [solve_distance(r, fill_frac, fov_x_deg) for r in rung_radii]


@dataclass
class CompiledShot:
    preset: str
    zoom_curve: str
    lens_mm: float
    fov_x_deg: float
    keyframes: list[dict[str, Any]]
    metrics: dict[str, Any] = field(default_factory=dict)


def _elev_at(u: float, start: float, mid: float, end: float) -> float:
    # Cosine blend start to mid by u 0.56, then mid to end.
    if u <= 0.56:
        w = 0.5 - 0.5 * math.cos(math.pi * u / 0.56)
        return start + (mid - start) * w
    w = 0.5 - 0.5 * math.cos(math.pi * (u - 0.56) / 0.44)
    return mid + (end - mid) * w


def _resolved(shot: Mapping[str, Any], duration_sec: float) -> dict[str, Any]:
    preset = SHOT_PRESETS[str(shot["preset"])]
    dwell = float(2.0 if shot.get("dwell_sec") is None else shot["dwell_sec"])
    orbit = shot.get("orbit_deg")
    if orbit is None:
        # Default sweep keeps azimuth drift at or above the floor for the
        # whole film, including the distance dwell windows.
        orbit = max(preset.orbit_deg, 1.6 * float(duration_sec))
    return {
        "preset": preset,
        "hero": str(shot["hero"]),
        "zoom_curve": str(shot.get("zoom_curve") or preset.zoom_curve),
        "zoom_ratio": float(preset.zoom_default if shot.get("zoom_ratio") is None else shot["zoom_ratio"]),
        "fill_frac": float(preset.fill_default if shot.get("fill_frac") is None else shot["fill_frac"]),
        "hero_radius_units": shot.get("hero_radius_units"),
        "rung_radii": [float(r) for r in (shot.get("rung_radii") or [])],
        "orbit_deg": float(orbit),
        "azim_start_deg": float(
            preset.azim_start_deg if shot.get("azim_start_deg") is None else shot["azim_start_deg"]
        ),
        "elev_start_deg": float(
            preset.elev_start if shot.get("elev_start_deg") is None else shot["elev_start_deg"]
        ),
        "elev_end_deg": float(
            preset.elev_end if shot.get("elev_end_deg") is None else shot["elev_end_deg"]
        ),
        "handedness": str(shot.get("handedness") or "left"),
        "dwell_sec": dwell,
        "periapsis_u": float(0.08 if shot.get("periapsis_u") is None else shot["periapsis_u"]),
        "top_down_reason": shot.get("top_down_reason"),
        "foreground_element": shot.get("foreground_element"),
        "foreground_none_reason": shot.get("foreground_none_reason"),
        # Render polish (Dec 17): animated FOV, authored roll, and
        # group-span subjects. All opt-in; absent fields compile to
        # exactly the pre-polish keyframes.
        "fov_start_deg": shot.get("fov_start_deg"),
        "fov_end_deg": shot.get("fov_end_deg"),
        "roll_start_deg": float(shot.get("roll_start_deg") or 0.0),
        "roll_end_deg": float(shot.get("roll_end_deg") or 0.0),
        "group_subjects": [
            (float(s[0]), float(s[1]), float(s[2]))
            for s in (shot.get("group_subjects") or [])
        ],
    }


def compile_shot(
    shot: Mapping[str, Any],
    duration_sec: float,
    resolution: tuple[int, int] = (1080, 1920),
    lens_mm: float | None = None,
    fov_x_deg: float | None = None,
) -> CompiledShot:
    """Compile a declarative shot block into camera keyframes.

    Raises ValueError on any contract break: zoom under the preset floor,
    hero fill outside its band, elevation outside its band, zoom or
    angular rate over cap (card-read cap on segments overlapping a card
    window), dwell outside 1.5 to 2.5 s, lens outside the preset band,
    or a foreground-required preset with neither foreground_element nor
    foreground_none_reason declared. The gate re-checks the same
    contract on the keyframes.
    """
    if str(shot.get("preset")) not in SHOT_PRESETS:
        raise ValueError(f"unknown camera shot preset {shot.get('preset')!r}, want one of {SHOT_NAMES}")
    r = _resolved(shot, duration_sec)
    preset: ShotPreset = r["preset"]
    if preset.name in FOREGROUND_REQUIRED_PRESETS and not (
        _declared(r["foreground_element"]) or _declared(r["foreground_none_reason"])
    ):
        raise ValueError(
            f"shot {preset.name} requires foreground_element or "
            "foreground_none_reason (foreground edge rule)"
        )
    if r["zoom_curve"] not in ZOOM_CURVES:
        raise ValueError(f"unknown zoom_curve {r['zoom_curve']!r}, want one of {ZOOM_CURVES}")
    if not DWELL_MIN_SEC <= r["dwell_sec"] <= DWELL_MAX_SEC:
        raise ValueError(
            f"shot dwell_sec {r['dwell_sec']} outside {DWELL_MIN_SEC} to {DWELL_MAX_SEC} s"
        )
    lens = float(preset.lens_mm if lens_mm is None else lens_mm)
    fov_x = float(fov_x_deg) if fov_x_deg is not None else fov_x_deg_from_lens(lens)
    # Animated FOV: both ends authored or neither. The frame-0 FOV
    # is the framing FOV (hero fill solves against it); the end FOV
    # widens or tightens the reveal without moving the camera.
    fov_start = r["fov_start_deg"]
    fov_end = r["fov_end_deg"]
    if (fov_start is None) != (fov_end is None):
        raise ValueError("shot fov_start_deg and fov_end_deg must be authored together")
    if fov_start is not None:
        fov_start, fov_end = float(fov_start), float(fov_end)
        for _f in (fov_start, fov_end):
            if not 10.0 <= _f <= 90.0:
                raise ValueError(f"shot animated FOV {_f} deg outside 10 to 90 deg")
        fov_x = fov_start
    roll_start, roll_end = r["roll_start_deg"], r["roll_end_deg"]
    if abs(roll_start) > 45.0 or abs(roll_end) > 45.0:
        raise ValueError("shot authored roll outside -45 to 45 deg")
    group = None
    if r["group_subjects"]:
        group = group_span_framing(
            r["group_subjects"], r["fill_frac"], fov_x, resolution=resolution
        )
    duration = float(duration_sec)
    dwell_u = min(r["dwell_sec"] / duration, 0.16)
    sign = -1.0 if r["handedness"] == "right" else 1.0

    # Distance at each knot time.
    if r["zoom_curve"] == "stepped_rung_log":
        radii = r["rung_radii"]
        if not radii:
            base = r["hero_radius_units"]
            if base is None:
                raise ValueError(
                    "stepped_rung_log needs rung_radii or hero_radius_units to derive rungs"
                )
            n = 5
            radii = [float(base) * r["zoom_ratio"] ** (k / (n - 1)) for k in range(n)]
        if len(radii) < 2 or any(b <= a for a, b in zip(radii, radii[1:])):
            raise ValueError("rung_radii must be at least two strictly increasing radii")
        rung_dists = stepped_rung_distances(radii, r["fill_frac"], fov_x)
        seg = duration / len(radii)
        times: list[float] = []
        dists: list[float] = []
        for k, d in enumerate(rung_dists):
            times.append(k * seg)
            dists.append(d)
            times.append(duration if k == len(rung_dists) - 1 else (k + 0.6) * seg)
            dists.append(d)
        hero_radius = float(radii[0])
        dist_start = rung_dists[0]
    else:
        if r["hero_radius_units"] is None and group is None:
            raise ValueError(
                f"shot {preset.name} needs hero_radius_units (hero extent radius in scene units)"
            )
        hero_radius = float(r["hero_radius_units"] or group["span_radius_units"])
        dist_start = solve_distance(hero_radius, r["fill_frac"], fov_x)
        if group is not None:
            # Group span is the hero: distance and fill solve
            # against the span, not the single named body.
            hero_radius = float(group["span_radius_units"])
            dist_start = float(group["dist"])
        knot_u = [dwell_u if u is None else u for u in KNOT_U]
        if r["zoom_curve"] == "periapsis_hyperbolic":
            knot_u[1] = r["periapsis_u"]
        times = [u * duration for u in knot_u]
        zoom = r["zoom_ratio"]
        if preset.direction == "push_pull":
            end_ratio = r["fill_frac"] / 0.54  # settle at 0.54 width for Card 5
            # Closest approach caps hero fill at 0.90 of frame width.
            # The uncapped 1/zoom ratio at the preset defaults
            # (fill 0.63, zoom 1.65) puts fill at 1.04, so the globe
            # disc clips both frame edges for hundreds of frames
            # (inside-europa-ocean 327, gravity-no-down-prem-earth
            # 222 on the Mac). The cap keeps the push-in dramatic
            # and inside the frame; max/min zoom still clears the
            # preset floor via the end_ratio settle.
            closest_ratio = max(1.0 / zoom, r["fill_frac"] / 0.90)
            ratios = [1.0, 1.0, 1.0 / 1.25, closest_ratio,
                      math.sqrt(end_ratio * closest_ratio), end_ratio, end_ratio]
            dists = [dist_start * x for x in ratios]
        elif preset.direction == "loop":
            ratios = [1.0, 1.0, 1.0 / 1.45, 1.0 / (zoom * 0.86), 1.0 / zoom, 1.0 / 1.6, 1.0]
            dists = [dist_start * x for x in ratios]
        elif r["zoom_curve"] == "periapsis_hyperbolic":
            dists = [
                periapsis_hyperbolic_dist(t, dist_start, zoom, duration, r["periapsis_u"])
                for t in times
            ]
        else:
            dists = [
                dist_start * zoom ** log_exp_cruise_g(u, dwell_u) for u in knot_u
            ]

    elev_mid = preset.elev_mid
    if r["elev_start_deg"] != preset.elev_start or r["elev_end_deg"] != preset.elev_end:
        elev_mid = 0.5 * (r["elev_start_deg"] + r["elev_end_deg"]) + (
            preset.elev_mid - 0.5 * (preset.elev_start + preset.elev_end)
        )
    keyframes: list[dict[str, Any]] = []
    for t, dist in zip(times, dists):
        u = t / duration
        fill_here = fill_frac_at(hero_radius, dist, fov_x)
        uv = card_aware_screen_uv(
            min(fill_here, 1.2),
            "hook" if t == 0.0 else "open",
            handedness=r["handedness"],
            symmetric=preset.symmetric,
            resolution=resolution,
        )
        if group is not None:
            # Shift the framing point by the group centroid so the
            # span centres on the card-aware point, not the target.
            cx, cy = group["centroid"]
            half_w = float(dist) * math.tan(math.radians(fov_x) * 0.5)
            half_h = half_w * float(resolution[1]) / float(resolution[0])
            uv = (
                round(min(0.95, max(0.05, uv[0] - cx / (2.0 * half_w))), 4),
                round(min(0.95, max(0.05, uv[1] + cy / (2.0 * half_h))), 4),
            )
        kf: dict[str, Any] = {
            "t_sec": round(float(t), 4),
            "dist": round(float(dist), 6),
            "elev_deg": round(_elev_at(u, r["elev_start_deg"], elev_mid, r["elev_end_deg"]), 4),
            "azim_deg": round(r["azim_start_deg"] + sign * r["orbit_deg"] * u, 4),
            "target": r["hero"],
            "screen_uv": uv,
        }
        if fov_start is not None:
            # Log-tan interpolation on the cruise clock: FOV holds
            # through the hook dwell and Card 5, moves between.
            g = log_exp_cruise_g(u, dwell_u)
            tan_h = math.exp(
                (1.0 - g) * math.log(math.tan(math.radians(fov_start) * 0.5))
                + g * math.log(math.tan(math.radians(fov_end) * 0.5))
            )
            kf["fov_x_deg"] = round(math.degrees(2.0 * math.atan(tan_h)), 4)
        if roll_start or roll_end:
            w = 0.5 - 0.5 * math.cos(math.pi * u)
            kf["roll_deg"] = round(roll_start + (roll_end - roll_start) * w, 4)
        keyframes.append(kf)

    if preset.direction == "loop" and keyframes:
        # Loop closure includes framing: the last keyframe reuses the
        # frame-0 screen_uv, not the open-window uv, so a seamless
        # loop's camera position closes exactly when dist, elevation
        # and azimuth (orbit a whole number of turns) also close.
        # The hook/open uv difference alone left a 0.08-unit seam.
        keyframes[-1]["screen_uv"] = keyframes[0]["screen_uv"]

    errors = check_shot_keyframes(
        preset.name,
        keyframes,
        duration_sec=duration,
        hero_radius_units=hero_radius,
        fov_x_deg=fov_x,
        lens_mm=lens,
        top_down_reason=r["top_down_reason"],
        resolution=resolution,
        zoom_curve=r["zoom_curve"],
        foreground_element=r["foreground_element"],
        foreground_none_reason=r["foreground_none_reason"],
    )
    if errors:
        raise ValueError("shot compile failed: " + "; ".join(errors))
    metrics = shot_metrics(keyframes, duration, hero_radius, fov_x)
    metrics.update(
        {
            "preset": preset.name,
            "zoom_curve": r["zoom_curve"],
            "lens_mm": lens,
            "fill_frac_frame0": round(fill_frac_at(hero_radius, dists[0], fov_x), 4),
            "dist_start": round(dists[0], 4),
            "dist_end": round(dists[-1], 4),
            "foreground_element": r["foreground_element"],
            "foreground_none_reason": r["foreground_none_reason"],
            "fov_start_deg": fov_start,
            "fov_end_deg": fov_end,
            "roll_start_deg": roll_start,
            "roll_end_deg": roll_end,
            "group_span": (
                {
                    "subjects": len(r["group_subjects"]),
                    "span_x": round(float(group["span_x"]), 4),
                    "span_y": round(float(group["span_y"]), 4),
                    "binding_axis": group["binding_axis"],
                    "fill_x": round(float(group["fill_x"]), 4),
                    "fill_y": round(float(group["fill_y"]), 4),
                }
                if group is not None
                else None
            ),
        }
    )
    return CompiledShot(
        preset=preset.name,
        zoom_curve=r["zoom_curve"],
        lens_mm=lens,
        fov_x_deg=fov_x,
        keyframes=keyframes,
        metrics=metrics,
    )


def shot_metrics(
    keyframes: list[Mapping[str, Any]],
    duration_sec: float,
    hero_radius_units: float,
    fov_x_deg: float,
) -> dict[str, Any]:
    dists = [float(k["dist"]) for k in keyframes]
    dex_rates: list[float] = []
    ang_rates: list[float] = []
    for a, b in zip(keyframes, keyframes[1:]):
        dt = max(float(b["t_sec"]) - float(a["t_sec"]), 1e-9)
        dex_rates.append(abs(math.log10(float(b["dist"]) / float(a["dist"]))) / dt)
        ang_rates.append(
            math.hypot(float(b["azim_deg"]) - float(a["azim_deg"]),
                       float(b["elev_deg"]) - float(a["elev_deg"])) / dt
        )
    return {
        "keyframe_count": len(keyframes),
        "zoom_ratio": round(max(dists) / min(dists), 4),
        "zoom_ratio_end_start": round(dists[-1] / dists[0], 4),
        "max_dex_per_sec": round(max(dex_rates), 5),
        "max_angular_deg_per_sec": round(max(ang_rates), 4),
        "orbit_deg": round(
            abs(float(keyframes[-1]["azim_deg"]) - float(keyframes[0]["azim_deg"])), 4
        ),
        "elev_start_deg": float(keyframes[0]["elev_deg"]),
        "elev_end_deg": float(keyframes[-1]["elev_deg"]),
        "fill_frac_frame0": round(fill_frac_at(hero_radius_units, dists[0], fov_x_deg), 4),
    }


def check_shot_keyframes(
    preset_name: str,
    keyframes: list[Mapping[str, Any]],
    duration_sec: float,
    hero_radius_units: float,
    fov_x_deg: float,
    lens_mm: float | None = None,
    top_down_reason: str | None = None,
    resolution: tuple[int, int] = (1080, 1920),
    zoom_curve: str | None = None,
    foreground_element: str | None = None,
    foreground_none_reason: str | None = None,
) -> list[str]:
    """Gate B0 shot contract on compiled keyframes. Returns error strings."""
    preset = SHOT_PRESETS[preset_name]
    errors: list[str] = []
    if preset_name in FOREGROUND_REQUIRED_PRESETS and not (
        _declared(foreground_element) or _declared(foreground_none_reason)
    ):
        errors.append(
            f"shot {preset_name} requires foreground_element or "
            "foreground_none_reason (foreground edge rule)"
        )
    if len(keyframes) < 5:
        errors.append(f"shot {preset_name} compiled to {len(keyframes)} keyframes, want at least 5")
        return errors
    if abs(float(keyframes[0]["t_sec"])) > 1e-6:
        errors.append("shot keyframes must start at t_sec 0")
    if float(keyframes[-1]["t_sec"]) < float(duration_sec) - 1e-6:
        errors.append("shot keyframes must cover duration_sec")

    dists = [float(k["dist"]) for k in keyframes]
    zoom = max(dists) / min(dists)
    if zoom < preset.zoom_floor - 1e-9:
        errors.append(
            f"shot {preset_name} zoom {zoom:.2f}x under floor {preset.zoom_floor:.2f}x"
        )
    if preset.direction == "pullback" and dists[-1] / dists[0] < preset.zoom_floor - 1e-9:
        errors.append(
            f"shot {preset_name} end/start zoom {dists[-1] / dists[0]:.2f}x "
            f"under floor {preset.zoom_floor:.2f}x"
        )

    fill0 = fill_frac_at(hero_radius_units, dists[0], fov_x_deg)
    if not HERO_FILL_MIN <= fill0 <= HERO_FILL_MAX:
        errors.append(
            f"hero fill at frame 0 is {fill0:.2f} of frame width, "
            f"want {HERO_FILL_MIN} to {HERO_FILL_MAX}"
        )
    lo, hi = preset.fill_band
    if not lo - 1e-9 <= fill0 <= hi + 1e-9:
        errors.append(f"hero fill at frame 0 is {fill0:.2f}, want {preset_name} band {lo} to {hi}")

    if lens_mm is not None:
        llo, lhi = preset.lens_band
        if not llo - 1e-9 <= float(lens_mm) <= lhi + 1e-9:
            errors.append(
                f"lens {lens_mm} mm outside {preset_name} band {llo} to {lhi} mm"
            )

    elev_hi = 86.0 if top_down_reason else preset.elev_band[1]
    for k in keyframes:
        elev = float(k["elev_deg"])
        if elev > TOP_DOWN_DEG and not top_down_reason:
            errors.append(
                f"elevation {elev:.1f} deg is top-down over {TOP_DOWN_DEG:.0f} deg "
                "with no top_down_reason in spec"
            )
        elif not preset.elev_band[0] - 1e-9 <= elev <= elev_hi + 1e-9:
            errors.append(
                f"elevation {elev:.1f} deg outside {preset_name} band "
                f"{preset.elev_band[0]} to {preset.elev_band[1]} deg"
            )

    orbit = abs(float(keyframes[-1]["azim_deg"]) - float(keyframes[0]["azim_deg"]))
    if orbit < preset.orbit_floor_deg - 1e-9:
        errors.append(
            f"shot {preset_name} orbit {orbit:.1f} deg under floor {preset.orbit_floor_deg:.0f} deg"
        )
    if preset_name == "oblique_cutaway_orbit":
        a = abs(float(keyframes[0]["azim_deg"])) % 180.0
        grazing = min(a, 180.0 - a)
        if grazing < 24.0:
            errors.append(
                f"cutaway start azimuth {keyframes[0]['azim_deg']} deg is {grazing:.1f} deg off "
                "the cut bisector, want at least 24 deg so the cut never flattens"
            )
    if preset.direction == "loop":
        if abs(dists[-1] / dists[0] - 1.0) > 0.05:
            errors.append("impact loop end distance must return within 5% of start distance")
        if abs(float(keyframes[-1]["elev_deg"]) - float(keyframes[0]["elev_deg"])) > 3.0:
            errors.append("impact loop end elevation must return within 3 deg of start")

    width, height = float(resolution[0]), float(resolution[1])
    for idx, k in enumerate(keyframes):
        u_s, v_s = (float(k["screen_uv"][0]), float(k["screen_uv"][1]))
        fill_here = fill_frac_at(hero_radius_units, float(k["dist"]), fov_x_deg)
        r_u = fill_here * 0.5
        r_v = fill_here * width / (2.0 * height)
        if idx == 0:
            if v_s - r_v < CARD1_BOTTOM_V:
                errors.append(
                    f"frame 0 hero disc top v {v_s - r_v:.3f} overlaps Card 1 "
                    f"(bottom v {CARD1_BOTTOM_V:.3f})"
                )
            if u_s - r_u < 0.0 or u_s + r_u > 1.0 or v_s + r_v > 1.0:
                errors.append("frame 0 hero disc leaves the frame")
            if u_s + r_u > ICON_STACK_LEFT_U and v_s + r_v > ICON_STACK_TOP_V:
                errors.append("frame 0 hero disc overlaps the Reels icon stack")
        else:
            if not OPEN_TOP_V - 0.02 <= v_s <= OPEN_BOTTOM_V + 0.02:
                errors.append(
                    f"keyframe {idx} hero centre v {v_s:.3f} outside the open window "
                    f"{OPEN_TOP_V:.3f} to {OPEN_BOTTOM_V:.3f}"
                )
            if u_s > ICON_STACK_LEFT_U:
                errors.append(f"keyframe {idx} hero centre u {u_s:.3f} under the Reels icon stack")

    prev_sign = 0
    for idx, (a, b) in enumerate(zip(keyframes, keyframes[1:])):
        dt = float(b["t_sec"]) - float(a["t_sec"])
        if dt <= 0.0:
            errors.append(f"keyframe times not strictly ascending at index {idx}")
            continue
        # Apparent zoom: distance and animated FOV both change how
        # large the subject reads, so the dex caps bind their
        # product (dist * tan(fov/2)), not distance alone. Static
        # FOV keyframes reduce to the pre-polish distance dex.
        def _apparent(k: Mapping[str, Any]) -> float:
            fov_k = float(k.get("fov_x_deg") or fov_x_deg)
            return float(k["dist"]) * math.tan(math.radians(fov_k) * 0.5)

        dex = abs(math.log10(_apparent(b) / _apparent(a))) / dt
        roll_rate = abs(float(b.get("roll_deg") or 0.0) - float(a.get("roll_deg") or 0.0)) / dt
        if roll_rate > ANGULAR_CAP_DEG_S:
            errors.append(
                f"roll rate {roll_rate:.1f} deg/s in segment {idx} "
                f"over cap {ANGULAR_CAP_DEG_S} deg/s"
            )
        if dex > CRUISE_DEX_CAP:
            errors.append(
                f"zoom rate {dex:.3f} dex/s in segment {idx} over cap {CRUISE_DEX_CAP} dex/s"
            )
        is_dwell = idx == 0 or idx == len(keyframes) - 2 or abs(float(b["dist"]) - float(a["dist"])) < 1e-9
        # Card-read cap: dwell segments and every segment overlapping a
        # five-card window. Cruise segments run under Cards 2 to 4, so
        # dwell-only enforcement let fast zoom run while cards are read.
        u_start = float(a["t_sec"]) / float(duration_sec)
        u_end = float(b["t_sec"]) / float(duration_sec)
        overlaps_card = segment_overlaps_card_window(u_start, u_end)
        if dex > CARD_DEX_CAP and (is_dwell or overlaps_card):
            where = "dwell" if is_dwell and not overlaps_card else "card window"
            errors.append(
                f"zoom rate {dex:.3f} dex/s during {where} segment {idx} "
                f"(u {u_start:.3f} to {u_end:.3f}) "
                f"over card read cap {CARD_DEX_CAP} dex/s"
            )
        az_rate = abs(float(b["azim_deg"]) - float(a["azim_deg"])) / dt
        ang = math.hypot(float(b["azim_deg"]) - float(a["azim_deg"]),
                         float(b["elev_deg"]) - float(a["elev_deg"])) / dt
        if ang > ANGULAR_CAP_DEG_S:
            errors.append(
                f"angular rate {ang:.1f} deg/s in segment {idx} over cap {ANGULAR_CAP_DEG_S} deg/s"
            )
        if is_dwell and az_rate < DRIFT_FLOOR_DEG_S - 1e-9:
            errors.append(
                f"azimuth drift {az_rate:.2f} deg/s during dwell segment {idx} "
                f"under floor {DRIFT_FLOOR_DEG_S} deg/s"
            )
        delta = math.log(float(b["dist"]) / float(a["dist"]))
        sign = 0 if abs(delta) < 1e-9 else (1 if delta > 0 else -1)
        if sign and prev_sign and sign != prev_sign and (zoom_curve or preset.zoom_curve) != "periapsis_hyperbolic":
            u_start = float(a["t_sec"]) / float(duration_sec)
            if min(abs(u_start - c) for c in CARD_BOUNDARY_U) > 0.03:
                errors.append(
                    f"zoom direction changes at u {u_start:.3f}, not on a card boundary"
                )
        if sign:
            prev_sign = sign
    return errors
