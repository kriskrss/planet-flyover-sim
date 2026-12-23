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
        # Opens close enough that a frame edge crops the subject, low in the
        # frame under the question, then pulls back to the whole scene.
        ShotPreset(
            name="hero_crop_pullback",
            zoom_curve="log_exp_cruise",
            zoom_floor=2.5,
            zoom_default=4.0,
            fill_default=1.05,
            fill_band=(0.95, 1.25),
            elev_start=12.0,
            elev_mid=20.0,
            elev_end=28.0,
            elev_band=(4.0, 45.0),
            lens_mm=40.0,
            lens_band=(28.0, 60.0),
            orbit_deg=65.0,
            azim_start_deg=-35.0,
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
        # Group-stack pullback (Rig v7 batch fix, Dec 19, 2026):
        # a tall group span (four moon systems, span height 0.68 of
        # frame at the hook) cannot ride push_pull: its closest
        # approach caps binding-axis fill at 0.90, so the span
        # overflows the 0.42 open window at every mid-film knot and
        # the film needs a framing waiver. This preset opens on the
        # same hook fill, pulls back by zoom_ratio before the first
        # open knot (u=0.36), then holds that distance while
        # orbiting, so the span fits the open window with no waiver
        # and u=0.85 occupancy stays over the V1 floor. The gradual
        # log cruise cannot do both: reaching the fit distance by
        # u=0.36 needs zoom 2.7x, which shrinks end occupancy
        # under the floor.
        ShotPreset(
            name="group_stack_pullback_orbit",
            zoom_curve="log_exp_cruise",
            zoom_floor=1.40,
            zoom_default=1.55,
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
            direction="pullback_hold",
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
        # Mandala staging (Dec 18, 2026 restage): open tight on the
        # central body so frame 0 earns the V1/V2 visual bar, then
        # pull back while tilting to the polar mandala. The old
        # push_pull profile framed the whole pattern from frame 0,
        # where one stamped chord measured 2.4% occupancy.
        ShotPreset(name="oblique_to_polar_mandala",zoom_curve="log_exp_cruise",zoom_floor=2.5,zoom_default=3.0,fill_default=0.66,fill_band=(0.56,0.70),elev_start=26.0,elev_mid=58.0,elev_end=86.0,elev_band=(20.0,88.0),lens_mm=40.0,lens_band=(32.0,55.0),orbit_deg=72.0,azim_start_deg=-40.0,direction="pullback",symmetric=True),
        # Rig v7 Phase 4: persistent nine-row infographic. The whole
        # Sun-to-Neptune stack stays in frame all film; the camera
        # only drifts a few degrees and breathes 6 percent so rows
        # stay locked to their anchors. Five-card window rules do
        # not bind this preset (check_shot_keyframes branches); the
        # dual-platform safe zone does.
        ShotPreset(
            name="vertical_stack_infographic",
            zoom_curve="log_exp_cruise",
            zoom_floor=1.05,
            zoom_default=1.06,
            fill_default=0.66,
            fill_band=(0.58, 0.72),
            elev_start=2.0,
            elev_mid=3.5,
            elev_end=5.0,
            elev_band=(0.0, 10.0),
            lens_mm=50.0,
            lens_band=(40.0, 65.0),
            orbit_deg=6.0,
            azim_start_deg=-93.0,
            direction="infographic_drift",
            symmetric=True,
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

# Hero crop: the opening subject is larger than the frame edge allows. These
# replace the fits-inside-the-frame rules for that one preset.
HERO_CROP_PRESET = "hero_crop_pullback"
HERO_CROP_UV = (0.64, 0.62)
HERO_CROP_AREA = (0.35, 0.60)


def hero_visible_area(fill_frac: float, uv: tuple[float, float],
                      resolution: tuple[int, int] = (1080, 1920)) -> float:
    """Share of the frame a disc of this width covers, after edge cropping."""
    w, h = float(resolution[0]), float(resolution[1])
    r = 0.5 * float(fill_frac) * w
    n = 960
    total = 0.0
    for i in range(n):
        y = (i + 0.5) * h / n - float(uv[1]) * h
        if abs(y) < r:
            half = math.sqrt(r * r - y * y)
            cx = float(uv[0]) * w
            total += max(0.0, min(w, cx + half) - max(0.0, cx - half))
    return total / (n * w)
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
    if not 0.0 < fill_frac <= 1.25:
        raise ValueError(f"fill_frac must be in (0, 1.25], got {fill_frac}")
    return float(hero_radius_units) / (float(fill_frac) * math.tan(math.radians(fov_x_deg) * 0.5))


def fill_frac_at(hero_radius_units: float, dist: float, fov_x_deg: float) -> float:
    """Hero extent diameter as a fraction of frame width at a distance."""
    return float(hero_radius_units) / (float(dist) * math.tan(math.radians(fov_x_deg) * 0.5))


def apparent_scale(dist: float, fov_x_deg: float) -> float:
    """Apparent-zoom scale: dist * tan(fov_x/2).

    Subject screen size is proportional to 1 / apparent_scale, so
    every zoom floor, rate cap, direction and loop-closure check
    binds this product, not distance alone. A pullback cancelled
    by FOV narrowing is not a zoom-out on screen.
    """
    return float(dist) * math.tan(math.radians(float(fov_x_deg)) * 0.5)


def _kf_fov_deg(k: Mapping[str, Any], default_fov_x_deg: float) -> float:
    fov = k.get("fov_x_deg")
    return float(default_fov_x_deg) if fov is None else float(fov)


def _kf_roll_deg(k: Mapping[str, Any]) -> float:
    roll = k.get("roll_deg")
    return 0.0 if roll is None else float(roll)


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

    Returns the solved distance so the binding axis span fills
    fill_frac of its frame dimension, plus the centroid offset and
    the SEPARATE half width / half height. The halves stay separate
    through compile and Gate B0: collapsing a tall stack into one
    equivalent disc radius understates its height on screen (the
    four-moon stack is 0.41 of frame width but 0.62 of frame
    height), which let the old scalar check pass a frame-0 top
    edge inside Card 1. Height binds first on portrait frames for
    a vertical stack, which is the four-systems layout.
    """
    if len(subjects) < 2:
        raise ValueError("group_span_framing needs at least two subjects")
    for x, y, r in subjects:
        if not (math.isfinite(float(x)) and math.isfinite(float(y))
                and math.isfinite(float(r))):
            raise ValueError("group_subjects entries must be finite")
        if float(r) <= 0.0:
            raise ValueError(
                f"group_subjects radius must be positive, got {r}")
    if not 0.0 < fill_frac <= 1.25:
        raise ValueError(f"fill_frac must be in (0, 1.25], got {fill_frac}")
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
        "half_width_units": span_x * 0.5,
        "half_height_units": span_y * 0.5,
        # Binding-axis equivalent radius, kept only so scalar
        # fill/metrics read the binding fill. Framing geometry
        # must use the separate halves above.
        "span_radius_units": max(span_x, span_y * width / height) * 0.5,
        "binding_axis": "x" if dist_x >= dist_y else "y",
        "fill_x": span_x / (2.0 * dist * tan_hx),
        "fill_y": span_y / (2.0 * dist * tan_hy),
    }


def group_screen_extents(
    half_width_units: float,
    half_height_units: float,
    dist: float,
    fov_x_deg: float,
    resolution: tuple[int, int] = (1080, 1920),
    roll_deg: float = 0.0,
) -> dict[str, float]:
    """Group half extents as frame fractions at one keyframe.

    r_u is half the span width as a fraction of frame width, r_v
    half the span height as a fraction of frame height, both at
    the keyframe's own distance and animated FOV. Authored roll
    rotates the span rectangle, so the axis-aligned bounding
    halves grow by the cross term (physical screen coords are
    width-normalized, hence the aspect factors).
    """
    width, height = float(resolution[0]), float(resolution[1])
    tan_hx = math.tan(math.radians(float(fov_x_deg)) * 0.5)
    tan_hy = tan_hx * height / width
    # Frame half-width at the target depth is dist*tan_hx, so a
    # half extent as a fraction of the FULL frame dimension is
    # half / (2 * dist * tan).
    r_u = float(half_width_units) / (2.0 * float(dist) * tan_hx)
    r_v = float(half_height_units) / (2.0 * float(dist) * tan_hy)
    roll = math.radians(float(roll_deg))
    cos_r, sin_r = abs(math.cos(roll)), abs(math.sin(roll))
    return {
        "r_u": cos_r * r_u + sin_r * r_v * height / width,
        "r_v": sin_r * r_u * width / height + cos_r * r_v,
        "fill_x": 2.0 * r_u,
        "fill_y": 2.0 * r_v,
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


def card_aware_group_uv(
    r_u: float,
    r_v: float,
    phase: str,
    handedness: str = "left",
    symmetric: bool = False,
) -> tuple[tuple[float, float], bool]:
    """Group-centre placement from separate half extents.

    Returns ((u, v), feasible). Hook phase places the centre so
    the span top clears Card 1 and the span bottom stays in frame;
    a tall stack centres lower than a hero disc would. Open phase
    places the centre so the whole span sits in the open window
    when it fits; when the span is taller than the window the
    centre goes to the window middle and feasible is False, so
    the caller needs an explicit group_framing_waiver_reason
    instead of a silent clamp.
    """
    if symmetric:
        target_u = 0.47
    elif handedness == "right":
        target_u = 0.62
    else:
        target_u = 0.38
    feasible = True
    if phase == "hook":
        target_v = 0.44
        v_lo, v_hi = CARD1_BOTTOM_V + 0.02 + r_v, 0.96 - r_v
    else:
        target_v = 0.46
        v_lo, v_hi = OPEN_TOP_V + r_v, OPEN_BOTTOM_V - r_v
    if v_lo > v_hi:
        feasible = False
        v = 0.5 * (v_lo + v_hi)
    else:
        v = min(max(target_v, v_lo), v_hi)
    # Frame bounds are hard even when the card window is not:
    # a span that fits the frame at all is placed inside it.
    if r_v < 0.5:
        v = min(max(v, r_v), 1.0 - r_v)
    u_lo, u_hi = r_u, 1.0 - r_u
    if v + r_v > ICON_STACK_TOP_V:
        u_hi = min(u_hi, ICON_STACK_LEFT_U - r_u)
    if u_lo > u_hi:
        feasible = False
        u = min(max(0.5, r_u), 1.0 - r_u) if r_u < 0.5 else 0.5
    else:
        u = min(max(target_u, u_lo), u_hi)
    return (round(u, 4), round(v, 4)), feasible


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
        # whole film, including the distance dwell windows. The
        # infographic preset drifts slowly by design.
        orbit = preset.orbit_deg if preset.name == "vertical_stack_infographic" \
            else max(preset.orbit_deg, 1.6 * float(duration_sec))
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
        # No auto-filled reason: the mandala preset names the move,
        # the film states why the polar view is the payoff. An
        # auto-filled "planar resonance pattern" let a spec claim
        # the declaration without making it.
        "top_down_reason": shot.get("top_down_reason"),
        "secondary": shot.get("secondary"),
        "target_handoff_u": shot.get("target_handoff_u"),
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
        "group_framing_waiver_reason": shot.get(
            "group_framing_waiver_reason"),
    }


def _apply_target_handoff(
    keyframes: list[dict[str, Any]],
    duration: float,
    hero: str,
    secondary: str,
    handoff_u: tuple[float, float],
) -> list[dict[str, Any]]:
    """Insert handoff bounding keyframes and retarget the tail.

    Keyframes at or before u_start keep the hero target, keyframes
    at or after u_end take the secondary, and the two inserted
    boundary keyframes make the rig's quintic target blend run
    exactly across [u_start, u_end]. Distances interpolate in log
    space, angles and screen_uv linearly, from the compiled knots,
    so the handoff changes where the camera looks, not how it
    flies.
    """
    h0, h1 = handoff_u

    def _interp(t: float) -> dict[str, Any]:
        if t <= keyframes[0]["t_sec"]:
            return dict(keyframes[0])
        if t >= keyframes[-1]["t_sec"]:
            return dict(keyframes[-1])
        for a, b in zip(keyframes, keyframes[1:]):
            if a["t_sec"] <= t <= b["t_sec"]:
                span = float(b["t_sec"] - a["t_sec"]) or 1.0
                w = (t - float(a["t_sec"])) / span
                out = dict(a)
                out["t_sec"] = round(float(t), 4)
                out["dist"] = round(math.exp(
                    (1.0 - w) * math.log(float(a["dist"]))
                    + w * math.log(float(b["dist"]))), 6)
                for key in ("elev_deg", "azim_deg"):
                    out[key] = round(
                        float(a[key]) + w * (float(b[key]) - float(a[key])), 4)
                au, av = a["screen_uv"]
                bu, bv = b["screen_uv"]
                out["screen_uv"] = (
                    round(float(au) + w * (float(bu) - float(au)), 4),
                    round(float(av) + w * (float(bv) - float(av)), 4))
                if "fov_x_deg" in a and "fov_x_deg" in b:
                    out["fov_x_deg"] = round(
                        float(a["fov_x_deg"])
                        + w * (float(b["fov_x_deg"]) - float(a["fov_x_deg"])), 4)
                if "roll_deg" in a and "roll_deg" in b:
                    out["roll_deg"] = round(
                        float(a["roll_deg"])
                        + w * (float(b["roll_deg"]) - float(a["roll_deg"])), 4)
                return out
        return dict(keyframes[-1])

    out: list[dict[str, Any]] = []
    for kf in keyframes:
        u = float(kf["t_sec"]) / duration
        if h0 < u < h1:
            continue  # inside the blend window: bounds carry it
        kf = dict(kf)
        kf["target"] = hero if u <= h0 else secondary
        out.append(kf)
    start = _interp(h0 * duration)
    start["target"] = hero
    end = _interp(h1 * duration)
    end["target"] = secondary
    out.extend([start, end])
    out.sort(key=lambda k: float(k["t_sec"]))
    # Drop exact-time duplicates the insertion created, keeping the
    # boundary keyframe (later in sort order at equal t).
    deduped: list[dict[str, Any]] = []
    for kf in out:
        if deduped and abs(float(kf["t_sec"])
                           - float(deduped[-1]["t_sec"])) < 1e-9:
            deduped[-1] = kf
        else:
            deduped.append(kf)
    return deduped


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
    if preset.name == "oblique_to_polar_mandala" and not _declared(
            r["top_down_reason"]):
        raise ValueError(
            "oblique_to_polar_mandala needs camera.shot.top_down_reason: "
            "the film declares why the polar mandala view is the payoff")
    handoff = r["target_handoff_u"]
    if handoff is not None:
        try:
            h0, h1 = float(handoff[0]), float(handoff[1])
        except (TypeError, IndexError, ValueError):
            raise ValueError(
                f"target_handoff_u must be [u_start, u_end], got {handoff!r}")
        if not 0.0 < h0 < h1 < 1.0:
            raise ValueError(
                f"target_handoff_u must satisfy 0 < u_start < u_end < 1, "
                f"got [{h0}, {h1}]")
        if not _declared(r["secondary"]):
            raise ValueError(
                "target_handoff_u needs camera.shot.secondary: the "
                "target the camera hands off to")
        if str(r["secondary"]).strip().lower() == r["hero"].strip().lower():
            raise ValueError(
                "target_handoff_u secondary must differ from hero")
        if preset.direction == "loop":
            raise ValueError(
                "target_handoff_u does not combine with a loop shot: "
                "the seam would jump targets")
        r["target_handoff_u"] = (h0, h1)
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
    if preset.direction == "loop":
        # Loop closure includes lens and roll: a seamless loop
        # whose FOV or roll jumps at the seam is not closed.
        # Author equal ends; the gate re-checks the keyframes.
        if fov_start is not None and abs(fov_end - fov_start) > 1e-9:
            raise ValueError(
                "loop shot fov_end_deg must equal fov_start_deg "
                "for loop closure")
        if abs(roll_end - roll_start) > 1e-9:
            raise ValueError(
                "loop shot roll_end_deg must equal roll_start_deg "
                "for loop closure")
    group = None
    if r["group_subjects"]:
        if r["hero_radius_units"] is not None:
            raise ValueError(
                "shot group_subjects and hero_radius_units both "
                "authored: the group span is the hero, drop "
                "hero_radius_units")
        if r["zoom_curve"] == "stepped_rung_log":
            raise ValueError(
                "shot group_subjects does not combine with "
                "stepped_rung_log: rung radii and the group span "
                "both claim the hero extent")
        group = group_span_framing(
            r["group_subjects"], r["fill_frac"], fov_x, resolution=resolution
        )
    duration = float(duration_sec)
    dwell_u = min(r["dwell_sec"] / duration, 0.16)
    sign = -1.0 if r["handedness"] == "right" else 1.0

    # Distance at each knot time.
    if r["zoom_curve"] == "stepped_rung_log":
        radii = r["rung_radii"]
        hold = 0.6
        if not radii:
            base = r["hero_radius_units"]
            if base is None:
                raise ValueError(
                    "stepped_rung_log needs rung_radii or hero_radius_units to derive rungs"
                )
            n = 5
            # Short films leave less travel time between rungs, so hold
            # each rung a little less to stay under the card zoom cap.
            step_dex = math.log10(r["zoom_ratio"]) / (n - 1)
            travel = step_dex / (0.97 * CARD_DEX_CAP) / (duration / n)
            hold = min(hold, max(1.0 - travel, 0.0))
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
            times.append(duration if k == len(rung_dists) - 1 else (k + hold) * seg)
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
        if preset.direction == "pullback_hold":
            # Pull back by the full zoom before the first open
            # knot, then hold: ratios[2] is the u=0.36 knot.
            ratios = [1.0, 1.0, zoom, zoom, zoom, zoom, zoom]
            dists = [dist_start * x for x in ratios]
        elif preset.direction == "push_pull":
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
        elif preset.direction == "infographic_drift":
            # Gentle push-in and settle back: max/min apparent zoom
            # is the declared zoom_ratio, ends match frame 0 so the
            # nine rows end where they started.
            push = 1.0 / zoom
            ratios = [1.0, 1.0, math.sqrt(push), push,
                      math.sqrt(push), 1.0, 1.0]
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
    group_waiver = r["group_framing_waiver_reason"]
    group_waiver = (group_waiver.strip()
                    if isinstance(group_waiver, str)
                    and group_waiver.strip() else None)
    group_uv_clamped = False
    keyframes: list[dict[str, Any]] = []
    for t, dist in zip(times, dists):
        u = t / duration
        # Per-keyframe lens/roll first: framing geometry at this
        # knot uses this knot's apparent scale, not frame 0's.
        fov_here = fov_x
        if fov_start is not None:
            # Log-tan interpolation on the cruise clock: FOV holds
            # through the hook dwell and Card 5, moves between.
            g = log_exp_cruise_g(u, dwell_u)
            tan_h = math.exp(
                (1.0 - g) * math.log(math.tan(math.radians(fov_start) * 0.5))
                + g * math.log(math.tan(math.radians(fov_end) * 0.5))
            )
            fov_here = math.degrees(2.0 * math.atan(tan_h))
        roll_here = roll_start + (roll_end - roll_start) * (
            0.5 - 0.5 * math.cos(math.pi * u))
        if group is not None:
            ext = group_screen_extents(
                group["half_width_units"], group["half_height_units"],
                dist, fov_here, resolution=resolution,
                roll_deg=roll_here)
            # Card 1 is up through u 0.16, so the hook placement
            # (span top clear of Card 1) holds through the dwell,
            # not only at t=0.
            if preset.name == "vertical_stack_infographic":
                # No cards: body column at x_u 0.24, HUD rows right
                # of it inside the safe zone. Card-window placement
                # would push the tall span out of the safe zone.
                centre_uv, _feasible = (0.24, 0.46), True
            else:
                centre_uv, _feasible = card_aware_group_uv(
                    ext["r_u"], ext["r_v"],
                    "hook" if u < 0.16 else "open",
                    handedness=r["handedness"],
                    symmetric=preset.symmetric,
                )
            # Shift the framing point by the group centroid so the
            # span centres on the card-aware point, not the target.
            cx, cy = group["centroid"]
            half_w = float(dist) * math.tan(math.radians(fov_here) * 0.5)
            half_h = half_w * float(resolution[1]) / float(resolution[0])
            raw_uv = (centre_uv[0] - cx / (2.0 * half_w),
                      centre_uv[1] + cy / (2.0 * half_h))
            if not (0.05 <= raw_uv[0] <= 0.95
                    and 0.05 <= raw_uv[1] <= 0.95):
                # No silent clamp: the schema bounds screen_uv to
                # [0.05, 0.95], so a centroid shift past the bound
                # either fails here or rides an explicit waiver
                # counted in metrics.
                if not group_waiver:
                    raise ValueError(
                        "group centroid shift puts screen_uv "
                        f"({raw_uv[0]:.3f}, {raw_uv[1]:.3f}) outside "
                        "[0.05, 0.95]; reframe the group or declare "
                        "shot.group_framing_waiver_reason")
                group_uv_clamped = True
            uv = (
                round(min(0.95, max(0.05, raw_uv[0])), 4),
                round(min(0.95, max(0.05, raw_uv[1])), 4),
            )
        else:
            fill_here = fill_frac_at(hero_radius, dist, fov_here)
            uv = card_aware_screen_uv(
                min(fill_here, 1.2),
                "hook" if t == 0.0 else "open",
                handedness=r["handedness"],
                symmetric=preset.symmetric,
                resolution=resolution,
            )
            if preset.name == HERO_CROP_PRESET and u <= dwell_u + 1e-9:
                uv = HERO_CROP_UV if r["handedness"] != "right" else (
                    round(1.0 - HERO_CROP_UV[0], 4), HERO_CROP_UV[1])
        kf: dict[str, Any] = {
            "t_sec": round(float(t), 4),
            "dist": round(float(dist), 6),
            "elev_deg": round(_elev_at(u, r["elev_start_deg"], elev_mid, r["elev_end_deg"]), 4),
            "azim_deg": round(r["azim_start_deg"] + sign * r["orbit_deg"] * u, 4),
            "target": r["hero"],
            "screen_uv": uv,
        }
        if fov_start is not None:
            kf["fov_x_deg"] = round(fov_here, 4)
        if roll_start or roll_end:
            kf["roll_deg"] = round(roll_here, 4)
        keyframes.append(kf)

    if preset.direction == "loop" and keyframes:
        # Loop closure includes framing: the last keyframe reuses the
        # frame-0 screen_uv, not the open-window uv, so a seamless
        # loop's camera position closes exactly when dist, elevation
        # and azimuth (orbit a whole number of turns) also close.
        # The hook/open uv difference alone left a 0.08-unit seam.
        keyframes[-1]["screen_uv"] = keyframes[0]["screen_uv"]

    if r["target_handoff_u"] is not None:
        keyframes = _apply_target_handoff(
            keyframes, duration, r["hero"], str(r["secondary"]),
            r["target_handoff_u"])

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
        group_subjects=r["group_subjects"] or None,
        group_framing_waiver_reason=group_waiver,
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
            "target_handoff_u": (
                list(r["target_handoff_u"])
                if r["target_handoff_u"] is not None else None),
            "target_handoff_secondary": (
                r["secondary"] if r["target_handoff_u"] is not None else None),
            "foreground_element": r["foreground_element"],
            "foreground_none_reason": r["foreground_none_reason"],
            # fov/roll start/end/min/max come from shot_metrics
            # (actual keyframe values, static shots included).
            "group_span": (
                {
                    "subjects": len(r["group_subjects"]),
                    "span_x": round(float(group["span_x"]), 4),
                    "span_y": round(float(group["span_y"]), 4),
                    "half_width_units": round(
                        float(group["half_width_units"]), 4),
                    "half_height_units": round(
                        float(group["half_height_units"]), 4),
                    "centroid": [round(float(group["centroid"][0]), 4),
                                 round(float(group["centroid"][1]), 4)],
                    "binding_axis": group["binding_axis"],
                    "fill_x": round(float(group["fill_x"]), 4),
                    "fill_y": round(float(group["fill_y"]), 4),
                    "screen_uv_clamped": group_uv_clamped,
                    "framing_waiver_count": 1 if group_waiver else 0,
                    "framing_waiver_reason": group_waiver,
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
    fovs = [_kf_fov_deg(k, fov_x_deg) for k in keyframes]
    rolls = [_kf_roll_deg(k) for k in keyframes]
    apparent = [apparent_scale(d, f) for d, f in zip(dists, fovs)]
    dex_rates: list[float] = []
    ang_rates: list[float] = []
    roll_rates: list[float] = []
    for a, b in zip(keyframes, keyframes[1:]):
        dt = max(float(b["t_sec"]) - float(a["t_sec"]), 1e-9)
        dex_rates.append(abs(math.log10(
            apparent_scale(float(b["dist"]), _kf_fov_deg(b, fov_x_deg))
            / apparent_scale(float(a["dist"]),
                             _kf_fov_deg(a, fov_x_deg)))) / dt)
        roll_rate = abs(_kf_roll_deg(b) - _kf_roll_deg(a)) / dt
        roll_rates.append(roll_rate)
        ang_rates.append(
            math.sqrt(
                (float(b["azim_deg"]) - float(a["azim_deg"])) ** 2
                + (float(b["elev_deg"]) - float(a["elev_deg"])) ** 2
                + (_kf_roll_deg(b) - _kf_roll_deg(a)) ** 2) / dt
        )
    return {
        "keyframe_count": len(keyframes),
        # zoom_ratio is the APPARENT zoom (dist * tan(fov/2));
        # static-FOV shots read exactly as before.
        "zoom_ratio": round(max(apparent) / min(apparent), 4),
        "zoom_ratio_end_start": round(apparent[-1] / apparent[0], 4),
        "dist_zoom_ratio": round(max(dists) / min(dists), 4),
        "dist_zoom_ratio_end_start": round(dists[-1] / dists[0], 4),
        "max_dex_per_sec": round(max(dex_rates), 5),
        "max_angular_deg_per_sec": round(max(ang_rates), 4),
        "max_roll_rate_deg_per_sec": round(max(roll_rates), 4),
        "fov_start_deg": round(fovs[0], 4),
        "fov_end_deg": round(fovs[-1], 4),
        "fov_min_deg": round(min(fovs), 4),
        "fov_max_deg": round(max(fovs), 4),
        "roll_start_deg": round(rolls[0], 4),
        "roll_end_deg": round(rolls[-1], 4),
        "roll_min_deg": round(min(rolls), 4),
        "roll_max_deg": round(max(rolls), 4),
        "orbit_deg": round(
            abs(float(keyframes[-1]["azim_deg"]) - float(keyframes[0]["azim_deg"])), 4
        ),
        "elev_start_deg": float(keyframes[0]["elev_deg"]),
        "elev_end_deg": float(keyframes[-1]["elev_deg"]),
        "fill_frac_frame0": round(
            fill_frac_at(hero_radius_units, dists[0], fovs[0]), 4),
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
    group_subjects: list[tuple[float, float, float]] | None = None,
    group_framing_waiver_reason: str | None = None,
) -> list[str]:
    """Gate B0 shot contract on compiled keyframes. Returns error strings.

    Zoom floors, direction, dwell and loop closure bind APPARENT
    zoom (dist * tan(fov/2) per keyframe), so animated FOV cannot
    cancel a pullback or fake a dwell. Group shots are checked
    with separate half width/height at each keyframe's FOV and
    roll; the open-window span overflow and any screen_uv clamp
    need an explicit group_framing_waiver_reason.
    """
    preset = SHOT_PRESETS[preset_name]
    # Mandala elevation past the top-down line needs the film's own
    # declared reason; no auto-fill here either (Gate B0 passes the
    # spec value through).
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
    fovs = [_kf_fov_deg(k, fov_x_deg) for k in keyframes]
    rolls = [_kf_roll_deg(k) for k in keyframes]
    apparent = [apparent_scale(d, f) for d, f in zip(dists, fovs)]
    zoom = max(apparent) / min(apparent)
    if zoom < preset.zoom_floor - 1e-9:
        errors.append(
            f"shot {preset_name} apparent zoom {zoom:.2f}x under floor "
            f"{preset.zoom_floor:.2f}x (dist * tan(fov/2), not distance alone)"
        )
    if preset.direction in ("pullback", "pullback_hold") and apparent[-1] / apparent[0] < preset.zoom_floor - 1e-9:
        errors.append(
            f"shot {preset_name} end/start apparent zoom "
            f"{apparent[-1] / apparent[0]:.2f}x "
            f"under floor {preset.zoom_floor:.2f}x"
        )

    group = None
    group_waiver = (group_framing_waiver_reason.strip()
                    if isinstance(group_framing_waiver_reason, str)
                    and group_framing_waiver_reason.strip() else None)
    if group_subjects:
        try:
            group = group_span_framing(
                [(float(a), float(b), float(c))
                 for a, b, c in group_subjects],
                0.62, fovs[0], resolution=resolution)
        except ValueError as exc:
            errors.append(f"group_subjects invalid: {exc}")
    if group is not None:
        ext0 = group_screen_extents(
            group["half_width_units"], group["half_height_units"],
            dists[0], fovs[0], resolution=resolution,
            roll_deg=rolls[0])
        # Binding-axis fill is the frame-0 fill claim; the other
        # axis reads smaller by design (separate halves).
        fill0 = max(ext0["fill_x"], ext0["fill_y"])
    else:
        fill0 = fill_frac_at(hero_radius_units, dists[0], fovs[0])
    if preset_name != HERO_CROP_PRESET and \
            not HERO_FILL_MIN <= fill0 <= HERO_FILL_MAX:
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
        if abs(apparent[-1] / apparent[0] - 1.0) > 0.05:
            errors.append(
                "impact loop end apparent scale must return within 5% "
                "of start (dist * tan(fov/2))")
        if abs(float(keyframes[-1]["elev_deg"]) - float(keyframes[0]["elev_deg"])) > 3.0:
            errors.append("impact loop end elevation must return within 3 deg of start")
        if abs(fovs[-1] - fovs[0]) > 1.0:
            errors.append(
                f"impact loop end FOV {fovs[-1]:.1f} deg must return "
                f"within 1 deg of start FOV {fovs[0]:.1f} deg "
                "(loop closure)")
        if abs(rolls[-1] - rolls[0]) > 1.0:
            errors.append(
                f"impact loop end roll {rolls[-1]:.1f} deg must return "
                f"within 1 deg of start roll {rolls[0]:.1f} deg "
                "(loop closure)")

    width, height = float(resolution[0]), float(resolution[1])
    group_open_overflow = 0.0
    for idx, k in enumerate(keyframes):
        u_s, v_s = (float(k["screen_uv"][0]), float(k["screen_uv"][1]))
        if group is not None:
            ext = group_screen_extents(
                group["half_width_units"], group["half_height_units"],
                float(k["dist"]), fovs[idx], resolution=resolution,
                roll_deg=rolls[idx])
            r_u, r_v = ext["r_u"], ext["r_v"]
            # screen_uv is the target point; the group centre sits
            # offset by the centroid at this apparent scale.
            cx, cy = group["centroid"]
            half_w = apparent_scale(float(k["dist"]), fovs[idx])
            half_h = half_w * height / width
            u_s = u_s + cx / (2.0 * half_w)
            v_s = v_s - cy / (2.0 * half_h)
            label = "group span"
        else:
            fill_here = fill_frac_at(
                hero_radius_units, float(k["dist"]), fovs[idx])
            r_u = fill_here * 0.5
            r_v = fill_here * width / (2.0 * height)
            label = "hero disc"
        u_kf = float(k["t_sec"]) / float(duration_sec)
        if preset_name == "vertical_stack_infographic":
            # Safe zone, not card windows: span inside x 64..890
            # below the icon split and y 180..1540 at 1080x1920.
            if v_s - r_v < 180.0 / 1920.0 or v_s + r_v > 1540.0 / 1920.0:
                errors.append(
                    f"keyframe {idx} {label} v span "
                    f"{v_s - r_v:.3f}..{v_s + r_v:.3f} outside the "
                    "safe zone 0.094..0.802")
            if u_s - r_u < 64.0 / 1080.0 or u_s + r_u > ICON_STACK_LEFT_U:
                errors.append(
                    f"keyframe {idx} {label} u span "
                    f"{u_s - r_u:.3f}..{u_s + r_u:.3f} outside the "
                    "safe zone 0.059..0.824")
        elif idx == 0 or (group is not None and u_kf < 0.16):
            # Card 1 is up through u 0.16: frame 0 for every shot,
            # and the dwell keyframe for a group span tall enough
            # to reach it.
            where = "frame 0" if idx == 0 else f"keyframe {idx}"
            if v_s - r_v < CARD1_BOTTOM_V:
                errors.append(
                    f"{where} {label} top v {v_s - r_v:.3f} overlaps Card 1 "
                    f"(bottom v {CARD1_BOTTOM_V:.3f})"
                )
            if preset_name == HERO_CROP_PRESET:
                # Up close a sphere's outline is wider than its equator.
                near = min(hero_radius_units / float(k["dist"]), 0.99)
                area = hero_visible_area(
                    2.0 * r_u / math.sqrt(1.0 - near * near), (u_s, v_s),
                    resolution)
                if not HERO_CROP_AREA[0] <= area <= HERO_CROP_AREA[1]:
                    errors.append(
                        f"{where} hero covers {area:.0%} of the frame, want "
                        f"{HERO_CROP_AREA[0]:.0%} to {HERO_CROP_AREA[1]:.0%}")
                if u_s - r_u >= 0.0 and u_s + r_u <= 1.0:
                    errors.append(f"{where} hero is not cropped by a frame edge")
                continue
            if u_s - r_u < 0.0 or u_s + r_u > 1.0 or v_s - r_v < 0.0 or v_s + r_v > 1.0:
                errors.append(f"{where} {label} leaves the frame")
            if u_s + r_u > ICON_STACK_LEFT_U and v_s + r_v > ICON_STACK_TOP_V:
                errors.append(f"{where} {label} overlaps the Reels icon stack")
        else:
            if preset_name == HERO_CROP_PRESET and idx == 1:
                continue  # the opening framing holds through the dwell
            if not OPEN_TOP_V - 0.02 <= v_s <= OPEN_BOTTOM_V + 0.02:
                errors.append(
                    f"keyframe {idx} hero centre v {v_s:.3f} outside the open window "
                    f"{OPEN_TOP_V:.3f} to {OPEN_BOTTOM_V:.3f}"
                )
            if u_s > ICON_STACK_LEFT_U:
                errors.append(f"keyframe {idx} hero centre u {u_s:.3f} under the Reels icon stack")
            if group is not None:
                if u_s - r_u < 0.0 or u_s + r_u > 1.0 or v_s - r_v < 0.0 or v_s + r_v > 1.0:
                    errors.append(f"keyframe {idx} group span leaves the frame")
                group_open_overflow = max(
                    group_open_overflow,
                    OPEN_TOP_V - (v_s - r_v), (v_s + r_v) - OPEN_BOTTOM_V)
    if group is not None and group_open_overflow > 0.02 and not group_waiver:
        errors.append(
            f"group span overflows the open window by "
            f"{group_open_overflow:.3f} of frame height with no "
            "shot.group_framing_waiver_reason (separate half "
            "width/height check; a tall stack declares the waiver "
            "or reframes)")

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
        dex = abs(math.log10(apparent[idx + 1] / apparent[idx])) / dt
        roll_rate = abs(rolls[idx + 1] - rolls[idx]) / dt
        if roll_rate > ANGULAR_CAP_DEG_S:
            errors.append(
                f"roll rate {roll_rate:.1f} deg/s in segment {idx} "
                f"over cap {ANGULAR_CAP_DEG_S} deg/s"
            )
        if dex > CRUISE_DEX_CAP:
            errors.append(
                f"zoom rate {dex:.3f} dex/s in segment {idx} over cap {CRUISE_DEX_CAP} dex/s"
            )
        # Dwell is an apparent-scale hold: distance moving under a
        # compensating FOV move still reads as a dwell, and a
        # distance hold with FOV moving does not.
        is_dwell = (idx == 0 or idx == len(keyframes) - 2
                    or abs(math.log(apparent[idx + 1] / apparent[idx])) < 1e-9)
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
        ang = math.sqrt(
            (float(b["azim_deg"]) - float(a["azim_deg"])) ** 2
            + (float(b["elev_deg"]) - float(a["elev_deg"])) ** 2
            + (rolls[idx + 1] - rolls[idx]) ** 2) / dt
        if ang > ANGULAR_CAP_DEG_S:
            errors.append(
                f"angular rate {ang:.1f} deg/s in segment {idx} over cap {ANGULAR_CAP_DEG_S} deg/s"
            )
        # Infographic rows must stay locked to anchors: slow drift
        # is the design, so the dwell drift floor does not bind.
        # Side-by-side arc ladders (Rig v7 D8) declare a small orbit
        # so world X stays screen-horizontal; their motion comes
        # from rungs sliding along the arc, not camera sweep.
        _arc_camera = preset_name == "scale_engulf_pullback" and \
            abs(float(keyframes[-1]["azim_deg"])
                - float(keyframes[0]["azim_deg"])) <= 40.0
        if is_dwell and preset_name != "vertical_stack_infographic" \
                and not _arc_camera \
                and az_rate < DRIFT_FLOOR_DEG_S - 1e-9:
            errors.append(
                f"azimuth drift {az_rate:.2f} deg/s during dwell segment {idx} "
                f"under floor {DRIFT_FLOOR_DEG_S} deg/s"
            )
        delta = math.log(apparent[idx + 1] / apparent[idx])
        sign = 0 if abs(delta) < 1e-9 else (1 if delta > 0 else -1)
        if sign and prev_sign and sign != prev_sign and preset_name != "vertical_stack_infographic" and (zoom_curve or preset.zoom_curve) != "periapsis_hyperbolic":
            u_start = float(a["t_sec"]) / float(duration_sec)
            if min(abs(u_start - c) for c in CARD_BOUNDARY_U) > 0.03:
                errors.append(
                    f"zoom direction changes at u {u_start:.3f}, not on a card boundary"
                )
        if sign:
            prev_sign = sign
    return errors
