"""Editorial script shapes (Rig v6 Phase 6, P6.2).

Four formal script shapes, the two-block caption essay schema, the
landmark dwell zoom warp, the particle thermal age ramp, and the
comparative spin-race lineup. Decisions D12 (keep the 45 to 60 s
five-card master, companion reference grid only), D16 (speculation
lives in the labelled caption block, never on cards) and D17
(source note on Card 5 only) are enforced here as validators the
spec_schema and verify wiring can call.

Pure NumPy / stdlib plus sim_core.orientation and
sim_core.stellar_color. No Blender.
"""
from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from sim_core.horizon_landmark import BODY_RADII_KM
from sim_core.orientation import (
    ORBITAL_PERIOD_DAYS,
    axial_tilt_deg,
    sidereal_period_days,
    solar_day_days,
)
from sim_core.stellar_color import blackbody_linear_rgb

SCRIPT_SHAPES = (
    "scale_ambiguity_reveal",
    "existential_physics_question",
    "misconception_flip",
    "simultaneous_spin_race",
)

ESTABLISHED_HEADER = "Established physics:"
INTERPRETATION_HEADER = "Theoretical interpretation (open question):"

SYNTHETIC_SCENE_DISCLOSURE = (
    "Synthetic simulation scene. Sizes and distances on screen are "
    "compressed for visibility unless a card states a true value. "
    "Readouts show true values."
)


# --------------------------------------------------------- caption essay

def validate_caption_essay(essay: Mapping[str, Any] | None,
                           card_texts: Sequence[str] = (),
                           lint_fn: Callable[[str, str], list[str]] | None = None,
                           ) -> list[str]:
    """Validate the two-block caption essay (D16, truth rule T6.7).

    Both blocks are mandatory and non-empty. The interpretation
    block must label itself unresolved, and its text must not appear
    on any on-screen card: cards stay literal, debate lives in the
    caption.
    """
    errors: list[str] = []
    if not essay:
        return ["caption_essay is required: established physics and "
                "theoretical interpretation blocks, both labelled"]
    established = str(essay.get("established_physics") or "").strip()
    interpretation = str(essay.get("theoretical_interpretation") or "").strip()
    if not established:
        errors.append("caption_essay.established_physics is empty")
    if not interpretation:
        errors.append("caption_essay.theoretical_interpretation is empty")
    if interpretation and not re.search(
            r"\b(open|unresolved|not settled|unknown)\b",
            interpretation, re.IGNORECASE):
        errors.append("caption_essay.theoretical_interpretation must say "
                      "the question is open or unresolved")
    joined_cards = " ".join(card_texts).lower()
    if interpretation and interpretation.lower() in joined_cards:
        errors.append("theoretical interpretation text appears on an "
                      "on-screen card; speculation stays in the caption "
                      "essay (D16)")
    if lint_fn is not None:
        errors.extend(lint_fn(established, "caption_essay.established_physics"))
        errors.extend(lint_fn(interpretation,
                              "caption_essay.theoretical_interpretation"))
    return errors


def render_caption_essay(essay: Mapping[str, Any]) -> str:
    """Render the essay with the exact machine-checked headers."""
    errors = validate_caption_essay(essay)
    if errors:
        raise ValueError("; ".join(errors))
    return (f"{ESTABLISHED_HEADER} "
            f"{str(essay['established_physics']).strip()}\n\n"
            f"{INTERPRETATION_HEADER} "
            f"{str(essay['theoretical_interpretation']).strip()}")


def parse_caption_essay(text: str) -> dict[str, str] | None:
    """Extract the two blocks from SCRIPT.md text, or None if absent."""
    if ESTABLISHED_HEADER not in text or INTERPRETATION_HEADER not in text:
        return None
    after_established = text.split(ESTABLISHED_HEADER, 1)[1]
    established, interpretation = after_established.split(
        INTERPRETATION_HEADER, 1)
    # The interpretation block ends at the next blank-line paragraph
    # that starts a new labelled section, or at end of text.
    interpretation = re.split(r"\n\s*\n(?=[A-Z][A-Za-z ]{2,30}:)",
                              interpretation.strip(), maxsplit=1)[0]
    return {"established_physics": established.strip(),
            "theoretical_interpretation": interpretation.strip()}


def validate_source_note(source_note: str | None,
                         card_index: int | None) -> list[str]:
    """Source citations sit on Card 5 only (D17)."""
    if not source_note:
        return []
    if card_index is not None and int(card_index) != 4:
        return [f"source_note belongs on Card 5 (index 4), got card "
                f"index {card_index} (D17)"]
    if len(str(source_note)) > 90:
        return ["source_note must fit one muted Card 5 line (90 chars)"]
    return []


# ------------------------------------------------------------ the shapes

def _is_question(text: str) -> bool:
    return str(text).strip().endswith("?")


def validate_script_shape(decl: Mapping[str, Any],
                          card_texts: Sequence[str] = ()) -> list[str]:
    """Validate one packaging.script_shape declaration. Returns errors.

    The declaration carries the shape name plus the numbers that
    define it, so Gate A can check the film does what the shape
    promises instead of trusting the label.
    """
    errors: list[str] = []
    shape = str(decl.get("script_shape") or decl.get("shape") or "")
    if shape not in SCRIPT_SHAPES:
        return [f"script_shape {shape!r} is not one of {list(SCRIPT_SHAPES)}"]
    card1 = str(decl.get("card1_text") or "")

    if shape == "scale_ambiguity_reveal":
        fill = decl.get("fill_frac")
        if fill is None or not 0.62 <= float(fill) <= 0.72:
            errors.append("scale_ambiguity_reveal opens tight: fill_frac "
                          "must be in [0.62, 0.72]")
        if not _is_question(card1):
            errors.append("scale_ambiguity_reveal Card 1 asks the "
                          "perceptual question, ending in a question mark")
        zoom = decl.get("pullback_zoom")
        if zoom is None or float(zoom) < 6.0:
            errors.append("scale_ambiguity_reveal pullback_zoom must be "
                          "at least 6x")
        reveal_u = decl.get("reveal_u")
        if reveal_u is None or not 0.16 <= float(reveal_u) <= 0.32:
            errors.append("scale_ambiguity_reveal reveal_u must start in "
                          "[0.16, 0.32]")
    elif shape == "existential_physics_question":
        if not _is_question(card1):
            errors.append("existential_physics_question Card 1 asks one "
                          "concrete physical question")
        frames = decl.get("contrast_frames") or []
        if len(frames) < 2:
            errors.append("existential_physics_question contrasts at "
                          "least two physical frames on Cards 2 to 4")
        errors.extend(validate_caption_essay(
            decl.get("caption_essay"), card_texts=card_texts))
    elif shape == "misconception_flip":
        if not card1.strip():
            errors.append("misconception_flip Card 1 names the "
                          "misconception plainly")
        flip_u = decl.get("flip_u")
        if flip_u is None or not 0.14 <= float(flip_u) <= 0.28:
            errors.append("misconception_flip flip_u must be in "
                          "[0.14, 0.28] so geometry refutes the idea "
                          "before Card 2 states the law")
        errors.extend(validate_source_note(
            decl.get("source_note"), decl.get("source_note_card_index", 4)))
    elif shape == "simultaneous_spin_race":
        bodies = [str(b) for b in (decl.get("bodies") or [])]
        if len(bodies) < 2:
            errors.append("simultaneous_spin_race needs at least two bodies")
        for body in bodies:
            try:
                sidereal_period_days(body)
            except KeyError:
                errors.append(f"simultaneous_spin_race body {body!r} has "
                              "no IAU 2018 spin elements")
        if str(decl.get("layout_mode") or "") != "comparative_lineup":
            errors.append("simultaneous_spin_race layout_mode must be "
                          "comparative_lineup")
        clock = decl.get("clock_hours_per_sec")
        if clock is None or float(clock) <= 0.0:
            errors.append("simultaneous_spin_race needs one shared "
                          "clock_hours_per_sec for every body")
        if not decl.get("reference_grid"):
            errors.append("simultaneous_spin_race ships the companion "
                          "reference grid (reference_grid: true, D12)")
    return errors


def validate_calendar_peg(peg: Mapping[str, Any]) -> list[str]:
    """Validate a calendar peg declaration (festival or sky date)."""
    errors: list[str] = []
    if not str(peg.get("name") or "").strip():
        errors.append("calendar_peg.name is required")
    raw = str(peg.get("date") or "")
    try:
        date.fromisoformat(raw)
    except ValueError:
        errors.append(f"calendar_peg.date {raw!r} must be an ISO date")
    if not str(peg.get("basis") or "").strip():
        errors.append("calendar_peg.basis states why this date matters")
    return errors


# ------------------------------------------------------- thermal age ramp

def thermal_age_ramp(ages: np.ndarray, age_max: float | None = None,
                     hot_k: float = 9_500.0,
                     cold_k: float = 1_800.0) -> dict[str, np.ndarray]:
    """Blackbody cooling colours for particle ages (P6.2).

    Age maps log-linearly from hot_k blue-white to cold_k ember
    through stellar_color.blackbody_linear_rgb. Crisp point tracers
    only: no smoke, no fluid shader (What Not To Build number 1).
    """
    age = np.asarray(ages, dtype=np.float64)
    if age.size == 0:
        raise ValueError("ages must not be empty")
    top = float(age_max) if age_max is not None else float(age.max())
    if top <= 0.0:
        raise ValueError("age_max must be positive")
    frac = np.clip(age / top, 0.0, 1.0)
    temps = np.exp(math.log(float(hot_k))
                   + frac * (math.log(float(cold_k)) - math.log(float(hot_k))))
    colours = np.array([blackbody_linear_rgb(float(t)) for t in temps],
                       dtype=np.float64)
    return {"temperature_k": temps, "linear_rgb": colours, "age_frac": frac}


# ---------------------------------------------------------- landmark dwell

def _dwell_bump(x: np.ndarray) -> np.ndarray:
    """C2 bump: (1 - x^2)^3 inside |x| < 1, else 0."""
    out = np.zeros_like(x)
    inside = np.abs(x) < 1.0
    out[inside] = (1.0 - x[inside] ** 2) ** 3
    return out


def landmark_dwell_g(u: float | np.ndarray,
                     dwell_stops: Sequence[float],
                     duration_sec: float,
                     dwell_sec: float = 1.8,
                     rate_floor: float = 0.28,
                     azimuth_rate_deg_s: float = 1.8) -> np.ndarray:
    """Zoom-progress warp with dwell dips at landmark stops.

    Returns g(u) in [0, 1], monotonic, with the log-zoom rate
    dipping to rate_floor of cruise for about dwell_sec around each
    stop in dwell_stops (u positions of named shell or rung
    crossings). The warp is a normalised integral of the rate
    profile, so endpoints stay pinned and the rate profile is C2.
    Azimuth keeps drifting at azimuth_rate_deg_s through the dwell,
    so frames never freeze; a rate under the 1.8 deg/s floor fails.
    """
    stops = [float(s) for s in dwell_stops]
    if not stops:
        raise ValueError("dwell_stops must name at least one stop")
    if any(not 0.05 < s < 0.95 for s in stops):
        raise ValueError("dwell_stops u positions must be in (0.05, 0.95)")
    if stops != sorted(stops) or len(set(stops)) != len(stops):
        raise ValueError("dwell_stops must be sorted and unique")
    if float(duration_sec) <= 0.0 or float(dwell_sec) <= 0.0:
        raise ValueError("duration_sec and dwell_sec must be positive")
    if not 0.0 < float(rate_floor) < 1.0:
        raise ValueError("rate_floor must be in (0, 1)")
    if float(azimuth_rate_deg_s) < 1.8:
        raise ValueError("azimuth drift through a dwell must stay at or "
                         "above 1.8 deg/s so frames never freeze")
    half_width_u = 0.5 * float(dwell_sec) / float(duration_sec)
    for a, b in zip(stops, stops[1:]):
        if b - a < 2.0 * half_width_u:
            raise ValueError("dwell_stops are closer than one dwell "
                             "window; merge them")
    grid = np.linspace(0.0, 1.0, 4001)
    rate = np.ones_like(grid)
    for stop in stops:
        rate -= (1.0 - float(rate_floor)) * _dwell_bump(
            (grid - stop) / half_width_u)
    rate = np.clip(rate, float(rate_floor), 1.0)
    cumulative = np.concatenate((
        [0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(grid))))
    cumulative /= cumulative[-1]
    return np.interp(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0),
                     grid, cumulative)


def landmark_dwell_rate(u: float | np.ndarray,
                        dwell_stops: Sequence[float],
                        duration_sec: float,
                        dwell_sec: float = 1.8,
                        rate_floor: float = 0.28) -> np.ndarray:
    """Relative log-zoom rate at u under the dwell warp (1 = cruise)."""
    half_width_u = 0.5 * float(dwell_sec) / float(duration_sec)
    x = np.asarray(u, dtype=np.float64)
    rate = np.ones_like(x)
    for stop in dwell_stops:
        rate = rate - (1.0 - float(rate_floor)) * _dwell_bump(
            (x - float(stop)) / half_width_u)
    return np.clip(rate, float(rate_floor), 1.0)


# ------------------------------------------------------------ spin race

PLANET_ORDER = ("Mercury", "Venus", "Earth", "Mars",
                "Jupiter", "Saturn", "Uranus", "Neptune")


def _display_radius_units(radius_km: float) -> float:
    """Log-compressed display radius, disclosed on the film.

    True radii would make Mercury 3 percent of Jupiter's width and
    unreadable. The compression is display only; cards and the
    reference grid carry true periods, and the SCRIPT states the
    radius compression.
    """
    lo, hi = math.log10(BODY_RADII_KM["Mercury"]), math.log10(
        BODY_RADII_KM["Jupiter"])
    frac = (math.log10(float(radius_km)) - lo) / (hi - lo)
    return 0.35 + 0.85 * float(np.clip(frac, 0.0, 1.0))


def comparative_lineup(bodies: Sequence[str] = PLANET_ORDER,
                       clock_hours_per_sec: float = 6.0,
                       duration_sec: float = 45.0,
                       spacing_units: float = 2.6,
                       arc_depth_units: float = 1.8) -> list[dict[str, Any]]:
    """Staggered 3D lineup rows for the spin race (P6.2).

    One shared clock drives every body at its true signed IAU 2018
    sidereal period. Retrograde bodies (Venus, Uranus) get negative
    revolutions and a backward marker. Solar day is reported beside
    sidereal period because the two differ most where viewers
    expect a simple answer: Venus spins in 243 days and its solar
    day runs about 117 days the other way.
    """
    if float(clock_hours_per_sec) <= 0.0 or float(duration_sec) <= 0.0:
        raise ValueError("clock and duration must be positive")
    rows = []
    count = len(bodies)
    film_hours = float(clock_hours_per_sec) * float(duration_sec)
    for index, body in enumerate(bodies):
        name = str(body).strip().title()
        period_days = sidereal_period_days(name)
        period_hours = period_days * 24.0
        orbital = ORBITAL_PERIOD_DAYS[name.lower()]
        solar = solar_day_days(name, orbital)
        centred = index - (count - 1) / 2.0
        rows.append({
            "body": name,
            "index": index,
            "position_units": (
                centred * float(spacing_units),
                -float(arc_depth_units) * (centred / max(count / 2.0, 1.0)) ** 2,
                0.0),
            "radius_km": BODY_RADII_KM[name],
            "display_radius_units": _display_radius_units(BODY_RADII_KM[name]),
            "sidereal_period_hours": period_hours,
            "sidereal_period_days": period_days,
            "solar_day_days": solar,
            "axial_tilt_deg": axial_tilt_deg(name, 2451545.0),
            "retrograde": period_days < 0.0,
            "revolutions_in_film": film_hours / period_hours,
            "clock_hours_per_sec": float(clock_hours_per_sec),
        })
    return rows


def spin_race_truth(bodies: Sequence[str] = PLANET_ORDER,
                    clock_hours_per_sec: float = 6.0,
                    duration_sec: float = 45.0) -> dict[str, float]:
    """Flat truth dict for claims and the reference grid."""
    rows = comparative_lineup(bodies, clock_hours_per_sec, duration_sec)
    truth: dict[str, float] = {
        "spin_race_clock_hours_per_sec": float(clock_hours_per_sec),
        "spin_race_body_count": float(len(rows)),
    }
    for row in rows:
        key = row["body"].lower()
        truth[f"{key}_sidereal_period_hours"] = abs(row["sidereal_period_hours"])
        truth[f"{key}_axial_tilt_deg"] = row["axial_tilt_deg"]
        truth[f"{key}_revolutions_in_film"] = row["revolutions_in_film"]
    return truth


# ------------------------------------------------- vertical solar stack

STACK_ORDER = ("Sun",) + PLANET_ORDER
# Display radii are log-compressed like the lineup (true radii would
# make Mercury a dot beside Jupiter and the Sun would fill the
# frame). The Sun row draws a granulated limb disc at 0.58 units.
# Adjacent radii sum to less than the 1.0-unit row step, so no
# globe overlaps its neighbour; Saturn's ring outer edge
# (2.35 x 0.40 = 0.94) also stays inside one step. The first
# cut (Jupiter 0.54 + Saturn 0.50) overlapped in preview.
STACK_DISPLAY_RADII = {
    "Sun": 0.58, "Mercury": 0.26, "Venus": 0.35, "Earth": 0.36,
    "Mars": 0.30, "Jupiter": 0.46, "Saturn": 0.40, "Uranus": 0.38,
    "Neptune": 0.37,
}
STACK_X_UNITS = -2.05
STACK_TOP_Z_UNITS = 4.0
STACK_STEP_Z_UNITS = 1.0


def vertical_solar_stack(clock_hours_per_sec: float = 6.0,
                         duration_sec: float = 45.0) -> list[dict[str, Any]]:
    """Nine-row vertical stack rows, Sun limb cap to Neptune.

    Bodies stack down the left column (x_u about 0.24 at the
    infographic framing) at 1.0-unit z steps, spinning on one shared
    clock at true signed IAU 2018 sidereal periods, same truth as
    comparative_lineup. The Sun row carries the granulated star
    build; its spin uses the equatorial sidereal period about
    25.4 days. Display radii are log-compressed and disclosed.
    """
    if float(clock_hours_per_sec) <= 0.0 or float(duration_sec) <= 0.0:
        raise ValueError("clock and duration must be positive")
    film_hours = float(clock_hours_per_sec) * float(duration_sec)
    rows = []
    for index, body in enumerate(STACK_ORDER):
        if body == "Sun":
            period_hours = 25.38 * 24.0
            tilt = 7.25
        else:
            period_hours = sidereal_period_days(body) * 24.0
            tilt = axial_tilt_deg(body, 2451545.0)
        rows.append({
            "body": body,
            "index": index,
            "position_units": (
                STACK_X_UNITS, 0.0,
                STACK_TOP_Z_UNITS - index * STACK_STEP_Z_UNITS),
            "radius_km": BODY_RADII_KM[body],
            "diameter_km": 2.0 * BODY_RADII_KM[body],
            "display_radius_units": STACK_DISPLAY_RADII[body],
            "sidereal_period_hours": period_hours,
            "axial_tilt_deg": tilt,
            "retrograde": period_hours < 0.0,
            "revolutions_in_film": film_hours / period_hours,
            "clock_hours_per_sec": float(clock_hours_per_sec),
        })
    return rows


def vertical_stack_truth(clock_hours_per_sec: float = 6.0,
                         duration_sec: float = 45.0) -> dict[str, float]:
    """Flat truth dict for stacked-infographic claims and rows."""
    rows = vertical_solar_stack(clock_hours_per_sec, duration_sec)
    truth: dict[str, float] = {
        "stack_body_count": float(len(rows)),
        "stack_clock_hours_per_sec": float(clock_hours_per_sec),
    }
    for row in rows:
        key = row["body"].lower()
        truth[f"{key}_diameter_km"] = float(row["diameter_km"])
        truth[f"{key}_sidereal_period_hours"] = abs(
            row["sidereal_period_hours"])
        truth[f"{key}_axial_tilt_deg"] = float(row["axial_tilt_deg"])
        truth[f"{key}_revolutions_in_film"] = float(
            row["revolutions_in_film"])
    return truth
