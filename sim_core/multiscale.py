"""Camera-relative multi-scale coordinate graph (``cosmic_zoom_v1``).

Rig v3 Phase 3, feature F3.1/F3.3. One continuous camera pullback spans up
to 16 orders of magnitude (planetary moons to the Cosmic Web) with no
float32 vertex collapse and no near/far plane clipping.

Design, per the Rig v3 plan section 3.3.1:

- Every actor keeps its true physical coordinate ``r_phys`` in AU in
  ``sim_truth``. Nothing in this module changes a physical number.
- The spec declares a smooth log-scale camera trajectory
  ``L(t) = log10(field_radius_au(t))`` through keyframes. ``L(t)`` is a
  C2 cubic spline, so camera scale velocity and acceleration are both
  continuous and the pullback never visibly kicks.
- At each frame, relative physical vectors ``d_au`` map into scene units
  through the radially compressed shell law

      r_scene = R_ref * asinh(||d_au|| / (alpha * 10**L(t)))

  with direction preserved. Structures near the current field radius sit
  near ``R_ref * asinh(1)`` scene units, inner shells shrink smoothly
  toward the home pin at the origin, and outer shells emerge smoothly
  from the periphery. Ordering by physical radius is preserved at every
  ``L`` because ``asinh`` is strictly increasing.
- Every on-screen readout (SPAN, distance, speed) is computed from the
  physical value, never from scene units. ``span_readout`` does that
  conversion and picks the display unit.

Display scaling is declared here and in the spec ``scene_map``; the
physical truth stays in ``truth_frames.npz`` (truth vs scene-map rule,
SIMULATION-RUBRIC.md). Decision D8: a live physical scale indicator is
mandatory in multi-scale films, which is what ``span_readout`` feeds.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Exact / defined constants, with sources.
# ---------------------------------------------------------------------------

#: Astronomical unit in km. Exact by IAU 2012 Resolution B2 definition.
AU_KM: float = 149_597_870.700

#: Speed of light in km/s. Exact SI defined value.
C_KM_S: float = 299_792.458

#: Julian year in seconds (365.25 d), the IAU light-year basis.
JULIAN_YEAR_S: float = 365.25 * 86_400.0

#: Light-year in km: c times one Julian year (IAU definition).
LY_KM: float = C_KM_S * JULIAN_YEAR_S

#: Light-year in AU, derived from the two exact values above.
LY_AU: float = LY_KM / AU_KM

#: Parsec in AU. IAU 2015 Resolution B2: 1 pc = 648000/pi AU exactly.
PC_AU: float = 648_000.0 / math.pi

#: Megaparsec in AU, derived from the IAU parsec definition.
MPC_AU: float = PC_AU * 1.0e6

#: Kiloparsec in AU, convenience.
KPC_AU: float = PC_AU * 1.0e3

#: Million light-years in AU, convenience for span readouts.
MLY_AU: float = LY_AU * 1.0e6


# ---------------------------------------------------------------------------
# Log-scale camera trajectory L(t).
# ---------------------------------------------------------------------------


def log_scale_trajectory(
    keyframes: Sequence[tuple[float, float]],
    query_t: float | np.ndarray,
) -> float | np.ndarray:
    """Evaluate the C2 log-scale trajectory ``L(t)`` at ``query_t``.

    ``keyframes`` is a sequence of ``(t_sec, L)`` pairs with strictly
    increasing times, where ``L = log10(field_radius_au)``. Between
    keyframes ``L(t)`` is a natural cubic spline, which is C2 continuous
    (value, first derivative, and second derivative all match at every
    knot), so the camera scale never kicks. Outside the keyframe range
    the value clamps to the nearest end keyframe, which keeps a loop
    return leg honest: author the return as explicit keyframes.

    With exactly two keyframes the trajectory is the straight line
    between them (second derivative zero everywhere, still C2).

    Returns a float for scalar ``query_t`` and an ndarray otherwise.
    """
    if len(keyframes) < 2:
        raise ValueError("log_scale_trajectory needs at least 2 keyframes")
    t_knots = np.array([float(k[0]) for k in keyframes], dtype=float)
    l_knots = np.array([float(k[1]) for k in keyframes], dtype=float)
    if np.any(np.diff(t_knots) <= 0.0):
        raise ValueError("keyframe times must be strictly increasing")
    if not np.all(np.isfinite(l_knots)):
        raise ValueError("keyframe L values must be finite")

    scalar = np.ndim(query_t) == 0
    q = np.atleast_1d(np.asarray(query_t, dtype=float))
    q_clamped = np.clip(q, t_knots[0], t_knots[-1])

    if len(keyframes) == 2:
        out = np.interp(q_clamped, t_knots, l_knots)
    else:
        # Imported here so the module stays light for callers that only
        # need the shell map; scipy is a declared rig dependency.
        from scipy.interpolate import CubicSpline

        spline = CubicSpline(t_knots, l_knots, bc_type="natural")
        out = np.asarray(spline(q_clamped), dtype=float)

    if scalar:
        return float(out[0])
    return out


def field_radius_au(L: float | np.ndarray) -> float | np.ndarray:
    """Field radius in AU for log-scale value ``L`` (``10**L``)."""
    return 10.0 ** L


# ---------------------------------------------------------------------------
# Shell map: physical AU vectors to scene units.
# ---------------------------------------------------------------------------


def shell_map(
    d_au: np.ndarray,
    L: float | np.ndarray,
    R_ref: float = 10.0,
    alpha: float = 1.0,
) -> np.ndarray:
    """Map physical relative vectors (AU) into camera scene units.

    ``d_au`` has shape ``(3,)`` for one vector or ``(N, 3)`` for a batch,
    measured from the home anchor. ``L`` is the current log-scale value,
    either a scalar applied to every vector or one value per row.

    Scene radius is ``R_ref * asinh(||d_au|| / (alpha * 10**L))`` and
    direction is preserved exactly. The zero vector maps to the origin,
    which is where the home pin sits. Radius ordering is preserved at
    every ``L`` because ``asinh`` is strictly increasing, so nested
    shells never cross on screen.
    """
    if R_ref <= 0.0:
        raise ValueError("R_ref must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    d = np.asarray(d_au, dtype=float)
    single = d.ndim == 1
    if single:
        if d.shape != (3,):
            raise ValueError(f"d_au vector must have shape (3,), got {d.shape}")
        d = d.reshape(1, 3)
    elif d.ndim != 2 or d.shape[1] != 3:
        raise ValueError(f"d_au must have shape (3,) or (N, 3), got {d.shape}")

    l_arr = np.asarray(L, dtype=float)
    if l_arr.ndim == 0:
        scale = np.full(d.shape[0], alpha * 10.0 ** float(l_arr))
    else:
        l_flat = l_arr.reshape(-1)
        if l_flat.shape[0] != d.shape[0]:
            raise ValueError(
                f"L has {l_flat.shape[0]} values for {d.shape[0]} vectors"
            )
        scale = alpha * 10.0 ** l_flat

    norm = np.linalg.norm(d, axis=1)
    scene_radius = R_ref * np.arcsinh(norm / scale)
    # Direction preserved; zero vector stays at the origin.
    factor = np.where(norm > 0.0, scene_radius / np.where(norm > 0.0, norm, 1.0), 0.0)
    out = d * factor[:, None]
    if single:
        return out[0]
    return out


def shell_radius(norm_au: float | np.ndarray, L: float, R_ref: float = 10.0,
                 alpha: float = 1.0) -> float | np.ndarray:
    """Scene radius for a physical radius in AU. Scalar companion to shell_map."""
    if R_ref <= 0.0 or alpha <= 0.0:
        raise ValueError("R_ref and alpha must be positive")
    return R_ref * np.arcsinh(np.asarray(norm_au, dtype=float) / (alpha * 10.0 ** L))


# ---------------------------------------------------------------------------
# Live physical SPAN readout (decision D8 scale indicator).
# ---------------------------------------------------------------------------


def span_readout(field_radius_au_value: float) -> tuple[float, str]:
    """Live SPAN readout for a field radius in AU.

    Returns ``(value, unit)`` for the full span across the field, which
    is twice the field radius, converted from the physical value. Unit
    ladder follows the plan: km, AU, ly, kpc, Mly. Thresholds keep the
    printed number in a readable band:

    - span under 0.05 AU: km (planetary and moon scales)
    - span under 5,000 AU: AU (Solar System through the heliopause and
      the Voyager light-day ring at 173 AU radius)
    - span under 3,000 ly: ly (nearby stars, Radcliffe Wave)
    - span under 1,000 kpc: kpc (Milky Way, Fermi Bubbles, Local Group)
    - otherwise: Mly (superclusters, Cosmic Web)
    """
    if not math.isfinite(field_radius_au_value) or field_radius_au_value <= 0.0:
        raise ValueError("field radius must be a positive finite AU value")
    span_au = 2.0 * float(field_radius_au_value)
    if span_au < 0.05:
        return span_au * AU_KM, "km"
    if span_au < 5_000.0:
        return span_au, "AU"
    span_ly = span_au / LY_AU
    if span_ly < 3_000.0:
        return span_ly, "ly"
    span_kpc = span_au / KPC_AU
    if span_kpc < 1_000.0:
        return span_kpc, "kpc"
    return span_au / MLY_AU, "Mly"


def format_span(field_radius_au_value: float) -> str:
    """Formatted SPAN string, for example ``SPAN 242 AU`` at the heliopause."""
    value, unit = span_readout(field_radius_au_value)
    if value >= 100.0:
        text = f"{value:,.0f}"
    elif value >= 10.0:
        text = f"{value:,.1f}"
    else:
        text = f"{value:,.2f}"
    return f"SPAN {text} {unit}"


# ---------------------------------------------------------------------------
# Scale-window handoff fades (F3.3).
# ---------------------------------------------------------------------------


def _smoothstep(x: float | np.ndarray) -> float | np.ndarray:
    """Clamped smoothstep, 0 at x<=0, 1 at x>=1, C1 at both ends."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def scale_window_alpha(
    span_au: float,
    visible_min_au: float,
    visible_max_au: float,
    fade_dex: float = 1.0,
) -> float:
    """Visibility alpha for an actor inside a scale window.

    ``span_au`` is the current field span in AU (twice the field
    radius). The actor is fully visible while the span sits inside
    ``[visible_min_au, visible_max_au]`` and fades smoothly in log
    space across ``fade_dex`` decades centered on each edge, so inner
    planet discs fade out as the camera pulls past them and outer
    structures fade in from the periphery with no popping.

    Pass ``visible_min_au <= 0`` for no lower fade and
    ``visible_max_au = inf`` for no upper fade.
    """
    if span_au <= 0.0 or not math.isfinite(span_au):
        raise ValueError("span_au must be a positive finite value")
    if fade_dex <= 0.0:
        raise ValueError("fade_dex must be positive")
    log_span = math.log10(span_au)
    alpha = 1.0
    if visible_min_au > 0.0:
        # Rises 0 to 1 across fade_dex centered on the lower edge.
        alpha *= float(
            _smoothstep((log_span - math.log10(visible_min_au)) / fade_dex + 0.5)
        )
    if math.isfinite(visible_max_au):
        if visible_max_au <= 0.0:
            raise ValueError("visible_max_au must be positive or inf")
        # Falls 1 to 0 across fade_dex centered on the upper edge.
        alpha *= float(
            _smoothstep((math.log10(visible_max_au) - log_span) / fade_dex + 0.5)
        )
    return min(1.0, max(0.0, alpha))


# ---------------------------------------------------------------------------
# Persistent home pin label handoff (F3.3).
# ---------------------------------------------------------------------------

#: L below this reads as the Earth neighbourhood (field radius under
#: about 10 AU, inner Solar System).
EARTH_LABEL_MAX_L: float = 1.0

#: L below this reads as the Solar System (field radius under 10^7 AU,
#: about 158 ly, still inside our local stellar neighbourhood). Above
#: it the pin names the Milky Way.
SOLAR_SYSTEM_LABEL_MAX_L: float = 7.0


def home_pin_label(L: float) -> str:
    """Home pin text for log-scale value ``L``.

    The pin stays locked to the home anchor at every scale; only its
    name hands off as the field widens: Earth, then Solar System, then
    Milky Way.
    """
    if L < EARTH_LABEL_MAX_L:
        return "YOU ARE HERE \u00b7 EARTH"
    if L < SOLAR_SYSTEM_LABEL_MAX_L:
        return "YOU ARE HERE \u00b7 SOLAR SYSTEM"
    return "YOU ARE HERE \u00b7 MILKY WAY"


# ---------------------------------------------------------------------------
# Label declutter (F3.3, Gate B2 budget: at most 5 active labels).
# ---------------------------------------------------------------------------


def declutter_labels(
    labels: Iterable[Mapping],
    max_visible: int = 5,
    min_visibility_frames: int = 24,
) -> list[dict]:
    """Pick the labels allowed on screen this frame.

    Each label is a mapping with at least ``name``, ``priority`` (higher
    wins), and ``alpha`` (current scale-window fade). A label may carry
    ``visible_frames``, how many consecutive frames it has been a
    candidate; labels under ``min_visibility_frames`` are held back so
    nothing flickers on for a few frames during a scale handoff. A
    label with no ``visible_frames`` field counts as long-lived.

    Labels with ``alpha <= 0.05`` are dropped as effectively invisible.
    Survivors are ranked by priority, then alpha, and capped at
    ``max_visible``. Returns copies of the winning label dicts in rank
    order.
    """
    if max_visible < 0:
        raise ValueError("max_visible must be non-negative")
    candidates: list[dict] = []
    for label in labels:
        alpha = float(label.get("alpha", 1.0))
        if alpha <= 0.05:
            continue
        visible_frames = label.get("visible_frames")
        if visible_frames is not None and int(visible_frames) < min_visibility_frames:
            continue
        candidates.append(dict(label))
    candidates.sort(
        key=lambda lab: (float(lab.get("priority", 0.0)), float(lab.get("alpha", 1.0))),
        reverse=True,
    )
    return candidates[:max_visible]
