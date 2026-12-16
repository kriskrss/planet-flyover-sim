"""Deeper Well, Lighter Step bake: Earth and Uranus side by side in wells,
and Sirius B: Half the Mass, Deeper Well (Earth, Sirius A and Sirius B).

Truth method: a constants computation from published values, in
the manner of the size_weight bake. The table is the published
radii and masses of Earth and Uranus, declared in the film spec
from the NASA Planetary Fact Sheet:

- Earth: radius 6,371.0 km, mass 5.9724 x 10^24 kg.
- Uranus: radius 25,559.0 km (equatorial, 1-bar surface), mass
  8.681 x 10^25 kg (14.54 Earth masses).

The Sirius B film adds, from Bond et al. 2017 (HST astrometry):

- Sirius A: radius 1,191,438 km (1.711 solar radii), mass
  2.063 solar masses.
- Sirius B: radius 5,844.0 km, mass 1.018 solar masses (half of
  Sirius A's), compressing that mass into a ball smaller than
  Earth, so its escape speed runs to 6,800 km/s, ten times
  Sirius A's 678 km/s, and its well drops to 11.52 units
  against Sirius A's 8.18.

Everything on screen is computed from that table in this module,
with the SI gravitational constant: each body's mean density,
surface gravity and escape speed, its width and mass ratios
against Earth, and the depth of its gravity well.

Well depth follows escape speed under the well ladder scale,
the gravity sheet line's declared depth measure
(sim_core/rogue_well_math.py ladder_depth, the same map as
sim_core/gravity_sheet.py ladder_display_depth): a log map on
surface potential with the Moon's escape speed as the
reference, so the Moon lands at about 0.5 units and a black
hole at the 17-unit cap. Earth (11.19 km/s) sits at 2.27 units
and Uranus (21.29 km/s) at 3.18 units. The wider planet digs
the deeper well, yet its 1-bar surface pull is 8.87 m/s^2
against Earth's 9.82 m/s^2, because its radius is four times
wider. That contrast is the film.

Display mapping: every body's drawn radius is its true radius
times one shared declared factor (display_units_per_km), so the
bodies keep their true relative sizes: Uranus drawn 4.01
times Earth's radius, Sirius B drawn 0.92 times Earth's. One
body may declare drawn_radius_units instead: Sirius A, 187
Earth widths wide at true scale, is drawn at 3.60 units, 1/47
of its true relative size, so all three wells fit one sheet;
the override is recorded in the truth summary and disclosed in
the film's SCRIPT.md, while its funnel depth, mass, radius and
escape speed stay exact. Each well is a funnel of Plummer profile,
z = -depth x eps / sqrt(r^2 + eps^2), with eps set to 1.5 times
the body's drawn radius, tapered to the flat sheet at the rim.
The body rests with its lower pole at the funnel's lowest
point, so the funnel curves under the body and ends at it.
The wells are static: no simulated time passes, and the film
is one fixed comparison with a moving camera.

The tangent slope line at each body's 1-bar surface is the
tangent to its funnel profile at the body's drawn radius, in
the radial-vertical plane through the body on its outer side
(the side away from the other body). It touches the funnel
where the surface meets the wall and lifts away from it, so it
reads as the slope of the wall at the surface. Earth's wall
pitches about 33 degrees at its surface; Uranus's about 13
degrees, roughly 2.9 times flatter.

There is no integrator here, so there is no energy or
angular-momentum drift to measure: the bake records both
drifts as 0.0 (constants computation) and enforces hard checks
on the quantities the film actually prints, the well depths,
escape speeds, surface pulls and slope angles, following the
sim 13 precedent.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.well_comparison_math import (
    body_stats,
    funnel_slope,
    funnel_z,
    ladder_depth,
    smoothstep_ramp,
    tangent_line,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"

# The ladder depth map is normalised on the Moon's escape speed
# (NASA Planetary Fact Sheet: radius 1,737.4 km, mass
# 7.342 x 10^22 kg), which lands the Moon's well at about 0.5
# units. The Moon is not a subject of this film; the reference
# values are module constants so the bake and the tests derive
# the same depths from the same inputs.
MOON_RADIUS_KM = 1737.4
MOON_MASS_KG = 7.342e22

# Hard-check windows: the measured value must fall inside each
# window, or the bake fails. Windows are wide enough for
# fact-sheet rounding and narrow enough to catch a wrong body,
# a wrong unit, or a broken depth map. A body absent from a film
# is simply not checked: the Uranus windows apply to the
# Uranus film, the Sirius windows to the Sirius B film.
V_ESC_WINDOWS_KMS = {
    "Earth": (11.0, 11.4),
    "Uranus": (21.0, 21.6),
    "Sirius A": (670.0, 686.0),
    "Sirius B": (6700.0, 6900.0),
    "Sun today": (610.0, 625.0),
    "Red giant peak": (30.0, 34.0),
    "White dwarf": (3900.0, 4100.0),
}
G_WINDOWS_MS2 = {
    "Earth": (9.7, 9.9),
    "Uranus": (8.7, 9.0),
    "Sirius A": (185.0, 200.0),
    "Sirius B": (3.8e6, 4.1e6),
    "Sun today": (270.0, 280.0),
    "Red giant peak": (0.0, 0.01),
    "White dwarf": (8.5e5, 9.2e5),
}
DEPTH_WINDOWS_UNITS = {
    "Earth": (2.2, 2.35),
    "Uranus": (3.1, 3.26),
    "Sirius A": (8.05, 8.3),
    "Sirius B": (11.4, 11.65),
    "Sun today": (7.9, 8.2),
    "Red giant peak": (3.6, 3.9),
    "White dwarf": (10.6, 10.9),
}
# The one-star-three-wells film's story, checked only when a
# stages film is baked: the red giant's well shallows below
# today's Sun, the white dwarf's plunges deeper than today's,
# the white dwarf escapes about six and a half times faster
# than today's Sun, Jupiter's ring widens 1.85-fold, and the
# red giant is 256 Sun radii wide.
STAGE_ESCAPE_RATIO_WINDOW = (6.3, 6.6)
STAGE_RING_WIDEN_WINDOW = (1.8, 1.9)
STAGE_RG_RADIUS_RATIO_WINDOW = (250.0, 262.0)
MASS_RATIO_WINDOW = (14.3, 14.8)
WIDTH_RATIO_WINDOW = (3.95, 4.05)
# Earth's funnel wall must pitch at least twice as steeply as
# Uranus's at the 1-bar surface, or the Uranus film's story fails.
MIN_SLOPE_RATIO = 2.0
# The Sirius B film's story, checked only when both Sirius
# stars are present: B sits at least 3 ladder units deeper than
# A, escapes about ten times faster, and is the smaller ball.
SIRIUS_DEPTH_GAP_WINDOW = (3.2, 3.5)
SIRIUS_ESCAPE_RATIO_WINDOW = (9.5, 10.5)
SIRIUS_MASS_RATIO_WINDOW = (1.9, 2.15)


def _tan_half_fov(camera_spec: Any) -> float:
    """tan(fov_x / 2) for the spec's portrait camera (Fix 5).

    Portrait specs authored at lens 30 mm resolve to an effective
    53.333 mm on the 36 mm sensor, so tan(fov_x / 2) = 18 / 53.333.
    An explicit fov_x_deg or lens_mm in the spec wins instead.
    """
    fov_x = getattr(camera_spec, "fov_x_deg", None)
    if fov_x is not None:
        return math.tan(math.radians(float(fov_x)) * 0.5)
    lens = float(getattr(camera_spec, "lens_mm", 30.0))
    explicit = "lens_mm" in getattr(camera_spec, "model_fields_set", set())
    width = 1080
    height = 1920
    if not explicit and str(getattr(camera_spec, "sensor_fit", "HORIZONTAL")).upper() == "HORIZONTAL" and height > width:
        lens = lens * height / width
    return 18.0 / lens


def well_comparison_table(spec: Any) -> list[dict[str, Any]]:
    """The full computed table for the spec's declared bodies."""
    cfg = spec.subjects.well_comparison
    if cfg is None:
        raise ValueError("well_comparison template requires subjects.well_comparison")
    ref = next(b for b in cfg.bodies if b.reference)
    moon_stats = body_stats(float(cfg.moon_radius_km), float(cfg.moon_mass_kg))
    v_ref = moon_stats["v_esc_kms"]
    rows: list[dict[str, Any]] = []
    for body in cfg.bodies:
        stats = body_stats(float(body.radius_km), float(body.mass_kg))
        # A body may declare its drawn radius outright (Sirius A:
        # its true relative size, 187 Earth widths, cannot fit the
        # row). Every other quantity still comes from the true
        # radius and mass, and the override is recorded in the row
        # and the truth summary so the film can disclose it.
        if body.drawn_radius_units is not None:
            radius_units = float(body.drawn_radius_units)
            drawn_override = True
        else:
            radius_units = float(body.radius_km) * float(cfg.display_units_per_km)
            drawn_override = False
        depth = ladder_depth(stats["v_esc_kms"], v_ref)
        eps = float(cfg.funnel_eps_factor) * radius_units
        rim = float(cfg.funnel_rim_units)
        tan = tangent_line(
            radius_units, depth, eps, rim, float(cfg.slope_half_len_units)
        )
        # The tangent line sits on the body's outer side, away from
        # the other body, in the radial-vertical plane facing the
        # camera: side s = sign(x).
        side = 1.0 if float(body.x_units) >= 0.0 else -1.0
        point_xyz = np.array(
            [
                float(body.x_units) + side * tan["r"],
                0.0,
                tan["z"],
            ],
            dtype=np.float64,
        )
        dir_xyz = np.array(
            [side * tan["dir_r"], 0.0, tan["dir_z"]], dtype=np.float64
        )
        rows.append(
            {
                "name": body.name,
                "x_units": float(body.x_units),
                "radius_km": float(body.radius_km),
                "mass_kg": float(body.mass_kg),
                "density_kg_m3": stats["density_kg_m3"],
                "g_ms2": stats["g_ms2"],
                "v_esc_kms": stats["v_esc_kms"],
                "width_ratio": float(body.radius_km) / float(ref.radius_km),
                "mass_ratio": float(body.mass_kg) / float(ref.mass_kg),
                "radius_units": radius_units,
                "drawn_radius_override": drawn_override,
                "depth_units": depth,
                "eps_units": eps,
                "rim_units": rim,
                "reference": bool(body.reference),
                "slope_angle_deg": tan["angle_deg"],
                "slope_value": tan["slope"],
                "slope_point_xyz": point_xyz,
                "slope_dir_xyz": dir_xyz,
                "slope_side": side,
            }
        )
    return rows


def _stage_row(stage: Any, cfg: Any, ref_radius_km: float, ref_mass_kg: float) -> dict[str, Any]:
    """The computed row for one stage of a stages film.

    Same quantities as a well_comparison_table row, from the
    stage's published radius and mass: density, surface pull and
    escape speed from body_stats, well depth from ladder_depth
    on the Moon's escape speed, and the tangent slope at the
    stage's drawn radius. The stage's drawn radius is declared
    outright (the true relative sizes across stages cannot fit
    one sheet), so drawn_radius_override is always true here.
    """
    stats = body_stats(float(stage.radius_km), float(stage.mass_kg))
    moon_stats = body_stats(float(cfg.moon_radius_km), float(cfg.moon_mass_kg))
    depth = ladder_depth(stats["v_esc_kms"], moon_stats["v_esc_kms"])
    radius_units = float(stage.drawn_radius_units)
    eps = float(cfg.funnel_eps_factor) * radius_units
    rim = float(cfg.funnel_rim_units)
    tan = tangent_line(
        radius_units, depth, eps, rim, float(cfg.slope_half_len_units)
    )
    return {
        "name": stage.name,
        "radius_km": float(stage.radius_km),
        "mass_kg": float(stage.mass_kg),
        "density_kg_m3": stats["density_kg_m3"],
        "g_ms2": stats["g_ms2"],
        "v_esc_kms": stats["v_esc_kms"],
        "width_ratio": float(stage.radius_km) / float(ref_radius_km),
        "mass_ratio": float(stage.mass_kg) / float(ref_mass_kg),
        "radius_units": radius_units,
        "drawn_radius_override": True,
        "depth_units": depth,
        "eps_units": eps,
        "rim_units": rim,
        "slope_angle_deg": tan["angle_deg"],
        "slope_value": tan["slope"],
        "clock_text": stage.clock_text,
        "card_title": stage.card_title,
        "card_notes": list(stage.card_notes),
        "hold_start_sec": float(stage.hold_start_sec),
        "hold_end_sec": float(stage.hold_end_sec),
        "ring_radius_units": float(stage.ring_radius_units),
        "body_hex": stage.body_hex,
        "emissive_strength": float(stage.emissive_strength),
    }


def _stage_position(t_sec: np.ndarray, stages: list[Any]) -> np.ndarray:
    """Stage position per frame: 0.0, 1.0 or 2.0 on the holds.

    Smoothsteps across the gaps between holds, so a stage
    position of 0.5 is halfway through the first transition.
    """
    pos = np.zeros_like(np.asarray(t_sec, dtype=np.float64))
    for i in range(len(stages) - 1):
        pos = pos + smoothstep_ramp(
            t_sec,
            float(stages[i].hold_end_sec),
            float(stages[i + 1].hold_start_sec),
        )
    return pos


def _interp_stages(pos: np.ndarray, values: list[float]) -> np.ndarray:
    """Piecewise-linear interpolation of a stage quantity.

    pos is the stage position (0, 1, 2 on the holds); the
    smoothstep inside _stage_position already eases the
    transitions, so linear interpolation between stage values
    is enough here.
    """
    return np.interp(
        pos,
        [0.0, 1.0, 2.0],
        [float(v) for v in values],
    )


def bake_well_comparison(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a well_comparison film."""
    cfg = spec.subjects.well_comparison
    if cfg is None:
        raise ValueError("well_comparison films must declare subjects.well_comparison")
    rows = well_comparison_table(spec)
    names = [row["name"] for row in rows]
    ref = next(r for r in rows if r["reference"])

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    # A stages film steps one body through three lives on one
    # sheet: the stage rows carry the story, and the single body
    # row is the stage-1 seat the camera and the sheet anchor on.
    # The stage-1 row must match the first stage's published
    # values, or the sheet would open on the wrong Sun.
    stages = getattr(cfg, "stages", None)
    stage_rows: list[dict[str, Any]] | None = None
    if stages is not None:
        if float(cfg.stages[2].hold_end_sec) > float(spec.duration_sec) + 1e-9:
            raise ValueError(
                "well_comparison stages run past the film duration: "
                f"last hold ends {cfg.stages[2].hold_end_sec}s, "
                f"duration is {spec.duration_sec}s"
            )
        stage_rows = [
            _stage_row(s, cfg, float(ref["radius_km"]), float(ref["mass_kg"]))
            for s in stages
        ]
        first = stage_rows[0]
        if (
            abs(rows[0]["radius_km"] - first["radius_km"]) > 1e-6
            or abs(rows[0]["mass_kg"] - first["mass_kg"]) > 1e-6
            or abs(rows[0]["radius_units"] - first["radius_units"]) > 1e-9
        ):
            raise ValueError(
                "well_comparison stages: the single body must declare "
                "the first stage's radius, mass and drawn radius"
            )

    # --- Hard checks on the quantities the film prints. ---
    # A stages film checks the stage rows by stage name; the
    # fixed-comparison films check the body rows by body name.
    check_rows = stage_rows if stage_rows is not None else rows
    for row in check_rows:
        lo, hi = V_ESC_WINDOWS_KMS[row["name"]]
        if not (lo <= row["v_esc_kms"] <= hi):
            raise ValueError(
                f"{row['name']} escape speed {row['v_esc_kms']:.2f} km/s is outside "
                f"{lo}-{hi} km/s; check the declared radius and mass"
            )
        lo, hi = G_WINDOWS_MS2[row["name"]]
        if not (lo <= row["g_ms2"] <= hi):
            raise ValueError(
                f"{row['name']} surface pull {row['g_ms2']:.2f} m/s2 is outside "
                f"{lo}-{hi} m/s2; check the declared radius and mass"
            )
        lo, hi = DEPTH_WINDOWS_UNITS[row["name"]]
        if not (lo <= row["depth_units"] <= hi):
            raise ValueError(
                f"{row['name']} well depth {row['depth_units']:.2f} units is outside "
                f"{lo}-{hi} units; check the ladder depth map"
            )
    by_name = {row["name"]: row for row in rows}
    # The stages film's story, checked only on that film.
    stage_escape_ratio = None
    stage_ring_widen = None
    if stage_rows is not None:
        today, giant, dwarf = stage_rows
        if not giant["depth_units"] < today["depth_units"]:
            raise ValueError(
                "Red giant peak well depth "
                f"{giant['depth_units']:.2f} is not shallower than "
                f"today's Sun {today['depth_units']:.2f}; the film's "
                "story (the well shallows as the Sun swells) does not hold"
            )
        if not dwarf["depth_units"] > today["depth_units"]:
            raise ValueError(
                "White dwarf well depth "
                f"{dwarf['depth_units']:.2f} is not deeper than "
                f"today's Sun {today['depth_units']:.2f}; the film's "
                "story (the remnant digs deeper) does not hold"
            )
        stage_escape_ratio = dwarf["v_esc_kms"] / today["v_esc_kms"]
        if not (
            STAGE_ESCAPE_RATIO_WINDOW[0]
            <= stage_escape_ratio
            <= STAGE_ESCAPE_RATIO_WINDOW[1]
        ):
            raise ValueError(
                f"White dwarf / Sun today escape ratio {stage_escape_ratio:.2f} "
                f"is outside {STAGE_ESCAPE_RATIO_WINDOW[0]}-"
                f"{STAGE_ESCAPE_RATIO_WINDOW[1]}; the film's story "
                "(the remnant escapes about six and a half times faster) "
                "does not hold"
            )
        stage_ring_widen = (
            dwarf["ring_radius_units"] / today["ring_radius_units"]
        )
        if not (
            STAGE_RING_WIDEN_WINDOW[0]
            <= stage_ring_widen
            <= STAGE_RING_WIDEN_WINDOW[1]
        ):
            raise ValueError(
                f"Jupiter ring widening {stage_ring_widen:.2f} is outside "
                f"{STAGE_RING_WIDEN_WINDOW[0]}-"
                f"{STAGE_RING_WIDEN_WINDOW[1]}; the film's story "
                "(the orbit settles 1.85 times wider) does not hold"
            )
        rg_ratio = giant["radius_km"] / today["radius_km"]
        if not (
            STAGE_RG_RADIUS_RATIO_WINDOW[0]
            <= rg_ratio
            <= STAGE_RG_RADIUS_RATIO_WINDOW[1]
        ):
            raise ValueError(
                f"Red giant / Sun today radius ratio {rg_ratio:.1f} is "
                f"outside {STAGE_RG_RADIUS_RATIO_WINDOW[0]}-"
                f"{STAGE_RG_RADIUS_RATIO_WINDOW[1]}; the film's story "
                "(the giant swells to 256 solar radii) does not hold"
            )
    # The Uranus film's story, checked only on that film.
    if "Earth" in by_name and "Uranus" in by_name:
        uranus = by_name["Uranus"]
        if not (MASS_RATIO_WINDOW[0] <= uranus["mass_ratio"] <= MASS_RATIO_WINDOW[1]):
            raise ValueError(
                f"Uranus mass ratio {uranus['mass_ratio']:.2f} is outside "
                f"{MASS_RATIO_WINDOW[0]}-{MASS_RATIO_WINDOW[1]} Earth masses"
            )
        if not (WIDTH_RATIO_WINDOW[0] <= uranus["width_ratio"] <= WIDTH_RATIO_WINDOW[1]):
            raise ValueError(
                f"Uranus width ratio {uranus['width_ratio']:.2f} is outside "
                f"{WIDTH_RATIO_WINDOW[0]}-{WIDTH_RATIO_WINDOW[1]}"
            )
        slope_ratio = by_name["Earth"]["slope_value"] / uranus["slope_value"]
        if slope_ratio < MIN_SLOPE_RATIO:
            raise ValueError(
                f"Earth/Uranus slope ratio {slope_ratio:.2f} is under {MIN_SLOPE_RATIO}: "
                "the film's story (Earth's wall pitches steeper) does not hold"
            )
    else:
        slope_ratio = None
    # The Sirius B film's story, checked only on that film.
    sirius_gap = None
    sirius_escape_ratio = None
    if "Sirius A" in by_name and "Sirius B" in by_name:
        sirius_a = by_name["Sirius A"]
        sirius_b = by_name["Sirius B"]
        sirius_gap = sirius_b["depth_units"] - sirius_a["depth_units"]
        if not (SIRIUS_DEPTH_GAP_WINDOW[0] <= sirius_gap <= SIRIUS_DEPTH_GAP_WINDOW[1]):
            raise ValueError(
                f"Sirius B well depth gap {sirius_gap:.2f} units is outside "
                f"{SIRIUS_DEPTH_GAP_WINDOW[0]}-{SIRIUS_DEPTH_GAP_WINDOW[1]}; "
                "the film's story (B sits 3.34 units deeper) does not hold"
            )
        sirius_escape_ratio = sirius_b["v_esc_kms"] / sirius_a["v_esc_kms"]
        if not (
            SIRIUS_ESCAPE_RATIO_WINDOW[0]
            <= sirius_escape_ratio
            <= SIRIUS_ESCAPE_RATIO_WINDOW[1]
        ):
            raise ValueError(
                f"Sirius B/A escape ratio {sirius_escape_ratio:.2f} is outside "
                f"{SIRIUS_ESCAPE_RATIO_WINDOW[0]}-{SIRIUS_ESCAPE_RATIO_WINDOW[1]}; "
                "the film's story (B escapes about ten times faster) does not hold"
            )
        sirius_mass_ratio = sirius_a["mass_kg"] / sirius_b["mass_kg"]
        if not (
            SIRIUS_MASS_RATIO_WINDOW[0]
            <= sirius_mass_ratio
            <= SIRIUS_MASS_RATIO_WINDOW[1]
        ):
            raise ValueError(
                f"Sirius A/B mass ratio {sirius_mass_ratio:.2f} is outside "
                f"{SIRIUS_MASS_RATIO_WINDOW[0]}-{SIRIUS_MASS_RATIO_WINDOW[1]}; "
                "the film's story (A holds about twice B's mass) does not hold"
            )
        if not sirius_b["radius_km"] < by_name["Earth"]["radius_km"]:
            raise ValueError(
                "Sirius B is not smaller than Earth; "
                "the film's story (a ball barely wider than Earth) does not hold"
            )

    # --- Frame states. ---
    # The fixed films are static: the wells do not move or grow.
    # A stages film morphs one well: depth, drawn radius, funnel
    # width, slope line and orbit ring all interpolate between
    # the stage holds, and the body rests with its lower pole at
    # its funnel's lowest point at every frame, so it sits once
    # at the bottom of its well and never floats midway.
    n_bodies = len(rows)
    centre_z = np.zeros((n_bodies, n_frames), dtype=np.float64)
    centre_xyz = np.zeros((n_bodies, n_frames, 3), dtype=np.float64)
    depth_frame = np.zeros((n_bodies, n_frames), dtype=np.float64)
    radius_units_frame: np.ndarray | None = None
    slope_point_frame: np.ndarray | None = None
    slope_dir_frame: np.ndarray | None = None
    slope_angle_frame: np.ndarray | None = None
    ring_radius_frame: np.ndarray | None = None
    ring_z_frame: np.ndarray | None = None
    hex_frame: np.ndarray | None = None
    emissive_frame: np.ndarray | None = None
    label_text_frame: np.ndarray | None = None
    stage_pos: np.ndarray | None = None
    if stage_rows is not None:
        assert stages is not None
        stage_pos = _stage_position(t_sec, stages)
        depth_1d = _interp_stages(
            stage_pos, [r["depth_units"] for r in stage_rows]
        )
        radius_1d = _interp_stages(
            stage_pos, [r["radius_units"] for r in stage_rows]
        )
        eps_1d = float(cfg.funnel_eps_factor) * radius_1d
        depth_frame[0] = depth_1d
        radius_units_frame = np.zeros((n_bodies, n_frames), dtype=np.float64)
        radius_units_frame[0] = radius_1d
        centre_z[0] = radius_1d - depth_1d
        centre_xyz[0, :, 0] = rows[0]["x_units"]
        centre_xyz[0, :, 2] = centre_z[0]
        # The tangent slope line follows the morph: its surface
        # point and direction are recomputed every frame from
        # the funnel profile at the current drawn radius.
        rim = float(cfg.funnel_rim_units)
        z_s = funnel_z(radius_1d, depth_1d, eps_1d, rim)
        slope_val = funnel_slope(radius_1d, depth_1d, eps_1d, rim)
        theta = np.arctan(slope_val)
        side = 1.0 if float(rows[0]["x_units"]) >= 0.0 else -1.0
        slope_point_frame = np.zeros((n_bodies, n_frames, 3), dtype=np.float64)
        slope_dir_frame = np.zeros((n_bodies, n_frames, 3), dtype=np.float64)
        slope_angle_frame = np.zeros((n_bodies, n_frames), dtype=np.float64)
        slope_point_frame[0, :, 0] = float(rows[0]["x_units"]) + side * radius_1d
        slope_point_frame[0, :, 2] = z_s
        slope_dir_frame[0, :, 0] = side * np.cos(theta)
        slope_dir_frame[0, :, 2] = np.sin(theta)
        slope_angle_frame[0] = np.degrees(theta)
        # Jupiter's ring rides the funnel: its radius widens
        # with the stages and its height follows the funnel
        # surface at that radius, lifted a hair above it.
        ring_radius_frame = _interp_stages(
            stage_pos, [r["ring_radius_units"] for r in stage_rows]
        )
        ring_z_frame = (
            funnel_z(ring_radius_frame, depth_1d, eps_1d, rim) + 0.03
        )
        # The disc colour, the docked label and the clock switch
        # stage when the stage's hold starts, never mid-transition:
        # the card changes at the hold starts too, so the label,
        # the clock and the card never name different stages.
        stage_idx = np.zeros(n_frames, dtype=int)
        stage_idx[t_sec >= float(stages[1].hold_start_sec)] = 1
        stage_idx[t_sec >= float(stages[2].hold_start_sec)] = 2
        hex_frame = np.asarray(
            [stage_rows[i]["body_hex"] for i in stage_idx]
        )
        emissive_frame = np.asarray(
            [stage_rows[i]["emissive_strength"] for i in stage_idx],
            dtype=np.float64,
        )
        label_text_frame = np.asarray(
            [[stage_rows[i]["clock_text"]] for i in stage_idx]
        )
    else:
        for i, row in enumerate(rows):
            depth_frame[i] = row["depth_units"]
            # The body rests with its lower pole at the funnel's lowest
            # point: centre height = drawn radius - current depth.
            centre_z[i] = row["radius_units"] - depth_frame[i]
            centre_xyz[i, :, 0] = row["x_units"]
            centre_xyz[i, :, 2] = centre_z[i]
    ramp = np.ones(n_frames, dtype=np.float64)
    slope_scale = smoothstep_ramp(
        t_sec, float(cfg.slope_line_start_sec), float(cfg.slope_line_end_sec)
    )

    # --- Camera and field radius. ---
    tan_half = _tan_half_fov(spec.camera)
    anchor_map: dict[str, np.ndarray] = {
        "row": np.zeros((n_frames, 3), dtype=np.float64),
        "row_low": np.tile(
            np.array([0.0, 0.0, -1.2], dtype=np.float64), (n_frames, 1)
        ),
    }
    # Keyframes may target a body by name (the Sirius B film
    # glides to Sirius A, then plunges to Sirius B), so the
    # camera interpolator needs the body anchors too, not just
    # the row anchors.
    for i, row in enumerate(rows):
        anchor_map[row["name"]] = centre_xyz[i]
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    dist_frame_cam = np.array([float(p["dist"]) for p in camera_poses], dtype=np.float64)
    field_radius_units = dist_frame_cam * tan_half
    row_half_extent = max(
        abs(row["x_units"]) + row["radius_units"] for row in rows
    )
    # The row must fit at the wide stops: the keyframes that
    # target the row. A film that plunges to one body afterwards
    # (Sirius B) legitimately closes in past the row, so the
    # guard measures the widest row-targeted distance, not the
    # minimum over all frames (the Gate B0 row check does the
    # same, at the settled wide stops only).
    row_keyframe_dists = [
        float(kf.dist)
        for kf in spec.camera.keyframes
        if str(kf.target).lower().removesuffix(" surface") == "row"
    ]
    wide_dist = max(row_keyframe_dists) if row_keyframe_dists else float(np.max(dist_frame_cam))
    wide_field_radius = wide_dist * tan_half
    if wide_field_radius < 1.02 * row_half_extent:
        raise ValueError(
            f"wide field radius {wide_field_radius:.2f} units does not clear "
            f"the row half-extent {row_half_extent:.2f} units; pull the camera back"
        )
    # A stages film must also hold its widest orbit ring at the
    # wide stops: the ring is the film's scale marker, and it
    # must not run off the frame while the sheet is wide.
    if stage_rows is not None:
        max_ring = max(r["ring_radius_units"] for r in stage_rows)
        if wide_field_radius < 1.02 * max_ring:
            raise ValueError(
                f"wide field radius {wide_field_radius:.2f} units does not clear "
                f"the widest orbit ring {max_ring:.2f} units; pull the camera back"
            )

    presence = np.ones((n_frames, n_bodies), dtype=bool)

    npz_payload.update(
        {
            "body_names": np.asarray(names),
            "body_texture": np.asarray(
                [b.texture or "" for b in cfg.bodies]
            ),
            "body_hex": np.asarray([b.body_hex or "" for b in cfg.bodies]),
            "body_emissive_strength": np.asarray(
                [float(b.emissive_strength) for b in cfg.bodies]
            ),
            # Docked label line per body: escape speed and well
            # depth, the film's story in one line. Surface pull is
            # left out of the label: a white dwarf's pull runs to
            # millions of m/s2 and needs a footnote, not a label.
            # A film with label_values false (the Sirius B film)
            # writes empty lines: its camera closes in on a big
            # disc, and a wide value label gets pushed up into the
            # table card; a name-only label sits clear of the card
            # in the right column, and the numbers live in the
            # table cards alone.
            "body_label_text": np.asarray(
                [
                    (
                        f"ESCAPE {r['v_esc_kms']:.2f} KM/S · WELL {r['depth_units']:.2f} UNITS"
                        if cfg.label_values
                        else ""
                    )
                    for r in rows
                ]
            ),
            "body_x_units": np.asarray([r["x_units"] for r in rows]),
            "body_radius_km": np.asarray([r["radius_km"] for r in rows]),
            "body_mass_kg": np.asarray([r["mass_kg"] for r in rows]),
            "body_density_kg_m3": np.asarray([r["density_kg_m3"] for r in rows]),
            "body_g_ms2": np.asarray([r["g_ms2"] for r in rows]),
            "body_v_esc_kms": np.asarray([r["v_esc_kms"] for r in rows]),
            "body_width_ratio": np.asarray([r["width_ratio"] for r in rows]),
            "body_mass_ratio": np.asarray([r["mass_ratio"] for r in rows]),
            "body_radius_units": np.asarray([r["radius_units"] for r in rows]),
            "body_depth_units": np.asarray([r["depth_units"] for r in rows]),
            "body_eps_units": np.asarray([r["eps_units"] for r in rows]),
            "body_centre_z_frame": centre_z,
            "body_centre_xyz": centre_xyz,
            "well_depth_frame": depth_frame,
            "well_ramp_frame": ramp,
            "funnel_rim_units": np.asarray(float(cfg.funnel_rim_units), dtype=np.float64),
            "display_units_per_km": np.asarray(
                float(cfg.display_units_per_km), dtype=np.float64
            ),
            "reference_name": np.asarray(ref["name"]),
            # This film draws no rings on either body, so the Gate B0
            # ring-extent factor is 1.0 for both: the check measures
            # what is drawn.
            "body_ring_outer_factor": np.ones(n_bodies, dtype=np.float64),
            "slope_point_xyz": np.stack([r["slope_point_xyz"] for r in rows]),
            "slope_dir_xyz": np.stack([r["slope_dir_xyz"] for r in rows]),
            "slope_angle_deg": np.asarray([r["slope_angle_deg"] for r in rows]),
            "slope_half_len_units": np.asarray(
                float(cfg.slope_half_len_units), dtype=np.float64
            ),
            "slope_scale_frame": slope_scale,
            "energy_drift_max": np.asarray(0.0, dtype=np.float64),
            "angmom_drift_max": np.asarray(0.0, dtype=np.float64),
        }
    )
    # A stages film writes its morph as per-frame arrays the
    # template draws from, plus the stage table the HUD cards
    # read. Fixed films write none of these keys.
    if stage_rows is not None:
        assert stages is not None
        npz_payload.update(
            {
                "stage_names": np.asarray([r["name"] for r in stage_rows]),
                "stage_radius_km": np.asarray(
                    [r["radius_km"] for r in stage_rows], dtype=np.float64
                ),
                "stage_mass_kg": np.asarray(
                    [r["mass_kg"] for r in stage_rows], dtype=np.float64
                ),
                "stage_density_kg_m3": np.asarray(
                    [r["density_kg_m3"] for r in stage_rows], dtype=np.float64
                ),
                "stage_g_ms2": np.asarray(
                    [r["g_ms2"] for r in stage_rows], dtype=np.float64
                ),
                "stage_v_esc_kms": np.asarray(
                    [r["v_esc_kms"] for r in stage_rows], dtype=np.float64
                ),
                "stage_depth_units": np.asarray(
                    [r["depth_units"] for r in stage_rows], dtype=np.float64
                ),
                "stage_slope_angle_deg": np.asarray(
                    [r["slope_angle_deg"] for r in stage_rows], dtype=np.float64
                ),
                "stage_width_ratio": np.asarray(
                    [r["width_ratio"] for r in stage_rows], dtype=np.float64
                ),
                "stage_mass_ratio": np.asarray(
                    [r["mass_ratio"] for r in stage_rows], dtype=np.float64
                ),
                "stage_radius_units": np.asarray(
                    [r["radius_units"] for r in stage_rows], dtype=np.float64
                ),
                "stage_hold_start_sec": np.asarray(
                    [r["hold_start_sec"] for r in stage_rows], dtype=np.float64
                ),
                "stage_hold_end_sec": np.asarray(
                    [r["hold_end_sec"] for r in stage_rows], dtype=np.float64
                ),
                "body_radius_units_frame": radius_units_frame,
                "body_hex_frame": hex_frame,
                "body_emissive_frame": emissive_frame,
                "body_label_text_frame": label_text_frame,
                "slope_point_xyz_frame": slope_point_frame,
                "slope_dir_xyz_frame": slope_dir_frame,
                "slope_angle_deg_frame": slope_angle_frame,
                "orbit_ring_radius_frame": ring_radius_frame,
                "orbit_ring_z_frame": ring_z_frame,
                "orbit_ring_color": np.asarray(
                    cfg.orbit_ring_color or "#35D0FF"
                ),
                "orbit_ring_name": np.asarray(
                    cfg.orbit_ring_name or "Jupiter's orbit"
                ),
            }
        )

    summary["energy_drift_max"] = 0.0
    summary["angmom_drift_max"] = 0.0
    summary["well_comparison"] = {
        "well_measure": cfg.well_measure,
        "display_units_per_km": float(cfg.display_units_per_km),
        "funnel_rim_units": float(cfg.funnel_rim_units),
        "funnel_eps_factor": float(cfg.funnel_eps_factor),
        "slope_line_start_sec": float(cfg.slope_line_start_sec),
        "slope_line_end_sec": float(cfg.slope_line_end_sec),
        "slope_half_len_units": float(cfg.slope_half_len_units),
        "moon_reference_v_esc_kms": round(
            body_stats(float(cfg.moon_radius_km), float(cfg.moon_mass_kg))["v_esc_kms"], 3
        ),
        "bodies": [
            {
                "name": r["name"],
                "radius_km": r["radius_km"],
                "mass_kg": r["mass_kg"],
                "density_kg_m3": round(r["density_kg_m3"], 1),
                "density_g_cm3": round(r["density_kg_m3"] / 1000.0, 3),
                "g_ms2": round(r["g_ms2"], 4),
                "v_esc_kms": round(r["v_esc_kms"], 3),
                "width_ratio_vs_reference": round(r["width_ratio"], 4),
                "mass_ratio_vs_reference": round(r["mass_ratio"], 4),
                "radius_units": round(r["radius_units"], 4),
                "drawn_radius_override": r["drawn_radius_override"],
                "depth_units": round(r["depth_units"], 4),
                "eps_units": round(r["eps_units"], 4),
                "centre_z_units": round(float(centre_z[i][0]), 4),
                "slope_angle_deg": round(r["slope_angle_deg"], 2),
                "reference": r["reference"],
            }
            for i, r in enumerate(rows)
        ],
        "slope_ratio_earth_over_uranus": (
            round(float(slope_ratio), 3) if slope_ratio is not None else None
        ),
        "sirius_depth_gap_units": (
            round(float(sirius_gap), 3) if sirius_gap is not None else None
        ),
        "sirius_escape_ratio": (
            round(float(sirius_escape_ratio), 3)
            if sirius_escape_ratio is not None
            else None
        ),
        "row_half_extent_units": round(float(row_half_extent), 2),
        "camera_dist_start": round(float(dist_frame_cam[0]), 2),
        "camera_dist_end": round(float(dist_frame_cam[-1]), 2),
        "field_radius_start_units": round(float(field_radius_units[0]), 2),
        "field_radius_end_units": round(float(field_radius_units[-1]), 2),
        "wide_field_radius_units": round(float(wide_field_radius), 2),
        "stage_escape_ratio": (
            round(float(stage_escape_ratio), 3)
            if stage_escape_ratio is not None
            else None
        ),
        "stage_ring_widen": (
            round(float(stage_ring_widen), 3)
            if stage_ring_widen is not None
            else None
        ),
        "stages": (
            [
                {
                    "name": r["name"],
                    "radius_km": r["radius_km"],
                    "mass_kg": r["mass_kg"],
                    "density_kg_m3": round(r["density_kg_m3"], 1),
                    "density_g_cm3": round(r["density_kg_m3"] / 1000.0, 3),
                    "g_ms2": round(r["g_ms2"], 4),
                    "v_esc_kms": round(r["v_esc_kms"], 3),
                    "width_ratio_vs_reference": round(r["width_ratio"], 4),
                    "mass_ratio_vs_reference": round(r["mass_ratio"], 4),
                    "radius_units": round(r["radius_units"], 4),
                    "drawn_radius_override": r["drawn_radius_override"],
                    "depth_units": round(r["depth_units"], 4),
                    "eps_units": round(r["eps_units"], 4),
                    "slope_angle_deg": round(r["slope_angle_deg"], 2),
                    "hold_start_sec": r["hold_start_sec"],
                    "hold_end_sec": r["hold_end_sec"],
                    "ring_radius_units": r["ring_radius_units"],
                    "body_hex": r["body_hex"],
                    "clock_text": r["clock_text"],
                    "card_title": r["card_title"],
                }
                for r in stage_rows
            ]
            if stage_rows is not None
            else None
        ),
    }
    if cfg.drawn_radius_note:
        summary["well_comparison"]["drawn_radius_note"] = cfg.drawn_radius_note
    if cfg.values_source:
        summary["credits"].append(f"Body values: {cfg.values_source}.")
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice directions on a far sphere.
    hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
    hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    bg_pos_pc = hyg_slice["pos_pc"]
    if len(bg_pos_pc) > 0:
        norms = np.linalg.norm(bg_pos_pc, axis=-1, keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        bg_scene_xyz = (bg_pos_pc / safe) * BG_SPHERE_RADIUS_UNITS
    else:
        bg_scene_xyz = np.zeros((0, 3), dtype=np.float64)
    np.savez_compressed(
        out_path / "bg_stars_hyg.npz",
        hyg_id=hyg_slice["hyg_id"],
        scene_xyz=bg_scene_xyz.astype(np.float32),
        dist_ly=hyg_slice["dist_ly"].astype(np.float32),
        mag=hyg_slice["mag"].astype(np.float32),
        absmag=hyg_slice["absmag"].astype(np.float32),
        ci=hyg_slice["ci"].astype(np.float32),
    )
    summary["bg_stars_count"] = int(len(bg_scene_xyz))

    # Frame manifest: the camera targets are the body centres and
    # the row anchors. The clock states plainly that no time passes:
    # the film is one fixed comparison with a moving camera.
    anchor_map_manifest: dict[str, np.ndarray] = {
        row["name"]: centre_xyz[i] for i, row in enumerate(rows)
    }
    anchor_map_manifest["row"] = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map_manifest["row_low"] = np.tile(
        np.array([0.0, 0.0, -1.2], dtype=np.float64), (n_frames, 1)
    )
    manifest = build_frame_manifest(
        slug=spec.slug,
        template=spec.template,
        mode=spec.mode,
        width=spec.resolution[0],
        height=spec.resolution[1],
        fps=spec.fps,
        duration_sec=spec.duration_sec,
        hook_lines=spec.hook.lines,
        hook_color=spec.hook.color,
        hud_cfg=spec.hud.model_dump(),
        scale_map_cfg=spec.scale_map.model_dump(),
        sun_galactic_cfg=spec.subjects.sun_galactic.model_dump(),
        tracked_stars=[],
        t_sec=t_sec,
        t_yr=t_yr,
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=np.zeros((n_frames, 3), dtype=np.float64),
        camera_poses=camera_poses,
        galaxy_rotation_sign=1.0,
        omega_gal_rad_per_myr=0.0,
        camera_keyframes=[kf.model_dump() for kf in spec.camera.keyframes],
        camera_settings={
            "dist_interp": spec.camera.dist_interp,
            "sensor_fit": spec.camera.sensor_fit,
            "fov_x_deg": spec.camera.fov_x_deg,
            "lens_mm": float(cam_interp.rig.lens_mm),
            "lens_mm_spec": float(spec.camera.lens_mm),
            "motion_blur": bool(spec.camera.motion_blur),
            "motion_blur_shutter": float(spec.camera.motion_blur_shutter),
            "max_ang_vel_deg_s": float(spec.camera.max_ang_vel_deg_s),
        },
    )
    if stage_rows is not None:
        # A stages film's clock names the stage on screen: the
        # morph is staged, not integrated, so the rate line still
        # states plainly that no time passes. The clock switches
        # at the hold starts, like the label and the cards.
        assert stages is not None
        stage_idx = np.zeros(n_frames, dtype=int)
        stage_idx[t_sec >= float(stages[1].hold_start_sec)] = 1
        stage_idx[t_sec >= float(stages[2].hold_start_sec)] = 2
        for f_idx, frame_meta in enumerate(manifest["frames"]):
            frame_meta["clock_text"] = stage_rows[int(stage_idx[f_idx])][
                "clock_text"
            ]
            frame_meta["rate_label"] = RATE_TEXT
    else:
        for frame_meta in manifest["frames"]:
            frame_meta["clock_text"] = CLOCK_TEXT
            frame_meta["rate_label"] = RATE_TEXT
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
