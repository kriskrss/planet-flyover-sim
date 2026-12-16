"""Great Red Spot bake: measured shrinking, jiggle, and depth.

Truth method: this is a measurement chart, not a fluid simulation.
The printed widths are published measurements. Historical
observations in the late 1800s gauged the Great Red Spot at about
41,000 km across its long axis, wide enough for three Earths side
by side (NASA/ESA, 15 May 2014). Hubble observations on 21 April
2014 measured just under 16,500 km across (Amy Simon, NASA
Goddard). Hubble then watched the spot for about 90 days between
December 2023 and March 2024 and found its size and shape
oscillating with a 90-day period (Simon et al., Planetary Science
Journal 5:223, 2024, DOI 10.3847/PSJ/ad71d1). The red-ellipse
major axis in that paper's Table 3 runs from 12,881 km to
14,233 km over the cycle, printed rounded as 12,900 to 14,200 km.
Juno gravity overflights constrain the depth to 300 plus or minus
100 km at one sigma and no deeper than 500 km (Parisi et al.,
Science 374:964-968, 2021); Juno microwave data show the spot
extending over 350 km below the cloud tops (Bolton et al.,
Science, 2021). The film prints the depth as 300 to 500 km.

Film clock, three phases in 30 seconds:
- 0 to 18 s: the year runs 1879 to 2014 and the width runs
  41,000 to 16,500 km. Between the two measured endpoints the
  width is a smooth interpolation for the film. It is not a
  year-by-year measurement series, and SCRIPT.md says so.
- 18 to 25 s: the width settles to the 2023-24 mean and then
  runs one full 90-day oscillation between 14,233 km and
  12,881 km, the Table 3 extremes, over 20 to 25 s.
- 25 to 30 s: the width holds at the cycle mean, 13,557 km, and
  a cross-section slab appears under the chart to state the
  Juno depth, 300 to 500 km. The slab thickness is exaggerated
  sixfold so it can be seen; SCRIPT.md discloses this.

Display mapping (declared): the scene is a chart in Jupiter's
cloud bands, not a photograph. One scene unit is 5,000 km, so
the 41,000 km oval spans 8.2 units and an Earth diameter of
12,742 km spans 2.548 units. Three Earth outlines at that scale
sit under the bands for the whole film. The oval's short axis is
schematic: it runs 15,000 km to 12,900 km to 9,900 km, following
the reported change from a long oval to a rounder storm and the
about 9,800 km red-ellipse minor axis in Simon et al. 2024.
A faint ghost ring holds the 1879 outline so the shrinking reads
against the starting size. scene_y is horizontal (east-west),
scene_x is vertical on screen, increasing downward, matching the
ligeia_mare chart convention. Every printed number is a published
value or a value measured from this bake.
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

# Published values.
WIDTH_1879_KM = 41000.0
WIDTH_2014_KM = 16500.0
JIGGLE_MIN_KM = 12881.0
JIGGLE_MAX_KM = 14233.0
JIGGLE_MEAN_KM = 0.5 * (JIGGLE_MIN_KM + JIGGLE_MAX_KM)
JIGGLE_AMP_KM = 0.5 * (JIGGLE_MAX_KM - JIGGLE_MIN_KM)
EARTH_DIAMETER_KM = 12742.0
DEPTH_MIN_KM = 300.0
DEPTH_MAX_KM = 500.0
BG_SPHERE_RADIUS_UNITS = 2000.0

# Chart mapping: 1 scene unit = 5,000 km.
KM_PER_UNIT = 5000.0
OVAL_CENTRE = np.array([-1.1, 0.0, 0.0], dtype=np.float64)
EARTH_ROW_X = 3.0
DEPTH_SLAB_X = 4.95

FEATURE_NAMES = ("Great Red Spot", "Earth")
# Marker radii for the visibility gate: the oval's mean semi-width
# is not a disc radius, so the gate checks the centre markers.
FEATURE_RADII = (0.55, 1.2742)


def _smoothstep(x: float) -> float:
    t = min(max(float(x), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def width_km_at(t_sec: float) -> float:
    """Long-axis width (km) at film time t_sec, per the phases above."""
    t = float(t_sec)
    if t <= 18.0:
        u = _smoothstep(t / 18.0)
        return WIDTH_1879_KM + (WIDTH_2014_KM - WIDTH_1879_KM) * u
    if t <= 20.0:
        # Settle from the 2014 width to the jiggle maximum, where
        # the 90-day cycle starts.
        u = _smoothstep((t - 18.0) / 2.0)
        return WIDTH_2014_KM + (JIGGLE_MAX_KM - WIDTH_2014_KM) * u
    if t <= 25.0:
        # One full 90-day oscillation in 5 seconds of film.
        phase = 2.0 * math.pi * (t - 20.0) / 5.0
        return JIGGLE_MEAN_KM + JIGGLE_AMP_KM * math.cos(phase)
    if t <= 27.0:
        u = _smoothstep((t - 25.0) / 2.0)
        return JIGGLE_MAX_KM + (JIGGLE_MEAN_KM - JIGGLE_MAX_KM) * u
    return JIGGLE_MEAN_KM


def height_km_at(t_sec: float) -> float:
    """Schematic short axis (km): long oval to rounder storm."""
    t = float(t_sec)
    if t <= 18.0:
        u = _smoothstep(t / 18.0)
        return 15000.0 + (12900.0 - 15000.0) * u
    if t <= 20.0:
        u = _smoothstep((t - 18.0) / 2.0)
        return 12900.0 + (9900.0 - 12900.0) * u
    return 9900.0


def year_at(t_sec: float) -> float:
    t = float(t_sec)
    if t <= 18.0:
        return 1879.0 + (2014.0 - 1879.0) * (t / 18.0)
    return 2024.0


def clock_text_at(t_sec: float) -> str:
    t = float(t_sec)
    if t < 18.0:
        return f"YEAR {int(round(year_at(t)))}"
    if t < 20.0:
        return "HUBBLE, DEC 2023"
    if t < 25.0:
        day = int(round((t - 20.0) / 5.0 * 90.0))
        return f"DAY {day} OF 90"
    return "JUNO DEPTH, 2021"


def rate_label_at(t_sec: float) -> str:
    t = float(t_sec)
    if t < 18.0:
        return "1 SEC = 7.5 YEARS"
    if t < 25.0:
        return "1 SEC = 18 DAYS"
    return "DEPTH 300 TO 500 KM"


def bake_great_red_spot(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a great_red_spot film."""
    cfg = spec.subjects.great_red_spot
    if cfg is None:
        raise ValueError("great_red_spot films must declare subjects.great_red_spot")
    for name, expected in (
        ("width_1879_km", WIDTH_1879_KM),
        ("width_2014_km", WIDTH_2014_KM),
        ("jiggle_min_km", JIGGLE_MIN_KM),
        ("jiggle_max_km", JIGGLE_MAX_KM),
        ("earth_diameter_km", EARTH_DIAMETER_KM),
        ("depth_min_km", DEPTH_MIN_KM),
        ("depth_max_km", DEPTH_MAX_KM),
    ):
        if abs(float(getattr(cfg, name)) - expected) > 1e-9:
            raise ValueError(f"{name} must be the published {expected:g} km")

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    duration = float(spec.duration_sec)

    width = np.array([width_km_at(float(t)) for t in t_sec], dtype=np.float64)
    height = np.array([height_km_at(float(t)) for t in t_sec], dtype=np.float64)
    year = np.array([year_at(float(t)) for t in t_sec], dtype=np.float64)
    earths = width / EARTH_DIAMETER_KM

    # Hard truth checks against the published values.
    if abs(float(width[0]) - WIDTH_1879_KM) > 1e-9:
        raise ValueError("film must start at the 1879 width, 41,000 km")
    idx_2014 = int(np.argmin(np.abs(t_sec - 18.0)))
    if abs(float(width[idx_2014]) - WIDTH_2014_KM) > 60.0:
        raise ValueError("width at 18 s must be the 2014 Hubble 16,500 km")
    jiggle = width[(t_sec >= 20.0) & (t_sec <= 25.0)]
    if float(np.max(jiggle)) > JIGGLE_MAX_KM + 1e-9:
        raise ValueError("jiggle exceeds the Table 3 maximum width")
    if float(np.min(jiggle)) < JIGGLE_MIN_KM - 1e-9:
        raise ValueError("jiggle goes below the Table 3 minimum width")
    if abs(float(np.max(jiggle)) - JIGGLE_MAX_KM) > 2.0:
        raise ValueError("jiggle must reach the Table 3 maximum, 14,233 km")
    if abs(float(np.min(jiggle)) - JIGGLE_MIN_KM) > 2.0:
        raise ValueError("jiggle must reach the Table 3 minimum, 12,881 km")
    if abs(float(width[-1]) - JIGGLE_MEAN_KM) > 1e-9:
        raise ValueError("film must end at the cycle mean width")
    if not (3.2 < float(earths[0]) < 3.23):
        raise ValueError("1879 width must be about 3.22 Earth diameters")
    if not (1.05 < float(earths[-1]) < 1.08):
        raise ValueError("final width must be about 1.06 Earth diameters")
    shrink = width[t_sec <= 18.0]
    if np.any(np.diff(shrink) > 1e-9):
        raise ValueError("1879 to 2014 width must shrink monotonically")

    oval_centre = np.tile(OVAL_CENTRE, (n_frames, 1))
    earth_centre = np.tile(
        np.array([EARTH_ROW_X, 0.0, 0.0], dtype=np.float64), (n_frames, 1)
    )
    body_xyz = np.stack([oval_centre, earth_centre], axis=1)
    chart_centre = np.array([-0.4, 0.0, 0.0], dtype=np.float64)
    # Depth slab appears in the last phase; its reveal fraction
    # ramps over 25 to 26 s.
    depth_reveal = np.array(
        [_smoothstep((float(t) - 25.0) / 1.0) for t in t_sec], dtype=np.float64
    )

    npz_payload.update(
        {
            "body_names": np.asarray(FEATURE_NAMES),
            "body_xyz": body_xyz,
            "body_radius_units": np.asarray(FEATURE_RADII, dtype=np.float64),
            "planet_names": np.asarray(FEATURE_NAMES),
            "planet_scene_xyz": body_xyz,
            "width_km_frame": width,
            "height_km_frame": height,
            "year_frame": year,
            "earths_frame": earths,
            "depth_reveal_frame": depth_reveal,
            "oval_centre_xyz": OVAL_CENTRE,
            "chart_centre_xyz": chart_centre,
            "km_per_unit": np.asarray(KM_PER_UNIT, dtype=np.float64),
            "earth_diameter_km": np.asarray(EARTH_DIAMETER_KM, dtype=np.float64),
            "earth_row_x": np.asarray(EARTH_ROW_X, dtype=np.float64),
            "depth_slab_x": np.asarray(DEPTH_SLAB_X, dtype=np.float64),
            "width_1879_km": np.asarray(WIDTH_1879_KM, dtype=np.float64),
            "width_2014_km": np.asarray(WIDTH_2014_KM, dtype=np.float64),
            "jiggle_min_km": np.asarray(JIGGLE_MIN_KM, dtype=np.float64),
            "jiggle_max_km": np.asarray(JIGGLE_MAX_KM, dtype=np.float64),
        }
    )

    summary["great_red_spot"] = {
        "source": (
            "NASA/ESA Hubble, 15 May 2014 (41,000 km late 1800s; "
            "16,500 km in 2014); Simon et al., Planetary Science "
            "Journal 5:223, 2024 (90-day oscillation, red-ellipse "
            "major axis 12,881 to 14,233 km); Parisi et al., "
            "Science 374:964-968, 2021 (depth 300 +/- 100 km, no "
            "deeper than 500 km); Bolton et al., Science, 2021 "
            "(microwave, over 350 km)."
        ),
        "width_1879_km": WIDTH_1879_KM,
        "width_2014_km": WIDTH_2014_KM,
        "jiggle_min_km": JIGGLE_MIN_KM,
        "jiggle_max_km": JIGGLE_MAX_KM,
        "jiggle_mean_km": JIGGLE_MEAN_KM,
        "earth_diameter_km": EARTH_DIAMETER_KM,
        "earths_1879": round(float(earths[0]), 3),
        "earths_final": round(float(earths[-1]), 3),
        "depth_km": [DEPTH_MIN_KM, DEPTH_MAX_KM],
        "km_per_unit": KM_PER_UNIT,
        "interpolation_note": (
            "width between the 1879 and 2014 measured endpoints is "
            "a smooth film interpolation, not annual data; the "
            "short axis and the depth-slab thickness are schematic "
            "as disclosed in SCRIPT.md"
        ),
        "duration_sec": duration,
    }
    summary["credits"].append(
        "Great Red Spot widths: NASA/ESA Hubble release, 15 May 2014; "
        "Simon et al., Planetary Science Journal 5:223 (2024), "
        "DOI 10.3847/PSJ/ad71d1. Depth: Parisi et al., Science "
        "374:964-968 (2021); Bolton et al., Science (2021), Juno."
    )
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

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

    anchor_map = {"focus": chart_centre}
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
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
        sun_scene_xyz=np.tile(chart_centre, (n_frames, 1)),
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
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = clock_text_at(float(t_sec[idx]))
        frame_meta["rate_label"] = rate_label_at(float(t_sec[idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
