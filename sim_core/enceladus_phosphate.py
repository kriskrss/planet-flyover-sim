"""Enceladus's Ocean phosphate bake: Cassini CDA grain-count survey.

Truth method: this is a grain-count film, not an orbital integration
and not a dated timeline. Postberg et al. (Nature 618, 489-493,
2023, DOI 10.1038/s41586-023-05987-9) re-analysed 345 salt-rich
(Type 3) ice grains caught by Cassini's Cosmic Dust Analyzer in
Saturn's E ring. Nine of the 345 carried sodium phosphates. Lab
analogue spectra pin the ocean phosphate at hundreds of micromoles
per kilogram, at least 100 times Earth's ocean average, which
completes the CHNOPS inventory for an alien ocean.

The film counts through the 345 grains over 30 seconds (11.5 grains
per second). The surveyed curve rises linearly to 345. The phosphate
curve steps up at nine fixed grain numbers spread through the count.
The paper lists the nine phosphate grains but gives no order the
film can follow, so their positions in the count are the film's
schematic, spread for visibility and disclosed in SCRIPT.md. The
counts themselves (345 surveyed, 9 phosphate) are the measured
values, and every number the film prints is exact.

Display mapping (declared): the scene is a chart, not a view of
Enceladus. The horizontal axis is log10 grains surveyed,
x = log10(max(N, 1)) * 2.2 scene units, so 1 grain sits at x = 0
and 1000 grains at x = 6.6. The vertical axis is film time,
scene_x = -t_sec * 0.36, so the film's 30 seconds span 10.8 scene
units with the count running from the bottom of the frame to the
top. The short time axis keeps the curve tips below the HUD card
through the whole film. A gold reference line marks 345 grains, the completed survey.
Marker sizes are set for visibility and disclosed in SCRIPT.md.
Every printed number is a true value from this bake; only the
drawn geometry is scaled.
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

# Published values (Postberg et al., Nature 618, 489-493, 2023).
TOTAL_GRAINS = 345
PHOSPHATE_GRAINS = 9
# Schematic spread of the nine phosphate grains through the count.
# The paper does not order them; see the module docstring.
PHOSPHATE_POSITIONS = (23, 61, 104, 147, 189, 226, 264, 301, 338)
EARTH_MULTIPLE_MIN = 100
BG_SPHERE_RADIUS_UNITS = 2000.0

# Chart mapping (declared): log-count axis, 2.2 units per decade
# from a 1-grain floor; time axis, 0.36 units per film second,
# running up the frame (scene_x = -t * 0.36). The short time axis
# keeps the curve tips below the HUD card through the whole film:
# the chart spans about 10.8 scene units, so the tips stay clear
# of the card at the top and of the clock at the bottom.
LOG_FLOOR_GRAINS = 1.0
X_PER_DECADE = 2.2
Y_PER_SEC = 0.36

FEATURE_NAMES = ("Surveyed", "Phosphate")
FEATURE_KEYS = ("surveyed", "phosphate")


def _count_x(count: float) -> float:
    """Chart scene_y for a grain count (log axis, 1-grain floor)."""
    return math.log10(max(float(count), LOG_FLOOR_GRAINS)) * X_PER_DECADE


def _phosphate_found(surveyed: np.ndarray, positions: tuple[int, ...]) -> np.ndarray:
    """Stepped count of phosphate grains found as the survey runs."""
    found = np.zeros(len(surveyed), dtype=np.float64)
    for pos in positions:
        found += (surveyed >= float(pos)).astype(np.float64)
    return found


def bake_enceladus_phosphate(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for an enceladus_phosphate film."""
    cfg = spec.subjects.enceladus_phosphate
    if cfg is None:
        raise ValueError("enceladus_phosphate films must declare subjects.enceladus_phosphate")

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    duration = float(spec.duration_sec)

    total = int(cfg.total_grains)
    phosphate_total = int(cfg.phosphate_grains)
    positions = tuple(int(p) for p in cfg.phosphate_positions)
    if total <= 0:
        raise ValueError("total_grains must be positive")
    if phosphate_total != len(positions):
        raise ValueError(
            f"phosphate_grains ({phosphate_total}) does not match the "
            f"phosphate_positions list ({len(positions)} entries)"
        )
    if not all(1 <= p <= total for p in positions):
        raise ValueError("every phosphate position must lie between 1 and total_grains")
    if list(positions) != sorted(positions) or len(set(positions)) != len(positions):
        raise ValueError("phosphate_positions must be strictly increasing")

    # The survey counts linearly through the grains over the film,
    # reaching exactly 345 on the last frame.
    frac = np.arange(n_frames, dtype=np.float64) / max(n_frames - 1, 1)
    surveyed = total * frac
    phosphate = _phosphate_found(surveyed, positions)
    share_pct = np.where(surveyed >= 1.0, 100.0 * phosphate / np.maximum(surveyed, 1.0), 0.0)

    # Hard truth checks against the published values. A failure here
    # is a wrong bake, not a rounding difference.
    if abs(float(surveyed[0]) - 0.0) > 1e-12:
        raise ValueError("survey does not start at zero grains")
    if abs(float(surveyed[-1]) - float(total)) > 1e-9:
        raise ValueError("survey does not end at the published total")
    if abs(float(phosphate[-1]) - float(phosphate_total)) > 1e-12:
        raise ValueError("phosphate count does not end at the published nine")
    if not np.all(np.diff(surveyed) >= 0.0):
        raise ValueError("surveyed count must not decrease")
    if not np.all(np.diff(phosphate) >= 0.0):
        raise ValueError("phosphate count must not decrease")
    if abs(float(share_pct[-1]) - 100.0 * phosphate_total / total) > 1e-9:
        raise ValueError("final share is not 9 of 345")
    if int(cfg.earth_multiple_min) < 100:
        raise ValueError("the paper's bound is at least 100 times Earth's ocean")

    # --- Display mapping: chart scene coordinates. ---
    # scene_x = -t_sec * 0.36 (survey progress runs up the frame),
    # scene_y = log10(max(N, 1)) * 2.2 (count runs left to right).
    scene_x = -t_sec * Y_PER_SEC
    curves: dict[str, np.ndarray] = {
        "surveyed": np.column_stack(
            [scene_x, np.array([_count_x(n) for n in surveyed]), np.zeros(n_frames)]
        ),
        "phosphate": np.column_stack(
            [scene_x, np.array([_count_x(n) for n in phosphate]), np.zeros(n_frames)]
        ),
    }

    chart_centre = np.array(
        [
            -0.5 * duration * Y_PER_SEC,
            0.5 * (_count_x(1.0) + _count_x(1000.0)),
            0.0,
        ],
        dtype=np.float64,
    )

    def _line(y_value: float) -> np.ndarray:
        return np.array(
            [[0.0, y_value, 0.0], [-duration * Y_PER_SEC, y_value, 0.0]],
            dtype=np.float64,
        )

    complete_y = _count_x(float(total))
    body_xyz = np.stack([curves[key] for key in FEATURE_KEYS], axis=1)
    marker_radii = np.array(
        [float(cfg.marker_radius_units), float(cfg.marker_radius_units)],
        dtype=np.float64,
    )
    clock_text_frame = np.asarray(
        [f"GRAIN {int(round(float(n))):3d} OF {total}" for n in surveyed]
    )

    npz_payload.update(
        {
            "body_names": np.asarray(FEATURE_NAMES),
            "body_xyz": body_xyz,
            "body_radius_units": marker_radii,
            "planet_names": np.asarray(FEATURE_NAMES),
            "planet_scene_xyz": body_xyz,
            "grains_surveyed_frame": surveyed,
            "phosphate_grains_frame": phosphate,
            "share_pct_frame": share_pct,
            "curve_surveyed_scene_xyz": curves["surveyed"],
            "curve_phosphate_scene_xyz": curves["phosphate"],
            "complete_grains": np.asarray(float(total), dtype=np.float64),
            "complete_line_xyz": _line(complete_y),
            "complete_top_xyz": np.asarray([-duration * Y_PER_SEC, complete_y, 0.0]),
            "axis_time_xyz": np.asarray(
                [[0.0, 0.0, 0.0], [-duration * Y_PER_SEC, 0.0, 0.0]],
                dtype=np.float64,
            ),
            "axis_count_xyz": np.asarray(
                [[0.0, 0.0, 0.0], [0.0, _count_x(1000.0), 0.0]],
                dtype=np.float64,
            ),
            "gridline_1_xyz": _line(_count_x(1.0)),
            "gridline_10_xyz": _line(_count_x(10.0)),
            "gridline_100_xyz": _line(_count_x(100.0)),
            "gridline_1000_xyz": _line(_count_x(1000.0)),
            "chart_centre_xyz": chart_centre,
            "total_grains": np.asarray(float(total), dtype=np.float64),
            "phosphate_grains": np.asarray(float(phosphate_total), dtype=np.float64),
            "phosphate_positions": np.asarray(positions, dtype=np.float64),
        }
    )

    summary["enceladus_phosphate"] = {
        "source": "Postberg et al., Nature 618, 489-493 (2023), DOI 10.1038/s41586-023-05987-9",
        "total_grains": total,
        "phosphate_grains": phosphate_total,
        "phosphate_positions": list(positions),
        "positions_note": "schematic spread through the count for visibility; the paper does not order the nine",
        "final_share_pct": round(100.0 * phosphate_total / total, 2),
        "earth_multiple_min": int(cfg.earth_multiple_min),
        "ocean_phosphate": "hundreds of micromoles per kilogram (conservative bound)",
        "chart_x_per_decade": X_PER_DECADE,
        "chart_y_per_sec": Y_PER_SEC,
        "chart_log_floor_grains": LOG_FLOOR_GRAINS,
        "grains_per_sec": round(total / duration, 2),
    }
    summary["credits"].append(
        "Enceladus grain counts: Postberg et al., Nature 618, 489-493 (2023) "
        "(DOI 10.1038/s41586-023-05987-9)."
    )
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

    # Frame manifest: the camera holds on the chart centre while the
    # survey counts itself up; the clock shows the grain count.
    anchor_map = {
        "focus": chart_centre,
    }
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
    rate_label = f"1 SEC = {total / duration:.1f} GRAINS"
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = str(clock_text_frame[idx])
        frame_meta["rate_label"] = rate_label
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
