"""Voyager 1 light-day ladder bake: a signal races the distance ladder.

Truth method: this film's truth is a small table of defined constants
and cited values, plus one ephemeris read, not an integration.

- The speed of light, 299,792.458 km/s (exact, SI definition), and
  the astronomical unit, 149,597,870.7 km (exact, IAU 2012
  definition). One light-day is therefore 25,902,068,371.2 km, which
  is 173.1446 AU, or 16.0948 billion miles (1 mile = 1.609344 km,
  exact).
- The crossing: NASA Science (Voyager mission status) states that on
  18 November 2026 at 10:16:07 UTC (05:16:07 EST), Voyager 1 was
  16.094 billion miles (25.902 billion km) from Earth, one light-day.
  The bake takes the spacecraft's Earth distance at that epoch as one
  light-day exactly, because that is the milestone NASA published.
- The Moon rung: mean Earth to Moon distance 384,400 km (NASA Moon
  fact sheet), which light covers in 1.2822 seconds.
- The Sun rung: 1 AU, which light covers in 499.0048 seconds, or
  8.3167 minutes.
- The Neptune rung: Neptune's distance from Earth at the crossing
  epoch, read from the DE421 planets branch of this bake (the shared
  ephemeris branch in sim_core.bake). At the epoch it measures
  29.2896 AU, which light covers in 14,615.6 seconds, or 4.0599
  hours. The value is read from the bake payload, never typed in.
- Voyager's recession: about 16.92 km/s away from the Sun (JPL
  Horizons odometer values reported for December 2026), which is
  3.569 AU per year. The film prints the rounded house values, about
  17 km/s and about 3.6 AU per year.

The film's clock is the signal's own travel time. A pulse leaves
Earth at the crossing moment and the bake maps film time to signal
elapsed time in four staged legs, so each rung gets screen time:

- 0 to 3 s of film: signal 0 to 2 seconds (the Moon rung falls here).
- 3 to 8 s: signal 2 seconds to 499.0048 seconds (the Sun rung).
- 8 to 18 s: signal 499.0048 seconds to the Neptune light time.
- 18 to 27 s: signal from Neptune's light time to 86,400 seconds.
- 27 to 30 s: the pulse holds at Voyager 1 at one light-day.

The mapping is a display choice and SCRIPT.md states it plainly. The
elapsed time printed at every frame is the true signal time under
that mapping, and each rung is crossed at its true light time.

Display mapping: distances from Earth are compressed with the
declared solar_system_log_v1 map (3.0 scene units times log1p of the
AU distance), so the Moon rung would sit 0.0077 units from Earth,
inside the Earth disc. The Moon marker is therefore drawn on a short
stalk at a declared display radius of 1.10 units. Every other rung
sits at its log-map radius: the Sun rung at 2.08 units, Neptune at
about 10.24, Voyager 1 at 15.48. Marker azimuths in the scene plane
are display choices. Every printed distance and time is the true
value from the table above.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
import numpy as np
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map

# --- The truth table -------------------------------------------------
C_KM_S = float(const.c.to(u.km / u.s).value)  # 299792.458, exact (SI)
MILE_KM = 1.609344  # exact, international mile
MOON_KM = 384_400.0  # mean Earth-Moon distance, NASA Moon fact sheet
CROSSING_ISO = "2026-11-18T10:16:07"  # UTC, NASA Science mission status
CROSSING_JD = float(Time(CROSSING_ISO, format="isot", scale="utc").jd)
VOYAGER_SPEED_KMS = 16.92  # heliocentric, JPL Horizons, December 2026
VOYAGER_LAUNCH_YEAR = 1977

# Display choices: azimuths of the markers in the scene plane, and the
# Moon stalk radius (its log-map radius of 0.0077 units is inside the
# Earth disc, so the marker rides a declared stalk instead).
MOON_AZIMUTH_DEG = 32.0
SUN_AZIMUTH_DEG = 205.0
NEPTUNE_AZIMUTH_DEG = 150.0
VOYAGER_AZIMUTH_DEG = 100.0
MOON_STALK_UNITS = 1.10
BG_SPHERE_RADIUS_UNITS = 420.0

# Signal-time staging legs: (film second, signal second at leg start).
# The Neptune leg boundary is filled in from the bake's DE421 read.
_LEG_FILM_SEC = [0.0, 3.0, 8.0, 18.0, 27.0, 30.0]


def light_ladder_stats(neptune_geo_au: float) -> dict[str, float]:
    """Compute every derived number in the film from the truth table."""
    light_day_km = C_KM_S * 86400.0
    light_day_au = light_day_km / AU_TO_KM
    sun_light_sec = AU_TO_KM / C_KM_S
    neptune_light_sec = float(neptune_geo_au) * sun_light_sec
    speed_au_yr = VOYAGER_SPEED_KMS * DAYS_PER_JULIAN_YR * 86400.0 / AU_TO_KM
    return {
        "c_km_s": C_KM_S,
        "light_day_km": light_day_km,
        "light_day_au": light_day_au,
        "light_day_miles": light_day_km / MILE_KM,
        "moon_km": MOON_KM,
        "moon_light_sec": MOON_KM / C_KM_S,
        "sun_light_sec": sun_light_sec,
        "sun_light_min": sun_light_sec / 60.0,
        "neptune_geo_au": float(neptune_geo_au),
        "neptune_light_sec": neptune_light_sec,
        "neptune_light_hours": neptune_light_sec / 3600.0,
        "voyager_light_sec": 86400.0,
        "voyager_speed_kms": VOYAGER_SPEED_KMS,
        "voyager_speed_au_yr": speed_au_yr,
        "crossing_jd": CROSSING_JD,
    }


def signal_elapsed_sec(
    t_sec: np.ndarray, neptune_light_sec: float
) -> np.ndarray:
    """Map film seconds to true signal elapsed seconds (staged legs)."""
    sun_light_sec = AU_TO_KM / C_KM_S
    film_knots = np.asarray(_LEG_FILM_SEC, dtype=np.float64)
    sig_knots = np.asarray(
        [0.0, 2.0, sun_light_sec, float(neptune_light_sec), 86400.0, 86400.0],
        dtype=np.float64,
    )
    return np.interp(np.asarray(t_sec, dtype=np.float64), film_knots, sig_knots)


def _signal_rate_label(elapsed: np.ndarray, t_sec: np.ndarray) -> list[str]:
    """State the live signal-clock rate in plain words, per frame."""
    deriv = np.gradient(elapsed, t_sec)
    labels: list[str] = []
    for rate in deriv:
        r = float(rate)
        if r <= 0.01:
            labels.append("SIGNAL HELD AT VOYAGER 1")
        elif r < 10.0:
            labels.append(f"1 SEC = {r:.1f} SIGNAL SEC")
        else:
            labels.append(f"1 SEC = {r:,.0f} SIGNAL SEC")
    return labels


def _clock_text(elapsed_sec: float) -> str:
    e = float(elapsed_sec)
    h = int(e // 3600.0)
    m = int((e - 3600.0 * h) // 60.0)
    s = e - 3600.0 * h - 60.0 * m
    return f"SIGNAL +{h:02d}:{m:02d}:{s:04.1f}"


def _azimuth_unit(deg: float) -> np.ndarray:
    rad = np.deg2rad(float(deg))
    return np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)


def bake_light_ladder(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a light_ladder film."""
    # Neptune's geocentric distance at the crossing epoch, read from
    # the shared DE421 planets branch (planet_helio_au is Sun-relative
    # at the spec epoch, which the spec sets to the crossing JD).
    planet_names = [str(n) for n in npz_payload.get("planet_names", [])]
    helio = npz_payload.get("planet_helio_au")
    if helio is None or "Earth" not in planet_names or "Neptune" not in planet_names:
        raise ValueError(
            "light_ladder bake requires the DE421 planets branch with Earth and Neptune"
        )
    earth0 = helio[0, planet_names.index("Earth")]
    neptune0 = helio[0, planet_names.index("Neptune")]
    neptune_geo_au = float(np.linalg.norm(neptune0 - earth0))

    stats = light_ladder_stats(neptune_geo_au)
    light_day_au = stats["light_day_au"]

    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_sec)

    elapsed = signal_elapsed_sec(t_sec, stats["neptune_light_sec"])
    pulse_au = elapsed * C_KM_S / AU_TO_KM
    pulse_hours = elapsed / 3600.0
    pulse_bkm = elapsed * C_KM_S / 1.0e9

    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")

    def radius_units(dist_au: np.ndarray) -> np.ndarray:
        pts = np.stack(
            [np.asarray(dist_au, dtype=np.float64),
             np.zeros_like(np.asarray(dist_au, dtype=np.float64)),
             np.zeros_like(np.asarray(dist_au, dtype=np.float64))],
            axis=1,
        )
        return apply_scale_map(scheme, pos_au=pts, **scale_params)["scene_xyz"][:, 0]

    moon_au = MOON_KM / AU_TO_KM
    rung_au = np.asarray(
        [moon_au, 1.0, neptune_geo_au, light_day_au], dtype=np.float64
    )
    rung_units_true = radius_units(rung_au)
    rung_units = rung_units_true.copy()
    rung_units[0] = MOON_STALK_UNITS  # declared display stalk, see module docstring

    azimuths = {
        "Earth": None,
        "Moon": MOON_AZIMUTH_DEG,
        "Sun": SUN_AZIMUTH_DEG,
        "Neptune": NEPTUNE_AZIMUTH_DEG,
        "Voyager 1": VOYAGER_AZIMUTH_DEG,
    }
    body_names = ["Earth", "Moon", "Sun", "Neptune", "Voyager 1"]
    body_radius_units = np.asarray([0.34, 0.10, 0.42, 0.20, 0.17], dtype=np.float64)
    body_xyz = np.zeros((len(body_names), n_frames, 3), dtype=np.float64)
    for idx, name in enumerate(body_names):
        if name == "Earth":
            continue
        rung_idx = ["Moon", "Sun", "Neptune", "Voyager 1"].index(name)
        pos = rung_units[rung_idx] * _azimuth_unit(azimuths[name])
        body_xyz[idx, :, :] = pos[None, :]

    pulse_units = radius_units(pulse_au)
    voy_dir = _azimuth_unit(VOYAGER_AZIMUTH_DEG)
    pulse_head_xyz = pulse_units[:, None] * voy_dir[None, :]

    npz_payload.update(
        {
            "body_names": np.asarray(body_names),
            "body_centre_xyz": body_xyz,
            "body_radius_units": body_radius_units,
            "rung_radius_units": rung_units,
            "rung_radius_units_true": rung_units_true,
            "rung_light_sec": np.asarray(
                [stats["moon_light_sec"], stats["sun_light_sec"],
                 stats["neptune_light_sec"], 86400.0],
                dtype=np.float64,
            ),
            "signal_elapsed_sec_frame": elapsed,
            "signal_elapsed_hours_frame": pulse_hours,
            "signal_distance_bkm_frame": pulse_bkm,
            "pulse_radius_au_frame": pulse_au,
            "pulse_radius_units_frame": pulse_units,
            "pulse_head_xyz": pulse_head_xyz,
            "voyager_scene_xyz": body_xyz[4],
            "light_day_km": np.asarray(stats["light_day_km"], dtype=np.float64),
            "light_day_au": np.asarray(light_day_au, dtype=np.float64),
            "light_day_miles": np.asarray(stats["light_day_miles"], dtype=np.float64),
            "moon_light_sec": np.asarray(stats["moon_light_sec"], dtype=np.float64),
            "sun_light_sec": np.asarray(stats["sun_light_sec"], dtype=np.float64),
            "neptune_geo_au": np.asarray(neptune_geo_au, dtype=np.float64),
            "neptune_light_sec": np.asarray(stats["neptune_light_sec"], dtype=np.float64),
            "neptune_light_hours": np.asarray(
                stats["neptune_light_hours"], dtype=np.float64
            ),
            "voyager_speed_kms": np.asarray(VOYAGER_SPEED_KMS, dtype=np.float64),
            "crossing_jd": np.asarray(CROSSING_JD, dtype=np.float64),
        }
    )
    summary["light_ladder"] = {
        "light_day_km": round(stats["light_day_km"], 1),
        "light_day_au": round(light_day_au, 4),
        "light_day_miles": round(stats["light_day_miles"], 0),
        "moon_km": MOON_KM,
        "moon_light_sec": round(stats["moon_light_sec"], 4),
        "sun_light_sec": round(stats["sun_light_sec"], 4),
        "sun_light_min": round(stats["sun_light_min"], 4),
        "neptune_geo_au": round(neptune_geo_au, 4),
        "neptune_light_sec": round(stats["neptune_light_sec"], 1),
        "neptune_light_hours": round(stats["neptune_light_hours"], 4),
        "voyager_speed_kms": VOYAGER_SPEED_KMS,
        "voyager_speed_au_yr": round(stats["voyager_speed_au_yr"], 4),
        "crossing_jd": CROSSING_JD,
        "crossing_utc": "2026-11-18 10:16:07 UTC",
        "rung_radius_units": [round(float(x), 3) for x in rung_units],
        "signal_elapsed_end_sec": round(float(elapsed[-1]), 1),
    }
    summary["credits"].append(
        "Voyager 1 crossing epoch and distance: NASA Science, Voyager mission status."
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

    # Frame manifest: the camera holds on Earth for the whole race,
    # pulling back slowly as the pulse climbs the ladder.
    earth_anchor = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map = {
        "earth": earth_anchor,
        "voyager": body_xyz[4],
        "sun": body_xyz[2],
        "neptune": body_xyz[3],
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
        t_yr=time_curve["t_yr"],
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=earth_anchor,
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
    rate_labels = _signal_rate_label(elapsed, t_sec)
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = _clock_text(float(elapsed[idx]))
        frame_meta["rate_label"] = rate_labels[idx]
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
