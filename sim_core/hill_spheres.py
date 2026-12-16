"""Why Venus Has No Moon bake: Hill spheres compared.

Truth method: a constants computation from published values, in
the manner of the light-day, size-weight and belt roll-up bakes.
The table is declared in the film spec from the NASA planetary
fact sheets and the Pluto system literature:

- Sun mass 1.9885 x 10^30 kg (NASA Sun fact sheet).
- Mercury: mass 3.301 x 10^23 kg, mean distance 0.387 AU.
- Venus: mass 4.867 x 10^24 kg, mean distance 0.723 AU, radius
  6,051.8 km (all NASA Planetary Fact Sheet).
- Earth: mass 5.972 x 10^24 kg, mean distance 1.000 AU; the
  Moon's distance 384,400 km (NASA Planetary Fact Sheet).
- Pluto system: Pluto mass 1.303 x 10^22 kg and Charon mass
  1.586 x 10^21 kg (NASA Pluto and Charon fact sheets, the values
  film 16 declared), separation 19,596 km, mean distance
  39.48 AU (NASA Pluto Fact Sheet).
- The small moons' distances from the system barycenter: Styx
  42,656 km, Nix 48,694 km, Kerberos 57,783 km, Hydra 64,738 km
  (Showalter and Hamilton 2015).

The bake computes each Hill radius from the published masses and
distances with r = a (m / 3M)^(1/3). Pluto's sphere is computed
from the mass of the whole Pluto system, Pluto and Charon
together, because the five moons circle the pair and not Pluto
alone. The stable zone drawn inside each sphere is one half of
its Hill radius, the drawn form of the prograde stability limit
of about 0.49 Hill radii in Domingos, Winter and Yokoyama 2006.
The bake also splits the Pluto and Charon separation in the
inverse mass ratio, as film 16 did, so the pair rides at the
centre of Pluto's sphere with Charon on its true circle.

No time passes: the film is one fixed comparison with a moving
camera, in film 13's manner. The moons stand at declared fixed
phases on their circles.

Display mapping (declared in the spec, disclosed in SCRIPT.md):
both spheres are drawn under one shared display_units_per_km, so
their drawn radii keep the true ratio (Pluto's sphere drawn 9.00
units, Venus's 1.14). Venus at its sphere's centre is drawn at a
declared display radius, about 50 times wider than the sphere
scale. The Pluto system's orbit rings are drawn under
system_units_per_km, about 22 times the sphere scale, and the
bodies on them are drawn at declared display radii that keep the
Pluto and Charon size ratio true.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.hill_spheres_math import circle_points, hill_radius_km, hill_share, phase_position
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.pluto_charon_math import barycentric_distances_km

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"
PLANES = ("xy", "xz", "yz")


def hill_spheres_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared values."""
    cfg = spec.subjects.hill_spheres
    if cfg is None:
        raise ValueError("hill_spheres template requires subjects.hill_spheres")
    sun = float(cfg.sun_mass_kg)
    au_km = float(cfg.au_km)
    stable_fraction = float(cfg.stable_fraction)
    k = float(cfg.display_units_per_km)
    sys_k = float(cfg.system_units_per_km)

    planets: list[dict[str, Any]] = []
    for planet in cfg.planets:
        a_km = float(planet.semi_major_au) * au_km
        r_h = hill_radius_km(a_km, float(planet.mass_kg), sun)
        planets.append(
            {
                "name": planet.name,
                "mass_kg": float(planet.mass_kg),
                "semi_major_au": float(planet.semi_major_au),
                "semi_major_km": a_km,
                "hill_radius_km": r_h,
                "stable_radius_km": stable_fraction * r_h,
                "hill_radius_units": r_h * k,
                "stable_radius_units": stable_fraction * r_h * k,
            }
        )

    pluto_mass = float(cfg.pluto_mass_kg)
    charon_mass = float(cfg.charon_mass_kg)
    system_mass = pluto_mass + charon_mass
    pluto_a_km = float(cfg.pluto_semi_major_au) * au_km
    pluto_hill = hill_radius_km(pluto_a_km, system_mass, sun)
    pluto_hill_alone = hill_radius_km(pluto_a_km, pluto_mass, sun)
    planets.append(
        {
            "name": "Pluto",
            "mass_kg": system_mass,
            "semi_major_au": float(cfg.pluto_semi_major_au),
            "semi_major_km": pluto_a_km,
            "hill_radius_km": pluto_hill,
            "stable_radius_km": stable_fraction * pluto_hill,
            "hill_radius_units": pluto_hill * k,
            "stable_radius_units": stable_fraction * pluto_hill * k,
        }
    )
    by_name = {row["name"]: row for row in planets}
    earth_hill = by_name["Earth"]["hill_radius_km"]
    venus_row = by_name["Venus"]

    d_pluto_km, d_charon_km = barycentric_distances_km(
        float(cfg.pluto_charon_separation_km), pluto_mass, charon_mass
    )

    origin = np.zeros(3, dtype=np.float64)
    venus_centre = np.array([float(cfg.venus_x_units), 0.0, 0.0], dtype=np.float64)

    moons: list[dict[str, Any]] = [
        {
            "name": "Charon",
            "distance_km": d_charon_km,
            "share": hill_share(d_charon_km, pluto_hill),
            "ring_units": d_charon_km * sys_k,
            "phase_deg": float(cfg.charon_phase_deg),
            "display_radius_units": float(cfg.charon_display_radius_units),
            "body_hex": "#8E8578",
        }
    ]
    for moon in cfg.moons:
        moons.append(
            {
                "name": moon.name,
                "distance_km": float(moon.distance_km),
                "share": hill_share(float(moon.distance_km), pluto_hill),
                "ring_units": float(moon.distance_km) * sys_k,
                "phase_deg": float(moon.phase_deg),
                "display_radius_units": float(moon.display_radius_units),
                "body_hex": moon.body_hex or "",
            }
        )
    for moon in moons:
        moon["pos_units"] = phase_position(origin, moon["ring_units"], moon["phase_deg"])

    pluto_pos = phase_position(
        origin, d_pluto_km * sys_k, float(cfg.charon_phase_deg) + 180.0
    )

    return {
        "planets": planets,
        "by_name": by_name,
        "pluto_system_mass_kg": system_mass,
        "pluto_hill_alone_km": pluto_hill_alone,
        "moon_distance_km": float(cfg.moon_distance_km),
        "moon_share": hill_share(float(cfg.moon_distance_km), earth_hill),
        "d_pluto_km": d_pluto_km,
        "d_charon_km": d_charon_km,
        "moons": moons,
        "pluto_pos_units": pluto_pos,
        "venus_centre_units": venus_centre,
        "venus_hill_radius_units": venus_row["hill_radius_units"],
        "venus_stable_radius_units": venus_row["stable_radius_units"],
    }


def _sphere_rings(centre: np.ndarray, radius_units: float) -> np.ndarray:
    """The three great-circle rings of one sphere, centred on centre."""
    return np.stack(
        [circle_points(radius_units, plane) + centre for plane in PLANES], axis=0
    )


def bake_hill_spheres(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a hill_spheres film."""
    cfg = spec.subjects.hill_spheres
    if cfg is None:
        raise ValueError("hill_spheres template requires subjects.hill_spheres")
    table = hill_spheres_table(spec)
    planets = table["planets"]
    moons = table["moons"]
    venus_centre = table["venus_centre_units"]
    origin = np.zeros(3, dtype=np.float64)
    pluto_row = table["by_name"]["Pluto"]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    npz_payload.update(
        {
            "planet_names": np.asarray([r["name"] for r in planets]),
            "planet_mass_kg": np.asarray([r["mass_kg"] for r in planets]),
            "planet_semi_major_au": np.asarray([r["semi_major_au"] for r in planets]),
            "planet_hill_radius_km": np.asarray([r["hill_radius_km"] for r in planets]),
            "planet_stable_radius_km": np.asarray([r["stable_radius_km"] for r in planets]),
            "planet_hill_radius_units": np.asarray([r["hill_radius_units"] for r in planets]),
            "planet_stable_radius_units": np.asarray([r["stable_radius_units"] for r in planets]),
            "pluto_system_mass_kg": np.asarray(table["pluto_system_mass_kg"], dtype=np.float64),
            "pluto_hill_alone_km": np.asarray(table["pluto_hill_alone_km"], dtype=np.float64),
            "moon_distance_km": np.asarray(table["moon_distance_km"], dtype=np.float64),
            "moon_share": np.asarray(table["moon_share"], dtype=np.float64),
            "d_pluto_km": np.asarray(table["d_pluto_km"], dtype=np.float64),
            "d_charon_km": np.asarray(table["d_charon_km"], dtype=np.float64),
            "moon_names": np.asarray([m["name"] for m in moons]),
            "moon_distance_km_arr": np.asarray([m["distance_km"] for m in moons]),
            "moon_share_arr": np.asarray([m["share"] for m in moons]),
            "moon_ring_units": np.asarray([m["ring_units"] for m in moons]),
            "moon_phase_deg": np.asarray([m["phase_deg"] for m in moons]),
            "moon_pos_units": np.stack([m["pos_units"] for m in moons], axis=0),
            "moon_display_radius_units": np.asarray([m["display_radius_units"] for m in moons]),
            "moon_hex": np.asarray([m["body_hex"] for m in moons]),
            "moon_ring_xyz": np.stack(
                [circle_points(m["ring_units"], "xy") for m in moons], axis=0
            ),
            "pluto_pos_units": table["pluto_pos_units"],
            "pluto_radius_km": np.asarray(float(cfg.pluto_radius_km), dtype=np.float64),
            "charon_radius_km": np.asarray(float(cfg.charon_radius_km), dtype=np.float64),
            "pluto_display_radius_units": np.asarray(float(cfg.pluto_display_radius_units), dtype=np.float64),
            "venus_centre_units": venus_centre,
            "venus_radius_km": np.asarray(float(cfg.venus_radius_km), dtype=np.float64),
            "venus_display_radius_units": np.asarray(float(cfg.venus_display_radius_units), dtype=np.float64),
            "venus_hill_rings_xyz": _sphere_rings(venus_centre, table["venus_hill_radius_units"]),
            "venus_stable_rings_xyz": _sphere_rings(venus_centre, table["venus_stable_radius_units"]),
            "pluto_hill_rings_xyz": _sphere_rings(origin, pluto_row["hill_radius_units"]),
            "pluto_stable_rings_xyz": _sphere_rings(origin, pluto_row["stable_radius_units"]),
            "display_units_per_km": np.asarray(float(cfg.display_units_per_km), dtype=np.float64),
            "system_units_per_km": np.asarray(float(cfg.system_units_per_km), dtype=np.float64),
            "stable_fraction": np.asarray(float(cfg.stable_fraction), dtype=np.float64),
        }
    )
    summary["hill_spheres"] = {
        "sun_mass_kg": float(cfg.sun_mass_kg),
        "stable_fraction": float(cfg.stable_fraction),
        "display_units_per_km": float(cfg.display_units_per_km),
        "system_units_per_km": float(cfg.system_units_per_km),
        "planets": [
            {
                "name": r["name"],
                "mass_kg": r["mass_kg"],
                "semi_major_au": r["semi_major_au"],
                "hill_radius_km": round(r["hill_radius_km"], 1),
                "stable_radius_km": round(r["stable_radius_km"], 1),
                "hill_radius_units": round(r["hill_radius_units"], 4),
                "stable_radius_units": round(r["stable_radius_units"], 4),
            }
            for r in planets
        ],
        "pluto_system_mass_kg": table["pluto_system_mass_kg"],
        "pluto_hill_alone_km": round(table["pluto_hill_alone_km"], 1),
        "moon_distance_km": table["moon_distance_km"],
        "moon_share": round(table["moon_share"], 5),
        "moon_share_pct": round(100.0 * table["moon_share"], 2),
        "d_pluto_km": round(table["d_pluto_km"], 1),
        "d_charon_km": round(table["d_charon_km"], 1),
        "moons": [
            {
                "name": m["name"],
                "distance_km": round(m["distance_km"], 1),
                "share": round(m["share"], 6),
                "share_pct": round(100.0 * m["share"], 3),
                "ring_units": round(m["ring_units"], 4),
                "phase_deg": m["phase_deg"],
                "display_radius_units": m["display_radius_units"],
            }
            for m in moons
        ],
        "venus_radius_km": float(cfg.venus_radius_km),
        "venus_display_radius_units": float(cfg.venus_display_radius_units),
        "venus_true_radius_units": float(cfg.venus_radius_km) * float(cfg.display_units_per_km),
        "venus_enlargement": float(cfg.venus_display_radius_units)
        / (float(cfg.venus_radius_km) * float(cfg.display_units_per_km)),
        "system_enlargement": float(cfg.system_units_per_km) / float(cfg.display_units_per_km),
    }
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

    # Frame manifest: camera targets are the two sphere centres.
    # The clock states plainly that no time passes: the film is
    # one fixed comparison with a moving camera.
    venus_track = np.tile(venus_centre, (n_frames, 1))
    pluto_track = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map: dict[str, np.ndarray] = {"venus": venus_track, "pluto": pluto_track}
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
        sun_scene_xyz=pluto_track,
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
    for frame_meta in manifest["frames"]:
        frame_meta["clock_text"] = CLOCK_TEXT
        frame_meta["rate_label"] = RATE_TEXT
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
