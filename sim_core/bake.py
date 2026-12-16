"""Pass 1 physics bake: generates truth_frames.npz and truth_summary.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import Galactocentric, SkyCoord

from sim_core.catalogues import HYGCatalogue, JPLEphemeris, sun_galactocentric_state
from sim_core.constants import PC_TO_LY, PLANET_MASSES_MSUN, default_data_dir
from sim_core.barycenter import bake_barycenter
from sim_core.black_hole_swap import bake_black_hole_swap
from sim_core.clipper_detour import bake_clipper_detour
from sim_core.gravity_sheet import bake_gravity_sheet
from sim_core.helical import bake_helical
from sim_core.hyperbolic import bake_hyperbolic_visitors
from sim_core.hypervelocity import bake_hypervelocity
from sim_core.nearest_neighbor import bake_nearest_neighbor
from sim_core.kepler_orbit import bake_kepler_orbit
from sim_core.seasons import bake_seasons
from sim_core.venus_days import bake_venus_days
from sim_core.uranus_daylight import bake_uranus_daylight
from sim_core.kamo_oalewa import bake_kamo_oalewa
from sim_core.hd20782b import bake_hd20782b
from sim_core.apophis_flyby import bake_apophis_flyby
from sim_core.saturn_moons import bake_saturn_moons
from sim_core.uranus_moons import bake_uranus_moons
from sim_core.betelgeuse_companion import bake_betelgeuse_companion
from sim_core.great_red_spot import bake_great_red_spot
from sim_core.io_eruptions import bake_io_eruptions
from sim_core.enceladus_phosphate import bake_enceladus_phosphate
from sim_core.ligeia_mare import bake_ligeia_mare
from sim_core.mars_flyby import bake_mars_flyby
from sim_core.jupiter_moon_cloud import bake_jupiter_moon_cloud
from sim_core.stellar_kinematics import bake_stellar_kinematics
from sim_core.light_day import bake_light_day
from sim_core.light_ladder import bake_light_ladder
from sim_core.moon_path import bake_moon_path
from sim_core.precession import bake_precession
from sim_core.retrograde import bake_retrograde
from sim_core.white_dwarf_transit import bake_white_dwarf_transit
from sim_core.yr4_moon_flyby import bake_yr4_moon_flyby
from sim_core.size_weight import bake_size_weight
from sim_core.well_comparison import bake_well_comparison
from sim_core.belt_rollup import bake_belt_rollup
from sim_core.phobos_decay import bake_phobos_decay
from sim_core.pluto_charon import bake_pluto_charon
from sim_core.hill_spheres import bake_hill_spheres
from sim_core.horizon_crossing import bake_horizon_crossing
from sim_core.eighty_jupiters import bake_eighty_jupiters
from sim_core.rogue_well import bake_rogue_well
from sim_core.integrators import (
    MilkyWayPotential,
    integrate_galactic_orbits,
    integrate_nbody_at_times,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    LocalGalacticFrame,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map
from sim_core.spec_schema import FilmSpec, load_spec
from sim_core.time_curves import build_time_curve


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _advance_to_start_epoch(
    pos0_kpc: np.ndarray,
    vel0_kpc_myr: np.ndarray,
    start_myr: float,
    potential: MilkyWayPotential,
) -> tuple[np.ndarray, np.ndarray]:
    if abs(start_myr) <= 1e-15:
        return pos0_kpc, vel0_kpc_myr
    pre = integrate_galactic_orbits(
        pos0_kpc,
        vel0_kpc_myr,
        np.array([0.0, start_myr], dtype=np.float64),
        potential=potential,
    )
    return pre["pos_kpc"][-1], pre["vel_kpc_myr"][-1]


def bake_film(
    spec_or_path: FilmSpec | Path | str,
    out_dir: Path | str,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run Pass 1 physics integration and write truth_frames.npz and truth_summary.json."""
    spec = load_spec(spec_or_path) if not isinstance(spec_or_path, FilmSpec) else spec_or_path
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_data = Path(data_dir) if data_dir is not None else default_data_dir()

    if spec.schema_version >= 2 or (spec.actors and spec.template == "composable"):
        from sim_core.composable_bake import bake_composable_film

        return bake_composable_film(spec, out_path, resolved_data)

    assert spec.epoch is not None and spec.subjects is not None

    time_curve = build_time_curve(
        duration_sec=spec.duration_sec,
        fps=spec.fps,
        start_yr=spec.epoch.start_yr,
        clock_schedule=spec.epoch.clock_schedule,
    )
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_yr)

    npz_payload: dict[str, Any] = {
        "frame": time_curve["frame"],
        "t_sec": time_curve["t_sec"],
        "t_yr": t_yr,
        "rate_yr_per_sec": time_curve["rate_yr_per_sec"],
        "clock_labels": np.asarray(time_curve["clock_labels"]),
    }

    summary: dict[str, Any] = {
        "slug": spec.slug,
        "template": spec.template,
        "duration_sec": spec.duration_sec,
        "fps": spec.fps,
        "num_frames": n_frames,
        "start_yr": spec.epoch.start_yr,
        "end_yr": float(t_yr[-1]),
        "scale_map_spec": spec.scale_map.model_dump(),
        "credits": [],
    }

    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")

    if spec.subjects.tracked_stars:
        hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
        r0_kpc = spec.subjects.sun_galactic.r0_kpc
        sun_p0, sun_v0, _ = sun_galactocentric_state(r0_kpc=r0_kpc)

        star_records = [hyg.get_star(name, r0_kpc=r0_kpc) for name in spec.subjects.tracked_stars]
        for rec, req_name in zip(star_records, spec.subjects.tracked_stars):
            if not rec.has_complete_kinematics:
                raise ValueError(f"Star '{req_name}' lacks complete 6D kinematics in HYG")

        pos0_list = [sun_p0] + [rec.gc_pos_kpc for rec in star_records]
        vel0_list = [sun_v0] + [rec.gc_vel_kpc_myr for rec in star_records]
        pos0_kpc = np.stack(pos0_list, axis=0)
        vel0_kpc_myr = np.stack(vel0_list, axis=0)

        pot = MilkyWayPotential()
        start_myr = spec.epoch.start_yr / 1e6
        pos_start, vel_start = _advance_to_start_epoch(pos0_kpc, vel0_kpc_myr, start_myr, pot)

        rel_t_myr = (t_yr - t_yr[0]) / 1e6
        gal_sim = integrate_galactic_orbits(
            pos_start,
            vel_start,
            rel_t_myr,
            potential=pot,
            max_dt_myr=0.02,
            method="verlet",
        )

        pos_kpc = gal_sim["pos_kpc"]
        vel_kpc_myr = gal_sim["vel_kpc_myr"]
        sun_gc_kpc = pos_kpc[:, 0, :]
        stars_gc_kpc = pos_kpc[:, 1:, :]
        tracked_dist_ly = np.linalg.norm(
            stars_gc_kpc - sun_gc_kpc[:, None, :], axis=-1
        ) * (1000.0 * PC_TO_LY)

        mapped = apply_scale_map(
            scheme,
            sun_gc_kpc=sun_gc_kpc,
            bodies_gc_kpc=stars_gc_kpc,
            **scale_params,
        )

        # Integrate the Sun backward -18.0 Myr for the opening trailing trajectory arc.
        t_past_myr = np.linspace(0.0, -18.0, 90, dtype=np.float64)
        past_sim = integrate_galactic_orbits(
            pos_start[:1],
            vel_start[:1],
            t_past_myr,
            potential=pot,
            max_dt_myr=0.05,
            method="verlet",
        )
        sun_past_gc_kpc = past_sim["pos_kpc"][::-1, 0, :]
        sun_past_scene_xyz = apply_scale_map(
            scheme,
            sun_gc_kpc=sun_past_gc_kpc,
            bodies_gc_kpc=np.zeros((len(sun_past_gc_kpc), 1, 3), dtype=np.float64),
            **scale_params,
        )["sun_scene_xyz"]

        tracked_hyg_ids = np.asarray([r.hyg_id for r in star_records], dtype=np.int64)
        hyg_slice = load_hyg_slice(
            hyg,
            max_dist_ly=2000.0,
            max_absmag=1.5,
            max_stars=900,
        )
        keep_bg = ~np.isin(hyg_slice["hyg_id"], tracked_hyg_ids)
        bg_pos_pc = hyg_slice["pos_pc"][keep_bg]
        if len(bg_pos_pc) > 0:
            bg_icrs = SkyCoord(
                x=bg_pos_pc[:, 0] * u.pc,
                y=bg_pos_pc[:, 1] * u.pc,
                z=bg_pos_pc[:, 2] * u.pc,
                representation_type="cartesian",
                frame="icrs",
            )
            bg_gc_kpc = (
                bg_icrs.transform_to(Galactocentric(galcen_distance=r0_kpc * u.kpc))
                .cartesian.xyz.to(u.kpc)
                .value.T.astype(np.float64)
            )
            bg_gc_kpc = bg_gc_kpc + (sun_gc_kpc[0] - sun_p0)[None, :]
            bg_scene_xyz = apply_scale_map(
                scheme,
                sun_gc_kpc=sun_gc_kpc[0:1],
                bodies_gc_kpc=bg_gc_kpc[None, :, :],
                **scale_params,
            )["bodies_scene_xyz"][0]
        else:
            bg_scene_xyz = np.zeros((0, 3), dtype=np.float64)

        bg_npz_path = out_path / "bg_stars_hyg.npz"
        np.savez_compressed(
            bg_npz_path,
            hyg_id=hyg_slice["hyg_id"][keep_bg],
            scene_xyz=bg_scene_xyz.astype(np.float32),
            dist_ly=hyg_slice["dist_ly"][keep_bg].astype(np.float32),
            mag=hyg_slice["mag"][keep_bg].astype(np.float32),
            absmag=hyg_slice["absmag"][keep_bg].astype(np.float32),
            ci=hyg_slice["ci"][keep_bg].astype(np.float32),
        )

        # Interpolate camera poses across all frames and write frame_manifest.json.
        anchor_map: dict[str, np.ndarray] = {
            "sun": mapped["sun_scene_xyz"],
            "galactic_center": np.zeros_like(mapped["sun_scene_xyz"]),
        }
        for idx, name in enumerate(spec.subjects.tracked_stars):
            anchor_map[name] = mapped["bodies_scene_xyz"][:, idx, :]
        cam_interp = CameraAnchorInterpolator.from_camera_spec(
            spec.camera, width=spec.resolution[0], height=spec.resolution[1]
        )
        camera_poses = cam_interp.evaluate_sequence(time_curve["t_sec"], anchor_map)

        lz0 = float(
            sun_gc_kpc[0, 0] * vel_kpc_myr[0, 0, 1]
            - sun_gc_kpc[0, 1] * vel_kpc_myr[0, 0, 0]
        )
        rot_sign = -1.0 if lz0 < 0.0 else 1.0
        local_frame = LocalGalacticFrame(
            r0_pc=r0_kpc * 1000.0,
            v_circ_kms=spec.subjects.sun_galactic.v_circ_kms,
            z_amp_pc=spec.subjects.sun_galactic.z_amp_pc,
            z_period_myr=spec.subjects.sun_galactic.z_period_myr,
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
            tracked_stars=spec.subjects.tracked_stars,
            t_sec=time_curve["t_sec"],
            t_yr=t_yr,
            rate_yr_per_sec=time_curve["rate_yr_per_sec"],
            schedule_labels=time_curve["clock_labels"],
            sun_scene_xyz=mapped["sun_scene_xyz"],
            camera_poses=camera_poses,
            galaxy_rotation_sign=rot_sign,
            omega_gal_rad_per_myr=local_frame.angular_rate_rad_per_myr(),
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
        manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")

        npz_payload.update(
            {
                "tracked_names": np.asarray(spec.subjects.tracked_stars),
                "tracked_hyg_ids": tracked_hyg_ids,
                "tracked_mags": np.asarray([r.mag for r in star_records], dtype=np.float64),
                "tracked_cis": np.asarray([r.ci for r in star_records], dtype=np.float64),
                "sun_gc_kpc": sun_gc_kpc,
                "sun_vel_kpc_myr": vel_kpc_myr[:, 0, :],
                "sun_past_gc_kpc": sun_past_gc_kpc,
                "sun_past_scene_xyz": sun_past_scene_xyz,
                "tracked_gc_kpc": stars_gc_kpc,
                "tracked_vel_kpc_myr": vel_kpc_myr[:, 1:, :],
                "tracked_dist_ly": tracked_dist_ly,
                "sun_scene_xyz": mapped["sun_scene_xyz"],
                "tracked_scene_xyz": mapped["bodies_scene_xyz"],
                "energy_drift_max": np.asarray(gal_sim["max_energy_drift"], dtype=np.float64),
                "angmom_drift_max": np.asarray(gal_sim["max_lz_drift"], dtype=np.float64),
            }
        )

        mid_idx = n_frames // 2
        star_summary = {}
        for idx, name in enumerate(spec.subjects.tracked_stars):
            star_summary[name] = {
                "hyg_id": star_records[idx].hyg_id,
                "mag": round(star_records[idx].mag, 3),
                "dist_ly_start": round(float(tracked_dist_ly[0, idx]), 4),
                "dist_ly_mid": round(float(tracked_dist_ly[mid_idx, idx]), 4),
                "dist_ly_end": round(float(tracked_dist_ly[-1, idx]), 4),
            }
        summary["tracked_stars"] = star_summary
        summary["energy_drift_max"] = float(gal_sim["max_energy_drift"])
        summary["angmom_drift_max"] = float(gal_sim["max_lz_drift"])
        summary["scale_map_applied"] = mapped["metadata"]
        summary["frame_manifest_path"] = str(manifest_path)
        summary["bg_stars_count"] = int(len(bg_scene_xyz))
        summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    if spec.subjects.planets and spec.template != "helical_system":
        jpl = JPLEphemeris(resolved_data / "de421.bsp")
        try:
            body_names = ["Sun"] + [b for b in spec.subjects.planets if b.strip().lower() != "sun"]
            pos0_list_au = []
            vel0_list_au_yr = []
            masses = []
            for body in body_names:
                p_au, v_au_yr = jpl.state_ssb(body, jd=spec.subjects.epoch_jd)
                pos0_list_au.append(p_au)
                vel0_list_au_yr.append(v_au_yr)
                canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.strip().lower())
                masses.append(PLANET_MASSES_MSUN[canonical])
        finally:
            jpl.close()

        pos0_au = np.stack(pos0_list_au, axis=0)
        vel0_au_yr = np.stack(vel0_list_au_yr, axis=0)
        masses_arr = np.asarray(masses, dtype=np.float64)

        nbody_sim = integrate_nbody_at_times(
            pos0_au,
            vel0_au_yr,
            masses_arr,
            t_yr - t_yr[0],
            max_dt_yr=1.0 / 365.25,
            method="yoshida4",
        )
        pos_au = nbody_sim["pos"]
        sun_au = pos_au[:, 0:1, :]
        helio_au = pos_au - sun_au
        planet_dist_au = np.linalg.norm(helio_au, axis=-1)

        if scheme in ("solar_system_log_v1", "linear_v1", "gravity_sheet_v1"):
            mapped_p = apply_scale_map(scheme, pos_au=helio_au, pos=helio_au, **scale_params)
            planet_scene_xyz = mapped_p["scene_xyz"]
            summary["planet_scale_map_applied"] = mapped_p["metadata"]
        else:
            planet_scene_xyz = helio_au

        helio_vel = nbody_sim["vel"] - nbody_sim["vel"][:, 0:1, :]
        npz_payload.update(
            {
                "planet_names": np.asarray(body_names),
                "planet_helio_au": helio_au,
                "planet_helio_vel_au_yr": helio_vel,
                "planet_dist_au": planet_dist_au,
                "planet_scene_xyz": planet_scene_xyz,
                "planet_energy_drift_max": np.asarray(
                    nbody_sim["max_energy_drift"], dtype=np.float64
                ),
                "planet_angmom_drift_max": np.asarray(
                    nbody_sim["max_angmom_drift"], dtype=np.float64
                ),
            }
        )
        if "energy_drift_max" not in npz_payload:
            npz_payload["energy_drift_max"] = npz_payload["planet_energy_drift_max"]
            npz_payload["angmom_drift_max"] = npz_payload["planet_angmom_drift_max"]
            summary["energy_drift_max"] = float(nbody_sim["max_energy_drift"])
            summary["angmom_drift_max"] = float(nbody_sim["max_angmom_drift"])
        summary["planets"] = body_names
        summary["credits"].append("Ephemerides: NASA JPL.")

    if spec.template == "helical_system":
        bake_helical(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "nearest_neighbor":
        bake_nearest_neighbor(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "black_hole_swap":
        bake_black_hole_swap(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "barycenter":
        bake_barycenter(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "moon_path":
        bake_moon_path(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "retrograde":
        bake_retrograde(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "precession":
        bake_precession(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "hypervelocity":
        bake_hypervelocity(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "kepler_orbit":
        bake_kepler_orbit(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "seasons":
        bake_seasons(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "venus_days":
        bake_venus_days(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "uranus_daylight":
        bake_uranus_daylight(spec, out_path, resolved_data, time_curve, npz_payload, summary)
    if spec.template == "kamo_oalewa":
        bake_kamo_oalewa(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "hd20782b":
        bake_hd20782b(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "mars_flyby":
        bake_mars_flyby(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "apophis_flyby":
        bake_apophis_flyby(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "clipper_detour":
        bake_clipper_detour(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "yr4_moon_flyby":
        bake_yr4_moon_flyby(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "saturn_moons":
        bake_saturn_moons(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "uranus_moons":
        bake_uranus_moons(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "betelgeuse_companion":
        bake_betelgeuse_companion(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "great_red_spot":
        bake_great_red_spot(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "io_eruptions":
        bake_io_eruptions(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "enceladus_phosphate":
        bake_enceladus_phosphate(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "ligeia_mare":
        bake_ligeia_mare(spec, out_path, resolved_data, time_curve, npz_payload, summary)


    if spec.template == "jupiter_moon_cloud":
        bake_jupiter_moon_cloud(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "stellar_kinematics":
        bake_stellar_kinematics(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "white_dwarf_transit":
        bake_white_dwarf_transit(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "size_weight_wells":
        bake_size_weight(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "well_comparison":
        bake_well_comparison(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "belt_rollup":
        bake_belt_rollup(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "phobos_decay":
        bake_phobos_decay(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "pluto_charon":
        bake_pluto_charon(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "hill_spheres":
        bake_hill_spheres(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "horizon_crossing":
        bake_horizon_crossing(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "eighty_jupiters":
        bake_eighty_jupiters(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "rogue_well":
        bake_rogue_well(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "hyperbolic_visitors":
        bake_hyperbolic_visitors(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template == "light_day":
        bake_light_day(spec, out_path, resolved_data, time_curve, npz_payload, summary)
    elif spec.template == "light_ladder":
        bake_light_ladder(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    if spec.template in ("gravity_grid", "gravity_sheet"):
        bake_gravity_sheet(spec, out_path, resolved_data, time_curve, npz_payload, summary)

    npz_path = out_path / "truth_frames.npz"
    np.savez_compressed(npz_path, **npz_payload)
    npz_sha256 = _sha256_file(npz_path)
    summary["truth_frames_sha256"] = npz_sha256
    summary["truth_frames_bytes"] = npz_path.stat().st_size

    summary_path = out_path / "truth_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    from sim_core.scene_package import build_scene_package, write_scene_package

    pkg = build_scene_package(spec, out_path, npz_payload, summary, data_dir=resolved_data)
    write_scene_package(pkg, out_path / "scene_package.json")
    return summary


def main() -> int:
    import time as _time

    parser = argparse.ArgumentParser(description="Bake Pass 1 physics truth for a film spec.")
    parser.add_argument("spec", type=Path, help="Path to spec.yaml")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for truth files")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory")
    args = parser.parse_args()
    started = _time.perf_counter()
    summary = bake_film(args.spec, args.out, data_dir=args.data_dir)
    wall = _time.perf_counter() - started
    frames = summary.get("num_frames", "?")
    print(f"BAKE slug={summary.get('slug', '?')} frames={frames} wall_sec={wall:.2f}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
