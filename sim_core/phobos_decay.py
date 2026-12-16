"""The Moon That Is Falling In bake: Phobos spiralling into Mars.

Truth method: a tidal-decay computation from published values
declared in the film spec:

- Mars: radius 3,389.5 km, mass 6.4171 x 10^23 kg, mean density
  3,933 kg/m^3, rotation period 24.6229 hours (NASA Mars fact
  sheet; JPL).
- Phobos: mean radius 11.27 km, mass 1.0659 x 10^16 kg, mean
  density 1,876 kg/m^3 (JPL small-body and NASA values).
- Phobos's orbit today: radius 9,376 km from Mars's centre, and a
  measured inward drift of 1.8 metres per century.

Phobos circles Mars in about 7.66 hours, faster than Mars turns
(24.62 hours), so it sits inside the synchronous orbit (20,428 km,
computed here from Mars's mass and rotation) and the tide it raises
on Mars drags it inward. The bake carries the orbit with the
standard tidal decay model, da/dt = -v0 (a/a0)^(-11/2), calibrated
on the measured present drift; the model steepens as the orbit
shrinks, so the period shortens from 7.66 hours today to 3.41
hours at the Roche limit. The drawn Roche limit is the rigid-body
limit computed from the two published densities, 5,466 km from
Mars's centre. Under the model the crossing falls 77.7 million
years from now, outside the 30 to 50 million years of the published
estimates, which treat Phobos as a weak rubble pile that comes
apart earlier and farther out; SCRIPT.md records both numbers.

Two display mappings are declared, not hidden. First, at the
film's clock (one second for about 3.24 million years) Phobos's
true circling is far too fast to draw, so Phobos is drawn circling
at a slowed display rate whose speed-up keeps the true period
ratio: the drawn period shrinks in the same proportion as the true
period, from 2.4 seconds of film per turn today to about 1.07 at
the Roche limit. The drawn orbit radius at every frame is the
model's true radius at that frame's year. Second, the breakup is a
staged drawing of the published outcome, not an integration: at
the crossing, Phobos shrinks away over two seconds while a seeded
field of pieces spreads from its place around the orbit circle
into a ring, the way the belt film staged its gather.
"""

from __future__ import annotations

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
from sim_core.phobos_decay_math import (
    crossing_time_yr,
    drift_kms_per_yr,
    mu_km3_s2,
    orbital_speed_kms,
    period_sec,
    radius_at_time_km,
    roche_limit_km,
    smoothstep,
    synchronous_orbit_km,
    window_u,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} MILLION YEARS"
PHASE0_RAD = 2.2
DENSE_SUBSTEPS = 8


def phobos_decay_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared Phobos values."""
    cfg = spec.subjects.phobos_decay
    if cfg is None:
        raise ValueError("phobos_decay template requires subjects.phobos_decay")
    mu = mu_km3_s2(float(cfg.mars_mass_kg))
    a0 = float(cfg.orbit_radius_km)
    v0 = drift_kms_per_yr(float(cfg.drift_m_per_century))
    roche_rigid = roche_limit_km(
        float(cfg.mars_radius_km),
        float(cfg.mars_density_kg_m3),
        float(cfg.phobos_density_kg_m3),
        1.26,
    )
    roche_fluid = roche_limit_km(
        float(cfg.mars_radius_km),
        float(cfg.mars_density_kg_m3),
        float(cfg.phobos_density_kg_m3),
        2.44,
    )
    t_cross = crossing_time_yr(a0, v0, roche_rigid)
    period_now = period_sec(a0, mu)
    period_roche = period_sec(roche_rigid, mu)
    sync_km = synchronous_orbit_km(mu, float(cfg.mars_rotation_period_hr) * 3600.0)
    k = float(cfg.display_units_per_km)
    true_phobos_units = float(cfg.phobos_radius_km) * k
    return {
        "mu_km3_s2": mu,
        "a0_km": a0,
        "v0_km_yr": v0,
        "roche_rigid_km": roche_rigid,
        "roche_fluid_km": roche_fluid,
        "roche_alt_km": roche_rigid - float(cfg.mars_radius_km),
        "crossing_time_yr": t_cross,
        "crossing_myr": t_cross / 1.0e6,
        "period_now_sec": period_now,
        "period_now_hr": period_now / 3600.0,
        "period_roche_sec": period_roche,
        "period_roche_hr": period_roche / 3600.0,
        "speed_now_kms": orbital_speed_kms(a0, mu),
        "speed_roche_kms": orbital_speed_kms(roche_rigid, mu),
        "altitude_now_km": a0 - float(cfg.mars_radius_km),
        "sync_orbit_km": sync_km,
        "mars_radius_units": float(cfg.mars_radius_km) * k,
        "roche_radius_units": roche_rigid * k,
        "orbit_radius_units": a0 * k,
        "phobos_enlargement": float(cfg.phobos_radius_units) / true_phobos_units,
    }


def bake_phobos_decay(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a phobos_decay film."""
    cfg = spec.subjects.phobos_decay
    if cfg is None:
        raise ValueError("phobos_decay template requires subjects.phobos_decay")
    table = phobos_decay_table(spec)
    mu = table["mu_km3_s2"]
    a0 = table["a0_km"]
    v0 = table["v0_km_yr"]
    roche = table["roche_rigid_km"]
    t_cross = table["crossing_time_yr"]
    k = float(cfg.display_units_per_km)

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)
    fps = float(spec.fps)

    # The model's radius at each frame's year, held at the Roche
    # radius after the crossing (the pieces orbit there).
    a_frame = np.maximum(radius_at_time_km(t_yr, a0, v0), roche)
    period_frame_hr = np.array(
        [period_sec(a, mu) / 3600.0 for a in a_frame], dtype=np.float64
    )
    speed_frame = np.array(
        [orbital_speed_kms(a, mu) for a in a_frame], dtype=np.float64
    )
    crossing_hits = np.nonzero(t_yr >= t_cross)[0]
    crossing_frame = int(crossing_hits[0]) if len(crossing_hits) else n_frames - 1
    crossing_t_sec = float(t_sec[crossing_frame])

    # Drawn phase: Phobos circles at a slowed display rate whose
    # speed-up keeps the true period ratio. Orbits per film second
    # at each frame, integrated on the frame grid.
    drawn_rate = (1.0 / float(cfg.drawn_period_start_sec)) * (
        table["period_now_sec"] / (period_frame_hr * 3600.0)
    )
    phase = np.empty(n_frames, dtype=np.float64)
    phase[0] = PHASE0_RAD
    for f in range(1, n_frames):
        dt = float(t_sec[f] - t_sec[f - 1])
        phase[f] = phase[f - 1] + 2.0 * np.pi * 0.5 * (
            drawn_rate[f - 1] + drawn_rate[f]
        ) * dt
    a_units = a_frame * k
    phobos_xyz = np.stack(
        [a_units * np.cos(phase), a_units * np.sin(phase), np.zeros(n_frames)],
        axis=1,
    )

    # Phobos holds together until the crossing, then breaks up over
    # the declared shrink window.
    b0 = float(cfg.breakup_start_sec)
    phobos_scale = 1.0 - window_u(t_sec, b0, b0 + 2.0)

    # The spiral the drawn path traces: the frame path densified
    # eightfold up to the crossing, interpolated from the frame
    # values so the ribbon follows the bake exactly.
    n_dense = crossing_frame * DENSE_SUBSTEPS + 1
    t_dense = np.arange(n_dense, dtype=np.float64) * (1.0 / fps / DENSE_SUBSTEPS)
    a_dense = np.interp(t_dense, t_sec, a_units)
    phase_dense = np.interp(t_dense, t_sec, phase)
    spiral_xyz = np.stack(
        [
            a_dense * np.cos(phase_dense),
            a_dense * np.sin(phase_dense),
            np.zeros(n_dense),
        ],
        axis=1,
    )

    # The Roche ring: a closed circle at the drawn Roche radius.
    ring_ang = np.linspace(0.0, 2.0 * np.pi, 257)
    roche_units = table["roche_radius_units"]
    roche_ring_xyz = np.stack(
        [
            roche_units * np.cos(ring_ang),
            roche_units * np.sin(ring_ang),
            np.zeros(257),
        ],
        axis=1,
    )

    # The pieces: a seeded field that starts clustered at Phobos's
    # place at the crossing and spreads around the circle into a
    # ring. Each piece has its own lag inside the spread window.
    breakup_angle = float(phase[crossing_frame])
    rng = np.random.default_rng(int(cfg.fragment_seed))
    n_frag = int(cfg.fragment_count)
    frag_offset = -np.pi + 2.0 * np.pi * (np.arange(n_frag) + 0.5) / n_frag
    frag_offset = frag_offset + rng.uniform(-0.02, 0.02, n_frag)
    frag_radius_units = roche_units * (1.0 + rng.uniform(-0.025, 0.025, n_frag))
    frag_size_units = rng.uniform(0.02, 0.055, n_frag)
    frag_shape = rng.uniform(0.65, 1.35, (n_frag, 3))
    frag_z_units = rng.uniform(-0.04, 0.04, n_frag)
    frag_delay = rng.uniform(0.0, 1.0, n_frag)
    frag_u = np.zeros((n_frag, n_frames), dtype=np.float64)
    frag_scale = np.zeros((n_frag, n_frames), dtype=np.float64)
    for j in range(n_frag):
        w0 = b0 + 2.0 * float(frag_delay[j])
        w1 = float(cfg.breakup_end_sec) - 1.0 * (1.0 - float(frag_delay[j]))
        u = window_u(t_sec, w0, w1)
        frag_u[j] = u
        frag_scale[j] = smoothstep(u / 0.3)

    npz_payload.update(
        {
            "mars_radius_km": np.asarray(float(cfg.mars_radius_km), dtype=np.float64),
            "mars_mass_kg": np.asarray(float(cfg.mars_mass_kg), dtype=np.float64),
            "mars_density_kg_m3": np.asarray(
                float(cfg.mars_density_kg_m3), dtype=np.float64
            ),
            "phobos_radius_km": np.asarray(float(cfg.phobos_radius_km), dtype=np.float64),
            "phobos_mass_kg": np.asarray(float(cfg.phobos_mass_kg), dtype=np.float64),
            "phobos_density_kg_m3": np.asarray(
                float(cfg.phobos_density_kg_m3), dtype=np.float64
            ),
            "orbit_radius_start_km": np.asarray(a0, dtype=np.float64),
            "drift_m_per_century": np.asarray(
                float(cfg.drift_m_per_century), dtype=np.float64
            ),
            "drift_km_yr": np.asarray(v0, dtype=np.float64),
            "mu_km3_s2": np.asarray(mu, dtype=np.float64),
            "roche_rigid_km": np.asarray(roche, dtype=np.float64),
            "roche_fluid_km": np.asarray(table["roche_fluid_km"], dtype=np.float64),
            "roche_alt_km": np.asarray(table["roche_alt_km"], dtype=np.float64),
            "crossing_time_yr": np.asarray(t_cross, dtype=np.float64),
            "crossing_myr": np.asarray(table["crossing_myr"], dtype=np.float64),
            "crossing_frame": np.asarray(crossing_frame, dtype=np.int64),
            "crossing_t_sec": np.asarray(crossing_t_sec, dtype=np.float64),
            "period_now_hr": np.asarray(table["period_now_hr"], dtype=np.float64),
            "period_roche_hr": np.asarray(table["period_roche_hr"], dtype=np.float64),
            "speed_now_kms": np.asarray(table["speed_now_kms"], dtype=np.float64),
            "speed_roche_kms": np.asarray(table["speed_roche_kms"], dtype=np.float64),
            "altitude_now_km": np.asarray(table["altitude_now_km"], dtype=np.float64),
            "sync_orbit_km": np.asarray(table["sync_orbit_km"], dtype=np.float64),
            "orbit_radius_km_frame": a_frame,
            "period_hr_frame": period_frame_hr,
            "speed_kms_frame": speed_frame,
            "phobos_scene_xyz": phobos_xyz,
            "phobos_scale_frame": phobos_scale,
            "phase_frame": phase,
            "spiral_scene_xyz": spiral_xyz,
            "roche_ring_scene_xyz": roche_ring_xyz,
            "mars_radius_units": np.asarray(table["mars_radius_units"], dtype=np.float64),
            "phobos_radius_units": np.asarray(
                float(cfg.phobos_radius_units), dtype=np.float64
            ),
            "roche_radius_units": np.asarray(roche_units, dtype=np.float64),
            "display_units_per_km": np.asarray(k, dtype=np.float64),
            "phobos_enlargement": np.asarray(
                table["phobos_enlargement"], dtype=np.float64
            ),
            "fragment_offset_rad": frag_offset,
            "fragment_radius_units": frag_radius_units,
            "fragment_size_units": frag_size_units,
            "fragment_shape": frag_shape,
            "fragment_z_units": frag_z_units,
            "fragment_u_frame": frag_u.astype(np.float32),
            "fragment_scale_frame": frag_scale.astype(np.float32),
            "breakup_angle_rad": np.asarray(breakup_angle, dtype=np.float64),
        }
    )
    summary["phobos_decay"] = {
        "mu_km3_s2": round(mu, 2),
        "orbit_radius_start_km": a0,
        "altitude_now_km": round(table["altitude_now_km"], 1),
        "period_now_hr": round(table["period_now_hr"], 4),
        "speed_now_kms": round(table["speed_now_kms"], 3),
        "drift_m_per_century": float(cfg.drift_m_per_century),
        "sync_orbit_km": round(table["sync_orbit_km"], 1),
        "roche_rigid_km": round(roche, 1),
        "roche_fluid_km": round(table["roche_fluid_km"], 1),
        "roche_alt_km": round(table["roche_alt_km"], 1),
        "crossing_time_yr": round(t_cross, 1),
        "crossing_myr": round(table["crossing_myr"], 2),
        "crossing_frame": crossing_frame,
        "period_roche_hr": round(table["period_roche_hr"], 4),
        "speed_roche_kms": round(table["speed_roche_kms"], 3),
        "mars_radius_units": round(table["mars_radius_units"], 4),
        "roche_radius_units": round(roche_units, 4),
        "orbit_radius_units": round(table["orbit_radius_units"], 4),
        "phobos_enlargement": round(table["phobos_enlargement"], 2),
        "span_yr": round(float(t_yr[-1] - t_yr[0]), 1),
    }
    if cfg.values_source:
        summary["credits"].append(f"Phobos values: {cfg.values_source}.")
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

    # Frame manifest: the camera stays on Mars at the origin.
    mars_scene = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map: dict[str, np.ndarray] = {"mars": mars_scene, "phobos": phobos_xyz}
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
        sun_scene_xyz=mars_scene,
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
        frame_meta["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]) / 1.0e6)
        frame_meta["rate_label"] = (
            f"1 SEC = {float(time_curve['rate_yr_per_sec'][idx]) / 1.0e6:.2f} "
            "MILLION YEARS"
        )
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
