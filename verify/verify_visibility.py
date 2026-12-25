"""Gate B0 pre-Blender NumPy visibility, hero pixel-size, and sight-line occlusion verifier."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.camera_rigs import (
    ContinuousOrbitRig,
    compute_fov_xy,
    project_points_numpy,
    resolve_effective_lens_mm,
)
from sim_core.gravity_sheet import evaluate_sheet_height_and_normals, well_eps, well_weight
from sim_core.shot_design import (
    ANGULAR_CAP_DEG_S,
    CARD_DEX_CAP,
    CRUISE_DEX_CAP,
    FOREGROUND_REQUIRED_PRESETS,
    SHOT_PRESETS,
    apparent_scale,
    check_shot_keyframes,
    group_screen_extents,
    group_span_framing,
    shot_metrics,
)
from sim_core.spec_schema import load_spec

# Generic floors for schema >= 3 raw-keyframe films (no shot block).
# Raw keyframes used to get no gate floors at all, so a 1.2x drift at
# any elevation passed B0. The floors are deliberately generic (the
# weakest named-shot discipline): a real zoom, no top-down elevation,
# and the same dex/angular caps named shots obey. The only exemption
# is an explicit camera.raw_keyframe_waiver_reason, counted in metrics.
RAW_KEYFRAME_ZOOM_FLOOR = 2.0
RAW_KEYFRAME_ELEV_MAX_DEG = 60.0
RAW_KEYFRAME_DEX_CAP = CRUISE_DEX_CAP
RAW_KEYFRAME_ANGULAR_CAP_DEG_S = ANGULAR_CAP_DEG_S
# A zoom ladder crosses eight powers of ten, so it may move faster.
ZOOM_LADDER_DEX_CAP = 1.3
# format_trial.near_still: the camera only drifts.
NEAR_STILL_ZOOM_MAX = 1.35
NEAR_STILL_ANGULAR_CAP_DEG_S = 2.0


@dataclass
class GateB0Result:
    """Structured output of Gate B0 pre-render visibility verification."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _camera_basis_from_look(
    cam_pos: np.ndarray,
    cam_target: np.ndarray,
    cam_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = np.asarray(cam_target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fn = max(float(np.linalg.norm(fwd)), 1e-12)
    fwd /= fn
    z_back = -fwd
    up_ref = np.asarray(cam_up, dtype=np.float64) if cam_up is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up_ref / max(float(np.linalg.norm(up_ref)), 1e-12), fwd))) > 0.995:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_right = np.cross(fwd, up_ref)
    xn = float(np.linalg.norm(x_right))
    if xn < 1e-9:
        x_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_right /= xn
    y_up = np.cross(z_back, x_right)
    y_up /= max(float(np.linalg.norm(y_up)), 1e-12)
    return x_right, y_up, z_back


def _v2_actors_list(spec: Any, scene_package: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if scene_package and isinstance(scene_package.get("actors"), list):
        return list(scene_package["actors"])
    out: list[dict[str, Any]] = []
    for actor in getattr(spec, "actors", []) or []:
        if isinstance(actor, dict):
            out.append(actor)
        elif hasattr(actor, "model_dump"):
            out.append(actor.model_dump())
    return out


def _extract_hero_targets(
    spec: Any,
    truth: Any,
    summary: dict[str, Any],
    scene_package: dict[str, Any] | None = None,
    cam_distances: list[float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float], dict[str, tuple[list[str], str]], dict[str, np.ndarray]]:
    """Return (positions_by_name, radii_by_name, min_px_override_by_name, aliases, presence).

    aliases maps a camera target that is not itself a body ("row centre",
    "barycenter", "pair", ...) to (member body keys, mode): mode "group"
    runs the full per-member checks; mode "row" runs only the horizontal
    viewport-extent check across all members (full ladder-row clearance).
    presence optionally maps a body key to a per-frame bool array: the body
    is featured only on frames where it is actually presented (the template's
    own inclusion conditions, e.g. belt members fading in, era pole stars).
    """
    positions: dict[str, np.ndarray] = {}
    radii: dict[str, float] = {}
    min_px_override: dict[str, float] = {}
    aliases: dict[str, tuple[list[str], str]] = {}
    presence: dict[str, np.ndarray] = {}

    if "seated_names" in truth.files and "seated_xyz" in truth.files:
        names = [str(n) for n in truth["seated_names"]]
        xyz = truth["seated_xyz"].astype(np.float64)
        layout = summary.get("sheet_layout", {})
        s_radii = layout.get("sphere_radii", {})
        # Stage 6 scale-ladder exemption (Fix 14): bodies declared as rungs of
        # the spec's scale ladder are drawn at true relative scale, so their
        # smallness on screen is the film's point. They are exempt from the
        # 6 px hero floor and held to a 1 px presence floor instead. The
        # exemption is scoped to scale-ladder bakes (summary carries
        # ladder_scale), not to every seated sheet film.
        ladder_names = {
            str(r.name).lower()
            for r in getattr(spec.subjects, "ladder", []) or []
            if getattr(r, "name", None)
        } if "ladder_scale" in layout else set()
        seated_keys: list[str] = []
        for idx, name in enumerate(names):
            key = name.lower()
            positions[key] = xyz[:, idx, :]
            radii[key] = float(s_radii.get(name, 0.2))
            seated_keys.append(key)
            if key in ladder_names:
                min_px_override[key] = 1.0
        if seated_keys:
            aliases["row centre"] = (seated_keys, "row")
            aliases["row center"] = (seated_keys, "row")
            aliases["row"] = (seated_keys, "row")

    body_xyz_key = None
    if "body_names" in truth.files and "body_xyz" in truth.files:
        body_xyz_key = "body_xyz"
    elif "body_names" in truth.files and "body_centre_xyz" in truth.files:
        body_xyz_key = "body_centre_xyz"
    if body_xyz_key is not None:
        names = [str(n) for n in truth["body_names"]]
        xyz = truth[body_xyz_key].astype(np.float64)
        b_rad = truth["body_radius_units"].astype(np.float64) if "body_radius_units" in truth.files else np.full(len(names), 0.35)
        n_frames_hint = len(truth["t_sec"]) if "t_sec" in truth.files else None
        body_keys: list[str] = []
        for idx, name in enumerate(names):
            if xyz.ndim == 2 and xyz.shape[1] == 3:
                pos_arr = xyz
            elif (
                xyz.ndim == 3
                and n_frames_hint is not None
                and xyz.shape[0] == len(names)
                and xyz.shape[1] == n_frames_hint
            ):
                # Body-major (n_bodies, n_frames, 3): body_centre_xyz
                # as written by size_weight, eighty_jupiters and
                # well_comparison. The old code read it frame-major
                # (xyz[:, idx, :]), which returned the wrong body's
                # position at the wrong frame whenever a camera
                # keyframe targeted a single body (Sirius B film:
                # B0 checked Sirius B's seat for Sirius A and
                # failed the frame as clipped).
                pos_arr = xyz[idx, :, :]
            else:
                # Frame-major (n_frames, n_bodies, 3): body_xyz
                # as written by kamo_oalewa.
                pos_arr = xyz[:, idx, :]
            positions[name.lower()] = pos_arr
            radii[name.lower()] = float(b_rad[idx])
            body_keys.append(name.lower())
        if body_keys:
            aliases.setdefault("pair", (body_keys, "group"))
            if getattr(spec, "template", "") == "size_weight_wells":
                # The size_weight row is a line of hero bodies, each checked
                # in full (not a scale ladder's wide-shot row).
                aliases["row"] = (body_keys, "group")
                aliases["row_low"] = (body_keys, "group")
            if getattr(spec, "template", "") == "well_comparison":
                # The well_comparison row is a line of hero bodies, each
                # checked in full (the size_weight pattern).
                aliases["row"] = (body_keys, "group")
                aliases["row_low"] = (body_keys, "group")

    # rogue_well specific arrays
    if getattr(spec, "template", "") == "rogue_well" and "planet_name" in truth.files:
        b_rad = truth["body_radius_units"].astype(np.float64) if "body_radius_units" in truth.files else np.array([0.675, 0.447])
        s_rad = float(b_rad[0])
        p_rad = float(b_rad[1])
        if "planet_bound_seat_xyz" in truth.files:
            positions["planet_bound"] = truth["planet_bound_seat_xyz"].astype(np.float64)
            radii["planet_bound"] = p_rad
        if "planet_rogue_seat_xyz" in truth.files:
            positions["planet_rogue"] = truth["planet_rogue_seat_xyz"].astype(np.float64)
            radii["planet_rogue"] = p_rad
        if "sun_seat_xyz" in truth.files:
            positions["sun"] = truth["sun_seat_xyz"].astype(np.float64)
            radii["sun"] = s_rad

    if "planet_names" in truth.files and "planet_scene_xyz" in truth.files and not positions:
        names = [str(n) for n in truth["planet_names"]]
        xyz = truth["planet_scene_xyz"].astype(np.float64)
        for idx, name in enumerate(names):
            positions[name.lower()] = xyz[:, idx, :]
            radii[name.lower()] = 0.25

    if "sun" not in positions:
        # Composable star_field_6d bakes write <actor>_sun_scene_xyz
        # (same-stars re-cut: hero 'sun' failed to resolve while the
        # bake had registered the Sun anchor under the prefixed key).
        # Deterministic: exact key wins; else only actor_* keys
        # (daily_/dense_ are cadence/origin arrays, not the drawn
        # Sun), last one to match anchor_map overwrite semantics.
        sun_key = "sun_scene_xyz" if "sun_scene_xyz" in truth.files else next(
            (k for k in reversed(list(truth.files))
             if k.startswith("actor_")
             and k.endswith("_sun_scene_xyz")), None)
        if sun_key is not None:
            positions["sun"] = truth[sun_key].astype(np.float64)
            radii["sun"] = float(truth["sun_radius_units"]) if "sun_radius_units" in truth.files else 0.6

    # --- Fix 14 coverage: array conventions of the remaining Brief 45 bakes ---
    n_frames_hint = None
    if "t_sec" in truth.files:
        n_frames_hint = len(truth["t_sec"])

    def _zeros() -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    # Galactic bake (bake.py): tracked stars
    if "tracked_names" in truth.files and "tracked_scene_xyz" in truth.files:
        names = [str(n) for n in truth["tracked_names"]]
        xyz = truth["tracked_scene_xyz"].astype(np.float64)
        for idx, name in enumerate(names):
            if name.lower() not in positions:
                positions[name.lower()] = xyz[:, idx, :]
                radii[name.lower()] = 0.35

    # kepler_orbit: single orbiting body in star_scene_xyz, named by kepler_names
    if "kepler_names" in truth.files and "star_scene_xyz" in truth.files:
        k_names = [str(n) for n in truth["kepler_names"]]
        if len(k_names) == 1:
            key = k_names[0].lower()
            positions[key] = truth["star_scene_xyz"].astype(np.float64)
            radii[key] = float(truth["star_radius_units"]) if "star_radius_units" in truth.files else 0.24
            aliases.setdefault("focus", ([key], "group"))
            aliases.setdefault("center", ([key], "group"))
            # Sun-at-focus variant (Halley): the focus point carries
            # the drawn Sun disc, so "focus" resolves to the Sun at
            # focus_scene_xyz with its baked radius, not to the
            # comet. The comet disc (0.15 units at dist ~150) is
            # under the hero floor by design; the Sun at the focus
            # is the featured disc the camera holds.
            if (
                "sun_at_focus" in truth.files
                and float(np.asarray(truth["sun_at_focus"]).reshape(-1)[0]) > 0.5
                and "sun_radius_units" in truth.files
            ):
                if "focus_scene_xyz" in truth.files:
                    positions["sun"] = truth["focus_scene_xyz"].astype(np.float64)
                else:
                    positions["sun"] = np.zeros_like(positions[key])
                radii["sun"] = float(truth["sun_radius_units"])
                aliases["focus"] = (["sun"], "group")

    # pluto_charon: Pluto + Charon around their barycenter
    if "pluto_scene_xyz" in truth.files and "charon_scene_xyz" in truth.files:
        positions["pluto"] = truth["pluto_scene_xyz"].astype(np.float64)
        radii["pluto"] = float(truth["pluto_radius_units"]) if "pluto_radius_units" in truth.files else 0.35
        positions["charon"] = truth["charon_scene_xyz"].astype(np.float64)
        radii["charon"] = float(truth["charon_radius_units"]) if "charon_radius_units" in truth.files else 0.3
        aliases.setdefault("barycenter", (["pluto", "charon"], "group"))

    # barycenter film: the featured disc is the Sun around the barycenter point
    if getattr(spec, "template", "") == "barycenter" and "sun" in positions:
        aliases.setdefault("barycenter", (["sun"], "group"))

    # hill_spheres: Venus / Pluto centres (static) + Pluto's moons (static)
    if "venus_centre_units" in truth.files and "pluto_pos_units" in truth.files:
        positions["venus"] = truth["venus_centre_units"].astype(np.float64)
        radii["venus"] = float(truth["venus_display_radius_units"]) if "venus_display_radius_units" in truth.files else 0.35
        positions["pluto"] = truth["pluto_pos_units"].astype(np.float64)
        radii["pluto"] = float(truth["pluto_display_radius_units"]) if "pluto_display_radius_units" in truth.files else 0.35
        if "moon_names" in truth.files and "moon_pos_units" in truth.files:
            m_names = [str(n) for n in truth["moon_names"]]
            m_pos = truth["moon_pos_units"].astype(np.float64)
            m_rad = truth["moon_display_radius_units"].astype(np.float64) if "moon_display_radius_units" in truth.files else np.full(len(m_names), 0.1)
            for idx, name in enumerate(m_names):
                positions[name.lower()] = m_pos[idx]
                radii[name.lower()] = float(m_rad[idx]) if np.ndim(m_rad) > 0 else float(m_rad)

    # horizon_crossing: the two black holes (static centres, horizon radii)
    if "bh_names" in truth.files and "bh_centre_units" in truth.files:
        bh_names = [str(n) for n in truth["bh_names"]]
        bh_c = truth["bh_centre_units"].astype(np.float64)
        bh_r = truth["bh_rs_units"].astype(np.float64) if "bh_rs_units" in truth.files else np.full(len(bh_names), 0.55)
        for idx, name in enumerate(bh_names):
            positions[name.lower()] = bh_c[idx]
            radii[name.lower()] = float(bh_r[idx])
        aliases.setdefault("sgra", (["sagittarius a*"], "group"))
        aliases.setdefault("m87", (["m87*"], "group"))

    # belt_rollup: belt members + gathered ball + the Moon
    if "member_names" in truth.files and "member_centre_xyz" in truth.files:
        m_names = [str(n) for n in truth["member_names"]]
        m_xyz = truth["member_centre_xyz"].astype(np.float64)
        m_rad = truth["member_radius_units"].astype(np.float64) if "member_radius_units" in truth.files else np.full(len(m_names), 0.2)
        member_keys: list[str] = []
        # Presence follows the template's own inclusion conditions
        # (belt_rollup.py: members shown while scale > 0.1 and u < 0.55).
        m_scale = truth["member_scale_frame"].astype(np.float64) if "member_scale_frame" in truth.files else None
        m_u = truth["member_u_frame"].astype(np.float64) if "member_u_frame" in truth.files else None
        for idx, name in enumerate(m_names):
            positions[name.lower()] = m_xyz[:, idx, :]
            radii[name.lower()] = float(m_rad[idx])
            member_keys.append(name.lower())
            if m_scale is not None and m_u is not None:
                presence[name.lower()] = (m_scale[idx] > 0.1) & (m_u[idx] < 0.55)
        group_keys = list(member_keys)
        if "ball_centre_xyz" in truth.files:
            positions["the whole belt"] = truth["ball_centre_xyz"].astype(np.float64)
            radii["the whole belt"] = float(truth["ball_radius_units"]) if "ball_radius_units" in truth.files else 0.5
            group_keys.append("the whole belt")
            if "ball_radius_frame" in truth.files:
                presence["the whole belt"] = truth["ball_radius_frame"].astype(np.float64) > 0.3
        if "moon_centre_xyz" in truth.files:
            positions["the moon"] = truth["moon_centre_xyz"].astype(np.float64)
            radii["the moon"] = float(truth["moon_radius_units"]) if "moon_radius_units" in truth.files else 0.3
            group_keys.append("the moon")
            if "moon_u_frame" in truth.files:
                presence["the moon"] = truth["moon_u_frame"].astype(np.float64) > 0.05
        aliases.setdefault("field", (group_keys, "group"))
        aliases.setdefault("pair", (group_keys, "group"))

    # phobos_decay: Mars sits at the origin; Phobos spirals in
    if "mars_radius_units" in truth.files and "phobos_scene_xyz" in truth.files:
        positions["mars"] = _zeros()
        radii["mars"] = float(truth["mars_radius_units"])
        positions["phobos"] = truth["phobos_scene_xyz"].astype(np.float64)
        radii["phobos"] = float(truth["phobos_radius_units"]) if "phobos_radius_units" in truth.files else 0.1

    # precession: the featured heroes are the named pole stars; each is
    # featured during its own era window (era_start_frame / era_end_frame).
    # The moving pole point itself is a marker, not a sized hero disc.
    if "star_names" in truth.files and "star_scene_xyz" in truth.files and "pole_scene_xyz" in truth.files:
        s_names = [str(n) for n in truth["star_names"]]
        s_xyz = truth["star_scene_xyz"].astype(np.float64)
        star_keys: list[str] = []
        era_lo = truth["era_start_frame"].astype(np.int64) if "era_start_frame" in truth.files else None
        era_hi = truth["era_end_frame"].astype(np.int64) if "era_end_frame" in truth.files else None
        n_f = len(truth["pole_scene_xyz"])
        for idx, name in enumerate(s_names):
            if name.lower() not in positions:
                positions[name.lower()] = s_xyz[idx]
                radii[name.lower()] = 0.36
            star_keys.append(name.lower())
            if era_lo is not None and era_hi is not None:
                mask = np.zeros(n_f, dtype=bool)
                lo = max(0, int(era_lo[idx]))
                hi = min(n_f - 1, int(era_hi[idx]))
                if hi >= lo:
                    mask[lo : hi + 1] = True
                presence[name.lower()] = mask
        if star_keys:
            aliases.setdefault("pole", (star_keys, "group"))
            aliases.setdefault("circle", (star_keys, "group"))

    # hypervelocity: the kicked star is the sized hero (the galactic disc is
    # a backdrop many times wider than the frame, not a hero disc).
    if getattr(spec, "template", "") == "hypervelocity" and "star_scene_xyz" in truth.files:
        positions["star"] = truth["star_scene_xyz"].astype(np.float64)
        radii["star"] = 0.42

    # hyperbolic_visitors: the Sun sits at the origin
    if getattr(spec, "template", "") == "hyperbolic_visitors" and "sun" not in positions:
        positions["sun"] = _zeros()
        radii["sun"] = 0.5

    # white_dwarf_transit / venus_days: the star (planet added when not
    # already present). Skipped when star_radius_units is per-star
    # (stellar_kinematics writes one radius per star; its own branch
    # below handles those).
    if (
        "star_scene_xyz" in truth.files
        and "star_radius_units" in truth.files
        and "star" not in positions
        and np.asarray(truth["star_radius_units"]).ndim == 0
    ):
        positions["star"] = truth["star_scene_xyz"].astype(np.float64)
        radii["star"] = float(truth["star_radius_units"])
    if "planet_scene_xyz" in truth.files and "planet_radius_units" in truth.files and "planet" not in positions:
        positions["planet"] = truth["planet_scene_xyz"].astype(np.float64)
        radii["planet"] = float(truth["planet_radius_units"])

    # retrograde: Earth + Mars around the Sun at the origin
    if getattr(spec, "template", "") == "retrograde":
        if "earth_scene_xyz" in truth.files:
            positions["earth"] = truth["earth_scene_xyz"].astype(np.float64)
            radii["earth"] = 0.30
        if "mars_scene_xyz" in truth.files:
            positions["mars"] = truth["mars_scene_xyz"].astype(np.float64)
            radii["mars"] = 0.24
        if "sun" not in positions:
            positions["sun"] = _zeros()
            radii["sun"] = 0.7
        aliases.setdefault("loop", (["earth", "mars"], "group"))

    # jupiter_moon_cloud: Jupiter at the origin plus the eight regular
    # moons as sized hero discs, each featured only while the camera
    # is close enough to read it (presence masks from the bake).
    if getattr(spec, "template", "") == "jupiter_moon_cloud" and "moon_names" in truth.files and "moon_scene_xyz" in truth.files:
        positions["jupiter"] = _zeros()
        radii["jupiter"] = float(truth["jupiter_radius_units"])
        if "jupiter_presence_frame" in truth.files:
            presence["jupiter"] = truth["jupiter_presence_frame"].astype(bool)
        jm_names = [str(n) for n in truth["moon_names"]]
        jm_xyz = truth["moon_scene_xyz"].astype(np.float64)
        jm_rad = truth["moon_radius_units"].astype(np.float64)
        jm_groups = [str(g) for g in truth["moon_groups"]]
        jm_presence = truth["moon_presence_frame"] if "moon_presence_frame" in truth.files else None
        reg_keys: list[str] = []
        for idx, name in enumerate(jm_names):
            if jm_groups[idx] != "regular":
                continue
            key = name.lower()
            positions[key] = jm_xyz[:, idx, :]
            radii[key] = float(jm_rad[idx])
            reg_keys.append(key)
            if jm_presence is not None:
                presence[key] = jm_presence[:, idx].astype(bool)
        if reg_keys:
            aliases.setdefault("moon_cloud", (["jupiter"] + reg_keys, "group"))

    # saturn_moons / uranus_moons: the parent planet at the origin plus the regular moons as
    # sized hero discs, each featured only while the camera is close
    # enough to read it (presence masks from the bake, which also
    # hide not-yet-revealed moons).
    if getattr(spec, "template", "") in ("saturn_moons", "uranus_moons") and "moon_names" in truth.files and "moon_scene_xyz" in truth.files:
        _parent_key = "uranus" if spec.template == "uranus_moons" else "saturn"
        positions[_parent_key] = _zeros()
        radii[_parent_key] = float(truth[f"{_parent_key}_radius_units"])
        if f"{_parent_key}_presence_frame" in truth.files:
            presence[_parent_key] = truth[f"{_parent_key}_presence_frame"].astype(bool)
        sm_names = [str(n) for n in truth["moon_names"]]
        sm_xyz = truth["moon_scene_xyz"].astype(np.float64)
        sm_rad = truth["moon_radius_units"].astype(np.float64)
        sm_groups = [str(g) for g in truth["moon_groups"]]
        sm_presence = truth["moon_presence_frame"] if "moon_presence_frame" in truth.files else None
        sm_reg_keys: list[str] = []
        for idx, name in enumerate(sm_names):
            if sm_groups[idx] != "regular":
                continue
            key = name.lower()
            positions[key] = sm_xyz[:, idx, :]
            radii[key] = float(sm_rad[idx])
            sm_reg_keys.append(key)
            if sm_presence is not None:
                presence[key] = sm_presence[:, idx].astype(bool)
        if sm_reg_keys:
            aliases.setdefault("moon_cloud", ([_parent_key] + sm_reg_keys, "group"))

    # stellar_kinematics: the Sun at the origin plus the five named
    # stars as sized hero discs, featured on every frame (presence
    # masks from the bake are all True; the camera holds the whole
    # neighbourhood in one wide shot).
    if getattr(spec, "template", "") == "stellar_kinematics" and "star_names" in truth.files and "star_scene_xyz" in truth.files:
        positions["sun"] = _zeros()
        radii["sun"] = float(truth["sun_radius_units"])
        if "sun_presence_frame" in truth.files:
            presence["sun"] = truth["sun_presence_frame"].astype(bool)
        sk_names = [str(n) for n in truth["star_names"]]
        sk_xyz = truth["star_scene_xyz"].astype(np.float64)
        sk_rad = truth["star_radius_units"].astype(np.float64)
        sk_presence = truth["star_presence_frame"] if "star_presence_frame" in truth.files else None
        sk_keys: list[str] = []
        for idx, name in enumerate(sk_names):
            key = name.lower()
            positions[key] = sk_xyz[:, idx, :]
            radii[key] = float(sk_rad[idx])
            sk_keys.append(key)
            if sk_presence is not None:
                presence[key] = sk_presence[:, idx].astype(bool)
        if sk_keys:
            aliases.setdefault("neighbourhood", (["sun"] + sk_keys, "group"))

    # Composable v2 scene_package / spec actors
    if int(getattr(spec, "schema_version", 1)) >= 2 or (scene_package and int(scene_package.get("schema_version", 1)) >= 2):
        for actor in _v2_actors_list(spec, scene_package):
            kind = actor.get("kind")
            if kind not in ("ephemeris_bodies", "kepler_bodies", "nbody_group", "star_field_6d", "trajectory_bodies", "scale_journey", "orbit_event_trigger", "kerr_black_hole"):
                continue
            aid = str(actor.get("id", ""))
            pos_key = actor.get("pos_key") or f"actor_{aid}_scene_xyz"
            names_key = actor.get("names_key") or f"actor_{aid}_names"
            if not pos_key or pos_key not in truth.files:
                continue
            xyz = truth[pos_key].astype(np.float64)
            if xyz.ndim == 2:
                xyz = xyz[:, None, :]
            if names_key and names_key in truth.files:
                names = [str(n) for n in truth[names_key]]
            elif actor.get("names"):
                names = [str(n) for n in actor["names"]]
            elif actor.get("tracked_stars"):
                names = [str(n) for n in actor["tracked_stars"]]
            elif actor.get("bodies"):
                names = [str(b["name"]) if isinstance(b, dict) else str(b) for b in actor["bodies"]]
            else:
                names = [f"body_{i}" for i in range(xyz.shape[1])]
            radii_map = actor.get("radii_units", {})
            # Scale-journey rungs draw at the baked log-compressed
            # radii in the actor record (1.5..11 units), not the
            # 0.22 default, and each rung is visible only in its
            # runner window: middle rungs for two segments, last
            # rung from u 0.58, ghost rungs (first, home, Sgr A*)
            # from their beat to the end, hidden before it and
            # while the camera sits inside their shell. The
            # intervals come from the runner's own helper, so B0
            # measures the disc actually drawn, when it is drawn,
            # and never credits a ghost rung that encloses the
            # opening subject.
            rung_radii = actor.get("radii") if kind == "scale_journey" else None
            is_home = actor.get("is_home") or []
            rung_intervals: list[list[tuple[int, int]]] = []
            if kind == "scale_journey" and n_frames_hint:
                from blender_kit.scene_runner import (
                    scale_journey_rung_intervals,
                )

                _look = (scene_package or {}).get("look") or {}
                _phase6_declared = any(
                    _look.get(k) or getattr(
                        getattr(spec, "look", None), k, None)
                    for k in (
                        "phase6_disc_strands",
                        "phase6_geodesic_orders",
                        "phase6_subring_orders_declared",
                        "phase6_lensing_halo"))
                _phase6_target = (
                    (actor.get("phase6_black_hole") or {})
                    .get("target_rung")
                    if _phase6_declared else None)
                _cards = []
                for _card in getattr(
                        getattr(spec, "hud", None), "cards", []) or []:
                    if isinstance(_card, dict):
                        _cards.append((
                            _card.get("header", ""),
                            float(_card.get("u_start") or 0.0)))
                    else:
                        _cards.append((
                            getattr(_card, "header", ""),
                            float(getattr(_card, "u_start", 0.0) or 0.0)))
                rung_intervals = scale_journey_rung_intervals(
                    list(names),
                    [float(rung_radii[i])
                     if rung_radii and i < len(rung_radii) else 0.22
                     for i in range(len(names))],
                    list(is_home),
                    str(actor.get("ladder", "galaxies")),
                    int(n_frames_hint),
                    cam_distances=cam_distances,
                    featured_cards=_cards,
                    phase6_target=_phase6_target,
                    staging=str(actor.get("staging", "concentric")))
            for idx, name in enumerate(names):
                if idx >= xyz.shape[1]:
                    break
                key = name.lower()
                if key not in positions:
                    positions[key] = xyz[:, idx, :]
                if rung_radii and idx < len(rung_radii):
                    radii[key] = float(rung_radii[idx])
                elif key not in radii:
                    r_val = radii_map.get(name, radii_map.get(key, 0.22))
                    radii[key] = float(r_val)
                if kind == "scale_journey" and n_frames_hint:
                    mask = np.zeros(n_frames_hint, dtype=bool)
                    if idx < len(rung_intervals):
                        for start_f, end_f in rung_intervals[idx]:
                            if end_f >= start_f:
                                mask[start_f : end_f + 1] = True
                    presence[key] = mask

    # Horizon landmark stage (Phase 6 P6.1): the drawn bodies are
    # the sky discs and the Sun engulfment shell at the stage
    # centre, each in its baked visibility window. The ephemeris
    # cast with the same names is hidden by the runner, so the
    # stage record overrides it here; measuring the heliocentric
    # Jupiter while the camera aims at the stage disc centre
    # failed every frame as clipped (planets-at-moon-distance-
    # horizon, Dec 16, 2026). Disc radius is the baked stage
    # radius, recomputed from the exact angular diameter and
    # disc distance for packages baked before the record carried
    # it. Presence is the runner window exactly: a disc is
    # checked on every frame it is drawn, and only those.
    _n_horizon = n_frames_hint or int(round(
        float(getattr(spec, "duration_sec", 0) or 0)
        * float(getattr(spec, "fps", 30) or 30))) or 1
    for actor in _v2_actors_list(spec, scene_package):
        if actor.get("kind") != "horizon_landmark":
            continue
        stage_keys: list[str] = []
        stage_rows: list[tuple[str, Any, float, Any, Any]] = []
        for disc in actor.get("discs") or []:
            radius = disc.get("disc_radius_units")
            if radius is None:
                radius = float(disc["disc_distance_units"]) * math.tan(
                    math.radians(
                        float(disc["angular_diameter_deg"])) / 2.0)
            stage_rows.append((
                str(disc["body"]), disc["centre"], float(radius),
                disc.get("start_frame"), disc.get("end_frame")))
        reveal = actor.get("sun_engulfment_reveal")
        if reveal:
            stage_rows.append((
                str(reveal.get("body") or "Sun"), reveal["centre"],
                float(reveal["sun_radius_units"]),
                reveal.get("start_frame"), reveal.get("end_frame")))
        for body, centre, radius, start_f, end_f in stage_rows:
            key = body.strip().lower()
            positions[key] = np.tile(
                np.asarray(centre, dtype=np.float64), (_n_horizon, 1))
            radii[key] = float(radius)
            # A body can hold two stage windows (Jupiter opens and
            # returns in planets-at-moon-distance-horizon). Union
            # the windows: overwriting the mask would check only
            # the last window and credit the first unchecked.
            mask = presence.get(key)
            if mask is None or len(mask) != _n_horizon:
                mask = np.zeros(_n_horizon, dtype=bool)
            lo = max(0, int(start_f or 0))
            hi = min(_n_horizon - 1,
                     int(end_f) if end_f is not None else _n_horizon - 1)
            if hi >= lo:
                mask[lo : hi + 1] = True
            presence[key] = mask
            stage_keys.append(key)
        if stage_keys:
            aliases["horizon stage"] = (stage_keys, "group")

    # Static v5 actors (interior, magnetosphere) draw at the origin
    # with no body track; without a hero target Gate B0 checked zero
    # frames and failed their proof films (Rig v5 review follow-up).
    _n_static = n_frames_hint or int(round(
        float(getattr(spec, "duration_sec", 0) or 0)
        * float(getattr(spec, "fps", 30) or 30))) or 1
    for actor in _v2_actors_list(spec, scene_package):
        kind = actor.get("kind")
        aid = str(actor.get("id", kind or "static"))
        if kind == "interior":
            key = str(actor.get("body") or aid).lower()
            positions.setdefault(key, np.zeros((_n_static, 3)))
            radii.setdefault(key, float(actor.get("radius_units", 6.0)))
        elif kind == "magnetosphere":
            key = "earth"
            positions.setdefault(key, np.zeros((_n_static, 3)))
            # Hero is the shield standoff disc: r0 RE at the builder
            # display scale 0.8 units per RE.
            radii.setdefault(key, float(actor.get("r0_re", 10.0)) * 0.8)
        elif kind == "cosmic_structure" and actor.get("structure") == "local_group_field":
            # The home galaxy draws at the origin with the baked
            # disk radius (halo_scene_radii from the bake, tenfold
            # disk exaggeration disclosed in the spec). Without
            # this anchor an origin hero with a Milky Way secondary
            # could never resolve, however honest the spec.
            halo = actor.get("halo_scene_radii") or summary.get("halo_scene_radii") or {}
            disk_radius = halo.get("disk_radius_units")
            if disk_radius:
                positions.setdefault("milky way", np.zeros((_n_static, 3)))
                radii.setdefault("milky way", float(disk_radius))

    if int(getattr(spec, "schema_version", 1)) >= 3 and positions:
        # v3 proof films orbit the origin; featured heroes are the
        # extracted bodies, checked as a group at origin-target frames.
        aliases.setdefault("origin", (list(positions), "group"))
        aliases.setdefault("centre", (list(positions), "group"))
        aliases.setdefault("center", (list(positions), "group"))

    _ = n_frames_hint
    return positions, radii, min_px_override, aliases, presence


# Outer-ring extent factors from blender_kit.materials.make_hero_planet:
# Saturn's ring outer radius is 2.35x the body radius, Uranus's 2.15x.
_RING_OUTER_FACTOR = {"saturn": 2.35, "uranus": 2.15}


class _TruthView:
    """Materialized truth arrays behind the npz access pattern (.files and
    __getitem__). Per-frame well resolution through the raw npz re-decompressed
    its arrays on every frame (~2 s on the-gravity-sheet); the view loads each
    array once (Fix 14c)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    @property
    def files(self) -> list[str]:
        return list(self._data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data


def _sheet_height_fast(
    xy_world: np.ndarray,
    wells: list[dict[str, float]],
    throat: dict[str, Any] | None = None,
    z_cap: float = -17.0,
) -> np.ndarray:
    """Height-only sheet evaluation, vectorized across wells. Same formula as
    sim_core.gravity_sheet.evaluate_sheet_height_and_normals (Plummer dimples
    with the quintic taper, plus the black-hole basin and core, capped at
    z_cap), without the normals the ray-march does not use (Fix 14c)."""
    from sim_core.gravity_sheet import _quintic_taper

    xy = np.asarray(xy_world, dtype=np.float64)
    if xy.ndim == 1:
        xy = xy[None, :]
    z = np.zeros(xy.shape[0], dtype=np.float64)
    if wells:
        cx = np.array([float(w["x"]) for w in wells], dtype=np.float64)
        cy = np.array([float(w["y"]) for w in wells], dtype=np.float64)
        wgt = np.array([float(w["W"]) for w in wells], dtype=np.float64)
        eps = np.array([float(w["eps"]) for w in wells], dtype=np.float64)
        rcut = np.array([float(w["r_cut"]) for w in wells], dtype=np.float64)
        dx = xy[:, 0][:, None] - cx[None, :]
        dy = xy[:, 1][:, None] - cy[None, :]
        d = np.sqrt(dx * dx + dy * dy)
        tau = _quintic_taper(d / rcut[None, :])
        z = z + np.sum(-wgt[None, :] / np.sqrt(d * d + eps[None, :] ** 2) * tau, axis=1)
    if throat is not None:
        dx = xy[:, 0] - float(throat["x"])
        dy = xy[:, 1] - float(throat["y"])
        d = np.sqrt(dx * dx + dy * dy)
        rh = float(throat["rh"])
        eps_c = 0.18 * rh
        tau = _quintic_taper(d / float(throat["r_cut"]))
        z = z - float(throat["w_bh"]) / np.sqrt(d * d + rh * rh) * tau
        z = z - float(throat["core_depth"]) * eps_c / np.sqrt(d * d + eps_c * eps_c) * tau
    return np.maximum(z, z_cap)


def _sheet_wells_at_frame(
    spec: Any,
    truth: Any,
    summary: dict[str, Any],
    f_idx: int,
    scene_package: dict[str, Any] | None = None,
) -> tuple[list[dict[str, float]], dict[str, float] | None, tuple[float, float, float, float] | None]:
    """Return (wells, throat_cfg, optional (xmin, xmax, ymin, ymax) sheet bounds)."""
    template = str(getattr(spec, "template", ""))
    if template in ("gravity_grid", "gravity_sheet"):
        layout = summary.get("sheet_layout", {})
        masses = layout.get("masses_msun", {})
        sun_w = float(layout.get("sun_well_weight", 5.0))
        gamma = float(layout.get("mass_exponent", 0.18))
        ladder_wells = layout.get("ladder_wells", {})
        planet_names = [str(n) for n in truth["planet_names"]] if "planet_names" in truth.files else []
        planet_xyz = truth["planet_scene_xyz"].astype(np.float64) if "planet_scene_xyz" in truth.files else None
        moon_names = [str(n) for n in truth["moons_names"]] if "moons_names" in truth.files else []
        seated_names = [str(n) for n in truth["seated_names"]] if "seated_names" in truth.files else []
        seated_xyz = truth["seated_xyz"].astype(np.float64) if "seated_xyz" in truth.files else None

        wells: list[dict[str, float]] = []
        if planet_xyz is not None:
            for i, name in enumerate(planet_names):
                c = planet_xyz[f_idx, i]
                if name in ladder_wells:
                    lw = ladder_wells[name]
                    wells.append({"x": float(c[0]), "y": float(c[1]), "W": float(lw["W"]), "eps": float(lw["eps"]), "r_cut": float(lw["r_cut"])})
                else:
                    w = well_weight(float(masses[name]), sun_well_weight=sun_w, gamma=gamma)
                    wells.append({"x": float(c[0]), "y": float(c[1]), "W": w, "eps": well_eps(name, w), "r_cut": 30.0 if name == "Sun" else 8.0})
        if seated_xyz is not None and moon_names:
            m0 = seated_names.index(moon_names[0])
            for j, name in enumerate(moon_names):
                c = seated_xyz[f_idx, m0 + j]
                w = well_weight(float(masses[name]), sun_well_weight=sun_w, gamma=gamma)
                wells.append({"x": float(c[0]), "y": float(c[1]), "W": w, "eps": well_eps(name, w), "r_cut": 8.0})
        throat = None
        if summary.get("compact_objects"):
            bh_c = layout.get("bh_center_xy", [62.0, 0.0])
            throat = {"x": float(bh_c[0]), "y": float(bh_c[1]), "rh": float(layout["rh_units"]), "core_depth": float(layout["bh_throat_depth"]), "r_cut": 30.0, "w_bh": 2.4}
        return wells, throat, None

    if template == "rogue_well" and spec.subjects.rogue_well is not None:
        rw = spec.subjects.rogue_well
        if "sun_well_W" in truth.files and "planet_well_W" in truth.files:
            s_w = float(truth["sun_well_W"])
            s_eps = float(truth["sun_well_eps"])
            s_rcut = float(truth["sun_well_r_cut"])
            p_w = float(truth["planet_well_W"])
            p_eps = float(truth["planet_well_eps"])
            p_rcut = float(truth["planet_well_r_cut"])
            sx = float(truth["sun_well_x"])
            px = float(truth["planet_bound_x"])
            rx = float(truth["rogue_centre_x"])
        else:
            p_depth = float(truth["body_depth_units"][1]) if "body_depth_units" in truth.files else 5.73
            s_depth = float(truth["body_depth_units"][0]) if "body_depth_units" in truth.files else 8.05
            s_w, s_eps, s_rcut = s_depth * float(rw.sun_funnel_eps), float(rw.sun_funnel_eps), float(rw.sun_funnel_r_cut)
            p_w, p_eps, p_rcut = p_depth * float(rw.planet_funnel_eps), float(rw.planet_funnel_eps), float(rw.planet_funnel_r_cut)
            sx, px, rx = float(rw.sun_x_units), float(rw.planet_x_units), float(rw.rogue_centre_x_units)
        wells = [
            {"x": sx, "y": 0.0, "W": s_w, "eps": s_eps, "r_cut": s_rcut},
            {"x": px, "y": 0.0, "W": p_w, "eps": p_eps, "r_cut": p_rcut},
            {"x": rx, "y": 0.0, "W": p_w, "eps": p_eps, "r_cut": p_rcut},
        ]
        return wells, None, None

    # Composable v2 potential_sheet actor(s)
    v2_sheets = [a for a in _v2_actors_list(spec, scene_package) if a.get("kind") == "potential_sheet"]
    if v2_sheets:
        wells_v2: list[dict[str, float]] = []
        for s_actor in v2_sheets:
            for w_idx, w in enumerate(s_actor.get("wells", []) or []):
                wname = str(w.get("name", f"well_{w_idx}"))
                w_key = w.get("W_key") or f"well_W_{wname}"
                e_key = w.get("eps_key") or f"well_eps_{wname}"
                r_key = w.get("rcut_key") or f"well_rcut_{wname}"
                w_val = float(truth[w_key][f_idx]) if w_key in truth.files else float(w.get("W", w.get("W_start", 2.0)))
                e_val = float(truth[e_key][f_idx]) if e_key in truth.files else float(w.get("eps", w.get("eps_start", 1.0)))
                r_val = float(truth[r_key][f_idx]) if r_key in truth.files else float(w.get("r_cut", 8.0))
                wells_v2.append(
                    {
                        "x": float(w.get("x", 0.0)),
                        "y": float(w.get("y", 0.0)),
                        "W": w_val,
                        "eps": e_val,
                        "r_cut": r_val,
                    }
                )
        return wells_v2, None, None

    return [], None, None


def _sheet_occludes(spec: Any, scene_package: dict[str, Any] | None = None) -> bool:
    """Whether the film's sheet is rendered as an occluding surface.

    The neon palette renders the sheet as an open emissive wireframe
    (blender_kit/materials.py sheet materials; blender_kit/scene_runner.py
    applies a Wireframe modifier): it has no surface that can hide a
    body, and the delivered neon renders show seated bodies plainly
    through the grid (the-well-ladder frames 170 and 300). The matte
    palettes render a solid surface, which does occlude. A spec with no
    sheet section defaults to matte_grey, so undeclared films keep the
    full solid-sheet test.
    """
    v2_sheets = [a for a in _v2_actors_list(spec, scene_package) if a.get("kind") == "potential_sheet"]
    if v2_sheets:
        return any(str(a.get("palette", "matte_grey")) != "neon" for a in v2_sheets)
    sheet = getattr(spec, "sheet", None)
    palette = str(getattr(sheet, "palette", "matte_grey"))
    return palette != "neon"


def _check_raw_keyframe_spec(spec: Any, cam: Any) -> tuple[list[str], dict[str, Any]]:
    """Generic Gate B0 floors for schema >= 3 raw-keyframe films.

    Floors: APPARENT zoom max/min >= 2.0x (dist * tan(fov/2) per
    keyframe, so FOV animation counts and cannot cancel a
    pullback), elevation <= 60 deg, segment apparent dex
    <= 0.55 dex/s, segment angular rate (azimuth, elevation and
    roll) <= 12 deg/s. An explicit
    camera.raw_keyframe_waiver_reason turns the floors into metrics
    (raw_waiver_count=1 plus the reason) with no floor errors; there
    is no other exemption. Schema < 3 raw specs keep the legacy pass.
    """
    if int(getattr(spec, "schema_version", 1)) < 3:
        return [], {}
    keyframes = list(getattr(cam, "keyframes", []) or [])
    waiver = getattr(cam, "raw_keyframe_waiver_reason", None)
    waiver = waiver.strip() if isinstance(waiver, str) and waiver.strip() else None
    errors: list[str] = []
    if len(keyframes) < 2:
        return (
            ["raw keyframe camera on a schema v3 film has fewer than 2 keyframes"],
            {"raw_keyframe_count": len(keyframes), "raw_waiver_count": 1 if waiver else 0},
        )
    dists = [float(kf.dist) for kf in keyframes]
    # Static lens FOV for keyframes that author no fov_x_deg.
    width, height = (int(spec.resolution[0]), int(spec.resolution[1])) \
        if getattr(spec, "resolution", None) else (1080, 1920)
    eff_lens = resolve_effective_lens_mm(
        float(getattr(cam, "lens_mm", 30.0)),
        str(getattr(cam, "sensor_fit", "HORIZONTAL")),
        getattr(cam, "fov_x_deg", None),
        width, height,
        lens_explicit="lens_mm" in getattr(cam, "model_fields_set", set()),
    )
    static_fov_rad, _ = compute_fov_xy(
        lens_mm=eff_lens, width=width, height=height,
        sensor_fit=str(getattr(cam, "sensor_fit", "HORIZONTAL")),
        fov_x_deg=getattr(cam, "fov_x_deg", None),
    )
    static_fov_deg = math.degrees(static_fov_rad)
    fovs = [float(kf.fov_x_deg) if getattr(kf, "fov_x_deg", None) is not None
            else static_fov_deg for kf in keyframes]
    rolls = [float(getattr(kf, "roll_deg", 0.0) or 0.0)
             for kf in keyframes]
    apparent = [apparent_scale(d, f) for d, f in zip(dists, fovs)]
    zoom = max(apparent) / min(apparent)
    max_elev = max(float(kf.elev_deg) for kf in keyframes)
    max_dex = 0.0
    max_ang = 0.0
    max_roll_rate = 0.0
    is_ladder = any(getattr(a, "kind", "") == "zoom_ladder"
                    for a in getattr(spec, "actors", None) or [])
    dex_cap = ZOOM_LADDER_DEX_CAP if is_ladder else RAW_KEYFRAME_DEX_CAP
    trial = getattr(spec, "format_trial", None)
    near_still = bool(getattr(trial, "near_still", False))
    ang_cap = NEAR_STILL_ANGULAR_CAP_DEG_S if near_still \
        else RAW_KEYFRAME_ANGULAR_CAP_DEG_S
    for idx, (a, b) in enumerate(zip(keyframes, keyframes[1:])):
        dt = float(b.t_sec) - float(a.t_sec)
        if dt == 0.0 and getattr(b, "cut", False):
            continue
        if dt <= 0.0:
            # Structural, not a floor: a waiver does not cover it.
            errors.append(f"raw keyframe times not strictly ascending at index {idx}")
            continue
        dex = abs(math.log10(apparent[idx + 1] / apparent[idx])) / dt
        roll_rate = abs(rolls[idx + 1] - rolls[idx]) / dt
        ang = math.sqrt(
            (float(b.azim_deg) - float(a.azim_deg)) ** 2
            + (float(b.elev_deg) - float(a.elev_deg)) ** 2
            + (rolls[idx + 1] - rolls[idx]) ** 2) / dt
        max_dex = max(max_dex, dex)
        max_ang = max(max_ang, ang)
        max_roll_rate = max(max_roll_rate, roll_rate)
        if not waiver and dex > dex_cap:
            errors.append(
                f"raw keyframe zoom rate {dex:.3f} dex/s (apparent) in segment {idx} "
                f"over cap {dex_cap} dex/s"
            )
        if not waiver and roll_rate > RAW_KEYFRAME_ANGULAR_CAP_DEG_S:
            errors.append(
                f"raw keyframe roll rate {roll_rate:.1f} deg/s in segment {idx} "
                f"over cap {RAW_KEYFRAME_ANGULAR_CAP_DEG_S} deg/s"
            )
        if not waiver and ang > ang_cap:
            errors.append(
                f"raw keyframe angular rate {ang:.1f} deg/s in segment {idx} "
                f"over cap {ang_cap} deg/s"
            )
    has_cuts = any(getattr(k, "cut", False) for k in keyframes)
    if near_still:
        if not waiver and zoom > NEAR_STILL_ZOOM_MAX:
            errors.append(
                f"near_still camera zooms {zoom:.2f}x, over {NEAR_STILL_ZOOM_MAX}x")
    elif not waiver and not has_cuts and zoom < RAW_KEYFRAME_ZOOM_FLOOR - 1e-9:
        errors.append(
            f"raw keyframe zoom {zoom:.2f}x under floor {RAW_KEYFRAME_ZOOM_FLOOR:.2f}x (apparent) "
            "(dist * tan(fov/2); name a shot, or declare "
            "camera.raw_keyframe_waiver_reason)"
        )
    if not waiver and max_elev > RAW_KEYFRAME_ELEV_MAX_DEG + 1e-9:
        errors.append(
            f"raw keyframe elevation {max_elev:.1f} deg over "
            f"{RAW_KEYFRAME_ELEV_MAX_DEG:.0f} deg with no waiver"
        )
    metrics: dict[str, Any] = {
        "raw_keyframe_count": len(keyframes),
        # raw_zoom_ratio is apparent zoom; dist ratio beside it.
        "raw_zoom_ratio": round(zoom, 4),
        "raw_dist_zoom_ratio": round(max(dists) / min(dists), 4),
        "raw_max_elev_deg": round(max_elev, 4),
        "raw_max_dex_per_sec": round(max_dex, 5),
        "raw_max_angular_deg_per_sec": round(max_ang, 4),
        "raw_max_roll_rate_deg_per_sec": round(max_roll_rate, 4),
        "raw_fov_min_deg": round(min(fovs), 4),
        "raw_fov_max_deg": round(max(fovs), 4),
        "raw_roll_min_deg": round(min(rolls), 4),
        "raw_roll_max_deg": round(max(rolls), 4),
        "raw_waiver_count": 1 if waiver else 0,
    }
    if waiver:
        metrics["raw_waiver_reason"] = waiver
    return errors, metrics


def _shot_anchor_resolution(
    shot: Any, positions: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Hero/secondary anchor resolution against extracted body positions.

    The hero name must resolve in positions. The one exception is a
    geometric-anchor hero (home-anchor widening orbits the origin,
    not a body; a periapsis skim holds the ellipse focus, where the
    drawn Sun sits in the sun_at_focus variant): it resolves only
    via a secondary that itself resolves. A declared secondary must
    always resolve. Without this, the shot_featured
    diameter/clipping filter could silently check nothing when a hero
    or secondary name matched no baked body.
    """
    errors: list[str] = []
    hero_key = str(getattr(shot, "hero", "")).lower()
    secondary = getattr(shot, "secondary", None)
    secondary_key = str(secondary).lower() if secondary else None
    secondary_resolved = secondary_key is None or secondary_key in positions
    if secondary_key is not None and not secondary_resolved:
        errors.append(
            f"shot secondary '{secondary}' does not resolve in baked body positions"
        )
    hero_resolved = hero_key in positions or (
        hero_key in ("origin", "centre", "center", "focus")
        and secondary_key is not None
        and secondary_key in positions
    )
    if not hero_resolved:
        errors.append(
            f"shot hero '{getattr(shot, 'hero', '')}' does not resolve in baked "
            "body positions (an origin/focus hero resolves only via a "
            "resolved secondary)"
        )
    return bool(hero_resolved and secondary_resolved), errors


def check_shot_spec(spec: Any) -> tuple[list[str], dict[str, Any]]:
    """Gate B0 camera contract (Rig v6), spec only, no bake.

    Named-shot specs get the full shot contract. Schema >= 3
    raw-keyframe specs get the generic raw floors in
    _check_raw_keyframe_spec, waivable only by an explicit
    camera.raw_keyframe_waiver_reason counted in metrics.
    Segment checks run in sim_core.shot_design. This layer adds sampled
    rates through the real ContinuousOrbitRig spline, so a PCHIP peak
    between keyframes cannot hide over the caps.
    """
    cam = getattr(spec, "camera", None)
    shot = getattr(cam, "shot", None)
    if shot is None:
        return _check_raw_keyframe_spec(spec, cam)
    width, height = int(spec.resolution[0]), int(spec.resolution[1])
    eff_lens = resolve_effective_lens_mm(
        float(cam.lens_mm),
        str(cam.sensor_fit),
        cam.fov_x_deg,
        width,
        height,
        lens_explicit="lens_mm" in getattr(cam, "model_fields_set", set()),
    )
    fov_x_rad, _ = compute_fov_xy(
        lens_mm=eff_lens, width=width, height=height,
        sensor_fit=str(cam.sensor_fit), fov_x_deg=cam.fov_x_deg,
    )
    fov_x_deg = math.degrees(fov_x_rad)
    if getattr(shot, "fov_start_deg", None):
        # Animated FOV: frame-0 fill solves against the start FOV.
        fov_x_deg = float(shot.fov_start_deg)
    hero_radius = shot.hero_radius_units
    if hero_radius is None and shot.rung_radii:
        hero_radius = float(shot.rung_radii[0])
    group_subjects = [
        (float(a), float(b), float(c))
        for a, b, c in (getattr(shot, "group_subjects", None) or [])]
    group = None
    if group_subjects:
        # Group-span framing: separate half width/height carry
        # through Gate B0; hero_radius is only the binding-axis
        # equivalent for scalar fill metrics.
        group = group_span_framing(
            group_subjects, float(shot.fill_frac or 0.62), fov_x_deg,
            resolution=(width, height))
        if hero_radius is None:
            hero_radius = float(group["span_radius_units"])
    foreground_element = getattr(shot, "foreground_element", None)
    foreground_none_reason = getattr(shot, "foreground_none_reason", None)
    if hero_radius is None:
        errors = [f"shot {shot.preset} has no hero_radius_units for Gate B0"]
        if shot.preset in FOREGROUND_REQUIRED_PRESETS and not (
            (isinstance(foreground_element, str) and foreground_element.strip())
            or (isinstance(foreground_none_reason, str) and foreground_none_reason.strip())
        ):
            errors.append(
                f"shot {shot.preset} requires foreground_element or "
                "foreground_none_reason (foreground edge rule)"
            )
        return errors, {}
    keyframes = [kf.model_dump() for kf in cam.keyframes]
    duration = float(spec.duration_sec)
    errors = check_shot_keyframes(
        shot.preset,
        keyframes,
        duration_sec=duration,
        hero_radius_units=float(hero_radius),
        fov_x_deg=fov_x_deg,
        lens_mm=eff_lens if cam.fov_x_deg is None else None,
        top_down_reason=shot.top_down_reason,
        resolution=(width, height),
        zoom_curve=shot.zoom_curve,
        foreground_element=foreground_element,
        foreground_none_reason=foreground_none_reason,
        group_subjects=group_subjects or None,
        group_framing_waiver_reason=getattr(
            shot, "group_framing_waiver_reason", None),
    )
    metrics = shot_metrics(keyframes, duration, float(hero_radius), fov_x_deg)
    metrics = {f"shot_{k}": v for k, v in metrics.items()}
    metrics["shot_preset"] = shot.preset
    metrics["shot_lens_mm"] = round(eff_lens, 3)
    metrics["shot_foreground_element"] = foreground_element
    metrics["shot_foreground_none_reason"] = foreground_none_reason
    if group is not None:
        waiver = getattr(shot, "group_framing_waiver_reason", None)
        waiver = waiver.strip() if isinstance(waiver, str) \
            and waiver.strip() else None
        metrics["shot_group_half_width_units"] = round(
            float(group["half_width_units"]), 4)
        metrics["shot_group_half_height_units"] = round(
            float(group["half_height_units"]), 4)
        _ext0 = group_screen_extents(
            group["half_width_units"], group["half_height_units"],
            float(keyframes[0]["dist"]),
            float(keyframes[0].get("fov_x_deg") or fov_x_deg),
            resolution=(width, height),
            roll_deg=float(keyframes[0].get("roll_deg") or 0.0))
        metrics["shot_group_fill_x"] = round(float(_ext0["fill_x"]), 4)
        metrics["shot_group_fill_y"] = round(float(_ext0["fill_y"]), 4)
        metrics["shot_group_binding_axis"] = group["binding_axis"]
        metrics["shot_group_framing_waiver_count"] = 1 if waiver else 0
        if waiver:
            metrics["shot_group_framing_waiver_reason"] = waiver

    rig = ContinuousOrbitRig.from_spec_camera(cam, width=width, height=height)
    n = max(90, int(duration * 10))
    ts = [duration * i / n for i in range(n + 1)]
    poses = [rig.evaluate_spherical(t) for t in ts]
    # Sampled FOV/roll through the real spline: apparent dex and
    # angular rate bind the animated lens and roll too, so a
    # PCHIP peak between keyframes cannot hide over the caps.
    sampled_fovs = [rig.evaluate_fov_x_deg(t) for t in ts]
    sampled_rolls = [rig.evaluate_roll_deg(t) for t in ts]
    sampled_apparent = [apparent_scale(p[0], f)
                        for p, f in zip(poses, sampled_fovs)]
    max_dex = 0.0
    max_ang = 0.0
    max_roll_rate = 0.0
    max_dwell_dex = 0.0
    dwell = float(shot.dwell_sec)
    for i in range(n):
        dt = ts[i + 1] - ts[i]
        dex = abs(math.log10(
            sampled_apparent[i + 1] / sampled_apparent[i])) / dt
        roll_rate = abs(sampled_rolls[i + 1] - sampled_rolls[i]) / dt
        ang = math.sqrt(
            (poses[i + 1][2] - poses[i][2]) ** 2
            + (poses[i + 1][1] - poses[i][1]) ** 2
            + (sampled_rolls[i + 1] - sampled_rolls[i]) ** 2) / dt
        max_dex = max(max_dex, dex)
        max_ang = max(max_ang, ang)
        max_roll_rate = max(max_roll_rate, roll_rate)
        if ts[i] < dwell or ts[i] >= 0.82 * duration:
            max_dwell_dex = max(max_dwell_dex, dex)
    metrics["shot_sampled_max_dex_per_sec"] = round(max_dex, 5)
    metrics["shot_sampled_max_angular_deg_per_sec"] = round(max_ang, 4)
    metrics["shot_sampled_dwell_dex_per_sec"] = round(max_dwell_dex, 5)
    metrics["shot_sampled_max_roll_rate_deg_per_sec"] = round(
        max_roll_rate, 4)
    metrics["shot_sampled_fov_min_deg"] = round(min(sampled_fovs), 4)
    metrics["shot_sampled_fov_max_deg"] = round(max(sampled_fovs), 4)
    metrics["shot_sampled_fov_start_deg"] = round(sampled_fovs[0], 4)
    metrics["shot_sampled_fov_end_deg"] = round(sampled_fovs[-1], 4)
    metrics["shot_sampled_roll_min_deg"] = round(min(sampled_rolls), 4)
    metrics["shot_sampled_roll_max_deg"] = round(max(sampled_rolls), 4)
    metrics["shot_sampled_roll_start_deg"] = round(sampled_rolls[0], 4)
    metrics["shot_sampled_roll_end_deg"] = round(sampled_rolls[-1], 4)
    metrics["shot_sampled_apparent_zoom_ratio"] = round(
        max(sampled_apparent) / min(sampled_apparent), 4)
    if max_dex > CRUISE_DEX_CAP:
        errors.append(
            f"sampled apparent zoom rate {max_dex:.3f} dex/s over cap {CRUISE_DEX_CAP} dex/s"
        )
    if max_roll_rate > ANGULAR_CAP_DEG_S:
        errors.append(
            f"sampled roll rate {max_roll_rate:.1f} deg/s over cap {ANGULAR_CAP_DEG_S} deg/s"
        )
    if max_ang > ANGULAR_CAP_DEG_S:
        errors.append(
            f"sampled angular rate {max_ang:.1f} deg/s over cap {ANGULAR_CAP_DEG_S} deg/s"
        )
    curve = shot.zoom_curve or SHOT_PRESETS[shot.preset].zoom_curve
    if curve == "log_exp_cruise" and max_dwell_dex > CARD_DEX_CAP + 1e-9:
        errors.append(
            f"sampled dwell zoom rate {max_dwell_dex:.3f} dex/s "
            f"over card read cap {CARD_DEX_CAP} dex/s"
        )
    return errors, metrics


# Longest stretch a zoom ladder may show nothing of readable size.
ZOOM_LADDER_EMPTY_MAX_SEC = 3.5


def _check_zoom_ladder(truth_path: Path, summary: dict[str, Any], width: int,
                       fps: float) -> tuple[list[str], dict[str, Any]]:
    """A zoom ladder must almost always show something of readable size."""
    with np.load(truth_path) as z:
        screen = np.asarray(z["zoom_screen_width_km"], dtype=np.float64)
    sizes = [float(summary[f"zoom_{k}_width_km"]) for k in (
        "moon_orbit", "earth_orbit", "neptune_orbit", "shadow")]
    sizes.append(float(summary["zoom_earth_diameter_km"]))
    frac = np.array(sizes)[:, None] / screen
    seen = ((frac * width >= 40.0) & (frac <= 2.2)).any(axis=0)
    run = longest = 0
    for ok in seen:
        run = 0 if ok else run + 1
        longest = max(longest, run)
    errors = []
    if longest / fps > ZOOM_LADDER_EMPTY_MAX_SEC:
        errors.append(
            f"zoom ladder shows nothing of readable size for {longest / fps:.1f} s "
            f"(limit {ZOOM_LADDER_EMPTY_MAX_SEC:g} s)")
    if np.any(np.diff(screen) < -1e-9 * screen[:-1]):
        errors.append("zoom ladder screen width must never shrink")
    return errors, {"zoom_ladder_empty_sec": round(longest / fps, 3),
                    "zoom_ladder_decades": round(float(np.log10(screen[-1] / screen[0])), 3)}


# While the camera is this close, the planets are the subject too.
SUN_VOYAGE_CLOSE_UNITS = 60.0
SUN_VOYAGE_MIN_PLANETS = 4


def _check_sun_voyage(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """The Sun must stay in frame, with several planets while it is close."""
    from sim_core.sun_voyage import screen_track

    with np.load(truth_path) as z:
        positions = np.asarray(z["voyage_positions"], dtype=np.float64)
    x, y, depth = screen_track(spec, positions, width, height)
    inside = (depth > 0.5) & (x > 0) & (x < width) & (y > 0) & (y < height)
    lost = int((~inside[:, 0]).sum())
    close = depth[:, 0] < SUN_VOYAGE_CLOSE_UNITS
    planets = inside[:, 1:].sum(axis=1)
    fewest = int(planets[close].min()) if close.any() else 0
    errors = []
    if lost:
        errors.append(f"the Sun is out of frame for {lost} frames")
    if fewest < SUN_VOYAGE_MIN_PLANETS:
        errors.append(f"only {fewest} planets in frame while the camera is close "
                      f"(need {SUN_VOYAGE_MIN_PLANETS})")
    return errors, {"sun_out_of_frame": lost, "fewest_planets_close": fewest,
                    "close_frames": int(close.sum())}


# The real lobes must stand alone, whole in the frame, for this long.
SANTA_REAL_SEC = 3.0


def _check_santa_sled(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """The sled stays in frame, and the whole Fermi bubbles get their own time."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core.santa_sled import BUBBLE_UNITS, camera_lookup

    actor = next(a for a in spec.actors if a.kind == "santa_sled")
    fps = float(spec.fps)
    with np.load(truth_path) as z:
        positions = np.asarray(z["santa_positions"], dtype=np.float64)
        melt = np.asarray(z["santa_melt"], dtype=np.float64)
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    where = camera_lookup(actor, float(spec.duration_sec))
    tips = np.array([[0.0, 0.0, BUBBLE_UNITS], [0.0, 0.0, -BUBBLE_UNITS]])
    lost, whole = 0, np.zeros(len(positions), dtype=bool)
    for i, bodies in enumerate(positions):
        pos, _aim, right, up, back = rig.evaluate_full(i / fps, where)
        pts = np.concatenate([bodies[:1], tips])
        q = (pts - np.asarray(pos)) @ np.stack([right, up, back]).T
        depth = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(depth > 1e-3, depth, 1e-3)
        x, y = 0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe
        ok = (depth > 0.5) & (x > 0) & (x < width) & (y > 0) & (y < height)
        lost += int(not ok[0])
        whole[i] = bool(ok[1:].all())
    errors = []
    if lost:
        errors.append(f"the sled is out of frame for {lost} frames")
    real = int(((melt >= 0.999) & whole).sum())
    if real < SANTA_REAL_SEC * fps:
        errors.append(f"the real Fermi bubbles are whole in frame for {real / fps:.1f} s "
                      f"(need {SANTA_REAL_SEC:g})")
    if melt[0] > 0.0:
        errors.append("the snowman must be whole before he melts")
    return errors, {"sled_out_of_frame": lost, "real_bubble_frames": real}


# A well_grid film ends on every body at once, for at least this long.
WELL_GRID_FINAL_SEC = 3.0
WELL_GRID_MIN_RADIUS_PX = 60.0


def _check_well_grid(spec: Any, width: int, height: int) -> tuple[list[str], dict[str, Any]]:
    """Each body gets a close look, and the ending shows all of them."""
    from sim_core.well_grid import BODIES, NAMES, body_centres, drawn_radius, screen_track

    x, y, depth, r_px = screen_track(spec, width, height)
    inside = (depth > 0.5) & (x > 0) & (x < width) & (y > 0) & (y < height)
    errors, best = [], {}
    for i, name in enumerate(NAMES):
        # A black hole reads as its shadow, about 2.6 horizon radii.
        size = r_px[:, i] * (2.6 if BODIES[name].kind == "black_hole" else 1.0)
        best[name] = round(float(np.where(inside[:, i], size, 0.0).max()), 1)
        if best[name] < WELL_GRID_MIN_RADIUS_PX:
            errors.append(f"{name} never gets a close look (largest radius {best[name]} px)")
    tail = int(WELL_GRID_FINAL_SEC * float(spec.fps))
    missing = [n for i, n in enumerate(NAMES) if not inside[-tail:, i].all()]
    if missing:
        errors.append("not in the final view: " + ", ".join(missing))
    # The camera must stay out of the balls.
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core.well_grid import camera_lookup

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    cams = np.array([rig.evaluate_full(i / float(spec.fps), camera_lookup)[0]
                     for i in range(len(x))])
    radii = np.array([drawn_radius(n) for n in NAMES])
    clear = np.linalg.norm(cams[:, None] - body_centres()[None], axis=2) / radii
    if clear.min() < 1.5:
        errors.append(f"camera comes within {clear.min():.2f} radii of a body (need 1.5)")
    # Skimming the grid smears its lines.
    from sim_core.well_grid import sheet_height

    height_over = cams[:, 2] - sheet_height(cams[:, 0], cams[:, 1])
    low = float(height_over.min())
    if low < 1.2:
        errors.append(f"camera skims the grid at {int(height_over.argmin()) / float(spec.fps):.1f} s "
                      f"(height {low:.2f}, need 1.2)")
    return errors, {"lowest_height": round(low, 2), "largest_radius_px": best, "closest_pass_radii": round(float(clear.min()), 2)}


# The Sun may slip out of frame only briefly.
GALAXY_MERGER_SUN_GAP_SEC = 0.7


def _check_galaxy_merger(spec: Any, truth_path: Path, summary: dict[str, Any],
                         width: int, height: int) -> tuple[list[str], dict[str, Any]]:
    """Both galaxies and the Sun stay in frame, and the film outlasts the merger."""
    from sim_core.galaxy_merger import screen_track

    with np.load(truth_path) as z:
        positions = np.asarray(z["merger_positions"], dtype=np.float64)
        clock = np.asarray(z["merger_clock_gyr"], dtype=np.float64)
    x, y, depth = screen_track(spec, positions, width, height)
    inside = (depth > 0.5) & (x > 0) & (x < width) & (y > 0) & (y < height)
    errors = []
    lost = {name: int((~inside[:, i]).sum()) for i, name in
            enumerate(("Sun", "Milky Way", "Andromeda"))}
    for name in ("Milky Way", "Andromeda"):
        if lost[name]:
            errors.append(f"{name} is out of frame for {lost[name]} frames")
    run = longest = 0
    for ok in inside[:, 0]:
        run = 0 if ok else run + 1
        longest = max(longest, run)
    if longest / float(spec.fps) > GALAXY_MERGER_SUN_GAP_SEC:
        errors.append(f"the Sun is out of frame for {longest / float(spec.fps):.1f} s "
                      f"(limit {GALAXY_MERGER_SUN_GAP_SEC:g} s)")
    if np.any(np.diff(clock) <= 0.0):
        errors.append("the clock must always move forward")
    if clock[-1] < float(summary["merger_done_gyr"]) + 0.3:
        errors.append("the film ends before the merged galaxy settles")
    return errors, {"frames_out": lost, "longest_sun_gap_sec": round(longest / float(spec.fps), 2),
                    "clock_end_gyr": round(float(clock[-1]), 2)}


# S2 must stay in view on the ride, and the hole must fill this much of the frame.
STAR_ORBITS_RIDE_SEC = (2.0, 1.2)  # before and after the closest pass
STAR_ORBITS_HOLE_PX = 340.0
STAR_ORBITS_FINAL_SEC = 1.5
STAR_ORBITS_FINAL_STARS = 26
# Caption and counter areas at 1080x1920 (x0, y0, x1, y1).
STAR_ORBITS_TEXT = ((0.0, 190.0, 940.0, 330.0), (0.0, 1360.0, 420.0, 1480.0))


def _check_star_orbits(spec: Any, truth_path: Path, width: int, height: int
                       ) -> tuple[list[str], dict[str, Any]]:
    """Bound orbits, a clear ride on S2, and a hole kept hidden until its moment."""
    from sim_core import star_orbits as so

    actor = next(a for a in spec.actors if a.kind == "star_orbits")
    fps, errors = float(spec.fps), []
    with np.load(truth_path) as z:
        year = np.asarray(z["orbits_year"], dtype=np.float64)
        baked = np.asarray(z["orbits_positions"], dtype=np.float64)
        speed = np.asarray(z["orbits_speed_kms"], dtype=np.float64)
    if np.any(np.diff(year) <= 0.0):
        errors.append("the clock must always move forward")
    off = float(np.abs(baked[:, :-1] - so.positions(year)).max())
    if off > 1e-3:
        errors.append(f"baked stars are {off:.3g} AU off their measured orbits")
    peak = int(speed.argmax())
    if abs(peak / fps - float(actor.closest_sec)) > 1.5 / fps:
        errors.append("the counter does not peak at the closest pass")

    tr = so.screen_track(spec, actor, width, height)
    x, y, depth = tr["x"], tr["y"], tr["z"]
    inside = (depth > 0.5) & (x > 0) & (x < width) & (y > 0) & (y < height)
    t = np.arange(len(x)) / fps
    before, after = STAR_ORBITS_RIDE_SEC
    ride = (t >= actor.closest_sec - before) & (t <= actor.closest_sec + after)
    lost = int((ride & ~inside[:, so.HERO]).sum())
    if lost:
        errors.append(f"S2 is out of frame for {lost} frames of the ride")
    k = width / 1080.0
    r = 1.6 * tr["f"] * 7.0 / np.maximum(depth[:, so.HERO], 1e-3)
    hx, hy = x[:, so.HERO], y[:, so.HERO]
    for name, (x0, y0, x1, y1) in zip(("caption", "counter"), STAR_ORBITS_TEXT):
        hit = ride & (hx + r > x0 * k) & (hx - r < x1 * k) & (hy + r > y0 * k) & (hy - r < y1 * k)
        if hit.any():
            errors.append(f"S2 covers the {name} at {t[hit][0]:.1f} s ({int(hit.sum())} frames)")
    # The hole: hidden before the reveal shot, then one honest close look.
    shadow = tr["f"] * 2.0 * math.sqrt(27.0) * so.RG_AU / np.maximum(depth[:, -1], 1e-3)
    level = np.array([so.curve(actor.hole_keys, v) for v in t])
    if (level[t < actor.closest_sec + after] > 1e-3).any():
        errors.append("the black hole shows before the ride ends")
    best = float(np.where(inside[:, -1] & (level > 0.99), shadow, 0.0).max())
    if best < STAR_ORBITS_HOLE_PX * k:
        errors.append(f"the black hole never gets a close look (largest {best:.0f} px)")
    tail = inside[-int(STAR_ORBITS_FINAL_SEC * fps):, :-1].sum(axis=1)
    if tail.min() < STAR_ORBITS_FINAL_STARS:
        errors.append(f"only {int(tail.min())} stars in the final view "
                      f"(need {STAR_ORBITS_FINAL_STARS})")
    return errors, {"largest_shadow_px": round(best, 1), "final_stars": int(tail.min()),
                    "top_speed_kms": round(float(speed.max()), 1),
                    "year_range": [round(float(year[0]), 1), round(float(year[-1]), 1)]}


# The star opens the film in view; the last view holds the disc and the escaping gas.
TORN_STAR_OPEN_SEC = 8.0
TORN_STAR_HOLE_SEC = 4.0  # the dark hole is on screen from the first frame
TORN_STAR_FINAL_SEC = 2.0
TORN_STAR_DISC_PX = 260.0  # width of the disc in the last view, at 1080 wide
TORN_STAR_FREE_IN_VIEW = 0.04  # share of the escaping gas still in the last view


def _check_planet_birth(spec: Any, truth_path: Path, width: int, height: int
                        ) -> tuple[list[str], dict[str, Any]]:
    """Planets on their orbits, gaps where the giants are, and a full ending."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import planet_birth as pb

    actor = next(a for a in spec.actors if a.kind == "planet_birth")
    fps, end, errors = float(spec.fps), float(spec.duration_sec), []
    with np.load(truth_path) as z:
        myr = np.asarray(z["birth_myr"], dtype=np.float64)
        names = [str(n) for n in z["birth_names"]]
        baked = np.asarray(z["birth_positions"], dtype=np.float64)
    t = np.arange(len(myr)) / fps
    if np.any(np.diff(myr) < 0.0):
        errors.append("the clock must never move backward")
    for k, name in enumerate(names):
        want = np.zeros(3) if name == "Sun" else pb.position(name, t, end)
        if np.abs(baked[:, k] - want).max() > 1e-3:
            errors.append(f"{name} is off its orbit")
    # The gas must be going, not gone, at the measured date.
    gone_sec = float(np.interp(pb.GAS_GONE_MYR, myr, t))
    if not pb.CLEAR[0] <= gone_sec <= pb.CLEAR[1]:
        errors.append(f"the clock passes {pb.GAS_GONE_MYR} million years at {gone_sec:.1f} s, "
                      "not while the gas clears")
    for name in pb.GIANTS:
        left = float(pb.gap(np.array([pb.orbit_r(name)]), pb.CLEAR[0])[0])
        if left > 0.2:
            errors.append(f"{name} has not cleared its gap ({left:.0%} left)")

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    where, k = pb.camera_lookup(end), width / 1080.0

    def seen(name: str, at: float) -> tuple[float, float, float, float]:
        pos, _aim, right, up, back = rig.evaluate_full(at, where)
        d = np.asarray(where(name, at)) - np.asarray(pos)
        depth = -float(d @ back)
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        r = pb.SUN_R if name == "Sun" else pb.PLANETS[name][1]
        safe = max(depth, 1e-3)
        return (0.5 * width + f * float(d @ right) / safe,
                0.5 * height - f * float(d @ up) / safe, depth, f * r / safe)

    crossed = [at for at in np.arange(0.0, end, 0.25)
               for name in ("Sun", *pb.GIANTS)
               for x, y, depth, r in [seen(name, float(at))]
               if (at > pb.IGNITE if name == "Sun" else at > pb.PLANETS[name][3][0] + 1.0)
               and depth > 0 and -r < x < 940.0 * k and 180.0 * k - r < y < 330.0 * k + r]
    if crossed:
        errors.append(f"a body crosses the caption at {crossed[0]:.1f} s")
    last = {n: seen(n, end - 1.0 / fps) for n in ("Sun", *pb.PLANETS)}
    inside = [n for n, (x, y, d, _r) in last.items()
              if d > 0 and 0 < x < width and 0 < y < height]
    if "Sun" not in inside or "Jupiter" not in inside or len(inside) < 7:
        errors.append(f"the last picture shows only {', '.join(inside)}")
    if last["Jupiter"][3] < 60.0 * k:
        errors.append(f"Jupiter is only {last['Jupiter'][3] / k:.0f} px at the end")
    return errors, {"gas_gone_sec": round(gone_sec, 2), "last_frame": inside,
                    "jupiter_end_px": round(last["Jupiter"][3], 1),
                    "grains": int(actor.grain_count)}


def _check_cosmic_web(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """The calculated pull agrees with the measured one, and each crowd is seen when named."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import cosmic_web as cw

    errors: list[str] = []
    v = cw.speed_at(np.zeros((1, 3)))[0]
    fast = float(np.linalg.norm(v))
    off = math.degrees(math.acos(float(v @ cw.HEADING) / fast))
    if off > 40.0 or not 0.5 < fast / cw.SPEED < 1.5:
        errors.append(f"the calculated pull ({fast:.0f} km/s, {off:.0f} degrees off) does not match ours")
    with np.load(truth_path) as z:
        km = np.asarray(z["web_km"], dtype=np.float64)
    if abs(km[-1] / ((len(km) - 1) / float(spec.fps)) - cw.SPEED) > 1.0:
        errors.append("the distance counter does not run at our measured speed")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def seen(at: float, p: np.ndarray) -> np.ndarray:
        pos, _aim, right, up, back = rig.evaluate_full(at, cw.camera_lookup)
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        d = np.atleast_2d(p) - np.asarray(pos)
        depth = -(d @ back)
        safe = np.maximum(depth, 1e-3)
        x, y = 0.5 * width + f * (d @ right) / safe, 0.5 * height - f * (d @ up) / safe
        return (depth > 0) & (x > 0) & (x < width) & (y > 0) & (y < height)

    end = float(spec.duration_sec)
    for name, start in cw.LIT.items():
        shows = max(start + 1.0, cw.FLOW[1]) if start > cw.GOLD[1] else start + 1.0
        for at in np.arange(shows, end, 0.5):
            if not seen(float(at), cw.PLACES[name])[0]:
                errors.append(f"{name} is lit but out of the picture at {at:.1f} s")
                break
    for at in np.arange(0.0, end, 0.5):
        if not seen(float(at), cw.PLACES["Home"])[0]:
            errors.append(f"our galaxy leaves the picture at {at:.1f} s")
            break
    reveal = float(spec.hook_opening.reveal_u) * end
    if not cw.FLOW[0] - 0.5 <= reveal <= cw.FLOW[1]:
        errors.append(f"the streams must appear with the answer at {reveal:.1f} s")
    ends = cw.streams()["p"][:, -1]
    share = min(float(seen(float(at), ends).mean()) for at in (cw.FLOW[1], end - 0.1))
    if share < 0.85:
        errors.append(f"only {share:.0%} of the streams end inside the picture during the answer")
    return errors, {"galaxies": int(len(cw.galaxies()["d"])), "calculated_pull_km_s": round(fast, 1),
                    "degrees_off": round(off, 1), "stream_ends_in_picture": round(share, 3)}


def _check_far_future(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """Each event is in the picture when named, and the Great Attractor really gets farther."""
    from sim_core import far_future as ff

    errors: list[str] = []
    actor = next(a for a in spec.actors if a.kind == "far_future")
    fps, end = float(spec.fps), float(spec.duration_sec)
    with np.load(truth_path) as z:
        gyr = np.asarray(z["future_clock_gyr"], dtype=np.float64)
        mly = np.asarray(z["future_attractor_mly"], dtype=np.float64)
        sim = np.asarray(z["future_sim_gyr"], dtype=np.float64)
    if np.any(np.diff(gyr) <= 0.0) or np.any(np.diff(sim) <= 0.0):
        errors.append("the clocks must always move forward")
    if np.abs(mly - ff.attractor_mly(gyr)).max() > 1.0 or np.any(np.diff(mly) <= 0.0):
        errors.append("the Great Attractor's distance does not follow the stretch of space")
    if not 80.0 <= gyr[-1] <= 110.0:
        errors.append("the counter must end near 100 billion years, when nothing else is within reach")

    def at(sec: float, series: np.ndarray) -> float:
        return float(series[min(int(round(sec * fps)), len(series) - 1)])

    merged = ff.gm.milestones()["merged_myr"] / 1000.0
    reveal = float(spec.hook_opening.reveal_u) * end
    if at(ff.PULL_BACK[0] + 1.6, sim) < merged:
        errors.append("the pull back leaves before Andromeda and our galaxy are one")
    if reveal < ff.PULL_BACK[1] - 0.5:
        errors.append("the answer comes before the pull back is done")
    if at(ff.TAGS["Great Attractor later"][1], mly) < 1.5 * mly[0]:
        errors.append("the Great Attractor is said to be farther, but has hardly moved")
    times = np.arange(0.0, end - 0.05, 0.25)
    tr = ff.screen_track(spec, actor, times, width, height)
    seen = {k: (v[:, 2] > 0.0) & (v[:, 0] > 0) & (v[:, 0] < width) & (v[:, 1] > 0) & (v[:, 1] < height)
            for k, v in tr.items()}
    named = {"Milky Way": (0.0, end), "Andromeda": (ff.TAGS["Andromeda"][1], ff.PULL_BACK[0]),
             **{n: ff.TAGS[n][1:] for n in (*ff.SMALL, "Great Attractor")}}
    for name, (a, b) in named.items():
        lost = times[(times >= a) & (times <= b) & ~seen[name]]
        if len(lost):
            errors.append(f"{name} is out of the picture at {lost[0]:.1f} s")
    a, b = ff.TAGS["Great Attractor later"][1:]
    share = float(seen["Great Attractor"][(times >= a) & (times <= b)].mean())
    if share < 0.6:
        errors.append("the Great Attractor is hardly in the picture when it is said to be farther")
    return errors, {"cloud_merges_gyr": round(ff.cloud_merges_myr() / 1000.0, 2), "end_gyr": round(float(gyr[-1]), 1),
                    "attractor_end_over_start": round(float(mly[-1] / mly[0]), 1)}


def _check_trojan_swarms(spec: Any, truth_path: Path, width: int, height: int
                         ) -> tuple[list[str], dict[str, Any]]:
    """Real swarms on both sides of Jupiter, whole in the last view, second one kept back."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import trojans as tj

    errors: list[str] = []
    with np.load(truth_path) as z:
        yr = np.asarray(z["trojans_years"], dtype=np.float64)
    if np.any(np.diff(yr) <= 0.0) or yr[-1] > 25.0:
        errors.append(f"time must run forwards and stay under 25 years ({yr[-1]:.1f})")
    lead = tj.orbits()["lead"]
    for at in (0.0, float(yr[-1])):
        ahead = tj._ahead(tj.orbits(), at)
        for mask, want in ((lead, 60.0), (~lead, -60.0)):
            mid = float(np.median(ahead[mask]))
            if abs(mid - want) > 12.0:
                errors.append(f"a swarm sits {mid:.0f} degrees from Jupiter after {at:.0f} years")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def view(at: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, _aim, right, up, back = rig.evaluate_full(at, tj.camera_lookup)
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        d = np.atleast_2d(p) - np.asarray(pos)
        depth = np.maximum(-(d @ back), 1e-3)
        return 0.5 * width + f * (d @ right) / depth, 0.5 * height - f * (d @ up) / depth

    reveal = float(spec.hook_opening.reveal_u) * float(spec.duration_sec)
    if not tj.SECOND[0] - 0.5 <= reveal <= tj.SECOND[1]:
        errors.append(f"the second swarm must light up with the answer at {reveal:.1f} s")
    shares, gone = [], []
    for at in np.arange(tj.SECOND[1], float(spec.duration_sec), 0.5):
        x, y = view(float(at), tj.swarm(float(at)))
        inside = (x > 0) & (x < width) & (y > 0) & (y < height)
        shares.append(min(float(inside[lead].mean()), float(inside[~lead].mean())))
        jx, jy = view(float(at), tj.jupiter(float(at)))
        if not (0 < jx[0] < width and 0 < jy[0] < height):
            gone.append(float(at))
    if gone:
        errors.append(f"Jupiter leaves the picture at {gone[0]:.1f} s")
    if min(shares) < 0.95:
        errors.append(f"only {min(shares):.0%} of a swarm is in the picture during the answer")
    return errors, {"asteroids": int(lead.size), "years": round(float(yr[-1]), 1),
                    "least_share_in_answer": round(min(shares), 3)}


RIVER_SAME_WAY = 0.90         # share of the drawn river that goes round the galaxy our way
DIPPER_MIN_SPAN = 0.45        # how much of the picture's width the Dipper fills in the answer


def _check_star_river(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """Known directions and speeds hold, the clock is honest, and the Dipper fills the answer."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import star_river as sr

    errors: list[str] = []
    with np.load(truth_path) as z:
        clock = np.asarray(z["river_clock"], dtype=np.float64)
    fps, dur = float(spec.fps), float(spec.duration_sec)
    if np.any(np.diff(clock) < 0.0) or clock[0] >= 0.0 or abs(clock[-1] - sr.LAST_YEARS) > 1.0:
        errors.append("the clock must run forwards, from before today to the last year")
    _t, truth = sr.bake_river(spec, None)
    if abs(truth["river_heading_l_deg"] - 90.0) > 6.0:
        errors.append(f"the Sun heads to longitude {truth['river_heading_l_deg']}, not to Cygnus")
    if truth["river_same_way"] < RIVER_SAME_WAY:
        errors.append(f"only {truth['river_same_way']:.0%} of the river goes our way")
    reveal = float(spec.hook_opening.reveal_u) * dur
    if not sr.CENTURY <= reveal <= sr.CENTURY + 3.0:
        errors.append(f"the answer at {reveal:.1f} s must follow the 100 years ending at {sr.CENTURY} s")
    counter = getattr(spec.hud, "live_counter", None)
    if counter is None or float(counter.u_start) * dur < sr.NOW:
        errors.append(f"the counter must stay hidden until today, at {sr.NOW} s")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def view(at: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, axes = sr.view(rig, at)
        q = (np.atleast_2d(p) - pos) @ axes.T
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        depth = np.maximum(-q[:, 2], 1e-3)
        return 0.5 * width + f * q[:, 0] / depth, 0.5 * height - f * q[:, 1] / depth, -q[:, 2]

    lost = [t for t in np.arange(0.0, sr.ARRIVE[0], 0.25)
            if not (lambda x, y, z: z[0] > 0 and 0 < x[0] < width and 0 < y[0] < height)(
                *view(float(t), np.zeros(3)))]
    if lost:
        errors.append(f"the Sun leaves the picture at {lost[0]:.1f} s")
    pick, spans = sr.stars()["dipper"], []
    for at in np.arange(sr.NOW + 1.5, dur, 0.25):
        x, y, z = view(float(at), sr.places(float(sr.years(at)), pick))
        if not np.all((z > 0) & (x > 0.03 * width) & (x < 0.97 * width)
                      & (y > 0.18 * height) & (y < 0.70 * height)):
            errors.append(f"a Big Dipper star is too near the edge or the text at {at:.1f} s")
            break
        spans.append(float(np.ptp(x)) / width)
    if spans and min(spans[int(-4 * 6):]) < DIPPER_MIN_SPAN:
        errors.append(f"the Dipper fills only {min(spans[-24:]):.0%} of the width in the answer")
    return errors, {"river_stars": truth["river_stars"], "same_way": truth["river_same_way"],
                    "dipper_span": round(min(spans), 3) if spans else 0.0}


def _check_gas_stripping(spec: Any, truth_path: Path, width: int, height: int
                         ) -> tuple[list[str], dict[str, Any]]:
    """A real speed, a tail that fits the picture, and the swarm around its giant at the end."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import norma as nm

    errors: list[str] = []
    with np.load(truth_path) as z:
        myr = np.asarray(z["norma_myr"], dtype=np.float64)
    if np.any(np.diff(myr) <= 0.0) or not 800.0 < myr[-1] < 2000.0:
        errors.append(f"time must run forwards for 0.8 to 2 billion years ({myr[-1]:.0f} million)")
    km_s = float(np.linalg.norm(nm.spiral_speed(0.0))) / nm.KMS
    if abs(km_s - 2010.0) > 60.0:
        errors.append(f"the spiral flies at {km_s:.0f} km/s, not the measured 2,000")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def view(at: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, _aim, right, up, back = rig.evaluate_full(at, nm.camera_lookup)
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        d = np.atleast_2d(p) - np.asarray(pos)
        depth = np.maximum(-(d @ back), 1e-3)
        return 0.5 * width + f * (d @ right) / depth, 0.5 * height - f * (d @ up) / depth

    def inside(at: float, p: np.ndarray) -> np.ndarray:
        x, y = view(at, p)
        return (x > 0) & (x < width) & (y > 0) & (y < height)

    reveal = float(spec.hook_opening.reveal_u) * float(spec.duration_sec)
    lost = [t for t in np.arange(0.0, reveal, 0.25) if not inside(t, nm.camera_lookup("Spiral", t))[0]]
    if lost:
        errors.append(f"the spiral leaves the picture at {lost[0]:.1f} s")
    # At its best moment the tail must fit: 80 kpc of it, as measured.
    t = 21.0
    home, v = nm.camera_lookup("Spiral", t), nm.spiral_speed(float(nm.clock(t)))
    tail = home - np.linspace(0.0, 80.0, 81)[:, None] * v / np.linalg.norm(v)
    seen = float(inside(t, tail).mean())
    x, y = view(t, tail)
    long = float(np.hypot(x[-1] - x[0], y[-1] - y[0])) / height
    if seen < 0.95 or long < 0.35:
        errors.append(f"only {seen:.0%} of the tail is in the picture at {t:.0f} s, {long:.0%} of its height")
    end = float(spec.duration_sec) - 0.1
    crowd = nm.crowd_at(float(nm.clock(end)))
    share = float((inside(end, crowd) & (np.linalg.norm(crowd, axis=1) < 1.0e4)).mean())
    if share < 0.35 or not inside(end, np.zeros(3))[0]:
        errors.append(f"only {share:.0%} of the crowd is in the last picture, or its giant is not")
    return errors, {"speed_km_s": round(km_s), "tail_in_view": round(seen, 3),
                    "tail_height_share": round(long, 3), "crowd_in_last_view": round(share, 3)}


LAPS_LOW_KM = (380.0, 460.0)   # the opening is at the station's real height
LAPS_END_PX = 260.0            # the Earth's drawn radius in the last view, at 1080 wide


def _check_earth_laps(spec: Any, truth_path: Path, width: int, height: int
                      ) -> tuple[list[str], dict[str, Any]]:
    """Real laps and height, a sunrise we can see, and the whole Earth at the end."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import earth_laps as el

    errors, k = [], width / 1080.0
    with np.load(truth_path) as z:
        count = np.asarray(z["laps_sunrises"], dtype=np.float64)
        minute = np.asarray(z["laps_minutes"], dtype=np.float64)
    if np.any(np.diff(minute) <= 0.0) or np.any(np.diff(count) < 0) or np.diff(count).max() > 1:
        errors.append("time must run forwards and sunrises must be counted one by one")
    first = float(minute[np.argmax(count > 0)])
    if minute[-1] - first > 1440.0 or count[-1] != el.SUNRISES:
        errors.append(f"{count[-1]:.0f} sunrises in {(minute[-1] - first) / 60.0:.1f} hours")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def view(at: float, p: np.ndarray, far: bool = False) -> tuple[np.ndarray, float, float, float]:
        pos, _aim, right, up, back = rig.evaluate_full(at, el.camera_lookup)
        pos = np.asarray(pos)
        d = p if far else p - pos
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        depth = max(-float(d @ back), 1e-3)
        return pos, 0.5 * width + f * float(d @ right) / depth, \
            0.5 * height - f * float(d @ up) / depth, f

    low = [(float(np.linalg.norm(view(at, np.zeros(3))[0])) - 1.0) * el.EARTH_KM
           for at in np.arange(0.0, el.SUNRISE_SEC, 0.2)]
    if min(low) < LAPS_LOW_KM[0] or max(low) > LAPS_LOW_KM[1]:
        errors.append(f"the opening flies {min(low):.0f} to {max(low):.0f} km up, not about 420")
    near = min(float(np.linalg.norm(view(at, np.zeros(3))[0]))
               for at in np.arange(0.0, len(count) / float(spec.fps), 0.1))
    if near < 1.05:
        errors.append(f"the camera comes within {near:.3f} Earth radii of the centre")
    for at in np.arange(el.SUNRISE_SEC, len(count) / float(spec.fps), 0.2):
        _p, x, y, _f = view(float(at), el.frame_axes(float(at)) @ el.SUN, far=True)
        if not (0.0 < x < width and 0.0 < y < height):
            errors.append(f"the Sun leaves the picture at {at:.1f} s")
            break
    pos, x, y, f = view((len(count) - 1) / float(spec.fps), np.zeros(3))
    size = f / math.sqrt(max(float(pos @ pos) - 1.0, 0.01))
    if size < LAPS_END_PX * k or not (size < x < width - size and y - size > 340.0 * k
                                      and y + size < height):
        errors.append(f"the Earth must sit whole and large at the end ({size / k:.0f} px)")
    return errors, {"sunrises": int(count[-1]), "opening_km": round(float(np.mean(low)), 1),
                    "earth_px_at_end": round(size, 1)}


GROUND_CLEAR_KM = 0.25    # nearest the camera may come to stretched ground


def _check_ground_flight(spec: Any, truth_path: Path, width: int, height: int
                         ) -> tuple[list[str], dict[str, Any]]:
    """The camera never touches the ground, starts in space and really gets low."""
    from sim_core import ground_film as gf
    from sim_core.ground_flight_render import WORLDS, GroundFlightRenderer

    actor = next(a for a in spec.actors if a.kind == "ground_flight")
    world, errors = WORLDS[actor.world], []
    track = gf.camera_track(spec, actor)
    land = GroundFlightRenderer(world, tuple(actor.sun), 32, 32, samples=1)
    room = np.array([gf.height_over_datum(p, world["radius"]) - max(
        land.height(p[0] + a, p[1] + b) for a, b in ((0, 0), (0.15, 0), (-0.15, 0), (0, 0.15), (0, -0.15)))
        for p in track])
    at = int(np.argmin(room))
    if room[at] < GROUND_CLEAR_KM:
        errors.append(f"the camera is {room[at] * 1000:.0f} m from the ground at {at / float(spec.fps):.1f} s")
    if room[0] < 200.0:
        errors.append("the flight must start in space, at least 200 km up")
    if room[at] > 6.0:
        errors.append(f"the flight never comes low: {room[at]:.1f} km at best")
    with np.load(truth_path) as z:
        below = np.asarray(z["ground_below_rim_km"], dtype=np.float64)
    if len(below) != len(track):
        errors.append("the counter and the film differ in length")
    return errors, {"closest_km": round(float(room[at]), 3), "closest_at_sec": round(at / float(spec.fps), 2),
                    "deepest_km": round(float(below.max()), 2)}


RAIN_CLEAR = 1.08         # nearest the camera may come, in planet radii
RAIN_END_PX = 200.0       # Saturn's drawn radius in the last view, at 1080 wide


def _check_saturn_rain(spec: Any, truth_path: Path, width: int, height: int
                       ) -> tuple[list[str], dict[str, Any]]:
    """The camera stays out of the planet, the counter is right, and the end reads."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import saturn_rain as sr

    fps, errors, k = float(spec.fps), [], width / 1080.0
    with np.load(truth_path) as z:
        tonnes = np.asarray(z["rain_tonnes"], dtype=np.float64)
        left = np.asarray(z["rain_ring_left"], dtype=np.float64)
    t = np.arange(len(tonnes)) / fps
    if np.abs(tonnes - sr.TONNES_PER_SEC * t).max() > 1e-6:
        errors.append("the tonnes counter does not follow the published rate")
    if left[0] != 1.0 or np.any(np.diff(left) > 0.0) or left[-1] > 0.25:
        errors.append("the rings must start whole and be nearly gone at the end")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    near = 1e9
    for at in np.arange(0.0, float(t[-1]), 0.1):
        pos = np.asarray(rig.evaluate_full(float(at), sr.camera_lookup)[0])
        near = min(near, float(np.linalg.norm(pos / [1.0, 1.0, sr.POLAR])))
    if near < RAIN_CLEAR:
        errors.append(f"the camera comes within {near:.2f} planet radii")
    end = float(t[-1])
    pos, _aim, right, up, back = rig.evaluate_full(end, sr.camera_lookup)
    pos = np.asarray(pos)
    f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(end)) * 0.5)
    depth = float(pos @ back)
    size = f / math.sqrt(max(float(pos @ pos) - 1.0, 0.01))
    x = 0.5 * width - f * float(pos @ right) / max(depth, 1e-3)
    y = 0.5 * height + f * float(pos @ up) / max(depth, 1e-3)
    if size < RAIN_END_PX * k:
        errors.append(f"Saturn is only {size / k:.0f} px at the end")
    if not (size < x < width - size and y - size > 340.0 * k and y + size < height):
        errors.append("Saturn must sit whole and clear of the text at the end")
    return errors, {"nearest_radii": round(near, 3), "saturn_px_at_end": round(size, 1)}


NS_STAR_PX = 40.0         # drawn radius of each star as they touch, at 1080 wide
NS_CLOUD_PX = 260.0       # drawn radius of the cloud in the last view


def _check_neutron_stars(spec: Any, truth_path: Path, width: int, height: int
                         ) -> tuple[list[str], dict[str, Any]]:
    """Real laps, both stars in view until they touch, and a full cloud at the end."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import neutron_stars as ns

    fps, errors, k = float(spec.fps), [], width / 1080.0
    with np.load(truth_path) as z:
        sep = np.asarray(z["ns_separation_km"], dtype=np.float64)
        rate = np.asarray(z["ns_laps_per_sec"], dtype=np.float64)
        baked = np.asarray(z["ns_positions"], dtype=np.float64)
    t = np.arange(len(sep)) / fps
    before = t <= ns.TOUCH_SEC
    if np.any(np.diff(sep[before]) >= 0.0) or np.any(np.diff(rate[before]) <= 0.0):
        errors.append("the stars must draw closer and circle faster until they touch")
    apart = np.linalg.norm(baked[:, 0] - baked[:, 1], axis=1) * ns.UNIT_KM
    if np.abs(apart - sep)[before].max() > 1e-3:
        errors.append("the drawn distance is not the real one")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)

    def seen(at: float, p: np.ndarray, r: float) -> tuple[float, float, float, float]:
        pos, _aim, right, up, back = rig.evaluate_full(at, ns.camera_lookup)
        d = p - np.asarray(pos)
        depth = max(-float(d @ back), 1e-3)
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(at)) * 0.5)
        return (0.5 * width + f * float(d @ right) / depth,
                0.5 * height - f * float(d @ up) / depth, depth, f * r / depth)

    for at in np.arange(0.0, ns.TOUCH_SEC, 0.1):
        for p in ns.stars(float(at)):
            x, y, _d, r = seen(float(at), p, ns.STAR_R)
            if not (r < x < width - r and r < y < height - r):
                errors.append(f"a star leaves the picture at {at:.1f} s")
            elif y - r < 340.0 * k and x - r < 940.0 * k:
                errors.append(f"a star covers the caption at {at:.1f} s")
            else:
                continue
            break
        if errors:
            break
    touch = seen(ns.TOUCH_SEC, np.zeros(3), ns.STAR_R)[3]
    if touch < NS_STAR_PX * k:
        errors.append(f"the stars are only {touch / k:.0f} px as they touch")
    end = float(t[-1])
    cloud = seen(end, np.zeros(3), 0.6 * float(ns.growth(end)))[3]
    if cloud < NS_CLOUD_PX * k:
        errors.append(f"the cloud is only {cloud / k:.0f} px at the end")
    return errors, {"laps_shown": round(ns.LAPS, 1), "star_px_at_touch": round(touch, 1),
                    "cloud_px_at_end": round(cloud, 1)}


BITES_MIN = 2             # it is a film about something that repeats
BITES_STAR_PX = 45.0      # drawn radius of the star at each bite, at 1080 wide
BITES_FINAL_HOLE_PX = 60.0


def _check_repeat_bites(spec: Any, truth_path: Path, width: int, height: int
                        ) -> tuple[list[str], dict[str, Any]]:
    """The star on its orbit, every bite in clear view, and an honest countdown."""
    from sim_core import repeat_bites as rb

    actor = next(a for a in spec.actors if a.kind == "repeat_bites")
    fps, end, errors, k = float(spec.fps), float(spec.duration_sec), [], width / 1080.0
    with np.load(truth_path) as z:
        tau = np.asarray(z["bites_tau"], dtype=np.float64)
        days = np.asarray(z["bites_days"], dtype=np.float64)
        baked = np.asarray(z["bites_positions"], dtype=np.float64)
    if np.any(np.diff(tau) <= 0.0):
        errors.append("the clock must always move forward")
    if np.abs(baked[:, 0] - rb.star(tau)[0]).max() > 1e-3:
        errors.append("the baked star is off its orbit")
    if np.abs(days - np.round(rb.days_to_bite(tau))).max() > 0.5:
        errors.append("the countdown does not match the star's orbit")
    bites = rb.bite_times(actor, end)
    if len(bites) < BITES_MIN:
        errors.append(f"only {len(bites)} close passes are shown (need {BITES_MIN})")

    tr = rb.screen_track(spec, actor, width, height)
    x, y, depth, t = tr["x"], tr["y"], tr["z"], np.arange(len(tau)) / fps
    r_star = tr["f"] * rb.STAR_R / np.maximum(depth[:, 0], 1e-3)
    r_hole = tr["f"] * math.sqrt(27.0) / np.maximum(depth[:, 1], 1e-3)
    inside = (depth > 1.0) & (x > 0) & (x < width) & (y > 0) & (y < height)
    if not inside[:, 1].all():
        errors.append(f"the black hole leaves the picture at {t[~inside[:, 1]][0]:.1f} s")
    smallest = float("inf")
    for b in bites:
        near = np.abs(t - b) <= 1.0
        if not inside[near].all():
            errors.append(f"the star or the hole is out of view at the bite at {b:.1f} s")
        smallest = min(smallest, float(r_star[near].min()))
    if smallest < BITES_STAR_PX * k:
        errors.append(f"the star is only {smallest / k:.0f} px at a bite (need "
                      f"{BITES_STAR_PX:.0f})")
    # Caption area at 1080x1920.
    for name, i, r in (("star", 0, r_star), ("black hole", 1, r_hole)):
        hit = inside[:, i] & (y[:, i] - r < 340.0 * k) & (x[:, i] - r < 940.0 * k)
        if hit.any():
            errors.append(f"the {name} covers the caption at {t[hit][0]:.1f} s")
    if r_hole[-1] < BITES_FINAL_HOLE_PX * k:
        errors.append(f"the black hole is only {r_hole[-1] / k:.0f} px at the end")
    return errors, {"bite_seconds": [round(float(b), 2) for b in bites],
                    "smallest_star_at_bite_px": round(smallest, 1),
                    "final_hole_px": round(float(r_hole[-1]), 1)}


def _check_torn_star(spec: Any, truth_path: Path, width: int, height: int
                     ) -> tuple[list[str], dict[str, Any]]:
    """A clear opening star, an honest half-and-half split and a full ending."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core import torn_star as ts

    actor = next(a for a in spec.actors if a.kind == "torn_star")
    fps, errors = float(spec.fps), []
    with np.load(truth_path) as z:
        tau = np.asarray(z["tde_tau"], dtype=np.float64)
        baked = np.asarray(z["tde_positions"], dtype=np.float64)
    if np.any(np.diff(tau) <= 0.0):
        errors.append("the clock must always move forward")
    off = float(np.abs(baked[:, 0] - ts.centre(tau)).max())
    if off > 1e-3:
        errors.append(f"the baked star is {off:.3g} units off its orbit")
    if not ts.TIDAL_M > 2.0 * ts.RG_M or not ts.R_PERI > 4.0:
        errors.append("the star must break, and pass, outside the horizon")

    tr = ts.screen_track(spec, actor, width, height)
    x, y, depth = tr["x"], tr["y"], tr["z"]
    k = width / 1080.0
    t = np.arange(len(x)) / fps
    inside = (depth > 1.0) & (x > 0) & (x < width) & (y > 0) & (y < height)
    opening = t <= TORN_STAR_OPEN_SEC
    lost = int((opening & ~inside[:, 0]).sum())
    if lost:
        errors.append(f"the star is out of frame for {lost} opening frames")
    r = tr["f"] * ts.STAR_R / np.maximum(depth[:, 0], 1e-3)
    # Caption area at 1080x1920.
    hit = opening & (y[:, 0] - r < 340.0 * k) & (x[:, 0] - r < 940.0 * k)
    if hit.any():
        errors.append(f"the star covers the caption at {t[hit][0]:.1f} s")
    early = t <= TORN_STAR_HOLE_SEC
    if (early & ~inside[:, 1]).any():
        errors.append("the dark hole must be on screen from the first frame")

    g = ts.gas(int(actor.particle_count))
    escaping = 100.0 * float((~g["bound"]).mean())
    if abs(escaping - 50.0) > 2.0:
        errors.append(f"{escaping:.1f}% of the gas escapes, not about half")
    hits = g["hit"][g["bound"]]
    end_sec, end_tau = ts.film_clock(actor, float(spec.duration_sec))
    arrived = float((hits < end_tau[-1]).mean())
    if arrived < 0.1:
        errors.append(f"only {arrived:.0%} of the returning gas arrives to make a disc")
    first = float(np.interp(float(np.quantile(hits, 0.001)), end_tau, end_sec))

    # The last view: disc wide enough, escaping gas still in frame.
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    some = slice(0, None, 997)
    free_view, disc_px = 1.0, float("inf")
    for at in np.linspace(float(spec.duration_sec) - TORN_STAR_FINAL_SEC,
                          float(spec.duration_sec) - 1.0 / fps, 5):
        now = float(np.interp(at, end_sec, end_tau))
        pos, _aim, right, up, back = rig.evaluate_full(float(at), ts.camera_lookup(now))
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(float(at))) * 0.5)
        pts, _ = ts.orbit_positions(g, now, some)
        pts = pts[~g["bound"][some]]
        q = (pts - np.asarray(pos)) @ np.stack([right, up, back]).T
        z_cam = -q[:, 2]
        safe = np.maximum(z_cam, 1e-3)
        u, v = 0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe
        seen = (z_cam > 1.0) & (u > 0) & (u < width) & (v > 0) & (v < height)
        free_view = min(free_view, float(seen.mean()))
        hole = -float((-np.asarray(pos)) @ back)
        disc_px = min(disc_px, f * 2.0 * 20.0 / max(hole, 1e-3))
    if free_view < TORN_STAR_FREE_IN_VIEW:
        errors.append(f"only {free_view:.0%} of the escaping gas is in the last view")
    if disc_px < TORN_STAR_DISC_PX * k:
        errors.append(f"the disc is only {disc_px:.0f} px wide in the last view")
    if first > float(spec.duration_sec) - 8.0:
        errors.append("the returning gas arrives too late for the disc to form")
    return errors, {"escaping_percent": round(escaping, 1), "returned_share": round(arrived, 2),
                    "first_return_sec": round(first, 1), "final_disc_px": round(disc_px),
                    "final_escaping_in_view": round(free_view, 2)}


def verify_visibility(
    out_dir: Path | str,
    spec_or_path: Any | Path | str,
    min_hero_px: float = 6.0,
    wide_exempt_dist: float = 100.0,
    ray_steps: int = 40,
    occlusion_tol: float = 0.08,
    lens_mm: float | None = None,
) -> GateB0Result:
    """Verify hero screen size >= 6 px, portrait framing clearance, and sheet sight-line clearance."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    spec = load_spec(spec_or_path) if isinstance(spec_or_path, (Path, str)) else spec_or_path
    manifest_path = out_path / "frame_manifest.json"
    truth_path = out_path / "truth_frames.npz"
    summary_path = out_path / "truth_summary.json"

    for p in (manifest_path, truth_path, summary_path):
        if not p.exists():
            return GateB0Result(passed=False, errors=[f"Gate B0 missing required bake artifact: {p}"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pkg_path = out_path / "scene_package.json"
    scene_package = json.loads(pkg_path.read_text(encoding="utf-8")) if pkg_path.exists() else None
    frames = manifest["frames"]
    n_frames = len(frames)
    width = int(manifest.get("width", spec.resolution[0]))
    height = int(manifest.get("height", spec.resolution[1]))

    cam_spec = spec.camera
    sensor_fit = str(getattr(cam_spec, "sensor_fit", "HORIZONTAL"))
    fov_x_deg = getattr(cam_spec, "fov_x_deg", None)
    if lens_mm is not None:
        eff_lens = float(lens_mm)
    else:
        # Fix 5: v1 portrait specs must be measured at the authored 37.30 deg
        # horizontal FOV (effective lens 53.333), not the widened 61.93 deg.
        eff_lens = resolve_effective_lens_mm(
            float(getattr(cam_spec, "lens_mm", 30.0)),
            sensor_fit,
            fov_x_deg,
            int(width),
            int(height),
            lens_explicit="lens_mm" in getattr(cam_spec, "model_fields_set", set()),
        )
    fov_x_rad, fov_y_rad = compute_fov_xy(
        lens_mm=eff_lens,
        width=width,
        height=height,
        sensor_fit=sensor_fit,
        fov_x_deg=fov_x_deg,
    )
    tan_hx = math.tan(fov_x_rad * 0.5)

    # Determine active target at every frame: hold target on stops AND include transition endpoints
    keyframes = list(cam_spec.keyframes)
    target_per_frame: list[str] = [""] * n_frames
    fps = float(manifest.get("fps", 30.0))
    for f_idx, fr in enumerate(frames):
        t_s = float(fr["t_sec"])
        seg_i = 0
        for k_i in range(len(keyframes) - 1):
            if t_s >= float(keyframes[k_i].t_sec) - 1e-6:
                seg_i = k_i
        if t_s >= float(keyframes[-1].t_sec) - 1e-6:
            tgt = str(keyframes[-1].target)
        elif seg_i + 1 < len(keyframes) and str(keyframes[seg_i].target) == str(keyframes[seg_i + 1].target):
            tgt = str(keyframes[seg_i].target)
        else:
            tgt = ""
        target_per_frame[f_idx] = tgt.lower().removesuffix(" surface")
    # Always inspect exact keyframe timestamps (including single-keyframe stops like t=12.5s)
    for kf in keyframes:
        kf_idx = max(0, min(n_frames - 1, int(round(float(kf.t_sec) * fps))))
        target_per_frame[kf_idx] = str(kf.target).lower().removesuffix(" surface")

    errors: list[str] = []
    warnings: list[str] = []
    # Rig v6 named-shot contract. A reveal shot starts tight on the
    # hero, so bodies outside hero and secondary are allowed off frame
    # until the pullback brings them in: the shot_featured filter keeps
    # the diameter and clipping checks on hero and secondary only (the
    # secondary diameter check is what holds the home anchor readable).
    # The filter must not become a silent pass, so below the hero and
    # secondary anchors are checked against the baked positions
    # (_shot_anchor_resolution, metric shot_anchor_resolved) and the
    # zero-featured error applies to shot films too. Non-hero alias
    # members get no finite/behind-camera check here; reveal framing
    # legitimately starts them off frame.
    shot_errors, shot_metrics_out = check_shot_spec(spec)
    errors.extend(shot_errors)
    if any(getattr(a, "kind", "") == "sun_voyage" for a in spec.actors or []):
        v_errors, v_metrics = _check_sun_voyage(spec, truth_path, width, height)
        errors.extend(v_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **v_metrics})
    if any(getattr(a, "kind", "") == "santa_sled" for a in spec.actors or []):
        n_errors, n_metrics = _check_santa_sled(spec, truth_path, width, height)
        errors.extend(n_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **n_metrics})
    if any(getattr(a, "kind", "") == "well_grid" for a in spec.actors or []):
        w_errors, w_metrics = _check_well_grid(spec, width, height)
        errors.extend(w_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **w_metrics})
    if any(getattr(a, "kind", "") == "kit_scene" for a in spec.actors or []):
        from sim_core.kit_scene import check_scene

        k_errors, k_metrics = check_scene(spec, width, height)
        errors.extend(k_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **k_metrics})
    if any(getattr(a, "kind", "") == "galaxy_merger" for a in spec.actors or []):
        g_errors, g_metrics = _check_galaxy_merger(spec, truth_path, summary, width, height)
        errors.extend(g_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **g_metrics})
    if any(getattr(a, "kind", "") == "star_orbits" for a in spec.actors or []):
        o_errors, o_metrics = _check_star_orbits(spec, truth_path, width, height)
        errors.extend(o_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **o_metrics})
    if any(getattr(a, "kind", "") == "planet_birth" for a in spec.actors or []):
        b_errors, b_metrics = _check_planet_birth(spec, truth_path, width, height)
        errors.extend(b_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **b_metrics})
    if any(getattr(a, "kind", "") == "cosmic_web" for a in spec.actors or []):
        w_errors, w_metrics = _check_cosmic_web(spec, truth_path, width, height)
        errors.extend(w_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **w_metrics})
    if any(getattr(a, "kind", "") == "far_future" for a in spec.actors or []):
        f_errors, f_metrics = _check_far_future(spec, truth_path, width, height)
        errors.extend(f_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **f_metrics})
    if any(getattr(a, "kind", "") == "trojan_swarms" for a in spec.actors or []):
        t_errors, t_metrics = _check_trojan_swarms(spec, truth_path, width, height)
        errors.extend(t_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **t_metrics})
    if any(getattr(a, "kind", "") == "star_river" for a in spec.actors or []):
        s_errors, s_metrics = _check_star_river(spec, truth_path, width, height)
        errors.extend(s_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **s_metrics})
    if any(getattr(a, "kind", "") == "gas_stripping" for a in spec.actors or []):
        g_errors, g_metrics = _check_gas_stripping(spec, truth_path, width, height)
        errors.extend(g_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **g_metrics})
    if any(getattr(a, "kind", "") == "earth_laps" for a in spec.actors or []):
        l_errors, l_metrics = _check_earth_laps(spec, truth_path, width, height)
        errors.extend(l_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **l_metrics})
    if any(getattr(a, "kind", "") == "jupiter_fall" for a in spec.actors or []):
        from sim_core import jupiter_film

        with np.load(truth_path) as z:
            up, warm = (np.asarray(z[f"jupiter_{k}"], dtype=np.float64) for k in ("height_km", "celsius"))
        j_errors, j_metrics = jupiter_film.check(spec, spec.actors[0], up, warm)
        errors.extend(j_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **j_metrics})
    if any(getattr(a, "kind", "") == "storm_flight" for a in spec.actors or []):
        from sim_core import storm_film

        with np.load(truth_path) as z:
            up, glass = (np.asarray(z[f"storm_{k}"], dtype=np.float64) for k in ("height_km", "glass"))
        s_errors, s_metrics = storm_film.check(spec, spec.actors[0], up, glass)
        errors.extend(s_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **s_metrics})
    if any(getattr(a, "kind", "") == "lava_flight" for a in spec.actors or []):
        from sim_core import lava_film

        with np.load(truth_path) as z:
            up = np.asarray(z["lava_height_km"], dtype=np.float64)
        l_errors, l_metrics = lava_film.check(spec, spec.actors[0], up)
        errors.extend(l_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **l_metrics})
    if any(getattr(a, "kind", "") == "ring_flight" for a in spec.actors or []):
        from sim_core import ring_film

        with np.load(truth_path) as z:
            up = np.asarray(z["rings_height_km"], dtype=np.float64)
        r_errors, r_metrics = ring_film.check(spec, spec.actors[0], up)
        errors.extend(r_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **r_metrics})
    if any(getattr(a, "kind", "") == "ground_flight" for a in spec.actors or []):
        g_errors, g_metrics = _check_ground_flight(spec, truth_path, width, height)
        errors.extend(g_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **g_metrics})
    if any(getattr(a, "kind", "") == "saturn_rain" for a in spec.actors or []):
        s_errors, s_metrics = _check_saturn_rain(spec, truth_path, width, height)
        errors.extend(s_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **s_metrics})
    if any(getattr(a, "kind", "") == "neutron_stars" for a in spec.actors or []):
        n_errors, n_metrics = _check_neutron_stars(spec, truth_path, width, height)
        errors.extend(n_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **n_metrics})
    if any(getattr(a, "kind", "") == "repeat_bites" for a in spec.actors or []):
        r_errors, r_metrics = _check_repeat_bites(spec, truth_path, width, height)
        errors.extend(r_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **r_metrics})
    if any(getattr(a, "kind", "") == "torn_star" for a in spec.actors or []):
        s_errors, s_metrics = _check_torn_star(spec, truth_path, width, height)
        errors.extend(s_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **s_metrics})
    if any(getattr(a, "kind", "") == "zoom_ladder" for a in spec.actors or []):
        ladder_errors, ladder_metrics = _check_zoom_ladder(truth_path, summary, width, fps)
        errors.extend(ladder_errors)
        return GateB0Result(passed=not errors, errors=errors, warnings=warnings,
                            metrics={**shot_metrics_out, **ladder_metrics})
    shot = getattr(cam_spec, "shot", None)
    shot_featured: set[str] | None = None
    if shot is not None:
        shot_featured = {str(shot.hero).lower()}
        if shot.secondary:
            shot_featured.add(str(shot.secondary).lower())
    min_diam_px = float("inf")
    occluded_frames = 0
    clipped_frames = 0
    skim_clipped_exempt_frames = 0
    kerr_fall_start_sec = next(
        (float(a.fall.start_sec) for a in getattr(spec, "actors", []) or []
         if getattr(a, "kind", "") == "kerr_black_hole" and a.fall), None)
    has_sheet = (
        str(getattr(spec, "template", "")) in ("gravity_grid", "gravity_sheet", "rogue_well")
        or any(a.get("kind") == "potential_sheet" for a in _v2_actors_list(spec, scene_package))
    )
    # The solid-sheet occlusion ray-march applies only when the sheet is
    # rendered as a surface; a neon wireframe sheet cannot occlude (see
    # _sheet_occludes). Diameter and clipping checks run regardless.
    sheet_occludes = has_sheet and _sheet_occludes(spec, scene_package=scene_package)

    # Read only the truth arrays needed by Gate B0 (avoids decompressing huge unused arrays)
    with np.load(truth_path, allow_pickle=False) as truth:
        positions, radii, min_px_override, aliases, presence = _extract_hero_targets(
            spec, truth, summary, scene_package=scene_package,
            cam_distances=[
                float(np.linalg.norm(np.asarray(
                    fr.get("cam_pos") or (0.0, 0.0, 0.0),
                    dtype=np.float64)))
                for fr in frames],
        )
        if shot is not None:
            anchor_resolved, anchor_errors = _shot_anchor_resolution(shot, positions)
            shot_metrics_out["shot_anchor_resolved"] = anchor_resolved
            errors.extend(anchor_errors)
        truth_view = _TruthView({k: truth[k] for k in truth.files})

        # Ring extent per hero, when the bake states what it draws:
        # a film that draws no rings records 1.0, so the check
        # measures the disc actually on screen. Films without the
        # key keep the old _RING_OUTER_FACTOR behaviour.
        ring_factor: dict[str, float] = {}
        if "body_names" in truth_view.files and "body_ring_outer_factor" in truth_view.files:
            for _i, _n in enumerate([str(n) for n in truth_view["body_names"]]):
                ring_factor[str(_n).lower()] = float(truth_view["body_ring_outer_factor"][_i])
        # Horizon stage discs already carry their drawn extent:
        # the Saturn globe disc plus its separate rings annulus.
        # The ephemeris ring factor would double-count the rings
        # on the globe disc, so the stage cast measures at 1.0.
        for _actor in _v2_actors_list(spec, scene_package):
            if _actor.get("kind") != "horizon_landmark":
                continue
            for _disc in _actor.get("discs") or []:
                ring_factor[str(_disc["body"]).strip().lower()] = 1.0
            _reveal = _actor.get("sun_engulfment_reveal")
            if _reveal:
                ring_factor[
                    str(_reveal.get("body") or "Sun").strip().lower()] = 1.0

        # Keyframe-stop frames per target for the row-extent check. The check
        # applies at SETTLED wide stops only: a row segment opens with a
        # pull-back keyframe at much closer range (the-well-ladder: dist 150
        # at 68 s, settling at 270+), where the row legitimately overflows
        # the frame mid-move. Settled stops are the target's keyframes within
        # 95% of its maximum keyframe distance.
        kf_frames_by_target: dict[str, set[int]] = {}
        _kf_by_target: dict[str, list[tuple[int, float]]] = {}
        for kf in keyframes:
            kf_idx = max(0, min(n_frames - 1, int(round(float(kf.t_sec) * fps))))
            _kf_by_target.setdefault(str(kf.target).lower().removesuffix(" surface"), []).append(
                (kf_idx, float(kf.dist))
            )
        for _tgt, _lst in _kf_by_target.items():
            _dmax = max(d for _, d in _lst)
            kf_frames_by_target[_tgt] = {i for i, d in _lst if d >= 0.95 * _dmax}

        # Batch-collect featured frames, then vectorize projection + sheet occlusion in one NumPy pass.
        # A camera target resolves to itself when it is a body, else to its
        # alias members (Fix 14 coverage); "row" aliases get the horizontal
        # extent check and are NOT wide-shot exempt (the wide row shot is
        # exactly where the full row must fit the portrait frame).
        feat_indices: list[int] = []
        feat_tgts: list[str] = []
        feat_modes: list[str] = []
        feat_wide: list[bool] = []
        feat_body_pos: list[np.ndarray] = []
        feat_radii: list[float] = []
        feat_cam_pos: list[np.ndarray] = []
        feat_cam_tgt: list[np.ndarray] = []
        feat_cam_up: list[np.ndarray | None] = []
        feat_fov_x_deg: list[float | None] = []

        for f_idx, fr in enumerate(frames):
            tgt_key = target_per_frame[f_idx]
            if not tgt_key:
                continue
            if tgt_key in positions:
                members = [(tgt_key, "single")]
            elif tgt_key in aliases:
                member_keys, alias_mode = aliases[tgt_key]
                members = [(k, alias_mode) for k in member_keys if k in positions]
            else:
                continue
            if shot_featured is not None:
                members = [(k, "single") for k, _ in members if k in shot_featured]
            if not members:
                continue
            row_only = all(mode == "row" for _, mode in members)
            if row_only and f_idx not in kf_frames_by_target.get(tgt_key, set()):
                continue
            # Wide shots (cam_dist >= wide_exempt_dist) are exempt
            # from the hero diameter floor and sheet occlusion: a
            # system-wide frame legitimately draws the hero small.
            # They are not exempt from clipping. Skipping wide
            # frames outright checked zero frames on Halley
            # (dist 148..160 for the whole orbit), so the focus
            # target resolved to nothing B0 ever measured.
            wide = not row_only and float(fr.get("cam_dist", 0.0)) >= wide_exempt_dist
            for member_key, mode in members:
                pmask = presence.get(member_key)
                if pmask is not None and not bool(pmask[min(f_idx, len(pmask) - 1)]):
                    continue
                pos_arr = positions[member_key]
                body_pos = pos_arr if pos_arr.ndim == 1 else pos_arr[min(f_idx, len(pos_arr) - 1)]
                feat_indices.append(f_idx)
                feat_tgts.append(member_key)
                feat_modes.append(mode)
                feat_wide.append(wide)
                feat_body_pos.append(body_pos)
                feat_radii.append(float(radii.get(member_key, 0.2)))
                feat_cam_pos.append(np.asarray(fr["cam_pos"], dtype=np.float64))
                feat_cam_tgt.append(np.asarray(fr["cam_target"], dtype=np.float64))
                feat_cam_up.append(np.asarray(fr["cam_up"], dtype=np.float64) if "cam_up" in fr else None)
                _ff = fr.get("cam_fov_x_deg")
                feat_fov_x_deg.append(float(_ff) if _ff else None)

        s_grid = np.linspace(0.05, 0.96, int(ray_steps), dtype=np.float64)
        all_ray_xy: list[np.ndarray] = []
        all_ray_z: list[np.ndarray] = []
        ray_meta: list[tuple[int, str, float]] = []
        wells_cache: dict[int, Any] = {}

        # Precompute sheet wells once when static, or sample moving-well frames at ~2 Hz stride
        static_wells = False
        wells_0, throat_0, _ = (
            _sheet_wells_at_frame(spec, truth_view, summary, 0, scene_package=scene_package)
            if has_sheet
            else ([], None, None)
        )
        if has_sheet and str(getattr(spec, "template", "")) == "rogue_well":
            static_wells = True
        elif has_sheet and "planet_scene_xyz" in truth.files:
            pxyz = truth["planet_scene_xyz"]
            if len(pxyz) <= 1 or np.allclose(pxyz[0], pxyz[-1], atol=1e-9):
                static_wells = True
        elif has_sheet and wells_0:
            v2_sheets = [a for a in _v2_actors_list(spec, scene_package) if a.get("kind") == "potential_sheet"]
            if v2_sheets:
                static_wells = all(
                    (
                        w.get("W_key", f"well_W_{w.get('name', '')}") not in truth.files
                        or np.allclose(truth[w.get("W_key", f"well_W_{w.get('name', '')}")][0], truth[w.get("W_key", f"well_W_{w.get('name', '')}")][-1], atol=1e-9)
                    )
                    for s_a in v2_sheets
                    for w in (s_a.get("wells", []) or [])
                )

        # Vectorized projection across all featured frames
        for k, f_idx in enumerate(feat_indices):
            tgt_key = feat_tgts[k]
            body_pos = feat_body_pos[k]
            r_world = feat_radii[k]
            cam_pos = feat_cam_pos[k]
            cam_tgt = feat_cam_tgt[k]
            cam_up = feat_cam_up[k]

            xr, yu, zb = _camera_basis_from_look(cam_pos, cam_tgt, cam_up)
            # Animated FOV: project through this frame's lens
            # (manifest cam_fov_x_deg), not the static camera FOV.
            _fov_deg = feat_fov_x_deg[k]
            if _fov_deg:
                fov_x_i = math.radians(_fov_deg)
                tan_hx_i = math.tan(fov_x_i * 0.5)
                fov_y_i = 2.0 * math.atan(tan_hx_i * height / width)
            else:
                fov_x_i, fov_y_i, tan_hx_i = fov_x_rad, fov_y_rad, tan_hx
            proj = project_points_numpy(body_pos, cam_pos, xr, yu, zb, fov_x_i, fov_y_i, width, height)
            z_cam = float(proj["z_cam"][0])
            u = float(proj["u"][0])
            v = float(proj["v"][0])

            if z_cam <= 0.0:
                clipped_frames += 1
                if len(errors) < 20:
                    errors.append(f"Frame {f_idx} ({frames[f_idx]['t_sec']:.2f}s): hero '{tgt_key}' behind camera (z_cam={z_cam:.3f})")
                continue

            mode_k = feat_modes[k]
            d_px = (2.0 * r_world / (z_cam * tan_hx_i)) * (width * 0.5)
            r_px = d_px * 0.5
            # Horizontal extent uses the outer-ring radius for ringed planets
            # (Fix 14): Saturn's rings reach 2.35x the body radius, Uranus's 2.15x.
            r_extent_px = r_px * ring_factor.get(tgt_key, _RING_OUTER_FACTOR.get(tgt_key, 1.0))

            if mode_k == "row":
                # Full ladder-row clearance: every row member's disc (with its
                # ring extent) must fit inside the portrait frame horizontally.
                if u - r_extent_px < 0.0 or u + r_extent_px > float(width):
                    clipped_frames += 1
                    if len(errors) < 20:
                        errors.append(
                            f"Frame {f_idx} ({frames[f_idx]['t_sec']:.2f}s): ladder row member '{tgt_key}' "
                            f"outside horizontal frame at u={u:.1f} (extent r={r_extent_px:.1f} px)"
                        )
                continue

            wide_k = feat_wide[k]
            if not wide_k:
                min_diam_px = min(min_diam_px, d_px)
            eff_min_px = float(min_px_override.get(tgt_key, min_hero_px))
            if not wide_k and d_px < eff_min_px:
                if len(errors) < 20:
                    errors.append(
                        f"Frame {f_idx} ({frames[f_idx]['t_sec']:.2f}s): hero '{tgt_key}' diameter {d_px:.2f} px < {eff_min_px} px"
                    )

            if u - r_extent_px < 0.0 or u + r_extent_px > float(width) or v - r_px < 0.0 or v + r_px > float(height):
                # Periapsis skim: the hero disc overfills the frame
                # by design until the reveal pullback, foreground
                # edge in frame, disc centre off it. Presence is
                # honest (drawn from frame 0, Phase 6 target), so
                # clipping is exempt in the skim phase before the
                # u 0.58 reveal point and checked as usual after
                # it, which is what catches a reveal disc clipping
                # an edge. Counted in metrics, never silent. This
                # keeps the old gate's effective check window: the
                # presence mask used to start at u 0.58 and hid
                # the skim frames instead of exempting them.
                if shot is not None \
                        and str(getattr(shot, "preset", "")) == \
                        "periapsis_skim_to_system_reveal" \
                        and f_idx < int(0.58 * n_frames):
                    skim_clipped_exempt_frames += 1
                elif shot is not None \
                        and str(getattr(shot, "preset", "")) == \
                        "hero_crop_pullback" \
                        and f_idx < int(0.36 * n_frames):
                    skim_clipped_exempt_frames += 1
                elif kerr_fall_start_sec is not None and \
                        float(frames[f_idx]["t_sec"]) >= kerr_fall_start_sec:
                    # Falling into the hole: it must outgrow the frame.
                    skim_clipped_exempt_frames += 1
                else:
                    clipped_frames += 1
                    if len(errors) < 20:
                        errors.append(
                            f"Frame {f_idx} ({frames[f_idx]['t_sec']:.2f}s): hero '{tgt_key}' clipped at ({u:.1f}, {v:.1f}, r={r_px:.1f} px)"
                        )

            if sheet_occludes and not wide_k:
                # Sight line runs to the sphere's crown (centre + r * z),
                # not its centre: a body is visible when any part of it is
                # visible, and a body seated in its own funnel always has
                # its centre below the funnel rim plane, so the centre
                # line reported false occlusions on every seated body
                # (the-well-ladder: 1,017 frames). The crown line shares
                # the centre line's xy path and sits at or above it at
                # every sample, so this can only clear false positives;
                # it cannot hide a true occlusion on any other film.
                crown_pos = body_pos + np.array([0.0, 0.0, r_world], dtype=np.float64)
                ray_pts = cam_pos[None, :] + s_grid[:, None] * (crown_pos[None, :] - cam_pos[None, :])
                if static_wells:
                    all_ray_xy.append(ray_pts[:, :2])
                    all_ray_z.append(ray_pts[:, 2])
                    ray_meta.append((f_idx, tgt_key, float(frames[f_idx]["t_sec"])))
                else:
                    # Fix 14: ray-march 100% of featured frames on moving
                    # sheets (the old k % 15 stride sampled only ~2 Hz and
                    # could miss a rim crossing between samples). Each frame's
                    # sight line is still one vectorized NumPy evaluation, and
                    # wells are computed once per frame (cached across the
                    # frame's featured heroes).
                    if f_idx not in wells_cache:
                        wells_cache[f_idx] = _sheet_wells_at_frame(
                            spec, truth_view, summary, f_idx, scene_package=scene_package
                        )
                    wells, throat, _ = wells_cache[f_idx]
                    if wells or throat is not None:
                        z_sheet = _sheet_height_fast(ray_pts[:, :2], wells, throat=throat)
                        min_clear = float(np.min(ray_pts[:, 2] - z_sheet))
                        if min_clear < -float(occlusion_tol):
                            occluded_frames += 1
                            if len(errors) < 20:
                                errors.append(
                                    f"Frame {f_idx} ({frames[f_idx]['t_sec']:.2f}s): funnel rim occludes '{tgt_key}' "
                                    f"by {-min_clear:.3f} scene units"
                                )

        if static_wells and all_ray_xy and (wells_0 or throat_0 is not None):
            batched_xy = np.vstack(all_ray_xy)
            batched_z = np.concatenate(all_ray_z)
            z_sheet_all, _ = evaluate_sheet_height_and_normals(batched_xy, wells_0, throat=throat_0)
            clear_all = (batched_z - z_sheet_all).reshape(len(ray_meta), len(s_grid))
            min_clears = np.min(clear_all, axis=1)
            for idx_m, mc in enumerate(min_clears):
                if mc < -float(occlusion_tol):
                    occluded_frames += 1
                    f_idx, tgt_key, t_s = ray_meta[idx_m]
                    if len(errors) < 20:
                        errors.append(
                            f"Frame {f_idx} ({t_s:.2f}s): funnel rim occludes '{tgt_key}' by {-float(mc):.3f} scene units"
                        )

    # No shot exemption: a named-shot film that features zero frames
    # checked nothing, whatever its shot contract says.
    if int(getattr(spec, "schema_version", 1)) >= 3 and len(feat_indices) == 0:
        errors.append(
            "Gate B0 checked zero featured frames for a schema v3 film; "
            "no hero targets resolved from spec actors"
        )
    if min_diam_px == float("inf"):
        min_diam_px = 0.0

    elapsed = time.perf_counter() - t0
    metrics = {
        "elapsed_sec": round(elapsed, 4),
        # Fix 14: frames_checked counts featured (frame, hero) checks actually
        # performed; the old value reported every manifest frame even when
        # zero heroes were featured (a silent 0-frame pass).
        "frames_checked": len(feat_indices),
        "sheet_occlusion_tested": bool(sheet_occludes),
        "total_frames": n_frames,
        "min_hero_diameter_px": round(min_diam_px, 2),
        "occluded_frames": occluded_frames,
        "clipped_frames": clipped_frames,
        "skim_clipped_exempt_frames": skim_clipped_exempt_frames,
        "fov_x_deg": round(math.degrees(fov_x_rad), 2),
        **shot_metrics_out,
    }
    return GateB0Result(passed=len(errors) == 0, errors=errors, warnings=warnings, metrics=metrics)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate B0 sub-second NumPy visibility verification.")
    parser.add_argument("out_dir", type=Path, help="Film out/ directory containing bake artifacts")
    parser.add_argument("--spec", type=Path, required=True, help="Path to spec.yaml")
    parser.add_argument("--min-hero-px", type=float, default=6.0, help="Minimum featured hero pixel diameter")
    args = parser.parse_args()

    res = verify_visibility(args.out_dir, args.spec, min_hero_px=args.min_hero_px)
    print(
        json.dumps(
            {"passed": res.passed, "errors": res.errors, "warnings": res.warnings, "metrics": res.metrics},
            indent=2,
        )
    )
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
