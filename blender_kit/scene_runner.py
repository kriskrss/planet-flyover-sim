"""Zero-dependency Blender 5.3 composable scene runner reading scene_package.json + truth_frames.npz."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.camera_rigs import (
    apply_camera_pose,
    camera_settings_from_manifest,
    create_camera,
)
from blender_kit.compat_53 import (
    PALETTE_HEX,
    configure_eevee_render,
    hex_to_linear_rgba,
    reset_scene,
    set_material_render_method,
    setup_observatory_world,
    update_motion_blur_for_frame,
    update_scene_frame,
)
from blender_kit.curves_gn import (
    build_arrowhead,
    build_connector_strut,
    build_curve_object,
    build_dashed_circle,
    build_slope_tangent,
    build_swept_area_fan,
    build_synodic_chord_web,
    update_arrowhead,
    update_connector_strut,
    update_curve_points,
    update_slope_tangent,
)
from blender_kit.galaxy_builder import (
    build_particle_points,
    build_point_cloud_starfield,
    set_particle_frame,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    PLANET_TEXTURES,
    make_black_hole_lens_material,
    make_emissive_material,
    make_hero_planet,
    make_regolith_material,
    make_silicone_sheet_material,
    make_star_surface_material,
    make_tapered_trail_material,
    resolve_body_albedo_path,
)
from blender_kit.preview_plan import select_preview_frames
from blender_kit.project_2d import project_world_points, write_screen_anchors
from blender_kit.shard_cli import add_shard_args, resolve_frame_range
from blender_kit.sheet_mesh import create_sheet_object, update_sheet
from blender_kit.starfield_sky import resolve_starfield_exr

_TRAIL_PALETTE = [
    PALETTE_HEX["cyan_wave"],
    PALETTE_HEX["trail_coral"],
    PALETTE_HEX["trail_amber"],
    PALETTE_HEX["core_gold"],
    "#8FB8DE",
    "#A8E6CF",
]

# Rig v6 Phase 1 lighting contract. sun_dir_scene points toward the
# Sun; the declared fallback (+X) is used only when the bake had no
# heliocentric geometry, and is recorded in the scene package.
SUN_FALLBACK_DIRECTION = (1.0, 0.0, 0.0)
SUN_LIGHT_ENERGY = 3.0        # directional SUN, matches template lamps
SUN_POINT_ENERGY = 2500.0     # point light at a drawn Sun body
SUN_FILL_ENERGY = 0.06        # cold bounce fill, terminator stays dark

# Rig v6 Phase 2 wiring. The runner stays zero-dependency (package
# JSON in, no sim_core import), so the Phase 2 constants are mirrored
# here and asserted equal to the schema's in tests. Schema and Gate
# A2 enforce them first; the runner re-checks so a hand-edited
# package cannot smuggle a bright band or cosmetic jets into a render.
MILKY_WAY_BAND_PEAK_LUMA_MAX = 0.045
MILKY_WAY_BAND_RADIUS_UNITS = 950.0   # behind the 900-unit HYG sphere
ACTIVE_JET_BLACK_HOLES = ("M87*", "TON 618")
_JET_NAME_ALIASES = {
    "m87*": "M87*", "m87": "M87*", "messier 87*": "M87*",
    "ton 618": "TON 618", "ton618": "TON 618",
}
# Warm galactic tint, linear RGB before luma normalization.
_BAND_TINT_LINEAR = (1.0, 0.82, 0.62)

# Rig v6 Phase 3 wiring (hero worlds + DEM). Same pattern as
# Phase 2: declarations ride the package look block (actor-level
# declarations sync into look at spec load), defaults are all
# off/neutral so pre-Phase-3 packages render unchanged, and a
# declared feature the builder cannot draw raises instead of
# silently dropping it. Constants mirrored from spec_schema and
# asserted equal in tests.
DEM_SLOPE_GAIN_MAX = 4.0
PHASE3_BOOL_FEATURES = (
    "hero_world_texture",
    "solid_cutaway_walls",
    "aurora_ovals",
    "dipole_loops",
    "magnetopause_bow_edge",
    "solar_wind_streaks",
    "eclipse_umbra_track",
)
PHASE3_FEATURE_ACTOR_KINDS = {
    "solid_cutaway_walls": "interior",
    "aurora_ovals": "magnetosphere",
    "dipole_loops": "magnetosphere",
    "magnetopause_bow_edge": "magnetosphere",
    "solar_wind_streaks": "magnetosphere",
    "eclipse_umbra_track": "eclipse",
}
# Builder kwarg spellings per declared feature, canonical first.
_PHASE3_KWARG_ALIASES = {
    "hero_world_texture": ("hero_world_texture", "hero_texture",
                           "hero_world", "earth_hero_texture"),
    "dem_slope_gain": ("dem_slope_gain", "slope_gain",
                       "normal_slope_gain"),
    "solid_cutaway_walls": ("solid_cutaway_walls", "solid_walls",
                            "cross_section_walls", "cutaway_walls"),
    "aurora_ovals": ("aurora_ovals", "auroral_ovals", "aurora",
                     "show_aurora_ovals", "show_aurora"),
    "dipole_loops": ("dipole_loops", "glowing_dipole_loops",
                     "dipole_field_lines", "field_lines"),
    "magnetopause_bow_edge": ("magnetopause_bow_edge", "bow_edge",
                              "magnetopause_bow", "show_bow_edge"),
    "solar_wind_streaks": ("solar_wind_streaks", "wind_streaks",
                           "solar_wind", "show_solar_wind_streaks"),
    "aurora_oval_lat_deg": ("aurora_oval_lat_deg", "oval_lat_deg",
                            "auroral_oval_lat_deg"),
    "eclipse_umbra_track": ("eclipse_umbra_track", "umbra_track",
                            "umbra_ground_track", "ground_track",
                            "show_umbra_track"),
}


# Rig v6 Phase 4 wiring (pulsar perturber + Geminids). Same pattern
# as Phase 2/3: declarations ride the package look block, defaults
# off so pre-Phase-4 packages render unchanged, and a declared
# feature with no body to draw on raises instead of silently
# dropping it. earth_night_lights is drawn by the Earth hero
# material's night map (masked to the dark side); the runner's job
# is to refuse a package where that map would not appear (no Earth
# body, or schematic_matte, which builds Earth without night
# lights). pulsar_beams draws the two emission cones here.
PHASE4_BOOL_FEATURES = ("earth_night_lights", "pulsar_beams")
PULSAR_BEAM_TILT_DEG = 35.0
PULSAR_BEAM_LENGTH_RADII = 6.0
PULSAR_BEAM_HALF_ANGLE_DEG = 12.0


def _normalize_bh_name(name: Any) -> str:
    text = " ".join(str(name).strip().split())
    return _JET_NAME_ALIASES.get(text.lower(), text)


# Scale-journey rung visibility (staging fix, Dec 16, 2026). Rungs
# sit concentric at the origin, so a large opaque rung drawn early
# encloses every smaller rung and the camera can sit inside its
# shell: the ghost Sun (drawn radius 7.108, corona shell 1.45x =
# 10.31 units) was visible from frame 0 of star-types-ladder with
# the camera at 10.06 units, inside the corona, hiding the Crab
# Pulsar disc the opening card and the Gate B0 secondary name.
# Sagittarius A* did the same to Gaia BH2 on the black-hole ladder.
# Ghost rungs (first rung, home reference, Sgr A*) therefore enter
# only at their own beat and stay as the reference frame after it;
# they are never drawn before it, where they would enclose the
# current rung. Shell factors mirror the builders: star corona
# 1.45x R (materials.CORONA_RADIUS_FACTOR), black-hole disc outer
# edge 4.5 r_s with the shadow drawn at 2.598 r_s, galaxy disc
# radius. Opaque factors are what hides a smaller concentric rung:
# star photosphere and black-hole shadow at 1.0x R; a galaxy rung
# is a point cloud plus a faint veil, so it occludes nothing and
# its ghost stays visible all film as before. Mirrored constants
# are asserted against materials/morphology in tests.
SCALE_JOURNEY_SHELL_FACTOR = {
    "stars": 1.45,
    "black_holes": 4.5 / (3.0 * math.sqrt(3.0) / 2.0),
    "galaxies": 1.0,
    "planets": 1.15,
    "moons": 1.0,
    "nebulae": 1.0,
}
SCALE_JOURNEY_OPAQUE_FACTOR = {
    "stars": 1.0,
    "black_holes": 1.0,
    "galaxies": 0.0,
    "planets": 1.0,
    "moons": 1.0,
    "nebulae": 0.0,
}
# Last rung engulf entry, as a fraction of the film. TON 618 and
# Stephenson 2-18 enter here, ahead of their sequence segment.
SCALE_JOURNEY_LAST_RUNG_U = 0.58


def _normalize_rung_label(name: Any) -> str:
    text = " ".join(str(name).strip().upper().split())
    # Beat cards name the home rung "EARTH, HOME"; the rung is Earth.
    if text.endswith(", HOME"):
        text = text[: -len(", HOME")]
    return text


def scale_journey_rung_intervals(
    names: list[Any],
    radii: list[float],
    is_home: list[Any],
    ladder: str,
    n_frames: int,
    cam_distances: list[float] | None = None,
    featured_cards: list[tuple[Any, float]] | None = None,
    phase6_target: Any = None,
    staging: str = "concentric",
) -> list[list[tuple[int, int]]]:
    """Visible frame intervals per scale-journey rung.

    Single source for the runner's hide_render keyframes, the
    static anchors it writes, and Gate B0's presence masks
    (verify.verify_visibility imports this), so the gate measures
    the disc actually drawn, when it is drawn.

    Non-ghost rungs keep the sequence windows: a middle rung owns
    its segment plus the next, the last rung enters at
    SCALE_JOURNEY_LAST_RUNG_U. A ghost rung (first rung, home
    reference, Sagittarius A*) enters at its beat, the earlier of
    its sequence segment and a card whose header names it, and
    stays to the end as the reference frame. Before its beat an
    opaque ghost would enclose the current rung, so it is hidden.
    A ghost is also hidden on any frame where the camera sits
    inside its shell (corona / disc / galaxy disc extent), and,
    after its own segment, on frames where the sequence has moved
    to a smaller rung it would again enclose. The Phase 6 target
    is exempt: a single-subject strands film shows its hole from
    frame 0, camera skim inside the shell included, by design,
    and builds no other rung, so every other interval is empty.

    cam_distances is the per-frame camera distance to the origin
    (rungs are concentric there); pass it whenever it is known,
    the shell check is skipped without it. featured_cards is a
    list of (card header, u_start) pairs from the package or spec
    HUD cards.
    """
    n_rungs = max(len(names), 1)
    n_frames = max(int(n_frames), 1)
    shell_factor = SCALE_JOURNEY_SHELL_FACTOR.get(str(ladder), 1.0)
    opaque_factor = SCALE_JOURNEY_OPAQUE_FACTOR.get(str(ladder), 1.0)
    card_start: dict[str, int] = {}
    for header, u_start in featured_cards or []:
        label = _normalize_rung_label(header)
        if not label:
            continue
        start = int(float(u_start) * n_frames)
        if label not in card_start or start < card_start[label]:
            card_start[label] = start

    def segment_start(idx: int) -> int:
        return int(idx * n_frames / n_rungs)

    intervals: list[list[tuple[int, int]]] = []
    for idx, name in enumerate(names):
        radius = float(radii[idx]) if idx < len(radii) else 0.0
        is_phase6_target = (
            phase6_target is not None
            and _normalize_bh_name(name)
            == _normalize_bh_name(str(phase6_target)))
        ghost = (
            idx == 0
            or str(name) in ("Sagittarius A*", "Sgr A*")
            or (idx < len(is_home) and bool(is_home[idx])))
        if phase6_target is not None:
            intervals.append(
                [(0, n_frames - 1)] if is_phase6_target else [])
            continue
        if staging == "side_by_side_arc":
            # Arc staging (Rig v7 D8): no rung encloses another.
            # A rung is drawn while the continuous active index
            # a = u * (n - 1) is within 1.05 of it, so adjacent
            # rungs coexist side by side through each handoff and
            # cross-dissolve out as they slide off the arc. The
            # last rung enters at u 0.58 for the engulf reveal.
            if idx == n_rungs - 1:
                start = int(SCALE_JOURNEY_LAST_RUNG_U * n_frames)
                end = n_frames - 1
            else:
                a_lo = max(0.0, idx - 1.05)
                a_hi = min(float(n_rungs - 1), idx + 1.05)
                start = int(a_lo / max(n_rungs - 1, 1) * (n_frames - 1))
                end = int(a_hi / max(n_rungs - 1, 1) * (n_frames - 1))
            intervals.append([(start, end)] if end >= start else [])
            continue
        if not ghost:
            if idx == n_rungs - 1:
                start = int(SCALE_JOURNEY_LAST_RUNG_U * n_frames)
            else:
                start = segment_start(idx)
            end = (
                n_frames - 1 if idx == n_rungs - 1 else min(
                    n_frames - 1,
                    int((idx + 2) * n_frames / n_rungs) - 1))
            intervals.append([(start, end)] if end >= start else [])
            continue
        # Ghost entry beat. A non-occluding ghost (galaxy point
        # cloud) keeps the old all-film frame; an opaque ghost
        # waits for its segment or its named card, whichever
        # comes first, so a card never names an invisible rung
        # and the ghost never encloses the rung before its beat.
        if opaque_factor <= 0.0:
            entry = 0
        else:
            entry = segment_start(idx)
            named = card_start.get(_normalize_rung_label(name))
            if named is not None:
                entry = min(entry, named)
        shell = shell_factor * radius
        visible: list[tuple[int, int]] = []
        run_start: int | None = None
        for frame in range(n_frames):
            seg = min(n_rungs - 1, frame * n_rungs // n_frames)
            seg_radius = (
                float(radii[seg]) if seg < len(radii) else radius)
            shown = frame >= entry
            if shown and opaque_factor > 0.0 and seg > idx \
                    and seg_radius < radius:
                # Sequence moved past the ghost to a smaller rung;
                # the ghost would enclose the current rung again.
                shown = False
            if shown and cam_distances is not None \
                    and frame < len(cam_distances) \
                    and float(cam_distances[frame]) <= shell:
                # Camera inside the ghost's corona/disc shell.
                shown = False
            if shown and run_start is None:
                run_start = frame
            elif not shown and run_start is not None:
                visible.append((run_start, frame - 1))
                run_start = None
        if run_start is not None:
            visible.append((run_start, n_frames - 1))
        intervals.append(visible)
    return intervals



def _dissolve_alpha(frame: int, intervals, fade_frames: int,
                    n_frames: int) -> float:
    """Smoothstep cross-dissolve alpha (Rig v7 D8, 18 frames).

    Mirror of sim_core.scale_journey.cross_dissolve_alpha, kept
    local so the runner stays importable inside Blender. A window
    starting at frame 0 opens at full alpha; a window ending on
    the last frame closes at full alpha.
    """
    def _smooth(t: float) -> float:
        t = min(max(t, 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
    fade = max(int(fade_frames), 1)
    for start, end in intervals:
        if start <= frame <= end:
            alpha = 1.0
            if start > 0:
                alpha = min(alpha, _smooth((frame - start + 1) / fade))
            if end < n_frames - 1:
                alpha = min(alpha, _smooth((end - frame + 1) / fade)
                            if end - start + 1 > fade else 1.0)
            return max(0.0, min(1.0, alpha))
    return 0.0


def _key_rung_dissolve(objects, intervals, fade_frames: int,
                       n_frames: int) -> None:
    """Keyframe shader opacity for one arc rung via an unlinked Value node.

    Materials are duplicated per rung first, so a fade never touches a
    neighbour sharing a builder material, and switched to BLENDED render
    method. On each duplicated material with a linked Material Output
    Surface (and/or Volume), inserts a ``ShaderNodeValue`` named
    ``pf_dissolve_alpha`` driving a ``ShaderNodeMixShader`` between
    ``ShaderNodeBsdfTransparent`` (alpha=0) and the original shader
    (alpha=1) upstream of Material Output. Keyframing this unlinked Value
    node works identically for shaders whose Principled Alpha, Emission
    Strength, or Mix Fac sockets are procedurally linked. Materials with
    neither Surface nor Volume linked are left untouched without error.
    """
    copies: dict[str, Any] = {}
    driven = []  # unlinked pf_dissolve_alpha Value output sockets
    for obj in objects:
        data = getattr(obj, "data", None)
        materials = getattr(data, "materials", None)
        if not materials:
            continue
        for slot_i in range(len(materials)):
            mat = materials[slot_i]
            if mat is None:
                continue
            if mat.name not in copies:
                dup = mat.copy()
                copies[mat.name] = dup
                if hasattr(dup, "surface_render_method"):
                    dup.surface_render_method = "BLENDED"
                elif hasattr(dup, "blend_method"):
                    dup.blend_method = "BLEND"
                # Disable self-overlap so closed spheres fade cleanly from
                # their front surface without back-hemisphere overdraw.
                if hasattr(dup, "use_transparency_overlap"):
                    dup.use_transparency_overlap = False
                if dup.use_nodes and dup.node_tree is not None:
                    nt = dup.node_tree
                    outputs = [
                        n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"
                    ]
                    active_outputs = [
                        n for n in outputs if getattr(n, "is_active_output", False)
                    ]
                    target_outputs = active_outputs or outputs
                    wired_outputs = [
                        out_n
                        for out_n in target_outputs
                        if (
                            ("Surface" in out_n.inputs and out_n.inputs["Surface"].is_linked)
                            or ("Volume" in out_n.inputs and out_n.inputs["Volume"].is_linked)
                        )
                    ]
                    if wired_outputs:
                        alpha_node = nt.nodes.new("ShaderNodeValue")
                        alpha_node.name = "pf_dissolve_alpha"
                        alpha_node.outputs[0].default_value = 1.0
                        for out_n in wired_outputs:
                            surf_in = out_n.inputs.get("Surface")
                            if surf_in is not None and surf_in.is_linked:
                                orig_link = surf_in.links[0]
                                orig_sock = orig_link.from_socket
                                nt.links.remove(orig_link)
                                transp = nt.nodes.new("ShaderNodeBsdfTransparent")
                                transp.name = "pf_dissolve_transparent"
                                mix_sh = nt.nodes.new("ShaderNodeMixShader")
                                mix_sh.name = "pf_dissolve_mix"
                                nt.links.new(alpha_node.outputs[0], mix_sh.inputs["Fac"])
                                nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
                                nt.links.new(orig_sock, mix_sh.inputs[2])
                                nt.links.new(mix_sh.outputs["Shader"], surf_in)
                            vol_in = out_n.inputs.get("Volume")
                            if vol_in is not None and vol_in.is_linked:
                                orig_vlink = vol_in.links[0]
                                orig_vsock = orig_vlink.from_socket
                                nt.links.remove(orig_vlink)
                                vol_mix = nt.nodes.new("ShaderNodeMixShader")
                                vol_mix.name = "pf_dissolve_volume_mix"
                                nt.links.new(alpha_node.outputs[0], vol_mix.inputs["Fac"])
                                # inputs[1] left empty (zero volume at alpha=0)
                                nt.links.new(orig_vsock, vol_mix.inputs[2])
                                nt.links.new(vol_mix.outputs["Shader"], vol_in)
                        driven.append(alpha_node.outputs[0])
            materials[slot_i] = copies[mat.name]
    if not driven or not intervals:
        return
    fade = max(int(fade_frames), 1)
    sample_frames = set()
    for start, end in intervals:
        if start > 0:
            sample_frames.add(start - 1)
        if end < n_frames - 1:
            sample_frames.add(end + 1)
        sample_frames.update((start, end))
        for f in range(start, min(end, start + fade) + 1):
            sample_frames.add(f)
        for f in range(max(start, end - fade), end + 1):
            sample_frames.add(f)
    for frame in sorted(sample_frames):
        alpha = _dissolve_alpha(frame, intervals, fade, n_frames)
        for sock in driven:
            sock.default_value = alpha
            sock.keyframe_insert("default_value", frame=frame)


def _phase2_look_config(look_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validated Phase 2 look declarations from the package.

    Defaults are all off/empty, so pre-Phase-2 packages render
    unchanged. Raises ValueError on a cap or guard violation.
    """
    peak = float(look_cfg.get("milky_way_band_peak_luma", 0.04))
    if not (0.0 < peak <= MILKY_WAY_BAND_PEAK_LUMA_MAX):
        raise ValueError(
            f"look.milky_way_band_peak_luma {peak:g} outside "
            f"(0, {MILKY_WAY_BAND_PEAK_LUMA_MAX:g}] (Rig v6 D2 cap)")
    jets = [_normalize_bh_name(n)
            for n in look_cfg.get("black_hole_jets") or []]
    dust = [_normalize_bh_name(n)
            for n in look_cfg.get("black_hole_dust_torus") or []]
    for field, names in (("black_hole_jets", jets),
                         ("black_hole_dust_torus", dust)):
        bad = [n for n in names if n not in ACTIVE_JET_BLACK_HOLES]
        if bad:
            raise ValueError(
                f"look.{field} names {bad}: jets and dust torus are "
                f"only allowed on the pinned active black holes "
                f"{list(ACTIVE_JET_BLACK_HOLES)} (Rig v6 D6); dormant "
                "black holes and Sgr A* get no jets")
    if jets and not str(look_cfg.get("black_hole_jets_citation") or "").strip():
        raise ValueError(
            "look.black_hole_jets needs look.black_hole_jets_citation "
            "(Rig v6 D6: cited, not decoration)")
    return {
        "milky_way_band": bool(look_cfg.get("milky_way_band", False)),
        "milky_way_band_peak_luma": peak,
        "milky_way_band_width_deg": float(
            look_cfg.get("milky_way_band_width_deg", 12.0)),
        "black_hole_jets": jets,
        "black_hole_dust_torus": dust,
    }


def _band_emission_rgb(peak_luma: float) -> tuple[float, float, float]:
    """Linear RGB whose Rec. 709 luma is exactly peak_luma.

    The band shader multiplies this by a falloff in [0, 1], so the
    rendered band peak luma can never exceed the declared cap.
    """
    r, g, b = _BAND_TINT_LINEAR
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    scale = float(peak_luma) / luma
    return (r * scale, g * scale, b * scale)


def _bh_builder_kwargs(builder: Any, rung_name: str,
                       jets: list[str], dust: list[str]) -> dict[str, Any]:
    """Explicit jets/dust kwargs for morphology.build_black_hole.

    The declaration in look is the only switch: a rung gets jets or
    a dust torus exactly when look names it (already restricted to
    M87* / TON 618). Explicit False matters because the Phase 2
    builder auto-enables both on active objects when the flag is
    None; undeclared films must render as before. A declared jet
    the builder cannot draw raises instead of silently dropping it.
    """
    want = {
        "include_jets": _normalize_bh_name(rung_name) in jets,
        "include_dust_torus": _normalize_bh_name(rung_name) in dust,
    }
    # Older/alternate builder spellings map onto the same switch.
    aliases = {"include_jets": "jets", "include_dust_torus": "dust_torus"}
    params = inspect.signature(builder).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD
                      for p in params.values())
    kwargs: dict[str, Any] = {}
    for key, enabled in want.items():
        if key in params:
            kwargs[key] = enabled
        elif aliases[key] in params:
            kwargs[aliases[key]] = enabled
        elif accepts_any:
            kwargs[key] = enabled
        elif enabled:
            raise RuntimeError(
                f"look declares {key} for {rung_name!r} but "
                "morphology.build_black_hole does not accept it yet; "
                "land the Phase 2 builder before enabling it in a spec")
    if "object_id" in params:
        # Bare pinned name, so the builder's own active guard checks
        # the rung itself, not the aid-prefixed scene object name.
        kwargs["object_id"] = str(rung_name)
    return kwargs


def _phase3_look_config(look_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validated Phase 3 declarations from the package look block.

    Defaults off/neutral, so pre-Phase-3 packages render unchanged.
    Raises ValueError on a non-boolean feature or a slope gain
    outside (0, DEM_SLOPE_GAIN_MAX].
    """
    cfg: dict[str, Any] = {}
    for feature in PHASE3_BOOL_FEATURES:
        value = look_cfg.get(feature, False)
        if not isinstance(value, bool):
            raise ValueError(
                f"look.{feature} must be true or false, got {value!r}")
        cfg[feature] = value
    gain = look_cfg.get("dem_slope_gain", 1.0)
    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        raise ValueError(f"look.dem_slope_gain must be a number, got {gain!r}")
    gain = float(gain)
    if not (0.0 < gain <= DEM_SLOPE_GAIN_MAX):
        raise ValueError(
            f"look.dem_slope_gain {gain:g} outside "
            f"(0, {DEM_SLOPE_GAIN_MAX:g}] (Rig v6 Phase 3 cap)")
    cfg["dem_slope_gain"] = gain
    return cfg


def _phase3_builder_kwargs(builder: Any, features: dict[str, Any],
                           label: str) -> dict[str, Any]:
    """Explicit Phase 3 kwargs for a builder, by declared feature.

    A feature the builder accepts is always passed explicitly, True
    or False, so a builder that auto-enables on None cannot change
    an undeclared film. A declared feature (True, or slope gain
    other than 1.0) the builder cannot draw raises instead of
    silently dropping it; an undeclared one the builder lacks is
    simply omitted, which is the legacy render.
    """
    params = inspect.signature(builder).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD
                      for p in params.values())
    kwargs: dict[str, Any] = {}
    for feature, value in features.items():
        declared = value is True or (
            feature == "dem_slope_gain" and float(value) != 1.0)
        spellings = _PHASE3_KWARG_ALIASES.get(feature, (feature,))
        name = next((s for s in spellings if s in params), None)
        if name is not None:
            kwargs[name] = value
        elif accepts_any:
            kwargs[spellings[0]] = value
        elif declared:
            raise RuntimeError(
                f"{label} declares {feature}={value!r} but "
                f"{getattr(builder, '__name__', builder)} does not "
                "accept it yet; land the Phase 3 builder before "
                "enabling it in a spec")
    return kwargs


def _phase3_actor_features(kind: str, actor: dict[str, Any],
                          phase3_cfg: dict[str, Any]) -> dict[str, Any]:
    """Declared Phase 3 features for one actor branch.

    Package look declarations are the base; an actor record that
    carries its own declaration (newer bake) wins per feature.
    """
    relevant = [f for f in PHASE3_BOOL_FEATURES
                if f == "hero_world_texture"
                or PHASE3_FEATURE_ACTOR_KINDS.get(f) == kind]
    features: dict[str, Any] = {}
    for feature in relevant:
        value = actor.get(feature, phase3_cfg.get(feature, False))
        features[feature] = bool(value)
    gain = actor.get("dem_slope_gain", phase3_cfg.get("dem_slope_gain", 1.0))
    features["dem_slope_gain"] = float(gain)
    return features


def _phase4_look_config(look_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validated Phase 4 declarations from the package look block.

    Defaults off, so pre-Phase-4 packages render unchanged. Raises
    ValueError on a non-boolean feature or pulsar beams declared
    without their citation (D6).
    """
    cfg: dict[str, Any] = {}
    for feature in PHASE4_BOOL_FEATURES:
        value = look_cfg.get(feature, False)
        if not isinstance(value, bool):
            raise ValueError(
                f"look.{feature} must be true or false, got {value!r}")
        cfg[feature] = value
    citation = str(look_cfg.get("pulsar_beams_citation") or "")
    if cfg["pulsar_beams"] and not citation.strip():
        raise ValueError(
            "look.pulsar_beams needs look.pulsar_beams_citation: "
            "beams are cited pulsar physics, not decoration (D6)")
    cfg["pulsar_beams_citation"] = citation
    return cfg

# Rig v6 Phase 6 wiring (POV, script shapes, BH optics, encounters,
# vector field, pulsar beams). Same pattern as Phase 2 to 4:
# declarations ride the package look/scale_map/actor records, the
# runner re-checks the T6 guards so a hand-edited package cannot
# smuggle an engulfing Sun disc or undamped pulsar spin into a
# render, and a declared feature with no actor to draw it raises
# instead of silently dropping it. Constants mirrored from
# spec_schema and asserted equal in tests.
PHASE6_PULSAR_CLOSED_LOOPS = 12
PHASE6_PULSAR_OPEN_LINES = 16
PHASE6_FOREGROUND_CONTEXTS = (
    "planetary_ring", "asteroid_belt", "kuiper_belt",
    "meteor_stream", "tidal_stream", "debris_stream",
)
PHASE6_SCRIPT_SHAPES = (
    "scale_ambiguity_reveal", "existential_physics_question",
    "misconception_flip", "simultaneous_spin_race",
)


def _phase6_config(look_cfg: dict[str, Any],
                   scale_map_cfg: dict[str, Any] | None = None,
                   actors: list[dict[str, Any]] | None = None,
                   fps: int = 30) -> dict[str, Any]:
    """Validated Phase 6 declarations from the package.

    Defaults are all off/empty, so pre-Phase-6 packages render
    unchanged. Raises ValueError on a T6 guard violation.
    """
    look = look_cfg or {}
    scale_map = scale_map_cfg or {}
    phase6 = scale_map.get("phase6") or {}
    if not isinstance(phase6, dict):
        raise ValueError("scale_map.phase6 must be a mapping")
    actors = [a for a in (actors or []) if isinstance(a, dict)]
    cfg: dict[str, Any] = {"phase6": phase6}

    # Black-hole optics (T6.2 spin declared, T6.3 subring baseline
    # is a card wording guard checked at schema/A2; the runner
    # checks the numeric declaration chain).
    spin = look.get("phase6_spin_a_star")
    spin_status = look.get("phase6_spin_status")
    bh_declared = any(look.get(k) for k in (
        "phase6_disc_strands", "phase6_geodesic_orders",
        "phase6_subring_orders_declared", "phase6_lensing_halo"))
    if bh_declared or spin is not None or spin_status is not None:
        if spin is None or not spin_status:
            raise ValueError(
                "Phase 6 black-hole look needs phase6_spin_a_star "
                "and phase6_spin_status declared together (T6.2)")
        if not -1.0 < float(spin) < 1.0:
            raise ValueError(
                f"phase6_spin_a_star {float(spin):g} outside (-1, 1)")
    orders = list(look.get("phase6_geodesic_orders") or [])
    if orders and (len(set(orders)) != len(orders)
                   or any(o not in (0, 1, 2, 3) for o in orders)):
        raise ValueError(
            "phase6_geodesic_orders must be unique values in 0 to "
            f"3, got {orders!r}")
    start_w = look.get("phase6_field_width_start_rs")
    end_w = look.get("phase6_field_width_end_rs")
    if (start_w is None) != (end_w is None):
        raise ValueError(
            "phase6 field widths declare together or not at all")
    if start_w is not None and float(start_w) == float(end_w):
        raise ValueError(
            "phase6 field widths must differ (zoom in or pull back)")
    cfg["black_hole"] = {
        "declared": bool(bh_declared),
        "disc_strands": look.get("phase6_disc_strands"),
        "spin_a_star": float(spin) if spin is not None else None,
        "spin_status": spin_status,
        "lensing_halo": bool(look.get("phase6_lensing_halo")),
        "geodesic_orders": tuple(int(o) for o in orders),
        "subring_orders_declared":
            look.get("phase6_subring_orders_declared"),
    }
    cfg["multi_angle_arcs"] = bool(look.get("phase6_multi_angle_arcs"))

    # Pulsar magnetosphere (T6.6 damped visual spin).
    magnetosphere = bool(look.get("phase6_pulsar_magnetosphere"))
    pulsar: dict[str, Any] = {"declared": magnetosphere}
    if magnetosphere:
        period = look.get("phase6_period_s")
        if period is None or float(period) <= 0:
            raise ValueError(
                "phase6 pulsar magnetosphere needs "
                "phase6_period_s (T6.6)")
        true_hz = 1.0 / float(period)
        visual = look.get("phase6_visual_rev_per_sec")
        if true_hz > 5.0:
            if look.get("phase6_spin_mode") != "damped_visual":
                raise ValueError(
                    f"true spin {true_hz:g} Hz above 5 Hz must "
                    "declare phase6_spin_mode damped_visual (T6.6)")
            if visual is None or float(visual) >= true_hz:
                raise ValueError(
                    "damped visual rate must be declared and "
                    "slower than true spin (T6.6)")
        if visual is not None and float(visual) > float(fps) / 6.0:
            raise ValueError(
                f"visual rate {float(visual):g} rev/s exceeds "
                f"fps/6 at {fps} fps (T6.6)")
        closed = look.get("phase6_closed_loops")
        if closed is not None and int(closed) != \
                PHASE6_PULSAR_CLOSED_LOOPS:
            raise ValueError(
                "phase6_closed_loops must equal the builder-fixed "
                f"{PHASE6_PULSAR_CLOSED_LOOPS}")
        open_lines = look.get("phase6_open_lines")
        if open_lines is not None and int(open_lines) != \
                PHASE6_PULSAR_OPEN_LINES:
            raise ValueError(
                "phase6_open_lines must equal the builder-fixed "
                f"{PHASE6_PULSAR_OPEN_LINES}")
        pulsar.update({
            "period_s": float(period),
            "true_hz": true_hz,
            "alpha_mag_deg": float(
                look.get("phase6_alpha_mag_deg") or 60.0),
            "visual_rev_per_sec": float(visual or 0.40),
            "display_r_lc_star_radii": float(
                look.get("phase6_display_r_lc_star_radii") or 4.0),
            "beam_half_angle_deg": float(
                look.get("phase6_beam_half_angle_deg") or 11.0),
        })
    cfg["pulsar"] = pulsar

    # Declared blocks that need a drawn actor record.
    def _decl(key: str) -> dict[str, Any] | None:
        decl = phase6.get(key)
        if isinstance(decl, dict):
            return decl
        actor = next((a for a in actors if a.get("kind") == key),
                     None)
        return actor.get("declaration") if actor else None

    cfg["limb_foreground"] = _decl("limb_foreground")
    cfg["horizon_landmark"] = _decl("horizon_landmark")
    horizon = cfg["horizon_landmark"]
    if horizon is not None:
        bodies = [str(b) for b in (horizon.get("bodies") or [])]
        if "Sun" in bodies and not horizon.get(
                "sun_engulfment_reveal"):
            raise ValueError(
                "horizon_landmark draws the Sun at lunar distance "
                "without sun_engulfment_reveal; the disc engulfs "
                "the observer (T6.1)")
    parallax = phase6.get("foreground_parallax")
    if isinstance(parallax, dict) and str(
            parallax.get("context") or "") not in \
            PHASE6_FOREGROUND_CONTEXTS:
        raise ValueError(
            "foreground_parallax context must be a ring, belt or "
            f"stream, got {parallax.get('context')!r} (T6.8)")
    cfg["foreground_parallax"] = parallax \
        if isinstance(parallax, dict) else None
    shape = phase6.get("script_shape")
    cfg["script_shape"] = shape if isinstance(shape, dict) else None
    if cfg["script_shape"] is not None:
        name = str(cfg["script_shape"].get("script_shape")
                   or cfg["script_shape"].get("shape") or "")
        if name not in PHASE6_SCRIPT_SHAPES:
            raise ValueError(
                f"script_shape {name!r} is not one of "
                f"{list(PHASE6_SCRIPT_SHAPES)}")
        cfg["script_shape_name"] = name
    return cfg


def _phase6_bh_kwargs(builder: Any, actor: dict[str, Any],
                      rung_name: str,
                      cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase 6 kwargs for morphology.build_black_hole, target rung only.

    The bake actor record names the target rung; every other rung
    renders as before. A declared feature the builder cannot draw
    raises instead of silently dropping it.
    """
    record = actor.get("phase6_black_hole") or {}
    bh = cfg.get("black_hole") or {}
    if not bh.get("declared"):
        return {}
    target = record.get("target_rung")
    if target is not None and _normalize_bh_name(rung_name) != \
            _normalize_bh_name(str(target)):
        return {}
    want = {
        "disc_strands": record.get(
            "disc_strands", bh.get("disc_strands")),
        "lensing_halo": bool(record.get(
            "lensing_halo", bh.get("lensing_halo"))),
        "geodesic_orders": tuple(record.get(
            "geodesic_orders", bh.get("geodesic_orders") or ())),
        "spin_a_star": float(record.get(
            "spin_a_star", bh.get("spin_a_star") or 0.0)),
        "subring_orders_declared": record.get(
            "subring_orders_declared",
            bh.get("subring_orders_declared")),
    }
    params = inspect.signature(builder).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD
                      for p in params.values())
    kwargs: dict[str, Any] = {}
    for key, value in want.items():
        declared = value not in (None, False, (), 0.0)
        if key in params or accepts_any:
            kwargs[key] = value
        elif declared:
            raise RuntimeError(
                f"look declares phase6 {key}={value!r} for "
                f"{rung_name!r} but morphology.build_black_hole "
                "does not accept it yet")
    return kwargs


def _keyframe_visibility_window(obj: Any, start_f: int, end_f: int,
                                n_frames: int) -> None:
    """Hide an object outside [start_f, end_f] film frames."""
    if start_f > 0:
        obj.hide_render = True
        obj.keyframe_insert("hide_render", frame=0)
        obj.hide_render = False
        obj.keyframe_insert("hide_render", frame=int(start_f))
    if end_f < n_frames - 1:
        obj.hide_render = False
        obj.keyframe_insert("hide_render", frame=int(end_f))
        obj.hide_render = True
        obj.keyframe_insert("hide_render", frame=int(end_f) + 1)
    obj.hide_render = start_f > 0


# Per-frame procedural hook (ARCH-03): builders register
# frame_updaters callables (f_idx, ctx) -> None; ctx carries
# cam_pos/cam_target/t_sec/n_frames/fps. This is the lifecycle
# pulsar spin, Kerr strands, billboards, TDE jets, eclipse
# tracking and limb staging ride instead of one-shot statics.
BH_LENS_NAMES = frozenset({
    "black hole", "sgr a*", "sagittarius a*", "m87*", "bh",
    "ton 618", "ton618", "gaia bh1", "gaia bh2", "gaia bh3",
})

# Mirror of sim_core.pulsar_magnetosphere.DEFAULT_ARC_WAYPOINTS
# (runner stays zero-dependency; tests assert the values match).
PULSAR_ARC_WAYPOINTS = (
    (0.00, 14.0, 0.0), (0.30, 14.0, 55.0), (0.44, 78.0, 115.0),
    (0.54, 78.0, 170.0), (0.66, 30.0, 230.0), (0.88, 30.0, 295.0),
    (1.00, 14.0, 360.0),
)


def pulsar_arc_pose(u: float) -> tuple[float, float]:
    """(elevation_deg, azimuth_deg) quintic multi-angle arc."""
    t = min(max(float(u), 0.0), 1.0)
    pts = PULSAR_ARC_WAYPOINTS
    for (u0, e0, a0), (u1, e1, a1) in zip(pts, pts[1:]):
        if t <= u1:
            x = (t - u0) / (u1 - u0) if u1 > u0 else 1.0
            ease = x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
            return e0 + (e1 - e0) * ease, a0 + (a1 - a0) * ease
    return pts[-1][1], pts[-1][2]


def _build_vector_field(aid: str, actor: dict[str, Any],
                        truth_data: dict[str, np.ndarray]) -> list[Any]:
    """PREM gravity arrows and crossing planes from baked arrays.

    Arrows draw as one multi-spline curve (tails to tail plus
    direction times baked length) with a merged cone-head mesh.
    Crossing planes draw as point clouds coloured by potential.
    Missing arrays raise: a declared vector field never drops
    silently.
    """
    import bpy

    meta = actor.get("vector_field") or {}
    tails_key = meta.get("tails_key")
    if not tails_key or tails_key not in truth_data:
        raise RuntimeError(
            f"interior actor {aid} declares vector_field but the "
            "bake carries no arrow tails; re-bake")
    tails = np.asarray(truth_data[tails_key], dtype=np.float64)
    directions = np.asarray(
        truth_data[meta["directions_key"]], dtype=np.float64)
    lengths = np.asarray(
        truth_data[meta["lengths_key"]], dtype=np.float64)
    heads = tails + directions * lengths[:, None]
    mat = make_emissive_material(
        f"Mat_{aid}_VectorField", "#4CC9F0", strength=1.6)
    curve = bpy.data.curves.new(f"{aid}_VectorArrows", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.012
    curve.bevel_resolution = 2
    for tail, head in zip(tails, heads):
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co = (float(tail[0]), float(tail[1]),
                               float(tail[2]), 1.0)
        spline.points[1].co = (float(head[0]), float(head[1]),
                               float(head[2]), 1.0)
    arrows_obj = bpy.data.objects.new(f"{aid}_VectorArrows", curve)
    bpy.context.collection.objects.link(arrows_obj)
    curve.materials.append(mat)
    objects = [arrows_obj]
    # Merged cone heads: one mesh, four-sided cones at each head.
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for head, direction, length in zip(heads, directions, lengths):
        axis = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-12:
            continue
        axis = axis / norm
        helper = np.array([0.0, 0.0, 1.0]) \
            if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        side_a = np.cross(axis, helper)
        side_a /= float(np.linalg.norm(side_a))
        side_b = np.cross(axis, side_a)
        cone_len = max(0.25 * float(length), 0.05)
        cone_rad = 0.35 * cone_len
        base = np.asarray(head) - axis * cone_len
        start = len(verts)
        for sign_a, sign_b in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            point = base + cone_rad * (
                sign_a * side_a + sign_b * side_b)
            verts.append(tuple(float(v) for v in point))
        verts.append(tuple(float(v) for v in head))
        for i in range(4):
            faces.append((start + i, start + (i + 1) % 4,
                          start + 4))
    if verts:
        mesh = bpy.data.meshes.new(f"{aid}_VectorHeads")
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        heads_obj = bpy.data.objects.new(f"{aid}_VectorHeads", mesh)
        bpy.context.collection.objects.link(heads_obj)
        mesh.materials.append(mat)
        objects.append(heads_obj)
    for plane in meta.get("crossing_planes") or []:
        points_key = plane.get("points_key")
        if not points_key or points_key not in truth_data:
            raise RuntimeError(
                f"interior actor {aid} vector_field crossing "
                f"plane {plane.get('name')} has no baked points")
        points = np.asarray(
            truth_data[points_key], dtype=np.float32).reshape(-1, 3)
        potential = np.asarray(
            truth_data[plane["potential_key"]],
            dtype=np.float64).reshape(-1)
        span = float(potential.max() - potential.min()) \
            if len(potential) else 0.0
        frac = (potential - potential.min()) / span \
            if span > 0 else np.zeros(len(points))
        colors = np.ones((len(points), 4), dtype=np.float32)
        colors[:, 0] = 0.25 + 0.75 * frac
        colors[:, 1] = 0.55
        colors[:, 2] = 1.0 - 0.65 * frac
        objects.append(build_point_cloud_starfield(
            name=f"{aid}_Crossing_{plane.get('name')}",
            positions=points,
            radii=np.full(len(points), 0.03, dtype=np.float32),
            colors_linear=colors,
            strengths=np.full(len(points), 0.9, dtype=np.float32),
            subdivisions=1,
        ))
    return objects


def _build_milky_way_band(peak_luma: float, width_deg: float) -> Any:
    """Faint galactic band shell, opt-in only (Rig v6 Phase 2, D2).

    Inside-out sphere behind the HYG starfield. Emission is the
    luma-capped tint times exp(-(lat/width)^2) in object space, so
    the peak sits on the galactic plane at exactly peak_luma and
    falls off smoothly. Tilted so the band crosses the frame
    diagonally instead of hugging the equator.
    """
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=64, ring_count=32,
        radius=MILKY_WAY_BAND_RADIUS_UNITS, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = "MilkyWayBand"
    obj.rotation_euler = (math.radians(63.0), 0.0, math.radians(24.0))
    if hasattr(obj.data, "flip_normals"):
        obj.data.flip_normals()

    mat = bpy.data.materials.new("Mat_MilkyWayBand")
    mat.use_nodes = True
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "MilkyWayBandEmission"
    r, g, b = _band_emission_rgb(peak_luma)
    emit.inputs["Color"].default_value = (r, g, b, 1.0)
    # falloff = exp(-(z / (R * sin(width)))^2) in object space.
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Object"], sep.inputs["Vector"])
    norm = nt.nodes.new("ShaderNodeMath")
    norm.operation = "DIVIDE"
    norm.inputs[1].default_value = (
        MILKY_WAY_BAND_RADIUS_UNITS
        * math.sin(math.radians(max(float(width_deg), 0.1))))
    nt.links.new(sep.outputs["Z"], norm.inputs[0])
    sq = nt.nodes.new("ShaderNodeMath")
    sq.operation = "MULTIPLY"
    nt.links.new(norm.outputs["Value"], sq.inputs[0])
    nt.links.new(norm.outputs["Value"], sq.inputs[1])
    neg = nt.nodes.new("ShaderNodeMath")
    neg.operation = "MULTIPLY"
    neg.inputs[1].default_value = -1.0
    nt.links.new(sq.outputs["Value"], neg.inputs[0])
    falloff = nt.nodes.new("ShaderNodeMath")
    falloff.name = "MilkyWayBandFalloff"
    falloff.operation = "POWER"
    falloff.inputs[0].default_value = math.e
    nt.links.new(neg.outputs["Value"], falloff.inputs[1])
    nt.links.new(falloff.outputs["Value"], emit.inputs["Strength"])
    # Additive transparent blend so the 8K EXR world starfield behind
    # the shell shines through unobstructed while the band glows on top.
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.name = "MilkyWayBandTransparent"
    add_sh = nt.nodes.new("ShaderNodeAddShader")
    add_sh.name = "MilkyWayBandAdd"
    nt.links.new(transp.outputs["BSDF"], add_sh.inputs[0])
    nt.links.new(emit.outputs["Emission"], add_sh.inputs[1])
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])
    set_material_render_method(mat, "BLENDED")
    obj.data.materials.append(mat)
    return obj


def _is_custom_bg_starfield(pkg: dict[str, Any], bg_path: Path | None) -> bool:
    """Return True when bg_stars_hyg.npz is an authored 3D star_field_6d slice.

    The default background starfield (celestial-sphere stars placed on r=900)
    is replaced by the 8K HYG EXR world sky. Only packages that actually
    declare a ``star_field_6d`` actor AND carry a non-celestial-sphere 3D
    ``bg_stars_hyg.npz`` (e.g. ``same-stars-every-night-recut-v6``'s
    galactocentric neighborhood) preserve the point-cloud slice. Films with
    ``star_field_6d`` + ``max_bg_stars: 0`` (e.g. ``voyager-1-and-2-billion-years``)
    and all non-``star_field_6d`` films (even if re-baked over an existing
    ``out/bg_stars_hyg.npz``) use the 8K EXR world sky.
    """
    has_sf6d_actor = any(
        a.get("kind") == "star_field_6d" for a in (pkg.get("actors") or [])
    )
    if not has_sf6d_actor:
        return False
    if bg_path is None or not bg_path.exists():
        return False
    try:
        with np.load(bg_path, allow_pickle=False) as bg:
            if "scene_xyz" not in bg.files or len(bg["scene_xyz"]) == 0:
                return False
            radii = np.linalg.norm(bg["scene_xyz"].astype(np.float64), axis=1)
        # Default far-sphere bakes place every star at R = 900.0 units.
        return bool(np.max(np.abs(radii - 900.0)) > 1.0)
    except Exception:
        return False


def _starfield_enabled_for_package(pkg: dict[str, Any], look_cfg: dict[str, Any]) -> bool:
    """Resolve whether the background starfield is enabled for a scene package."""
    if not bool(look_cfg.get("starfield", True)):
        return False
    lighting = pkg.get("lighting") or {}
    if "starfield" in lighting and not bool(lighting["starfield"]):
        return False
    for actor in pkg.get("actors") or []:
        if actor.get("kind") == "potential_sheet" and str(
            actor.get("palette", "matte_grey")
        ) == "matte_grey":
            return False
    return True


def _setup_look_compositor(scene: Any, look_cfg: dict[str, Any]) -> None:
    """Two-tier Fog Glow bloom plus vignette (Rig v6 Phase 1).

    Tight core tier (default threshold 0.7, strength 0.5) for the Sun /
    bright cores; wide halo tier (0.9 / 0.35) for atmosphere limbs.
    Legacy ``bloom_threshold`` / ``bloom_strength`` in old packages map
    to the core tier. Vignette strength 0.15 darkens corners only and
    preserves alpha.
    """
    import bpy

    core_threshold = float(look_cfg.get(
        "bloom_core_threshold", look_cfg.get("bloom_threshold", 0.7)))
    core_strength = float(look_cfg.get(
        "bloom_core_strength", look_cfg.get("bloom_strength", 0.5)))
    halo_threshold = float(look_cfg.get("bloom_halo_threshold", 0.9))
    halo_strength = float(look_cfg.get("bloom_halo_strength", 0.35))
    vignette_strength = float(look_cfg.get("vignette_strength", 0.15))

    scene.render.use_compositing = True
    scene.render.compositor_device = "GPU"
    nt = bpy.data.node_groups.new("LookCompositorV6", "CompositorNodeTree")
    nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = nt

    rl = nt.nodes.new("CompositorNodeRLayers")
    out = nt.nodes.new("NodeGroupOutput")

    glare_core = nt.nodes.new("CompositorNodeGlare")
    glare_core.name = "BloomCore"
    glare_core.inputs["Type"].default_value = "Fog Glow"
    glare_core.inputs["Quality"].default_value = "High"
    glare_core.inputs["Threshold"].default_value = core_threshold
    glare_core.inputs["Strength"].default_value = core_strength
    glare_core.inputs["Size"].default_value = 0.35
    nt.links.new(rl.outputs["Image"], glare_core.inputs["Image"])

    glare_halo = nt.nodes.new("CompositorNodeGlare")
    glare_halo.name = "BloomHalo"
    glare_halo.inputs["Type"].default_value = "Fog Glow"
    glare_halo.inputs["Quality"].default_value = "Medium"
    glare_halo.inputs["Threshold"].default_value = halo_threshold
    glare_halo.inputs["Strength"].default_value = halo_strength
    glare_halo.inputs["Size"].default_value = 0.80
    nt.links.new(rl.outputs["Image"], glare_halo.inputs["Image"])

    # Core image (base + tight glow) plus halo-only glare, so base
    # pixels are never double-brightened.
    mix_add = nt.nodes.new("ShaderNodeMix")
    mix_add.data_type = "RGBA"
    mix_add.blend_type = "ADD"
    mix_add.inputs[0].default_value = 1.0
    nt.links.new(glare_core.outputs["Image"], mix_add.inputs[6])
    nt.links.new(glare_halo.outputs["Glare"], mix_add.inputs[7])
    image_socket = mix_add.outputs[2]

    if vignette_strength > 0.0:
        ellipse = nt.nodes.new("CompositorNodeEllipseMask")
        ellipse.name = "VignetteMask"
        ellipse.inputs["Position"].default_value = (0.5, 0.5)
        ellipse.inputs["Size"].default_value = (1.35, 1.35)
        ellipse.inputs["Value"].default_value = 1.0
        blur = nt.nodes.new("CompositorNodeBlur")
        blur.inputs["Size"].default_value = (240.0, 240.0)
        nt.links.new(ellipse.outputs["Mask"], blur.inputs["Image"])
        # factor = (1 - strength) + strength * mask
        factor = nt.nodes.new("ShaderNodeMath")
        factor.operation = "MULTIPLY_ADD"
        factor.inputs[1].default_value = vignette_strength
        factor.inputs[2].default_value = 1.0 - vignette_strength
        nt.links.new(blur.outputs["Image"], factor.inputs[0])
        sep = nt.nodes.new("CompositorNodeSeparateColor")
        nt.links.new(image_socket, sep.inputs["Image"])
        combine = nt.nodes.new("CompositorNodeCombineColor")
        for channel in ("Red", "Green", "Blue"):
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(sep.outputs[channel], mul.inputs[0])
            nt.links.new(factor.outputs["Value"], mul.inputs[1])
            nt.links.new(mul.outputs["Value"], combine.inputs[channel])
        nt.links.new(sep.outputs["Alpha"], combine.inputs["Alpha"])
        image_socket = combine.outputs["Image"]

    nt.links.new(image_socket, out.inputs["Image"])


def _sun_dir_array(
    truth_data: dict[str, np.ndarray], pkg: dict[str, Any], n_frames: int,
) -> np.ndarray:
    """Per-frame unit vectors toward the Sun, declared fallback if absent."""
    lighting = pkg.get("lighting", {}) if isinstance(pkg.get("lighting"), dict) else {}
    key = str(lighting.get("sun_dir_key", "sun_dir_scene"))
    fallback = np.asarray(
        lighting.get("sun_fallback_direction", SUN_FALLBACK_DIRECTION), dtype=np.float64)
    if fallback.shape != (3,) or float(np.linalg.norm(fallback)) < 1e-9:
        fallback = np.asarray(SUN_FALLBACK_DIRECTION, dtype=np.float64)
    fallback = fallback / float(np.linalg.norm(fallback))
    arr = truth_data.get(key)
    if arr is None:
        return np.tile(fallback, (n_frames, 1))
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (n_frames, 3):
        return np.tile(fallback, (n_frames, 1))
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    bad = (norms[:, 0] < 1e-9) | ~np.isfinite(arr).all(axis=-1)
    unit = np.where(bad[:, None], fallback[None, :], arr / np.maximum(norms, 1e-12))
    return unit


def _orient_directional_light(light_obj: Any, sun_dir: np.ndarray) -> None:
    """Point a SUN light's -Z emission axis away from the Sun direction."""
    from mathutils import Vector

    light_dir = Vector(tuple(float(-v) for v in sun_dir)).normalized()
    light_obj.rotation_mode = "QUATERNION"
    light_obj.rotation_quaternion = Vector((0.0, 0.0, -1.0)).rotation_difference(light_dir)


def _ensure_sun_lights(
    scene: Any, sun_dir0: np.ndarray, sun_obj: Any | None,
    force_directional: bool = False,
) -> tuple[Any, Any]:
    """Always create SunLight plus a cold fill (Rig v6 Phase 1).

    With a drawn Sun body the key light is a point light parented to
    it, so every body gets its true heliocentric direction. Without
    one it is a directional SUN oriented from the baked
    ``sun_dir_scene`` (declared fallback when the bake had none) --
    Saturn, Europa, and Earth are never left unlit again.
    """
    import bpy

    if sun_obj is not None and not force_directional:
        ldata = bpy.data.lights.new(name="SunLight", type="POINT")
        ldata.energy = SUN_POINT_ENERGY
        sun_light = bpy.data.objects.new(name="SunLight", object_data=ldata)
        scene.collection.objects.link(sun_light)
        sun_light.parent = sun_obj
        sun_light.location = (0.0, 0.0, 0.0)
    else:
        ldata = bpy.data.lights.new(name="SunLight", type="SUN")
        ldata.energy = SUN_LIGHT_ENERGY
        sun_light = bpy.data.objects.new(name="SunLight", object_data=ldata)
        scene.collection.objects.link(sun_light)
        _orient_directional_light(sun_light, sun_dir0)

    fill_data = bpy.data.lights.new(name="SunFill", type="SUN")
    fill_data.energy = SUN_FILL_ENERGY
    fill_data.color = (0.65, 0.78, 1.0)
    fill = bpy.data.objects.new(name="SunFill", object_data=fill_data)
    scene.collection.objects.link(fill)
    _orient_directional_light(fill, -np.asarray(sun_dir0, dtype=np.float64))
    return sun_light, fill


def _ensure_body_key_lights(scene: Any, sun_light: Any,
                            bodies: dict[str, Any]) -> dict[str, Any]:
    """One directional key light per planet, for films that draw the Sun.

    Compressed display distances make a single point light burn out the
    inner planets and leave the outer ones black. Light linking gives
    every body its true sunward direction at the same exposure. Bodies
    shadow only themselves (rings included): at display scale an inner
    planet would cast false eclipses on the outer ones. The point light
    stays for everything else.
    """
    import bpy

    def tree(obj):
        return [obj, *obj.children_recursive]

    handled = bpy.data.collections.new("KeyLightHandled")
    for obj in bodies.values():
        for part in tree(obj):
            handled.objects.link(part)
    for entry in handled.collection_objects:
        entry.light_linking.link_state = "EXCLUDE"
    sun_light.light_linking.receiver_collection = handled

    lights = {}
    for name, obj in bodies.items():
        receivers = bpy.data.collections.new(f"KeyLight_{name}")
        for part in tree(obj):
            receivers.objects.link(part)
        ldata = bpy.data.lights.new(name=f"KeyLight_{name}", type="SUN")
        ldata.energy = SUN_LIGHT_ENERGY
        light = bpy.data.objects.new(name=f"KeyLight_{name}", object_data=ldata)
        scene.collection.objects.link(light)
        light.light_linking.receiver_collection = receivers
        light.light_linking.blocker_collection = receivers
        lights[name] = light
    return lights


def _build_body_object(
    name: str,
    radius: float,
    location: tuple[float, float, float],
    color_hex: str | None = None,
    surface_style: str = "observatory_physical",
    textures_dir: Path | None = None,
    actor_kind: str = "",
    sun_direction: tuple[float, float, float] | None = None,
    ambient_emission: float = 0.01,
    phase3_cfg: dict[str, Any] | None = None,
    is_spacecraft: bool = False,
) -> Any:
    import bpy

    known = {k.lower(): k for k in PLANET_TEXTURES}
    low = name.strip().lower()
    if low in known:
        cfg = phase3_cfg or {}
        # Hero texture / DEM slope gain ride the same declaration
        # path as the Phase 3 actors; undeclared stays explicit
        # False / 1.0 where the builder accepts it.
        hero_kwargs = _phase3_builder_kwargs(
            make_hero_planet,
            {"hero_world_texture": bool(cfg.get("hero_world_texture", False)),
             "dem_slope_gain": float(cfg.get("dem_slope_gain", 1.0))},
            f"hero body {name}")
        obj = make_hero_planet(
            name,
            radius=float(radius),
            location=location,
            textures_dir=textures_dir,
            segments=40,
            rings=24,
            surface_style=surface_style,
            sun_direction=sun_direction if surface_style == "observatory_physical" else None,
            ambient_emission=float(ambient_emission),
            **hero_kwargs,
        )
        # Rig v7: moon-stack and V6 checks assert the central body
        # is the textured hero (atmosphere rim + rings included),
        # not a flat fill sphere sharing the swarm tint.
        obj["pf_textured_hero"] = True
        return obj

    if surface_style == "observatory_physical" and low in BH_LENS_NAMES:
        bpy.ops.mesh.primitive_circle_add(
            vertices=64,
            radius=float(radius),
            fill_type="NGON",
            location=location,
        )
        obj = bpy.context.active_object
        obj.name = name
        obj["bh_lens"] = True
        obj.data.materials.append(make_black_hole_lens_material(f"Mat_{name}_Lens"))
        return obj

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32,
        ring_count=16,
        radius=float(radius),
        location=location,
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if surface_style == "observatory_physical" and is_spacecraft:
        # Spacecraft markers are hardware, not stars: a saturated
        # emissive disc in the declared colour at moderate strength
        # stays readable against the Sun disc and its halo, where a
        # pale star-surface disc camouflages (V6).
        obj.data.materials.append(make_emissive_material(
            f"Mat_{name}_Craft", color_hex or PALETTE_HEX["core_gold"],
            strength=0.55))
    elif surface_style == "observatory_physical" and actor_kind == "star_field_6d":
        # No explicit strength: the material's display exposure
        # band (materials.star_hdr_strength, 0.85..1.45) applies.
        # The old explicit 5.0 predated the band and clipped these
        # discs to white under AgX plus bloom, same-stars recut
        # included.
        obj.data.materials.append(make_star_surface_material(f"Mat_{name}_Star", teff_k=5778.0))
    elif surface_style == "observatory_physical":
        obj.data.materials.append(make_regolith_material(
            f"Mat_{name}_Regolith", color_hex=color_hex or "#8A8378",
            ambient_emission=float(ambient_emission)))
    else:
        obj.data.materials.append(
            make_emissive_material(f"Mat_{name}", color_hex or PALETTE_HEX["core_gold"], strength=3.5)
        )
    return obj


def _make_translucent_emissive_material(name: str, color_hex: str, alpha: float = 0.35, strength: float = 1.2) -> Any:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
    emit.inputs["Strength"].default_value = float(strength)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = float(max(0.0, min(1.0, alpha)))
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    set_material_render_method(mat, "BLENDED")
    return mat


def _set_translucent_alpha(mat: Any, alpha: float) -> None:
    """Set the mix factor of a _make_translucent_emissive_material."""
    if mat is None or not getattr(mat, "use_nodes", False):
        return
    for node in mat.node_tree.nodes:
        if node.type == "MIX_SHADER":
            node.inputs["Fac"].default_value = float(
                max(0.0, min(1.0, alpha)))
            return


def _build_pulsar_beams(body_obj: Any, radius: float, name: str) -> list[Any]:
    """Two opposed emission cones parented to the pulsar body.

    The magnetic axis is tilted PULSAR_BEAM_TILT_DEG from the spin
    axis (the lighthouse geometry); cone length and half-angle are
    schematic display values declared in the film's SCRIPT.md, the
    existence and opposed-cone shape are the cited physics. Cones
    are children of the body object, so the per-frame body track
    carries them with no extra keyframing.
    """
    import bpy

    length = float(radius) * PULSAR_BEAM_LENGTH_RADII
    base_radius = length * math.tan(
        math.radians(PULSAR_BEAM_HALF_ANGLE_DEG))
    mat = _make_translucent_emissive_material(
        f"Mat_{name}_Beam", "#A8E6CF", alpha=0.30, strength=1.6)
    tilt = math.radians(PULSAR_BEAM_TILT_DEG)
    beams = []
    for sign, suffix in ((1.0, "BeamA"), (-1.0, "BeamB")):
        bpy.ops.mesh.primitive_cone_add(
            vertices=24,
            radius1=base_radius,
            radius2=0.0,
            depth=length,
            location=tuple(body_obj.location),
        )
        cone = bpy.context.active_object
        cone.name = f"{name}_{suffix}"
        cone.data.materials.append(mat)
        # Cone apex (+Z end, radius2) sits at the star: flip the
        # cone so it opens away from the body along the tilted
        # magnetic axis, then parent with a local offset of half
        # the length along that axis.
        cone.parent = body_obj
        axis = (0.0, -math.sin(tilt) * sign, math.cos(tilt) * sign)
        cone.location = tuple(0.5 * length * a for a in axis)
        cone.rotation_euler = (
            math.pi + tilt if sign > 0 else tilt, 0.0, 0.0)
        beams.append(cone)
    return beams


def _build_wire_sphere(name: str, radius: float, color_hex: str) -> Any:
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=float(radius), location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    mod = obj.modifiers.new("Wireframe", "WIREFRAME")
    mod.thickness = 0.015
    mod.use_replace = True
    obj.data.materials.append(make_emissive_material(f"Mat_{name}", color_hex, strength=0.9))
    return obj


def merge_frame_anchors(pts_map, rad_map, static_anchors,
                        f_idx: int, hidden_names=(),
                        meta_map=None) -> None:
    """Merge static stage anchors into one frame's anchor maps.

    A body whose ephemeris track is hidden (horizon landmark cast,
    limb Sun/Moon) must not anchor labels or the home pin: the
    drawn object is the stage disc, in its visibility window only.
    Hidden names are dropped from the body-track entries first, so
    a static anchor with the same name fills its window and
    nothing anchors outside it. Without this the stage anchors
    were shadowed by the hidden tracks and the pin labelled a
    body that is not drawn (Spark closure Dec 16, 2026).
    """
    hidden = {str(n).strip().lower() for n in hidden_names}
    for name in list(pts_map):
        if name.strip().lower() in hidden:
            del pts_map[name]
            rad_map.pop(name, None)
            if meta_map is not None:
                meta_map.pop(name, None)
    for sa in static_anchors:
        if sa["start_f"] <= f_idx <= sa["end_f"] \
                and sa["name"] not in pts_map:
            # Arc-staged rungs move: pos_fn gives the baked scene
            # position at this frame (Rig v7 D8).
            _pos = sa["pos_fn"](f_idx) if sa.get("pos_fn") \
                else sa.get("pos") or (0.0, 0.0, 0.0)
            pts_map[sa["name"]] = np.asarray(_pos, dtype=np.float64)
            rad_map[sa["name"]] = float(sa["radius"])
            if meta_map is not None and sa.get("meta"):
                merged = dict(sa["meta"])
                merged.update(meta_map.get(sa["name"]) or {})
                meta_map[sa["name"]] = merged


def _anchor_meta_for_body(name: str) -> dict[str, Any]:
    """V7 visual-bar metadata for a drawn body anchor.

    Textured planets/moons are worlds (V3 surface_std, V6 Neptune
    Guard, no halo gate); the Sun and pulsar/BH-named bodies are
    emissive plasma (V3 gradient, V4 halo, V5 punch). Everything
    else is a shell: structure and halo are judged, surface
    texture is not claimed.
    """
    low = str(name).strip().lower()
    known = {k.lower() for k in PLANET_TEXTURES}
    if low in known and low != "sun":
        return {"visual_kind": "world", "emissive": False,
                "featured": True, "visual_radius_scale": 1.0}
    if low == "sun" or "pulsar" in low or "black hole" in low:
        return {"visual_kind": "plasma", "emissive": True,
                "featured": True, "visual_radius_scale": 1.0}
    return {"visual_kind": "shell", "emissive": True,
            "featured": True, "visual_radius_scale": 1.0}


def render_scene_package(
    package_path: Path | None,
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
    frame_start: int | None = None,
    frame_end: int | None = None,
    anchors_out: Path | None = None,
    spec_path: Path | None = None,
) -> Path:
    """Build and render a composable v2 scene strictly from scene_package.json and truth_frames.npz."""
    from mathutils import Matrix, Quaternion, Vector

    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_p = package_path
    if pkg_p is None:
        for cand in (out_dir / "scene_package.json", truth_path.parent / "scene_package.json"):
            if cand.exists():
                pkg_p = cand
                break
    if pkg_p is None or not pkg_p.exists():
        raise FileNotFoundError("Missing scene_package.json for scene_runner")

    pkg = json.loads(pkg_p.read_text(encoding="utf-8"))
    m_path = manifest_path if manifest_path is not None else (out_dir / "frame_manifest.json")
    if not m_path.exists():
        m_path = truth_path.parent / "frame_manifest.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing frame_manifest.json at {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    width = int(manifest["width"])
    height = int(manifest["height"])
    fps = int(manifest["fps"])
    frames_meta: list[dict[str, Any]] = manifest["frames"]
    n_frames = len(frames_meta)

    look_cfg = pkg.get("look", {})
    # Phase 2 declarations validated before any geometry builds, so
    # a guard violation fails the render instead of shipping.
    phase2_cfg = _phase2_look_config(look_cfg)
    phase3_cfg = _phase3_look_config(look_cfg)
    phase4_cfg = _phase4_look_config(look_cfg)
    phase6_cfg = _phase6_config(
        look_cfg, pkg.get("scale_map") or {},
        pkg.get("actors") or [], fps=fps)
    surface_style = str(look_cfg.get("surface_style", "observatory_physical"))
    tex_dir_str = pkg.get("textures_dir")
    tex_dir = Path(tex_dir_str) if tex_dir_str and Path(tex_dir_str).exists() else None

    truth_data: dict[str, np.ndarray] = {}
    with np.load(truth_path, allow_pickle=False) as tr:
        for k in tr.files:
            truth_data[k] = tr[k]
    sun_dir_arr = _sun_dir_array(truth_data, pkg, n_frames)
    sun_dir0 = tuple(float(v) for v in sun_dir_arr[0]) if n_frames else SUN_FALLBACK_DIRECTION
    ambient_emission = float(look_cfg.get("ambient_emission", 0.01))

    scene = reset_scene()
    render_engine_mode = str(look_cfg.get("render_engine", "eevee")).strip().lower()
    use_volume_builders = look_cfg.get("volume_builders")
    if use_volume_builders is None:
        use_volume_builders = render_engine_mode in ("cycles", "cycles_metal")
    if render_engine_mode in ("cycles", "cycles_metal"):
        from blender_kit.volume_builders import configure_cycles_metal_render

        configure_cycles_metal_render(
            scene,
            width=width,
            height=height,
            samples=int(look_cfg.get("cycles_samples", min(int(samples), 12))),
            fps=fps,
            volume_step_rate=float(look_cfg.get("volume_step_rate", 1.8)),
        )
    else:
        configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)

    # HYG starfield default on for space films; look.starfield=false
    # in the package disables it even when a bg file was baked.
    starfield_on = _starfield_enabled_for_package(pkg, look_cfg)
    bg_file = pkg.get("bg_stars_file") if starfield_on else None
    bg_path: Path | None = None
    if bg_file:
        cand = truth_path.parent / str(bg_file)
        if not cand.exists():
            cand = out_dir / str(bg_file)
        if cand.exists():
            bg_path = cand

    custom_bg_slice = bool(starfield_on and bg_path is not None and _is_custom_bg_starfield(pkg, bg_path))
    starfield_exr: Path | None = None
    if starfield_on and not custom_bg_slice:
        # Default space sky: cached 8K HYG equirectangular EXR in world shader.
        # Fails loud with exact build command if missing or stale.
        exr_override = look_cfg.get("starfield_exr_path")
        starfield_exr = resolve_starfield_exr(
            exr_path=exr_override,
            check_freshness=(exr_override is None),
        )

    setup_observatory_world(
        scene,
        bg_hex=str(look_cfg.get("bg_hex", PALETTE_HEX["space_bg"])),
        starfield_exr_path=starfield_exr,
    )
    _setup_look_compositor(scene, look_cfg)

    if custom_bg_slice and bg_path is not None:
        with np.load(bg_path, allow_pickle=False) as bg:
            bg_xyz = bg["scene_xyz"].astype(np.float32)
            bg_mag = bg["mag"].astype(np.float64)
            bg_ci = bg["ci"].astype(np.float64)
        if len(bg_xyz) > 0:
            bg_attrs = starfield_attributes_from_hyg(bg_xyz, bg_mag, bg_ci)
            build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=1,
            )

    # Milky Way band is opt-in (D2); peak luma already cap-checked.
    if phase2_cfg["milky_way_band"]:
        _build_milky_way_band(
            phase2_cfg["milky_way_band_peak_luma"],
            phase2_cfg["milky_way_band_width_deg"])

    cam_settings = camera_settings_from_manifest(manifest, lens_mm)
    # Declared foreground_parallax near_clip/dof drive the camera;
    # they validated for a full round while clip_start hardcoded.
    _par = phase6_cfg.get("foreground_parallax") or {}
    _near = _par.get("near_clip_units")
    cam = create_camera(
        scene, clip_start=float(_near) if _near else 0.05,
        clip_end=2500.0, **cam_settings)
    _fstop = _par.get("dof_fstop")
    if _fstop:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = float(_fstop)
    fov_x_deg = float(cam_settings.get("fov_x_deg") or math.degrees(cam.data.angle_x))

    body_tracks: list[dict[str, Any]] = []
    trail_tracks: list[dict[str, Any]] = []
    vector_tracks: list[dict[str, Any]] = []
    ref_tracks: list[dict[str, Any]] = []
    swarm_tracks: list[dict[str, Any]] = []
    sheet_actors: list[dict[str, Any]] = []
    # Static origin anchors for v3 actors (scale journey rungs, cosmic
    # structures): labels and the home pin need a real anchor, not a
    # fallback point. start_f/end_f bound rung segment visibility.
    static_anchors: list[dict[str, Any]] = []
    # Rig v7 visual-bar metadata per anchor name, written into
    # screen_anchors.json so V3-V6 judge the drawn hero, not a
    # name guess. Swarm actors add swarm_color_hex for their
    # parent planet (V6 tint separation).
    anchor_meta: dict[str, dict[str, Any]] = {}
    # Nested cosmic-shell films: the shell system is the emissive
    # hero (Milky Way anchor, V4-judged); the Sun body is a small
    # central marker whose halo annulus is the surrounding shells
    # (measured halo_excess 0.76..0.82, cosmic preview Dec 18
    # 2026), so it is not a featured V4/V6 subject there.
    _nested_shells = any(
        a.get("kind") == "cosmic_structure"
        for a in pkg.get("actors", []))
    # Lowercase names of ephemeris bodies hidden in favour of a
    # stage disc (horizon cast, limb Sun/Moon): their tracks must
    # not anchor labels or the home pin (merge_frame_anchors).
    hidden_anchor_names: set[str] = set()
    frame_updaters: list[Any] = []
    billboard_objs: list[Any] = []
    pending_tde_jets: list[dict[str, Any]] = []
    limb_state: dict[str, Any] = {}
    sun_body_obj = None
    bh_rungs_seen: set[str] = set()
    phase3_kinds_seen: set[str] = set()
    phase4_bodies_seen: set[str] = set()
    phase6_seen: set[str] = set()

    import bpy

    for a_idx, actor in enumerate(pkg.get("actors", [])):
        kind = actor.get("kind")
        aid = str(actor.get("id", f"actor_{a_idx}"))

        if kind in ("ephemeris_bodies", "kepler_bodies", "nbody_group", "star_field_6d", "trajectory_bodies"):
            if actor.get("layout_mode") in (
                    "comparative_lineup", "vertical_solar_stack") \
                    and actor.get("lineup_rows"):
                # Spin race (P6.2) / vertical stack (Rig v7 P4):
                # spheres on one shared clock, built by the Phase 6
                # builders. Ephemeris positions are not drawn; the
                # rows carry the declared display geometry.
                from blender_kit import phase6_builders as _p6

                rows = list(actor["lineup_rows"])
                if phase6_cfg.get("script_shape_name") == \
                        "simultaneous_spin_race" and not \
                        actor.get("reference_grid"):
                    raise RuntimeError(
                        f"actor {aid} spin race declares no "
                        "reference grid in the package (D12)")
                _builder = (_p6.build_vertical_solar_stack
                            if actor.get("layout_mode")
                            == "vertical_solar_stack"
                            else _p6.build_comparative_lineup)
                _is_stack = actor.get("layout_mode") == \
                    "vertical_solar_stack"
                _builder(
                    rows, duration_sec=n_frames / float(fps),
                    fps=fps, name=f"{aid}_lineup",
                    textures_dir=tex_dir,
                    radii_units=actor.get("radii_units") or {},
                    # Infographic faces read lit: the stack
                    # camera sits at -Y (azim -93 deg), so the
                    # sun vector points mostly -Y, toward the
                    # camera, with slight side/above modelling.
                    # The old (-0.8, 0.3, 0.5) lit from the side
                    # and left every face half dark in preview.
                    sun_direction=(-0.35, -0.85, 0.40) if _is_stack
                    else sun_dir0,
                    ambient_emission=0.08 if _is_stack
                    else ambient_emission)
                for row in rows:
                    static_anchors.append({
                        "name": str(row["body"]),
                        "pos": tuple(float(c) for c in
                                     row["position_units"]),
                        "radius": float((actor.get("radii_units")
                                         or {}).get(
                            row["body"],
                            row["display_radius_units"])),
                        "start_f": 0, "end_f": n_frames - 1})
                    phase4_bodies_seen.add(
                        str(row["body"]).strip().lower())
                phase6_seen.add(str(actor.get("layout_mode")))
                continue
            if actor.get("ensemble"):
                phase6_seen.add("ensemble")
            pos_key = actor.get("pos_key")
            names_key = actor.get("names_key")
            if not pos_key or pos_key not in truth_data:
                raise RuntimeError(
                    f"actor {aid} ({kind}) pos_key {pos_key!r} "
                    "missing from truth; re-bake, never drop a "
                    "declared actor silently")
            pos_arr = truth_data[pos_key].astype(np.float64)
            if pos_arr.ndim == 2:
                pos_arr = pos_arr[:, None, :]
            b_names = [str(n) for n in truth_data[names_key]] if (names_key and names_key in truth_data) else list(actor.get("names", []))
            radii_map = actor.get("radii_units", {})
            colors_map = actor.get("colors", {})
            ell_keys = actor.get("ellipse_keys", {})

            for b_i, b_name in enumerate(b_names):
                rad = float(radii_map.get(b_name, 0.22))
                col = colors_map.get(b_name, _TRAIL_PALETTE[(a_idx + b_i) % len(_TRAIL_PALETTE)])
                real_sun = (b_name.strip().lower() == "sun"
                            and look_cfg.get("sun_style") == "photoreal")
                if real_sun:
                    from blender_kit.real_sun import build_real_sun

                    obj, _boil = build_real_sun(
                        b_name, rad, tuple(pos_arr[0, b_i]), cam)
                    frame_updaters.append(
                        lambda f_idx, ctx, boil=_boil: boil(ctx["t_sec"]))
                obj = obj if real_sun else _build_body_object(
                    b_name,
                    radius=rad,
                    location=tuple(pos_arr[0, b_i]),
                    color_hex=col,
                    surface_style=surface_style,
                    textures_dir=tex_dir,
                    actor_kind=str(kind),
                    sun_direction=sun_dir0,
                    ambient_emission=ambient_emission,
                    phase3_cfg=phase3_cfg,
                    is_spacecraft=b_name in {
                        str(c.get("name", ""))
                        for c in (actor.get("spacecraft") or [])
                        if isinstance(c, dict)},
                )
                quat_key = f"actor_{aid}_quat_wxyz_{b_name}"
                quat_arr = truth_data[quat_key].astype(np.float64) if quat_key in truth_data else None
                body_tracks.append({"name": b_name, "obj": obj, "pos": pos_arr[:, b_i, :], "radius": rad, "quat": quat_arr})
                _bmeta = _anchor_meta_for_body(b_name)
                if _nested_shells and b_name.strip().lower() == "sun":
                    _bmeta = {**_bmeta, "featured": False}
                _craft = {str(c.get("name", "")).strip().lower()
                          for c in actor.get("spacecraft") or []}
                if b_name.strip().lower() in _craft:
                    # Spacecraft are lit hardware, not emissive
                    # heroes: V3/V6 judge the disc, V4 halo does
                    # not apply. The unknown-name shell default
                    # failed Voyager 1/2 on halo at frame 0 where
                    # the annulus is the Sun and trails.
                    # Drawn as a glowing marker disc (star-surface
                    # material), so V3 judges gradient structure;
                    # emissive False keeps V4 halo off hardware.
                    _bmeta = {"visual_kind": "plasma",
                              "emissive": False, "featured": True,
                              "visual_radius_scale": 1.0}
                anchor_meta.setdefault(b_name, _bmeta)
                if obj.get("bh_lens"):
                    billboard_objs.append(obj)
                phase4_bodies_seen.add(b_name.strip().lower())
                # Pulsar emission cones (Phase 4, cited in look):
                # only on a body named as a pulsar, parented so the
                # body track carries them through the flyby.
                if phase6_cfg["pulsar"]["declared"] and \
                        "pulsar" in b_name.strip().lower():
                    # Magnetosphere (P6.6) draws its own beams;
                    # the Phase 4 cones would double them.
                    from blender_kit import morphology as _morph6

                    _pulsar = phase6_cfg["pulsar"]
                    _built = _morph6.build_pulsar_magnetosphere(
                        name=f"{aid}_{b_name}",
                        star_radius=rad,
                        alpha_mag_deg=_pulsar["alpha_mag_deg"],
                        visual_rev_per_sec=_pulsar[
                            "visual_rev_per_sec"],
                        r_lc_display=_pulsar[
                            "display_r_lc_star_radii"],
                        beam_half_angle_deg=_pulsar[
                            "beam_half_angle_deg"],
                        include_star=False)
                    # Rotating parts ride a spin empty turned per
                    # frame at the damped visual rate; the light
                    # cylinder ring stays stationary (parented to
                    # the body only for translation).
                    _spin = bpy.data.objects.new(
                        f"{aid}_{b_name}_spin", None)
                    bpy.context.collection.objects.link(_spin)
                    _spin.parent = obj
                    _spin.matrix_parent_inverse = Matrix.Identity(4)
                    _spin.location = (0.0, 0.0, 0.0)
                    for _part_name, _part in _built.items():
                        for _obj in (_part if isinstance(
                                _part, list) else [_part]):
                            _obj.parent = obj if _part_name == \
                                "light_cylinder" else _spin
                            _obj.matrix_parent_inverse = \
                                Matrix.Identity(4)
                            _obj.location = (0.0, 0.0, 0.0)
                    _rev = float(_pulsar["visual_rev_per_sec"])
                    frame_updaters.append(
                        lambda f_idx, ctx, spin=_spin, rev=_rev:
                        setattr(spin, "rotation_euler",
                                (0.0, 0.0, 2.0 * math.pi * rev
                                 * ctx["t_sec"])))
                    phase6_seen.add("pulsar_magnetosphere")
                elif phase4_cfg["pulsar_beams"] and \
                        "pulsar" in b_name.strip().lower():
                    _cones = _build_pulsar_beams(obj, rad, b_name)
                    _spin4 = bpy.data.objects.new(
                        f"{aid}_{b_name}_beam_spin", None)
                    bpy.context.collection.objects.link(_spin4)
                    _spin4.parent = obj
                    _spin4.matrix_parent_inverse = Matrix.Identity(4)
                    _spin4.location = (0.0, 0.0, 0.0)
                    for _cone in _cones:
                        _cone.parent = _spin4
                        _cone.matrix_parent_inverse = Matrix.Identity(4)
                    frame_updaters.append(
                        lambda f_idx, ctx, spin=_spin4:
                        setattr(spin, "rotation_euler",
                                (0.0, 0.0, 2.0 * math.pi * 0.40
                                 * ctx["t_sec"])))

                if b_name.strip().lower() == "sun" and sun_body_obj is None:
                    sun_body_obj = obj

                if b_name in ell_keys and ell_keys[b_name] in truth_data:
                    ell_pts = truth_data[ell_keys[b_name]].astype(np.float64)
                    if len(ell_pts) >= 4:
                        ring_mat = make_tapered_trail_material(
                            f"Mat_{aid}_{b_name}_OrbitRing",
                            color_hex="#F4F7FA",
                            head_strength=0.45,
                            tail_strength=0.45,
                            tail_alpha=0.28,
                            alpha_power=1.0,
                        )
                        build_curve_object(
                            name=f"{aid}_{b_name}_OrbitRing",
                            points=np.vstack([ell_pts, ell_pts[0]]),
                            camera_obj=cam,
                            fov_x_deg=fov_x_deg,
                            width_px=float(width),
                            target_px=1.8,
                            r_min=0.004,
                            r_max=0.03,
                            profile_segments=6,
                            material=ring_mat,
                            taper_tail_ratio=1.0,
                        )

                if actor.get("trails", True) and n_frames >= 2:
                    body_traj = pos_arr[:, b_i, :]
                    step_norms = np.linalg.norm(np.diff(body_traj, axis=0), axis=1)
                    moved_idx = np.where(step_norms > 1e-6)[0]
                    if len(moved_idx) > 0:
                        k_init = int(moved_idx[0]) + 1
                        init_pts = np.vstack([body_traj[0], body_traj[k_init]])
                        t_mat = make_tapered_trail_material(
                            f"Mat_{aid}_{b_name}_Trail",
                            color_hex=str(look_cfg.get(
                                "trail_color") or col),
                            head_strength=2.4,
                            tail_strength=0.4,
                            tail_alpha=0.18,
                            alpha_power=1.6,
                        )
                        t_obj = build_curve_object(
                            name=f"{aid}_{b_name}_Trail",
                            points=init_pts,
                            camera_obj=cam,
                            fov_x_deg=fov_x_deg,
                            width_px=float(width),
                            target_px=float(actor.get("trail_px", 3.2)),
                            r_min=0.004,
                            r_max=0.08,
                            profile_segments=8,
                            material=t_mat,
                            taper_tail_ratio=0.25,
                        )
                        pre_key = actor.get("trail_preroll_key")
                        preroll = None
                        if pre_key and pre_key in truth_data:
                            pre_arr = truth_data[pre_key].astype(np.float64)
                            if pre_arr.ndim == 3 and b_i < pre_arr.shape[1]:
                                preroll = pre_arr[:, b_i, :]
                        trail_tracks.append({"obj": t_obj, "pos": body_traj, "preroll": preroll})

            # Rig v7 Phase 3 relative-frame trail: each body other
            # than the frame body also trails r_body - r_frame from
            # the baked relative array (Venus from Earth: the
            # five-loop rosette inside the heliocentric flower).
            rel_key = actor.get("relative_trail_key")
            if rel_key and rel_key in truth_data and n_frames >= 2:
                rel_arr = truth_data[rel_key].astype(np.float64)
                frame_body = str(actor.get("trail_frame_body") or "")
                for b_i, b_name in enumerate(b_names):
                    if b_name.strip().lower() == frame_body.strip().lower():
                        continue
                    rel_traj = rel_arr[:, b_i, :]
                    if float(np.max(np.linalg.norm(
                            np.diff(rel_traj, axis=0), axis=1))) <= 1e-9:
                        continue
                    col = colors_map.get(
                        b_name, _TRAIL_PALETTE[(a_idx + b_i) % len(_TRAIL_PALETTE)])
                    rel_mat = make_tapered_trail_material(
                        f"Mat_{aid}_{b_name}_RelativeTrail",
                        color_hex=str(col),
                        head_strength=1.1,
                        tail_strength=0.3,
                        tail_alpha=0.20,
                        alpha_power=1.2,
                    )
                    rel_obj = build_curve_object(
                        name=f"{aid}_{b_name}_RelativeTrail",
                        points=np.vstack([rel_traj[0], rel_traj[1]]),
                        camera_obj=cam,
                        fov_x_deg=fov_x_deg,
                        width_px=float(width),
                        target_px=max(1.6, float(actor.get("trail_px", 3.2)) * 0.7),
                        r_min=0.003,
                        r_max=0.06,
                        profile_segments=8,
                        material=rel_mat,
                        taper_tail_ratio=0.4,
                    )
                    trail_tracks.append(
                        {"obj": rel_obj, "pos": rel_traj, "preroll": None})

        elif kind == "orbit_event_trigger":
            # Sonification unit: primary plus orbiting bodies from
            # the bake, orbit rings, and the beat-marker line: one
            # radial line at the trigger phase crossing every orbit
            # where its beat is generated. The marker_blink /
            # hit_strength / dot_alpha arrays are baked from the
            # same phase crossings the audio stem stamps drums on,
            # so the line segment blinks slightly on the drum frame
            # when its moon reaches the line. No whole-ring flash.
            # The Lissajous figure rides the actor record
            # to the HUD inset (hud_overlay.lissajous), where it
            # stays readable through the side-view tilt.
            oe = actor.get("orbit_events") or {}
            pos_key = actor.get("pos_key")
            if not pos_key or pos_key not in truth_data:
                raise RuntimeError(
                    f"orbit_event_trigger[{aid}] has no baked "
                    f"positions ({pos_key!r}); re-bake")
            for key_name in ("hit_strength_key", "dot_alpha_key",
                             "marker_line_key", "marker_blink_key"):
                if oe.get(key_name) not in truth_data:
                    raise RuntimeError(
                        f"orbit_event_trigger[{aid}] missing "
                        f"{key_name} in truth; re-bake")
            if not oe.get("events"):
                raise RuntimeError(
                    f"orbit_event_trigger[{aid}] baked no phase "
                    "crossing events; the drum would never sound")
            pos_arr = truth_data[pos_key].astype(np.float64)
            hit_arr = truth_data[oe["hit_strength_key"]].astype(
                np.float64)
            dot_arr = truth_data[oe["dot_alpha_key"]].astype(
                np.float64)
            marker_line_arr = truth_data[
                oe["marker_line_key"]].astype(np.float64)
            marker_blink_arr = truth_data[
                oe["marker_blink_key"]].astype(np.float64)
            if marker_line_arr.ndim != 3 \
                    or marker_line_arr.shape[1:] != (2, 3) \
                    or marker_blink_arr.shape != hit_arr.shape:
                raise RuntimeError(
                    f"orbit_event_trigger[{aid}] marker line bake "
                    f"shapes {marker_line_arr.shape} / "
                    f"{marker_blink_arr.shape} do not match hit "
                    f"{hit_arr.shape}; re-bake")
            # Resting line under the per-orbit blink segments: one
            # faint radial line from the innermost segment start to
            # the outermost segment end, so the beat point reads
            # before any moon reaches it.
            _ends = marker_line_arr.reshape(-1, 3)
            _radii = np.linalg.norm(_ends[:, :2], axis=1)
            base_line_mat = _make_translucent_emissive_material(
                f"Mat_{aid}_BeatMarkerLine", "#F4F7FA",
                alpha=0.30, strength=1.1)
            build_curve_object(
                name=f"{aid}_BeatMarkerLine",
                points=np.vstack([
                    _ends[int(np.argmin(_radii))],
                    _ends[int(np.argmax(_radii))]]),
                camera_obj=cam, fov_x_deg=fov_x_deg,
                width_px=float(width), target_px=2.0,
                r_min=0.004, r_max=0.03, profile_segments=6,
                material=base_line_mat, taper_tail_ratio=1.0)
            b_names = list(actor.get("names", []))
            radii_map = actor.get("radii_units", {})
            colors_map = actor.get("colors", {})
            ell_keys = actor.get("ellipse_keys", {})
            for b_i, b_name in enumerate(b_names):
                rad = float(radii_map.get(b_name, 0.22))
                col = colors_map.get(
                    b_name,
                    _TRAIL_PALETTE[(a_idx + b_i)
                                   % len(_TRAIL_PALETTE)])
                obj = _build_body_object(
                    b_name, radius=rad,
                    location=tuple(pos_arr[0, b_i]), color_hex=col,
                    surface_style=surface_style,
                    textures_dir=tex_dir, actor_kind=str(kind),
                    sun_direction=sun_dir0,
                    ambient_emission=ambient_emission,
                    phase3_cfg=phase3_cfg,
                    is_spacecraft=b_name in {
                        str(c.get("name", ""))
                        for c in (actor.get("spacecraft") or [])
                        if isinstance(c, dict)})
                track: dict[str, Any] = {
                    "name": b_name, "obj": obj,
                    "pos": pos_arr[:, b_i, :], "radius": rad,
                    "quat": None}
                phase4_bodies_seen.add(b_name.strip().lower())
                if b_name in ell_keys and \
                        ell_keys[b_name] in truth_data:
                    ell_pts = truth_data[ell_keys[b_name]].astype(
                        np.float64)
                    ring_mat = make_tapered_trail_material(
                        f"Mat_{aid}_{b_name}_OrbitRing",
                        color_hex=col, head_strength=0.85,
                        tail_strength=0.85, tail_alpha=0.42,
                        alpha_power=1.0)
                    build_curve_object(
                        name=f"{aid}_{b_name}_OrbitRing",
                        points=np.vstack([ell_pts, ell_pts[0]]),
                        camera_obj=cam, fov_x_deg=fov_x_deg,
                        width_px=float(width), target_px=2.2,
                        r_min=0.004, r_max=0.035,
                        profile_segments=6, material=ring_mat,
                        taper_tail_ratio=1.0)
                moon_idx = b_i - 1  # names[0] is the primary
                if moon_idx >= 0 and moon_idx < hit_arr.shape[1]:
                    # Beat-marker segment: the collinear piece of
                    # the radial line centred on this orbit's beat
                    # point. Resting alpha matches the base line;
                    # per frame it lifts only slightly (see the
                    # frame loop), in this moon's colour.
                    marker_mat = _make_translucent_emissive_material(
                        f"Mat_{aid}_{b_name}_BeatMarker", col,
                        alpha=0.34, strength=1.8)
                    build_curve_object(
                        name=f"{aid}_{b_name}_BeatMarker",
                        points=marker_line_arr[moon_idx],
                        camera_obj=cam, fov_x_deg=fov_x_deg,
                        width_px=float(width), target_px=3.2,
                        r_min=0.004, r_max=0.035,
                        profile_segments=6, material=marker_mat,
                        taper_tail_ratio=1.0)
                    # Pulse dot flare: an emissive halo sphere on
                    # the moon, scaled by hit strength per frame.
                    flare_mat = _make_translucent_emissive_material(
                        f"Mat_{aid}_{b_name}_HitFlare", col,
                        alpha=0.0, strength=3.2)
                    bpy.ops.mesh.primitive_uv_sphere_add(
                        segments=24, ring_count=12,
                        radius=rad * 2.3,
                        location=tuple(pos_arr[0, b_i]))
                    flare = bpy.context.active_object
                    flare.name = f"{aid}_{b_name}_HitFlare"
                    flare.data.materials.append(flare_mat)
                    track.update({
                        "hit": hit_arr[:, moon_idx],
                        "marker_blink":
                            marker_blink_arr[:, moon_idx],
                        "dot_alpha": dot_arr[:, moon_idx],
                        "flare_obj": flare,
                        "flare_mat": flare_mat,
                        "marker_line_mat": marker_mat,
                    })
                body_tracks.append(track)

        elif kind == "electron_orbital":
            from blender_kit.volume_builders import build_electron_orbital
            _pre = actor["prefix"]
            _orb = build_electron_orbital(
                actor, truth_data[f"{_pre}_state_index"],
                truth_data[f"{_pre}_state_mix"])
            static_anchors.append({
                "name": aid, "pos": (0.0, 0.0, 0.0),
                "radius": float(actor["radius_units"]),
                "start_f": 0, "end_f": n_frames - 1})
            frame_updaters.append(
                lambda f, _ctx, _o=_orb: _o(f) if f in render_set else None)
        elif kind in ("cosmic_structure", "curve_cloud", "fov_frame", "scale_journey"):
            try:
                if kind == "cosmic_structure":
                    from blender_kit import cosmic_builders as _cb
                    structure = str(actor.get("structure", ""))
                    radius = float(actor.get("scene_radius", 12.0))
                    if structure == "heliosphere_shell":
                        _cb.build_heliosphere_shell(radius, radius * 0.74, name=f"{aid}_Heliosphere")
                    elif structure == "galactic_structure":
                        # scene_radius is the Fermi lobe height. eROSITA
                        # lobes are 45,000/25,000 = 1.8x taller; Radcliffe
                        # length and amplitude keep their pinned ratios
                        # to the 25,000 ly lobe (8,800 and 500 ly).
                        _cb.build_fermi_bubbles(
                            radius, include_erosita=True,
                            erosita_height_scene=radius * 1.8,
                            guide_boost=float(
                                look_cfg.get("hybrid_guide_boost", 1.0)),
                            name=f"{aid}_FermiBubbles")
                        _cb.build_radcliffe_wave(
                            radius * 8800.0 / 25000.0,
                            radius * 500.0 / 25000.0,
                            bevel_depth=0.02,
                            name=f"{aid}_RadcliffeWave")
                    elif structure == "local_group_field":
                        _cb.build_local_group_field(
                            _cb.local_group_placements(
                                lambda ly: _cb.local_group_distance_scene(radius, ly),
                                galaxies=_cb.local_group_members()),
                            lambda ly: _cb.local_group_diameter_scene(radius, ly),
                            dense_home_spiral=(
                                pkg.get("visual_bar") == "v7"),
                            name=f"{aid}_LocalGroup")
                    elif structure == "cosmic_web_filament":
                        _cb.build_cosmic_web_filament(radius, name=f"{aid}_CosmicWeb")
                    else:
                        raise RuntimeError(
                            f"cosmic_structure actor {aid} unknown "
                            f"structure {structure!r}; no builder, "
                            "never drop silently")
                    anchor_name = {
                        "heliosphere_shell": "Sun",
                        "galactic_structure": "Milky Way",
                        "local_group_field": "Milky Way",
                        "cosmic_web_filament": "Local Group",
                    }.get(structure)
                    if anchor_name:
                        # V7 meta: galactic anchor radius is a label
                        # radius (0.2x Fermi lobe height). The drawn
                        # system is the Fermi+eROSITA pair: vertical
                        # half-extent 1.8x lobe height, horizontal
                        # ~0.45x, geometric-mean radius ~0.9x lobe
                        # height, so visual scale 4.5x the label
                        # radius. At 2.5 the V4 annulus sat inside
                        # the bright shells (halo 0.35..0.43,
                        # cosmic preview Dec 18 2026).
                        _meta = {
                            "visual_kind": "shell", "emissive": True,
                            "featured": True,
                            "visual_radius_scale": (
                                4.5 if structure == "galactic_structure"
                                else 1.0),
                        }
                        static_anchors.append({
                            "name": anchor_name, "radius": max(radius * 0.2, 0.3),
                            "pos": (0.0, 0.0, 0.0),
                            "start_f": 0, "end_f": n_frames - 1,
                            "meta": _meta})
                elif kind == "curve_cloud":
                    from blender_kit.curve_cloud_builder import build_curve_cloud, curve_cloud_polylines
                    build_curve_cloud(aid, curve_cloud_polylines(actor.get("curves", [])))
                elif kind == "fov_frame":
                    from blender_kit.curve_cloud_builder import build_fov_frame
                    build_fov_frame(aid, actor, float(actor.get("distance", 20.0)))
                else:  # scale_journey: morphology builders per rung
                    import bpy as _bpy

                    from blender_kit import morphology as _morph
                    sizes_key = actor.get("sizes_key")
                    sizes = [float(v) for v in actor.get("sizes", [])]
                    if not sizes and sizes_key in truth_data:
                        sizes = [float(v) for v in truth_data[sizes_key]]
                    names = actor.get("names", [])
                    morphs = actor.get("morphology", [])
                    teffs = actor.get("teff_k", [])
                    is_home = actor.get("is_home", [])
                    ladder = str(actor.get("ladder", "galaxies"))
                    n_rungs = max(len(names), 1)
                    # Single source for rung radii (Rig v5): the bake
                    # computes them with scale_maps.scale_journey_radii
                    # and ships them in the actor record. The runner
                    # stays zero-dependency and only reads data. Old
                    # packages without radii fall back to even spacing.
                    baked_radii = actor.get("radii", [])
                    _single_target = (
                        (actor.get("phase6_black_hole") or {})
                        .get("target_rung")
                        if phase6_cfg["black_hole"]["declared"]
                        else None)
                    # Rung visibility intervals from the shared
                    # helper: ghost rungs enter at their beat, not
                    # frame 0, so an opaque home ghost never
                    # encloses the opening rung or the camera.
                    # Camera distance is to the origin, where the
                    # rungs sit concentric. Card headers name the
                    # featured beats (Sun, Sagittarius A*).
                    _rung_radii = [
                        float(baked_radii[i]) if i < len(baked_radii)
                        else 1.5 + 9.5 * (i / max(n_rungs - 1, 1))
                        for i in range(len(names))]
                    _cam_distances = [
                        float(np.linalg.norm(np.asarray(
                            f.get("cam_pos") or (0.0, 0.0, 0.0),
                            dtype=np.float64)))
                        for f in frames_meta]
                    _featured_cards = [
                        (c.get("header", ""), float(c.get("u_start") or 0.0))
                        for c in ((pkg.get("hud") or {}).get("cards") or [])
                        if isinstance(c, dict)]
                    _staging = str(actor.get("staging", "concentric"))
                    _fade_frames = int(actor.get(
                        "cross_dissolve_frames", 18))
                    _rung_ranges = actor.get("rung_ranges") or []
                    _disputed = actor.get("disputed") or []
                    _halo_range = actor.get("halo_range_ly")
                    # Baked per-frame rung positions: origin for
                    # concentric staging, side-by-side arc offsets
                    # for arc staging (Rig v7 D8).
                    _pos_arr = None
                    _pos_key = actor.get("pos_key")
                    if _pos_key and _pos_key in truth_data:
                        _pos_arr = np.asarray(
                            truth_data[_pos_key], dtype=np.float64)
                    def _rung_pos(frame, idx, arr=_pos_arr):
                        if arr is None or idx >= arr.shape[1]:
                            return (0.0, 0.0, 0.0)
                        f = min(max(int(frame), 0), arr.shape[0] - 1)
                        return tuple(float(c) for c in arr[f, idx])
                    _rung_intervals = scale_journey_rung_intervals(
                        list(names), _rung_radii, list(is_home), ladder,
                        n_frames, cam_distances=_cam_distances,
                        featured_cards=_featured_cards,
                        phase6_target=_single_target,
                        staging=_staging)
                    for r_i, r_name in enumerate(names):
                        if _single_target is not None and \
                                _normalize_bh_name(r_name) != \
                                _normalize_bh_name(str(_single_target)):
                            # Single-subject mode: a Phase 6 BH
                            # film builds only its target rung,
                            # not the whole ladder.
                            continue
                        if r_i < len(baked_radii):
                            radius = float(baked_radii[r_i])
                        else:
                            frac = r_i / max(n_rungs - 1, 1)
                            radius = 1.5 + 9.5 * frac
                        if ladder == "black_holes":
                            bh_rungs_seen.add(_normalize_bh_name(r_name))
                            # Dormant Gaia holes have no bright disc.
                            dormant = str(r_name).startswith("Gaia BH")
                            # Jets/dust torus only where look declares
                            # them, which the Phase 2 guard already
                            # restricted to M87* / TON 618 (D6).
                            bh_kwargs = _bh_builder_kwargs(
                                _morph.build_black_hole, str(r_name),
                                phase2_cfg["black_hole_jets"],
                                phase2_cfg["black_hole_dust_torus"])
                            _p6_kwargs = _phase6_bh_kwargs(
                                _morph.build_black_hole, actor,
                                str(r_name), phase6_cfg)
                            if _p6_kwargs:
                                bh_kwargs.update(_p6_kwargs)
                                phase6_seen.add("black_hole")
                            # Rig v7: active discs at HDR 1.1 (look
                            # may calibrate inside the schema band);
                            # dormant Gaia holes stay dim. The old
                            # hardcoded 0.35 rendered TON 618 as a
                            # dim grey-amber ring that passed gates.
                            _disc_strength = 0.06 if dormant else min(
                                1.6, max(0.4, float(look_cfg.get(
                                    "disc_strength", 1.1))))
                            # Arc ladder discs tilt 34..20 deg so the
                            # annulus reads as an ellipse with area;
                            # at 72 deg it was a near edge-on line and
                            # BH mid occupancy measured 2.7% on the
                            # Mac. The Phase 6 single-target skim
                            # keeps its authored 72-2i tilt.
                            _bh_tilt = (72.0 - 2.0 * r_i
                                        if _single_target is not None
                                        else 34.0 - 1.5 * r_i)
                            _bh_built = _morph.build_black_hole(
                                name=f"{aid}_{r_name}", rs_units=radius / 2.598,
                                disc_strength=_disc_strength,
                                tilt_deg=_bh_tilt,
                                **bh_kwargs)
                            if _bh_built.get("disc_strands"):
                                # One ISCO revolution across the
                                # film: spin strand shells about
                                # the tilted disc axis per frame.
                                _shells = list(
                                    _bh_built["disc_strands"])
                                def _spin_strands(f_idx, ctx,
                                                  shells=_shells):
                                    # One ISCO revolution across the
                                    # film at the inner shell; each
                                    # radial shell turns at its baked
                                    # Kerr Omega(r, a*) ratio to the
                                    # inner shell, so inner plasma
                                    # shears ahead of outer plasma.
                                    # ZYX keeps the spin about the
                                    # tilted disc axis, not world Z.
                                    ang = 2.0 * math.pi * f_idx / max(
                                        ctx["n_frames"] - 1, 1)
                                    for sh in shells:
                                        sh.rotation_mode = "ZYX"
                                        ratio = float(sh.get(
                                            "omega_ratio_to_inner", 1.0))
                                        sh.rotation_euler = (
                                            float(sh["disc_tilt_rad"]),
                                            0.0, ang * ratio)
                                frame_updaters.append(_spin_strands)
                        _pos0 = _rung_pos(0, r_i)
                        if ladder == "black_holes":
                            pass  # built above; morphology is
                            # relativistic_shadow, not a galaxy
                        elif ladder in ("planets", "moons"):
                            # Builder name is the texture key; the
                            # object then takes the rung prefix so
                            # visibility/arc passes include it.
                            _hero = make_hero_planet(
                                str(r_name), radius=radius,
                                location=_pos0, textures_dir=tex_dir,
                                sun_direction=sun_dir0,
                                ambient_emission=ambient_emission)
                            _hero.name = f"{aid}_{r_name}"
                            for _child in _hero.children_recursive:
                                if _child.name.startswith(
                                        str(r_name)):
                                    _child.name = (
                                        f"{aid}_" + _child.name)
                        elif ladder == "nebulae":
                            _kind = str(morphs[r_i]) if r_i < len(morphs) \
                                and morphs[r_i] else "planetary_nebula_shell"
                            if use_volume_builders:
                                from blender_kit import volume_builders as _vb
                                _vb.build_nebula_volume(
                                    kind=_kind, name=f"{aid}_{r_name}",
                                    radius=radius, seed=1000 + r_i)
                            else:
                                _morph.build_nebula(
                                    kind=_kind, name=f"{aid}_{r_name}",
                                    radius=radius, seed=1000 + r_i)
                        elif ladder == "stars":
                            teff = float(teffs[r_i]) if r_i < len(teffs) and teffs[r_i] else 5778.0
                            _range = (_rung_ranges[r_i]
                                      if r_i < len(_rung_ranges) else None)
                            _is_disputed = bool(
                                r_i < len(_disputed) and _disputed[r_i])
                            # Disputed rung: solid body at the low
                            # bound, dashed envelope at the high
                            # bound (Rig v7 D6).
                            _body_radius = radius
                            if _is_disputed and _range:
                                _body_radius = radius * float(
                                    _range["min"]) / float(_range["max"])
                            if use_volume_builders:
                                from blender_kit import volume_builders as _vb
                                _vb.build_star_corona_volume(
                                    teff_k=teff, name=f"{aid}_{r_name}",
                                    radius=_body_radius, seed=2000 + r_i)
                            else:
                                _morph.build_star(teff, name=f"{aid}_{r_name}", radius=_body_radius)
                            if _is_disputed and _range:
                                _morph.build_disputed_envelope(
                                    f"{aid}_{r_name}", radius,
                                    float(_range["min"]),
                                    float(_range["max"]))
                        else:
                            morph = str(morphs[r_i]) if r_i < len(morphs) and morphs[r_i] else "barred_spiral"
                            if use_volume_builders:
                                from blender_kit import volume_builders as _vb
                                _vb.build_galaxy_volume(
                                    morphology=morph, name=f"{aid}_{r_name}",
                                    radius=radius, seed=3000 + r_i)
                            else:
                                _morph.build_galaxy(morph, name=f"{aid}_{r_name}", radius=radius)
                            if _halo_range and str(r_name) == "IC 1101":
                                # cD halo veil, separate from the
                                # stellar diameter that sorts the
                                # rung (Rig v7 D7).
                                _morph.build_halo_veil(
                                    f"{aid}_{r_name}", radius)
                        # Shift origin-built rungs to their baked
                        # frame-0 arc position; hero planets were
                        # built in place. Root objects only, so
                        # parented children move once.
                        if _pos0 != (0.0, 0.0, 0.0) and ladder not in (
                                "planets", "moons"):
                            _prefix0 = f"{aid}_{r_name}"
                            for _obj in _bpy.data.objects:
                                if _obj.name != _prefix0 and not \
                                        _obj.name.startswith(
                                            _prefix0 + "_"):
                                    continue
                                if _obj.parent is not None and (
                                        _obj.parent.name == _prefix0
                                        or _obj.parent.name.startswith(
                                            _prefix0 + "_")):
                                    continue
                                _obj.location = tuple(
                                    _obj.location[i] + _pos0[i]
                                    for i in range(3))
                        # Sequence visibility from the shared
                        # helper (scale_journey_rung_intervals):
                        # middle rungs own their segment plus the
                        # next, the last rung enters at u 0.58, and
                        # ghost rungs (first, home, Sagittarius A*)
                        # enter at their beat and stay as the
                        # reference frame. An opaque ghost drawn
                        # from frame 0 encloses the opening rung
                        # and can enclose the camera in its shell,
                        # which hid the Crab Pulsar behind the
                        # ghost Sun. Anchors follow the same
                        # intervals, so labels and the home pin
                        # only claim a rung while it is drawn.
                        _intervals = _rung_intervals[r_i]
                        # V7 meta by ladder: BH anchor radius is the
                        # shadow radius, disc draws to 4.5 r_s =
                        # 1.73x; stars/galaxies/nebulae are emissive
                        # plasma/shell; planets/moons are worlds.
                        _rung_meta = {
                            "black_holes": {
                                "visual_kind": "plasma",
                                "emissive": True, "featured": True,
                                "visual_radius_scale": 1.73},
                            "stars": {
                                "visual_kind": "plasma",
                                "emissive": True, "featured": True,
                                "visual_radius_scale": 1.0},
                            "planets": {
                                "visual_kind": "world",
                                "emissive": False, "featured": True,
                                "visual_radius_scale": 1.0},
                            "moons": {
                                "visual_kind": "world",
                                "emissive": False, "featured": True,
                                "visual_radius_scale": 1.0},
                        }.get(ladder, {
                            "visual_kind": "shell", "emissive": True,
                            "featured": True,
                            "visual_radius_scale": 1.0})
                        for _start_f, _end_f in _intervals:
                            static_anchors.append({
                                "name": str(r_name), "radius": radius,
                                "pos": _rung_pos(0, r_i),
                                "pos_fn": (lambda f, idx=r_i:
                                           _rung_pos(f, idx)),
                                "start_f": _start_f, "end_f": _end_f,
                                "meta": dict(_rung_meta)})
                        if _staging == "side_by_side_arc":
                            # Arc motion + 18-frame cross-dissolve
                            # (Rig v7 D8): roots follow the baked
                            # arc, materials fade at window edges.
                            _prefix1 = f"{aid}_{r_name}"
                            _roots = []
                            _rung_objs = []
                            for _obj in _bpy.data.objects:
                                if _obj.name != _prefix1 and not \
                                        _obj.name.startswith(
                                            _prefix1 + "_"):
                                    continue
                                _rung_objs.append(_obj)
                                if _obj.parent is None or not (
                                        _obj.parent.name == _prefix1
                                        or _obj.parent.name.startswith(
                                            _prefix1 + "_")):
                                    _roots.append(
                                        (_obj, tuple(_obj.location)))
                            _pos0_arc = _rung_pos(0, r_i)
                            def _arc_move(f_idx, ctx, roots=_roots,
                                          idx=r_i, base=_pos0_arc):
                                _p = _rung_pos(f_idx, idx)
                                _d = tuple(_p[i] - base[i]
                                           for i in range(3))
                                for _o, _loc in roots:
                                    _o.location = tuple(
                                        _loc[i] + _d[i] for i in range(3))
                            frame_updaters.append(_arc_move)
                            _key_rung_dissolve(
                                _rung_objs, _intervals, _fade_frames,
                                n_frames)
                        prefix = f"{aid}_{r_name}"
                        _visible0 = bool(
                            _intervals and _intervals[0][0] == 0)
                        for obj in _bpy.data.objects:
                            if obj.name != prefix and not obj.name.startswith(prefix + "_"):
                                continue
                            # Step keyframes on both sides of every
                            # transition, so hide_render flips on
                            # the exact interval frame.
                            obj.hide_render = not _visible0
                            obj.keyframe_insert("hide_render", frame=0)
                            for _start_f, _end_f in _intervals:
                                if _start_f > 0:
                                    obj.hide_render = True
                                    obj.keyframe_insert(
                                        "hide_render", frame=_start_f - 1)
                                    obj.hide_render = False
                                    obj.keyframe_insert(
                                        "hide_render", frame=_start_f)
                                if _end_f < n_frames - 1:
                                    obj.hide_render = False
                                    obj.keyframe_insert(
                                        "hide_render", frame=_end_f)
                                    obj.hide_render = True
                                    obj.keyframe_insert(
                                        "hide_render", frame=_end_f + 1)
                            obj.hide_render = not _visible0
            except Exception as exc:
                raise RuntimeError(f"v3 actor {aid} ({kind}) build failed: {exc}") from exc

        elif kind in ("interior", "eclipse", "magnetosphere"):
            try:
                from blender_kit import v4_builders as _v4

                phase3_kinds_seen.add(str(kind))
                _p3 = _phase3_actor_features(str(kind), actor, phase3_cfg)
                if kind == "interior":
                    from types import SimpleNamespace as _SN

                    layers = tuple(
                        _SN(name=l.get("name", ""), r_outer_km=float(l["r_outer_km"]),
                            kind=l.get("kind", ""), note="")
                        for l in actor.get("layers", []))
                    model = _SN(body=str(actor.get("body", "europa")),
                                radius_km=float(actor.get("body_radius_km", 1560.8)),
                                layers=layers)
                    _v4.build_interior_cutaway(
                        model, radius_units=float(actor.get("radius_units", 6.0)),
                        wedge_deg=float(actor.get("wedge_deg", 105.0)),
                        name=f"{aid}_Interior",
                        **_phase3_builder_kwargs(
                            _v4.build_interior_cutaway, _p3,
                            f"interior actor {aid}"))
                    if actor.get("vector_field"):
                        _build_vector_field(aid, actor, truth_data)
                        phase6_seen.add("vector_field")
                elif kind == "eclipse":
                    moon_xyz = actor.get("moon_display_xyz") or actor.get("moon_scene_xyz")
                    earth_xyz = actor.get("earth_scene_xyz")
                    if not moon_xyz or not earth_xyz:
                        raise RuntimeError(
                            f"eclipse actor {aid} needs baked Moon/Earth "
                            "scene anchors; re-bake with an ephemeris "
                            "actor listing Earth and Moon before it")
                    _ecl_objs = _v4.build_eclipse_cone_between(
                        moon_xyz, earth_xyz,
                        umbra_units=float(actor.get("display_umbra_units", 0.16)),
                        penumbra_units=float(
                            actor.get("display_penumbra_units", 0.42)),
                        name=f"{aid}_Eclipse",
                        earth_radius_units=actor.get(
                            "earth_radius_units"),
                        include_moon_display=False,
                        **_phase3_builder_kwargs(
                            _v4.build_eclipse_cone_between, _p3,
                            f"eclipse actor {aid}"))
                    _ecl_base = [(o, tuple(o.location))
                                 for o in _ecl_objs]
                    _earth0 = np.asarray(earth_xyz, dtype=np.float64)
                    def _track_eclipse(f_idx, ctx, objs=_ecl_base,
                                       earth0=_earth0):
                        track = next(
                            (bt for bt in body_tracks
                             if bt["name"].strip().lower() == "earth"),
                            None)
                        if track is None:
                            return
                        delta = track["pos"][f_idx] - earth0
                        for o, base in objs:
                            o.location = tuple(
                                float(base[i] + delta[i])
                                for i in range(3))
                    frame_updaters.append(_track_eclipse)
                else:
                    # Aurora oval latitude is baked truth when the
                    # bake carries it; pass it through declaratively.
                    _p3_mag = dict(_p3)
                    if actor.get("oval_lat_deg") is not None:
                        _p3_mag["aurora_oval_lat_deg"] = float(
                            actor["oval_lat_deg"])
                    if actor.get("solar_wind_speed_km_s") is not None:
                        _p3_mag["solar_wind_speed_km_s"] = float(
                            actor["solar_wind_speed_km_s"])
                    _v4.build_magnetosphere_shell(
                        float(actor.get("r0_re", 10.0)),
                        float(actor.get("alpha", 0.5)),
                        name=f"{aid}_Magnetosphere",
                        **_phase3_builder_kwargs(
                            _v4.build_magnetosphere_shell, _p3_mag,
                            f"magnetosphere actor {aid}"))
                # Anchor radius is the drawn subject size, not a
                # blanket 6.0: a 6-unit eclipse anchor put its label
                # outside the safe zone in Gate B2 (Rig v5 previews).
                _anchor_name, _anchor_radius = {
                    "interior": (str(actor.get("body") or aid),
                                 float(actor.get("radius_units", 6.0))),
                    "eclipse": ("Moon shadow", 0.5),
                    "magnetosphere": ("Earth shield",
                                      float(actor.get("r0_re", 10.0)) * 0.8),
                }.get(kind, (aid, 6.0))
                static_anchors.append({
                    "name": _anchor_name, "radius": _anchor_radius,
                    "pos": tuple(float(c) for c in (
                        actor.get("earth_scene_xyz") or (0, 0, 0))),
                    "start_f": 0, "end_f": n_frames - 1})
            except Exception as exc:
                raise RuntimeError(f"v5 actor {aid} ({kind}) build failed: {exc}") from exc

        elif kind == "limb_foreground":
            from blender_kit import phase6_builders as _p6

            verts_key = actor.get("verts_key")
            faces_key = actor.get("faces_key")
            if not verts_key or verts_key not in truth_data or \
                    not faces_key or faces_key not in truth_data:
                raise RuntimeError(
                    f"limb_foreground actor {aid} has no baked "
                    "patch arrays; re-bake")
            patch = {
                "verts": truth_data[verts_key],
                "faces": truth_data[faces_key],
                "uvs": truth_data[actor["uvs_key"]]
                if actor.get("uvs_key") in truth_data else None,
            }
            _limb_obj = _p6.build_limb_foreground(
                patch, name=f"{aid}_Limb",
                texture_path=resolve_body_albedo_path(
                    "Moon", textures_dir=tex_dir)
                if tex_dir is not None else None)
            limb_state.update({
                "obj": _limb_obj,
                "radius": float(actor.get("scene_radius_units", 6.0)),
            })
            _moon_anchor = {
                "name": "Moon",
                "pos": (0.0, 0.0, 0.0),
                "radius": float(actor.get("scene_radius_units", 6.0)),
                "start_f": 0, "end_f": n_frames - 1}
            limb_state["anchor"] = _moon_anchor
            static_anchors.append(_moon_anchor)
            phase6_seen.add("limb_foreground")

        elif kind == "horizon_landmark":
            from blender_kit import phase6_builders as _p6

            points = actor.get("plate_points_xy") or []
            if not points:
                raise RuntimeError(
                    f"horizon_landmark actor {aid} has no baked "
                    "plate points; re-bake")
            plate, rim = _p6.build_horizon_landmark_plate(
                points, name=f"{aid}_Horizon")
            plate_z = float(actor.get("plate_distance_units", 30.0))
            for _obj in (plate, rim):
                _obj.location = (0.0, 0.0, plate_z)
            _cast = {str(d["body"]).strip().lower()
                     for d in actor.get("discs") or []}
            if actor.get("sun_engulfment_reveal"):
                _cast.add("sun")
            hidden_anchor_names |= _cast
            for _bt in body_tracks:
                if _bt["name"].strip().lower() in _cast:
                    _bt["obj"].hide_render = True
                    for _child in _bt["obj"].children:
                        _child.hide_render = True
            for disc in actor.get("discs") or []:
                _disc_tex = (
                    resolve_body_albedo_path(
                        str(disc["body"]), textures_dir=tex_dir)
                    if tex_dir is not None else None
                )
                disc_obj = _p6.build_sky_disc(
                    float(disc["angular_diameter_deg"]),
                    float(disc["disc_distance_units"]),
                    centre=tuple(disc["centre"]),
                    name=f"{aid}_{disc['body']}",
                    rgba=_p6.BODY_DISC_RGBA.get(
                        str(disc["body"]), (0.85, 0.90, 1.0, 1.0)),
                    inner_angular_diameter_deg=disc.get(
                        "inner_angular_diameter_deg"),
                    texture_path=_disc_tex)
                _keyframe_visibility_window(
                    disc_obj, int(disc["start_frame"]),
                    int(disc["end_frame"]), n_frames)
                static_anchors.append({
                    "name": str(disc["body"]),
                    "pos": tuple(float(c) for c in disc["centre"]),
                    "radius": float(disc_obj["disc_radius_units"]),
                    "start_f": int(disc["start_frame"]),
                    "end_f": int(disc["end_frame"])})
            reveal = actor.get("sun_engulfment_reveal")
            if reveal:
                shell, ring = _p6.build_sun_engulfment_reveal(
                    float(reveal["sun_radius_units"]),
                    float(reveal["orbit_radius_units"]),
                    name=f"{aid}_SunReveal")
                for _obj in (shell, ring):
                    _obj.location = tuple(reveal["centre"])
                    _keyframe_visibility_window(
                        _obj, int(reveal["start_frame"]),
                        int(reveal["end_frame"]), n_frames)
                static_anchors.append({
                    "name": "Sun",
                    "pos": tuple(float(c) for c in reveal["centre"]),
                    "radius": float(reveal["sun_radius_units"]),
                    "start_f": int(reveal["start_frame"]),
                    "end_f": int(reveal["end_frame"])})
            phase6_seen.add("horizon_landmark")

        elif kind == "particle_swarm":
            p_file = actor.get("particles_file")
            if p_file:
                npz_p = truth_path.parent / str(p_file)
                if not npz_p.exists():
                    npz_p = out_dir / str(p_file)
                if npz_p.exists():
                    with np.load(npz_p, allow_pickle=False) as pdata:
                        pos_seq = np.asarray(pdata["pos"], dtype=np.float32)
                        _visible = (np.asarray(pdata["visible"])
                                    if "visible" in pdata.files
                                    else None)
                        _jet = (np.asarray(pdata["jet_power"],
                                           dtype=np.float64)
                                if "jet_power" in pdata.files
                                else None)
                    p_obj = build_particle_points(
                        name=f"{aid}_Swarm",
                        npz_path=str(npz_p),
                        frame=0,
                        point_radius=float(actor.get("point_radius", 0.035)),
                        color=str(actor.get("color_hex", "#FFD27D")),
                        emission_strength=float(actor.get("emission_strength", 2.0)),
                    )
                    swarm_tracks.append({"mode": "integrated", "obj": p_obj, "pos": pos_seq})
                    if actor.get("distribution") == "moon_system":
                        # Rig v7: the central planet is a textured
                        # hero globe with atmosphere rim (and rings
                        # where the body has them), never a flat
                        # sphere in the swarm tint. If no earlier
                        # actor drew it, build it here from the
                        # bake record; if one did, verify it.
                        _parent = str(actor.get("parent_body") or "")
                        _central = actor.get("central_body") or {}
                        _track = next(
                            (bt for bt in body_tracks
                             if bt["name"].strip().lower()
                             == _parent.strip().lower()), None)
                        if _track is not None:
                            if not _track["obj"].get("pf_textured_hero"):
                                raise RuntimeError(
                                    f"moon system {_parent}: central "
                                    "body is not a textured hero "
                                    "planet; refusing flat-fill stack")
                        elif _central:
                            _hero = make_hero_planet(
                                _parent,
                                radius=float(_central["radius_units"]),
                                location=tuple(
                                    float(c) for c in _central["center"]),
                                textures_dir=tex_dir,
                                segments=48, rings=28,
                                surface_style=surface_style,
                                sun_direction=sun_dir0,
                                ambient_emission=ambient_emission)
                            _hero["pf_textured_hero"] = True
                            static_anchors.append({
                                "name": _parent,
                                "radius": float(_central["radius_units"]),
                                "pos": tuple(
                                    float(c) for c in _central["center"]),
                                "start_f": 0, "end_f": n_frames - 1,
                                "meta": _anchor_meta_for_body(_parent)})
                        else:
                            raise RuntimeError(
                                f"moon system {_parent}: no central "
                                "body drawn and no central_body "
                                "record in the bake; re-bake")
                        _meta = anchor_meta.setdefault(
                            _parent, _anchor_meta_for_body(_parent))
                        _meta.update({
                            "visual_kind": "world", "emissive": False,
                            "featured": True,
                            "swarm_color_hex": str(
                                actor.get("color_hex", "#FFD27D"))})
                    if _visible is not None and _visible.ndim == 2:
                        # Swallowed particles park at the BH centre
                        # in the bake; move invisible points far
                        # outside the clip so none glow through
                        # the shadow disc.
                        def _hide_swallowed(f_idx, ctx, obj=p_obj,
                                            visible=_visible):
                            row = visible[min(f_idx,
                                              len(visible) - 1)]
                            if bool(row.all()):
                                return
                            mesh = obj.data
                            co = np.empty(len(mesh.vertices) * 3,
                                          dtype=np.float32)
                            mesh.vertices.foreach_get("co", co)
                            co = co.reshape(-1, 3)
                            co[~row.astype(bool)] = 1.0e5
                            mesh.vertices.foreach_set(
                                "co", co.reshape(-1))
                            mesh.update()
                        frame_updaters.append(_hide_swallowed)
                    if actor.get("capture"):
                        if list((actor["capture"].get(
                                "counter_keys") or [])) != [
                                "swallowed_count", "survived_count"]:
                            raise RuntimeError(
                                f"particle_swarm {aid} capture "
                                "counter_keys must be swallowed "
                                "and survived (T6.5)")
                        phase6_seen.add("capture")
                    if actor.get("tidal_disruption"):
                        visible_from = int(actor.get(
                            "visible_from_frame",
                            actor.get("breach_frame", 0)))
                        if visible_from > 0:
                            _keyframe_visibility_window(
                                p_obj, visible_from,
                                n_frames - 1, n_frames)
                        phase6_seen.add("tidal_disruption")
                        _td = actor["tidal_disruption"]
                        pending_tde_jets.append({
                            "aid": aid,
                            "bh_body": str(_td.get("bh_body")
                                           or "Black hole"),
                            "jet_power": _jet if _jet is not None
                            else truth_data.get("jet_power"),
                            "citation": str(_td.get(
                                "jet_class_citation") or ""),
                        })
                    if actor.get("meteor_stream"):
                        phase6_seen.add("meteor_stream")
                    continue
            off_key = actor.get("offsets_key")
            par_key = actor.get("parent_key")
            if p_file:
                raise RuntimeError(
                    f"particle_swarm actor {aid} particles_file "
                    f"{p_file!r} not found beside truth or out; "
                    "re-bake, never drop a declared swarm silently")
            if off_key not in truth_data or par_key not in truth_data:
                raise RuntimeError(
                    f"particle_swarm actor {aid} has no particles "
                    "file and offsets/parent keys "
                    f"{off_key!r}/{par_key!r} missing from truth; "
                    "re-bake")
            if True:
                offsets = truth_data[off_key].astype(np.float32)
                parents = truth_data[par_key].astype(np.float32)
                cnt = len(offsets)
                cols = np.ones((cnt, 4), dtype=np.float32)
                p_obj = build_point_cloud_starfield(
                    name=f"{aid}_Swarm",
                    positions=offsets + parents[0][None, :],
                    radii=np.full(cnt, 0.035, dtype=np.float32),
                    colors_linear=cols,
                    strengths=np.full(cnt, 1.4, dtype=np.float32),
                    subdivisions=1,
                )
                swarm_tracks.append({"mode": "static", "obj": p_obj, "parents": parents})

        elif kind == "potential_sheet":
            palette = str(actor.get("palette", "matte_grey"))
            is_neon = palette == "neon"
            he = float(actor.get("half_extent_units", 95.0))
            smat = make_silicone_sheet_material(
                base_hex="#060714" if is_neon else "#33373E",
                grid_lines=True if is_neon else bool(actor.get("grid_lines", True)),
                contour_lines=bool(actor.get("contour_lines", True)),
                palette=palette,
                half_extent=he,
            )
            sobj, suv = create_sheet_object(f"{aid}_Sheet", int(actor.get("grid_res", 384)), smat, uniform=True)
            sheet_actors.append({"obj": sobj, "uv": suv, "half_extent": he, "wells": list(actor.get("wells", []))})

        elif kind == "reference_geometry":
            gtype = actor.get("geom_type", "circle")
            c_key = actor.get("center_key")
            if c_key not in truth_data:
                raise RuntimeError(
                    f"reference_geometry actor {aid} center_key "
                    f"{c_key!r} missing from truth; re-bake")
            c_pos = truth_data[c_key].astype(np.float64)
            t_key = actor.get("target_key")
            t_pos = truth_data[t_key].astype(np.float64) if (t_key and t_key in truth_data) else None
            col = str(actor.get("color_hex", "#4CC9F0"))
            rad = float(actor.get("radius_units", 1.0))
            alpha_v = float(actor.get("alpha", 0.35))
            if gtype == "synodic_chord_web":
                # Rig v7 Phase 3: chords accumulate in birth
                # buckets. Each bucket hides until its last chord
                # is born, then age-grades: fresh chords bright,
                # old chords settle to a caustic web, conjunction
                # weight keeps cusp chords stronger. Cusp pulses
                # mark each inferior conjunction at its baked
                # midpoint for a short window.
                start_arr = truth_data[actor["chord_start_key"]].astype(np.float64)
                end_arr = truth_data[actor["chord_end_key"]].astype(np.float64)
                birth_arr = truth_data[actor["chord_birth_key"]].astype(np.int64)
                weight_arr = truth_data[actor["chord_weight_key"]].astype(np.float64)
                if len(start_arr) != len(end_arr) or len(start_arr) < 1:
                    raise RuntimeError(
                        f"synodic_chord_web actor {aid} chord arrays "
                        "are empty or mismatched; re-bake")
                buckets = []
                bucket_size = 8
                for b0 in range(0, len(start_arr), bucket_size):
                    b1 = min(len(start_arr), b0 + bucket_size)
                    bmat = _make_translucent_emissive_material(
                        f"Mat_{aid}_Chords_{b0 // bucket_size}", col,
                        alpha=alpha_v, strength=0.38)
                    bobj = build_synodic_chord_web(
                        f"{aid}_Chords_{b0 // bucket_size}",
                        start_arr[b0:b1], end_arr[b0:b1],
                        material=bmat, camera_obj=cam,
                        fov_x_deg=fov_x_deg, width_px=float(width),
                        target_px=0.9)
                    bobj.hide_render = True
                    bobj.hide_viewport = True
                    buckets.append((
                        bobj, bmat, int(birth_arr[b1 - 1]),
                        float(np.mean(birth_arr[b0:b1])),
                        float(np.mean(weight_arr[b0:b1]))))
                pulses = []
                for ci, conj in enumerate(actor.get("conjunctions") or []):
                    pmat = _make_translucent_emissive_material(
                        f"Mat_{aid}_Cusp_{ci}", "#FFF6E5",
                        alpha=0.0, strength=2.2)
                    bpy.ops.mesh.primitive_uv_sphere_add(
                        segments=24, ring_count=12, radius=0.16,
                        location=tuple(float(v) for v in conj["cusp_xyz"]))
                    pobj = bpy.context.active_object
                    pobj.name = f"{aid}_Cusp_{ci}"
                    pobj.data.materials.append(pmat)
                    pobj.hide_render = True
                    pobj.hide_viewport = True
                    pulses.append((pobj, pmat, int(conj["frame"])))

                def _drive_chord_web(f_idx, ctx, _buckets=buckets,
                                     _pulses=pulses, _alpha=alpha_v):
                    for bobj, bmat, birth_last, birth_mean, weight in _buckets:
                        visible = f_idx >= birth_last
                        bobj.hide_render = not visible
                        bobj.hide_viewport = not visible
                        if visible:
                            age = max(0.0, float(f_idx) - birth_mean)
                            grade = 0.12 + 0.88 * math.exp(-age / 900.0)
                            flash = 1.0 + 0.8 * math.exp(-age / 18.0)
                            _set_translucent_alpha(
                                bmat, _alpha * grade * flash
                                * (0.55 + 0.45 * weight))
                    for pobj, pmat, conj_frame in _pulses:
                        dt_f = abs(float(f_idx) - float(conj_frame))
                        visible = dt_f <= 45.0
                        pobj.hide_render = not visible
                        pobj.hide_viewport = not visible
                        if visible:
                            pulse = math.exp(-0.5 * (dt_f / 16.0) ** 2)
                            _set_translucent_alpha(pmat, 0.75 * pulse)
                            scale = 0.7 + 0.9 * pulse
                            pobj.scale = (scale, scale, scale)

                frame_updaters.append(_drive_chord_web)
            elif gtype == "hill_sphere":
                robj = _build_wire_sphere(f"{aid}_HillSphere", rad, col)
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})
            elif gtype == "dashed_circle":
                dash_l = float(actor.get("dash_length", 0.5))
                gap_l = float(actor.get("gap_length", 0.35))
                frac = max(0.05, min(0.95, dash_l / max(dash_l + gap_l, 1e-6)))
                rmat = make_emissive_material(f"Mat_{aid}_{gtype}", col, strength=1.1)
                robj = build_dashed_circle(
                    f"{aid}_{gtype}",
                    radius=rad,
                    dash_fraction=frac,
                    material=rmat,
                    camera_obj=cam,
                    fov_x_deg=fov_x_deg,
                    width_px=float(width),
                )
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})
            elif gtype == "swept_sector":
                a0 = math.radians(float(actor.get("angle_start_deg", 0.0)))
                a1 = math.radians(float(actor.get("angle_end_deg", 90.0)))
                ang = np.linspace(a0, a1, 48)
                arc_pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros_like(ang)])
                fmat = _make_translucent_emissive_material(f"Mat_{aid}_{gtype}", col, alpha=alpha_v, strength=1.2)
                robj = build_swept_area_fan(f"{aid}_{gtype}", (0.0, 0.0, 0.0), arc_pts, material=fmat)
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})
            elif gtype == "connector_strut":
                end0 = t_pos[0] if t_pos is not None else (c_pos[0] + np.array([rad, 0.0, 0.0]))
                smat = make_emissive_material(f"Mat_{aid}_{gtype}", col, strength=1.4)
                robj = build_connector_strut(
                    f"{aid}_{gtype}",
                    c_pos[0],
                    end0,
                    camera_obj=cam,
                    fov_x_deg=fov_x_deg,
                    width_px=float(width),
                    material=smat,
                )
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})
            elif gtype == "slope_tangent":
                dir0 = (t_pos[0] - c_pos[0]) if t_pos is not None else np.array([1.0, 0.0, 0.0])
                tmat = make_emissive_material(f"Mat_{aid}_{gtype}", col, strength=1.4)
                robj = build_slope_tangent(
                    f"{aid}_{gtype}",
                    c_pos[0],
                    dir0,
                    half_length=rad,
                    camera_obj=cam,
                    fov_x_deg=fov_x_deg,
                    width_px=float(width),
                    material=tmat,
                )
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})
            else:
                ang = np.linspace(0.0, 2.0 * math.pi, 97, endpoint=True)
                pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros_like(ang)])
                cmat = make_tapered_trail_material(
                    f"Mat_{aid}_{gtype}",
                    color_hex=col,
                    head_strength=0.65,
                    tail_strength=0.65,
                    tail_alpha=max(0.1, alpha_v),
                    alpha_power=1.0,
                )
                robj = build_curve_object(
                    f"{aid}_{gtype}",
                    pts,
                    camera_obj=cam,
                    fov_x_deg=fov_x_deg,
                    width_px=float(width),
                    target_px=2.0,
                    r_min=0.005,
                    r_max=0.03,
                    profile_segments=6,
                    material=cmat,
                )
                ref_tracks.append({"kind": gtype, "obj": robj, "pos": c_pos, "target": t_pos, "radius": rad})

        elif kind == "body_vectors":
            okey = actor.get("origin_key")
            dkey = actor.get("dir_key")
            if okey not in truth_data or dkey not in truth_data:
                raise RuntimeError(
                    f"body_vectors actor {aid} origin/dir keys "
                    f"{okey!r}/{dkey!r} missing from truth; re-bake")
            if True:
                vmat = make_emissive_material(f"Mat_{aid}_Vector", str(actor.get("color_hex", "#4CC9F0")), strength=2.2)
                orig_arr = truth_data[okey].astype(np.float64)
                dir_arr = truth_data[dkey].astype(np.float64)
                aobj = build_arrowhead(
                    f"{aid}_Vector",
                    origin=orig_arr[0],
                    direction=dir_arr[0],
                    length=float(actor.get("length_units", 1.5)),
                    material=vmat,
                )
                vector_tracks.append({"obj": aobj, "origin": orig_arr, "dir": dir_arr})

        else:
            raise RuntimeError(
                f"unknown actor kind {kind!r} (actor {aid}); the "
                "runner has no builder for it and a declared actor "
                "never drops silently")

    # Declared jets/dust for a rung this film never draws would
    # silently render nothing; fail loud instead.
    for _field in ("black_hole_jets", "black_hole_dust_torus"):
        _missing = [n for n in phase2_cfg[_field] if n not in bh_rungs_seen]
        if _missing:
            raise RuntimeError(
                f"look.{_field} declares {_missing} but no black_holes "
                "ladder rung draws them in this package")

    # A declared Phase 3 feature whose actor kind never built would
    # silently render nothing; fail loud instead.
    for _feature, _kind in PHASE3_FEATURE_ACTOR_KINDS.items():
        if phase3_cfg[_feature] and _kind not in phase3_kinds_seen:
            raise RuntimeError(
                f"look.{_feature} is declared but no {_kind} actor "
                "draws it in this package")

    # A declared Phase 4 feature with no body to draw on would
    # silently render nothing; fail loud instead. Night lights
    # also need the physical surface style: schematic_matte builds
    # Earth without the night map.
    if phase4_cfg["earth_night_lights"]:
        if "earth" not in phase4_bodies_seen:
            raise RuntimeError(
                "look.earth_night_lights is declared but no Earth "
                "body was built in this package")
        if surface_style != "observatory_physical":
            raise RuntimeError(
                "look.earth_night_lights needs surface_style "
                "observatory_physical; schematic_matte builds Earth "
                "without night lights")
    if phase4_cfg["pulsar_beams"] and not any(
            "pulsar" in name for name in phase4_bodies_seen):
        raise RuntimeError(
            "look.pulsar_beams is declared but no pulsar body was "
            "built in this package")

    # A declared Phase 6 feature with no actor drawing it would
    # silently render nothing; fail loud instead.
    _phase6_required = []
    if phase6_cfg["limb_foreground"] is not None:
        _phase6_required.append("limb_foreground")
    if phase6_cfg["horizon_landmark"] is not None:
        _phase6_required.append("horizon_landmark")
    if phase6_cfg.get("script_shape_name") == \
            "simultaneous_spin_race":
        _phase6_required.append("comparative_lineup")
    if phase6_cfg["black_hole"]["declared"]:
        _phase6_required.append("black_hole")
    if phase6_cfg["pulsar"]["declared"]:
        _phase6_required.append("pulsar_magnetosphere")
    for _feature in _phase6_required:
        if _feature not in phase6_seen:
            raise RuntimeError(
                f"Phase 6 {_feature} is declared but no actor "
                "draws it in this package; re-bake or remove the "
                "declaration")
    for _actor in pkg.get("actors", []):
        for _key in ("ensemble", "capture", "tidal_disruption",
                     "vector_field", "meteor_stream"):
            if _actor.get(_key) and _key not in phase6_seen:
                raise RuntimeError(
                    f"actor {_actor.get('id')} declares {_key} "
                    "but the runner did not draw it in this "
                    "package")

    for _obj in bpy.data.objects:
        if _obj.get("bh_lens") and _obj not in billboard_objs:
            billboard_objs.append(_obj)

    # TDE bipolar jets driven by baked jet_power (t^-5/3): cones
    # at the BH body, length/alpha scaled per frame. Zero power
    # before breach hides them; missing jet_power fails loud.
    for _pending in pending_tde_jets:
        _jet_arr = _pending["jet_power"]
        if _jet_arr is None or len(_jet_arr) == 0:
            raise RuntimeError(
                f"tidal_disruption actor {_pending['aid']} declares "
                "jets but the bake carries no jet_power; re-bake")
        _bh_track = next(
            (bt for bt in body_tracks
             if bt["name"].strip().lower()
             == _pending["bh_body"].strip().lower()), None)
        if _bh_track is None:
            raise RuntimeError(
                f"tidal_disruption actor {_pending['aid']} BH body "
                f"{_pending['bh_body']!r} was not built")
        _jet_mat = _make_translucent_emissive_material(
            f"Mat_{_pending['aid']}_Jet", "#A8E6CF",
            alpha=0.0, strength=2.6)
        _jet_objs = []
        for _sign, _label in ((1.0, "north"), (-1.0, "south")):
            bpy.ops.mesh.primitive_cone_add(
                vertices=32, radius1=0.35, radius2=0.02, depth=4.0,
                location=tuple(_bh_track["pos"][0]))
            _cone = bpy.context.active_object
            _cone.name = f"{_pending['aid']}_jet_{_label}"
            _cone.data.materials.append(_jet_mat)
            _jet_objs.append((_cone, _sign))
        _jet_max = float(np.max(_jet_arr)) or 1.0
        def _drive_jets(f_idx, ctx, objs=_jet_objs, mat=_jet_mat,
                        track=_bh_track, power=_jet_arr,
                        peak=_jet_max):
            frac = float(power[min(f_idx, len(power) - 1)]) / peak
            frac = max(0.0, min(1.0, frac))
            centre = track["pos"][f_idx]
            length = 0.2 + 3.8 * frac
            for cone, sign in objs:
                cone.hide_render = frac <= 0.001
                cone.location = (float(centre[0]), float(centre[1]),
                                 float(centre[2])
                                 + sign * length / 2.0)
                cone.rotation_euler = (
                    0.0 if sign > 0 else math.pi, 0.0, 0.0)
                cone.scale = (0.4 + 0.6 * frac, 0.4 + 0.6 * frac,
                              length / 4.0)
            _set_translucent_alpha(mat, 0.55 * frac)
        frame_updaters.append(_drive_jets)

    # Hidden cast re-applied after the actor loop: horizon
    # staging hides tracks built before it, so a horizon actor
    # listed first in a spec would leave its cast drawn while
    # anchors point at the stage (Spark closure Dec 17, 2026).
    for bt in body_tracks:
        if bt["name"].strip().lower() in hidden_anchor_names:
            bt["obj"].hide_render = True
            for _child in bt["obj"].children:
                _child.hide_render = True

    # Limb foreground staging (earthset): the patch is a local POV
    # stage, not heliocentric geometry. Per frame it sits between
    # camera and Earth, clear of Earth's drawn sphere, offset
    # below the sightline, facing the camera. The ephemeris Sun
    # and Moon markers (inside the 22-unit Earth) are hidden and
    # sunlight is directional, never a point inside Earth.
    if limb_state.get("obj") is not None:
        hidden_anchor_names |= {"sun", "moon"}
        for bt in body_tracks:
            if bt["name"].strip().lower() in ("sun", "moon"):
                bt["obj"].hide_render = True
                for _child in bt["obj"].children:
                    _child.hide_render = True
        _earth_track = next(
            (bt for bt in body_tracks
             if bt["name"].strip().lower() == "earth"), None)
        def _stage_limb(f_idx, ctx, state=limb_state,
                        earth=_earth_track):
            if earth is None:
                return
            cam_pos = np.asarray(ctx["cam_pos"], dtype=np.float64)
            earth_pos = np.asarray(earth["pos"][f_idx],
                                   dtype=np.float64)
            to_cam = cam_pos - earth_pos
            dist = float(np.linalg.norm(to_cam)) or 1.0
            to_cam = to_cam / dist
            # Patch centre clear of Earth surface + patch radius,
            # dropped below the Earth sightline into the lower
            # foreground.
            clear = float(earth["radius"]) + state["radius"] + 1.0
            along = min(clear, max(dist * 0.55, clear * 0.6))
            up = np.array([0.0, 0.0, 1.0])
            side = np.cross(to_cam, up)
            if float(np.linalg.norm(side)) < 1e-9:
                side = np.array([1.0, 0.0, 0.0])
            side = side / float(np.linalg.norm(side))
            down = np.cross(side, to_cam)
            centre = (earth_pos + to_cam * along
                      + down * state["radius"] * 0.85)
            obj = state["obj"]
            obj.location = tuple(float(v) for v in centre)
            # Local +X is the patch outward normal (centre lon 0);
            # aim it at the camera.
            from mathutils import Vector
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Vector(
                (1.0, 0.0, 0.0)).rotation_difference(
                    Vector(tuple(float(v) for v in to_cam)))
            state["anchor"]["pos"] = tuple(
                float(v) for v in centre)
        frame_updaters.append(_stage_limb)

    # SunLight always present, drawn Sun or not (Rig v6 Phase 1).
    _force_dir = limb_state.get("obj") is not None
    sun_light_obj, sun_fill_obj = _ensure_sun_lights(
        scene, sun_dir_arr[0] if n_frames else np.asarray(SUN_FALLBACK_DIRECTION),
        sun_body_obj, force_directional=_force_dir)
    sun_light_is_directional = sun_body_obj is None or _force_dir
    body_keys: dict[str, Any] = {}
    if not sun_light_is_directional:
        body_keys = _ensure_body_key_lights(
            scene, sun_light_obj,
            {bt["name"]: bt["obj"] for bt in body_tracks
             if bt["name"].strip().lower() != "sun"})

    if preview:
        render_set = set(select_preview_frames(manifest))
        if pkg.get("visual_bar") == "v7" and n_frames > 2:
            # V1-V7 samples u=0/.25/.50/.85 plus each sample's next
            # frame for the V7 adjacent-occupancy jump. Exact
            # indices, matching verify_visual_craft.build_v7_report.
            for _u in (0.0, 0.25, 0.50, 0.85):
                _idx = min(n_frames - 2,
                           int(round(_u * (n_frames - 1))))
                render_set.update({_idx, _idx + 1})
        png_dir = out_dir / "preview_3d"
        loop_start, loop_end = 0, n_frames
        # Purge stale preview frames outside the current render
        # set: a camera-curve change alters the selector, and
        # leftover frames from the previous shot were composited
        # and gated as if current (moons mid occupancy read the
        # superseded stepped-camera frame verbatim).
        if png_dir.is_dir():
            for _stale in png_dir.glob("frame_*.png"):
                try:
                    _idx = int(_stale.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                if _idx not in render_set:
                    _stale.unlink()
    else:
        loop_start, loop_end = resolve_frame_range(n_frames, frame_start, frame_end)
        render_set = set(range(loop_start, loop_end))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)
    if not preview and frame_start is None:
        # ARCH-01: purge stale frames_3d when inputs changed.
        # Sharded runs purge once in render_sharded.py before
        # launching workers (frame_start set), never per shard.
        from blender_kit.render_stamp import (
            compute_render_stamp, ensure_frames_fresh)
        ensure_frames_fresh(png_dir, compute_render_stamp(
            truth_path=truth_path, package_path=pkg_p,
            manifest_path=m_path, spec_path=spec_path))

    anchors_frames: list[dict[str, Any]] = []
    for f_idx in range(loop_start, loop_end):
        m_frame = frames_meta[f_idx]
        pts_map: dict[str, np.ndarray] = {}
        rad_map: dict[str, float] = {}

        sun_pos_f = None
        for bt in body_tracks:
            if bt["name"].strip().lower() == "sun":
                sun_pos_f = bt["pos"][f_idx]
                break
        sun_dir_f = sun_dir_arr[f_idx] if f_idx < len(sun_dir_arr) else np.asarray(SUN_FALLBACK_DIRECTION)
        if sun_light_is_directional:
            _orient_directional_light(sun_light_obj, sun_dir_f)
        _orient_directional_light(sun_fill_obj, -sun_dir_f)

        for bt in body_tracks:
            p = bt["pos"][f_idx]
            bt["obj"].location = (float(p[0]), float(p[1]), float(p[2]))
            if bt["quat"] is not None:
                q = bt["quat"][f_idx]
                bt["obj"].rotation_mode = "QUATERNION"
                bt["obj"].rotation_quaternion = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            if "hit" in bt:
                # Orbit-event beat marker, baked from the same
                # phase crossings as the audio drums: the radial
                # line segment on this orbit blinks slightly on
                # the event frame (resting alpha 0.34, peak 0.64,
                # no swell), with a muted dot flare; the dot fades
                # out when the orbit rate outruns the frame rate.
                hit_v = float(bt["hit"][min(f_idx, len(bt["hit"]) - 1)])
                blink_v = float(bt["marker_blink"][
                    min(f_idx, len(bt["marker_blink"]) - 1)])
                dot_v = float(bt["dot_alpha"][
                    min(f_idx, len(bt["dot_alpha"]) - 1)])
                scale_v = max(dot_v, 0.001) * (1.0 + 0.18 * hit_v)
                bt["obj"].scale = (scale_v, scale_v, scale_v)
                flare = bt["flare_obj"]
                flare.location = (float(p[0]), float(p[1]),
                                  float(p[2]))
                flare_s = 0.25 + 1.15 * hit_v
                flare.scale = (flare_s, flare_s, flare_s)
                _set_translucent_alpha(
                    bt["flare_mat"], 0.35 * hit_v * max(dot_v, 0.15))
                _set_translucent_alpha(
                    bt["marker_line_mat"], 0.34 + 0.30 * blink_v)
            if bt["name"].strip().lower() != "sun":
                # True per-body direction when the Sun is drawn, else
                # the baked heliocentric sun_dir_scene for this frame.
                if sun_pos_f is not None:
                    s_vec = np.asarray(sun_pos_f, dtype=np.float64) - np.asarray(p, dtype=np.float64)
                    s_n = float(np.linalg.norm(s_vec))
                    s_u = s_vec / s_n if s_n > 1e-9 else sun_dir_f
                else:
                    s_u = sun_dir_f
                if bt["name"] in body_keys:
                    _orient_directional_light(body_keys[bt["name"]], s_u)
                for holder in (bt["obj"], *bt["obj"].children):
                    for mat in getattr(holder.data, "materials", []):
                        if mat and mat.use_nodes and "SunDirection" in mat.node_tree.nodes:
                            sd = mat.node_tree.nodes["SunDirection"]
                            sd.inputs["X"].default_value = float(s_u[0])
                            sd.inputs["Y"].default_value = float(s_u[1])
                            sd.inputs["Z"].default_value = float(s_u[2])
            pts_map[bt["name"]] = p
            rad_map[bt["name"]] = bt["radius"]

        for rt in ref_tracks:
            gtype = rt["kind"]
            p = rt["pos"][f_idx]
            if gtype == "connector_strut":
                t_arr = rt["target"]
                end_p = t_arr[f_idx] if t_arr is not None else (p + np.array([rt["radius"], 0.0, 0.0]))
                update_connector_strut(rt["obj"], p, end_p)
            elif gtype == "slope_tangent":
                t_arr = rt["target"]
                dir_p = (t_arr[f_idx] - p) if t_arr is not None else np.array([1.0, 0.0, 0.0])
                update_slope_tangent(rt["obj"], p, dir_p, half_length=rt["radius"])
            else:
                rt["obj"].location = (float(p[0]), float(p[1]), float(p[2]))

        # Swarms, arrows and sheets feed pixels, never HUD anchors, so
        # preview only rebuilds them on frames it draws.
        drawn = f_idx in render_set
        for sw in swarm_tracks if drawn else ():
            if sw.get("mode") == "integrated":
                set_particle_frame(sw["obj"], sw["pos"], f_idx)
            else:
                p = sw["parents"][f_idx] - sw["parents"][0]
                sw["obj"].location = (float(p[0]), float(p[1]), float(p[2]))

        for vt in vector_tracks if drawn else ():
            update_arrowhead(vt["obj"], vt["origin"][f_idx], vt["dir"][f_idx])

        for sa in sheet_actors if drawn else ():
            wells_f = []
            for w in sa["wells"]:
                w_val = float(truth_data[w["W_key"]][f_idx]) if w.get("W_key") in truth_data else float(w["W"])
                e_val = float(truth_data[w["eps_key"]][f_idx]) if w.get("eps_key") in truth_data else float(w["eps"])
                r_val = float(truth_data[w["rcut_key"]][f_idx]) if w.get("rcut_key") in truth_data else float(w["r_cut"])
                wells_f.append({"x": float(w["x"]), "y": float(w["y"]), "W": w_val, "eps": e_val, "r_cut": r_val})
            update_sheet(sa["obj"], sa["uv"], (0.0, 0.0), sa["half_extent"], wells_f, None)

        # Multi-angle arcs override the flat baked elevation:
        # keep baked distance/target, take elevation/azimuth
        # from the quintic arc (14 -> 78 -> 30 -> 14, loop).
        cam_pos = np.asarray(m_frame["cam_pos"], dtype=np.float64)
        cam_target = np.asarray(m_frame["cam_target"],
                                dtype=np.float64)
        if phase6_cfg.get("multi_angle_arcs") and n_frames > 1:
            _elev, _azim = pulsar_arc_pose(f_idx / (n_frames - 1))
            _delta = cam_pos - cam_target
            _dist = float(np.linalg.norm(_delta)) or 1.0
            # Anchor arc azimuth 0 at the baked frame-0 azimuth
            # (from the manifest, so shards agree).
            _d0 = (np.asarray(frames_meta[0]["cam_pos"], dtype=np.float64)
                   - np.asarray(frames_meta[0]["cam_target"],
                                dtype=np.float64))
            _az0 = math.degrees(math.atan2(_d0[1], _d0[0]))
            _az = math.radians(_az0 + _azim)
            _el = math.radians(_elev)
            cam_pos = cam_target + _dist * np.array([
                math.cos(_el) * math.cos(_az),
                math.cos(_el) * math.sin(_az),
                math.sin(_el)])

        # Per-frame procedural hook, after rigid tracks and
        # before anchors/camera so HUD follows drawn geometry.
        _ctx = {"cam_pos": cam_pos, "cam_target": cam_target,
                "t_sec": float(m_frame.get("t_sec", f_idx / fps)),
                "n_frames": n_frames, "fps": fps}
        for _updater in frame_updaters:
            _updater(f_idx, _ctx)

        meta_map = {name: dict(meta)
                    for name, meta in anchor_meta.items()}
        merge_frame_anchors(pts_map, rad_map, static_anchors,
                            f_idx, hidden_anchor_names,
                            meta_map=meta_map)

        # Animated FOV (render polish): the manifest carries the
        # per-frame lens; anchors below project through it too.
        _frame_fov = m_frame.get("cam_fov_x_deg")
        if _frame_fov:
            cam.data.sensor_fit = "HORIZONTAL"
            cam.data.lens = float(
                (cam.data.sensor_width * 0.5)
                / math.tan(math.radians(float(_frame_fov)) * 0.5))
        apply_camera_pose(cam, cam_pos, cam_target, up_vec=m_frame.get("cam_up"),
                          flush=False)
        if cam.data.dof.use_dof:
            cam.data.dof.keyframe_insert("focus_distance", frame=f_idx)
        # BH lens discs billboard: face the camera every frame
        # instead of foreshortening as a flat XY circle.
        for _lens in billboard_objs:
            _to_cam = cam_pos - np.asarray(_lens.location,
                                           dtype=np.float64)
            if float(np.linalg.norm(_to_cam)) > 1e-9:
                _lens.rotation_mode = "QUATERNION"
                _lens.rotation_quaternion = Vector(
                    (0.0, 0.0, 1.0)).rotation_difference(
                        Vector(tuple(float(v) for v in
                                     _to_cam / np.linalg.norm(
                                         _to_cam))))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, fps)
        update_scene_frame(scene, f_idx)

        proj = project_world_points(
            scene, cam, pts_map, radii_world=rad_map,
            extra_meta={k: v for k, v in meta_map.items()
                        if k in pts_map})
        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": float(m_frame["t_sec"]),
                "t_yr": float(m_frame["t_yr"]),
                "rate_label": str(m_frame["rate_label"]),
                "anchors": proj,
            }
        )

        if f_idx in render_set:
            out_png = png_dir / f"frame_{f_idx:04d}.png"
            if not force and out_png.exists() and out_png.stat().st_size > 0:
                continue
            for tt in trail_tracks:
                if f_idx >= 1 or tt.get("preroll") is not None:
                    pts = tt["pos"][: f_idx + 1]
                    if tt.get("preroll") is not None and len(tt["preroll"]) > 0:
                        pts = np.vstack([tt["preroll"], pts])
                    if len(pts) > 400:
                        idx_sub = np.unique(np.round(np.linspace(0, len(pts) - 1, 400)).astype(int))
                        pts = pts[idx_sub]
                    if float(np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1))) > 1e-6:
                        update_curve_points(tt["obj"], pts)
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    if preview:
        # Stamp the preview with the bake it rendered from (Rig v5):
        # the composite refuses frames whose stamp no longer matches.
        import hashlib as _hl

        _h = _hl.sha256()
        with open(truth_path, "rb") as _fh:
            for _chunk in iter(lambda: _fh.read(1 << 20), b""):
                _h.update(_chunk)
        (png_dir / "bake_hash.json").write_text(json.dumps({
            "truth_frames_sha256": _h.hexdigest(),
            "num_frames": n_frames,
            "preview_frames": len(render_set),
        }, indent=2) + "\n", encoding="utf-8")
    anchors_target = Path(anchors_out) if anchors_out is not None else (out_dir / "screen_anchors.json")
    return write_screen_anchors(anchors_target, width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render composable v2 scene package in Blender 5.3.")
    parser.add_argument("--package", type=Path, default=None, help="Path to scene_package.json")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render keyframe-smart preview stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Fallback focal length in mm")
    add_shard_args(parser)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_scene_package(
        package_path=args.package,
        truth_path=args.truth,
        out_dir=args.out,
        manifest_path=args.manifest,
        preview=bool(args.preview),
        force=bool(args.force),
        spec_path=args.spec,
        samples=int(args.samples),
        lens_mm=float(args.lens),
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        anchors_out=Path(args.anchors_out) if args.anchors_out else None,
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
