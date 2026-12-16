"""Blender builders for interior, eclipse and magnetosphere actors.

Rig v6 Phase 3 part B: solid 3D Europa cutaway with real planar
cross-section walls, hero textured Earth with aurora ovals, glowing
dipole loops, magnetopause bow edge and solar-wind streaks, and an
eclipse umbra track on the textured Earth.

bpy is imported lazily inside each builder; pure geometry helpers stay
unit-testable outside Blender. Observatory Dark palette.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

LAYER_COLORS = {
    "metallic_core": (1.0, 0.62, 0.25, 1.0),
    "liquid_core": (1.0, 0.45, 0.16, 1.0),
    "silicate_mantle": (0.85, 0.38, 0.22, 1.0),
    "subsurface_ocean": (0.16, 0.55, 0.95, 1.0),
    "ice_crust": (0.85, 0.92, 1.0, 1.0),
    "rock_crust": (0.45, 0.40, 0.36, 1.0),
}


def _require_bpy() -> Any:
    try:
        import bpy
    except ImportError as exc:
        raise RuntimeError("v4_builders requires Blender (bpy)") from exc
    return bpy


def _material(bpy, name: str, rgba, emission: float = 0.35, alpha=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Emission Color"].default_value = rgba
    bsdf.inputs["Emission Strength"].default_value = emission
    if alpha is not None:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _sibling(name: str):
    """Load a blender_kit sibling module, package or standalone."""
    try:
        import importlib

        return importlib.import_module(f"blender_kit.{name}")
    except ImportError:
        import importlib

        return importlib.import_module(name)


def _curve_object(bpy, name: str, points, bevel_depth: float, material,
                  closed: bool = False):
    """Bevelled poly curve object; closed rings drop the duplicate end."""
    pts = np.asarray(points, dtype=float)
    if closed and len(pts) > 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = float(bevel_depth)
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    for point, co in zip(spline.points, pts):
        point.co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
    spline.use_cyclic_u = bool(closed)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        curve.materials.append(material)
    return obj


def wedge_sphere_points(radius: float, wedge_deg: float,
                        n_lat: int = 25, n_lon: int = 49) -> np.ndarray:
    """Sphere points with a wedge sector removed around +x."""
    half = math.radians(wedge_deg) / 2.0
    pts = []
    for lat in np.linspace(-math.pi / 2, math.pi / 2, n_lat):
        for lon in np.linspace(-math.pi, math.pi, n_lon):
            if abs(lon) < half:
                continue
            pts.append((radius * math.cos(lat) * math.cos(lon),
                        radius * math.cos(lat) * math.sin(lon),
                        radius * math.sin(lat)))
    return np.array(pts)


def build_interior_cutaway(model, radius_units: float = 6.0,
                           wedge_deg: float = 105.0, name: str = "interior",
                           min_thickness_units: float = 0.055,
                           layer_gap_units: float = 0.004,
                           solid_cutaway_walls: bool = True,
                           hero_world_texture: bool = True,
                           dem_slope_gain: float = 1.0):
    """Solid 3D cutaway: closed layer sectors with real walls (v6 P3).

    Every layer is a watertight annular sector (morphology.
    cutaway_shell_mesh_data): outer spherical surface, inner surface
    and two planar semicircular-annulus cross-section walls, so an
    oblique orbit never flattens to 2D circles. The outermost shell
    carries the hero surface texture (Europa mosaic / Earth stack);
    walls and inner surfaces carry the layer colour, ocean walls low
    roughness for a wet glisten, core walls higher emission. A
    bevelled rim curve traces each wall's outer edge. Thin shells
    are lifted to min_thickness_units and the lift is disclosed by
    sim_core.interior.cutaway_disclosure; a hairline radial gap
    between shells stops coincident-surface flicker and reads as a
    boundary seam on the walls. wedge_deg 0 draws closed spheres.
    solid_cutaway_walls=False keeps the legacy open shells (outer
    surface only) and hero_world_texture=False the flat layer
    colours, so undeclared films render as before Phase 3.
    dem_slope_gain scales relief normal strength where a normal map
    exists (Earth); the Europa mosaic has none.
    """
    bpy = _require_bpy()
    from sim_core.interior import InteriorLayer, InteriorModel, display_layers

    if not hasattr(model, "validate"):
        # scene_runner passes a SimpleNamespace of baked actor fields.
        model = InteriorModel(
            body=str(model.body), radius_km=float(model.radius_km),
            layers=tuple(InteriorLayer(
                name=str(layer.name), r_outer_km=float(layer.r_outer_km),
                kind=str(layer.kind), note=str(getattr(layer, "note", "")))
                for layer in model.layers),
            citation="baked interior actor")
    materials = _sibling("materials")
    morphology = _sibling("morphology")
    layers = display_layers(model, radius_units, min_thickness_units)
    objects = []
    for index, layer in enumerate(layers):
        rgba = LAYER_COLORS.get(layer.kind, (0.8, 0.8, 0.8, 1.0))
        emission = 0.65 if "core" in layer.kind else 0.35
        roughness = 0.12 if layer.kind == "subsurface_ocean" else 0.38
        wall_mat = materials.make_cutaway_wall_material(
            f"{name}_{layer.kind}_wall_mat", rgba,
            emission=emission, roughness=roughness)
        is_outer = index == len(layers) - 1
        if is_outer and hero_world_texture \
                and model.body.strip().lower() == "europa":
            outer_mat = materials.make_europa_cutaway_material(
                f"{name}_europa_surface_mat")
        elif is_outer and hero_world_texture \
                and model.body.strip().lower() == "earth":
            try:
                outer_mat = materials.make_earth_hero_material(
                    f"{name}_earth_surface_mat",
                    normal_strength=0.45 * float(dem_slope_gain))
            except FileNotFoundError:
                outer_mat = wall_mat
        else:
            outer_mat = wall_mat
        obj_name = f"{name}_{layer.kind}"
        if wedge_deg <= 0:
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=layer.r_outer_units, segments=64, ring_count=32)
            obj = bpy.context.active_object
            obj.name = obj_name
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.materials.append(outer_mat)
            objects.append(obj)
            continue
        r_inner = layer.r_inner_units
        if r_inner > 0:
            r_inner = min(r_inner + float(layer_gap_units),
                          layer.r_outer_units - 0.001)
        data = morphology.cutaway_shell_mesh_data(
            r_inner, layer.r_outer_units, wedge_deg=float(wedge_deg))
        if not solid_cutaway_walls:
            keep = [i for i, m in enumerate(data["face_material"]) if m == 0]
            data = {**data,
                    "faces": [data["faces"][i] for i in keep],
                    "face_material": data["face_material"][keep],
                    "face_smooth": data["face_smooth"][keep]}
        mesh = bpy.data.meshes.new(obj_name)
        mesh.from_pydata([tuple(p) for p in data["verts"]], [],
                         data["faces"])
        mesh.update()
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            uv_layer.data[loop.index].uv = tuple(data["uvs"][loop.vertex_index])
        mesh.materials.append(outer_mat)
        mesh.materials.append(wall_mat)
        for poly, mat_index, smooth in zip(
                mesh.polygons, data["face_material"], data["face_smooth"]):
            poly.material_index = 0 if int(mat_index) == 0 else 1
            poly.use_smooth = bool(smooth)
        obj = bpy.data.objects.new(obj_name, mesh)
        bpy.context.collection.objects.link(obj)
        objects.append(obj)
        if not solid_cutaway_walls:
            continue
        rim_mat = _material(
            bpy, f"{obj_name}_rim_mat",
            tuple(min(1.0, c * 1.25) for c in rgba[:3]) + (1.0,),
            emission=0.8)
        for side in ("start", "end"):
            rim_points = morphology.cutaway_rim_points(
                layer.r_outer_units, wedge_deg=float(wedge_deg), side=side)
            objects.append(_curve_object(
                bpy, f"{obj_name}_rim_{side}", rim_points,
                bevel_depth=0.016 * float(radius_units) / 6.0,
                material=rim_mat))
    return objects


def cone_points(r_start: float, r_end: float, length: float,
                n: int = 49) -> tuple[np.ndarray, np.ndarray]:
    """Two rings of a shadow cone along +x."""
    angs = np.linspace(0.0, 2.0 * math.pi, n)
    start = np.column_stack([np.zeros(n), r_start * np.cos(angs),
                             r_start * np.sin(angs)])
    end = np.column_stack([np.full(n, length), r_end * np.cos(angs),
                           r_end * np.sin(angs)])
    return start, end


def build_eclipse_cone(cone, scale: float = 1.0 / 50_000.0,
                       length_km: float = 380_000.0, name: str = "eclipse",
                       earth_xyz=None, moon_xyz=None,
                       earth_radius_units: float | None = None,
                       eclipse_umbra_track: bool = False,
                       umbra_units: float = 0.16,
                       penumbra_units: float = 0.42,
                       umbra_track_direction=None,
                       umbra_track_arc_deg: float = 70.0):
    """Translucent umbra and penumbra cones along +x.

    The umbra track is opt-in and needs explicit Earth/Moon scene
    anchors; without them it raises instead of referencing
    undefined locals (the old copy-pasted block).
    """
    bpy = _require_bpy()
    objects = []
    for label, radius_km, rgba, alpha in (
            ("penumbra", cone.penumbra_radius_km, (0.5, 0.55, 0.7, 1.0), 0.10),
            ("umbra", max(cone.umbra_radius_km, 0.0), (0.02, 0.02, 0.05, 1.0), 0.45)):
        bpy.ops.mesh.primitive_cone_add(
            radius1=radius_km * scale, radius2=0.0,
            depth=length_km * scale, vertices=64)
        obj = bpy.context.active_object
        obj.name = f"{name}_{label}"
        obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
        obj.data.materials.append(_material(
            bpy, obj.name + "_mat", rgba, emission=0.05, alpha=alpha))
        objects.append(obj)
    if eclipse_umbra_track or earth_radius_units is not None:
        if earth_xyz is None or moon_xyz is None:
            raise ValueError(
                "eclipse umbra track needs earth_xyz and moon_xyz "
                "scene anchors")
        earth = np.asarray(earth_xyz, dtype=float)
        moon = np.asarray(moon_xyz, dtype=float)
        seg_len = float(np.linalg.norm(moon - earth))
        if seg_len <= 1e-9:
            raise ValueError("eclipse track needs distinct anchors")
        if earth_radius_units is None:
            earth_radius_units = 0.3
        start_dir = (moon - earth) / seg_len
        track_dir = umbra_track_direction
        if track_dir is None:
            track_dir = np.cross(np.array([0.0, 0.0, 1.0]), start_dir)
            if np.linalg.norm(track_dir) <= 1e-9:
                track_dir = np.array([0.0, 1.0, 0.0])
        objects.extend(build_eclipse_umbra_track(
            earth, float(earth_radius_units), start_dir, track_dir,
            umbra_radius=float(umbra_units),
            penumbra_radius=float(penumbra_units),
            name=name + "_track", arc_deg=float(umbra_track_arc_deg)))
    return objects


def build_magnetosphere_shell(r0: float, alpha: float,
                              radius_units_per_re: float = 0.8,
                              name: str = "magnetosphere",
                              aurora_latitude_deg: float | None = None,
                              solar_wind_speed_km_s: float = 400.0,
                              include_aurora: bool = True,
                              include_dipole_loops: bool = True,
                              include_solar_wind: bool = True,
                              sun_direction=(1.0, 0.0, 0.0),
                              aurora_ovals: bool | None = None,
                              dipole_loops: bool | None = None,
                              magnetopause_bow_edge: bool | None = None,
                              solar_wind_streaks: bool | None = None,
                              hero_world_texture: bool | None = None,
                              aurora_oval_lat_deg: float | None = None,
                              dem_slope_gain: float = 1.0):
    """Hero Earth magnetosphere (Rig v6 Phase 3 part B).

    Textured Earth (day/clouds/ocean-spec/normal/night stack) at the
    origin, 1 RE at radius_units_per_re, inside: a translucent Shue
    magnetopause shell with a glowing bow-edge ring on the surface
    and a fainter bow-shock ring at 1.30x standoff, glowing bevelled
    dipole loops in eight meridian planes (inner L brightest),
    green-violet aurora curtains on both magnetic ovals, and
    solar-wind streaks deflecting around the shell. Scene frame is
    x toward the Sun, z north; the dipole tilt lives in the loop and
    oval geometry, so the Earth texture pole stays on z.

    aurora_latitude_deg defaults from the compression: quiet r0 near
    10 RE puts the oval near 67 deg, a G5 nose at 5.7 RE near 61 deg.
    Callers with density/Bz should pass
    sim_core.magnetosphere.auroral_oval_latitude_deg instead.
    The Phase 3 declaration kwargs (aurora_ovals, dipole_loops,
    magnetopause_bow_edge, solar_wind_streaks, hero_world_texture)
    override the include_* defaults when not None, so scene_runner
    can pass explicit False for undeclared films and keep the legacy
    shell. dem_slope_gain scales the Earth relief normal strength.
    Returns a dict: shell, earth, field_lines, aurora, bow_edges,
    solar_wind.
    """
    from sim_core.magnetosphere import (
        BOW_SHOCK_STANDOFF_FACTOR, DIPOLE_LOOP_L_SHELLS,
        magnetopause_bow_edge_points, magnetopause_radius_re,
        magnetopause_shell, magnetopause_shell_faces,
        solar_wind_streaks as _solar_wind_streaks_fn)

    bpy = _require_bpy()
    materials = _sibling("materials")
    morphology = _sibling("morphology")
    if aurora_ovals is not None:
        include_aurora = bool(aurora_ovals)
    if dipole_loops is not None:
        include_dipole_loops = bool(dipole_loops)
    if solar_wind_streaks is not None:
        include_solar_wind = bool(solar_wind_streaks)
    if aurora_oval_lat_deg is not None:
        aurora_latitude_deg = float(aurora_oval_lat_deg)
    scale = float(radius_units_per_re)
    storm = min(max((8.5 - float(r0)) / 3.5, 0.0), 1.0)

    pts = magnetopause_shell(r0, alpha) * scale
    mesh = bpy.data.meshes.new(name + "_shell")
    mesh.from_pydata([tuple(p) for p in pts], [],
                     magnetopause_shell_faces())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    shell = bpy.data.objects.new(name + "_shell", mesh)
    bpy.context.collection.objects.link(shell)
    if magnetopause_bow_edge is False:
        mesh.materials.append(_material(
            bpy, name + "_shell_mat", (0.30, 0.76, 0.94, 1.0),
            emission=0.15, alpha=0.18))
    else:
        mesh.materials.append(materials.make_magnetopause_bow_material(
            name + "_shell_mat", strength=1.15))

    # Bow edge: glowing ring on the Shue surface at the flank turn,
    # plus the bow-shock ring scaled to its standoff.
    bow_edges = []
    if magnetopause_bow_edge is not False:
        edge_mat = _material(bpy, name + "_bow_edge_mat",
                             (0.45, 0.90, 1.0, 1.0), emission=2.2)
        bow_edges.append(_curve_object(
            bpy, name + "_bow_edge",
            magnetopause_bow_edge_points(r0, alpha, theta_deg=80.0) * scale,
            bevel_depth=0.030 * scale, material=edge_mat, closed=True))
        shock_mat = _material(bpy, name + "_bow_shock_mat",
                              (0.55, 0.80, 1.0, 1.0), emission=0.9, alpha=0.55)
        bow_edges.append(_curve_object(
            bpy, name + "_bow_shock_edge",
            magnetopause_bow_edge_points(
                r0, alpha, theta_deg=72.0,
                scale=BOW_SHOCK_STANDOFF_FACTOR) * scale,
            bevel_depth=0.020 * scale, material=shock_mat, closed=True))

    # Hero textured Earth; flat blue only if the texture stack is gone.
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=scale, segments=96, ring_count=48,
        location=(0.0, 0.0, 0.0))
    earth = bpy.context.active_object
    earth.name = name + "_Earth"
    for poly in earth.data.polygons:
        poly.use_smooth = True
    try:
        if hero_world_texture is False:
            raise FileNotFoundError("hero texture not declared")
        earth_mat = materials.make_earth_hero_material(
            name + "_earth_hero_mat",
            sun_direction=tuple(float(v) for v in sun_direction),
            normal_strength=0.45 * float(dem_slope_gain))
    except FileNotFoundError:
        earth_mat = _material(bpy, name + "_earth_mat",
                              (0.20, 0.45, 0.95, 1.0), emission=0.25)
    earth.data.materials.append(earth_mat)

    field_lines = []
    if include_dipole_loops:
        mats_by_l = {
            float(l_shell): materials.make_dipole_loop_material(
                f"{name}_dipole_L{l_shell}_mat", l_shell=float(l_shell))
            for l_shell in DIPOLE_LOOP_L_SHELLS}
        field_lines = morphology.build_dipole_loops(
            scale, mats_by_l, name=name + "_dipole",
            l_shells=DIPOLE_LOOP_L_SHELLS)

    aurora = []
    if include_aurora:
        latitude = float(aurora_latitude_deg) \
            if aurora_latitude_deg is not None \
            else min(67.0, 52.0 + 1.5 * float(r0))
        aurora_mat = materials.make_aurora_curtain_material(
            name + "_aurora_mat", strength=2.4 + 1.2 * storm, storm=storm)
        aurora = morphology.build_aurora_curtains(
            latitude, radius=1.02 * scale, height=0.17 * scale,
            material=aurora_mat, name=name + "_aurora")

    solar_wind = []
    if include_solar_wind:
        flank_re = magnetopause_radius_re(math.pi / 2, float(r0), float(alpha))
        streaks = _solar_wind_streaks_fn(
            float(r0), float(alpha), n_streaks=54,
            x_upstream_re=max(18.0, 2.0 * float(r0)),
            x_downstream_re=-max(11.0, 1.3 * float(r0)),
            max_impact_re=max(15.0, 1.45 * flank_re)) * scale
        wind_mat = materials.make_solar_wind_streak_material(
            name + "_solar_wind_mat",
            speed_km_s=float(solar_wind_speed_km_s))
        solar_wind = morphology.build_solar_wind_streaks(
            streaks, wind_mat, name=name + "_solar_wind",
            bevel_depth=0.014 * scale)

    return {"shell": shell, "earth": earth, "field_lines": field_lines,
            "aurora": aurora, "bow_edges": bow_edges,
            "solar_wind": solar_wind}


def build_eclipse_cone_between(moon_xyz, earth_xyz,
                               umbra_units: float = 0.16,
                               penumbra_units: float = 0.42,
                               name: str = "eclipse",
                               earth_radius_units: float | None = None,
                               umbra_track_direction=None,
                               umbra_track_arc_deg: float = 70.0,
                               eclipse_umbra_track: bool | None = None,
                               hero_world_texture: bool | None = None,
                               dem_slope_gain: float = 1.0,
                               include_moon_display: bool = True):
    """Shadow cones from the Moon scene position toward Earth.

    Display radii are declared scene units (the true umbra is about
    100 km and invisible at system scale); direction and placement
    come from the baked Moon and Earth scene anchors, not the
    origin. Cones extend past Earth by 60 percent of the segment.
    Passing earth_radius_units also draws the umbra track sweeping
    the textured Earth from the sub-lunar point (Rig v6 Phase 3);
    the default keeps the cone-only build existing films use.
    eclipse_umbra_track=True (the Phase 3 declaration) draws the
    track at the declared display Earth radius 0.3 units when
    earth_radius_units is not given, matching the ephemeris actor's
    Earth radius in the proof film; the textured Earth body itself
    is that actor's hero sphere. hero_world_texture and
    dem_slope_gain are accepted declarations for that body.
    """
    bpy = _require_bpy()
    moon = np.asarray(moon_xyz, dtype=float)
    earth = np.asarray(earth_xyz, dtype=float)
    seg = earth - moon
    seg_len = float(np.linalg.norm(seg))
    if seg_len <= 1e-9:
        raise ValueError("eclipse cone needs distinct Moon/Earth anchors")
    direction = seg / seg_len
    length = seg_len * 1.6
    center = moon + direction * (length / 2.0)
    # Blender cone axis is +z, apex (radius2) at +z.
    from mathutils import Vector

    quat = Vector((0.0, 0.0, 1.0)).rotation_difference(
        Vector(tuple(direction)))
    # Display Moon body at the cone base (declared display distance
    # along the true direction; see bake moon_display_xyz).
    objects = []
    if include_moon_display:
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=0.18, location=tuple(moon))
        moon_obj = bpy.context.active_object
        moon_obj.name = f"{name}_MoonDisplay"
        moon_obj.data.materials.append(_material(
            bpy, moon_obj.name + "_mat", (0.85, 0.87, 0.90, 1.0),
            emission=0.30))
        objects.append(moon_obj)
    for label, radius, rgba, alpha in (
            ("penumbra", penumbra_units, (0.5, 0.55, 0.7, 1.0), 0.10),
            ("umbra", umbra_units, (0.02, 0.02, 0.05, 1.0), 0.45)):
        bpy.ops.mesh.primitive_cone_add(
            radius1=radius, radius2=0.0, depth=length, vertices=64,
            location=tuple(center))
        obj = bpy.context.active_object
        obj.name = f"{name}_{label}"
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = quat
        obj.data.materials.append(_material(
            bpy, obj.name + "_mat", rgba, emission=0.05, alpha=alpha))
        objects.append(obj)
    if earth_radius_units is None and eclipse_umbra_track:
        earth_radius_units = 0.3
    if earth_radius_units is not None:
        start_dir = (moon - earth) / seg_len
        track_dir = umbra_track_direction
        if track_dir is None:
            track_dir = np.cross(np.array([0.0, 0.0, 1.0]), start_dir)
            if np.linalg.norm(track_dir) <= 1e-9:
                track_dir = np.array([0.0, 1.0, 0.0])
        objects.extend(build_eclipse_umbra_track(
            earth, float(earth_radius_units), start_dir, track_dir,
            umbra_radius=float(umbra_units),
            penumbra_radius=float(penumbra_units),
            name=name + "_track", arc_deg=float(umbra_track_arc_deg)))
    return objects


# ---------------------------------------------------------------------------
# Rig v6 Phase 3 part B: eclipse umbra track on the textured Earth.
# Pure track geometry first, then the lazy-bpy builder.
# ---------------------------------------------------------------------------


def umbra_spot_angular_radius_deg(spot_radius: float,
                                  earth_radius: float) -> float:
    """Angular radius of a shadow spot on the Earth, degrees."""
    if earth_radius <= 0 or spot_radius <= 0 or spot_radius >= earth_radius:
        raise ValueError("require 0 < spot_radius < earth_radius")
    return math.degrees(math.asin(float(spot_radius) / float(earth_radius)))


def umbra_track_centers(earth_center, earth_radius: float, start_dir,
                        track_dir, arc_deg: float = 70.0,
                        n: int = 49) -> np.ndarray:
    """Shadow-spot centres sweeping a great-circle track on Earth.

    Starts at the sub-lunar point (earth_center + start_dir * R) and
    rotates toward track_dir by arc_deg, staying exactly on the
    sphere. track_dir is orthonormalised against start_dir, so any
    roughly eastward vector works. Centres are scene coordinates.
    """
    if earth_radius <= 0 or n < 2 or not 0.0 < arc_deg <= 180.0:
        raise ValueError("earth_radius > 0, n >= 2, arc_deg in (0, 180]")
    start = np.asarray(start_dir, dtype=float)
    norm = np.linalg.norm(start)
    if norm <= 0:
        raise ValueError("start_dir must be non-zero")
    start = start / norm
    track = np.asarray(track_dir, dtype=float)
    track = track - np.dot(track, start) * start
    tnorm = np.linalg.norm(track)
    if tnorm <= 1e-9:
        raise ValueError("track_dir must not be parallel to start_dir")
    track = track / tnorm
    angles = np.linspace(0.0, math.radians(float(arc_deg)), int(n))
    dirs = (np.cos(angles)[:, None] * start[None, :]
            + np.sin(angles)[:, None] * track[None, :])
    return np.asarray(earth_center, dtype=float)[None, :] \
        + dirs * float(earth_radius)


def build_eclipse_umbra_track(earth_center, earth_radius: float, start_dir,
                              track_dir, umbra_radius: float,
                              penumbra_radius: float | None = None,
                              name: str = "eclipse_track",
                              arc_deg: float = 70.0, spot_count: int = 7):
    """Umbra track: fading shadow spots along a great circle.

    Each spot is a spherical cap (morphology.umbra_spot_mesh_data)
    lifted a hair above the textured Earth: a wide soft penumbra cap
    under a hard-edged near-black umbra cap. Spots fade in along the
    track with the last at full darkness, and a dark track curve
    joins their centres, so a still frame reads as a sweeping shadow
    and an animated pass can move the final spot along
    umbra_track_centers. Radii are scene units (declared display
    scale, as with the eclipse cones).
    """
    bpy = _require_bpy()
    materials = _sibling("materials")
    morphology = _sibling("morphology")
    center = np.asarray(earth_center, dtype=float)
    # Display radii can exceed the display Earth (proof film penumbra
    # 0.42 on a 0.3 Earth); caps clamp inside the sphere.
    umbra_radius = min(float(umbra_radius), 0.90 * float(earth_radius))
    if penumbra_radius is None:
        penumbra_radius = 2.6 * float(umbra_radius)
    penumbra_radius = min(float(penumbra_radius),
                          0.95 * float(earth_radius))
    centers = umbra_track_centers(center, earth_radius, start_dir,
                                  track_dir, arc_deg=arc_deg, n=97)
    objects = []
    track_mat = _material(bpy, name + "_line_mat",
                          (0.05, 0.05, 0.08, 1.0), emission=0.05, alpha=0.65)
    objects.append(_curve_object(
        bpy, name + "_line", center + (centers - center) * 1.006,
        bevel_depth=0.012 * float(earth_radius), material=track_mat))
    umbra_mat = materials.make_umbra_track_material(name + "_umbra_mat")
    penumbra_mat = materials.make_umbra_track_material(
        name + "_penumbra_mat", darkness=0.10)
    for i in range(int(spot_count)):
        frac = i / max(int(spot_count) - 1, 1)
        spot_center = centers[int(round(frac * (len(centers) - 1)))]
        direction = (spot_center - center) / float(earth_radius)
        fade = 0.25 + 0.75 * frac
        for label, radius, mat, softness, lift in (
                ("penumbra", float(penumbra_radius), penumbra_mat, 1.0, 1.003),
                ("umbra", float(umbra_radius), umbra_mat, 0.18, 1.005)):
            data = morphology.umbra_spot_mesh_data(
                direction, float(earth_radius), radius, lift=lift,
                edge_softness=softness)
            mesh = bpy.data.meshes.new(f"{name}_{label}_{i}")
            mesh.from_pydata([tuple(p) for p in data["verts"]], [],
                             data["faces"])
            mesh.update()
            attr = mesh.attributes.new("umbra_alpha", "FLOAT", "POINT")
            attr.data.foreach_set(
                "value",
                (data["umbra_alpha"] * fade).astype(np.float32))
            obj = bpy.data.objects.new(f"{name}_{label}_{i}", mesh)
            bpy.context.collection.objects.link(obj)
            obj.location = tuple(center)
            mesh.materials.append(mat)
            objects.append(obj)
    return objects
