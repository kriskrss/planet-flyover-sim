"""Blender builders for Phase 6 limb, landmark and lineup actors.

Rig v6 Phase 6 (P6.1 + P6.2): displaced limb foreground patch,
horizon landmark silhouette plate with exact-angular sky discs, the
Sun engulfment reveal shell, and the comparative spin-race lineup.

bpy is imported lazily inside each builder; pure geometry helpers
stay unit-testable outside Blender. Builders take plain dicts and
tuples from sim_core.horizon_landmark, sim_core.limb_foreground and
sim_core.script_shapes, so this file never imports the sim_core
package at module level (the sheet_mesh pattern). Observatory Dark
palette: near-black silhouettes with a warm rim, cyan reference
geometry, gold counters.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

SILHOUETTE_RGBA = (0.012, 0.016, 0.024, 1.0)
RIM_RGBA = (1.0, 0.82, 0.49, 1.0)
REFERENCE_RGBA = (0.30, 0.78, 0.94, 1.0)
SUN_SHELL_RGBA = (1.0, 0.72, 0.30, 0.16)


def _require_bpy() -> Any:
    try:
        import bpy
    except ImportError as exc:
        raise RuntimeError("phase6_builders requires Blender (bpy)") from exc
    return bpy


def _material(bpy, name: str, rgba, emission: float = 0.0, alpha=None):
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


def _face_camera(bpy, obj) -> None:
    """Turn a flat +Z stage disc to face the scene camera.

    The horizon stage sits at [0, 0, disc_distance] in a rig
    whose camera orbits the XY plane with Z up, so an
    unrotated XY disc renders near edge-on (its normal is the
    world up axis). A Track To constraint keeps the disc
    normal on the camera every frame while UP_Y keeps the
    texture upright, unlike a minimal-arc billboard rotation,
    which rolls the poles sideways as the azimuth sweeps.
    No scene camera yet (unit probes) leaves the disc flat.
    """
    camera = getattr(bpy.context.scene, "camera", None)
    obj["face_camera"] = True
    if camera is None:
        return
    constraint = obj.constraints.new(type="TRACK_TO")
    constraint.name = "face_camera"
    constraint.target = camera
    constraint.track_axis = "TRACK_Z"
    constraint.up_axis = "UP_Y"


def _mesh_object(bpy, name: str, verts, faces, material=None, uvs=None,
                 smooth: bool = True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(float(c) for c in v) for v in verts], [],
                     [tuple(int(i) for i in f) for f in faces])
    mesh.update()
    if uvs is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = tuple(uvs[loop.vertex_index])
    if material is not None:
        mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = bool(smooth)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------- pure geometry

def disc_radius_units(angular_diameter_deg: float,
                      disc_distance_units: float) -> float:
    """Radius of a camera-facing disc subtending theta at distance L."""
    return float(disc_distance_units) * math.tan(
        math.radians(float(angular_diameter_deg)) / 2.0)


def disc_mesh_data(radius_units: float, segments: int = 96) -> dict[str, Any]:
    """Flat disc in the XY plane facing +Z, centre vertex first."""
    if float(radius_units) <= 0.0:
        raise ValueError("radius_units must be positive")
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    ring = np.stack((float(radius_units) * np.cos(angles),
                     float(radius_units) * np.sin(angles),
                     np.zeros_like(angles)), axis=-1)
    verts = np.vstack((np.zeros((1, 3)), ring))
    faces = [(0, 1 + i, 1 + (i + 1) % int(segments))
             for i in range(int(segments))]
    return {"verts": verts, "faces": np.asarray(faces, dtype=np.int64)}


def annulus_mesh_data(inner_radius_units: float,
                      outer_radius_units: float,
                      segments: int = 96) -> dict[str, Any]:
    """Flat annulus in XY facing +Z: ring geometry with a real hole."""
    inner, outer = float(inner_radius_units), float(outer_radius_units)
    if inner <= 0.0 or outer <= inner:
        raise ValueError("annulus needs 0 < inner < outer radius")
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    verts = np.vstack((
        np.stack((inner * cos, inner * sin, np.zeros_like(cos)), axis=-1),
        np.stack((outer * cos, outer * sin, np.zeros_like(cos)), axis=-1)))
    n = int(segments)
    faces = [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    return {"verts": verts, "faces": np.asarray(faces, dtype=np.int64)}


def plate_mesh_data(points_xy: Sequence[tuple[float, float]],
                    depth_units: float = 0.0) -> dict[str, Any]:
    """Triangulated silhouette plate from a simple polygon outline.

    Fan triangulation from the first vertex. The landmark profiles
    are star-shaped from their base-left corner, so the fan stays
    inside the outline. depth_units extrudes a back face and side
    walls so a grazing camera never sees a zero-thickness edge.
    """
    pts = [(float(x), float(y)) for x, y in points_xy]
    if len(pts) < 3:
        raise ValueError("plate polygon needs at least 3 points")
    front = [(x, y, 0.0) for x, y in pts]
    faces = [(0, i, i + 1) for i in range(1, len(pts) - 1)]
    verts = list(front)
    if float(depth_units) > 0.0:
        back = [(x, y, -float(depth_units)) for x, y in pts]
        offset = len(verts)
        verts.extend(back)
        faces.extend((offset, offset + i + 1, offset + i)
                     for i in range(1, len(pts) - 1))
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            faces.append((i, j, offset + j))
            faces.append((i, offset + j, offset + i))
    return {"verts": np.asarray(verts, dtype=np.float64),
            "faces": np.asarray(faces, dtype=np.int64)}


def ring_points(radius_units: float, segments: int = 128,
                plane: str = "xy") -> np.ndarray:
    """Closed ring points for orbit and reference circles."""
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    ring = np.stack((float(radius_units) * np.cos(angles),
                     float(radius_units) * np.sin(angles),
                     np.zeros_like(angles)), axis=-1)
    if plane == "xz":
        ring = ring[:, [0, 2, 1]]
    elif plane != "xy":
        raise ValueError("plane must be 'xy' or 'xz'")
    return ring


def lineup_spin_keyframes(row: dict[str, Any], duration_sec: float,
                          fps: int = 30) -> list[tuple[int, float]]:
    """(frame, spin angle deg) keys for one lineup body.

    Signed revolutions come from the shared clock truth row, so a
    retrograde body keys backward. Keys every second plus the final
    frame keep interpolation exact for constant spin.
    """
    total_deg = float(row["revolutions_in_film"]) * 360.0
    frames = list(range(0, int(duration_sec * fps) + 1, int(fps)))
    last = int(round(float(duration_sec) * int(fps)))
    if frames[-1] != last:
        frames.append(last)
    return [(frame, total_deg * frame / max(last, 1)) for frame in frames]


# ------------------------------------------------------------- builders

def outward_faces(verts, faces):
    """Faces wound so normals point away from the patch centre.

    The baked limb patch winds inward (normal . radial ~ -1);
    flip every triangle when the mean normal points at the
    centroid so lighting and backface culling are correct.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return f
    tri = v[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    radial = tri.mean(axis=1) - v.mean(axis=0)
    if float(np.einsum("ij,ij->", normals, radial)) < 0.0:
        f = f[:, [0, 2, 1]]
    return f


def build_limb_foreground(patch: dict[str, Any], name: str = "limb_foreground",
                          material=None, texture_path=None):
    """Mesh object from a sim_core.limb_foreground patch dict.

    Winding is corrected outward and the baked UVs drive the
    Moon albedo when a texture path is supplied.
    """
    bpy = _require_bpy()
    if material is None and texture_path is not None:
        from pathlib import Path

        tex = Path(texture_path)
        if tex.exists():
            material = bpy.data.materials.new(f"{name}_mat")
            material.use_nodes = True
            bsdf = material.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Roughness"].default_value = 0.95
            image = material.node_tree.nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(str(tex))
            material.node_tree.links.new(
                image.outputs["Color"], bsdf.inputs["Base Color"])
    if material is None:
        material = _material(bpy, f"{name}_mat", (0.42, 0.40, 0.38, 1.0),
                             emission=0.02)
    return _mesh_object(bpy, name, patch["verts"],
                        outward_faces(patch["verts"], patch["faces"]),
                        material=material, uvs=patch.get("uvs"), smooth=True)


def build_horizon_landmark_plate(points_xy, name: str = "horizon_landmark",
                                 depth_units: float = 0.08):
    """Rim-lit silhouette plate. Returns (plate, rim_curve) objects."""
    bpy = _require_bpy()
    data = plate_mesh_data(points_xy, depth_units=depth_units)
    material = _material(bpy, f"{name}_mat", SILHOUETTE_RGBA, emission=0.0)
    plate = _mesh_object(bpy, name, data["verts"], data["faces"],
                         material=material, smooth=False)
    # Warm rim along the skyline edge: the profile polyline itself.
    rim_mat = _material(bpy, f"{name}_rim_mat", RIM_RGBA, emission=0.9)
    curve = bpy.data.curves.new(f"{name}_rim", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.012
    curve.bevel_resolution = 2
    spline = curve.splines.new("POLY")
    pts = [(float(x), float(y), 0.01) for x, y in points_xy]
    spline.points.add(len(pts) - 1)
    for point, co in zip(spline.points, pts):
        point.co = (co[0], co[1], co[2], 1.0)
    rim = bpy.data.objects.new(f"{name}_rim", curve)
    bpy.context.collection.objects.link(rim)
    curve.materials.append(rim_mat)
    return plate, rim


BODY_DISC_RGBA = {
    "Moon": (0.72, 0.72, 0.70, 1.0), "Earth": (0.25, 0.45, 0.85, 1.0),
    "Mars": (0.80, 0.42, 0.25, 1.0), "Jupiter": (0.85, 0.72, 0.55, 1.0),
    "Saturn": (0.87, 0.78, 0.58, 1.0),
    "Saturn Rings": (0.82, 0.76, 0.62, 0.55),
    "Uranus": (0.55, 0.85, 0.88, 1.0), "Neptune": (0.30, 0.45, 0.95, 1.0),
    "Sun": (1.0, 0.80, 0.35, 1.0),
}


def build_sky_disc(angular_diameter_deg: float, disc_distance_units: float,
                   centre=(0.0, 0.0, 0.0), name: str = "sky_disc",
                   rgba=(0.85, 0.90, 1.0, 1.0), emission: float = 0.35,
                   inner_angular_diameter_deg: float | None = None,
                   texture_path=None):
    """Exact-angular sky disc at the given centre, facing camera.

    Geometry is flat in XY (normal +Z); _face_camera turns it
    to the scene camera, because the rig camera orbits the XY
    plane and a fixed XY disc would render near edge-on.
    With inner_angular_diameter_deg the geometry is an annulus
    (Saturn rings around the globe), translucent, never a solid
    disc hiding the planet. A texture path maps the body albedo
    planar across the disc so each body reads as itself.
    """
    bpy = _require_bpy()
    radius = disc_radius_units(angular_diameter_deg, disc_distance_units)
    if inner_angular_diameter_deg:
        inner = disc_radius_units(
            inner_angular_diameter_deg, disc_distance_units)
        data = annulus_mesh_data(inner, radius)
        material = _material(bpy, f"{name}_mat", rgba,
                             emission=emission, alpha=rgba[3])
        obj = _mesh_object(bpy, name, data["verts"], data["faces"],
                           material=material, smooth=False)
    else:
        data = disc_mesh_data(radius)
        material = _material(bpy, f"{name}_mat", rgba, emission=emission)
        if texture_path is not None:
            from pathlib import Path
            tex = Path(texture_path)
            if not tex.exists():
                raise RuntimeError(
                    f"sky disc texture missing: {tex}")
            bsdf = material.node_tree.nodes["Principled BSDF"]
            image = material.node_tree.nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(str(tex))
            material.node_tree.links.new(
                image.outputs["Color"], bsdf.inputs["Base Color"])
            material.node_tree.links.new(
                image.outputs["Color"], bsdf.inputs["Emission Color"])
        verts = data["verts"]
        uvs = np.stack((verts[:, 0] / (2.0 * radius) + 0.5,
                        verts[:, 1] / (2.0 * radius) + 0.5), axis=-1)
        obj = _mesh_object(bpy, name, verts, data["faces"],
                           material=material, uvs=uvs, smooth=False)
    obj.location = tuple(float(c) for c in centre)
    obj["angular_diameter_deg"] = float(angular_diameter_deg)
    obj["disc_radius_units"] = radius
    _face_camera(bpy, obj)
    return obj


def build_sun_engulfment_reveal(sun_radius_units: float,
                                orbit_radius_units: float,
                                name: str = "sun_engulfment"):
    """Translucent photosphere shell plus the buried lunar orbit ring.

    The caller scales km to scene units once and passes both radii,
    so the ring sits inside the shell by the true ratio
    384,400 / 695,700. A guard here refuses the dishonest staging
    where the orbit would sit outside the shell.
    """
    bpy = _require_bpy()
    if float(orbit_radius_units) >= float(sun_radius_units):
        raise ValueError("engulfment reveal needs orbit radius inside "
                         "the photosphere shell")
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=float(sun_radius_units), segments=64, ring_count=32)
    shell = bpy.context.active_object
    shell.name = f"{name}_photosphere"
    for poly in shell.data.polygons:
        poly.use_smooth = True
    shell.data.materials.append(_material(
        bpy, f"{name}_shell_mat", SUN_SHELL_RGBA, emission=0.55,
        alpha=SUN_SHELL_RGBA[3]))
    ring_mat = _material(bpy, f"{name}_orbit_mat", REFERENCE_RGBA,
                         emission=0.9)
    curve = bpy.data.curves.new(f"{name}_lunar_orbit", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.02
    curve.bevel_resolution = 2
    pts = ring_points(float(orbit_radius_units), plane="xz")
    spline = curve.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    for point, co in zip(spline.points, pts):
        point.co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
    spline.use_cyclic_u = True
    ring = bpy.data.objects.new(f"{name}_lunar_orbit", curve)
    bpy.context.collection.objects.link(ring)
    curve.materials.append(ring_mat)
    return shell, ring


def build_comparative_lineup(rows: Sequence[dict[str, Any]],
                             duration_sec: float = 45.0, fps: int = 30,
                             name: str = "spin_race",
                             textures_dir=None,
                             radii_units: dict[str, Any] | None = None,
                             sun_direction=None,
                             ambient_emission: float = 0.01):
    """Textured lineup planets with shared-clock spin keyframes.

    Rows come from sim_core.script_shapes.comparative_lineup.
    Each body is the hero planet build (texture, Saturn/Uranus
    rings) renamed into the lineup. Spin keys use ZYX order so
    euler z turns about the tilted pole axis instead of
    precessing it (XYZ spun Uranus's pole around world Z), and
    linear interpolation so sidereal rates stay constant.
    """
    bpy = _require_bpy()
    try:
        from blender_kit.materials import make_hero_planet
    except ImportError:  # standalone module load inside Blender
        from materials import make_hero_planet  # type: ignore
    prefs = bpy.context.preferences.edit
    old_interp = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = "LINEAR"
    objects = []
    try:
        for row in rows:
            body = str(row["body"])
            radius = float((radii_units or {}).get(
                body, row["display_radius_units"]))
            obj = make_hero_planet(
                body, radius=radius,
                location=tuple(float(c) for c in row["position_units"]),
                axial_tilt_deg=float(row["axial_tilt_deg"]),
                textures_dir=textures_dir, segments=48, rings=24,
                surface_style="observatory_physical",
                sun_direction=sun_direction,
                ambient_emission=float(ambient_emission))
            obj.name = f"{name}_{body.lower()}"
            tilt = math.radians(float(row["axial_tilt_deg"]))
            obj.rotation_mode = "ZYX"
            for frame, angle_deg in lineup_spin_keyframes(
                    row, duration_sec, fps):
                obj.rotation_euler = (tilt, 0.0, math.radians(angle_deg))
                obj.keyframe_insert(data_path="rotation_euler", frame=frame)
            obj["sidereal_period_hours"] = float(
                row["sidereal_period_hours"])
            obj["retrograde"] = bool(row["retrograde"])
            obj["axial_tilt_deg"] = float(row["axial_tilt_deg"])
            obj["revolutions_in_film"] = float(row["revolutions_in_film"])
            # Preference alone does not stick in Blender 5.3
            # headless; set every key linear explicitly.
            action = obj.animation_data.action if obj.animation_data else None
            fcurves = []
            if action is not None:
                fcurves = list(getattr(action, "fcurves", []) or [])
                for layer in getattr(action, "layers", []) or []:
                    for strip in getattr(layer, "strips", []) or []:
                        for bag in getattr(strip, "channelbags",
                                           []) or []:
                            fcurves.extend(bag.fcurves)
            for fcurve in fcurves:
                for point in fcurve.keyframe_points:
                    point.interpolation = "LINEAR"
            objects.append(obj)
    finally:
        prefs.keyframe_new_interpolation_type = old_interp
    return objects


def build_vertical_solar_stack(rows: Sequence[dict[str, Any]],
                               duration_sec: float = 45.0, fps: int = 30,
                               name: str = "stack",
                               textures_dir=None,
                               radii_units: dict[str, Any] | None = None,
                               sun_direction=None,
                               ambient_emission: float = 0.01):
    """Sun limb cap plus eight spinning hero planets, vertical stack.

    Rows come from sim_core.script_shapes.vertical_solar_stack.
    Planets reuse the comparative-lineup builder (textured hero
    globes, Saturn/Uranus rings, shared-clock ZYX spin keys); the
    Sun row is the granulated star build at the top of the column.
    Object names match the lineup convention <name>_<body> so
    anchors and visibility passes treat both layouts alike.
    """
    bpy = _require_bpy()
    if not rows or str(rows[0]["body"]) != "Sun":
        raise ValueError("vertical solar stack rows must start with Sun")
    try:
        from blender_kit import morphology as _morph
    except ImportError:  # standalone module load inside Blender
        import morphology as _morph  # type: ignore
    sun_row = rows[0]
    sun_radius = float((radii_units or {}).get(
        "Sun", sun_row["display_radius_units"]))
    sun = _morph.build_star(5778.0, name=f"{name}_sun",
                            radius=sun_radius, include_corona=True,
                            corona_strength=0.30, strength=0.82)
    sun.location = tuple(float(c) for c in sun_row["position_units"])
    tilt = math.radians(float(sun_row["axial_tilt_deg"]))
    sun.rotation_mode = "ZYX"
    for frame, angle_deg in lineup_spin_keyframes(
            sun_row, duration_sec, fps):
        sun.rotation_euler = (tilt, 0.0, math.radians(angle_deg))
        sun.keyframe_insert(data_path="rotation_euler", frame=frame)
    sun["sidereal_period_hours"] = float(sun_row["sidereal_period_hours"])
    sun["axial_tilt_deg"] = float(sun_row["axial_tilt_deg"])
    planets = build_comparative_lineup(
        list(rows[1:]), duration_sec=duration_sec, fps=fps, name=name,
        textures_dir=textures_dir, radii_units=radii_units,
        sun_direction=sun_direction,
        ambient_emission=ambient_emission)
    return [sun, *planets]
