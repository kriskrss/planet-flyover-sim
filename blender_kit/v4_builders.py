"""Blender builders for Rig v4 phases 4-6 (interior, eclipse, magnetosphere).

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
        mat.blend_method = "BLEND"
    return mat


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


def _cut_wedge(obj, wedge_deg: float) -> None:
    """Delete faces whose centre sits inside the wedge sector.

    The sector is centred on +x with total angle wedge_deg, matching
    wedge_sphere_points. Cut faces leave the layer stack open so the
    shells underneath read as a cutaway (Rig v5 Phase 3).
    """
    import bmesh

    half = math.radians(wedge_deg) / 2.0
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    doomed = []
    for face in bm.faces:
        c = face.calc_center_median()
        if abs(math.atan2(c.y, c.x)) < half and c.length > 1e-9:
            doomed.append(face)
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def build_interior_cutaway(model, radius_units: float = 6.0,
                           wedge_deg: float = 105.0, name: str = "interior"):
    """Concentric layer spheres with a wedge cut toward +x (Rig v5).

    Every layer loses the same sector, so the stack reads as one
    cutaway instead of nested closed balls. Layer colours and the
    declared display scaling stay as the model declares.
    """
    bpy = _require_bpy()
    objects = []
    for layer in model.layers:
        r = radius_units * layer.r_outer_km / model.radius_km
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=64, ring_count=32)
        obj = bpy.context.active_object
        obj.name = f"{name}_{layer.kind}"
        if wedge_deg > 0:
            _cut_wedge(obj, wedge_deg)
        obj.data.materials.append(_material(
            bpy, obj.name + "_mat",
            LAYER_COLORS.get(layer.kind, (0.8, 0.8, 0.8, 1.0))))
        objects.append(obj)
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
                       length_km: float = 380_000.0, name: str = "eclipse"):
    """Translucent umbra and penumbra cones along +x."""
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
    return objects


def build_magnetosphere_shell(r0: float, alpha: float,
                              radius_units_per_re: float = 0.8,
                              name: str = "magnetosphere"):
    """Shue magnetopause shell mesh plus dipole field-line curves."""
    from sim_core.magnetosphere import dipole_field_line, magnetopause_shell

    bpy = _require_bpy()
    pts = magnetopause_shell(r0, alpha) * radius_units_per_re
    from sim_core.magnetosphere import magnetopause_shell_faces

    mesh = bpy.data.meshes.new(name + "_shell")
    mesh.from_pydata([tuple(p) for p in pts], [],
                     magnetopause_shell_faces())
    mesh.update()
    shell = bpy.data.objects.new(name + "_shell", mesh)
    bpy.context.collection.objects.link(shell)
    mesh.materials.append(_material(
        bpy, name + "_shell_mat", (0.30, 0.76, 0.94, 1.0),
        emission=0.15, alpha=0.18))

    # Earth at the origin, 1 RE at the same display scale as the
    # shell, so the shield film shows the body it shields.
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=radius_units_per_re, location=(0.0, 0.0, 0.0))
    earth = bpy.context.active_object
    earth.name = name + "_Earth"
    earth.data.materials.append(_material(
        bpy, name + "_earth_mat", (0.20, 0.45, 0.95, 1.0),
        emission=0.25))

    curves = []
    for l_shell in (2.0, 4.0, 6.6, 10.0):
        line = dipole_field_line(l_shell) * radius_units_per_re
        curve = bpy.data.curves.new(f"{name}_L{l_shell}", "CURVE")
        curve.dimensions = "3D"
        spline = curve.splines.new("POLY")
        spline.points.add(len(line) - 1)
        for point, co in zip(spline.points, line):
            point.co = (*co, 1.0)
        obj = bpy.data.objects.new(f"{name}_L{l_shell}", curve)
        bpy.context.collection.objects.link(obj)
        curves.append(obj)
    return {"shell": shell, "earth": earth, "field_lines": curves}


def build_eclipse_cone_between(moon_xyz, earth_xyz,
                               umbra_units: float = 0.16,
                               penumbra_units: float = 0.42,
                               name: str = "eclipse"):
    """Shadow cones from the Moon scene position toward Earth.

    Display radii are declared scene units (the true umbra is about
    100 km and invisible at system scale); direction and placement
    come from the baked Moon and Earth scene anchors, not the
    origin. Cones extend past Earth by 60 percent of the segment.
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
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=0.18, location=tuple(moon))
    moon_obj = bpy.context.active_object
    moon_obj.name = f"{name}_MoonDisplay"
    moon_obj.data.materials.append(_material(
        bpy, moon_obj.name + "_mat", (0.85, 0.87, 0.90, 1.0),
        emission=0.30))
    objects = [moon_obj]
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
    return objects
