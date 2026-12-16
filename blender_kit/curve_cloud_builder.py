"""Blender builders for curve clouds and FOV frames (Rig v3 F5.2).

bpy is imported lazily inside each function so this module loads
outside Blender for tests and tooling.

build_curve_cloud makes ONE curve object with one spline per
polyline, replacing hundreds of per-ring mesh objects. Tube radius
comes from the curve bevel; callers that want the screen-adaptive
radius law attach the PF_ScreenAdaptiveRadius group from
blender_kit/curves_gn.py to the returned object.

build_fov_frame makes an emissive image plane sized from the
frame's true angular width at a declared distance, so the camera
can zoom from the naked-eye sky into the telescope frame at true
relative scale. The credit gate runs before any geometry is made.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from blender_kit.curve_math import curve_cloud_polylines, fov_frame_deg, fov_image_path, validate_fov_frame  # noqa: F401


def _bpy():
    import bpy  # noqa: PLC0415  (lazy: only inside Blender)

    return bpy


def build_curve_cloud(
    name: str,
    polylines: Sequence[np.ndarray],
    bevel_depth: float = 0.01,
    material: Any = None,
):
    """One multi-spline curve object from polylines of (n, 3) points."""
    bpy = _bpy()
    if not polylines:
        raise ValueError("curve cloud needs at least one polyline")
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = float(bevel_depth)
    curve.bevel_resolution = 2
    for line in polylines:
        pts = np.asarray(line, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
            raise ValueError("each polyline must be (n, 3) with n >= 2")
        spline = curve.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for point, co in zip(spline.points, pts):
            point.co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        curve.materials.append(material)
    return obj


def fov_plane_size(fov_deg: float, distance: float, aspect: float = 1.0) -> tuple[float, float]:
    """Plane width and height subtending fov_deg at the given distance."""
    if float(distance) <= 0.0 or float(aspect) <= 0.0:
        raise ValueError("distance and aspect must be positive")
    width = 2.0 * float(distance) * math.tan(math.radians(float(fov_deg)) / 2.0)
    return width, width / float(aspect)


def build_fov_frame(
    name: str,
    spec: dict[str, Any],
    distance: float,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    aspect: float = 1.0,
):
    """Emissive image plane at true angular size. Credit gate first."""
    validate_fov_frame(spec)
    bpy = _bpy()
    width, height = fov_plane_size(fov_frame_deg(spec), distance, aspect)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=tuple(location))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width, height, 1.0)

    image = bpy.data.images.load(fov_image_path(spec))
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(tex.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    obj["agency"] = str(spec["agency"])
    obj["instrument"] = str(spec["instrument"])
    obj["credit"] = str(spec["credit"])
    return obj
