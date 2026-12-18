"""Screen-adaptive curves and schematic geometry (Phase 2, proposal C1).

Replaces per-frame Python tube rebuilds with native Blender curves:

- build_curve_object() creates a Curve whose tube radius is driven by
  a Geometry Nodes group ("PF_ScreenAdaptiveRadius"): each point's
  radius is computed from its distance to the camera so the tube holds
  a near-constant on-screen width (clamped), instead of thinning to
  sub-pixel threads on pull-backs or bloating on close-ups.
- build_swept_area_fan() builds the translucent Kepler swept-area
  sector between a body path and its central mass.
- build_dashed_circle() builds reference circles from dashed curve
  splines in the Observatory Dark palette.

The radius law is r_world = clamp(px * dist * tan(fov_x / 2) /
(width_px / 2), r_min, r_max); screen_adaptive_radius() is the pure
form, unit-tested outside Blender. The Geometry Nodes group evaluates
the same law per point on the GPU/C++ side.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

PALETTE = {
    "cyan": (0.298, 0.788, 0.941, 1.0),  # #4CC9F0
    "coral": (1.0, 0.349, 0.392, 1.0),  # #FF5964
    "amber": (0.969, 0.627, 0.447, 1.0),  # #F7A072
}


def screen_adaptive_radius(
    distance: float,
    fov_x_deg: float,
    width_px: float = 1080.0,
    target_px: float = 3.5,
    r_min: float = 0.002,
    r_max: float = 0.05,
) -> float:
    """World-space tube radius that renders about target_px wide."""
    tan_half = math.tan(math.radians(float(fov_x_deg)) / 2.0)
    r = float(target_px) * float(distance) * tan_half / (float(width_px) * 0.5)
    return float(min(max(r, float(r_min)), float(r_max)))


def fan_area(center: Sequence[float], points: np.ndarray) -> float:
    """Planar area of the triangle fan (best-fit plane through points)."""
    c = np.asarray(center, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    rel = p - c
    # Area of each triangle (c, p_i, p_{i+1}) summed as magnitudes: exact
    # for a planar fan, an upper bound otherwise.
    cross = np.cross(rel[:-1], rel[1:])
    return float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))


def dash_arcs(dash_fraction: float = 0.62, dashes: int = 48) -> list[tuple[float, float]]:
    """(start, end) angle spans in radians for a dashed full circle."""
    step = 2.0 * math.pi / int(dashes)
    return [(i * step, i * step + step * float(dash_fraction)) for i in range(int(dashes))]


def _require_bpy() -> Any:
    import bpy

    return bpy


_EXPECTED_INPUT_SOCKETS = (
    "Geometry",
    "Camera",
    "ScaleFactor",
    "RMin",
    "RMax",
    "ProfileSegments",
    "TaperTailRatio",
)


def _set_gn_input(mod: Any, socket_name: str, value: Any) -> None:
    """Assign a Geometry Nodes modifier input value cleanly in Blender 5.3."""
    sock = next(
        it
        for it in mod.node_group.interface.items_tree
        if getattr(it, "in_out", None) == "INPUT" and it.name == socket_name
    )
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        getattr(mod.properties.inputs, sock.identifier).value = value
    else:
        mod[sock.identifier] = value


def _radius_node_group(b: Any) -> Any:
    """Geometry Nodes group: per-point camera-distance radius, trail_factor, and tube mesh."""
    name = "PF_ScreenAdaptiveRadius"
    group = b.data.node_groups.get(name)
    if group is not None:
        existing_names = {
            it.name
            for it in group.interface.items_tree
            if getattr(it, "in_out", None) == "INPUT"
        }
        if all(req in existing_names for req in _EXPECTED_INPUT_SOCKETS):
            return group
        b.data.node_groups.remove(group)

    group = b.data.node_groups.new(name, "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Camera", in_out="INPUT", socket_type="NodeSocketObject")
    s_scale = group.interface.new_socket("ScaleFactor", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rmin = group.interface.new_socket("RMin", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rmax = group.interface.new_socket("RMax", in_out="INPUT", socket_type="NodeSocketFloat")
    s_segs = group.interface.new_socket("ProfileSegments", in_out="INPUT", socket_type="NodeSocketInt")
    s_taper = group.interface.new_socket("TaperTailRatio", in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    s_scale.default_value = 3.5 * math.tan(math.radians(20.0)) / 540.0
    s_rmin.default_value = 0.002
    s_rmax.default_value = 0.05
    s_segs.default_value = 8
    s_taper.default_value = 1.0

    nodes, links = group.nodes, group.links
    gin = nodes.new("NodeGroupInput")
    gout = nodes.new("NodeGroupOutput")
    pos = nodes.new("GeometryNodeInputPosition")
    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.transform_space = "RELATIVE"
    obj_info.inputs["As Instance"].default_value = False
    links.new(gin.outputs["Camera"], obj_info.inputs["Object"])

    dist = nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    links.new(pos.outputs["Position"], dist.inputs[0])
    links.new(obj_info.outputs["Location"], dist.inputs[1])

    scale = nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    links.new(dist.outputs["Value"], scale.inputs[0])
    links.new(gin.outputs["ScaleFactor"], scale.inputs[1])

    clamp = nodes.new("ShaderNodeClamp")
    links.new(scale.outputs["Value"], clamp.inputs["Value"])
    links.new(gin.outputs["RMin"], clamp.inputs["Min"])
    links.new(gin.outputs["RMax"], clamp.inputs["Max"])

    spline_param = nodes.new("GeometryNodeSplineParameter")
    store_tf = nodes.new("GeometryNodeStoreNamedAttribute")
    store_tf.domain = "POINT"
    store_tf.data_type = "FLOAT"
    store_tf.inputs["Name"].default_value = "trail_factor"
    links.new(gin.outputs["Geometry"], store_tf.inputs["Geometry"])
    links.new(spline_param.outputs["Factor"], store_tf.inputs["Value"])

    taper_map = nodes.new("ShaderNodeMapRange")
    taper_map.inputs["From Min"].default_value = 0.0
    taper_map.inputs["From Max"].default_value = 1.0
    links.new(gin.outputs["TaperTailRatio"], taper_map.inputs["To Min"])
    taper_map.inputs["To Max"].default_value = 1.0
    links.new(spline_param.outputs["Factor"], taper_map.inputs["Value"])

    rad_mul = nodes.new("ShaderNodeMath")
    rad_mul.operation = "MULTIPLY"
    links.new(clamp.outputs["Result"], rad_mul.inputs[0])
    links.new(taper_map.outputs["Result"], rad_mul.inputs[1])

    circle = nodes.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Radius"].default_value = 1.0
    links.new(gin.outputs["ProfileSegments"], circle.inputs["Resolution"])

    to_mesh = nodes.new("GeometryNodeCurveToMesh")
    links.new(store_tf.outputs["Geometry"], to_mesh.inputs["Curve"])
    links.new(circle.outputs["Curve"], to_mesh.inputs["Profile Curve"])
    links.new(rad_mul.outputs["Value"], to_mesh.inputs["Scale"])
    to_mesh.inputs["Fill Caps"].default_value = True
    links.new(to_mesh.outputs["Mesh"], gout.inputs["Geometry"])
    return group


def _attach_radius_modifier(
    b: Any,
    obj: Any,
    camera_obj: Any,
    fov_x_deg: float,
    width_px: float,
    target_px: float,
    r_min: float,
    r_max: float,
    profile_segments: int,
    taper_tail_ratio: float = 1.0,
) -> Any:
    group = _radius_node_group(b)
    mod = obj.modifiers.new("ScreenAdaptiveRadius", "NODES")
    mod.node_group = group
    eff_cam = camera_obj if camera_obj is not None else b.context.scene.camera
    if eff_cam is not None:
        _set_gn_input(mod, "Camera", eff_cam)
        tan_half = math.tan(math.radians(float(fov_x_deg)) / 2.0)
        scale_factor = float(target_px) * tan_half / (float(width_px) * 0.5)
    else:
        scale_factor = 0.0
    _set_gn_input(mod, "ScaleFactor", float(scale_factor))
    _set_gn_input(mod, "RMin", float(r_min))
    _set_gn_input(mod, "RMax", float(r_max))
    _set_gn_input(mod, "ProfileSegments", int(profile_segments))
    _set_gn_input(mod, "TaperTailRatio", float(taper_tail_ratio))
    return mod


def build_curve_object(
    name: str,
    points: np.ndarray,
    camera_obj: Any = None,
    fov_x_deg: float = 40.0,
    width_px: float = 1080.0,
    target_px: float = 3.5,
    r_min: float = 0.002,
    r_max: float = 0.05,
    profile_segments: int = 8,
    material: Any = None,
    taper_tail_ratio: float = 1.0,
) -> Any:
    """Create a screen-adaptive tube curve object from (N, 3) points."""
    b = _require_bpy()
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("points must be an (N, 3) array with N >= 2")
    curve = b.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    xyzw = np.ones((len(pts), 4), dtype=np.float32)
    xyzw[:, :3] = pts.astype(np.float32)
    spline.points.foreach_set("co", xyzw.ravel())
    obj = b.data.objects.new(name, curve)
    b.context.scene.collection.objects.link(obj)
    _attach_radius_modifier(
        b,
        obj,
        camera_obj=camera_obj,
        fov_x_deg=fov_x_deg,
        width_px=width_px,
        target_px=target_px,
        r_min=r_min,
        r_max=r_max,
        profile_segments=profile_segments,
        taper_tail_ratio=taper_tail_ratio,
    )
    if material is not None:
        curve.materials.append(material)
    return obj


def update_curve_points(obj: Any, points: np.ndarray) -> None:
    """Update a Geometry-Nodes POLY curve's points in place without rebuilding the object."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("points must be an (N, 3) array with N >= 2")
    curve = obj.data
    xyzw = np.ones((len(pts), 4), dtype=np.float32)
    xyzw[:, :3] = pts.astype(np.float32)
    if len(curve.splines) == 1 and len(curve.splines[0].points) == len(pts):
        curve.splines[0].points.foreach_set("co", xyzw.ravel())
    else:
        curve.splines.clear()
        spline = curve.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        spline.points.foreach_set("co", xyzw.ravel())
    curve.update_tag()


def build_swept_area_fan(
    name: str,
    center: Sequence[float],
    points: np.ndarray,
    material: Any = None,
) -> Any:
    """Translucent sector fan between a path and its central body."""
    b = _require_bpy()
    c = np.asarray(center, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("points must be an (N, 3) array with N >= 2")
    verts = [tuple(float(v) for v in c)] + [tuple(float(v) for v in row) for row in p]
    faces = [(0, i, i + 1) for i in range(1, len(p))]
    mesh = b.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)
    return obj


def build_dashed_circle(
    name: str,
    radius: float,
    dash_fraction: float = 0.62,
    dashes: int = 48,
    arc_segments: int = 6,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    material: Any = None,
    camera_obj: Any = None,
    fov_x_deg: float = 40.0,
    width_px: float = 1080.0,
    target_px: float = 2.5,
    r_min: float = 0.012,
    r_max: float = 0.05,
    profile_segments: int = 6,
) -> Any:
    """Reference circle made of dashed curve splines meshed via PF_ScreenAdaptiveRadius."""
    b = _require_bpy()
    c = np.asarray(center, dtype=np.float64)
    curve = b.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.0
    for start, end in dash_arcs(dash_fraction, dashes):
        angles = np.linspace(start, end, int(arc_segments) + 1)
        spline = curve.splines.new("POLY")
        spline.points.add(len(angles) - 1)
        for co, a in zip(spline.points, angles):
            co.co = (
                float(c[0] + radius * math.cos(a)),
                float(c[1] + radius * math.sin(a)),
                float(c[2]),
                1.0,
            )
    obj = b.data.objects.new(name, curve)
    b.context.scene.collection.objects.link(obj)
    _attach_radius_modifier(
        b,
        obj,
        camera_obj=camera_obj,
        fov_x_deg=fov_x_deg,
        width_px=width_px,
        target_px=target_px,
        r_min=r_min,
        r_max=r_max,
        profile_segments=profile_segments,
        taper_tail_ratio=1.0,
    )
    if material is not None:
        curve.materials.append(material)
    return obj


def build_arrowhead(
    name: str,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    length: float = 1.5,
    shaft_radius: float = 0.025,
    head_radius: float = 0.075,
    head_fraction: float = 0.24,
    segments: int = 12,
    material: Any = None,
) -> Any:
    """Create a 3D shaft+cone vector arrow anchored at origin along direction."""
    b = _require_bpy()
    from mathutils import Vector

    tot_len = max(0.05, float(length))
    head_len = max(0.03, tot_len * float(head_fraction))
    shaft_len = max(0.02, tot_len - head_len)
    n_seg = max(6, int(segments))

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    for z_val, rad in ((0.0, shaft_radius), (shaft_len, shaft_radius), (shaft_len, head_radius)):
        for a in angles:
            verts.append((float(rad * math.cos(a)), float(rad * math.sin(a)), float(z_val)))
    tip_idx = len(verts)
    verts.append((0.0, 0.0, tot_len))
    base_idx = len(verts)
    verts.append((0.0, 0.0, 0.0))

    for i in range(n_seg):
        inext = (i + 1) % n_seg
        # Shaft wall
        faces.append((i, inext, n_seg + inext, n_seg + i))
        # Collar underside
        faces.append((n_seg + i, n_seg + inext, 2 * n_seg + inext, 2 * n_seg + i))
        # Cone tip
        faces.append((2 * n_seg + i, 2 * n_seg + inext, tip_idx))
        # Shaft base cap
        faces.append((base_idx, inext, i))

    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)

    obj.location = (float(origin[0]), float(origin[1]), float(origin[2]))
    vec = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    if vec.length > 1e-9:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = vec.to_track_quat("Z", "Y")
    return obj


def update_arrowhead(
    obj: Any,
    origin: Sequence[float],
    direction: Sequence[float],
) -> None:
    """Update an arrowhead object's origin and pointing direction."""
    from mathutils import Vector

    obj.location = (float(origin[0]), float(origin[1]), float(origin[2]))
    vec = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    if vec.length > 1e-9:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = vec.to_track_quat("Z", "Y")


def build_connector_strut(
    name: str,
    start: Sequence[float],
    end: Sequence[float],
    camera_obj: Any = None,
    fov_x_deg: float = 40.0,
    width_px: float = 1080.0,
    target_px: float = 2.5,
    r_min: float = 0.004,
    r_max: float = 0.03,
    profile_segments: int = 6,
    material: Any = None,
) -> Any:
    """Screen-adaptive dynamic connector strut between two 3D points."""
    pts = np.asarray([start, end], dtype=np.float64)
    return build_curve_object(
        name=name,
        points=pts,
        camera_obj=camera_obj,
        fov_x_deg=fov_x_deg,
        width_px=width_px,
        target_px=target_px,
        r_min=r_min,
        r_max=r_max,
        profile_segments=profile_segments,
        material=material,
        taper_tail_ratio=1.0,
    )


def update_connector_strut(obj: Any, start: Sequence[float], end: Sequence[float]) -> None:
    """Update a connector strut's endpoints in place."""
    update_curve_points(obj, np.asarray([start, end], dtype=np.float64))


def build_slope_tangent(
    name: str,
    origin: Sequence[float],
    tangent_dir: Sequence[float],
    half_length: float = 1.5,
    camera_obj: Any = None,
    fov_x_deg: float = 40.0,
    width_px: float = 1080.0,
    target_px: float = 2.5,
    r_min: float = 0.004,
    r_max: float = 0.03,
    profile_segments: int = 6,
    material: Any = None,
) -> Any:
    """Screen-adaptive tangent line segment centered on origin along tangent_dir."""
    o = np.asarray(origin, dtype=np.float64)
    t = np.asarray(tangent_dir, dtype=np.float64)
    tn = float(np.linalg.norm(t))
    t_unit = (t / tn) if tn > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pts = np.vstack([o - float(half_length) * t_unit, o + float(half_length) * t_unit])
    return build_curve_object(
        name=name,
        points=pts,
        camera_obj=camera_obj,
        fov_x_deg=fov_x_deg,
        width_px=width_px,
        target_px=target_px,
        r_min=r_min,
        r_max=r_max,
        profile_segments=profile_segments,
        material=material,
        taper_tail_ratio=1.0,
    )


def update_slope_tangent(
    obj: Any,
    origin: Sequence[float],
    tangent_dir: Sequence[float],
    half_length: float = 1.5,
) -> None:
    """Update a slope-tangent line segment in place."""
    o = np.asarray(origin, dtype=np.float64)
    t = np.asarray(tangent_dir, dtype=np.float64)
    tn = float(np.linalg.norm(t))
    t_unit = (t / tn) if tn > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    update_curve_points(obj, np.vstack([o - float(half_length) * t_unit, o + float(half_length) * t_unit]))


def build_synodic_chord_web(
    name: str,
    starts: np.ndarray,
    ends: np.ndarray,
    material: Any = None,
    camera_obj: Any = None,
    fov_x_deg: float = 40.0,
    width_px: float = 1080.0,
    target_px: float = 1.6,
    r_min: float = 0.003,
    r_max: float = 0.03,
    profile_segments: int = 6,
) -> Any:
    """One bucket of persistent synodic chords as a multi-spline curve.

    Each chord is a two-point POLY spline from its stamped start to
    its stamped end; the screen-adaptive radius group tubes them at
    near-constant on-screen width. The runner buckets chords by
    birth frame (a handful per object) and drives hide_render plus
    material alpha per bucket, so chords accumulate and age-grade
    without hundreds of Blender objects.
    """
    b = _require_bpy()
    start_arr = np.asarray(starts, dtype=np.float64)
    end_arr = np.asarray(ends, dtype=np.float64)
    if start_arr.ndim != 2 or start_arr.shape[1] != 3 or len(start_arr) < 1:
        raise ValueError("starts must be an (N, 3) array with N >= 1")
    if end_arr.shape != start_arr.shape:
        raise ValueError("ends must match starts shape")
    curve = b.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.0
    for start, end in zip(start_arr, end_arr):
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co = (float(start[0]), float(start[1]),
                               float(start[2]), 1.0)
        spline.points[1].co = (float(end[0]), float(end[1]),
                               float(end[2]), 1.0)
    obj = b.data.objects.new(name, curve)
    b.context.scene.collection.objects.link(obj)
    _attach_radius_modifier(
        b,
        obj,
        camera_obj=camera_obj,
        fov_x_deg=fov_x_deg,
        width_px=width_px,
        target_px=target_px,
        r_min=r_min,
        r_max=r_max,
        profile_segments=profile_segments,
        taper_tail_ratio=1.0,
    )
    if material is not None:
        curve.materials.append(material)
    return obj
