"""Emissive star shaders, NASA 2K planet PBR materials, and tapered trail ribbons."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.compat_53 import (
    PALETTE_HEX,
    ensure_node_tree,
    hex_to_linear_rgba,
    set_material_render_method,
    srgb_to_linear,
)

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]


PLANET_TEXTURES: dict[str, str] = {
    "Mercury": "2k_mercury.jpg",
    "Venus": "2k_venus_surface.jpg",
    "Earth": "2k_earth_daymap.jpg",
    "Mars": "2k_mars.jpg",
    "Jupiter": "2k_jupiter.jpg",
    "Saturn": "2k_saturn.jpg",
    "Uranus": "2k_uranus.jpg",
    "Neptune": "2k_neptune.jpg",
    "Sun": "2k_sun_bright.jpg",
}

# Obliquity to orbit (degrees) from NASA Planetary Fact Sheet.
PLANET_AXIAL_TILT_DEG: dict[str, float] = {
    "Mercury": 0.03,
    "Venus": 177.36,
    "Earth": 23.44,
    "Mars": 25.19,
    "Jupiter": 3.13,
    "Saturn": 26.73,
    "Uranus": 97.77,
    "Neptune": 28.32,
    "Sun": 7.25,
}


def default_textures_dir() -> Path:
    """Return the repository read-only textures directory."""
    return Path(__file__).resolve().parent.parent / "data" / "textures"


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError("This function must run inside Blender (bpy is unavailable).")
    return bpy


def bv_to_srgb(bv: float) -> tuple[float, float, float]:
    """Convert astronomical B-V color index to sRGB (r, g, b) in [0, 1].

    Uses Ballesteros (2012) effective temperature approximation followed by
    a smooth Planck-inspired RGB curve tuned for Observatory Dark backgrounds.
    """
    if not math.isfinite(bv):
        bv = 0.6
    c = max(-0.4, min(2.0, float(bv)))

    # Ballesteros formula for stellar effective temperature (Kelvin).
    t_eff = 4600.0 * (1.0 / (0.92 * c + 1.7) + 1.0 / (0.92 * c + 0.62))
    t_eff = max(1800.0, min(35000.0, t_eff))
    t = t_eff / 100.0

    # Tanner Helland blackbody approximation in sRGB [0, 255].
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661
        if t <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0

    r_norm = max(0.0, min(1.0, r / 255.0))
    g_norm = max(0.0, min(1.0, g / 255.0))
    b_norm = max(0.0, min(1.0, b / 255.0))

    # Keep subtle saturation while blending slightly toward clean star white.
    return (
        0.15 + 0.85 * r_norm,
        0.15 + 0.85 * g_norm,
        0.15 + 0.85 * b_norm,
    )


def bv_to_linear_rgb(bv: float) -> tuple[float, float, float]:
    """Convert astronomical B-V color index to linear RGB for Blender shaders."""
    r, g, b = bv_to_srgb(bv)
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


def make_emissive_material(
    name: str,
    color: str | tuple[float, float, float] | tuple[float, float, float, float],
    strength: float = 8.0,
) -> Any:
    """Create a pure emission material from a hex string or linear RGB(A) color."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")

    if isinstance(color, str):
        rgba = hex_to_linear_rgba(color, alpha=1.0)
    elif len(color) == 3:
        rgba = (float(color[0]), float(color[1]), float(color[2]), 1.0)
    else:
        rgba = tuple(float(x) for x in color)

    emit.inputs["Color"].default_value = rgba
    emit.inputs["Strength"].default_value = float(strength)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_star_attribute_material(name: str = "StarPointEmission") -> Any:
    """Create a starfield shader driven by per-point star_color and star_strength attributes."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    attr_col = nt.nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "star_color"
    attr_col.attribute_type = "GEOMETRY"

    attr_str = nt.nodes.new("ShaderNodeAttribute")
    attr_str.attribute_name = "star_strength"
    attr_str.attribute_type = "GEOMETRY"

    nt.links.new(attr_col.outputs["Color"], emit.inputs["Color"])
    nt.links.new(attr_str.outputs["Fac"], emit.inputs["Strength"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_planet_pbr_material(
    planet_name: str,
    textures_dir: Path | str | None = None,
    roughness: float = 0.88,
    ambient_emission: float = 0.05,
    sun_emission_strength: float = 6.5,
) -> Any:
    """Create a 2K NASA/Solar System Scope textured material for a planet or the Sun."""
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    canonical = next((k for k in PLANET_TEXTURES if k.lower() == planet_name.strip().lower()), None)
    if canonical is None:
        raise KeyError(f"Unknown planet '{planet_name}'. Available: {sorted(PLANET_TEXTURES)}")

    tex_path = tex_root / PLANET_TEXTURES[canonical]
    if not tex_path.exists():
        raise FileNotFoundError(f"Missing texture {tex_path}")

    mat = b.data.materials.new(f"Mat_{canonical}")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = b.data.images.load(str(tex_path), check_existing=True)

    if canonical == "Sun":
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = float(sun_emission_strength)
        nt.links.new(tex_node.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        # Low fill emission preserves dark-side terminator readability below bloom threshold.
        if ambient_emission > 0.0:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = float(ambient_emission)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_saturn_ring_material(
    textures_dir: Path | str | None = None,
    ambient_emission: float = 0.04,
) -> Any:
    """Create Saturn's ring material using 2k_saturn_ring_alpha.png with dithered alpha."""
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    tex_path = tex_root / "2k_saturn_ring_alpha.png"
    if not tex_path.exists():
        raise FileNotFoundError(f"Missing Saturn ring texture {tex_path}")

    mat = b.data.materials.new("Mat_SaturnRing")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.90

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = b.data.images.load(str(tex_path), check_existing=True)

    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    if ambient_emission > 0.0:
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(ambient_emission)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    set_material_render_method(mat, "DITHERED")
    return mat


def _build_saturn_ring_object(
    name: str,
    inner_radius: float,
    outer_radius: float,
    segments: int = 96,
    textures_dir: Path | str | None = None,
) -> Any:
    b = _require_bpy()
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    uvs: list[tuple[float, float]] = []

    for i in range(segments + 1):
        ang = 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((ca * inner_radius, sa * inner_radius, 0.0))
        uvs.append((0.0, 0.5))
        verts.append((ca * outer_radius, sa * outer_radius, 0.0))
        uvs.append((1.0, 0.5))

    for i in range(segments):
        idx = i * 2
        faces.append((idx, idx + 1, idx + 3, idx + 2))

    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        poly.use_smooth = True
        for loop_idx in poly.loop_indices:
            uv_layer.data[loop_idx].uv = uvs[mesh.loops[loop_idx].vertex_index]

    ring_obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(ring_obj)
    ring_obj.data.materials.append(make_saturn_ring_material(textures_dir=textures_dir))
    return ring_obj


def make_hero_planet(
    name: str,
    radius: float,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axial_tilt_deg: float | None = None,
    textures_dir: Path | str | None = None,
    segments: int = 64,
    rings: int = 32,
    add_saturn_ring: bool = True,
) -> Any:
    """Build a 2K-textured smooth UV sphere planet with real axial tilt and optional Saturn ring."""
    b = _require_bpy()
    b.ops.mesh.primitive_uv_sphere_add(
        segments=int(segments),
        ring_count=int(rings),
        radius=float(radius),
        location=tuple(float(v) for v in location),
    )
    obj = b.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True

    canonical = next((k for k in PLANET_AXIAL_TILT_DEG if k.lower() == name.strip().lower()), name)
    tilt = axial_tilt_deg if axial_tilt_deg is not None else PLANET_AXIAL_TILT_DEG.get(canonical, 0.0)
    obj.rotation_euler = (math.radians(float(tilt)), 0.0, 0.0)

    mat = make_planet_pbr_material(canonical, textures_dir=textures_dir)
    obj.data.materials.append(mat)

    if canonical == "Saturn" and add_saturn_ring:
        ring_obj = _build_saturn_ring_object(
            name=f"{name}_Ring",
            inner_radius=float(radius) * 1.25,
            outer_radius=float(radius) * 2.30,
            textures_dir=textures_dir,
        )
        ring_obj.parent = obj
        ring_obj.location = (0.0, 0.0, 0.0)
    return obj


def _catmull_rom_resample(points: np.ndarray, subdivisions: int) -> np.ndarray:
    """Upsample a 3D polyline with centripetal/uniform Catmull-Rom interpolation."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2 or subdivisions <= 1:
        return pts

    padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    n_seg = len(pts) - 1
    for i in range(n_seg):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        t_vals = np.linspace(0.0, 1.0, subdivisions, endpoint=False)
        for t in t_vals:
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pos)
    out.append(pts[-1])
    return np.vstack(out)


def build_tube_mesh_data(
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
) -> dict[str, np.ndarray]:
    """Generate smooth parallel-transport tube vertices, quad faces, and trail_factor [0..1]."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("points_xyz must have shape (N, 3) with N >= 2")

    # Drop near-duplicate consecutive vertices so tangents remain well conditioned.
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], diffs > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("points_xyz must contain at least 2 distinct points")

    if smooth_subdivisions > 1 and len(pts) >= 3:
        pts = _catmull_rom_resample(pts, int(smooth_subdivisions))

    n_pts = len(pts)
    seg_vecs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = max(float(cum_len[-1]), 1e-9)
    factors = cum_len / total_len

    tangents = np.zeros_like(pts)
    tangents[0] = seg_vecs[0] / max(seg_lens[0], 1e-9)
    tangents[-1] = seg_vecs[-1] / max(seg_lens[-1], 1e-9)
    if n_pts > 2:
        mid = pts[2:] - pts[:-2]
        mid_n = np.linalg.norm(mid, axis=1, keepdims=True)
        tangents[1:-1] = mid / np.maximum(mid_n, 1e-9)

    # Parallel transport frame prevents ribbon twisting on 3D helical paths.
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(t0, ref)
    normal /= max(float(np.linalg.norm(normal)), 1e-9)
    binormal = np.cross(t0, normal)

    n_rad = max(3, int(radial_segments))
    angles = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = np.zeros((n_pts * n_rad, 3), dtype=np.float32)
    trail_factor = np.zeros(n_pts * n_rad, dtype=np.float32)

    for i in range(n_pts):
        ti = tangents[i]
        if i > 0:
            # Project previous normal onto plane perpendicular to ti.
            normal = normal - np.dot(normal, ti) * ti
            norm_len = float(np.linalg.norm(normal))
            if norm_len < 1e-8:
                ref_i = np.array([0.0, 0.0, 1.0]) if abs(ti[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                normal = np.cross(ti, ref_i)
                norm_len = max(float(np.linalg.norm(normal)), 1e-9)
            normal /= norm_len
            binormal = np.cross(ti, normal)

        f = float(factors[i])
        r_i = float(radius) * (float(taper_tail_ratio) + (1.0 - float(taper_tail_ratio)) * f)
        ring = pts[i][None, :] + r_i * (cos_a[:, None] * normal[None, :] + sin_a[:, None] * binormal[None, :])
        s_idx = i * n_rad
        verts[s_idx : s_idx + n_rad] = ring.astype(np.float32)
        trail_factor[s_idx : s_idx + n_rad] = f

    faces: list[tuple[int, int, int, int]] = []
    for i in range(n_pts - 1):
        base0 = i * n_rad
        base1 = (i + 1) * n_rad
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            faces.append((base0 + j, base0 + jn, base1 + jn, base1 + j))

    return {
        "vertices": verts,
        "faces": np.asarray(faces, dtype=np.int32),
        "trail_factor": trail_factor,
        "n_rings": np.asarray(n_pts, dtype=np.int32),
    }


def make_tapered_trail_material(
    name: str,
    color_hex: str = PALETTE_HEX["trail_coral"],
    head_strength: float = 5.5,
    tail_strength: float = 0.15,
    tail_alpha: float = 0.04,
    alpha_power: float = 1.6,
) -> Any:
    """Create a tapered emissive + transparent ribbon material driven by vertex 'trail_factor'."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "trail_factor"
    attr.attribute_type = "GEOMETRY"

    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = "POWER"
    pow_node.inputs[1].default_value = float(alpha_power)
    nt.links.new(attr.outputs["Fac"], pow_node.inputs[0])

    alpha_map = nt.nodes.new("ShaderNodeMapRange")
    alpha_map.inputs["From Min"].default_value = 0.0
    alpha_map.inputs["From Max"].default_value = 1.0
    alpha_map.inputs["To Min"].default_value = float(tail_alpha)
    alpha_map.inputs["To Max"].default_value = 1.0
    nt.links.new(pow_node.outputs["Value"], alpha_map.inputs["Value"])

    str_map = nt.nodes.new("ShaderNodeMapRange")
    str_map.inputs["From Min"].default_value = 0.0
    str_map.inputs["From Max"].default_value = 1.0
    str_map.inputs["To Min"].default_value = float(tail_strength)
    str_map.inputs["To Max"].default_value = float(head_strength)
    nt.links.new(pow_node.outputs["Value"], str_map.inputs["Value"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
    nt.links.new(str_map.outputs["Result"], emit.inputs["Strength"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha_map.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    set_material_render_method(mat, "BLENDED")
    return mat


def _apply_tube_data_to_mesh(mesh: Any, tube: dict[str, np.ndarray]) -> None:
    verts = tube["vertices"].tolist()
    faces = tube["faces"].tolist()
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True

    attr = mesh.attributes.get("trail_factor")
    if attr is None:
        attr = mesh.attributes.new(name="trail_factor", type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", tube["trail_factor"].astype(np.float32))


def build_tapered_trail_ribbon(
    name: str,
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    color_hex: str = PALETTE_HEX["trail_coral"],
    head_strength: float = 5.5,
    tail_strength: float = 0.15,
    tail_alpha: float = 0.04,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
    material: Any = None,
) -> Any:
    """Create a smooth tapered emissive trail ribbon object in the active Blender scene."""
    b = _require_bpy()
    tube = build_tube_mesh_data(
        points_xyz,
        radius=radius,
        radial_segments=radial_segments,
        taper_tail_ratio=taper_tail_ratio,
        smooth_subdivisions=smooth_subdivisions,
    )
    mesh = b.data.meshes.new(f"{name}_Mesh")
    _apply_tube_data_to_mesh(mesh, tube)

    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    if material is None:
        material = make_tapered_trail_material(
            name=f"{name}_Mat",
            color_hex=color_hex,
            head_strength=head_strength,
            tail_strength=tail_strength,
            tail_alpha=tail_alpha,
        )
    obj.data.materials.append(material)
    return obj


def update_trail_ribbon(
    obj: Any,
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
) -> None:
    """Update an existing trail ribbon mesh in place for per-frame animation."""
    tube = build_tube_mesh_data(
        points_xyz,
        radius=radius,
        radial_segments=radial_segments,
        taper_tail_ratio=taper_tail_ratio,
        smooth_subdivisions=smooth_subdivisions,
    )
    _apply_tube_data_to_mesh(obj.data, tube)


MOON_ALBEDO_HEX: dict[str, str] = {
    "Moon": "#9E9C97",
    "Io": "#D9BE5B",
    "Europa": "#D6CFC2",
    "Ganymede": "#8F867B",
    "Callisto": "#635D56",
    "Titan": "#D49B4B",
}


def make_silicone_sheet_material(
    base_hex: str = "#5A5E66",
    deep_hex: str = "#050608",
    roughness: float = 0.78,
    grid_lines: bool = False,
    grid_spacing: float = 2.0,
    half_extent: float = 95.0,
) -> Any:
    """Matte slate-grey silicone sheet, darkening smoothly into the wells.

    The base colour mixes toward near-black as world Z falls, so deep
    funnels read as self-shadowed depths. Optional world-space grid lines
    (spec sheet.grid_lines) draw thin lighter lines every `grid_spacing`
    units on X and Y.
    """
    b = _require_bpy()
    mat = b.data.materials.new("Mat_SiliconeSheet")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.06

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    depth_map = nt.nodes.new("ShaderNodeMapRange")
    depth_map.inputs["From Min"].default_value = -4.5
    depth_map.inputs["From Max"].default_value = 0.0
    depth_map.inputs["To Min"].default_value = 0.0
    depth_map.inputs["To Max"].default_value = 1.0
    depth_map.clamp = True
    nt.links.new(sep.outputs["Z"], depth_map.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MIX"
    mix.inputs["Color1"].default_value = hex_to_linear_rgba(deep_hex, alpha=1.0)
    mix.inputs["Color2"].default_value = hex_to_linear_rgba(base_hex, alpha=1.0)
    nt.links.new(depth_map.outputs["Result"], mix.inputs["Fac"])

    if grid_lines:
        # Thin lines where world X or Y crosses a multiple of the spacing.
        line_mix = nt.nodes.new("ShaderNodeMixRGB")
        line_mix.blend_type = "MIX"
        nt.links.new(mix.outputs["Color"], line_mix.inputs["Color1"])
        line_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#8A9099", alpha=1.0)
        fac_nodes = []
        for axis in ("X", "Y"):
            div = nt.nodes.new("ShaderNodeMath")
            div.operation = "DIVIDE"
            div.inputs[1].default_value = float(grid_spacing)
            nt.links.new(sep.outputs[axis], div.inputs[0])
            frac = nt.nodes.new("ShaderNodeMath")
            frac.operation = "FRACT"
            nt.links.new(div.outputs["Value"], frac.inputs[0])
            dist = nt.nodes.new("ShaderNodeMath")
            dist.operation = "ABSOLUTE"
            dist.inputs[0].default_value = 0.0
            sub = nt.nodes.new("ShaderNodeMath")
            sub.operation = "SUBTRACT"
            sub.inputs[1].default_value = 0.5
            nt.links.new(frac.outputs["Value"], sub.inputs[0])
            nt.links.new(sub.outputs["Value"], dist.inputs[0])
            band = nt.nodes.new("ShaderNodeMapRange")
            band.inputs["From Min"].default_value = 0.44
            band.inputs["From Max"].default_value = 0.5
            band.inputs["To Min"].default_value = 1.0
            band.inputs["To Max"].default_value = 0.0
            band.clamp = True
            nt.links.new(dist.outputs["Value"], band.inputs["Value"])
            fac_nodes.append(band)
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        nt.links.new(fac_nodes[0].outputs["Result"], add.inputs[0])
        nt.links.new(fac_nodes[1].outputs["Result"], add.inputs[1])
        scale = nt.nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = 0.35
        nt.links.new(add.outputs["Value"], scale.inputs[0])
        nt.links.new(scale.outputs["Value"], line_mix.inputs["Fac"])
        colour_socket = line_mix.outputs["Color"]
    else:
        colour_socket = mix.outputs["Color"]

    # Distance fade: vertices live in object-local coordinates centred
    # on the camera focus, so the texture-coordinate Object X/Y measure
    # true distance from the focus. Fade runs 0 across the inner sheet to
    # 1 at the rim; the rim melts into the space background so the
    # sheet's edge never draws a line across the frame. (Generated
    # coordinates and named vertex attributes both proved unreliable in
    # this EEVEE build; Object coordinates depend only on the vertices.)
    fade_mix = nt.nodes.new("ShaderNodeMixRGB")
    fade_mix.blend_type = "MIX"
    fade_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#080A0E", alpha=1.0)
    tex = nt.nodes.new("ShaderNodeTexCoord")
    gsep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Object"], gsep.inputs["Vector"])
    len_node = nt.nodes.new("ShaderNodeVectorMath")
    len_node.operation = "LENGTH"
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(gsep.outputs["X"], comb.inputs["X"])
    nt.links.new(gsep.outputs["Y"], comb.inputs["Y"])
    nt.links.new(comb.outputs["Vector"], len_node.inputs[0])
    corner = float(half_extent) * 1.41421
    fade_map = nt.nodes.new("ShaderNodeMapRange")
    fade_map.interpolation_type = "SMOOTHSTEP"
    fade_map.inputs["From Min"].default_value = 0.55 * corner
    fade_map.inputs["From Max"].default_value = 0.98 * corner
    fade_map.inputs["To Min"].default_value = 0.0
    fade_map.inputs["To Max"].default_value = 1.0
    fade_map.clamp = True
    nt.links.new(len_node.outputs["Value"], fade_map.inputs["Value"])
    nt.links.new(colour_socket, fade_mix.inputs["Color1"])
    nt.links.new(fade_map.outputs["Result"], fade_mix.inputs["Fac"])
    nt.links.new(fade_mix.outputs["Color"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_black_hole_throat_material() -> Any:
    """Pure black absorber for the event-horizon throat: no light response."""
    b = _require_bpy()
    mat = b.data.materials.new("Mat_BlackHoleThroat")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_moon_material(moon_name: str) -> Any:
    """Matte rocky/icy material in the moon's true mean albedo colour."""
    b = _require_bpy()
    hex_col = MOON_ALBEDO_HEX.get(moon_name, "#9E9C97")
    mat = b.data.materials.new(f"Mat_Moon_{moon_name}")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_col, alpha=1.0)
    bsdf.inputs["Roughness"].default_value = 0.95
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.10
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_test_sphere_material() -> Any:
    """Neutral light-grey material for black hole test spheres."""
    b = _require_bpy()
    mat = b.data.materials.new("Mat_TestSphere")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#B9BDC4", alpha=1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat
