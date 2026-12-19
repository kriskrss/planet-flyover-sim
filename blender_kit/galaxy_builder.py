"""Point-cloud starfield instancer, procedural golden spiral galaxy, Sgr A*, and cyan wave curves."""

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
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    bv_to_linear_rgb,
    default_textures_dir,
    make_emissive_material,
    make_luminous_spiral_disk_material,
    make_star_attribute_material,
)

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError("This function must run inside Blender (bpy is unavailable).")
    return bpy


def starfield_attributes_from_hyg(
    pos_xyz: np.ndarray,
    mag: np.ndarray,
    ci: np.ndarray,
    mag_limit: float = 6.5,
    min_radius: float = 0.035,
    max_radius: float = 0.20,
    min_strength: float = 0.35,
    max_strength: float = 4.5,
) -> dict[str, np.ndarray]:
    """Compute per-star positions, radii, linear RGBA colors, and emission strengths from HYG arrays."""
    pos = np.asarray(pos_xyz, dtype=np.float32)
    mags = np.asarray(mag, dtype=np.float64)
    cis = np.asarray(ci, dtype=np.float64)

    mask = np.isfinite(mags) & (mags <= float(mag_limit)) & np.all(np.isfinite(pos), axis=1)
    pos = pos[mask]
    mags = mags[mask]
    cis = cis[mask]

    # Map bright magnitudes (-1.5 .. mag_limit) smoothly to [0, 1].
    mag_span = max(float(mag_limit) - (-1.5), 1.0)
    brightness = np.clip((float(mag_limit) - mags) / mag_span, 0.0, 1.0)
    radii = (min_radius + (max_radius - min_radius) * (brightness ** 1.4)).astype(np.float32)
    # Keep faint stars below the Fog Glow threshold (~0.85) so only bright stars bloom.
    strengths = (min_strength + (max_strength - min_strength) * (brightness ** 2.1)).astype(np.float32)

    colors = np.ones((len(pos), 4), dtype=np.float32)
    for i, c_val in enumerate(cis):
        r, g, b = bv_to_linear_rgb(float(c_val))
        colors[i, 0] = r
        colors[i, 1] = g
        colors[i, 2] = b
    return {
        "positions": pos,
        "radii": radii,
        "colors": colors,
        "strengths": strengths,
    }


def generate_spiral_galaxy_points(
    n_stars: int = 7000,
    n_arms: int = 4,
    radius_units: float = 42.0,
    arm_pitch_deg: float = 14.0,
    core_radius: float = 4.2,
    thickness_units: float = 1.4,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a procedural Observatory Dark golden spiral galaxy point distribution."""
    rng = np.random.default_rng(int(seed))
    n_total = int(n_stars)
    n_bulge = int(round(n_total * 0.26))
    n_arms_pts = int(round(n_total * 0.56))
    n_disk = n_total - n_bulge - n_arms_pts

    gold_core = np.array(hex_to_linear_rgba(PALETTE_HEX["core_gold"])[:3], dtype=np.float64)
    white_core = np.array(hex_to_linear_rgba(PALETTE_HEX["core_white"])[:3], dtype=np.float64)
    cool_arm = np.array(bv_to_linear_rgb(-0.08), dtype=np.float64)

    # 1. Central golden bulge with inner exclusion zone around Sgr A*.
    r_excl = max(0.85, core_radius * 0.22)
    r_bulge = r_excl + rng.exponential(scale=core_radius * 0.62, size=n_bulge)
    r_bulge = np.clip(r_bulge, r_excl, radius_units * 0.36)
    theta_b = rng.uniform(0.0, 2.0 * math.pi, size=n_bulge)
    z_b = rng.normal(0.0, thickness_units * 0.65, size=n_bulge) * np.exp(-r_bulge / (core_radius * 1.8))
    bulge_xyz = np.column_stack([r_bulge * np.cos(theta_b), r_bulge * np.sin(theta_b), z_b])

    # 2. Logarithmic spiral arms.
    pitch_tan = math.tan(math.radians(arm_pitch_deg))
    r_arm = rng.uniform(core_radius * 0.45, radius_units * 0.98, size=n_arms_pts)
    arm_idx = rng.integers(0, max(1, int(n_arms)), size=n_arms_pts)
    arm_offset = (2.0 * math.pi * arm_idx) / max(1, int(n_arms))
    spiral_angle = np.log(np.maximum(r_arm / max(core_radius * 0.35, 0.5), 1.0)) / max(pitch_tan, 0.1)
    scatter = rng.normal(0.0, 0.26, size=n_arms_pts) * (0.55 + 0.65 * (r_arm / radius_units))
    theta_a = arm_offset + spiral_angle + scatter
    z_a = rng.normal(0.0, thickness_units * 0.28, size=n_arms_pts) * (0.4 + 0.6 * (1.0 - r_arm / radius_units))
    arm_xyz = np.column_stack([r_arm * np.cos(theta_a), r_arm * np.sin(theta_a), z_a])

    # 3. Sparse outer field disk stars.
    r_disk = np.sqrt(rng.uniform(0.0, 1.0, size=n_disk)) * radius_units
    r_disk = np.maximum(r_disk, r_excl)
    theta_d = rng.uniform(0.0, 2.0 * math.pi, size=n_disk)
    z_d = rng.normal(0.0, thickness_units * 0.35, size=n_disk)
    disk_xyz = np.column_stack([r_disk * np.cos(theta_d), r_disk * np.sin(theta_d), z_d])

    positions = np.vstack([bulge_xyz, arm_xyz, disk_xyz]).astype(np.float32)
    components = np.concatenate([
        np.zeros(n_bulge, dtype=np.int32),
        np.ones(n_arms_pts, dtype=np.int32),
        np.full(n_disk, 2, dtype=np.int32),
    ])  # 0 bulge, 1 spiral arm, 2 field disk
    radii_xy = np.hypot(positions[:, 0], positions[:, 1])
    norm_r = np.clip(radii_xy / max(radius_units, 1e-6), 0.0, 1.0)

    # Blend warm white/gold in core toward cooler pale gold/blue-white in outer arms.
    colors = np.ones((n_total, 4), dtype=np.float32)
    for i in range(n_total):
        t = float(norm_r[i])
        if t < 0.25:
            mix = t / 0.25
            rgb = (1.0 - mix) * white_core + mix * gold_core
        else:
            mix = min(1.0, (t - 0.25) / 0.75)
            rgb = (1.0 - 0.65 * mix) * gold_core + (0.65 * mix) * cool_arm
        colors[i, :3] = rgb.astype(np.float32)

    star_radii = rng.uniform(0.045, 0.14, size=n_total) * (1.25 - 0.45 * norm_r)
    strengths = (0.45 + 1.85 * ((1.0 - norm_r) ** 1.8)) * rng.uniform(0.65, 1.25, size=n_total)
    # Keep outermost disk stars subtle so typography and foreground trails stay crisp.
    strengths[:n_bulge] *= 1.35
    return {
        "positions": positions,
        "radii": star_radii.astype(np.float32),
        "colors": colors,
        "strengths": strengths.astype(np.float32),
        "components": components,
        "norm_r": norm_r.astype(np.float32),
    }


def generate_cyan_wave_curves(
    radius_units: float = 42.0,
    solar_radius_units: float = 22.9,
    wave_amp_units: float = 1.3,
    wave_cycles: int = 4,
    ring_radii_fracs: tuple[float, ...] = (0.28, 0.545, 0.82),
    points_per_curve: int = 160,
) -> dict[str, np.ndarray]:
    """Generate cyan (#4CC9F0) galactic reference rings and vertical oscillation wave curve."""
    curves: dict[str, np.ndarray] = {}
    angles = np.linspace(0.0, 2.0 * math.pi, int(points_per_curve), endpoint=True)

    for idx, frac in enumerate(ring_radii_fracs):
        r = float(radius_units) * float(frac)
        ring = np.column_stack(
            [
                r * np.cos(angles),
                r * np.sin(angles),
                np.zeros_like(angles),
            ]
        )
        curves[f"CyanRing_{idx}"] = ring

    wave_z = float(wave_amp_units) * np.sin(float(wave_cycles) * angles)
    wave = np.column_stack(
        [
            float(solar_radius_units) * np.cos(angles),
            float(solar_radius_units) * np.sin(angles),
            wave_z,
        ]
    )
    curves["CyanSolarWave"] = wave
    return curves


def build_point_cloud_starfield(
    name: str,
    positions: np.ndarray,
    radii: np.ndarray,
    colors_linear: np.ndarray,
    strengths: np.ndarray,
    subdivisions: int = 1,
    material: Any = None,
) -> Any:
    """Build a Geometry-Nodes instanced point-cloud starfield mesh with per-star attributes."""
    b = _require_bpy()
    pos = np.asarray(positions, dtype=np.float32)
    rad = np.asarray(radii, dtype=np.float32)
    col = np.asarray(colors_linear, dtype=np.float32)
    str_arr = np.asarray(strengths, dtype=np.float32)

    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(pos.tolist(), [], [])
    mesh.update()

    attr_col = mesh.attributes.new("star_color", "FLOAT_COLOR", "POINT")
    attr_col.data.foreach_set("color", col.reshape(-1))

    attr_rad = mesh.attributes.new("star_radius", "FLOAT", "POINT")
    attr_rad.data.foreach_set("value", rad.reshape(-1))

    attr_str = mesh.attributes.new("star_strength", "FLOAT", "POINT")
    attr_str.data.foreach_set("value", str_arr.reshape(-1))

    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)

    if material is None:
        material = make_star_attribute_material(name=f"{name}_Mat")

    mod = obj.modifiers.new("StarFieldInstances", "NODES")
    ng = b.data.node_groups.new(f"{name}_GeoNodes", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")

    ico = ng.nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Subdivisions"].default_value = int(subdivisions)
    ico.inputs["Radius"].default_value = 1.0
    smooth = ng.nodes.new("GeometryNodeSetShadeSmooth")

    rad_in = ng.nodes.new("GeometryNodeInputNamedAttribute")
    rad_in.data_type = "FLOAT"
    rad_in.inputs["Name"].default_value = "star_radius"

    inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    real = ng.nodes.new("GeometryNodeRealizeInstances")
    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material

    ng.links.new(gi.outputs["Geometry"], inst.inputs["Points"])
    ng.links.new(ico.outputs["Mesh"], smooth.inputs["Geometry"])
    ng.links.new(smooth.outputs["Geometry"], inst.inputs["Instance"])
    ng.links.new(rad_in.outputs["Attribute"], inst.inputs["Scale"])
    ng.links.new(inst.outputs["Instances"], real.inputs["Geometry"])
    ng.links.new(real.outputs["Geometry"], set_mat.inputs["Geometry"])
    ng.links.new(set_mat.outputs["Geometry"], go.inputs["Geometry"])
    return obj


def build_sgr_a_marker(
    name: str = "SgrAStar",
    core_radius: float = 0.55,
    ring_radius: float = 0.92,
    ring_tube: float = 0.06,
) -> Any:
    """Create the dark Sgr A* central sphere surrounded by a crisp golden photon ring."""
    b = _require_bpy()
    b.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=float(core_radius),
        location=(0.0, 0.0, 0.0),
    )
    bh_obj = b.context.active_object
    bh_obj.name = name
    for poly in bh_obj.data.polygons:
        poly.use_smooth = True

    black_mat = b.data.materials.new(f"{name}_BlackHoleMat")
    nt = ensure_node_tree(black_mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bh_obj.data.materials.append(black_mat)

    ring_angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=True)
    ring_pts = np.column_stack(
        [
            float(ring_radius) * np.cos(ring_angles),
            float(ring_radius) * np.sin(ring_angles),
            np.zeros_like(ring_angles),
        ]
    )
    ring_mat = make_emissive_material(f"{name}_RingMat", PALETTE_HEX["core_gold"], strength=7.5)
    ring_obj = build_tapered_trail_ribbon(
        name=f"{name}_PhotonRing",
        points_xyz=ring_pts,
        radius=float(ring_tube),
        radial_segments=8,
        taper_tail_ratio=1.0,
        smooth_subdivisions=1,
        material=ring_mat,
    )
    ring_obj.parent = bh_obj
    return bh_obj


def _build_galaxy_disk_plane(
    name: str,
    radius_units: float,
    textures_dir: Path | str | None = None,
    emission_strength: float = 0.6,
    z_offset: float = -0.08,
) -> Any | None:
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    disk_tex = tex_root / "galaxy_disk.png"
    if not disk_tex.exists():
        return None

    b.ops.mesh.primitive_plane_add(size=float(radius_units) * 2.0, location=(0.0, 0.0, float(z_offset)))
    plane = b.context.active_object
    plane.name = name

    mat = b.data.materials.new(f"{name}_Mat")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = b.data.images.load(str(disk_tex), check_existing=True)

    tint = nt.nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 0.2
    tint.inputs[7].default_value = hex_to_linear_rgba(PALETTE_HEX["core_gold"], alpha=1.0)
    nt.links.new(tex.outputs["Color"], tint.inputs[6])

    alpha_mul = nt.nodes.new("ShaderNodeMath")
    alpha_mul.operation = "MULTIPLY"
    alpha_mul.inputs[1].default_value = 0.45
    nt.links.new(tex.outputs["Alpha"], alpha_mul.inputs[0])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = float(emission_strength)
    nt.links.new(tint.outputs[2], emit.inputs["Color"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha_mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    set_material_render_method(mat, "BLENDED")
    plane.data.materials.append(mat)
    return plane


def build_procedural_galaxy(
    name: str = "MilkyWay",
    radius_units: float = 42.0,
    n_stars: int = 7000,
    solar_radius_units: float = 22.9,
    textures_dir: Path | str | None = None,
    include_sgr_a: bool = True,
    include_cyan_waves: bool = True,
    seed: int = 42,
    star_subdivisions: int = 2,
    star_radius_scale: float = 0.60,
) -> Any:
    """Build a procedural Observatory Dark golden spiral galaxy with Sgr A* and cyan waves."""
    b = _require_bpy()
    root = b.data.objects.new(name, None)
    b.context.scene.collection.objects.link(root)

    # Luminous layers (Rig v6 Phase 2): glow plane under textured or
    # procedural spiral disk plane, star cloud on top. No cream oval.
    glow_plane = _build_textured_glow_plane(
        f"{name}_GlowPlane", float(radius_units) * 1.18,
        textures_dir=textures_dir, z_offset=-0.03 * float(radius_units),
    )
    if glow_plane is None:
        glow_plane = _build_procedural_spiral_plane(
            f"{name}_GlowPlane", float(radius_units) * 1.18,
            strength=0.55, z_offset=-0.03 * float(radius_units),
        )
    glow_plane.parent = root
    disk_plane = _build_galaxy_disk_plane(
        name=f"{name}_DiskPlane",
        radius_units=radius_units,
        textures_dir=textures_dir,
        emission_strength=0.85,
        z_offset=-0.015 * float(radius_units),
    )
    if disk_plane is None:
        disk_plane = _build_procedural_spiral_plane(
            f"{name}_DiskPlane", float(radius_units),
            strength=1.6, z_offset=-0.015 * float(radius_units),
        )
    disk_plane.parent = root

    pts = generate_spiral_galaxy_points(
        n_stars=n_stars,
        radius_units=radius_units,
        seed=seed,
    )
    starfield = build_point_cloud_starfield(
        name=f"{name}_SpiralStars",
        positions=pts["positions"],
        radii=pts["radii"] * float(star_radius_scale),
        colors_linear=pts["colors"],
        strengths=pts["strengths"],
        subdivisions=int(star_subdivisions),
    )
    starfield.parent = root

    if include_sgr_a:
        sgr_a = build_sgr_a_marker(name=f"{name}_SgrA")
        sgr_a.parent = root

    if include_cyan_waves:
        curves = generate_cyan_wave_curves(
            radius_units=radius_units,
            solar_radius_units=solar_radius_units,
        )
        cyan_mat = make_emissive_material(f"{name}_CyanWaveMat", PALETTE_HEX["cyan_wave"], strength=1.5)
        for curve_name, curve_pts in curves.items():
            ribbon_rad = 0.08 if "Wave" in curve_name else 0.045
            c_obj = build_tapered_trail_ribbon(
                name=f"{name}_{curve_name}",
                points_xyz=curve_pts,
                radius=ribbon_rad,
                radial_segments=6,
                taper_tail_ratio=1.0,
                smooth_subdivisions=1,
                material=cyan_mat,
            )
            c_obj.parent = root

    return root


# ---------------------------------------------------------------------------
# Phase 3 A3: particle-scene instancer. Reads particles_scene.npz written
# by sim_core.particles.export_particles_npz and builds ONE mesh whose
# vertices are the particle positions, with a Geometry-Nodes Instance on
# Points group instancing a small icosphere per point (crisp discrete
# points, Option 1B). No per-object Python loops over particles.
# ---------------------------------------------------------------------------


_PARTICLE_NPZ_CACHE: dict[str, tuple[int, int, dict[str, np.ndarray]]] = {}


def _normalize_rgba(color: Any) -> tuple[float, float, float, float]:
    if isinstance(color, str):
        rgba = hex_to_linear_rgba(color)
        return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    vals = tuple(float(x) for x in color)
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2], 1.0)
    if len(vals) == 4:
        return vals
    raise ValueError(f"Expected hex string or 3/4-tuple RGBA color, got {color!r}")


def _load_particle_npz(
    source: str | Path | np.ndarray | dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Load particle arrays once per (resolved_path, mtime_ns, size) or wrap preloaded arrays."""
    if isinstance(source, np.ndarray):
        return {"pos": np.asarray(source, dtype=np.float32)}
    if isinstance(source, dict):
        return source
    path = Path(source).resolve()
    st = path.stat()
    key = str(path)
    cached = _PARTICLE_NPZ_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    loaded: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        loaded["pos"] = np.asarray(data["pos"], dtype=np.float32)
        if "age" in data.files:
            loaded["age"] = np.asarray(data["age"], dtype=np.float32)
        if "vel" in data.files:
            loaded["vel"] = np.asarray(data["vel"], dtype=np.float32)
    _PARTICLE_NPZ_CACHE[key] = (st.st_mtime_ns, st.st_size, loaded)
    return loaded


def _particle_emission_material(b: Any, name: str, color: Any, strength: float) -> Any:
    mat = b.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = _normalize_rgba(color)
    emis.inputs["Strength"].default_value = float(strength)
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_particle_points(
    name: str,
    npz_path: str | Path,
    frame: int = 0,
    point_radius: float = 0.01,
    color: Any = (1.0, 1.0, 1.0, 1.0),
    emission_strength: float = 2.0,
) -> Any:
    """Build the instanced point cloud for one frame of a particle scene."""
    b = _require_bpy()
    data = _load_particle_npz(npz_path)
    pos_all = data["pos"]
    pos = np.asarray(pos_all[frame] if pos_all.ndim == 3 else pos_all, dtype=np.float32)
    age_all = data.get("age")
    if age_all is not None:
        age = np.asarray(age_all[frame] if age_all.ndim == 2 else age_all, dtype=np.float32)
    else:
        age = np.zeros(len(pos), dtype=np.float32)
    speed = None
    vel_all = data.get("vel")
    if vel_all is not None:
        v_frame = vel_all[frame] if vel_all.ndim == 3 else vel_all
        speed = np.linalg.norm(v_frame, axis=-1).astype(np.float32)

    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(pos.tolist(), [], [])
    mesh.update()

    attr_age = mesh.attributes.new("particle_age", "FLOAT", "POINT")
    attr_age.data.foreach_set("value", age.reshape(-1))
    if speed is not None:
        attr_speed = mesh.attributes.new("particle_speed", "FLOAT", "POINT")
        attr_speed.data.foreach_set("value", speed.reshape(-1))

    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)

    material = _particle_emission_material(b, name, color, emission_strength)
    mod = obj.modifiers.new("ParticleInstances", "NODES")
    ng = b.data.node_groups.new(f"{name}_GeoNodes", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = ng

    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    ico = ng.nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Subdivisions"].default_value = 1
    ico.inputs["Radius"].default_value = float(point_radius)
    inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    real = ng.nodes.new("GeometryNodeRealizeInstances")
    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material

    ng.links.new(gi.outputs["Geometry"], inst.inputs["Points"])
    ng.links.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    ng.links.new(inst.outputs["Instances"], real.inputs["Geometry"])
    ng.links.new(real.outputs["Geometry"], set_mat.inputs["Geometry"])
    ng.links.new(set_mat.outputs["Geometry"], go.inputs["Geometry"])
    return obj


def set_particle_frame(
    obj: Any,
    npz_path: str | Path | np.ndarray | dict[str, np.ndarray],
    frame: int,
) -> None:
    """Rewrite a particle cloud's vertex positions from a cached npz or preloaded array."""
    data = _load_particle_npz(npz_path)
    pos_all = data["pos"]
    pos = np.asarray(pos_all[frame] if pos_all.ndim == 3 else pos_all, dtype=np.float32)
    mesh = obj.data
    if len(mesh.vertices) != len(pos):
        raise ValueError(
            f"Frame {frame} has {len(pos)} particles, mesh has {len(mesh.vertices)}"
        )
    mesh.vertices.foreach_set("co", pos.reshape(-1))
    vel_all = data.get("vel")
    if vel_all is not None and "particle_speed" in mesh.attributes:
        v_frame = vel_all[frame] if vel_all.ndim == 3 else vel_all
        speed = np.linalg.norm(v_frame, axis=-1).astype(np.float32)
        mesh.attributes["particle_speed"].data.foreach_set("value", speed.reshape(-1))
    age_all = data.get("age")
    if age_all is not None and age_all.ndim == 2 and "particle_age" in mesh.attributes:
        mesh.attributes["particle_age"].data.foreach_set(
            "value", np.asarray(age_all[frame], dtype=np.float32).reshape(-1)
        )
    mesh.update()


# ---------------------------------------------------------------------------
# Rig v6 Phase 2 part A: luminous spiral galaxies, not cream ovals.
# Textured disk + glow planes layered with a 3D bulge/spiral star cloud;
# procedural spiral shader fallback when textures are absent.
# ---------------------------------------------------------------------------


def luminous_spiral_galaxy_attributes(
    n_stars: int = 2600,
    radius_units: float = 1.0,
    seed: int = 42,
    arms: int = 2,
) -> dict[str, np.ndarray]:
    """Scaled luminous-spiral point attributes for any galaxy radius.

    Wraps generate_spiral_galaxy_points (authored at 42 units) and
    rescales positions, thickness and point radii to ``radius_units``,
    flooring point radii so small Local Group spirals still read.
    Core strengths stay HDR (above 2) so the bulge blooms; arm stars
    are blue-white against the gold core.
    """
    if radius_units <= 0 or n_stars < 10:
        raise ValueError("radius_units > 0 and n_stars >= 10 required")
    pts = generate_spiral_galaxy_points(
        n_stars=int(n_stars),
        n_arms=int(arms),
        radius_units=float(radius_units),
        core_radius=float(radius_units) * 0.10,
        thickness_units=float(radius_units) * 0.035,
        seed=int(seed),
    )
    scale = float(radius_units) / 42.0
    radii = np.clip(
        pts["radii"] * scale,
        float(radius_units) * 0.0035,
        float(radius_units) * 0.014,
    )
    return {
        "positions": pts["positions"],
        "radii": radii.astype(np.float32),
        "colors": pts["colors"],
        "strengths": pts["strengths"],
        "components": pts["components"],
        "norm_r": pts["norm_r"],
    }


def dense_spiral_galaxy_attributes(
    n_stars: int = 24000,
    radius_units: float = 1.0,
    seed: int = 42,
    arms: int = 2,
    camera_pos=None,
) -> dict[str, np.ndarray]:
    """24k dense spiral volume attributes (Rig v7 Phase 1).

    Wires render_polish.dense_spiral_particles (log-spiral arms,
    flared thickness, inward density bias) into the galaxy
    builder, with per-particle colour/strength by norm_r and
    log-depth size/alpha falloff from spiral_particle_depth when
    a camera position is known; without one, size falls with
    norm_r so outer-arm particles stay fine. Deterministic.
    """
    from blender_kit.render_polish import (
        dense_spiral_particles, spiral_particle_depth)

    if radius_units <= 0 or n_stars < 100:
        raise ValueError("radius_units > 0 and n_stars >= 100 required")
    r = float(radius_units)
    pts = dense_spiral_particles(
        n_particles=int(n_stars), radius_units=r, arms=int(arms),
        thickness_units=0.035 * r, seed=int(seed))
    positions = pts["positions"]
    norm_r = pts["norm_r"]
    rng = np.random.default_rng(int(seed) + 7)
    gold = np.array([1.0, 0.82, 0.52])
    blue = np.array([0.62, 0.78, 1.0])
    mix = np.clip(norm_r / 0.75, 0.0, 1.0)[:, None]
    colors = np.column_stack([
        (1.0 - mix) * gold + mix * blue,
        np.ones(len(norm_r))]).astype(np.float32)
    strengths = ((0.22 + 1.3 * (1.0 - norm_r) ** 1.7)
                 * rng.uniform(0.6, 1.25, len(norm_r))).astype(np.float32)
    radii = np.clip(
        rng.uniform(0.0028, 0.0075, len(norm_r)) * r
        * (1.3 - 0.6 * norm_r),
        r * 0.0022, r * 0.010).astype(np.float32)
    if camera_pos is not None:
        cam = np.asarray(camera_pos, dtype=float)
        dist = float(np.linalg.norm(cam))
        depth = spiral_particle_depth(
            positions, cam, near_dist=max(dist - r, 0.1),
            far_dist=dist + r)
        radii = (radii * depth["size_scale"]).astype(np.float32)
        strengths = (strengths * depth["alpha_scale"]).astype(np.float32)
    return {
        "positions": positions,
        "radii": radii,
        "colors": colors,
        "strengths": strengths,
        "norm_r": norm_r,
        "arm": pts["arm"],
    }


def _build_textured_glow_plane(
    name: str,
    radius_units: float,
    textures_dir: Path | str | None = None,
    emission_strength: float = 0.9,
    z_offset: float = 0.0,
) -> Any | None:
    """Emissive-alpha galaxy_glow.png plane, or None without the texture."""
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    glow_tex = tex_root / "galaxy_glow.png"
    if not glow_tex.exists():
        return None
    b.ops.mesh.primitive_plane_add(
        size=float(radius_units) * 2.0, location=(0.0, 0.0, float(z_offset))
    )
    plane = b.context.active_object
    plane.name = name
    mat = b.data.materials.new(f"{name}_Mat")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = b.data.images.load(str(glow_tex), check_existing=True)
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = float(emission_strength)
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    set_material_render_method(mat, "BLENDED")
    plane.data.materials.append(mat)
    return plane


def build_luminous_spiral_galaxy(
    name: str = "SpiralGalaxy",
    radius_units: float = 1.0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_stars: int = 2600,
    seed: int = 42,
    arms: int = 2,
    textures_dir: Path | str | None = None,
    include_disk_plane: bool = True,
    include_glow_plane: bool = True,
    dense_particles: bool = False,
    camera_pos=None,
) -> Any:
    """Luminous 3D spiral galaxy: disk plane, glow plane, star cloud.

    Layers, back to front: textured galaxy_glow plane (procedural
    spiral shader at low strength when the texture is absent),
    textured galaxy_disk plane (same procedural fallback), and the
    bulge/spiral/field star point cloud with HDR core strengths. The
    galaxy reads as a glowing spiral from oblique angles and never
    as a flat cream oval. Returns the root empty; children are named
    ``<name>_GlowPlane`` / ``<name>_DiskPlane`` / ``<name>_SpiralStars``.
    """
    b = _require_bpy()
    if radius_units <= 0:
        raise ValueError("radius_units must be positive")
    root = b.data.objects.new(name, None)
    b.context.scene.collection.objects.link(root)
    root.location = tuple(float(v) for v in location)
    root.rotation_euler = tuple(float(v) for v in rotation_euler)
    r = float(radius_units)

    if include_glow_plane:
        glow = _build_textured_glow_plane(
            f"{name}_GlowPlane", r * 1.18,
            textures_dir=textures_dir, z_offset=-0.03 * r,
        )
        if glow is None:
            glow = _build_procedural_spiral_plane(
                f"{name}_GlowPlane", r * 1.18, arms=arms,
                strength=0.55, z_offset=-0.03 * r,
            )
        glow.parent = root
    if include_disk_plane:
        disk = _build_galaxy_disk_plane(
            name=f"{name}_DiskPlane", radius_units=r,
            textures_dir=textures_dir, emission_strength=0.85,
            z_offset=-0.015 * r,
        )
        if disk is None:
            disk = _build_procedural_spiral_plane(
                f"{name}_DiskPlane", r, arms=arms,
                strength=1.6, z_offset=-0.015 * r,
            )
        disk.parent = root

    if dense_particles:
        # 24k volume: subdiv 0 instances keep the realized mesh
        # near 0.5M tris; subdiv 1 would quadruple it for dots
        # that read as points either way.
        # Caller count stands: forcing 24k here made the cosmic
        # home spiral a saturated white ring (V4 halo 0.264,
        # Earth V6 contrast 0.076 on Mac preview) and OOM-killed
        # the VM preview at the local-group frame.
        attrs = dense_spiral_galaxy_attributes(
            n_stars=int(n_stars), radius_units=r,
            seed=seed, arms=arms, camera_pos=camera_pos)
        subdivisions = 0
    else:
        attrs = luminous_spiral_galaxy_attributes(
            n_stars=n_stars, radius_units=r, seed=seed, arms=arms
        )
        subdivisions = 1
    stars = build_point_cloud_starfield(
        name=f"{name}_SpiralStars",
        positions=attrs["positions"],
        radii=attrs["radii"],
        colors_linear=attrs["colors"],
        strengths=attrs["strengths"],
        subdivisions=subdivisions,
    )
    stars["pf_dense_particles"] = bool(dense_particles)
    stars["pf_particle_count"] = int(len(attrs["positions"]))
    stars.parent = root
    return root


def _build_procedural_spiral_plane(
    name: str,
    radius_units: float,
    arms: int = 2,
    strength: float = 1.6,
    z_offset: float = 0.0,
) -> Any:
    """Disk plane with the procedural luminous spiral shader."""
    b = _require_bpy()
    b.ops.mesh.primitive_plane_add(
        size=float(radius_units) * 2.0, location=(0.0, 0.0, float(z_offset))
    )
    plane = b.context.active_object
    plane.name = name
    plane.data.materials.append(
        make_luminous_spiral_disk_material(
            f"{name}_Mat", radius_units=float(radius_units),
            arms=int(arms), strength=float(strength),
        )
    )
    return plane
