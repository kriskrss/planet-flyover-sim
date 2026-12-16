"""Morphology builders for Rig v3 (plan F4.3, decision D9 default).

Physical-class shaders, disclosed as class and scale, not photographs:
dwarf spheroidal star swarm, irregular Magellanic, barred spiral,
giant elliptical cD with Sersic falloff, blackbody stars by T_eff, and
a relativistic black hole shadow with Doppler photon ring.

bpy is imported lazily inside builders. Pure helpers at the top are
testable without Blender.
"""

from __future__ import annotations

import math

import numpy as np

SHADOW_RS_FACTOR = 3.0 * math.sqrt(3.0) / 2.0  # 2.598, shadow radius in r_s


# ---------------------------------------------------------------- pure helpers

def sersic_density(r: float, n: float = 4.0, r_e: float = 1.0) -> float:
    """Sersic surface density at radius r, normalized to 1 at r_e.

    I(r) = exp(-b_n * ((r/r_e)^(1/n) - 1)), b_n from the Ciotti and
    Bertin approximation. n=4 is the de Vaucouleurs profile for giant
    ellipticals; n=1 is an exponential disc.
    """
    if r < 0 or r_e <= 0 or n <= 0:
        raise ValueError("r >= 0, r_e > 0, n > 0 required")
    b_n = 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n * n)
    return math.exp(-b_n * ((r / r_e) ** (1.0 / n) - 1.0))


def doppler_brightness(angle_rad: float, beta: float) -> float:
    """Relativistic beaming brightness factor for orbiting material.

    angle_rad is measured from the approaching direction: 0 means the
    material moves straight at the camera. Brightness scales as the
    Doppler factor cubed. beta is v/c, in [0, 1).
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    delta = 1.0 / (gamma * (1.0 - beta * math.cos(angle_rad)))
    return delta ** 3


def blackbody_rgb(teff_k: float) -> tuple[float, float, float]:
    """Blackbody color from the single source, linear RGB in [0, 1].

    Delegates to sim_core.stellar_color (Rig v5 Phase 1): the 1,200 to
    45,000 K cap and its disclosure live there. 2400 K is deep crimson,
    5778 K solar gold-white, 9940 K Sirius blue-white.
    """
    from sim_core.stellar_color import blackbody_linear_rgb

    return blackbody_linear_rgb(teff_k)


def spiral_points(n_points: int, radius: float, arms: int = 2,
                  seed: int = 7, bar_frac: float = 0.22) -> np.ndarray:
    """Seeded barred-spiral point cloud, shape (n, 3), disc in XY."""
    rng = np.random.default_rng(seed)
    frac = rng.random(n_points)
    r = radius * np.sqrt(frac)
    arm = rng.integers(0, arms, n_points)
    wind = 2.6 * (r / radius)
    theta = arm * (2.0 * math.pi / arms) + wind + rng.normal(0.0, 0.16, n_points)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    # Bar: pull inner points toward the x axis.
    inner = r < bar_frac * radius
    y[inner] *= 0.35
    x[inner] = np.sign(x[inner]) * np.abs(x[inner]) * 1.4
    z = rng.normal(0.0, 0.018 * radius, n_points) * (1.0 - 0.6 * frac)
    return np.column_stack([x, y, z])


def sersic_points(n_points: int, radius: float, n: float = 4.0,
                  seed: int = 11, flatten: float = 0.72) -> np.ndarray:
    """Seeded Sersic cloud by rejection sampling on sersic_density."""
    rng = np.random.default_rng(seed)
    pts = []
    r_e = 0.35 * radius
    peak = sersic_density(0.0, n=n, r_e=r_e)
    while len(pts) < n_points:
        cand = rng.random(4096) * radius
        accept = rng.random(4096) * peak
        keep = cand[accept <= np.array([sersic_density(float(c), n=n, r_e=r_e)
                                         for c in cand])]
        pts.extend(keep.tolist())
    r = np.array(pts[:n_points])
    dirs = rng.normal(size=(n_points, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs[:, 2] *= flatten
    return dirs * r[:, None]


# ------------------------------------------------- Rig v6 Phase 2 part A
# HDR star corona, relativistic disc, lensing arch, truth-gated jets
# and dust torus, luminous galaxy point attributes. Pure helpers here;
# builders below stay lazy-bpy.

import re as _re

#: Pinned active black holes that may draw jets and a dust torus
#: (proposal Phase 2, decision D6). Dormant Gaia BH1-3 and quiet
#: Sgr A* are never in this set and never get cosmetic jets.
ACTIVE_JET_BLACK_HOLES = frozenset({"M87*", "TON 618"})

_JET_TOKEN_PATTERNS = (
    (_re.compile(r"(?<![A-Z0-9])M87\*?(?![0-9])"), "M87*"),
    (_re.compile(r"(?<![A-Z0-9])TON\s*618(?![0-9])"), "TON 618"),
)


def pinned_active_black_hole(identifier: str | None) -> str | None:
    """Canonical pinned-active name inside an identifier, else None.

    Accepts bare names ("M87*", "TON 618") and scene object names that
    embed them ("bh_ladder_M87*", "rung_TON 618"), so the scale-journey
    runner gets jets on exactly the pinned rungs with no wiring change.
    Lookalikes such as "M870" or "TON 6180" do not match.
    """
    if not identifier:
        return None
    text = str(identifier).upper()
    for pattern, canonical in _JET_TOKEN_PATTERNS:
        if pattern.search(text):
            return canonical
    return None


def black_hole_jet_allowed(identifier: str | None) -> bool:
    """True only for pinned active objects: M87* and TON 618."""
    return pinned_active_black_hole(identifier) is not None


def require_active_jet_black_hole(identifier: str | None, feature: str = "jets") -> str:
    """Return the canonical active name or raise for dormant objects."""
    canonical = pinned_active_black_hole(identifier)
    if canonical is None:
        raise ValueError(
            f"{feature} are truth-gated to pinned active black holes "
            f"{sorted(ACTIVE_JET_BLACK_HOLES)}; {identifier!r} is not one "
            "(dormant black holes and Sgr A* get no jets or dust torus)"
        )
    return canonical


def _materials():
    try:
        from blender_kit import materials
    except ImportError:  # standalone module load inside Blender
        import materials  # type: ignore[no-redef]
    return materials


def accretion_disc_mesh_data(
    rs_units: float = 1.0,
    segments: int = 256,
    radial_rings: int = 20,
    inner_rs: float = 3.0,
    outer_rs: float = 4.5,
    beta: float = 0.55,
    disc_strength: float = 1.0,
) -> dict:
    """Relativistic accretion disc mesh data, pure and headless.

    Log-spaced radial rings from the ISCO (3 r_s) to 4.5 r_s at 256
    azimuthal segments (Carbon Phase 2). Per-vertex colour follows the
    temperature ramp, strength follows T(r) falloff times delta^3
    Doppler beaming (approaching wing at azimuth pi/2, peak 4.2,
    receding floor 0.35) times spiral-shear turbulence, and alpha
    fades both edges. Returns verts, faces, colors, strengths, alphas.
    """
    if rs_units <= 0 or segments < 8 or radial_rings < 2:
        raise ValueError("rs_units > 0, segments >= 8, radial_rings >= 2 required")
    if not 0.0 < inner_rs < outer_rs:
        raise ValueError("require 0 < inner_rs < outer_rs")
    mat = _materials()
    verts: list[tuple[float, float, float]] = []
    colors: list[tuple[float, float, float, float]] = []
    strengths: list[float] = []
    alphas: list[float] = []
    for ring in range(int(radial_rings)):
        t = ring / (int(radial_rings) - 1)
        r_rs = inner_rs * (outer_rs / inner_rs) ** t
        r = r_rs * rs_units
        color = mat.accretion_disc_ramp_color(t)
        temp_falloff = (inner_rs / r_rs) ** 1.2
        edge_fade = min(1.0, t / 0.12, (1.0 - t) / 0.18 + 0.15)
        for seg in range(int(segments)):
            theta = 2.0 * math.pi * seg / int(segments)
            verts.append((r * math.cos(theta), r * math.sin(theta), 0.0))
            colors.append((color[0], color[1], color[2], 1.0))
            beaming = mat.doppler_disc_strength(theta - math.pi / 2.0, beta=beta)
            shear = mat.spiral_shear_factor(t, theta)
            strengths.append(
                float(disc_strength) * temp_falloff * beaming * shear
            )
            alphas.append(max(0.0, min(1.0, edge_fade)))
    faces = []
    for ring in range(int(radial_rings) - 1):
        base = ring * int(segments)
        nxt = (ring + 1) * int(segments)
        for seg in range(int(segments)):
            j = (seg + 1) % int(segments)
            faces.append((base + seg, base + j, nxt + j, nxt + seg))
    return {
        "verts": verts,
        "faces": faces,
        "colors": colors,
        "strengths": strengths,
        "alphas": alphas,
        "inner_radius": inner_rs * rs_units,
        "outer_radius": outer_rs * rs_units,
    }


def lensing_arch_points(
    rs_units: float = 1.0,
    side: float = 1.0,
    n_points: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Lensed far-side disc arch points and fades, disc-local coords.

    The arch spans the shadow (radius 2.598 r_s) from one disc side to
    the other, lifted out of the disc plane by ``side`` (+1 upper,
    -1 lower) so the tilted view reads as the classic photon arch
    over/under the shadow. Endpoints meet the disc at x = +/-1.12
    shadow radii; the apex clears the shadow edge. Returns (points
    (n, 3), fades (n,)) with fades from lensing_arch_fade.
    """
    if rs_units <= 0 or n_points < 3 or side == 0:
        raise ValueError("rs_units > 0, n_points >= 3, side != 0 required")
    mat = _materials()
    shadow_r = SHADOW_RS_FACTOR * rs_units
    t = np.linspace(0.0, 1.0, int(n_points))
    theta = math.pi * (1.0 - t)  # pi -> 0, left side to right side
    x = 1.12 * shadow_r * np.cos(theta)
    y = 0.18 * shadow_r * np.sin(theta)
    z = float(np.sign(side)) * shadow_r * (0.12 + 0.98 * np.sin(theta) ** 0.8)
    points = np.column_stack([x, y, z])
    fades = np.array([mat.lensing_arch_fade(float(v)) for v in t])
    return points, fades


def jet_filament_points(
    rs_units: float = 1.0,
    side: float = 1.0,
    length_rs: float = 7.0,
    n_points: int = 96,
    turns: float = 2.5,
    phase: float = 0.0,
) -> np.ndarray:
    """Helical magnetic filament along a bipolar jet, disc-local +Z axis.

    Starts just outside the shadow and winds outward with growing
    radius inside the jet cone, mirrored by ``side``.
    """
    if rs_units <= 0 or n_points < 2 or length_rs <= 0 or side == 0:
        raise ValueError("rs_units, length_rs > 0, n_points >= 2, side != 0 required")
    t = np.linspace(0.0, 1.0, int(n_points))
    z = float(np.sign(side)) * rs_units * (2.2 + (length_rs - 2.2) * t)
    helix_r = rs_units * (0.10 + 0.38 * t)
    angle = phase + float(np.sign(side)) * turns * 2.0 * math.pi * t
    return np.column_stack(
        [helix_r * np.cos(angle), helix_r * np.sin(angle), z]
    )


def dust_torus_points(
    n_points: int = 1400,
    rs_units: float = 1.0,
    seed: int = 618,
    major_rs: float = 5.6,
    minor_rs: float = 1.05,
) -> np.ndarray:
    """Seeded dusty torus point cloud around the disc, disc-local XY.

    Ring radius Gaussian about major_rs, flattened vertical spread.
    Only scattered for pinned active objects (see the jet guard).
    """
    if n_points < 1 or rs_units <= 0 or major_rs <= 0 or minor_rs <= 0:
        raise ValueError("positive sizes and n_points >= 1 required")
    rng = np.random.default_rng(int(seed))
    theta = rng.uniform(0.0, 2.0 * math.pi, int(n_points))
    ring_r = (major_rs + rng.normal(0.0, minor_rs * 0.55, int(n_points))) * rs_units
    z = rng.normal(0.0, minor_rs * 0.32, int(n_points)) * rs_units
    return np.column_stack(
        [ring_r * np.cos(theta), ring_r * np.sin(theta), z]
    )


def galaxy_point_attributes(
    points: np.ndarray,
    radius: float,
    core_rgb: tuple = (1.0, 0.84, 0.55),
    arm_rgb: tuple = (0.62, 0.76, 1.0),
    core_strength: float = 2.6,
    arm_strength: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point galaxy colours and HDR strengths by normalized radius.

    Gold luminous core blending to blue-white arms, strength falling
    from core_strength at the centre to arm_strength at the rim, so a
    spiral reads as a luminous system, not a uniform cream oval.
    Returns (colors (n, 4), strengths (n,)).
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or radius <= 0:
        raise ValueError("points must be (n, 3) and radius positive")
    r_norm = np.clip(np.linalg.norm(pts[:, :2], axis=1) / float(radius), 0.0, 1.0)
    core = np.asarray(core_rgb, dtype=float)
    arm = np.asarray(arm_rgb, dtype=float)
    mix = np.clip(r_norm / 0.55, 0.0, 1.0)[:, None]
    rgb = (1.0 - mix) * core + mix * arm
    colors = np.column_stack([rgb, np.ones(len(pts))])
    strengths = arm_strength + (core_strength - arm_strength) * (1.0 - r_norm) ** 1.8
    return colors, strengths

# ---------------------------------------------------------------- Blender side

def _bpy():
    import bpy  # noqa: PLC0415  (lazy: module must import without Blender)
    return bpy


def _emissive_material(name: str, rgb: tuple, strength: float = 1.0):
    bpy = _bpy()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = strength
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _attribute_emissive_material(name: str):
    """Emission driven by star_color / star_strength point attributes."""
    bpy = _bpy()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    attr_col = nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "star_color"
    attr_col.attribute_type = "GEOMETRY"
    attr_str = nodes.new("ShaderNodeAttribute")
    attr_str.attribute_name = "star_strength"
    attr_str.attribute_type = "GEOMETRY"
    mat.node_tree.links.new(attr_col.outputs["Color"], emit.inputs["Color"])
    mat.node_tree.links.new(attr_str.outputs["Fac"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _point_cloud_object(name: str, points: np.ndarray, material=None,
                        point_radius: float = 0.012,
                        colors: np.ndarray | None = None,
                        strengths: np.ndarray | None = None):
    bpy = _bpy()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], [])
    mesh.update()
    if colors is not None:
        attr = mesh.attributes.new("star_color", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set(
            "color", np.asarray(colors, dtype=np.float32).reshape(-1))
    if strengths is not None:
        attr = mesh.attributes.new("star_strength", "FLOAT", "POINT")
        attr.data.foreach_set(
            "value", np.asarray(strengths, dtype=np.float32).reshape(-1))
    if material is None and colors is not None and strengths is not None:
        material = _attribute_emissive_material(name + "_attr_mat")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)
    # Geometry Nodes: instance a small icosphere on every point.
    mod = obj.modifiers.new("PF_Points", "NODES")
    tree = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
    mod.node_group = tree
    tree.interface.new_socket("Geometry", in_out="INPUT",
                              socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT",
                              socket_type="NodeSocketGeometry")
    gin = tree.nodes.new("NodeGroupInput")
    gout = tree.nodes.new("NodeGroupOutput")
    ico = tree.nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = point_radius
    ico.inputs["Subdivisions"].default_value = 1
    inst = tree.nodes.new("GeometryNodeInstanceOnPoints")
    tree.links.new(gin.outputs[0], inst.inputs["Points"])
    tree.links.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    # Realize + Set Material, same pattern as galaxy_builder: without it
    # the instanced icospheres render black, mesh material notwithstanding.
    real = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(inst.outputs["Instances"], real.inputs["Geometry"])
    if material is not None:
        set_mat = tree.nodes.new("GeometryNodeSetMaterial")
        set_mat.inputs["Material"].default_value = material
        tree.links.new(real.outputs["Geometry"], set_mat.inputs["Geometry"])
        tree.links.new(set_mat.outputs["Geometry"], gout.inputs[0])
    else:
        tree.links.new(real.outputs["Geometry"], gout.inputs[0])
    return obj


def build_dwarf_spheroidal(name: str = "dwarf_spheroidal", radius: float = 1.0,
                           n_points: int = 900, seed: int = 5):
    """Sparse ancient golden star swarm, Segue 2 class."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_points, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    r = radius * rng.random(n_points) ** 0.45
    mat = _emissive_material(name + "_mat", (1.0, 0.82, 0.55), 0.7)
    return _point_cloud_object(name, dirs * r[:, None], mat, 0.005 * radius)


def build_irregular_magellanic(name: str = "irregular_magellanic",
                               radius: float = 1.0, n_points: int = 2600,
                               seed: int = 9):
    """Asymmetric bar plus star-forming knots, LMC and SMC class."""
    rng = np.random.default_rng(seed)
    bar = np.column_stack([
        rng.normal(0.0, 0.42 * radius, n_points // 2),
        rng.normal(0.0, 0.13 * radius, n_points // 2),
        rng.normal(0.0, 0.05 * radius, n_points // 2),
    ])
    knots = []
    for cx, cy in ((0.45, 0.3), (-0.3, 0.42), (0.1, -0.5)):
        k = n_points // 6
        knots.append(np.column_stack([
            rng.normal(cx * radius, 0.14 * radius, k),
            rng.normal(cy * radius, 0.14 * radius, k),
            rng.normal(0.0, 0.04 * radius, k),
        ]))
    pts = np.vstack([bar] + knots)
    mat = _emissive_material(name + "_mat", (0.75, 0.85, 1.0), 0.6)
    return _point_cloud_object(name, pts, mat, 0.006 * radius)


def build_barred_spiral(name: str = "barred_spiral", radius: float = 1.0,
                        n_points: int = 6000, seed: int = 7):
    """Barred spiral disc, Milky Way and M31 class."""
    pts = spiral_points(n_points, radius, arms=2, seed=seed)
    colors, strengths = galaxy_point_attributes(pts, radius)
    return _point_cloud_object(name, pts, None, 0.005 * radius,
                               colors=colors, strengths=strengths)


def build_giant_elliptical_cd(name: str = "giant_elliptical_cd",
                              radius: float = 1.0, n_points: int = 7000,
                              seed: int = 11):
    """Sersic n=4 golden ellipsoid plus diffuse halo shell, IC 1101 class."""
    pts = sersic_points(n_points, radius, n=4.0, seed=seed)
    colors, strengths = galaxy_point_attributes(
        pts, radius, arm_rgb=(1.0, 0.78, 0.45),
        core_strength=2.2, arm_strength=0.55)
    obj = _point_cloud_object(name, pts, None, 0.005 * radius,
                              colors=colors, strengths=strengths)
    bpy = _bpy()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=48, ring_count=24)
    halo = bpy.context.active_object
    halo.name = name + "_halo"
    halo.scale = (1.0, 1.0, 0.72)
    halo_mat = _emissive_material(name + "_halo_mat", (0.55, 0.38, 0.18), 0.05)
    halo_mat.blend_method = "BLEND"
    for node in halo_mat.node_tree.nodes:
        if node.type == "EMISSION":
            node.inputs["Color"].default_value = (0.55, 0.38, 0.18, 0.12)
    halo.data.materials.append(halo_mat)
    return obj


_GALAXY_BUILDERS = {
    "dwarf_spheroidal": build_dwarf_spheroidal,
    "irregular_magellanic": build_irregular_magellanic,
    "barred_spiral": build_barred_spiral,
    "giant_elliptical_cd": build_giant_elliptical_cd,
}


def build_galaxy(morphology: str, name: str | None = None, radius: float = 1.0,
                 **kwargs):
    """Dispatch on the pinned morphology string."""
    builder = _GALAXY_BUILDERS.get(morphology)
    if builder is None:
        raise ValueError(f"unknown galaxy morphology {morphology!r}")
    return builder(name=name or morphology, radius=radius, **kwargs)


def build_star_material(teff_k: float, name: str = "star", strength: float = 6.5,
                        granulation_contrast: float = 0.18,
                        granulation_scale: float = 7.0):
    """HDR emissive star material: granulation plus limb darkening.

    Rig v6 Phase 1 defect fix stands: no greyscale ramp into Emission
    Strength. LayerWeight.Facing is 1 - |N.V| (0 at disc centre, 1 at
    the limb), so the limb term is S * (1 - 0.66 * Facing) via
    MULTIPLY_ADD: full HDR strength (5.5..8.5 band, default 6.5) at
    centre, limb-darkened to 0.34 * S at the edge. Phase 2 adds 3D
    noise granulation at +/- granulation_contrast and a cooler Planck
    limb tint, matching materials.make_star_surface_material.
    """
    bpy = _bpy()
    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    core_tint = blackbody_rgb(teff_k)
    limb_tint = blackbody_rgb(float(teff_k) * 0.82)
    tint_mix = nodes.new("ShaderNodeMix")
    tint_mix.data_type = "RGBA"
    tint_mix.inputs[6].default_value = (*core_tint, 1.0)
    tint_mix.inputs[7].default_value = (*limb_tint, 1.0)
    mat.node_tree.links.new(tint_mix.outputs[2], emit.inputs["Color"])
    layer = nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    tint_fac = nodes.new("ShaderNodeMath")
    tint_fac.operation = "MULTIPLY"
    tint_fac.use_clamp = True
    tint_fac.inputs[1].default_value = 0.85
    mat.node_tree.links.new(layer.outputs["Facing"], tint_fac.inputs[0])
    mat.node_tree.links.new(tint_fac.outputs["Value"], tint_mix.inputs["Factor"])
    limb = nodes.new("ShaderNodeMath")
    limb.operation = "MULTIPLY_ADD"
    limb.use_clamp = True
    limb.inputs[1].default_value = -0.66 * float(strength)
    limb.inputs[2].default_value = float(strength)
    mat.node_tree.links.new(layer.outputs["Facing"], limb.inputs[0])
    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(granulation_scale)
    noise.inputs["Detail"].default_value = 5.0
    mat.node_tree.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    contrast = min(max(float(granulation_contrast), 0.0), 0.9)
    gran = nodes.new("ShaderNodeMath")
    gran.operation = "MULTIPLY_ADD"
    gran.inputs[1].default_value = 2.0 * contrast
    gran.inputs[2].default_value = 1.0 - contrast
    mat.node_tree.links.new(noise.outputs["Fac"], gran.inputs[0])
    final = nodes.new("ShaderNodeMath")
    final.operation = "MULTIPLY"
    mat.node_tree.links.new(limb.outputs["Value"], final.inputs[0])
    mat.node_tree.links.new(gran.outputs["Value"], final.inputs[1])
    mat.node_tree.links.new(final.outputs["Value"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_star(teff_k: float, name: str = "star", radius: float = 1.0,
               include_corona: bool = True, corona_strength: float = 1.6):
    """Smooth HDR granulated star plus a 1.45x R corona shell child.

    The corona (materials.make_corona_shell_material) is transparent
    face-on and luminous at the limb; it is parented to the star and
    named ``<name>_corona`` so prefix visibility passes include it.
    """
    bpy = _bpy()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=96, ring_count=48)
    obj = bpy.context.active_object
    obj.name = name
    # Smooth shading: flat facets made the ladder Sun a golf ball.
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(build_star_material(teff_k, name))
    if include_corona:
        mat_mod = _materials()
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=radius * mat_mod.CORONA_RADIUS_FACTOR,
            segments=64, ring_count=32)
        corona = bpy.context.active_object
        corona.name = name + "_corona"
        for poly in corona.data.polygons:
            poly.use_smooth = True
        corona.data.materials.append(
            mat_mod.make_corona_shell_material(
                name + "_corona_mat", teff_k=teff_k,
                strength=corona_strength))
        corona.parent = obj
    return obj


def _curve_object(name: str, points: np.ndarray, bevel_depth: float, material,
                  fades: np.ndarray | None = None):
    """Bevelled poly curve; optional per-point arch_fade via bevel taper."""
    bpy = _bpy()
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = float(bevel_depth)
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for i, (point, co) in enumerate(zip(spline.points, points)):
        point.co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
        if fades is not None:
            # Radius scales the bevel: arch thins where it meets the disc.
            point.radius = 0.25 + 0.75 * float(fades[i])
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        curve.materials.append(material)
    return obj


def build_black_hole(name: str = "black_hole", rs_units: float = 1.0,
                     beta: float = 0.55, tilt_deg: float = 72.0,
                     disc_strength: float = 1.1,
                     object_id: str | None = None,
                     include_jets: bool | None = None,
                     include_dust_torus: bool | None = None,
                     jet_length_rs: float = 7.0):
    """Relativistic black hole: shadow, photon ring, beamed disc, arch.

    Shadow radius is 2.598 r_s. The accretion disc (256 segments,
    ISCO to 4.5 r_s) carries the temperature ramp, delta^3 Doppler
    beaming (approaching 4.2, receding 0.35, scaled by disc_strength)
    and spiral shear as vertex attributes; upper and lower lensing
    arches draw the lensed far side over/under the shadow.

    Jets and dust torus are truth-gated: they build only for pinned
    active objects (M87*, TON 618, matched in ``object_id`` or
    ``name``). ``include_jets=None`` means auto (active only);
    explicitly requesting jets or a torus for a dormant object or
    Sgr A* raises ValueError. Returns a dict of objects; jet/torus
    keys appear only when built.
    """
    bpy = _bpy()
    mat_mod = _materials()
    identifier = object_id if object_id is not None else name
    active = black_hole_jet_allowed(identifier)
    if include_jets is None:
        include_jets = active
    elif include_jets:
        require_active_jet_black_hole(identifier, feature="relativistic jets")
    if include_dust_torus is None:
        include_dust_torus = active
    elif include_dust_torus:
        require_active_jet_black_hole(identifier, feature="dust torus")

    shadow_r = SHADOW_RS_FACTOR * rs_units
    tilt = math.radians(tilt_deg)

    bpy.ops.mesh.primitive_circle_add(radius=shadow_r, vertices=128,
                                      fill_type="NGON")
    shadow = bpy.context.active_object
    shadow.name = name + "_shadow"
    shadow.rotation_euler = (tilt, 0.0, 0.0)
    shadow.data.materials.append(
        _emissive_material(name + "_shadow_mat", (0.0, 0.0, 0.0), 0.0))

    bpy.ops.mesh.primitive_torus_add(major_radius=shadow_r,
                                     minor_radius=0.055 * rs_units,
                                     major_segments=256, minor_segments=12)
    ring = bpy.context.active_object
    ring.name = name + "_photon_ring"
    ring.rotation_euler = (tilt, 0.0, 0.0)
    for poly in ring.data.polygons:
        poly.use_smooth = True
    layer = ring.data.color_attributes.new(name="doppler", type="FLOAT_COLOR",
                                           domain="POINT")
    peak = doppler_brightness(0.0, beta)
    for i, vert in enumerate(ring.data.vertices):
        angle = math.atan2(vert.co.y, vert.co.x)
        # Approaching side at angle pi/2 in local disc coords.
        b = doppler_brightness(angle - math.pi / 2.0, beta) / peak
        layer.data[i].color = (b, b, b, 1.0)
    mat = bpy.data.materials.new(name + "_ring_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.78, 0.48, 1.0)
    emit.inputs["Strength"].default_value = 6.0 * max(float(disc_strength), 0.08)
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "doppler"
    mat.node_tree.links.new(vcol.outputs["Color"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    ring.data.materials.append(mat)

    # Annulus, not a solid disc: inner edge at the ISCO (3 r_s) so the
    # disc never covers the shadow. Temperature ramp, Doppler beaming
    # and shear ride in vertex attributes (accretion_disc_mesh_data).
    disc_data = accretion_disc_mesh_data(
        rs_units=rs_units, beta=beta, disc_strength=float(disc_strength))
    disc_mesh = bpy.data.meshes.new(name + "_accretion_disc")
    disc_mesh.from_pydata(disc_data["verts"], [], disc_data["faces"])
    disc_mesh.update()
    for attr_name, attr_type, values in (
        ("disc_color", "FLOAT_COLOR", disc_data["colors"]),
        ("disc_strength", "FLOAT", disc_data["strengths"]),
        ("disc_alpha", "FLOAT", disc_data["alphas"]),
    ):
        attr = disc_mesh.attributes.new(attr_name, attr_type, "POINT")
        key = "color" if attr_type == "FLOAT_COLOR" else "value"
        attr.data.foreach_set(
            key, np.asarray(values, dtype=np.float32).reshape(-1))
    disc = bpy.data.objects.new(name + "_accretion_disc", disc_mesh)
    bpy.context.collection.objects.link(disc)
    disc.rotation_euler = (tilt, 0.0, 0.0)
    disc.data.materials.append(
        mat_mod.make_accretion_disc_material(name + "_disc_mat"))

    objects: dict = {"shadow": shadow, "photon_ring": ring,
                     "accretion_disc": disc}

    # Lensing arches: lensed far side over and under the shadow.
    arch_mat = mat_mod.make_lensing_arch_material(
        name + "_arch_mat",
        strength=3.2 * max(float(disc_strength), 0.08),
        arch_half_span=1.12 * shadow_r)
    for label, side in (("upper", 1.0), ("lower", -1.0)):
        points, fades = lensing_arch_points(rs_units, side=side)
        arch = _curve_object(
            f"{name}_lensing_arch_{label}", points,
            bevel_depth=0.045 * rs_units, material=arch_mat, fades=fades)
        arch.rotation_euler = (tilt, 0.0, 0.0)
        objects[f"lensing_arch_{label}"] = arch

    if include_jets:
        jet_mat = mat_mod.make_relativistic_jet_material(name + "_jet_mat")
        filament_mat = _emissive_material(
            name + "_jet_filament_mat", (0.65, 0.82, 1.0), 2.4)
        jets = []
        for label, side in (("north", 1.0), ("south", -1.0)):
            length = float(jet_length_rs) * rs_units
            bpy.ops.mesh.primitive_cone_add(
                vertices=48,
                radius1=0.16 * rs_units,
                radius2=0.62 * rs_units,
                depth=length)
            cone = bpy.context.active_object
            cone.name = f"{name}_jet_{label}"
            for poly in cone.data.polygons:
                poly.use_smooth = True
            # Cone axis is local +Z; place its centre along the tilted
            # disc axis, flipped for the counter-jet.
            offset = side * (length * 0.5 + 1.6 * rs_units)
            cone.location = (0.0, -math.sin(tilt) * offset,
                             math.cos(tilt) * offset)
            cone.rotation_euler = (tilt if side > 0 else tilt + math.pi,
                                   0.0, 0.0)
            cone.data.materials.append(jet_mat)
            jets.append(cone)
            for k, phase in enumerate((0.0, 2.1, 4.2)):
                filament = _curve_object(
                    f"{name}_jet_{label}_filament{k}",
                    jet_filament_points(rs_units, side=side,
                                        length_rs=float(jet_length_rs),
                                        phase=phase),
                    bevel_depth=0.022 * rs_units, material=filament_mat)
                filament.rotation_euler = (tilt, 0.0, 0.0)
                jets.append(filament)
        objects["jets"] = jets

    if include_dust_torus:
        torus_mat = mat_mod.make_dust_torus_material(name + "_torus_mat")
        bpy.ops.mesh.primitive_torus_add(
            major_radius=5.6 * rs_units, minor_radius=1.05 * rs_units,
            major_segments=128, minor_segments=24)
        torus = bpy.context.active_object
        torus.name = name + "_dust_torus"
        torus.scale = (1.0, 1.0, 0.55)
        torus.rotation_euler = (tilt, 0.0, 0.0)
        for poly in torus.data.polygons:
            poly.use_smooth = True
        torus.data.materials.append(torus_mat)
        dust = _point_cloud_object(
            name + "_dust_points", dust_torus_points(rs_units=rs_units),
            _emissive_material(name + "_dust_mat", (0.55, 0.36, 0.18), 0.5),
            point_radius=0.045 * rs_units)
        dust.rotation_euler = (tilt, 0.0, 0.0)
        objects["dust_torus"] = torus
        objects["dust_points"] = dust

    return objects


# ------------------------------------------------- Rig v6 Phase 3 part B
# Solid Europa cutaway shells, aurora curtains, glowing dipole loops,
# solar-wind streaks and eclipse umbra spots. Pure mesh/curve data
# first (headless-testable); builders below stay lazy-bpy.


def cutaway_shell_mesh_data(
    r_inner: float,
    r_outer: float,
    wedge_deg: float = 105.0,
    n_lat: int = 36,
    n_lon: int = 72,
    n_radial: int = 6,
) -> dict:
    """Watertight solid annular sector: one cutaway layer.

    The wedge (centred on +x) is removed, leaving outer and inner
    spherical surfaces joined by two planar semicircular-annulus
    cross-section walls at lon = +/-wedge/2. This replaces the old
    face-deletion cutaway, whose open shells flattened to 2D circles
    from oblique angles: here every layer is a closed solid with real
    walls, so an oblique orbit always shows a planar wall turned
    toward the camera (sim_core.interior.cutaway_wall_visibility).

    Vertices are duplicated between surfaces (coincident, not shared)
    so walls shade flat against the smooth sphere and carry their own
    UVs; the solid is watertight by coordinates, which the tests check
    by pairing every edge. ``face_material`` is 0 outer, 1 inner,
    2 wall; ``face_smooth`` is True only on the spherical surfaces.
    r_inner = 0 gives the solid core sector (half-disc walls, no inner
    surface).
    """
    if r_inner < 0 or r_outer <= r_inner:
        raise ValueError("require 0 <= r_inner < r_outer")
    if not 0.0 < wedge_deg < 360.0:
        raise ValueError("wedge_deg must be in (0, 360)")
    if n_lat < 4 or n_lon < 8 or n_radial < 1:
        raise ValueError("n_lat >= 4, n_lon >= 8, n_radial >= 1 required")
    half = math.radians(float(wedge_deg)) / 2.0
    lons = np.linspace(half, 2.0 * math.pi - half, int(n_lon) + 1)
    # Interior latitude rings; poles are single vertices per surface.
    lats = np.linspace(-math.pi / 2, math.pi / 2, int(n_lat) + 1)[1:-1]

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, ...]] = []
    face_material: list[int] = []
    face_smooth: list[bool] = []

    def add_vert(p, uv) -> int:
        verts.append((float(p[0]), float(p[1]), float(p[2])))
        uvs.append((float(uv[0]), float(uv[1])))
        return len(verts) - 1

    def sphere_surface(radius: float, material: int, flip: bool) -> None:
        south = add_vert((0.0, 0.0, -radius), (0.5, 0.0))
        rings = []
        for lat in lats:
            ring = []
            for lon in lons:
                ring.append(add_vert(
                    (radius * math.cos(lat) * math.cos(lon),
                     radius * math.cos(lat) * math.sin(lon),
                     radius * math.sin(lat)),
                    (lon / (2.0 * math.pi), (lat + math.pi / 2) / math.pi)))
            rings.append(ring)
        north = add_vert((0.0, 0.0, radius), (0.5, 1.0))

        def emit(face) -> None:
            faces.append(tuple(reversed(face)) if flip else tuple(face))
            face_material.append(material)
            face_smooth.append(True)

        for j in range(len(lons) - 1):
            emit((south, rings[0][j + 1], rings[0][j]))
        for i in range(len(rings) - 1):
            for j in range(len(lons) - 1):
                emit((rings[i][j], rings[i][j + 1],
                      rings[i + 1][j + 1], rings[i + 1][j]))
        for j in range(len(lons) - 1):
            emit((north, rings[-1][j], rings[-1][j + 1]))

    sphere_surface(float(r_outer), 0, flip=False)
    if r_inner > 0:
        sphere_surface(float(r_inner), 1, flip=True)

    # Planar walls. Alpha sweeps the meridian semicircle south to
    # north; radial rows run r_inner..r_outer. The start wall
    # (lon +half) faces into the wedge with reversed winding, the end
    # wall (lon -half) with forward winding.
    alphas = np.linspace(-math.pi / 2, math.pi / 2, int(n_lat) + 1)
    radii = np.linspace(float(r_inner), float(r_outer), int(n_radial) + 1)
    for lon, flip in ((half, True), (2.0 * math.pi - half, False)):
        u = np.array([math.cos(lon), math.sin(lon), 0.0])
        grid = []
        for k, radius in enumerate(radii):
            row = []
            for alpha in alphas:
                direction = math.cos(alpha) * u + np.array(
                    [0.0, 0.0, math.sin(alpha)])
                row.append(add_vert(
                    radius * direction,
                    (k / int(n_radial), (alpha + math.pi / 2) / math.pi)))
            grid.append(row)
        for k in range(len(radii) - 1):
            for i in range(len(alphas) - 1):
                face = (grid[k][i], grid[k][i + 1],
                        grid[k + 1][i + 1], grid[k + 1][i])
                faces.append(tuple(reversed(face)) if flip else face)
                face_material.append(2)
                face_smooth.append(False)

    return {
        "verts": np.array(verts, dtype=np.float64),
        "faces": faces,
        "face_material": np.array(face_material, dtype=np.int64),
        "face_smooth": np.array(face_smooth, dtype=bool),
        "uvs": np.array(uvs, dtype=np.float64),
    }


def cutaway_rim_points(
    radius: float,
    wedge_deg: float = 105.0,
    side: str = "start",
    n: int = 65,
) -> np.ndarray:
    """Meridian arc along one cut wall's outer edge (the bevel rim).

    Drawn as a bevelled curve it gives the cross-section wall a crisp
    lit edge where wall meets outer surface, south pole to north pole
    at lon = +half (start) or -half (end).
    """
    if radius <= 0 or not 0.0 < wedge_deg < 360.0:
        raise ValueError("radius > 0 and wedge_deg in (0, 360) required")
    if side not in ("start", "end"):
        raise ValueError("side must be 'start' or 'end'")
    half = math.radians(float(wedge_deg)) / 2.0
    lon = half if side == "start" else -half
    lat = np.linspace(-math.pi / 2, math.pi / 2, int(n))
    return np.column_stack([
        radius * np.cos(lat) * math.cos(lon),
        radius * np.cos(lat) * math.sin(lon),
        radius * np.sin(lat),
    ])


def aurora_curtain_mesh_data(
    latitude_deg: float,
    hemisphere: str = "north",
    radius: float = 1.0,
    height: float = 0.16,
    n: int = 160,
    ray_count: int = 36,
    seed_phase: float = 0.0,
) -> dict:
    """Aurora curtain ribbon standing on one auroral oval.

    Bottom ring sits on the oval at ``radius`` (scene units, Earth
    radius = radius / 1.02 by the caller's convention), top ring rises
    ``height`` radially and shifts 2 deg poleward, the way curtains
    lean. Per-vertex ``aurora_height`` (0 base, 1 top) and
    ``aurora_alpha`` (bright base fading up, striped by ray) drive
    materials.make_aurora_curtain_material. Geometry comes from
    sim_core.magnetosphere.auroral_oval_points so the curtain, the
    dipole footpoints and the latitude model cannot drift apart.
    """
    if radius <= 0 or height <= 0 or n < 16:
        raise ValueError("radius/height > 0 and n >= 16 required")
    try:
        from sim_core.magnetosphere import auroral_oval_points
    except ImportError:  # standalone module load inside Blender
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "sim_core" / "magnetosphere.py"
        spec = importlib.util.spec_from_file_location("magnetosphere_core", path)
        assert spec is not None and spec.loader is not None
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        auroral_oval_points = core.auroral_oval_points

    # Oval helper works in Earth radii at radius_re; scale to scene.
    bottom = auroral_oval_points(latitude_deg, hemisphere,
                                 radius_re=1.0, n=int(n)) * float(radius)
    top_lat = min(abs(float(latitude_deg)) + 2.0, 89.0)
    top = auroral_oval_points(top_lat, hemisphere, radius_re=1.0,
                              n=int(n)) * (float(radius) + float(height))
    verts = np.vstack([bottom, top])
    m = int(n) + 1
    faces = [(j, j + 1, m + j + 1, m + j) for j in range(int(n))]
    azimuth = np.linspace(0.0, 2.0 * math.pi, m)
    rays = 0.55 + 0.45 * np.sin(ray_count * azimuth + seed_phase) ** 2
    alpha = np.concatenate([rays, rays * 0.12])
    height_frac = np.concatenate([np.zeros(m), np.ones(m)])
    return {
        "verts": verts,
        "faces": faces,
        "aurora_alpha": alpha,
        "aurora_height": height_frac,
    }


def umbra_spot_mesh_data(
    direction,
    earth_radius: float,
    spot_radius: float,
    lift: float = 1.004,
    n_ring: int = 48,
    n_radial: int = 4,
    edge_softness: float = 0.18,
) -> dict:
    """Dark eclipse spot as a spherical cap on the textured Earth.

    Vertices lie on the sphere of radius earth_radius * lift around
    the unit ``direction`` (sub-lunar point), out to the angular
    radius asin(spot_radius / earth_radius). ``umbra_alpha`` is 1
    through the middle and falls to 0 across the outer
    ``edge_softness`` fraction, so the umbra reads hard-edged and a
    wider penumbra cap (larger spot, softness 1) reads as a halo.
    Coordinates are relative to the Earth centre.
    """
    if earth_radius <= 0 or spot_radius <= 0 or spot_radius >= earth_radius:
        raise ValueError("require 0 < spot_radius < earth_radius")
    if not 0.0 < edge_softness <= 1.0:
        raise ValueError("edge_softness must be in (0, 1]")
    d = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(d)
    if norm <= 0:
        raise ValueError("direction must be non-zero")
    d = d / norm
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 \
        else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(helper, d)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(d, t1)
    max_angle = math.asin(float(spot_radius) / float(earth_radius))
    verts = [d * earth_radius * lift]
    alphas = [1.0]
    rings = []
    for k in range(1, int(n_radial) + 1):
        frac = k / int(n_radial)
        angle = max_angle * frac
        ring = []
        for j in range(int(n_ring)):
            az = 2.0 * math.pi * j / int(n_ring)
            dir_k = (math.cos(angle) * d
                     + math.sin(angle) * (math.cos(az) * t1
                                          + math.sin(az) * t2))
            ring.append(len(verts))
            verts.append(dir_k * earth_radius * lift)
            edge = 1.0 - edge_softness
            alphas.append(1.0 if frac <= edge else
                          max(0.0, (1.0 - frac) / edge_softness))
        rings.append(ring)
    faces = []
    for j in range(int(n_ring)):
        faces.append((0, rings[0][j], rings[0][(j + 1) % int(n_ring)]))
    for k in range(len(rings) - 1):
        for j in range(int(n_ring)):
            j1 = (j + 1) % int(n_ring)
            faces.append((rings[k][j], rings[k + 1][j],
                          rings[k + 1][j1], rings[k][j1]))
    return {
        "verts": np.array(verts, dtype=np.float64),
        "faces": faces,
        "umbra_alpha": np.array(alphas, dtype=np.float64),
        "angular_radius_deg": math.degrees(max_angle),
    }


def _mesh_object(name: str, data: dict, material=None,
                 attributes: tuple = ()):
    """Mesh object from pure mesh data plus float vertex attributes."""
    bpy = _bpy()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in data["verts"]], [], data["faces"])
    mesh.update()
    for attr_name in attributes:
        attr = mesh.attributes.new(attr_name, "FLOAT", "POINT")
        attr.data.foreach_set(
            "value", np.asarray(data[attr_name], dtype=np.float32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)
    return obj


def build_aurora_curtains(
    latitude_deg: float,
    radius: float,
    height: float,
    material,
    name: str = "aurora",
) -> list:
    """North and south aurora curtains at the oval latitude."""
    objects = []
    for hemisphere, phase in (("north", 0.0), ("south", 1.7)):
        data = aurora_curtain_mesh_data(
            latitude_deg, hemisphere, radius=radius, height=height,
            seed_phase=phase)
        objects.append(_mesh_object(
            f"{name}_{hemisphere}", data, material,
            attributes=("aurora_alpha", "aurora_height")))
    return objects


def build_dipole_loops(
    scale: float,
    materials_by_l: dict,
    name: str = "dipole",
    l_shells: tuple = (2.0, 3.5, 5.0, 6.6, 8.5),
    azimuths_deg: tuple = (0.0, 45.0, 90.0, 135.0,
                           180.0, 225.0, 270.0, 315.0),
    bevel_depth: float | None = None,
) -> list:
    """Glowing bevelled dipole loops in eight meridian planes.

    Outer shells (L > 5) draw in four meridians so the cage stays
    readable; inner shells draw in all eight. ``materials_by_l`` maps
    L shell to its emission material (inner loops brighter, see
    materials.dipole_glow_strength). Points come from
    sim_core.magnetosphere.dipole_loop_points, tilted as one dipole.
    """
    try:
        from sim_core.magnetosphere import dipole_loop_points
    except ImportError:  # standalone module load inside Blender
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "sim_core" / "magnetosphere.py"
        spec = importlib.util.spec_from_file_location("magnetosphere_core", path)
        assert spec is not None and spec.loader is not None
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        dipole_loop_points = core.dipole_loop_points

    bevel = float(bevel_depth) if bevel_depth is not None \
        else 0.016 * float(scale)
    objects = []
    for l_shell in l_shells:
        azimuths = azimuths_deg if l_shell <= 5.0 else azimuths_deg[::2]
        for azimuth in azimuths:
            points = dipole_loop_points(l_shell, azimuth) * float(scale)
            objects.append(_curve_object(
                f"{name}_L{l_shell}_az{int(azimuth)}", points,
                bevel_depth=bevel,
                material=materials_by_l[float(l_shell)]))
    return objects


def build_solar_wind_streaks(
    streaks: np.ndarray,
    material,
    name: str = "solar_wind",
    bevel_depth: float = 0.012,
) -> list:
    """Bevelled curve per solar-wind streak, tapering downwind.

    ``streaks`` is the (n, points, 3) array from
    sim_core.magnetosphere.solar_wind_streaks, already scaled to
    scene units by the caller. Point radius fades along the flow so
    streaks read as moving wind, not wires.
    """
    objects = []
    for i, line in enumerate(np.asarray(streaks, dtype=float)):
        fades = np.linspace(1.0, 0.15, len(line))
        objects.append(_curve_object(
            f"{name}_{i}", line, bevel_depth=float(bevel_depth),
            material=material, fades=fades))
    return objects
