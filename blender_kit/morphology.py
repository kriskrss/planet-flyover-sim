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
from typing import Any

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



def _galaxy_glow_shell(name: str, radius: float, rgb: tuple,
                       strength: float = 0.14, fac: float = 0.22,
                       flatten: float = 0.72):
    """Diffuse unresolved-starlight shell for a ladder galaxy.

    Point clouds alone measured 2.1%/1.6% occupancy on the Mac
    galaxy ladder: a real galaxy disc is mostly unresolved
    starlight between the bright points. The shell is a
    transparent-mixed emission ellipsoid at the drawn radius, so
    the disc footprint reads at phone size while points stay
    visible through it. Same construction as the IC 1101 halo.
    """
    bpy = _bpy()
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=radius, segments=48, ring_count=24)
    halo = bpy.context.active_object
    halo.name = name + "_halo"
    halo.scale = (1.0, 1.0, flatten)
    halo_mat = bpy.data.materials.new(name + "_halo_mat")
    halo_mat.use_nodes = True
    if hasattr(halo_mat, "surface_render_method"):
        halo_mat.surface_render_method = "BLENDED"
    elif hasattr(halo_mat, "blend_method"):
        halo_mat.blend_method = "BLEND"
    nodes = halo_mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = float(strength)
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = float(fac)
    halo_mat.node_tree.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    halo_mat.node_tree.links.new(emit.outputs["Emission"], mix.inputs[2])
    halo_mat.node_tree.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    halo.data.materials.append(halo_mat)
    return halo


def build_dwarf_spheroidal(name: str = "dwarf_spheroidal", radius: float = 1.0,
                           n_points: int = 2600, seed: int = 5):
    """Sparse ancient golden star swarm, Segue 2 class."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_points, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    r = radius * rng.random(n_points) ** 0.45
    mat = _emissive_material(name + "_mat", (1.0, 0.82, 0.55), 0.85)
    obj = _point_cloud_object(name, dirs * r[:, None], mat, 0.010 * radius)
    _galaxy_glow_shell(name, radius, (0.62, 0.48, 0.28))
    return obj


def build_irregular_magellanic(name: str = "irregular_magellanic",
                               radius: float = 1.0, n_points: int = 4600,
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
    mat = _emissive_material(name + "_mat", (0.75, 0.85, 1.0), 0.8)
    obj = _point_cloud_object(name, pts, mat, 0.010 * radius)
    _galaxy_glow_shell(name, radius, (0.42, 0.52, 0.72), flatten=0.45)
    return obj


def build_barred_spiral(name: str = "barred_spiral", radius: float = 1.0,
                        n_points: int = 9000, seed: int = 7):
    """Barred spiral disc, Milky Way and M31 class."""
    pts = spiral_points(n_points, radius, arms=2, seed=seed)
    colors, strengths = galaxy_point_attributes(
        pts, radius, core_strength=1.8, arm_strength=0.55)
    obj = _point_cloud_object(name, pts, None, 0.010 * radius,
                              colors=colors, strengths=strengths)
    _galaxy_glow_shell(name, radius, (0.45, 0.52, 0.72),
                       strength=0.12, fac=0.20, flatten=0.28)
    return obj


def build_giant_elliptical_cd(name: str = "giant_elliptical_cd",
                              radius: float = 1.0, n_points: int = 10000,
                              seed: int = 11):
    """Sersic n=4 golden ellipsoid plus diffuse halo shell, IC 1101 class."""
    pts = sersic_points(n_points, radius, n=4.0, seed=seed)
    colors, strengths = galaxy_point_attributes(
        pts, radius, arm_rgb=(1.0, 0.78, 0.45),
        core_strength=2.2, arm_strength=0.55)
    obj = _point_cloud_object(name, pts, None, 0.010 * radius,
                              colors=colors, strengths=strengths)
    _galaxy_glow_shell(name, radius, (0.55, 0.38, 0.18),
                       strength=0.10, fac=0.18, flatten=0.72)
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


def build_star_material(teff_k: float, name: str = "star",
                        strength: float | None = None,
                        granulation_contrast: float = 0.25,
                        granulation_scale: float = 7.0):
    """Emissive star material: granulation plus limb darkening.

    Rig v6 Phase 1 defect fix stands: no greyscale ramp into Emission
    Strength. LayerWeight.Facing is 1 - |N.V| (0 at disc centre, 1 at
    the limb), so the limb term is S * (1 - 0.66 * Facing) via
    MULTIPLY_ADD: full strength at centre, limb-darkened to
    0.34 * S at the edge. S defaults to
    materials.star_hdr_strength(teff_k), the 0.85..1.45 display
    exposure band; the old flat 6.5 default clipped ladder discs to
    white under AgX plus bloom (92.0% whiteout on the star-types-
    ladder Mac gate) and hid limb darkening, granulation and tint.
    3D noise granulation at +/- granulation_contrast and a cooler
    Planck limb tint match materials.make_star_surface_material.
    """
    bpy = _bpy()
    if strength is None:
        strength = _materials().star_hdr_strength(teff_k)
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
    # Limb term spans [0.34*S, S] and S can exceed 1: clamping to
    # [0, 1] would flatten the centre, killing limb darkening.
    limb.use_clamp = False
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
               include_corona: bool = True, corona_strength: float = 0.25,
               strength: float | None = None):
    """Smooth granulated star plus a 1.45x R corona shell child.

    Surface strength defaults to the display exposure band in
    materials.star_hdr_strength; granulation scale follows the
    drawn radius so cells stay near 0.07 R at any rung size. The
    corona (materials.make_corona_shell_material) is transparent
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
    granulation_scale = (
        _materials().STAR_GRANULATION_SCALE_PER_RADIUS
        / max(float(radius), 1e-6))
    obj.data.materials.append(build_star_material(
        teff_k, name, strength=strength,
        granulation_scale=granulation_scale))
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
                     jet_length_rs: float = 7.0,
                     disc_strands: str | None = None,
                     lensing_halo: bool = False,
                     geodesic_orders: tuple = (),
                     spin_a_star: float = 0.0,
                     strand_phase_time: float = 0.0,
                     subring_orders_declared: int | None = None):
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

    Rig v6 Phase 6 (P6.3), all opt-in so existing films render
    unchanged: disc_strands="mri_filaments" swaps the flat annulus
    for five Kerr-advected MRI strand shells inside the ISCO of
    spin_a_star; lensing_halo adds the Einstein counter-image
    annulus to 6.5 r_s; geodesic_orders draws bent photon rays
    and subring hairlines for the named winding orders.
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

    # 3D shadow sphere, not a coplanar disc: MRI strands inside
    # 2.598 r_s are occluded behind it and only the near-side disc
    # crosses in front, instead of glowing across a flat circle
    # in the same plane (strand shell 2 Z-fought that disc).
    bpy.ops.mesh.primitive_uv_sphere_add(radius=shadow_r, segments=96,
                                         ring_count=48)
    shadow = bpy.context.active_object
    shadow.name = name + "_shadow"
    for poly in shadow.data.polygons:
        poly.use_smooth = True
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
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "doppler"
    # A link into Strength discards its default_value, so scale
    # the 0..1 Doppler colour explicitly: dormant holes stay dim.
    scale = nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    scale.use_clamp = False
    scale.inputs[1].default_value = 6.0 * max(float(disc_strength), 0.08)
    mat.node_tree.links.new(vcol.outputs["Color"], scale.inputs[0])
    mat.node_tree.links.new(scale.outputs["Value"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    ring.data.materials.append(mat)

    # Annulus, not a solid disc: inner edge at the ISCO (3 r_s) so the
    # disc never covers the shadow. Temperature ramp, Doppler beaming
    # and shear ride in vertex attributes (accretion_disc_mesh_data).
    if disc_strands not in (None, "mri_filaments"):
        raise ValueError(
            f"disc_strands must be None or 'mri_filaments', "
            f"got {disc_strands!r}")
    # With strands carrying the disc, the flat annulus is only a
    # dim base under the shells, not a second full-strength disc.
    # Rig v7: at HDR disc_strength 1.1 the strand shells peak near
    # 4.6 with Doppler beaming; the base annulus under them sits at
    # 0.40x so gaps read as plasma, not bare background, without a
    # second full-strength disc blowing V1/V5.
    _base_strength = float(disc_strength) * (
        0.40 if disc_strands == "mri_filaments" else 1.0)
    disc_data = accretion_disc_mesh_data(
        rs_units=rs_units, beta=beta, disc_strength=_base_strength)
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
    if disc_strands == "mri_filaments":
        # Strands carry the disc; keep the flat annulus as a dim
        # base so gaps between shells never show bare background.
        objects["disc_strands"] = build_mri_disc_strands(
            name, rs_units=rs_units, spin_a_star=spin_a_star,
            tilt_deg=tilt_deg, disc_strength=float(disc_strength),
            phase_time=strand_phase_time)
    if lensing_halo:
        objects["einstein_halo"] = build_einstein_halo(
            name, rs_units=rs_units, tilt_deg=tilt_deg)
    if geodesic_orders:
        objects["geodesic_rays"] = build_geodesic_rays(
            name, rs_units=rs_units, tilt_deg=tilt_deg,
            orders=tuple(geodesic_orders),
            subring_n_max=(int(subring_orders_declared)
                           if subring_orders_declared is not None else 3))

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


# ------------------------------------------------- Rig v6 Phase 6 (P6.3/P6.6)
# MRI disc strands, Einstein lensing halo, geodesic subring rays,
# oblique-rotator pulsar magnetosphere. Pure mesh/curve data first
# (headless-testable); builders below stay lazy-bpy. Physics lives
# in sim_core.geodesics / sim_core.kerr / sim_core.pulsar_magnetosphere
# and is imported lazily with a standalone-file fallback, matching
# the magnetosphere builders above.


def _sim_core_module(name: str):
    try:
        import importlib

        return importlib.import_module(f"sim_core.{name}")
    except ImportError:  # standalone module load inside Blender
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "sim_core" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{name}_core", path)
        assert spec is not None and spec.loader is not None
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        return core


def mri_disc_strand_mesh_data(
    rs_units: float = 1.0,
    spin_a_star: float = 0.6,
    shells: int = 5,
    segments: int = 256,
    radial_rings: int = 24,
    outer_rs: float = 4.5,
    beta: float = 0.55,
    disc_strength: float = 1.0,
    phase_time: float = 0.0,
    aspect_h_over_r: float = 0.04,
) -> list[dict]:
    """Five vertically stratified MRI strand shells, pure mesh data.

    Inner edge is the Kerr ISCO for ``spin_a_star`` (1.915 r_s at
    a* = 0.6), outer edge ``outer_rs``. Shells stack at h/r =
    aspect_h_over_r. Per-vertex strength is temperature falloff
    times delta^3 Doppler beaming times the anisotropic strand
    factor, with the strand pattern advected by the exact Kerr
    coordinate rate Omega(r, a*) * phase_time, so inner strands
    shear visibly ahead of outer ones. ``omega_ratio`` per shell
    records inner/outer shear for the truth summary.
    """
    if rs_units <= 0 or shells < 1 or segments < 8 or radial_rings < 2:
        raise ValueError("rs_units > 0, shells >= 1, segments >= 8, "
                         "radial_rings >= 2 required")
    kerr = _sim_core_module("kerr")
    mat = _materials()
    inner_rs = kerr.isco_rs(float(spin_a_star))
    if outer_rs <= inner_rs:
        raise ValueError("outer_rs must clear the Kerr ISCO")
    omega_inner = kerr.omega_coord(2.0 * inner_rs, float(spin_a_star))
    omega_outer = kerr.omega_coord(2.0 * float(outer_rs), float(spin_a_star))
    out: list[dict] = []
    for shell in range(int(shells)):
        # Rig v7: shells are radial bands (with vertical
        # stratification), not five copies of the whole disc.
        # Each band overlaps its neighbours by 35% and fades at
        # its edges, and carries omega_ratio_to_inner =
        # Omega(r_band, a*) / Omega(r_isco, a*) so the runner's
        # rigid shell rotation is true differential Kerr shear:
        # inner plasma laps outer plasma. Rotating five identical
        # full-disc shells at invented rates sheared nothing.
        z_off = (shell - (int(shells) - 1) / 2.0) * float(aspect_h_over_r)
        band_center_t = (shell + 0.5) / int(shells)
        band_half_t = 0.5 / int(shells) * 1.35
        band_lo_t = max(0.0, band_center_t - band_half_t)
        band_hi_t = min(1.0, band_center_t + band_half_t)
        band_center_rs = inner_rs * (
            float(outer_rs) / inner_rs) ** band_center_t
        omega_ratio = (
            kerr.omega_coord(2.0 * band_center_rs, float(spin_a_star))
            / omega_inner)
        verts, colors, strengths, alphas = [], [], [], []
        for ring in range(int(radial_rings)):
            local_t = ring / (int(radial_rings) - 1)
            t = band_lo_t + (band_hi_t - band_lo_t) * local_t
            r_rs = inner_rs * (float(outer_rs) / inner_rs) ** t
            r = r_rs * rs_units
            color = mat.accretion_disc_ramp_color(t)
            temp_falloff = (inner_rs / r_rs) ** 1.2
            band_fade = math.sin(math.pi * min(max(local_t, 0.0), 1.0)) ** 0.5
            edge_fade = min(1.0, t / 0.10, (1.0 - t) / 0.16 + 0.15) \
                * (0.25 + 0.75 * band_fade)
            # Kerr coordinate rate at this radius (r_g = 2 r_s).
            phase = (kerr.omega_coord(2.0 * r_rs, float(spin_a_star))
                     / omega_inner) * float(phase_time)
            for seg in range(int(segments)):
                theta = 2.0 * math.pi * seg / int(segments)
                verts.append((r * math.cos(theta), r * math.sin(theta),
                              z_off * r))
                colors.append((color[0], color[1], color[2], 1.0))
                beaming = mat.doppler_disc_strength(
                    theta - math.pi / 2.0, beta=beta)
                strand = mat.mri_strand_factor(r_rs, theta, shell, phase)
                strengths.append(float(disc_strength) * temp_falloff
                                 * beaming * (0.25 + 0.75 * strand))
                alphas.append(max(0.0, min(1.0, edge_fade))
                              * (0.35 + 0.65 * strand))
        faces = []
        for ring in range(int(radial_rings) - 1):
            base = ring * int(segments)
            nxt = (ring + 1) * int(segments)
            for seg in range(int(segments)):
                j = (seg + 1) % int(segments)
                faces.append((base + seg, base + j, nxt + j, nxt + seg))
        out.append({
            "verts": verts, "faces": faces, "colors": colors,
            "strengths": strengths, "alphas": alphas,
            "shell": shell, "z_offset_over_r": z_off,
            "inner_radius": inner_rs * (
                float(outer_rs) / inner_rs) ** band_lo_t * rs_units,
            "outer_radius": inner_rs * (
                float(outer_rs) / inner_rs) ** band_hi_t * rs_units,
            "disc_inner_rs": inner_rs,
            "disc_outer_rs": float(outer_rs),
            "band_center_rs": band_center_rs,
            "inner_rs": inner_rs,
            "omega_ratio_to_inner": omega_ratio,
            "omega_shear_ratio": omega_inner / omega_outer,
        })
    return out


def einstein_halo_mesh_data(
    rs_units: float = 1.0,
    segments: int = 256,
    radial_rings: int = 32,
    outer_rs: float = 6.5,
) -> dict:
    """Einstein counter-image halo annulus, shadow edge to 6.5 r_s.

    Log-spaced rings; per-vertex halo_alpha from
    materials.einstein_halo_alpha and deflection_rad from the
    geodesic lookup, so the drawn halo and the baked truth are
    the same curve. Lies in the sky plane (disc-local XY); the
    builder tilts it with the shadow.
    """
    if rs_units <= 0 or segments < 8 or radial_rings < 2:
        raise ValueError("rs_units > 0, segments >= 8, rings >= 2 required")
    geo = _sim_core_module("geodesics")
    mat = _materials()
    lookup = geo.einstein_halo_lookup(b_max_rs=float(outer_rs),
                                      n=int(radial_rings))
    verts, alphas, deflections = [], [], []
    for i, b_rs in enumerate(lookup["b_rs"]):
        r = float(b_rs) * rs_units
        alpha = mat.einstein_halo_alpha(float(b_rs),
                                        shadow_rs=geo.B_CRIT_RS,
                                        halo_outer_rs=float(outer_rs))
        for seg in range(int(segments)):
            theta = 2.0 * math.pi * seg / int(segments)
            verts.append((r * math.cos(theta), r * math.sin(theta), 0.0))
            alphas.append(alpha)
            deflections.append(float(lookup["deflection_rad"][i]))
    faces = []
    for ring in range(int(radial_rings) - 1):
        base = ring * int(segments)
        nxt = (ring + 1) * int(segments)
        for seg in range(int(segments)):
            j = (seg + 1) % int(segments)
            faces.append((base + seg, base + j, nxt + j, nxt + seg))
    return {"verts": verts, "faces": faces, "halo_alpha": alphas,
            "deflection_rad": deflections,
            "inner_radius": float(lookup["b_rs"][0]) * rs_units,
            "outer_radius": float(outer_rs) * rs_units}


def subring_ring_data(
    rs_units: float = 1.0,
    w0_rs: float = 0.05,
    n_max: int = 6,
) -> list[dict]:
    """Photon subring radii and widths, orders 0..n_max.

    Ring n sits at b_crit + offset_n with true width w_n, both
    shrinking 23.1x per order; display_width applies the declared
    visibility floor so orders 2..3 draw as hairlines.
    """
    if rs_units <= 0:
        raise ValueError("rs_units must be positive")
    geo = _sim_core_module("geodesics")
    mat = _materials()
    widths = geo.subring_widths(w0_rs, n_max)
    offsets = geo.subring_impact_offsets(0.5, n_max)
    return [{
        "order": n,
        "radius": (geo.B_CRIT_RS + float(offsets[n])) * rs_units,
        "width_rs": float(widths[n]),
        "display_width": mat.subring_display_width_rs(
            float(widths[n])) * rs_units,
    } for n in range(int(n_max) + 1)]


def geodesic_ray_curves(
    rs_units: float = 1.0,
    orders: tuple = (0, 1, 2, 3),
) -> list[dict]:
    """Bent photon-ray curves wrapping the photon sphere, scaled.

    Points are disc-local (x, y, 0); each curve carries its
    winding order and impact parameter for the truth summary.
    """
    if rs_units <= 0:
        raise ValueError("rs_units must be positive")
    geo = _sim_core_module("geodesics")
    out = []
    for ray in geo.geodesic_ray_set(tuple(int(n) for n in orders)):
        pts = np.column_stack([
            ray["points"][:, 0] * rs_units,
            ray["points"][:, 1] * rs_units,
            np.zeros(len(ray["points"])),
        ])
        out.append({"order": ray["order"], "b_rs": ray["b_rs"],
                    "delta_phi_rad": ray["delta_phi_rad"],
                    "points": pts})
    return out


def pulsar_beam_cone_mesh_data(
    axis: np.ndarray,
    length: float = 6.0,
    half_angle_deg: float = 11.0,
    star_radius: float = 1.0,
    segments: int = 48,
    axial_rings: int = 12,
) -> dict:
    """Twin-cone beam mesh along ``axis`` from the polar cap.

    Per-vertex beam_axial (0 pole, 1 tip) drives
    materials.make_pulsar_beam_material; beam_fade precomputes
    pulsar_beam_fade for headless checks.
    """
    if length <= 0 or star_radius <= 0 or segments < 8 or axial_rings < 2:
        raise ValueError("length/star_radius > 0, segments >= 8, "
                         "axial_rings >= 2 required")
    if not 0.0 < half_angle_deg < 45.0:
        raise ValueError("half_angle_deg must be in (0, 45)")
    mat = _materials()
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(helper, axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    tan_half = math.tan(math.radians(float(half_angle_deg)))
    verts, axial, fades = [], [], []
    for ring in range(int(axial_rings)):
        frac = ring / (int(axial_rings) - 1)
        dist = float(star_radius) + frac * float(length)
        radius = max(0.02 * float(star_radius),
                     (dist - float(star_radius)) * tan_half
                     + 0.18 * float(star_radius))
        for seg in range(int(segments)):
            theta = 2.0 * math.pi * seg / int(segments)
            point = (axis * dist
                     + radius * (math.cos(theta) * e1
                                 + math.sin(theta) * e2))
            verts.append(tuple(float(v) for v in point))
            axial.append(frac)
            fades.append(mat.pulsar_beam_fade(frac, rim_frac=1.0))
    faces = []
    for ring in range(int(axial_rings) - 1):
        base = ring * int(segments)
        nxt = (ring + 1) * int(segments)
        for seg in range(int(segments)):
            j = (seg + 1) % int(segments)
            faces.append((base + seg, base + j, nxt + j, nxt + seg))
    return {"verts": verts, "faces": faces, "beam_axial": axial,
            "beam_fade": fades, "axis": axis, "length": float(length)}


def light_cylinder_ring_segments(
    r_lc_display: float = 4.0,
    star_radius: float = 1.0,
    dashes: int = 36,
    points_per_dash: int = 6,
) -> list[np.ndarray]:
    """Dashed light-cylinder boundary ring in the spin equator.

    Reference geometry: co-rotation reaches light speed on this
    cylinder; the equatorial ring is its readable trace.
    """
    if r_lc_display <= star_radius or dashes < 4 or points_per_dash < 2:
        raise ValueError("R_LC > star radius, dashes >= 4, points >= 2")
    radius = float(r_lc_display) * float(star_radius)
    out = []
    for d in range(int(dashes)):
        start = 2.0 * math.pi * d / int(dashes)
        span = math.pi / int(dashes)  # half dash, half gap
        ang = np.linspace(start, start + span, int(points_per_dash))
        out.append(np.column_stack([
            radius * np.cos(ang), radius * np.sin(ang),
            np.zeros_like(ang)]))
    return out


def build_mri_disc_strands(name: str, rs_units: float = 1.0,
                           spin_a_star: float = 0.6,
                           tilt_deg: float = 72.0,
                           disc_strength: float = 1.0,
                           phase_time: float = 0.0) -> list:
    """Five additive MRI strand shells, tilted with the disc."""
    bpy = _bpy()
    mat_mod = _materials()
    tilt = math.radians(float(tilt_deg))
    material = mat_mod.make_mri_strand_material(name + "_strand_mat")
    objects = []
    for data in mri_disc_strand_mesh_data(
            rs_units=rs_units, spin_a_star=spin_a_star,
            disc_strength=disc_strength, phase_time=phase_time):
        mesh = bpy.data.meshes.new(f"{name}_strand_shell{data['shell']}")
        mesh.from_pydata(data["verts"], [], data["faces"])
        mesh.update()
        for attr_name, attr_type, values in (
            ("disc_color", "FLOAT_COLOR", data["colors"]),
            ("disc_strength", "FLOAT", data["strengths"]),
            ("disc_alpha", "FLOAT", data["alphas"]),
        ):
            attr = mesh.attributes.new(attr_name, attr_type, "POINT")
            key = "color" if attr_type == "FLOAT_COLOR" else "value"
            attr.data.foreach_set(
                key, np.asarray(values, dtype=np.float32).reshape(-1))
        obj = bpy.data.objects.new(
            f"{name}_strand_shell{data['shell']}", mesh)
        bpy.context.collection.objects.link(obj)
        # ZYX: runner keys euler z as spin about the tilted disc
        # axis without precessing the tilt.
        obj.rotation_mode = "ZYX"
        obj.rotation_euler = (tilt, 0.0, 0.0)
        obj["disc_tilt_rad"] = tilt
        obj["omega_ratio_to_inner"] = float(data["omega_ratio_to_inner"])
        obj["band_center_rs"] = float(data["band_center_rs"])
        mesh.materials.append(material)
        objects.append(obj)
    return objects


def build_einstein_halo(name: str, rs_units: float = 1.0,
                        tilt_deg: float = 72.0):
    """Additive Einstein counter-image halo annulus."""
    mat_mod = _materials()
    data = einstein_halo_mesh_data(rs_units=rs_units)
    obj = _mesh_object(
        name + "_einstein_halo", data,
        mat_mod.make_einstein_halo_material(name + "_halo_mat"),
        attributes=("halo_alpha",))
    obj.rotation_euler = (math.radians(float(tilt_deg)), 0.0, 0.0)
    return obj


def build_geodesic_rays(name: str, rs_units: float = 1.0,
                        tilt_deg: float = 72.0,
                        orders: tuple = (0, 1, 2, 3),
                        subring_n_max: int = 3) -> list:
    """Bent photon-ray curves plus subring hairlines at b_crit."""
    bpy = _bpy()
    mat_mod = _materials()
    tilt = math.radians(float(tilt_deg))
    objects = []
    for curve in geodesic_ray_curves(rs_units=rs_units, orders=orders):
        material = mat_mod.make_subring_material(
            f"{name}_ray_n{curve['order']}_mat", order=curve["order"],
            strength=2.2)
        obj = _curve_object(
            f"{name}_geodesic_ray_n{curve['order']}", curve["points"],
            bevel_depth=0.012 * rs_units, material=material)
        obj.rotation_euler = (tilt, 0.0, 0.0)
        objects.append(obj)
    for ring in subring_ring_data(rs_units=rs_units,
                                  n_max=int(subring_n_max)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=ring["radius"],
            minor_radius=max(ring["display_width"] / 2.0,
                             0.004 * rs_units),
            major_segments=256, minor_segments=8)
        torus = bpy.context.active_object
        torus.name = f"{name}_subring_n{ring['order']}"
        torus.rotation_euler = (tilt, 0.0, 0.0)
        torus.data.materials.append(mat_mod.make_subring_material(
            f"{name}_subring_n{ring['order']}_mat",
            order=ring["order"]))
        objects.append(torus)
    return objects


def build_pulsar_magnetosphere(
    name: str = "pulsar",
    star_radius: float = 1.0,
    alpha_mag_deg: float = 60.0,
    phase_rad: float = 0.0,
    visual_rev_per_sec: float = 0.40,
    r_lc_display: float = 4.0,
    beam_half_angle_deg: float = 11.0,
    include_star: bool = True,
) -> dict:
    """Oblique rotator: star, twin beams, closed/open field lines.

    One phase snapshot at phase_rad; the runner parents the
    rotating parts (loops, open lines, beams) to a spin empty it
    turns at the damped_visual rate, while the light cylinder
    ring stays stationary in world space. Closed loops (12) stay inside the
    display light cylinder; open lines (16) sweep back past it;
    the dashed ring marks the boundary. Returns a dict of object
    lists by part.
    """
    bpy = _bpy()
    mat_mod = _materials()
    pulsar = _sim_core_module("pulsar_magnetosphere")
    # Phase from the visual clock so snapshots match the bake.
    t_sec = float(phase_rad) / (2.0 * math.pi * float(visual_rev_per_sec)) \
        if visual_rev_per_sec else 0.0
    mu = pulsar.magnetic_axis(t_sec, alpha_mag_deg, visual_rev_per_sec)
    objects: dict = {"closed_loops": [], "open_lines": [],
                     "beams": [], "light_cylinder": []}
    if include_star:
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=float(star_radius), segments=96, ring_count=48)
        star = bpy.context.active_object
        star.name = name + "_star"
        for poly in star.data.polygons:
            poly.use_smooth = True
        star.data.materials.append(_emissive_material(
            name + "_star_mat", (0.75, 0.88, 1.0), 2.6))
        objects["star"] = star
    loop_mat = mat_mod.make_dipole_loop_material(name + "_loop_mat")
    for i, (_l_shell, _az, points) in enumerate(
            pulsar.closed_loop_set(mu, r_lc_display, star_radius)):
        objects["closed_loops"].append(_curve_object(
            f"{name}_closed_loop{i}", points,
            bevel_depth=0.022 * float(star_radius), material=loop_mat))
    open_mat = _emissive_material(name + "_open_mat", (0.45, 0.80, 1.0), 1.5)
    for i, (_hemi, _az, points) in enumerate(
            pulsar.open_line_set(mu, r_lc_display, star_radius)):
        objects["open_lines"].append(_curve_object(
            f"{name}_open_line{i}", points,
            bevel_depth=0.016 * float(star_radius), material=open_mat))
    beam_mat = mat_mod.make_pulsar_beam_material(name + "_beam_mat")
    for label, hemisphere in (("north", 1.0), ("south", -1.0)):
        data = pulsar_beam_cone_mesh_data(
            pulsar.beam_axis(mu, hemisphere),
            length=1.6 * float(r_lc_display) * float(star_radius),
            half_angle_deg=beam_half_angle_deg,
            star_radius=star_radius)
        objects["beams"].append(_mesh_object(
            f"{name}_beam_{label}", data, beam_mat,
            attributes=("beam_axial",)))
    lc_mat = mat_mod.make_light_cylinder_material(name + "_lc_mat")
    for i, segment in enumerate(light_cylinder_ring_segments(
            r_lc_display, star_radius)):
        objects["light_cylinder"].append(_curve_object(
            f"{name}_light_cylinder{i}", segment,
            bevel_depth=0.014 * float(star_radius), material=lc_mat))
    return objects

NEBULA_KINDS = (
    "planetary_nebula_shell",
    "supernova_remnant_filaments",
    "hii_emission_complex",
)


def nebula_geometry(kind: str, radius: float = 1.0,
                    seed: int = 42) -> dict:
    """Pure geometry plan for one nebula class (headless-testable).

    Returns shell scales/colours, filament polylines, knot and
    cluster point clouds, and dust pillar placements in units of
    the drawn radius. build_nebula draws exactly this plan, so a
    test can assert structure without Blender.
    """
    if kind not in NEBULA_KINDS:
        raise ValueError(f"unknown nebula kind {kind!r}, want {NEBULA_KINDS}")
    if float(radius) <= 0.0:
        raise ValueError("nebula radius must be positive")
    r = float(radius)
    rng = np.random.default_rng(int(seed))
    if kind == "planetary_nebula_shell":
        # O III cyan-green core inside H-alpha coral outer shell,
        # hot white dwarf centre, radial cometary knots.
        knots = []
        for _ in range(90):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            knots.append(d * r * rng.uniform(0.55, 0.92))
        return {
            "kind": kind,
            "shells": [
                {"scale": 0.62, "rgb": (0.25, 0.95, 0.80),
                 "strength": 0.55, "alpha": 0.30},
                {"scale": 1.0, "rgb": (1.0, 0.42, 0.32),
                 "strength": 0.42, "alpha": 0.22},
            ],
            "centre_rgb": (0.85, 0.92, 1.0), "centre_scale": 0.07,
            "knots": np.asarray(knots), "filaments": [],
            "cluster": np.zeros((0, 3)), "pillars": [],
        }
    if kind == "supernova_remnant_filaments":
        # Crab class: pulsar centre, expanding filament web. Each
        # filament is a jittered radial arc, synchrotron blue-white
        # alternating with shocked-gas orange.
        filaments = []
        for i in range(64):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            side = rng.normal(size=3)
            side -= d * np.dot(side, d)
            side /= max(np.linalg.norm(side), 1e-9)
            t = np.linspace(0.12, 1.0, 14)
            pts = (np.outer(t, d) * r
                   + np.outer(np.sin(t * math.pi) * 0.16 * r, side)
                   + rng.normal(0.0, 0.02 * r, (14, 3)))
            filaments.append({
                "points": pts,
                "rgb": (0.65, 0.82, 1.0) if i % 2 == 0
                       else (1.0, 0.55, 0.28),
            })
        return {
            "kind": kind, "shells": [
                {"scale": 0.95, "rgb": (0.45, 0.55, 0.95),
                 "strength": 0.16, "alpha": 0.10}],
            "centre_rgb": (0.80, 0.90, 1.0), "centre_scale": 0.06,
            "knots": np.zeros((0, 3)), "filaments": filaments,
            "cluster": np.zeros((0, 3)), "pillars": [],
        }
    # H II emission complex: layered translucent clouds, embedded
    # OB cluster, dark dust pillars in front.
    cluster = rng.normal(0.0, 0.30 * r, (260, 3))
    cluster[:, 2] *= 0.55
    knots = []
    for cx, cy in ((0.45, 0.25), (-0.4, 0.35), (0.1, -0.5), (-0.55, -0.3)):
        knots.append(np.column_stack([
            rng.normal(cx * r, 0.16 * r, 140),
            rng.normal(cy * r, 0.16 * r, 140),
            rng.normal(0.0, 0.08 * r, 140)]))
    pillars = [
        {"pos": (0.35 * r, -0.55 * r, -0.25 * r), "height": 0.85 * r},
        {"pos": (-0.15 * r, -0.70 * r, 0.30 * r), "height": 0.70 * r},
        {"pos": (0.62 * r, -0.40 * r, 0.45 * r), "height": 0.60 * r},
    ]
    return {
        "kind": kind,
        "shells": [
            {"scale": 0.70, "rgb": (1.0, 0.45, 0.55),
             "strength": 0.40, "alpha": 0.24},
            {"scale": 1.0, "rgb": (0.95, 0.35, 0.30),
             "strength": 0.30, "alpha": 0.16},
            {"scale": 0.45, "rgb": (0.35, 0.85, 0.85),
             "strength": 0.38, "alpha": 0.22},
        ],
        "centre_rgb": (0.90, 0.94, 1.0), "centre_scale": 0.05,
        "knots": np.vstack(knots), "filaments": [],
        "cluster": cluster, "pillars": pillars,
    }


def _translucent_shell(name: str, radius: float, rgb: tuple,
                       strength: float, alpha: float):
    """Emission shell mixed over transparent BSDF at alpha."""
    bpy = _bpy()
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=float(radius), segments=64, ring_count=32)
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    emit.inputs["Strength"].default_value = float(strength)
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = float(alpha)
    mat.node_tree.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    mat.node_tree.links.new(emit.outputs["Emission"], mix.inputs[2])
    mat.node_tree.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def build_nebula(kind: str = "planetary_nebula_shell",
                 name: str = "Nebula", radius: float = 1.0,
                 seed: int = 42) -> dict:
    """Draw one nebula rung: shells, centre, knots/filaments/cluster.

    Every object name carries the rung prefix so the runner's
    visibility and cross-dissolve passes include the whole build.
    Returns the object dict by part.
    """
    plan = nebula_geometry(kind, radius, seed=seed)
    bpy = _bpy()
    objects: dict[str, Any] = {"shells": [], "filaments": []}
    for i, shell in enumerate(plan["shells"]):
        objects["shells"].append(_translucent_shell(
            f"{name}_shell{i}", float(radius) * shell["scale"],
            shell["rgb"], shell["strength"], shell["alpha"]))
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=float(radius) * plan["centre_scale"],
        segments=32, ring_count=16)
    centre = bpy.context.active_object
    centre.name = f"{name}_centre"
    centre.data.materials.append(_emissive_material(
        f"{name}_centre_mat", plan["centre_rgb"], 2.4))
    objects["centre"] = centre
    if len(plan["knots"]):
        knot_rgb = (0.55, 0.95, 0.85) if kind == "planetary_nebula_shell" \
            else (1.0, 0.62, 0.45)
        objects["knots"] = _point_cloud_object(
            f"{name}_knots", plan["knots"],
            _emissive_material(f"{name}_knots_mat", knot_rgb, 0.9),
            0.016 * float(radius))
    for i, filament in enumerate(plan["filaments"]):
        objects["filaments"].append(_curve_object(
            f"{name}_filament{i}", filament["points"],
            bevel_depth=0.012 * float(radius),
            material=_emissive_material(
                f"{name}_filament{i}_mat", filament["rgb"], 1.1)))
    if len(plan["cluster"]):
        objects["cluster"] = _point_cloud_object(
            f"{name}_cluster", plan["cluster"],
            _emissive_material(f"{name}_cluster_mat",
                               (0.82, 0.90, 1.0), 1.6),
            0.014 * float(radius))
    for i, pillar in enumerate(plan["pillars"]):
        bpy.ops.mesh.primitive_cone_add(
            radius1=0.13 * float(radius), radius2=0.03 * float(radius),
            depth=pillar["height"], vertices=24,
            location=pillar["pos"])
        cone = bpy.context.active_object
        cone.name = f"{name}_pillar{i}"
        cone.rotation_euler = (math.radians(180.0), 0.0,
                               math.radians(12.0 * (i - 1)))
        cone.data.materials.append(_emissive_material(
            f"{name}_pillar{i}_mat", (0.03, 0.025, 0.03), 0.02))
        objects.setdefault("pillars", []).append(cone)
    return objects


def build_disputed_envelope(name: str, radius: float,
                            range_low: float, range_high: float) -> dict:
    """Dashed translucent envelope at range_high over a solid low bound.

    radius is the drawn radius at range_high. The envelope shell
    plus three dashed great circles read as an uncertainty boundary,
    never a measured surface. The caller draws the solid body at
    radius * range_low / range_high.
    """
    if not 0.0 < float(range_low) < float(range_high):
        raise ValueError("disputed envelope needs 0 < low < high")
    shell = _translucent_shell(
        f"{name}_disputed_envelope", float(radius),
        (1.0, 0.72, 0.35), 0.30, 0.10)
    mat = _emissive_material(f"{name}_disputed_dash_mat",
                             (1.0, 0.80, 0.45), 1.2)
    dashes = []
    for axis in range(3):
        for seg in range(12):
            if seg % 2:
                continue
            t = np.linspace(seg / 12.0, (seg + 0.62) / 12.0, 10) \
                * 2.0 * math.pi
            pts = np.zeros((10, 3))
            a, b = [i for i in range(3) if i != axis]
            pts[:, a] = float(radius) * np.cos(t)
            pts[:, b] = float(radius) * np.sin(t)
            dashes.append(_curve_object(
                f"{name}_disputed_dash{axis}_{seg}", pts,
                bevel_depth=0.010 * float(radius), material=mat))
    return {"envelope": shell, "dashes": dashes,
            "inner_scale": float(range_low) / float(range_high)}


def build_halo_veil(name: str, radius: float,
                    halo_factor: float = 1.65) -> dict:
    """Diffuse cD halo veil around a galaxy rung (IC 1101).

    Drawn at halo_factor times the stellar drawn radius, faint and
    translucent, so the 2 to 4 million ly halo reads as a separate
    veil around the 400,000 to 550,000 ly stellar body. Display
    compression is disclosed in the film script.
    """
    shell = _translucent_shell(
        f"{name}_halo_veil", float(radius) * float(halo_factor),
        (0.85, 0.62, 0.35), 0.22, 0.08)
    shell.scale = (1.0, 1.0, 0.78)
    return {"veil": shell}
