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


def _point_cloud_object(name: str, points: np.ndarray, material,
                        point_radius: float = 0.012):
    bpy = _bpy()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], [])
    mesh.update()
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
    mat = _emissive_material(name + "_mat", (1.0, 0.9, 0.72), 0.55)
    return _point_cloud_object(name, pts, mat, 0.005 * radius)


def build_giant_elliptical_cd(name: str = "giant_elliptical_cd",
                              radius: float = 1.0, n_points: int = 7000,
                              seed: int = 11):
    """Sersic n=4 golden ellipsoid plus diffuse halo shell, IC 1101 class."""
    pts = sersic_points(n_points, radius, n=4.0, seed=seed)
    mat = _emissive_material(name + "_mat", (1.0, 0.78, 0.45), 0.65)
    obj = _point_cloud_object(name, pts, mat, 0.005 * radius)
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


def build_star_material(teff_k: float, name: str = "star", strength: float = 6.5):
    """Emissive limb-darkened material colored by blackbody T_eff.

    Rig v6 Phase 1 defect fix: the old graph linked a 0.25..1.0
    greyscale ramp into Emission Strength, overwriting the authored
    strength and tone-mapping ladder stars (the Sun included) to dull
    grey with no bloom. LayerWeight.Facing is 1 - |N.V| (0 at disc
    centre, 1 at the limb), so strength = S * (1 - 0.66 * Facing):
    full HDR strength at centre, limb-darkened to 0.34 * S at the edge.
    """
    bpy = _bpy()
    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*blackbody_rgb(teff_k), 1.0)
    layer = nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    limb = nodes.new("ShaderNodeMath")
    limb.operation = "MULTIPLY_ADD"
    limb.use_clamp = True
    limb.inputs[1].default_value = -0.66 * float(strength)
    limb.inputs[2].default_value = float(strength)
    mat.node_tree.links.new(layer.outputs["Facing"], limb.inputs[0])
    mat.node_tree.links.new(limb.outputs["Value"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def build_star(teff_k: float, name: str = "star", radius: float = 1.0):
    bpy = _bpy()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=64, ring_count=32)
    obj = bpy.context.active_object
    obj.name = name
    # Smooth shading: flat facets made the ladder Sun a golf ball.
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(build_star_material(teff_k, name))
    return obj


def build_black_hole(name: str = "black_hole", rs_units: float = 1.0,
                     beta: float = 0.55, tilt_deg: float = 72.0,
                     disc_strength: float = 1.1):
    """Pitch-black shadow, Doppler photon ring, tilted accretion disc.

    Shadow radius is 2.598 r_s. Ring brightness follows
    doppler_brightness through vertex colors, bright on the approaching
    side. Returns a dict of the three objects.
    """
    bpy = _bpy()
    shadow_r = SHADOW_RS_FACTOR * rs_units

    bpy.ops.mesh.primitive_circle_add(radius=shadow_r, vertices=96,
                                      fill_type="NGON")
    shadow = bpy.context.active_object
    shadow.name = name + "_shadow"
    shadow.rotation_euler = (math.radians(tilt_deg), 0.0, 0.0)
    shadow.data.materials.append(
        _emissive_material(name + "_shadow_mat", (0.0, 0.0, 0.0), 0.0))

    bpy.ops.mesh.primitive_torus_add(major_radius=shadow_r,
                                     minor_radius=0.055 * rs_units,
                                     major_segments=128, minor_segments=12)
    ring = bpy.context.active_object
    ring.name = name + "_photon_ring"
    ring.rotation_euler = (math.radians(tilt_deg), 0.0, 0.0)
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
    emit.inputs["Color"].default_value = (1.0, 0.62, 0.25, 1.0)
    emit.inputs["Strength"].default_value = 6.0
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "doppler"
    mat.node_tree.links.new(vcol.outputs["Color"], emit.inputs["Strength"])
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    ring.data.materials.append(mat)

    # Annulus, not a solid disc: inner edge at the ISCO (3 r_s) so the
    # disc never covers the shadow. A filled NGON hid the shadow whole.
    inner_r, outer_r, segs = 3.0 * rs_units, 4.5 * rs_units, 96
    verts, faces = [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        verts.append((inner_r * math.cos(a), inner_r * math.sin(a), 0.0))
        verts.append((outer_r * math.cos(a), outer_r * math.sin(a), 0.0))
    for i in range(segs):
        j = (i + 1) % segs
        faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1))
    disc_mesh = bpy.data.meshes.new(name + "_accretion_disc")
    disc_mesh.from_pydata(verts, [], faces)
    disc_mesh.update()
    disc = bpy.data.objects.new(name + "_accretion_disc", disc_mesh)
    bpy.context.collection.objects.link(disc)
    disc.rotation_euler = (math.radians(tilt_deg), 0.0, 0.0)
    disc.data.materials.append(
        _emissive_material(name + "_disc_mat", (0.85, 0.45, 0.16), disc_strength))

    return {"shadow": shadow, "photon_ring": ring, "accretion_disc": disc}
