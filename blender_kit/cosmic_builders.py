"""Blender builders for ``cosmic_zoom_v1`` actors (Rig v3 Phase 3, F3.2).

Builders for the heliosphere shell, Fermi Bubbles, Radcliffe Wave,
Local Group field, and Cosmic Web filament actors. Physical sizes come
from ``data/cosmic_structures_pinned.json``; the caller passes declared
scene-unit radii that nest monotonically (heliosphere, then galactic
structures, then the Local Group field, then the Cosmic Web) and keep
the Fermi and eROSITA spans at their published ratios to the Milky
Way disk diameter.

Shells use a translucent Fresnel rim-glow material: transparent face-on
so inner structures stay crisp inside them, glowing at the limb where
the boundary reads on screen (Gate B0 non-occlusion). Decision D7
disclosures for every actor kind live in
``blender_kit.cosmic_data.disclosure_text``.

``bpy`` is imported lazily inside each builder, so this module imports
cleanly outside Blender and the pure geometry helpers below stay
unit-testable. Calling a builder without Blender raises RuntimeError.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from blender_kit.cosmic_data import get_structure, local_group_galaxies

# Observatory Dark adjacent hues for cosmic structures.
HELIO_CYAN = "#4CC9F0"
FERMI_VIOLET = "#B388FF"
EROSITA_BLUE = "#7FB2F0"
WAVE_CYAN = "#4CC9F0"
GALAXY_GOLD = "#FFD27D"
WEB_MINT = "#A8E6CF"


def _require_bpy() -> Any:
    try:
        import bpy
    except ImportError:
        raise RuntimeError(
            "cosmic_builders must run inside Blender (bpy is unavailable)"
        ) from None
    return bpy


# ---------------------------------------------------------------------------
# Pure geometry helpers (no Blender, unit-tested).
# ---------------------------------------------------------------------------


#: Local Group field membership cut. True members sit within about
#: 5 Mly; Centaurus A, M81, and M87 are nearby-group anchors beyond it.
LOCAL_GROUP_MAX_DISTANCE_LY = 5_000_000.0

#: Galaxy disk diameters are enlarged tenfold relative to separations
#: so disks read on a phone. Disclosed in the D7 text.
LOCAL_GROUP_DIAMETER_EXAGGERATION = 10.0

#: Minimum drawn galaxy diameter in scene units. At the proof-film
#: field radius the smallest member, Segue 2, draws at about 0.0095
#: units, above this floor, so the floor binds nothing there.
MIN_GALAXY_DIAMETER_SCENE = 0.002


def local_group_members(
    galaxies: Sequence[dict] | None = None,
    max_distance_ly: float = LOCAL_GROUP_MAX_DISTANCE_LY,
) -> list[dict]:
    """True Local Group members from the pinned catalogue."""
    records = list(galaxies) if galaxies is not None else local_group_galaxies()
    return [g for g in records if float(g["distance_ly"]) <= float(max_distance_ly)]


def local_group_distance_scene(scene_radius: float, distance_ly: float) -> float:
    """Scene radius for a member distance; M31 at 2.54 Mly sits at scene_radius."""
    return float(scene_radius) * float(distance_ly) / 2_540_000.0


def local_group_diameter_scene(scene_radius: float, diameter_ly: float) -> float:
    """Scene diameter for a galaxy disk, tenfold enlarged vs separations.

    Milky Way at field radius 11: 11 * 100,000 / 254,000 = 4.33 units.
    Segue 2: 11 * 220 / 254,000 = 0.0095 units, 0.22 percent of the
    Milky Way disk, its true diameter ratio.
    """
    return (
        float(scene_radius)
        * float(diameter_ly)
        * LOCAL_GROUP_DIAMETER_EXAGGERATION
        / 2_540_000.0
    )


def radcliffe_spine_points(
    length_scene: float,
    amplitude_scene: float,
    n_points: int = 129,
    waves: float = 1.5,
) -> np.ndarray:
    """Damped sine spine for the Radcliffe Wave, shape ``(n_points, 3)``.

    The wave runs along local X with vertical (Z) undulation whose
    amplitude tapers to zero at both ends, matching the published
    picture of a coherent wave in the solar neighbourhood (Alves et al.
    2020). ``length_scene`` and ``amplitude_scene`` are the pinned
    8,800 ly length and 500 ly amplitude after shell mapping.
    """
    if length_scene <= 0.0 or amplitude_scene < 0.0:
        raise ValueError("length must be positive and amplitude non-negative")
    u = np.linspace(0.0, 1.0, int(n_points))
    x = (u - 0.5) * length_scene
    taper = np.sin(np.pi * u) ** 0.5
    z = amplitude_scene * taper * np.sin(2.0 * np.pi * waves * u)
    return np.column_stack([x, np.zeros_like(x), z])


def local_group_placements(
    scene_radius_for_distance_ly: Any,
    galaxies: Sequence[dict] | None = None,
) -> list[dict]:
    """Scene placements for the Local Group field.

    ``scene_radius_for_distance_ly`` maps a pinned distance in ly to a
    scene radius (the bake supplies a shell_map closure at the current
    ``L``). Direction is a deterministic golden-angle spiral so the
    field reads in 3D without pretending to be a sky chart; the home
    galaxy sits at the origin. Each placement carries the galaxy name,
    scene position, and pinned diameter for the builder and labels.
    """
    records = list(galaxies) if galaxies is not None else local_group_galaxies()
    placements: list[dict] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i, galaxy in enumerate(records):
        distance_ly = float(galaxy["distance_ly"])
        radius = float(scene_radius_for_distance_ly(distance_ly)) if distance_ly > 0 else 0.0
        theta = golden * i
        # Tilt the spiral out of plane so depth reads on a portrait frame.
        phi = 0.45 * math.sin(1.7 * i)
        pos = np.array(
            [
                radius * math.cos(theta) * math.cos(phi),
                radius * math.sin(theta) * math.cos(phi),
                radius * math.sin(phi),
            ]
        )
        placements.append(
            {
                "name": galaxy["name"],
                "position_scene": pos,
                "diameter_ly": float(galaxy["diameter_ly"]),
                "distance_ly": distance_ly,
            }
        )
    return placements


def cosmic_web_nodes(
    n_nodes: int = 24,
    scene_radius: float = 30.0,
    seed: int = 710,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Seeded schematic Cosmic Web nodes and filament edges.

    Nodes are deterministic (fixed seed) points in a flattened volume;
    edges connect each node to its two nearest neighbours, which reads
    as a filament network. Nodes and filaments alike are seeded
    schematic tracers, not catalogue positions; decision D7 requires
    disclosing exactly that.
    """
    if n_nodes < 3:
        raise ValueError("cosmic web needs at least 3 nodes")
    rng = np.random.default_rng(seed)
    nodes = rng.normal(size=(n_nodes, 3))
    nodes[:, 2] *= 0.35  # flatten toward the supergalactic plane
    norms = np.linalg.norm(nodes, axis=1, keepdims=True)
    nodes = nodes / np.where(norms > 0, norms, 1.0)
    radii = scene_radius * (0.25 + 0.75 * rng.random(n_nodes))
    nodes = nodes * radii[:, None]
    edges: set[tuple[int, int]] = set()
    for i in range(n_nodes):
        dists = np.linalg.norm(nodes - nodes[i], axis=1)
        nearest = np.argsort(dists)[1:3]
        for j in nearest:
            edges.add((min(i, int(j)), max(i, int(j))))
    return nodes, sorted(edges)



# ---------------------------------------------------------------------------
# Rig v6 Phase 2 part A: luminous Local Group galaxies.
# Spirals get disk+glow planes and a 3D star cloud; dwarfs get a
# flattened star cloud. No flat cream ovals anywhere in the field.
# ---------------------------------------------------------------------------


def galaxy_visual_kind(diameter_ly: float, name: str = "") -> str:
    """Visual class for a Local Group galaxy by pinned diameter.

    >= 50,000 ly: luminous spiral (Milky Way, M31, M33). 15,000 to
    50,000 ly: irregular cloud (LMC, SMC). Below: dwarf spheroidal
    cloud. Name hints win for the Magellanic Clouds at any size.
    """
    lowered = str(name).lower()
    if "lmc" in lowered or "smc" in lowered or "magellanic" in lowered:
        return "irregular"
    d = float(diameter_ly)
    if d >= 50_000.0:
        return "spiral"
    if d >= 15_000.0:
        return "irregular"
    return "dwarf_spheroidal"


def dwarf_galaxy_attributes(
    n_stars: int = 700,
    radius_scene: float = 1.0,
    seed: int = 11,
    kind: str = "dwarf_spheroidal",
) -> dict[str, np.ndarray]:
    """Flattened dwarf/irregular star-cloud attributes, pure.

    Sersic-like concentrated falloff for spheroidals; offset knots for
    irregulars. Warm gold core to pale cyan rim, dimmer than spirals
    so the big spirals stay the luminous heroes of the field.
    """
    if n_stars < 10 or radius_scene <= 0:
        raise ValueError("n_stars >= 10 and radius_scene > 0 required")
    rng = np.random.default_rng(int(seed))
    n = int(n_stars)
    if kind == "irregular":
        centres = np.array([[0.0, 0.0], [0.42, 0.26], [-0.34, -0.3]])
        pick = rng.integers(0, len(centres), n)
        xy = centres[pick] * radius_scene + rng.normal(
            0.0, 0.30 * radius_scene, size=(n, 2)
        )
        z = rng.normal(0.0, 0.10 * radius_scene, n)
        positions = np.column_stack([xy, z]).astype(np.float32)
    else:
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        r = radius_scene * rng.random(n) ** 0.42
        positions = (dirs * r[:, None]).astype(np.float32)
        positions[:, 2] *= 0.55  # flattened spheroid, not a ball
    norm_r = np.clip(
        np.linalg.norm(positions[:, :2], axis=1) / float(radius_scene), 0.0, 1.0
    )
    core = np.array([1.0, 0.84, 0.55])
    rim = np.array([0.62, 0.80, 0.95])
    mix = np.clip(norm_r / 0.6, 0.0, 1.0)[:, None]
    colors = np.column_stack([(1.0 - mix) * core + mix * rim, np.ones(n)])
    strengths = (0.35 + 1.15 * (1.0 - norm_r) ** 1.6).astype(np.float32)
    radii = np.clip(
        rng.uniform(0.010, 0.024, n) * radius_scene,
        radius_scene * 0.008,
        radius_scene * 0.028,
    ).astype(np.float32)
    return {
        "positions": positions,
        "radii": radii,
        "colors": colors.astype(np.float32),
        "strengths": strengths,
        "norm_r": norm_r.astype(np.float32),
    }

def fermi_bubble_assembly(lobe_height_scene: float,
                          guide_boost: float = 1.0) -> dict:
    """Layer plan for volumetric Fermi Bubbles, pure and testable.

    Three nested plasma shells per lobe (outer shock shell, 0.82x
    and 0.58x cores) with rising interior emission, internal
    helical filament ribs, and a Galactic-centre X-ray collar.
    ``guide_boost`` lifts core emission on wordless hybrid-guide
    passes so a restyle model receives structured interior signal;
    it never changes geometry or the pinned span ratios.
    """
    h = float(lobe_height_scene)
    if h <= 0:
        raise ValueError("lobe_height_scene must be positive")
    boost = min(2.5, max(1.0, float(guide_boost)))
    return {
        "lobe_height_scene": h,
        "guide_boost": boost,
        "layers": [
            {"scale": 1.00, "strength": 0.82 * boost,
             "interior_alpha": 0.16},
            {"scale": 0.82, "strength": 1.04 * boost,
             "interior_alpha": 0.22},
            {"scale": 0.58, "strength": 1.43 * boost,
             "interior_alpha": 0.30},
        ],
        "filaments_per_lobe": 6,
        "collar_major_radius": 0.20 * h,
        "collar_minor_radius": 0.045 * h,
    }


def fermi_filament_points(lobe_height_scene: float, sign: float = 1.0,
                          n_filaments: int = 6,
                          n_points: int = 48) -> list[np.ndarray]:
    """Helical shock-filament ribs inside one Fermi lobe, pure.

    Each rib spirals from the Galactic centre to the lobe tip,
    radius tapering with sin(pi t) so ribs stay inside the
    ellipsoid and converge at base and tip. Deterministic phases.
    """
    h = float(lobe_height_scene)
    if h <= 0 or n_filaments < 1 or n_points < 4:
        raise ValueError("need h > 0, n_filaments >= 1, n_points >= 4")
    t = np.linspace(0.0, 1.0, int(n_points))
    out = []
    for k in range(int(n_filaments)):
        phase0 = 2.0 * math.pi * k / int(n_filaments)
        radius = 0.24 * h * np.sin(math.pi * np.clip(t, 0.02, 0.98)) ** 0.7
        theta = phase0 + sign * 2.4 * t
        out.append(np.column_stack([
            radius * np.cos(theta),
            radius * np.sin(theta),
            sign * t * h,
        ]))
    return out


# ---------------------------------------------------------------------------
# Materials.
# ---------------------------------------------------------------------------


def _rim_glow_material(name: str, hex_color: str, strength: float, rim_power: float = 2.0) -> Any:
    """Translucent Fresnel rim-glow shell material.

    Transparent where the surface faces the camera, emissive at the
    limb. Inner helices and the home pin stay visible through the
    shell interior, which is the Gate B0 non-occlusion requirement.
    """
    b = _require_bpy()
    from blender_kit.compat_53 import (
        ensure_node_tree,
        hex_to_linear_rgba,
        set_material_render_method,
    )

    mat = b.data.materials.new(name)
    set_material_render_method(mat, "DITHERED")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    emission = nt.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = hex_to_linear_rgba(hex_color)
    emission.inputs["Strength"].default_value = float(strength)
    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.05
    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    power.inputs[1].default_value = float(rim_power)
    nt.links.new(fresnel.outputs["Fac"], power.inputs[0])
    nt.links.new(power.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emission.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _volumetric_plasma_material(name: str, hex_color: str,
                                strength: float,
                                interior_alpha: float = 0.2,
                                noise_scale: float = 3.0) -> Any:
    """Noise-modulated volumetric plasma shell material.

    Unlike the rim-glow shell (transparent face-on, so a Fermi lobe
    measured 1.5% occupancy and gave a restyle model an outline
    with no interior), this mixes emission over transparency with
    a floor alpha face-on plus a Fresnel rim, and modulates
    emission strength with object-space noise so the interior
    carries synchrotron structure (V3 gradient, V1 occupancy)
    while inner structures still show through.
    """
    b = _require_bpy()
    from blender_kit.compat_53 import (
        ensure_node_tree,
        hex_to_linear_rgba,
        set_material_render_method,
    )

    mat = b.data.materials.new(name)
    set_material_render_method(mat, "BLENDED")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    emission = nt.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = hex_to_linear_rgba(hex_color)
    # Noise modulation: strength * (0.55 + 0.9 * noise).
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(noise_scale)
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.75
    mod = nt.nodes.new("ShaderNodeMath")
    mod.operation = "MULTIPLY_ADD"
    mod.inputs[1].default_value = 0.9 * float(strength)
    mod.inputs[2].default_value = 0.55 * float(strength)
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mod.inputs[0])
    nt.links.new(mod.outputs["Value"], emission.inputs["Strength"])
    # Alpha: interior floor + Fresnel rim, clamped below opaque.
    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.12
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY_ADD"
    alpha.use_clamp = True
    alpha.inputs[1].default_value = 0.55
    alpha.inputs[2].default_value = float(interior_alpha)
    nt.links.new(fresnel.outputs["Fac"], alpha.inputs[0])
    nt.links.new(alpha.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emission.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _emissive_material(name: str, hex_color: str, strength: float) -> Any:
    b = _require_bpy()
    from blender_kit.compat_53 import ensure_node_tree, hex_to_linear_rgba

    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emission = nt.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = hex_to_linear_rgba(hex_color)
    emission.inputs["Strength"].default_value = float(strength)
    nt.links.new(emission.outputs["Emission"], out.inputs["Surface"])
    return mat


def _add_uv_sphere(name: str, location: Sequence[float], scale: Sequence[float],
                   material: Any, segments: int = 48, rings: int = 32) -> Any:
    b = _require_bpy()
    b.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=1.0, location=tuple(location)
    )
    obj = b.context.active_object
    obj.name = name
    obj.scale = tuple(float(s) for s in scale)
    if material is not None:
        obj.data.materials.append(material)
    return obj


def _add_curve(name: str, points: np.ndarray, bevel_depth: float, material: Any) -> Any:
    b = _require_bpy()
    curve = b.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = float(bevel_depth)
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, co in zip(spline.points, points):
        point.co = (float(co[0]), float(co[1]), float(co[2]), 1.0)
    obj = b.data.objects.new(name, curve)
    b.context.collection.objects.link(obj)
    if material is not None:
        curve.materials.append(material)
    return obj


# ---------------------------------------------------------------------------
# Actor builders. Scene sizes arrive shell-mapped from the bake.
# ---------------------------------------------------------------------------


def build_heliosphere_shell(
    heliopause_radius_scene: float,
    termination_shock_radius_scene: float | None = None,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "HeliosphereShell",
) -> dict[str, Any]:
    """Heliopause teardrop shell plus optional termination shock shell.

    Radii are scene units for the pinned 121 AU heliopause and the
    85 to 94 AU termination shock range after shell mapping. The shell
    is stretched along local X to read as the heliotail teardrop.
    """
    _require_bpy()
    record = get_structure("heliosphere")
    assert record["heliopause_au"] > 0  # pinned landmark, Gate B1 reads it
    mat = _rim_glow_material(f"{name}Mat", HELIO_CYAN, strength=1.6)
    r = float(heliopause_radius_scene)
    heliopause = _add_uv_sphere(
        name, location, (r * 1.35, r, r), mat
    )
    objects: dict[str, Any] = {"heliopause": heliopause}
    if termination_shock_radius_scene is not None:
        ts_mat = _rim_glow_material(f"{name}ShockMat", HELIO_CYAN, strength=0.9)
        ts_r = float(termination_shock_radius_scene)
        objects["termination_shock"] = _add_uv_sphere(
            f"{name}TerminationShock", location, (ts_r * 1.2, ts_r, ts_r), ts_mat
        )
    return objects


def build_fermi_bubbles(
    lobe_height_scene: float,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    include_erosita: bool = False,
    erosita_height_scene: float | None = None,
    guide_boost: float = 1.0,
    name: str = "FermiBubbles",
) -> dict[str, Any]:
    """Twin bipolar Fermi Bubble lobes above and below the Galactic centre.

    ``lobe_height_scene`` is the pinned 25,000 ly lobe height after
    shell mapping; lobes are ellipsoids about 0.6 as wide as tall,
    matching the published gamma-ray outline. Rig v7: each lobe is
    a 3-layer volumetric plasma assembly (outer shock shell plus
    0.82x/0.58x noise-modulated cores) with internal helical
    filament ribs and a Galactic-centre X-ray collar, replacing
    the empty Fresnel outline that measured 1.5% mid-film
    occupancy. The optional eROSITA shell is the larger 45,000 ly
    X-ray bubble pair, drawn as a faint volumetric veil.
    """
    b = _require_bpy()
    record = get_structure("fermi_bubbles")
    assert record["total_span_ly"] == 2.0 * record["lobe_height_ly"]
    plan = fermi_bubble_assembly(lobe_height_scene, guide_boost)
    h = plan["lobe_height_scene"]
    loc = np.asarray(location, dtype=float)
    objects: dict[str, Any] = {}
    filament_mat = _emissive_material(
        f"{name}FilamentMat", "#D8B4FE", strength=1.3 * plan["guide_boost"])
    for suffix, sign in (("North", 1.0), ("South", -1.0)):
        centre = tuple(loc + np.array([0.0, 0.0, sign * h * 0.5]))
        for layer in plan["layers"]:
            scale = layer["scale"]
            mat = _volumetric_plasma_material(
                f"{name}{suffix}Mat{scale}", FERMI_VIOLET,
                strength=layer["strength"],
                interior_alpha=layer["interior_alpha"],
                noise_scale=2.6 + 1.8 * (1.0 - scale))
            key = suffix.lower() if scale == 1.0 else (
                f"{suffix.lower()}_core_{scale}")
            objects[key] = _add_uv_sphere(
                f"{name}{suffix}" if scale == 1.0
                else f"{name}{suffix}Core{scale}",
                centre,
                (h * 0.32 * scale, h * 0.32 * scale, h * 0.5 * scale),
                mat)
        ribs = []
        for k, points in enumerate(fermi_filament_points(
                h, sign=sign, n_filaments=plan["filaments_per_lobe"])):
            ribs.append(_add_curve(
                f"{name}{suffix}Filament{k}", points + loc,
                bevel_depth=0.010 * h, material=filament_mat))
        objects[f"{suffix.lower()}_filaments"] = ribs
    # Galactic-centre bipolar X-ray collar: torus plus core glow.
    collar_mat = _volumetric_plasma_material(
        f"{name}CollarMat", EROSITA_BLUE,
        strength=1.5 * plan["guide_boost"], interior_alpha=0.35,
        noise_scale=4.0)
    b.ops.mesh.primitive_torus_add(
        major_radius=plan["collar_major_radius"],
        minor_radius=plan["collar_minor_radius"],
        major_segments=64, minor_segments=16,
        location=tuple(loc))
    collar = b.context.active_object
    collar.name = f"{name}XrayCollar"
    collar.data.materials.append(collar_mat)
    objects["xray_collar"] = collar
    objects["xray_core"] = _add_uv_sphere(
        f"{name}XrayCore", tuple(loc),
        (h * 0.10, h * 0.10, h * 0.07), collar_mat)
    if include_erosita:
        if erosita_height_scene is None:
            raise ValueError("erosita_height_scene is required with include_erosita")
        e_mat = _volumetric_plasma_material(
            f"{name}ErositaMat", EROSITA_BLUE, strength=0.34,
            interior_alpha=0.07, noise_scale=2.0)
        eh = float(erosita_height_scene)
        for suffix, sign in (("North", 1.0), ("South", -1.0)):
            centre = tuple(loc + np.array([0.0, 0.0, sign * eh * 0.5]))
            objects[f"erosita_{suffix.lower()}"] = _add_uv_sphere(
                f"{name}Erosita{suffix}", centre,
                (eh * 0.36, eh * 0.36, eh * 0.5), e_mat)
    return objects


def build_radcliffe_wave(
    length_scene: float,
    amplitude_scene: float,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    bevel_depth: float = 0.06,
    name: str = "RadcliffeWave",
) -> Any:
    """Radcliffe Wave spine as a glowing bevelled curve.

    Length and amplitude are the pinned 8,800 ly and 500 ly values
    after shell mapping.
    """
    _require_bpy()
    record = get_structure("radcliffe_wave")
    assert record["length_ly"] > record["amplitude_ly"]
    points = radcliffe_spine_points(length_scene, amplitude_scene)
    points = points + np.asarray(location, dtype=float)
    mat = _emissive_material(f"{name}Mat", WAVE_CYAN, strength=2.2)
    return _add_curve(name, points, bevel_depth, mat)


def build_local_group_field(
    placements: Sequence[dict],
    diameter_scene_for_ly: Any,
    name: str = "LocalGroupField",
    dense_home_spiral: bool = False,
) -> list[Any]:
    """Luminous galaxies at shell-mapped Local Group placements.

    ``placements`` comes from ``local_group_placements``;
    ``diameter_scene_for_ly`` maps a pinned diameter in ly to scene
    units at the current scale. Rig v6 Phase 2: spirals (Milky Way,
    M31, M33) build as layered luminous spiral systems via
    galaxy_builder.build_luminous_spiral_galaxy, Magellanic Clouds as
    irregular star clouds, and dwarfs as flattened spheroidal clouds.
    No flat cream ovals. Schematic sizes, disclosed per D7.
    """
    b = _require_bpy()
    from blender_kit.galaxy_builder import (
        build_luminous_spiral_galaxy,
        build_point_cloud_starfield,
    )

    objects: list[Any] = []
    for i, placement in enumerate(placements):
        diameter_scene = max(
            float(diameter_scene_for_ly(placement["diameter_ly"])),
            MIN_GALAXY_DIAMETER_SCENE,
        )
        r = diameter_scene * 0.5
        kind = galaxy_visual_kind(placement["diameter_ly"], placement["name"])
        obj_name = f"{name}_{placement['name'].replace(' ', '_')}"
        position = tuple(float(v) for v in placement["position_scene"])
        # Deterministic varied tilts so disks read in 3D from one camera.
        tilt = (0.45 + 0.35 * math.sin(1.7 * i), 0.25 * math.cos(2.3 * i),
                0.8 * i)
        if kind == "spiral":
            # Rig v7: the home Milky Way (origin, largest disk)
            # draws the 24k dense spiral volume so the disk reads
            # with 3D depth under the Fermi lobes; neighbours keep
            # the lighter cloud.
            is_home = (
                dense_home_spiral
                and placement["diameter_ly"] >= 100_000.0
                and float(placement["distance_ly"]) == 0.0)
            n_stars = 12000 if is_home else (
                2400 if placement["diameter_ly"] >= 100_000.0 else 1600)
            obj = build_luminous_spiral_galaxy(
                name=obj_name,
                radius_units=r,
                location=position,
                rotation_euler=tilt,
                n_stars=n_stars,
                seed=100 + i,
                arms=2,
                dense_particles=is_home,
            )
        else:
            attrs = dwarf_galaxy_attributes(
                n_stars=700 if kind == "irregular" else 500,
                radius_scene=r,
                seed=200 + i,
                kind=kind,
            )
            obj = build_point_cloud_starfield(
                name=obj_name,
                positions=attrs["positions"],
                radii=attrs["radii"],
                colors_linear=attrs["colors"],
                strengths=attrs["strengths"],
                subdivisions=1,
            )
            obj.location = position
            obj.rotation_euler = tilt
        objects.append(obj)
    return objects


def build_cosmic_web_filament(
    scene_radius: float = 30.0,
    n_nodes: int = 24,
    seed: int = 710,
    bevel_depth: float = 0.05,
    name: str = "CosmicWebFilament",
) -> dict[str, Any]:
    """Seeded Cosmic Web filament network: node spheres plus curve edges.

    Seeded schematic network, nodes included; the D7 disclosure for
    ``cosmic_web_filament`` must ride in SCRIPT.md and the caption.
    """
    _require_bpy()
    record = get_structure("cosmic_web")
    assert record["laniakea_span_mly"] > 0
    nodes, edges = cosmic_web_nodes(n_nodes=n_nodes, scene_radius=scene_radius, seed=seed)
    filament_mat = _emissive_material(f"{name}Mat", WEB_MINT, strength=1.2)
    node_mat = _emissive_material(f"{name}NodeMat", GALAXY_GOLD, strength=1.8)
    objects: dict[str, Any] = {"filaments": [], "nodes": []}
    for i, (a, b_idx) in enumerate(edges):
        objects["filaments"].append(
            _add_curve(f"{name}Edge{i}", nodes[[a, b_idx]], bevel_depth, filament_mat)
        )
    for i, pos in enumerate(nodes):
        objects["nodes"].append(
            _add_uv_sphere(
                f"{name}Node{i}", tuple(pos), (0.22, 0.22, 0.22), node_mat,
                segments=16, rings=8,
            )
        )
    return objects
