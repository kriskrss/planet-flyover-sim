"""A convincing Sun: granulation, spots, limb darkening, prominences, corona.

Colours follow the gold false-colour convention of solar telescope images; to
the eye in space the Sun is white. The returned object replaces the plain Sun
body, and ``update(t_sec)`` keeps the surface and corona boiling slowly.
"""
from __future__ import annotations

from typing import Any, Callable

CORONA_REACH = 4.0  # half-width of the corona card, in solar radii


class _Nodes:
    """Small helper so shader maths reads like maths."""

    def __init__(self, tree: Any):
        self.tree = tree

    def add(self, kind: str, **props: Any) -> Any:
        node = self.tree.nodes.new(kind)
        for key, value in props.items():
            setattr(node, key, value)
        return node

    def set(self, socket: Any, value: Any) -> None:
        if hasattr(value, "links"):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op: str, *args: Any, clamp: bool = False) -> Any:
        node = self.add("ShaderNodeMath", operation=op, use_clamp=clamp)
        for socket, value in zip(node.inputs, args):
            self.set(socket, value)
        return node.outputs[0]

    def ramp(self, x: Any, lo: float, hi: float) -> Any:
        """Smooth step from 0 at lo to 1 at hi (lo may exceed hi)."""
        node = self.add("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        flip = lo > hi
        for name, value in (("Value", x), ("From Min", min(lo, hi)),
                            ("From Max", max(lo, hi)),
                            ("To Min", 1.0 if flip else 0.0),
                            ("To Max", 0.0 if flip else 1.0)):
            self.set(node.inputs[name], value)
        return node.outputs[0]

    def noise(self, vector: Any, scale: float, detail: float, w: Any,
              distortion: float = 0.0) -> Any:
        node = self.add("ShaderNodeTexNoise", noise_dimensions="4D")
        for name, value in (("Vector", vector), ("Scale", scale), ("W", w),
                            ("Detail", detail), ("Distortion", distortion)):
            self.set(node.inputs[name], value)
        return node.outputs[0]

    def mix(self, fac: Any, a: Any, b: Any) -> Any:
        node = self.add("ShaderNodeMix", data_type="RGBA")
        self.set(node.inputs[0], fac)
        self.set(node.inputs[6], a)
        self.set(node.inputs[7], b)
        return node.outputs[2]


def _material(name: str) -> tuple[Any, _Nodes, Any]:
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    n = _Nodes(mat.node_tree)
    clock = n.add("ShaderNodeValue")
    clock.name = "SunClock"
    return mat, n, clock.outputs[0]


def _photosphere(radius: float) -> Any:
    mat, n, clock = _material("Mat_Sun_Photosphere")
    # Object coordinates scaled so the pattern is the same at any drawn size.
    coord = n.add("ShaderNodeTexCoord").outputs["Object"]
    unit = n.add("ShaderNodeVectorMath", operation="SCALE")
    n.set(unit.inputs[0], coord)
    unit.inputs["Scale"].default_value = 1.0 / radius
    p = unit.outputs[0]
    z = n.add("ShaderNodeSeparateXYZ")
    n.set(z.inputs[0], p)

    # Convection cells: bright centres, thin dark lanes, swirled by flow.
    swirl = n.add("ShaderNodeTexNoise", noise_dimensions="4D")
    n.set(swirl.inputs["Vector"], p)
    n.set(swirl.inputs["W"], clock)
    swirl.inputs["Scale"].default_value = 6.0
    swirl.inputs["Detail"].default_value = 4.0
    bent = n.add("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    n.set(bent.inputs[0], swirl.outputs["Color"])
    bent.inputs[1].default_value = (0.16, 0.16, 0.16)
    n.set(bent.inputs[2], p)
    cells = n.add("ShaderNodeTexVoronoi", voronoi_dimensions="4D",
                  feature="SMOOTH_F1")
    n.set(cells.inputs["Vector"], bent.outputs[0])
    # Texture nodes scale W too, so fine patterns need a slower clock.
    n.set(cells.inputs["W"], n.math("MULTIPLY", clock, 0.25))
    cells.inputs["Scale"].default_value = 34.0
    lanes = n.ramp(cells.outputs["Distance"], 0.75, 0.15)
    broad = n.noise(bent.outputs[0], 3.2, 7.0, clock, 0.6)
    plasma = n.math("ADD", n.math("MULTIPLY", lanes, 0.42),
                    n.math("MULTIPLY", n.ramp(broad, 0.32, 0.70), 0.58))

    # Active regions sit in two belts either side of the equator.
    lat = n.math("ABSOLUTE", z.outputs["Z"])
    belt = n.math("MULTIPLY", n.ramp(lat, 0.05, 0.18), n.ramp(lat, 0.58, 0.38))
    region = n.math("MULTIPLY", n.noise(p, 2.3, 5.0, 3.7), belt)
    plage = n.ramp(region, 0.50, 0.66)
    # Small dark spots gather inside the bright regions.
    spot = n.math("MULTIPLY", n.ramp(n.noise(p, 11.0, 2.5, 1.9, 0.5), 0.615, 0.66),
                  n.ramp(region, 0.47, 0.56))

    facing = n.add("ShaderNodeLayerWeight")
    facing.inputs["Blend"].default_value = 0.5
    edge = facing.outputs["Facing"]
    limb = n.math("SUBTRACT", 1.0, n.math("ADD", n.math("MULTIPLY", edge, 0.40),
                  n.math("MULTIPLY", n.math("MULTIPLY", edge, edge), 0.30)))

    deep, hot = (0.62, 0.075, 0.006, 1.0), (1.0, 0.40, 0.055, 1.0)
    colour = n.mix(plasma, deep, hot)
    colour = n.mix(n.ramp(plasma, 0.72, 1.0), colour, (1.0, 0.70, 0.26, 1.0))
    colour = n.mix(n.math("MULTIPLY", plage, 0.7), colour, (1.0, 0.56, 0.15, 1.0))
    colour = n.mix(spot, colour, (0.30, 0.03, 0.003, 1.0))
    colour = n.mix(edge, colour, (0.95, 0.17, 0.015, 1.0))
    level = n.math("ADD", 0.42, n.math("MULTIPLY", plasma, 1.25))
    level = n.math("ADD", level, n.math("MULTIPLY", plage, 0.45))
    level = n.math("MULTIPLY", level, n.math("SUBTRACT", 1.0, n.math(
        "MULTIPLY", spot, 0.80)))
    # The thin chromosphere glows red right at the limb.
    rim = n.math("MULTIPLY", n.math("POWER", edge, 7.0), 1.1)
    level = n.math("ADD", n.math("MULTIPLY", level, limb), rim)
    emit = n.add("ShaderNodeEmission")
    n.set(emit.inputs["Color"], colour)
    n.set(emit.inputs["Strength"], level)
    out = n.add("ShaderNodeOutputMaterial")
    n.set(out.inputs["Surface"], emit.outputs[0])
    return mat


def _corona(radius: float) -> Any:
    """Card facing the camera: streamers falling off as r^-3, limb prominences."""
    from blender_kit.materials import set_material_render_method

    mat, n, clock = _material("Mat_Sun_Corona")
    set_material_render_method(mat, "BLENDED")
    xyz = n.add("ShaderNodeSeparateXYZ")
    n.set(xyz.inputs[0], n.add("ShaderNodeTexCoord").outputs["Object"])
    x = n.math("DIVIDE", xyz.outputs["X"], radius)
    y = n.math("DIVIDE", xyz.outputs["Y"], radius)
    r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x),
                               n.math("MULTIPLY", y, y)))
    cos_a, sin_a = n.math("DIVIDE", x, r), n.math("DIVIDE", y, r)

    def polar(stretch: float) -> Any:
        node = n.add("ShaderNodeCombineXYZ")
        n.set(node.inputs[0], cos_a)
        n.set(node.inputs[1], sin_a)
        n.set(node.inputs[2], n.math("MULTIPLY", r, stretch))
        return node.outputs[0]

    streams = n.noise(polar(0.22), 2.6, 6.0, clock, 0.4)
    wisps = n.noise(polar(0.5), 9.0, 5.0, clock, 0.3)
    shape = n.math("ADD", n.math("MULTIPLY", n.ramp(streams, 0.36, 0.72), 0.75),
                   n.math("MULTIPLY", n.ramp(wisps, 0.35, 0.75), 0.25))
    fall = n.math("POWER", n.math("MAXIMUM", r, 0.98), -3.4)
    fade = n.ramp(r, CORONA_REACH * 0.96, CORONA_REACH * 0.35)
    glow = n.math("MULTIPLY", n.math("MULTIPLY", fall, fade),
                  n.math("ADD", 0.16, n.math("MULTIPLY", shape, 0.80)))

    # Prominences: arches of cool gas standing on parts of the limb.
    height = n.math("SUBTRACT", r, 1.0)
    where = n.ramp(n.noise(polar(0.0), 1.7, 2.0, 8.3), 0.55, 0.66)
    # Mostly radial threads, bent by the distortion into loops and veils.
    fibre = n.noise(polar(0.9), 13.0, 6.0, n.math("MULTIPLY", clock, 0.4), 1.1)
    veil = n.noise(polar(1.6), 4.0, 4.0, clock, 0.8)
    fibre = n.math("ADD", n.math("MULTIPLY", fibre, 0.6), n.math("MULTIPLY", veil, 0.4))
    reach = n.math("MULTIPLY", where, n.math("MULTIPLY", n.ramp(veil, 0.25, 0.75), 0.30))
    arch = n.math("MULTIPLY", n.ramp(fibre, 0.40, 0.62), n.math(
        "SUBTRACT", 1.0, n.math("DIVIDE", height, n.math("ADD", reach, 0.004)),
        clamp=True), clamp=True)
    arch = n.math("MULTIPLY", arch, n.ramp(height, -0.01, 0.005))

    colour = n.mix(n.ramp(r, 1.0, 1.9), (1.0, 0.34, 0.075, 1.0), (1.0, 0.56, 0.33, 1.0))
    colour = n.mix(n.math("MINIMUM", n.math("MULTIPLY", arch, 1.6), 1.0),
                   colour, (1.0, 0.10, 0.012, 1.0))
    emit = n.add("ShaderNodeEmission")
    n.set(emit.inputs["Color"], colour)
    n.set(emit.inputs["Strength"], n.math(
        "ADD", n.math("MULTIPLY", glow, 0.95), n.math("MULTIPLY", arch, 1.5)))
    add = n.add("ShaderNodeAddShader")
    n.set(add.inputs[0], n.add("ShaderNodeBsdfTransparent").outputs[0])
    n.set(add.inputs[1], emit.outputs[0])
    out = n.add("ShaderNodeOutputMaterial")
    n.set(out.inputs["Surface"], add.outputs[0])
    return mat


def build_real_sun(name: str, radius: float, location: tuple[float, float, float],
                   camera: Any) -> tuple[Any, Callable[[float], None]]:
    """Return the Sun object and a per-frame ``update(t_sec)``."""
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=128, ring_count=64, radius=radius, location=location)
    sun = bpy.context.active_object
    sun.name = name
    for poly in sun.data.polygons:
        poly.use_smooth = True
    sun.data.materials.append(_photosphere(radius))
    sun["pf_textured_hero"] = True

    bpy.ops.mesh.primitive_plane_add(size=2.0 * CORONA_REACH * radius)
    card = bpy.context.active_object
    card.name = f"{name}_corona"
    card.data.materials.append(_corona(radius))
    card.visible_shadow = False
    track = card.constraints.new("TRACK_TO")
    track.target = camera
    track.track_axis, track.up_axis = "TRACK_Z", "UP_Y"
    # Follow position only, so the Sun's own spin never tilts the card.
    follow = card.constraints.new("COPY_LOCATION")
    follow.target = sun
    card.constraints.move(1, 0)

    clocks = [o.data.materials[0].node_tree.nodes["SunClock"].outputs[0]
              for o in (sun, card)]

    def update(t_sec: float) -> None:
        for clock in clocks:
            clock.default_value = 0.035 * float(t_sec)

    update(0.0)
    return sun, update
