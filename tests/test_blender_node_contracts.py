"""ARCH-07 headless Blender node-graph contracts (C5, C6, H10).

These tests build the star-limb, black-hole photon-ring/disc, and
giant-elliptical halo graphs in Blender and inspect the resulting
nodes, links, socket defaults, and bound mesh attributes. They do
not render, so they do not need a GPU or Metal device.

Blender discovery order: ``BLENDER_BIN``, ``BLENDER``, ``blender`` on
``PATH``, then the standard macOS app locations. When no Blender is
installed the whole module skips cleanly; a configured but broken
Blender path fails instead of hiding behind a skip.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from blender_kit.materials import blackbody_rgb
from blender_kit.morphology import doppler_brightness

REPO = Path(__file__).resolve().parents[1]

_BLENDER_SCRIPT = r"""
import json
import math
import sys
from pathlib import Path

repo = Path(sys.argv[sys.argv.index("--") + 1])
output_path = Path(sys.argv[sys.argv.index("--") + 2])
sys.path.insert(0, str(repo))

import bpy

from blender_kit import materials as mat
from blender_kit import morphology as mo
from blender_kit.compat_53 import reset_scene


def jsonable(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    try:
        return [float(item) for item in value]
    except TypeError:
        return str(value)


def graph(material):
    nodes = []
    for node in material.node_tree.nodes:
        record = {
            "name": node.name,
            "type": node.type,
            "bl_idname": node.bl_idname,
            "inputs": [
                {
                    "name": socket.name,
                    "identifier": socket.identifier,
                    "type": socket.type,
                    "default": jsonable(
                        getattr(socket, "default_value", None)
                    ),
                    "links": [
                        {
                            "from_node": link.from_node.name,
                            "from_socket": link.from_socket.name,
                            "from_identifier": link.from_socket.identifier,
                        }
                        for link in socket.links
                    ],
                }
                for socket in node.inputs
            ],
            "outputs": [
                {
                    "name": socket.name,
                    "identifier": socket.identifier,
                    "type": socket.type,
                }
                for socket in node.outputs
            ],
        }
        for attr in (
            "operation",
            "use_clamp",
            "data_type",
            "blend_type",
            "attribute_name",
            "attribute_type",
            "layer_name",
        ):
            if hasattr(node, attr):
                record[attr] = jsonable(getattr(node, attr))
        if hasattr(node, "color_ramp"):
            record["color_ramp"] = [
                {
                    "position": float(element.position),
                    "color": [float(channel) for channel in element.color],
                }
                for element in node.color_ramp.elements
            ]
            record["color_ramp_interpolation"] = (
                node.color_ramp.interpolation
            )
        nodes.append(record)
    return {
        "name": material.name,
        "render_method": (
            getattr(material, "surface_render_method", None)
            or getattr(material, "blend_method", None)
        ),
        "nodes": nodes,
    }


def object_stats(obj, attribute_names=()):
    data = obj.data
    attributes = []
    if hasattr(data, "attributes"):
        attributes = [
            {
                "name": attr.name,
                "data_type": attr.data_type,
                "domain": attr.domain,
            }
            for attr in data.attributes
            if attr.name in attribute_names
        ]
    color_attributes = []
    if hasattr(data, "color_attributes"):
        color_attributes = [
            {
                "name": attr.name,
                "data_type": attr.data_type,
                "domain": attr.domain,
            }
            for attr in data.color_attributes
            if attr.name in attribute_names
        ]
    return {
        "name": obj.name,
        "type": obj.type,
        "rotation_euler": [float(value) for value in obj.rotation_euler],
        "scale": [float(value) for value in obj.scale],
        "dimensions": [float(value) for value in obj.dimensions],
        "materials": [
            material.name if material is not None else None
            for material in getattr(data, "materials", [])
        ],
        "attributes": attributes,
        "color_attributes": color_attributes,
        "bound_box": [
            [float(value) for value in corner] for corner in obj.bound_box
        ],
    }


reset_scene()

star_surface = mat.make_star_surface_material(
    "ARCH07StarSurface",
    teff_k=6500.0,
    u1=0.31,
    u2=0.17,
    strength=7.25,
    granulation_contrast=0.22,
    granulation_scale=9.0,
    limb_teff_factor=0.80,
)
star_morphology = mo.build_star_material(
    6500.0,
    "ARCH07MorphologyStar",
    strength=7.25,
    granulation_contrast=0.22,
    granulation_scale=9.0,
)
bh_lens = mat.make_black_hole_lens_material("ARCH07BlackHoleLens")
accretion_disc = mat.make_accretion_disc_material(
    "ARCH07AccretionDisc", strength_scale=1.7
)
black_hole = mo.build_black_hole(
    "ARCH07BlackHole",
    rs_units=2.0,
    beta=0.55,
    tilt_deg=63.0,
    disc_strength=1.35,
    include_jets=False,
    include_dust_torus=False,
)
elliptical = mo.build_giant_elliptical_cd(
    "ARCH07Elliptical", radius=2.5, n_points=64, seed=11
)
elliptical_halo = bpy.data.objects["ARCH07Elliptical_halo"]

bpy.context.view_layer.update()

ring = black_hole["photon_ring"]
doppler_values = [
    float(item.color[0])
    for item in ring.data.color_attributes["doppler"].data
]
disc = black_hole["accretion_disc"]
disc_radii = [
    math.hypot(float(vertex.co.x), float(vertex.co.y))
    for vertex in disc.data.vertices
]

payload = {
    "blender_version": bpy.app.version_string,
    "graphs": {
        "star_surface": graph(star_surface),
        "star_morphology": graph(star_morphology),
        "bh_lens": graph(bh_lens),
        "accretion_disc": graph(accretion_disc),
        "bh_shadow": graph(black_hole["shadow"].data.materials[0]),
        "bh_photon_ring": graph(ring.data.materials[0]),
        "bh_accretion_disc": graph(disc.data.materials[0]),
        "elliptical_halo": graph(elliptical_halo.data.materials[0]),
    },
    "black_hole": {
        "keys": sorted(black_hole),
        "shadow": object_stats(black_hole["shadow"]),
        "photon_ring": object_stats(ring, {"doppler"}),
        "accretion_disc": object_stats(
            disc, {"disc_color", "disc_strength", "disc_alpha"}
        ),
        "ring_doppler": {
            "count": len(doppler_values),
            "min": min(doppler_values),
            "max": max(doppler_values),
        },
        "disc_geometry": {
            "vertices": len(disc.data.vertices),
            "faces": len(disc.data.polygons),
            "radius_min": min(disc_radii),
            "radius_max": max(disc_radii),
        },
    },
    "elliptical": {
        "returned_name": elliptical.name,
        "halo": object_stats(elliptical_halo),
    },
}

output_path.write_text(json.dumps(payload), encoding="utf-8")
print("ARCH07_NODE_CONTRACTS_OK", bpy.app.version_string)
"""


def _find_blender() -> str | None:
    for variable in ("BLENDER_BIN", "BLENDER"):
        configured = os.environ.get(variable)
        if not configured:
            continue
        candidate = Path(configured).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(configured)
        if found is not None:
            return found
        if "/" in configured or "\\" in configured:
            pytest.fail(
                f"{variable}={configured!r} does not point to an "
                "executable Blender binary"
            )
        # A bare command name that is not on PATH (for example the
        # Makefile default BLENDER=blender on a Mac) falls through to
        # the standard app locations below.

    for command in ("blender", "Blender"):
        found = shutil.which(command)
        if found is not None:
            return found

    for candidate in (
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
        Path("/usr/local/bin/blender"),
        Path("/opt/homebrew/bin/blender"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


@pytest.fixture(scope="module")
def blender_contracts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    blender = _find_blender()
    if blender is None:
        pytest.skip(
            "Blender is not installed or not discoverable; set BLENDER_BIN "
            "to run the ARCH-07 node-graph contracts"
        )

    work_dir = tmp_path_factory.mktemp("arch07-blender-node-contracts")
    script_path = work_dir / "collect_node_contracts.py"
    output_path = work_dir / "node_contracts.json"
    script_path.write_text(_BLENDER_SCRIPT, encoding="utf-8")

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            [
                blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python-use-system-env",
                "--python",
                str(script_path),
                "--",
                str(REPO),
                str(output_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
            env=env,
        )
    except OSError as exc:
        pytest.fail(f"could not launch Blender at {blender!r}: {exc}")
    except subprocess.TimeoutExpired as exc:
        output = "\n".join(
            part.decode("utf-8", "replace") if isinstance(part, bytes) else part
            for part in (exc.stdout or "", exc.stderr or "")
        )
        pytest.fail(
            f"Blender node-contract collection timed out after 180s:\n"
            f"{output[-4000:]}"
        )

    if proc.returncode != 0 or not output_path.is_file():
        pytest.fail(
            "Blender node-contract collection failed "
            f"(exit {proc.returncode}):\n"
            f"{(proc.stdout + chr(10) + proc.stderr)[-8000:]}"
        )
    return json.loads(output_path.read_text(encoding="utf-8"))


def _nodes(
    graph: dict[str, Any], node_type: str | None = None
) -> list[dict[str, Any]]:
    nodes = graph["nodes"]
    if node_type is None:
        return nodes
    return [node for node in nodes if node["type"] == node_type]


def _only(graph: dict[str, Any], node_type: str) -> dict[str, Any]:
    matches = _nodes(graph, node_type)
    assert len(matches) == 1, (
        f"{graph['name']}: expected one {node_type} node, "
        f"found {[node['name'] for node in matches]}"
    )
    return matches[0]


def _node_named(graph: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [node for node in graph["nodes"] if node["name"] == name]
    assert len(matches) == 1, f"{graph['name']}: node {name!r} not unique"
    return matches[0]


def _input(node: dict[str, Any], key: str | int) -> dict[str, Any]:
    if isinstance(key, int):
        return node["inputs"][key]
    matches = [
        socket for socket in node["inputs"] if socket["identifier"] == key
    ]
    assert len(matches) == 1, (
        f"{node['name']}: expected one input {key!r}, found {len(matches)}"
    )
    return matches[0]


def _default(node: dict[str, Any], key: str | int) -> Any:
    return _input(node, key)["default"]


def _source(
    graph: dict[str, Any], node: dict[str, Any], key: str | int
) -> tuple[dict[str, Any], str]:
    links = _input(node, key)["links"]
    assert len(links) == 1, (
        f"{graph['name']}: {node['name']} input {key!r} should have "
        f"one link, found {links}"
    )
    link = links[0]
    return _node_named(graph, link["from_node"]), link["from_identifier"]


def _assert_source(
    graph: dict[str, Any],
    node: dict[str, Any],
    key: str | int,
    expected_node: dict[str, Any],
    expected_identifier: str | None = None,
) -> None:
    source, identifier = _source(graph, node, key)
    assert source["name"] == expected_node["name"]
    if expected_identifier is not None:
        assert identifier == expected_identifier


def _assert_unlinked(node: dict[str, Any], key: str | int) -> None:
    assert _input(node, key)["links"] == []


def _assert_counts(graph: dict[str, Any], expected: dict[str, int]) -> None:
    assert Counter(node["type"] for node in graph["nodes"]) == Counter(expected)


def _assert_math(
    node: dict[str, Any], operation: str, *, clamp: bool | None = None
) -> None:
    assert node["type"] == "MATH"
    assert node["operation"] == operation
    if clamp is not None:
        assert node["use_clamp"] is clamp


def _assert_emission_output(
    graph: dict[str, Any], emission: dict[str, Any]
) -> None:
    output = _only(graph, "OUTPUT_MATERIAL")
    _assert_source(graph, output, "Surface", emission, "Emission")


def _assert_transparent_emission_mix(
    graph: dict[str, Any],
    emission: dict[str, Any],
    mix: dict[str, Any],
) -> None:
    transparent = _only(graph, "BSDF_TRANSPARENT")
    # Mix Shader order is part of the contract: transparent is the
    # base and emission is added only where the factor allows it.
    _assert_source(graph, mix, "Shader", transparent, "BSDF")
    _assert_source(graph, mix, "Shader_001", emission, "Emission")
    output = _only(graph, "OUTPUT_MATERIAL")
    _assert_source(graph, output, "Surface", mix, "Shader")


def _assert_star_tint(
    graph: dict[str, Any], *, limb_teff_factor: float
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    layer = _only(graph, "LAYER_WEIGHT")
    emission = _only(graph, "EMISSION")
    tint_mix = _only(graph, "MIX")

    assert _default(layer, "Blend") == pytest.approx(0.5)
    _assert_unlinked(layer, "Normal")
    assert tint_mix["data_type"] == "RGBA"
    assert _default(tint_mix, "A_Color") == pytest.approx(
        [*blackbody_rgb(6500.0), 1.0], abs=1e-6
    )
    assert _default(tint_mix, "B_Color") == pytest.approx(
        [*blackbody_rgb(6500.0 * limb_teff_factor), 1.0], abs=1e-6
    )

    tint_factor, identifier = _source(graph, tint_mix, "Factor_Float")
    assert identifier == "Value"
    _assert_math(tint_factor, "MULTIPLY", clamp=True)
    assert _default(tint_factor, "Value_001") == pytest.approx(0.85)
    _assert_source(graph, tint_factor, "Value", layer, "Facing")

    _assert_source(graph, emission, "Color", tint_mix, "Result_Color")
    _assert_emission_output(graph, emission)
    return layer, emission, tint_mix


def test_star_surface_limb_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    graph = blender_contracts["graphs"]["star_surface"]
    assert graph["name"] == "ARCH07StarSurface"
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "EMISSION": 1,
            "MIX": 1,
            "LAYER_WEIGHT": 1,
            "TEX_COORD": 1,
            "TEX_NOISE": 1,
            "TEX_VORONOI": 1,
            "MATH": 12,
        },
    )
    layer, emission, _ = _assert_star_tint(graph, limb_teff_factor=0.80)

    # Quadratic limb term: 1 - (u1 * x + u2 * x^2), x = Layer Facing.
    final, _ = _source(graph, emission, "Strength")
    _assert_math(final, "MULTIPLY", clamp=False)
    strength_scale, _ = _source(graph, final, "Value")
    granulation, _ = _source(graph, final, "Value_001")

    _assert_math(strength_scale, "MULTIPLY", clamp=False)
    assert _default(strength_scale, "Value_001") == pytest.approx(7.25)
    limb, _ = _source(graph, strength_scale, "Value")
    _assert_math(limb, "SUBTRACT", clamp=True)
    assert _default(limb, "Value") == pytest.approx(1.0)
    _assert_unlinked(limb, "Value")

    total, _ = _source(graph, limb, "Value_001")
    _assert_math(total, "ADD", clamp=False)
    linear_term, _ = _source(graph, total, "Value")
    quadratic_term, _ = _source(graph, total, "Value_001")

    _assert_math(linear_term, "MULTIPLY", clamp=False)
    assert _default(linear_term, "Value_001") == pytest.approx(0.31)
    _assert_source(graph, linear_term, "Value", layer, "Facing")

    _assert_math(quadratic_term, "MULTIPLY", clamp=False)
    assert _default(quadratic_term, "Value_001") == pytest.approx(0.17)
    facing_squared, _ = _source(graph, quadratic_term, "Value")
    _assert_math(facing_squared, "MULTIPLY", clamp=False)
    _assert_source(graph, facing_squared, "Value", layer, "Facing")
    _assert_source(graph, facing_squared, "Value_001", layer, "Facing")

    # Granulation stays in object space and combines noise with the
    # inverted Voronoi distance before scaling emission strength.
    _assert_math(granulation, "MULTIPLY_ADD", clamp=False)
    assert _default(granulation, "Value_001") == pytest.approx(0.44)
    assert _default(granulation, "Value_002") == pytest.approx(0.78)
    granulation_mix, _ = _source(graph, granulation, "Value")
    _assert_math(granulation_mix, "MULTIPLY_ADD", clamp=True)
    assert _default(granulation_mix, "Value_001") == pytest.approx(0.65)

    noise = _only(graph, "TEX_NOISE")
    voronoi = _only(graph, "TEX_VORONOI")
    tex_coord = _only(graph, "TEX_COORD")
    _assert_source(graph, granulation_mix, "Value", noise, "Fac")
    _assert_source(graph, noise, "Vector", tex_coord, "Object")
    _assert_source(graph, voronoi, "Vector", tex_coord, "Object")
    assert _default(noise, "Scale") == pytest.approx(9.0)
    assert _default(noise, "Detail") == pytest.approx(5.0)
    assert _default(noise, "Roughness") == pytest.approx(0.65)
    assert _default(voronoi, "Scale") == pytest.approx(6.3)

    cell_term, _ = _source(graph, granulation_mix, "Value_002")
    _assert_math(cell_term, "MULTIPLY", clamp=False)
    assert _default(cell_term, "Value_001") == pytest.approx(0.35)
    cell, _ = _source(graph, cell_term, "Value")
    _assert_math(cell, "SUBTRACT", clamp=True)
    assert _default(cell, "Value") == pytest.approx(1.0)
    _assert_unlinked(cell, "Value")
    _assert_source(graph, cell, "Value_001", voronoi, "Distance")


def test_morphology_star_limb_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    graph = blender_contracts["graphs"]["star_morphology"]
    assert graph["name"] == "ARCH07MorphologyStar_mat"
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "EMISSION": 1,
            "MIX": 1,
            "LAYER_WEIGHT": 1,
            "TEX_COORD": 1,
            "TEX_NOISE": 1,
            "MATH": 4,
        },
    )
    assert _nodes(graph, "VALTORGB") == []
    layer, emission, _ = _assert_star_tint(graph, limb_teff_factor=0.82)

    final, _ = _source(graph, emission, "Strength")
    _assert_math(final, "MULTIPLY", clamp=False)
    limb, _ = _source(graph, final, "Value")
    granulation, _ = _source(graph, final, "Value_001")

    # The HDR limb term must not clamp to [0, 1]: centre is the full
    # strength and the limb is 0.34 * strength.
    _assert_math(limb, "MULTIPLY_ADD", clamp=False)
    assert _default(limb, "Value_001") == pytest.approx(-0.66 * 7.25)
    assert _default(limb, "Value_002") == pytest.approx(7.25)
    _assert_source(graph, limb, "Value", layer, "Facing")

    _assert_math(granulation, "MULTIPLY_ADD", clamp=False)
    assert _default(granulation, "Value_001") == pytest.approx(0.44)
    assert _default(granulation, "Value_002") == pytest.approx(0.78)
    noise = _only(graph, "TEX_NOISE")
    tex_coord = _only(graph, "TEX_COORD")
    _assert_source(graph, granulation, "Value", noise, "Fac")
    _assert_source(graph, noise, "Vector", tex_coord, "Object")
    assert _default(noise, "Scale") == pytest.approx(9.0)
    assert _default(noise, "Detail") == pytest.approx(5.0)


def test_black_hole_lens_photon_ring_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    graph = blender_contracts["graphs"]["bh_lens"]
    assert graph["name"] == "ARCH07BlackHoleLens"
    assert graph["render_method"] in {"BLENDED", "BLEND"}
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "TEX_COORD": 1,
            "SEPXYZ": 1,
            "VALTORGB": 1,
            "EMISSION": 1,
            "BSDF_TRANSPARENT": 1,
            "MIX_SHADER": 1,
            "MATH": 7,
        },
    )

    ramp = _only(graph, "VALTORGB")
    assert ramp["color_ramp_interpolation"] == "LINEAR"
    stops = sorted(ramp["color_ramp"], key=lambda stop: stop["position"])
    assert [stop["position"] for stop in stops] == pytest.approx(
        [0.0, 0.80, 0.90, 0.97, 1.0], abs=1e-6
    )
    expected_colors = [
        [0.0, 0.0, 0.0, 1.0],  # shadow
        [0.0, 0.0, 0.0, 1.0],  # shadow edge
        [1.0, 0.95, 0.85, 1.0],  # photon ring
        [0.55, 0.40, 0.25, 0.45],  # fading halo
        [0.0, 0.0, 0.0, 0.0],  # transparent edge
    ]
    for stop, expected_color in zip(stops, expected_colors, strict=True):
        assert stop["color"] == pytest.approx(expected_color, abs=1e-6)

    # Generated coordinates keep the ramp fractions independent of
    # the disc object's scene radius.
    radius, _ = _source(graph, ramp, "Fac")
    _assert_math(radius, "MULTIPLY", clamp=True)
    assert _default(radius, "Value_001") == pytest.approx(2.0)
    root, _ = _source(graph, radius, "Value")
    _assert_math(root, "SQRT", clamp=False)
    length_squared, _ = _source(graph, root, "Value")
    _assert_math(length_squared, "ADD", clamp=False)

    squares = [
        _source(graph, length_squared, key)[0]
        for key in ("Value", "Value_001")
    ]
    offsets = []
    for square in squares:
        _assert_math(square, "MULTIPLY", clamp=False)
        first, _ = _source(graph, square, "Value")
        second, _ = _source(graph, square, "Value_001")
        assert first["name"] == second["name"]
        offsets.append(first)

    separate = _only(graph, "SEPXYZ")
    tex_coord = _only(graph, "TEX_COORD")
    _assert_source(graph, separate, "Vector", tex_coord, "Generated")
    offset_axes = set()
    for offset in offsets:
        _assert_math(offset, "SUBTRACT", clamp=False)
        assert _default(offset, "Value_001") == pytest.approx(0.5)
        _assert_unlinked(offset, "Value_001")
        source, identifier = _source(graph, offset, "Value")
        assert source["name"] == separate["name"]
        offset_axes.add(identifier)
    assert offset_axes == {"X", "Y"}

    emission = _only(graph, "EMISSION")
    mix = _only(graph, "MIX_SHADER")
    assert _default(emission, "Strength") == pytest.approx(3.0)
    _assert_unlinked(emission, "Strength")
    _assert_source(graph, emission, "Color", ramp, "Color")
    _assert_source(graph, mix, "Fac", ramp, "Alpha")
    _assert_transparent_emission_mix(graph, emission, mix)


def _assert_accretion_disc_graph(
    graph: dict[str, Any], *, strength_scale: float
) -> None:
    assert graph["render_method"] in {"BLENDED", "BLEND"}
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "ATTRIBUTE": 3,
            "EMISSION": 1,
            "BSDF_TRANSPARENT": 1,
            "MIX_SHADER": 1,
            "MATH": 1,
        },
    )
    attributes = {
        node["attribute_name"]: node for node in _nodes(graph, "ATTRIBUTE")
    }
    assert set(attributes) == {"disc_color", "disc_strength", "disc_alpha"}
    assert {
        node["attribute_type"] for node in attributes.values()
    } == {"GEOMETRY"}

    emission = _only(graph, "EMISSION")
    mix = _only(graph, "MIX_SHADER")
    _assert_source(
        graph, emission, "Color", attributes["disc_color"], "Color"
    )

    strength, _ = _source(graph, emission, "Strength")
    _assert_math(strength, "MULTIPLY", clamp=False)
    assert _default(strength, "Value_001") == pytest.approx(strength_scale)
    _assert_source(
        graph, strength, "Value", attributes["disc_strength"], "Fac"
    )
    _assert_source(graph, mix, "Fac", attributes["disc_alpha"], "Fac")
    _assert_transparent_emission_mix(graph, emission, mix)


def test_accretion_disc_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    direct = blender_contracts["graphs"]["accretion_disc"]
    assert direct["name"] == "ARCH07AccretionDisc"
    _assert_accretion_disc_graph(direct, strength_scale=1.7)

    built = blender_contracts["graphs"]["bh_accretion_disc"]
    assert built["name"] == "ARCH07BlackHole_disc_mat"
    _assert_accretion_disc_graph(built, strength_scale=1.0)

    black_hole = blender_contracts["black_hole"]
    disc = black_hole["accretion_disc"]
    assert disc["name"] == "ARCH07BlackHole_accretion_disc"
    assert disc["materials"] == ["ARCH07BlackHole_disc_mat"]
    assert disc["rotation_euler"] == pytest.approx(
        [math.radians(63.0), 0.0, 0.0], abs=1e-6
    )
    assert {
        (attr["name"], attr["data_type"], attr["domain"])
        for attr in disc["attributes"]
    } == {
        ("disc_color", "FLOAT_COLOR", "POINT"),
        ("disc_strength", "FLOAT", "POINT"),
        ("disc_alpha", "FLOAT", "POINT"),
    }
    geometry = black_hole["disc_geometry"]
    assert geometry["vertices"] == 256 * 20
    assert geometry["faces"] == 256 * 19
    # rs_units=2: the annulus runs from the 3 r_s ISCO to 4.5 r_s.
    assert geometry["radius_min"] == pytest.approx(6.0, abs=1e-5)
    assert geometry["radius_max"] == pytest.approx(9.0, abs=1e-5)


def test_black_hole_shadow_and_photon_ring_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    black_hole = blender_contracts["black_hole"]
    assert set(black_hole["keys"]) == {
        "shadow",
        "photon_ring",
        "accretion_disc",
        "lensing_arch_upper",
        "lensing_arch_lower",
    }

    shadow = black_hole["shadow"]
    assert shadow["name"] == "ARCH07BlackHole_shadow"
    assert shadow["materials"] == ["ARCH07BlackHole_shadow_mat"]
    shadow_radius = 3.0 * math.sqrt(3.0)  # 2.598 r_s at rs_units=2
    assert shadow["dimensions"] == pytest.approx(
        [2.0 * shadow_radius] * 3, abs=1e-4
    )
    shadow_graph = blender_contracts["graphs"]["bh_shadow"]
    _assert_counts(
        shadow_graph, {"OUTPUT_MATERIAL": 1, "EMISSION": 1}
    )
    shadow_emission = _only(shadow_graph, "EMISSION")
    assert _default(shadow_emission, "Color") == pytest.approx(
        [0.0, 0.0, 0.0, 1.0], abs=1e-6
    )
    assert _default(shadow_emission, "Strength") == pytest.approx(0.0)
    _assert_unlinked(shadow_emission, "Color")
    _assert_unlinked(shadow_emission, "Strength")
    _assert_emission_output(shadow_graph, shadow_emission)

    ring = black_hole["photon_ring"]
    assert ring["name"] == "ARCH07BlackHole_photon_ring"
    assert ring["materials"] == ["ARCH07BlackHole_ring_mat"]
    assert ring["rotation_euler"] == pytest.approx(
        [math.radians(63.0), 0.0, 0.0], abs=1e-6
    )
    assert ring["color_attributes"] == [
        {"name": "doppler", "data_type": "FLOAT_COLOR", "domain": "POINT"}
    ]
    bound_box = ring["bound_box"]
    assert max(corner[0] for corner in bound_box) == pytest.approx(
        shadow_radius + 0.11, abs=1e-5
    )
    assert max(corner[1] for corner in bound_box) == pytest.approx(
        shadow_radius + 0.11, abs=1e-5
    )
    assert max(corner[2] for corner in bound_box) == pytest.approx(
        0.11, abs=1e-5
    )
    doppler = black_hole["ring_doppler"]
    assert doppler["count"] == 256 * 12
    assert doppler["max"] == pytest.approx(1.0, abs=1e-6)
    assert doppler["min"] == pytest.approx(
        doppler_brightness(math.pi, 0.55)
        / doppler_brightness(0.0, 0.55),
        abs=1e-6,
    )

    graph = blender_contracts["graphs"]["bh_photon_ring"]
    assert graph["name"] == "ARCH07BlackHole_ring_mat"
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "EMISSION": 1,
            "VERTEX_COLOR": 1,
            "MATH": 1,
        },
    )
    vertex_color = _only(graph, "VERTEX_COLOR")
    assert vertex_color["layer_name"] == "doppler"
    emission = _only(graph, "EMISSION")
    assert _default(emission, "Color") == pytest.approx(
        [1.0, 0.78, 0.48, 1.0], abs=1e-6
    )
    _assert_unlinked(emission, "Color")

    strength, _ = _source(graph, emission, "Strength")
    _assert_math(strength, "MULTIPLY", clamp=False)
    # disc_strength=1.35; the linked vertex colour replaces the
    # emission default, so the 6x HDR scale must live in this node.
    assert _default(strength, "Value_001") == pytest.approx(6.0 * 1.35)
    _assert_source(graph, strength, "Value", vertex_color, "Color")
    _assert_emission_output(graph, emission)


def test_giant_elliptical_halo_graph_contract(
    blender_contracts: dict[str, Any],
) -> None:
    elliptical = blender_contracts["elliptical"]
    assert elliptical["returned_name"] == "ARCH07Elliptical"
    halo = elliptical["halo"]
    assert halo["name"] == "ARCH07Elliptical_halo"
    assert halo["materials"] == ["ARCH07Elliptical_halo_mat"]
    assert halo["scale"] == pytest.approx([1.0, 1.0, 0.72], abs=1e-6)
    assert halo["dimensions"] == pytest.approx(
        [5.0, 5.0, 3.6], abs=1e-4
    )

    graph = blender_contracts["graphs"]["elliptical_halo"]
    assert graph["name"] == "ARCH07Elliptical_halo_mat"
    assert graph["render_method"] in {"BLENDED", "BLEND"}
    _assert_counts(
        graph,
        {
            "OUTPUT_MATERIAL": 1,
            "EMISSION": 1,
            "BSDF_TRANSPARENT": 1,
            "MIX_SHADER": 1,
        },
    )
    emission = _only(graph, "EMISSION")
    mix = _only(graph, "MIX_SHADER")
    assert _default(emission, "Color") == pytest.approx(
        [0.55, 0.38, 0.18, 1.0], abs=1e-6
    )
    # Glow shell shared with other galaxy morphologies;
    # strength raised for ladder occupancy (galaxy 2.1%).
    assert _default(emission, "Strength") == pytest.approx(0.10)
    _assert_unlinked(emission, "Color")
    _assert_unlinked(emission, "Strength")

    # The halo is a 12% veil over transparency, not an opaque shell
    # hiding the Sersic point cloud.
    assert _default(mix, "Fac") == pytest.approx(0.18)
    _assert_unlinked(mix, "Fac")
    _assert_transparent_emission_mix(graph, emission, mix)
