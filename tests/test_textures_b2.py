"""Phase 1 Proposal B2 tests: texture integrity, checksums, and Blender material wiring."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from blender_kit.materials import PLANET_AUX_TEXTURES, PLANET_TEXTURES
from tests.blender_env import require_blender_ok

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
TEX_DIR = DATA_DIR / "textures"

B2_EXPECTED_FILES = [
    "2k_moon.jpg",
    "2k_moon_normal.png",
    "2k_io.jpg",
    "2k_europa.jpg",
    "2k_ganymede.jpg",
    "2k_callisto.jpg",
    "2k_titan.jpg",
    "2k_enceladus.jpg",
    "2k_phobos.jpg",
    "2k_pluto.jpg",
    "2k_charon.jpg",
    "2k_ceres.jpg",
    "2k_venus_atmosphere.jpg",
    "2k_earth_clouds.jpg",
    "2k_earth_nightmap.jpg",
    "2k_earth_specular_map.png",
    "2k_earth_normal_map.png",
    "2k_mars_normal.png",
    "2k_mercury_normal.png",
    "2k_saturn_ring_radial.png",
    "2k_uranus_ring_radial.png",
]


def test_b2_textures_exist_and_checksums_pass() -> None:
    checksums = {}
    for line in (DATA_DIR / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        checksums[rel] = digest

    for fname in B2_EXPECTED_FILES:
        path = TEX_DIR / fname
        assert path.exists(), f"Missing B2 texture: {path}"
        rel = f"textures/{fname}"
        assert rel in checksums, f"Missing SHA-256 entry for {rel}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == checksums[rel], f"SHA-256 mismatch for {rel}"

        with Image.open(path) as img:
            arr = np.asarray(img)
        if fname.endswith("_radial.png"):
            assert img.size == (2048, 64)
            assert img.mode == "RGBA"
            assert float(np.std(arr[..., 3])) > 10.0
        else:
            assert img.size == (2048, 1024)
            assert float(np.std(arr)) > 5.0


def test_b2_texture_registry_covers_moons_and_aux() -> None:
    for body in (
        "Moon",
        "Io",
        "Europa",
        "Ganymede",
        "Callisto",
        "Titan",
        "Enceladus",
        "Phobos",
        "Pluto",
        "Charon",
        "Ceres",
    ):
        assert body in PLANET_TEXTURES
        assert (TEX_DIR / PLANET_TEXTURES[body]).exists()

    assert PLANET_TEXTURES["Venus"] == "2k_venus_atmosphere.jpg"
    assert PLANET_AUX_TEXTURES["Venus"]["surface"] == "2k_venus_surface.jpg"
    assert PLANET_AUX_TEXTURES["Saturn"]["ring"] == "2k_saturn_ring_radial.png"
    assert PLANET_AUX_TEXTURES["Uranus"]["ring"] == "2k_uranus_ring_radial.png"
    assert PLANET_AUX_TEXTURES["Moon"]["normal"] == "2k_moon_normal.png"


def test_blender_headless_moon_and_rings_render_textured(tmp_path: Path) -> None:
    """Render Moon + Uranus + Venus clouds in headless Blender and verify Moon is textured."""
    out_png = tmp_path / "moon_check.png"
    script_path = tmp_path / "check_b2_blender.py"
    script_path.write_text(
        f"""import sys
sys.path.insert(0, {str(REPO_ROOT)!r})

import bpy
from blender_kit.compat_53 import configure_eevee_render, reset_scene, setup_observatory_world
from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.materials import (
    make_hero_planet,
    make_moon_material,
    make_planet_pbr_material,
    PLANET_TEXTURES,
)

scene = reset_scene()
configure_eevee_render(scene, width=320, height=320, samples=4)
setup_observatory_world(scene, bg_hex="#05070B")

# Instantiate materials for all registered bodies + rings to validate node wiring.
for name in PLANET_TEXTURES:
    mat = make_planet_pbr_material(name)
    assert mat is not None

uranus = make_hero_planet("Uranus", radius=0.5, location=(-4.0, 0.0, 0.0))
assert any(c.name == "Uranus_Ring" for c in scene.collection.objects)
saturn = make_hero_planet("Saturn", radius=0.5, location=(4.0, 0.0, 0.0))
assert any(c.name == "Saturn_Ring" for c in scene.collection.objects)

# Render Moon hero close-up using make_moon_material("Moon")
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.2, location=(0.0, 0.0, 0.0))
moon_obj = bpy.context.active_object
moon_obj.name = "HeroMoon"
for poly in moon_obj.data.polygons:
    poly.use_smooth = True
moon_mat = make_moon_material("Moon")
moon_obj.data.materials.append(moon_mat)

# Confirm Moon material actually has an image texture node (not flat albedo)
img_nodes = [n for n in moon_mat.node_tree.nodes if n.type == "TEX_IMAGE"]
assert len(img_nodes) >= 2, f"Expected albedo + normal TEX_IMAGE nodes, got {{len(img_nodes)}}"

sun_data = bpy.data.lights.new("KeySun", type="SUN")
sun_data.energy = 3.5
sun_obj = bpy.data.objects.new("KeySun", sun_data)
scene.collection.objects.link(sun_obj)
sun_obj.rotation_euler = (0.8, 0.2, -0.6)

cam = create_camera(scene, lens_mm=50.0)
apply_camera_pose(cam, (0.0, -4.2, 0.0), (0.0, 0.0, 0.0))

scene.render.filepath = {str(out_png)!r}
bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, "Blender B2 check")
    assert out_png.exists()

    img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    # Moon disc center crop should have clear textured surface detail (not uniform hex sphere).
    center_crop = img[90:230, 90:230]
    assert float(np.std(center_crop)) > 12.0
