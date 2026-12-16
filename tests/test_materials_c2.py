"""Phase 2 proposal C2: limb-darkening, regolith, rim and lens shaders."""

from __future__ import annotations

import subprocess
from pathlib import Path

from blender_kit.materials import blackbody_rgb

REPO = Path(__file__).resolve().parents[1]


def test_blackbody_tint_ordering() -> None:
    cool = blackbody_rgb(3000.0)
    sun = blackbody_rgb(5778.0)
    hot = blackbody_rgb(10000.0)
    assert cool[0] > cool[1] > cool[2]  # orange-red
    assert sun[0] >= sun[1] >= sun[2]  # warm white
    assert hot[2] >= hot[0]  # blue-white: blue channel catches up
    for rgb in (cool, sun, hot):
        assert all(0.0 <= c <= 1.0 for c in rgb)


def test_blender_c2_materials_node_graphs(tmp_path: Path) -> None:
    script = tmp_path / "check_c2.py"
    out_txt = tmp_path / "c2.txt"
    script.write_text(
        f"""
import sys
sys.path.insert(0, {str(REPO)!r})
import bpy
from blender_kit.compat_53 import reset_scene
from blender_kit.materials import (
    make_atmosphere_rim_material,
    make_black_hole_lens_material,
    make_regolith_material,
    make_star_surface_material,
)

reset_scene()

def types(mat):
    return sorted({{n.type for n in mat.node_tree.nodes}})

star = make_star_surface_material("Star", teff_k=5778.0)
reg = make_regolith_material("Regolith")
rim = make_atmosphere_rim_material("Rim")
lens = make_black_hole_lens_material("Lens")

lines = [
    "LAYER_WEIGHT" in str(types(star)) and "EMISSION" in str(types(star)) and "TEX_NOISE" in str(types(star)),
    "BSDF_DIFFUSE" in str(types(reg)),
    ("LAYER_WEIGHT" in str(types(rim)) or "FRESNEL" in str(types(rim))) and "EMISSION" in str(types(rim)),
    "VALTORGB" in str(types(lens)) and "TEX_COORD" in str(types(lens)) and "EMISSION" in str(types(lens)),
]
with open({str(out_txt)!r}, "w") as fh:
    fh.write(",".join("1" if v else "0" for v in lines))
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender C2 check failed:\n{proc.stdout}\n{proc.stderr}"
    assert out_txt.read_text() == "1,1,1,1"


def test_blender_c2_eevee_pixel_renders(tmp_path: Path) -> None:
    """Render actual EEVEE frames for all C2 Option 3B shaders and assert pixel physics."""
    import json
    import numpy as np
    from PIL import Image

    script = tmp_path / "render_c2_pixels.py"
    out_json = tmp_path / "c2_pixels.json"
    script.write_text(
        f"""
import json, math, sys
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
import bpy
from blender_kit.compat_53 import configure_eevee_render, reset_scene, setup_observatory_world
from blender_kit.materials import (
    _build_planetary_ring_object,
    default_textures_dir,
    make_atmosphere_rim_material,
    make_black_hole_lens_material,
    make_hero_planet,
    make_regolith_material,
    make_saturn_ring_material,
    make_star_surface_material,
)

out_dir = Path({str(tmp_path)!r})

def setup_ortho_scene(scale=2.4):
    scene = reset_scene()
    configure_eevee_render(scene, width=96, height=96, samples=4, fps=30)
    setup_observatory_world(scene, bg_hex="#000000")
    scene.view_settings.view_transform = "Standard"
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = scale
    cam = bpy.data.objects.new("Cam", cam_d)
    cam.location = (0.0, 0.0, 5.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene

# 1. Star limb darkening: center > limb
scene = setup_ortho_scene(2.4)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0, location=(0.0, 0.0, 0.0))
star_obj = bpy.context.active_object
for p in star_obj.data.polygons: p.use_smooth = True
star_obj.data.materials.append(make_star_surface_material("Star", teff_k=5778.0, strength=0.6))
scene.render.filepath = str(out_dir / "star.png")
bpy.ops.render.render(write_still=True)

# 2. Atmosphere rim: center == 0, limb > 0
scene = setup_ortho_scene(2.4)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0, location=(0.0, 0.0, 0.0))
rim_obj = bpy.context.active_object
for p in rim_obj.data.polygons: p.use_smooth = True
rim_obj.data.materials.append(make_atmosphere_rim_material("Rim", color_hex="#4CC9F0", power=3.0, strength=1.5))
scene.render.filepath = str(out_dir / "rim.png")
bpy.ops.render.render(write_still=True)

# 3. Black hole lens disc: r < 0.84 dark black shadow, circular photon ring at r = 0.90
scene = setup_ortho_scene(2.4)
bpy.ops.mesh.primitive_circle_add(vertices=128, radius=1.0, fill_type="NGON", location=(0.0, 0.0, 0.0))
bh_obj = bpy.context.active_object
bh_obj.data.materials.append(make_black_hole_lens_material("Lens"))
scene.render.filepath = str(out_dir / "bh.png")
bpy.ops.render.render(write_still=True)

# 4. Ring planet-umbra shadow masking: sun at +X, shadow behind planet along -X
scene = setup_ortho_scene(5.2)
ring_mat = make_saturn_ring_material(sun_direction=(1.0, 0.0, 0.0), planet_radius=1.0, ambient_emission=0.35)
ring_obj = _build_planetary_ring_object("Ring", 1.2, 2.35, ring_mat, segments=96)
ldata = bpy.data.lights.new("Sun", type="SUN")
ldata.energy = 2.0
lobj = bpy.data.objects.new("Sun", ldata)
lobj.rotation_euler = (0.0, math.pi / 2.0, 0.0)
scene.collection.objects.link(lobj)
scene.render.filepath = str(out_dir / "ring.png")
bpy.ops.render.render(write_still=True)

# 5. Regolith textured + InsolationFactor modulation + surface_style wiring check
tex_root = default_textures_dir()
for tag, insol in (("reg_1", 1.0), ("reg_025", 0.25)):
    scene = setup_ortho_scene(2.4)
    reg_mat = make_regolith_material(
        f"Reg_{{tag}}",
        albedo_path=tex_root / "2k_moon.jpg",
        normal_path=tex_root / "2k_moon_normal.png",
        ambient_emission=0.05,
        insolation_factor=insol,
    )
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(0.0, 0.0, 0.0))
    mo = bpy.context.active_object
    for p in mo.data.polygons: p.use_smooth = True
    mo.data.materials.append(reg_mat)
    ld = bpy.data.lights.new("Pt", type="POINT")
    ld.energy = 600.0
    lo = bpy.data.objects.new("Pt", ld)
    lo.location = (2.0, 0.0, 4.0)
    scene.collection.objects.link(lo)
    scene.render.filepath = str(out_dir / f"{{tag}}.png")
    bpy.ops.render.render(write_still=True)

# Verify surface_style wiring on make_hero_planet
scene = setup_ortho_scene(3.0)
earth_phys = make_hero_planet("Earth", radius=1.0, surface_style="observatory_physical")
earth_matte = make_hero_planet("Earth", radius=1.0, surface_style="schematic_matte")
phys_children = [c.name for c in earth_phys.children]
matte_children = [c.name for c in earth_matte.children]

with open({str(out_json)!r}, "w") as fh:
    json.dump({{"phys_children": phys_children, "matte_children": matte_children}}, fh)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Blender C2 render failed:\n{proc.stdout}\n{proc.stderr}"

    def _load(name: str) -> np.ndarray:
        return np.asarray(Image.open(tmp_path / name).convert("RGB"), dtype=np.float64) / 255.0

    # Ortho scale 2.4 on 96x96 -> 1 unit = 40 px; center = (48, 48)
    star = _load("star.png")
    star_center = float(star[45:51, 45:51].mean())
    star_limb = float(star[48, 48 + 38].mean())  # r = 0.95
    assert star_center > star_limb * 1.15, f"star not limb-darkened: center={star_center}, limb={star_limb}"

    rim = _load("rim.png")
    rim_center = float(rim[46:50, 46:50].max())
    rim_limb = float(max(rim[48, 48 + 38].max(), rim[48, 48 - 38].max(), rim[48 + 38, 48].max()))
    assert rim_center < 0.01, f"rim center should be ~0, got {rim_center}"
    assert rim_limb > 0.25, f"rim limb should glow, got {rim_limb}"

    bh = _load("bh.png")
    bh_center = float(bh[44:52, 44:52].max())
    # r = 0.90 -> 0.90 * 40 = 36 px from center (48, 48)
    ring_px = [
        float(bh[48, 48 + 36].mean()),
        float(bh[48, 48 - 36].mean()),
        float(bh[48 + 36, 48].mean()),
        float(bh[48 - 36, 48].mean()),
    ]
    assert bh_center < 0.01, f"black hole shadow not pure black: center={bh_center}"
    assert min(ring_px) > 0.35, f"photon ring missing at cardinal points: {ring_px}"
    assert (max(ring_px) - min(ring_px)) < 0.12, f"photon ring not radially symmetric: {ring_px}"

    # Ring ortho scale 5.2 on 96x96 -> 1 unit = 96/5.2 = 18.46 px; r=1.7 -> 31 px
    ring = _load("ring.png")
    ring_sunward = float(ring[45:51, 48 + 28 : 48 + 34].mean())
    ring_umbra = float(ring[45:51, 48 - 34 : 48 - 28].mean())
    assert ring_sunward > ring_umbra * 3.0, f"ring umbra shadow missing: sunward={ring_sunward}, umbra={ring_umbra}"

    reg1 = _load("reg_1.png")
    reg025 = _load("reg_025.png")
    reg1_mean = float(reg1[36:60, 36:60].mean())
    reg025_mean = float(reg025[36:60, 36:60].mean())
    assert reg1_mean > reg025_mean * 2.0, f"InsolationFactor did not scale: {reg1_mean} vs {reg025_mean}"
    assert float(reg1[36:60, 36:60].std()) > 0.01, "Regolith disc looks flat/untextured"

    meta = json.loads(out_json.read_text(encoding="utf-8"))
    assert any("AtmosphereRim" in n for n in meta["phys_children"])
    assert not any("AtmosphereRim" in n for n in meta["matte_children"])
    print(
        f"C2_PIXEL_METRICS star=({star_center:.3f},{star_limb:.3f}) "
        f"rim=({rim_center:.3f},{rim_limb:.3f}) "
        f"bh=(center={bh_center:.3f},ring={ring_px}) "
        f"ring=(sun={ring_sunward:.3f},umbra={ring_umbra:.3f}) "
        f"reg=(1.0:{reg1_mean:.3f},0.25:{reg025_mean:.3f})"
    )
