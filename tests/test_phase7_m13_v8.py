"""Rig v8 Phase 7 (M1.3): Cycles Metal + OpenVDB Volume Builders & zero RealizeInstances tests.

Covers:
  - Pure-NumPy 3D volumetric field synthesizers for nebulae, galaxies, and star coronas
    (sparsity, smooth zero boundary taper, monotonic coronal radial decay, dust lanes,
    determinism, and error handling)
  - Zero GeometryNodeRealizeInstances across blender_kit/ (volume_builders, galaxy_builder,
    morphology)
  - Cycles Metal + OpenVDB (.vdb) + Homebrew OpenVDB 14.0.0 vdb_print integration test
    inside Blender 5.3
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from blender_kit import volume_builders as vb
from tests.blender_env import require_blender_ok

REPO = Path(__file__).resolve().parents[1]


def _assert_zero_boundary_faces(arr: np.ndarray, label: str) -> None:
    """Every face of the 3D VDB grid must decay to exact zero (no hard box/bubble edge)."""
    assert float(arr[0, :, :].max()) == 0.0, f"{label} x=0 boundary non-zero"
    assert float(arr[-1, :, :].max()) == 0.0, f"{label} x=-1 boundary non-zero"
    assert float(arr[:, 0, :].max()) == 0.0, f"{label} y=0 boundary non-zero"
    assert float(arr[:, -1, :].max()) == 0.0, f"{label} y=-1 boundary non-zero"
    assert float(arr[:, :, 0].max()) == 0.0, f"{label} z=0 boundary non-zero"
    assert float(arr[:, :, -1].max()) == 0.0, f"{label} z=-1 boundary non-zero"


# ---------------------------------------------------------------------------
# Pure headless NumPy field synthesizer contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", vb.VOLUME_NEBULA_KINDS)
def test_synthesize_nebula_volume_contracts(kind: str) -> None:
    fields = vb.synthesize_nebula_volume(kind=kind, radius=1.5, resolution=36, seed=42)
    assert fields["kind"] == kind
    assert fields["resolution"] == (36, 36, 36)
    assert fields["voxel_size"] > 0.0

    for key in ("density", "emission", "dust"):
        arr = fields[key]
        assert arr.shape == (36, 36, 36)
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= 0.0
        _assert_zero_boundary_faces(arr, f"{kind}.{key}")

    col = fields["color"]
    assert col.shape == (36, 36, 36, 3)
    assert np.all(np.isfinite(col))
    assert float(col.min()) >= 0.0 and float(col.max()) <= 1.0

    # Active emission & sparsity
    assert float(fields["emission"].max()) > 0.4
    assert 0.02 < fields["active_voxel_fraction"] < 0.90

    # H II complex must carry dense absorbing volumetric dust pillars
    if kind == "hii_emission_complex":
        assert float(fields["dust"].max()) > 1.5
        assert len(fields["stars"]["positions"]) >= 10

    # Deterministic by seed
    again = vb.synthesize_nebula_volume(kind=kind, radius=1.5, resolution=36, seed=42)
    assert np.array_equal(fields["emission"], again["emission"])
    assert np.array_equal(fields["dust"], again["dust"])


@pytest.mark.parametrize("morphology", vb.VOLUME_GALAXY_KINDS)
def test_synthesize_galaxy_volume_contracts(morphology: str) -> None:
    fields = vb.synthesize_galaxy_volume(
        morphology=morphology,
        radius=2.0,
        resolution_xy=48,
        resolution_z=20,
        seed=17,
    )
    assert fields["morphology"] == morphology
    assert fields["resolution"] == (48, 48, 20)
    assert fields["voxel_size"] > 0.0

    for key in ("density", "emission", "dust"):
        arr = fields[key]
        assert arr.shape == (48, 48, 20)
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= 0.0
        _assert_zero_boundary_faces(arr, f"{morphology}.{key}")

    em = fields["emission"]
    assert float(em.max()) > 0.5
    # Central bulge brighter than outer rim
    c = 24
    cz = 10
    core_mean = float(em[c - 3 : c + 3, c - 3 : c + 3, cz - 2 : cz + 2].mean())
    rim_mean = float(em[4:10, c - 3 : c + 3, cz - 2 : cz + 2].mean())
    assert core_mean > rim_mean

    if morphology in ("barred_spiral", "spiral"):
        assert float(fields["dust"].max()) > 0.8

    again = vb.synthesize_galaxy_volume(
        morphology=morphology,
        radius=2.0,
        resolution_xy=48,
        resolution_z=20,
        seed=17,
    )
    assert np.array_equal(fields["emission"], again["emission"])


def test_synthesize_corona_volume_monotonic_no_bubble_edge() -> None:
    n = 48
    outer = 3.2
    fields = vb.synthesize_corona_volume(
        radius=1.0, teff_k=5778.0, resolution=n, outer_factor=outer, seed=42
    )
    em = fields["emission"]
    assert em.shape == (n, n, n)
    assert float(em.max()) > 0.5
    _assert_zero_boundary_faces(em, "corona.emission")

    # Spherical-shell mean must decay strictly monotonically outward from photosphere
    # (proves zero hard outer 1.45x rim/bubble artifact).
    coords = np.linspace(-outer, outer, n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    shell_means = []
    for r0, r1 in ((1.10, 1.35), (1.45, 1.75), (1.90, 2.25), (2.50, 2.95)):
        mask = (rr >= r0) & (rr < r1)
        shell_means.append(float(em[mask].mean()))
    assert shell_means[0] > shell_means[1] > shell_means[2] > shell_means[3], shell_means
    assert shell_means[-1] < 0.12 * shell_means[0], shell_means

    # Equatorial helmet streamers brighter than polar plumes around 1.6..2.2 R*
    mid = (rr >= 1.55) & (rr <= 2.25)
    cos_th = np.abs(zz / np.maximum(rr, 1e-4))
    eq_mean = float(em[mid & (cos_th < 0.25)].mean())
    pol_mean = float(em[mid & (cos_th > 0.75)].mean())
    assert eq_mean > pol_mean, (eq_mean, pol_mean)


def test_synthesizer_validation_errors() -> None:
    with pytest.raises(ValueError):
        vb.synthesize_nebula_volume(kind="not_a_nebula")
    with pytest.raises(ValueError):
        vb.synthesize_nebula_volume(radius=0.0)
    with pytest.raises(ValueError):
        vb.synthesize_nebula_volume(resolution=8)
    with pytest.raises(ValueError):
        vb.synthesize_galaxy_volume(morphology="ring_galaxy")
    with pytest.raises(ValueError):
        vb.synthesize_galaxy_volume(resolution_xy=16, resolution_z=8)
    with pytest.raises(ValueError):
        vb.synthesize_corona_volume(radius=-1.0)
    with pytest.raises(ValueError):
        vb.synthesize_corona_volume(outer_factor=1.2)


def test_detect_openvdb_backend_and_headless_guards() -> None:
    info = vb.detect_openvdb_backend()
    assert info["backend"] in ("openvdb_vdb", "blender_native_volume_grid_fallback")
    assert isinstance(info["reason"], str) and len(info["reason"]) > 10
    with pytest.raises(RuntimeError, match="Blender"):
        vb.build_nebula_volume()
    with pytest.raises(RuntimeError, match="Blender"):
        vb.build_galaxy_volume()
    with pytest.raises(RuntimeError, match="Blender"):
        vb.build_star_corona_volume()


# ---------------------------------------------------------------------------
# Static contracts: zero RealizeInstances + zero legacy hacks in new path
# ---------------------------------------------------------------------------


def test_zero_realize_instances_in_blender_kit() -> None:
    """Eliminate GeometryNodeRealizeInstances across all blender_kit builders."""
    for rel in (
        "blender_kit/volume_builders.py",
        "blender_kit/galaxy_builder.py",
        "blender_kit/morphology.py",
    ):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert 'GeometryNodeRealizeInstances' not in src, (
            f"Found GeometryNodeRealizeInstances in {rel}"
        )


def test_volume_builders_no_legacy_shells_or_sticks() -> None:
    src = (REPO / "blender_kit/volume_builders.py").read_text(encoding="utf-8")
    assert "_translucent_shell" not in src
    assert "_galaxy_glow_shell" not in src
    assert "make_corona_shell_material" not in src
    assert 'splines.new("POLY")' not in src
    assert "GeometryNodeMeshToPoints" in src
    assert "ShaderNodeVolumeAbsorption" in src
    assert "OPENIMAGEDENOISE" in src
    assert "METAL" in src


def test_scene_runner_and_compat_cycles_metal_wiring() -> None:
    compat_src = (REPO / "blender_kit/compat_53.py").read_text(encoding="utf-8")
    assert "def configure_cycles_metal_render(" in compat_src

    runner_src = (REPO / "blender_kit/scene_runner.py").read_text(encoding="utf-8")
    assert "configure_cycles_metal_render" in runner_src
    assert "build_nebula_volume" in runner_src
    assert "build_galaxy_volume" in runner_src
    assert "build_star_corona_volume" in runner_src


# ---------------------------------------------------------------------------
# Blender 5.3 Cycles Metal + OpenVDB end-to-end integration test
# ---------------------------------------------------------------------------


def test_blender_cycles_metal_vdb_builders_and_no_realize_instances(tmp_path: Path) -> None:
    cache_dir = tmp_path / "vdb_cache"
    out_json = tmp_path / "result.json"
    out_png = tmp_path / "sanity.png"
    script = tmp_path / "run_m13.py"
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "import bpy, numpy as np\n"
        "from mathutils import Vector\n"
        "from blender_kit.compat_53 import reset_scene, setup_observatory_world\n"
        "from blender_kit import volume_builders as vb\n"
        "from blender_kit import galaxy_builder as gb\n"
        "from blender_kit import morphology as mo\n"
        "scene = reset_scene()\n"
        "cfg = vb.configure_cycles_metal_render(scene, width=128, height=128, samples=4, color_depth='8')\n"
        "setup_observatory_world(scene)\n"
        "backend = vb.detect_openvdb_backend()\n"
        "assert backend['backend'] == 'openvdb_vdb', backend\n"
        f"cdir = {str(cache_dir)!r}\n"
        "neb = vb.build_nebula_volume('hii_emission_complex', 'TestNeb', radius=1.0, resolution=36, cache_dir=cdir)\n"
        "gal = vb.build_galaxy_volume('barred_spiral', 'TestGal', radius=1.0, resolution_xy=48, resolution_z=20, cache_dir=cdir)\n"
        "cor = vb.build_star_corona_volume(5778.0, 'TestCor', radius=0.5, resolution=36, cache_dir=cdir)\n"
        "pts = gb.build_point_cloud_starfield('TestStars', np.array([[0,0,0],[0.2,0,0]], dtype=np.float32), np.array([0.02,0.02], dtype=np.float32), np.ones((2,4), dtype=np.float32), np.array([1.5,1.5], dtype=np.float32))\n"
        "mpts = mo._point_cloud_object('TestMorphPts', np.array([[0,0,0],[0.1,0,0]], dtype=np.float32), None, 0.02)\n"
        "realize = [f'{ng.name}:{n.name}' for ng in bpy.data.node_groups for n in ng.nodes if n.bl_idname == 'GeometryNodeRealizeInstances']\n"
        "assert not realize, f'Found RealizeInstances: {realize}'\n"
        "vdb_checks = {}\n"
        "for label, item in (('neb', neb), ('gal', gal), ('cor', cor)):\n"
        "    assert item['vdb_path'] is not None\n"
        "    vdb_checks[label] = vb.verify_vdb_file(item['vdb_path'])\n"
        "    assert vdb_checks[label]['bytes'] > 0\n"
        "    if backend['vdb_print_path']:\n"
        "        assert vdb_checks[label]['vdb_print_ok'], vdb_checks[label]\n"
        "# Render only the nebula volume to verify Cycles Metal produces non-black signal\n"
        "for obj in (gal['root'], cor['root'], pts, mpts):\n"
        "    obj.hide_render = True\n"
        "    for ch in obj.children_recursive:\n"
        "        ch.hide_render = True\n"
        "cam_d = bpy.data.cameras.new('Cam'); cam = bpy.data.objects.new('Cam', cam_d)\n"
        "cam.location = Vector((0.0, -3.5, 0.0))\n"
        "cam.rotation_euler = (Vector((0,0,0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()\n"
        "scene.collection.objects.link(cam); scene.camera = cam\n"
        f"scene.render.filepath = {str(out_png)!r}\n"
        "bpy.ops.render.render(write_still=True)\n"
        f"img = bpy.data.images.load({str(out_png)!r})\n"
        "px = np.array(img.pixels[:], dtype=np.float32).reshape(128, 128, 4)\n"
        "max_rgb = [float(v) for v in px[..., :3].max(axis=(0, 1))]\n"
        "assert max(max_rgb) > 0.15, f'Expected luminous nebula volume, got max_rgb={max_rgb}'\n"
        "payload = {'cfg': cfg, 'backend': backend, 'realize_count': len(realize), 'vdb_checks': vdb_checks, 'max_rgb': max_rgb}\n"
        f"open({str(out_json)!r}, 'w').write(json.dumps(payload))\n"
        "print('M13_BLENDER_OK', max_rgb)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    require_blender_ok(proc, "Blender M1.3 Cycles Metal + OpenVDB")
    assert "M13_BLENDER_OK" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["cfg"]["engine"] == "CYCLES"
    assert data["cfg"]["use_denoising"] is True
    assert data["realize_count"] == 0
    assert data["backend"]["backend"] == "openvdb_vdb"
