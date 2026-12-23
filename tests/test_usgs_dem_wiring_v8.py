"""Phase 1 rig-v8 tests: USGS DEM / moon mosaic material wiring and LOLA honesty."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from blender_kit.materials import (
    PINNED_DEM_NORMAL_STRENGTH,
    resolve_body_albedo_path,
    resolve_pinned_surface_maps,
)
from sim_core.limb_foreground import (
    LOLA_LDEM_PRODUCT,
    check_dem_claim,
    dem_claim_allowed,
)
from tests.blender_env import require_blender_ok

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------ pure resolver


@pytest.mark.parametrize(
    "body,expected_albedo_rel,expected_normal_rel,expected_albedo_src,expected_normal_src",
    [
        ("Mars", "data/textures/2k_mars.jpg", "data/dem/mars_mola_normal_2k.png", "legacy_texture", "usgs_dem_normal"),
        ("Mercury", "data/textures/2k_mercury.jpg", "data/dem/mercury_mdis_normal_2k.png", "legacy_texture", "usgs_dem_normal"),
        ("Venus", "data/textures/2k_venus_atmosphere.jpg", "data/dem/venus_magellan_normal_2k.png", "legacy_texture", "usgs_dem_normal"),
        ("Moon", "data/moons/moon_wac_2k.jpg", "data/textures/2k_moon_normal.png", "usgs_mosaic", "legacy_normal"),
        ("Europa", "data/moons/europa_mosaic_2k.jpg", None, "usgs_mosaic", None),
        ("Titan", "data/moons/titan_mosaic_2k.jpg", None, "usgs_mosaic", None),
    ],
)
def test_resolver_returns_verified_usgs_maps_for_all_six_bodies(
    body: str,
    expected_albedo_rel: str,
    expected_normal_rel: str | None,
    expected_albedo_src: str,
    expected_normal_src: str | None,
) -> None:
    resolved = resolve_pinned_surface_maps(body)
    assert resolved["body"] == body
    assert resolved["albedo_source"] == expected_albedo_src
    assert resolved["albedo_path"] == (REPO / expected_albedo_rel).resolve()
    assert resolved["normal_source"] == expected_normal_src
    if expected_normal_rel is None:
        assert resolved["normal_path"] is None
    else:
        assert resolved["normal_path"] == (REPO / expected_normal_rel).resolve()


def test_resolver_routes_scene_runner_albedo_paths() -> None:
    assert resolve_body_albedo_path("Moon") == (REPO / "data/moons/moon_wac_2k.jpg").resolve()
    assert resolve_body_albedo_path("Europa") == (REPO / "data/moons/europa_mosaic_2k.jpg").resolve()
    assert resolve_body_albedo_path("Titan") == (REPO / "data/moons/titan_mosaic_2k.jpg").resolve()
    assert resolve_body_albedo_path("Saturn Rings") is None


def test_resolver_fails_loud_on_missing_or_corrupt_pinned_product(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "textures").mkdir(parents=True)
    (data_dir / "dem").mkdir(parents=True)
    (data_dir / "textures" / "2k_mars.jpg").write_bytes(b"albedo")

    good_bytes = b"valid-mars-dem-normal"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "products": [
            {
                "id": "mars_mola_normal_2k",
                "body": "Mars",
                "kind": "dem_normal",
                "local_path": "data/dem/mars_mola_normal_2k.png",
                "slope_gain": 1.5,
                "pin": {"sha256": good_sha},
            }
        ],
    }
    manifest_path = data_dir / "dem_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Missing pinned file on disk -> fail loud FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="mars_mola_normal_2k"):
        resolve_pinned_surface_maps(
            "Mars",
            textures_dir=data_dir / "textures",
            manifest_path=manifest_path,
            repo_root=tmp_path,
        )

    # Corrupt file on disk -> fail loud ValueError (SHA-256 mismatch).
    dem_file = data_dir / "dem" / "mars_mola_normal_2k.png"
    dem_file.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_pinned_surface_maps(
            "Mars",
            textures_dir=data_dir / "textures",
            manifest_path=manifest_path,
            repo_root=tmp_path,
        )

    # Matching bytes -> resolves cleanly.
    dem_file.write_bytes(good_bytes)
    ok = resolve_pinned_surface_maps(
        "Mars",
        textures_dir=data_dir / "textures",
        manifest_path=manifest_path,
        repo_root=tmp_path,
    )
    assert ok["normal_source"] == "usgs_dem_normal"
    assert ok["normal_path"] == dem_file.resolve()

    # Honest UNPINNED (sha256: null) -> never claims USGS relief, falls back cleanly.
    manifest["products"][0]["pin"]["sha256"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    unpinned = resolve_pinned_surface_maps(
        "Mars",
        textures_dir=data_dir / "textures",
        manifest_path=manifest_path,
        repo_root=tmp_path,
    )
    assert unpinned["normal_source"] is None
    assert unpinned["normal_path"] is None


# ------------------------------------------------------------ limb_foreground


def test_limb_foreground_lola_product_honest_and_rejects_albedo_as_topography(
    tmp_path: Path,
) -> None:
    # No nonexistent data/dem/lunar_lola_ldem_2k.png path claimed.
    assert LOLA_LDEM_PRODUCT["local_path"] is None
    assert LOLA_LDEM_PRODUCT["manifest_status"] == "UNPINNED"
    assert dem_claim_allowed() is False
    with pytest.raises(ValueError, match="UNPINNED"):
        check_dem_claim()

    # Passing the real pinned moon_wac_2k albedo mosaic must NEVER satisfy
    # the real-topography gate (albedo != topography).
    manifest = json.loads((REPO / "data" / "dem_manifest.json").read_text(encoding="utf-8"))
    moon_wac = next(p for p in manifest["products"] if p["id"] == "moon_wac_2k")
    assert dem_claim_allowed(moon_wac) is False
    with pytest.raises(ValueError, match="dem_height"):
        check_dem_claim(moon_wac)

    # A dem_height record with a 64-hex sha256 pointing to a missing file fails.
    fake_bytes = b"synthetic-lola-height-grid"
    fake_sha = hashlib.sha256(fake_bytes).hexdigest()
    fake_prod = {
        **LOLA_LDEM_PRODUCT,
        "local_path": "data/dem/lunar_lola_ldem_2k.png",
        "pin": {"sha256": fake_sha},
    }
    assert dem_claim_allowed(fake_prod, repo_root=tmp_path) is False
    with pytest.raises(ValueError, match="does not exist"):
        check_dem_claim(fake_prod, repo_root=tmp_path)

    # Corrupt file fails SHA-256 check; matching file passes.
    dem_file = tmp_path / "data" / "dem" / "lunar_lola_ldem_2k.png"
    dem_file.parent.mkdir(parents=True)
    dem_file.write_bytes(b"wrong-bytes")
    assert dem_claim_allowed(fake_prod, repo_root=tmp_path) is False
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_dem_claim(fake_prod, repo_root=tmp_path)

    dem_file.write_bytes(fake_bytes)
    assert dem_claim_allowed(fake_prod, repo_root=tmp_path) is True
    check_dem_claim(fake_prod, repo_root=tmp_path)


# ------------------------------------------------------------ Blender binding


def test_blender_make_hero_planet_binds_all_six_usgs_maps_and_no_double_gain(
    tmp_path: Path,
) -> None:
    script = tmp_path / "verify_usgs_bindings.py"
    out_json = tmp_path / "bindings.json"
    script.write_text(
        f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO)!r})
import bpy
from blender_kit.compat_53 import reset_scene
from blender_kit.materials import (
    make_europa_cutaway_material,
    make_hero_planet,
    make_planet_pbr_material,
)

reset_scene()

def inspect_mat(mat):
    nt = mat.node_tree
    images = []
    normal_strengths = []
    normal_colorspaces = []
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            fp = str(Path(bpy.path.abspath(n.image.filepath)).resolve())
            images.append({{
                "name": n.name,
                "filepath": fp,
                "colorspace": n.image.colorspace_settings.name,
            }})
        elif n.type == "NORMAL_MAP":
            normal_strengths.append(round(float(n.inputs["Strength"].default_value), 6))
    return {{
        "images": images,
        "normal_strengths": normal_strengths,
        "node_names": sorted(n.name for n in nt.nodes),
    }}

results = {{}}
for body, gain in (
    ("Mars", 1.5),
    ("Mercury", 1.5),
    ("Venus", 2.0),
    ("Moon", 1.0),
    ("Europa", 1.0),
    ("Titan", 1.0),
):
    obj = make_hero_planet(
        body,
        radius=1.0,
        surface_style="observatory_physical",
        dem_slope_gain=gain,
    )
    info = inspect_mat(obj.data.materials[0])
    # Also inspect Venus cloud vs surface normal connections.
    if body == "Venus":
        nt = obj.data.materials[0].node_tree
        cloud_bsdf = nt.nodes.get("VenusCloudBSDF")
        surf_bsdf = nt.nodes.get("VenusSurfaceBSDF")
        info["venus_cloud_has_normal_link"] = bool(cloud_bsdf and cloud_bsdf.inputs["Normal"].is_linked)
        info["venus_surface_has_normal_link"] = bool(surf_bsdf and surf_bsdf.inputs["Normal"].is_linked)
    results[body] = info

# Also check Europa cutaway uses the pinned USGS mosaic.
eu_cut = make_europa_cutaway_material()
results["Europa_Cutaway"] = inspect_mat(eu_cut)

# Check Venus radar-surface mode binds Magellan DEM normal at 0.5 directly.
venus_radar = make_planet_pbr_material("Venus", venus_radar_surface=True)
results["Venus_Radar"] = inspect_mat(venus_radar)

Path({str(out_json)!r}).write_text(json.dumps(results, indent=2), encoding="utf-8")
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-exit-code", "1", "--python-use-system-env", "--python", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, "Blender USGS binding check")
    data = json.loads(out_json.read_text(encoding="utf-8"))

    def filepaths(key: str) -> list[str]:
        return [im["filepath"] for im in data[key]["images"]]

    # 1. Mars: pinned MOLA normal map, strength 0.5 (NOT 0.5*1.5 or 0.35*1.5)
    assert str((REPO / "data/dem/mars_mola_normal_2k.png").resolve()) in filepaths("Mars")
    assert data["Mars"]["normal_strengths"] == [PINNED_DEM_NORMAL_STRENGTH]

    # 2. Mercury: pinned MDIS normal map, strength 0.5 (NOT double-multiplied)
    assert str((REPO / "data/dem/mercury_mdis_normal_2k.png").resolve()) in filepaths("Mercury")
    assert data["Mercury"]["normal_strengths"] == [PINNED_DEM_NORMAL_STRENGTH]

    # 3. Venus: cloud deck preserved on VenusCloudBSDF (no normal perturbation),
    # Magellan DEM normal bound on VenusSurfaceBSDF beneath at strength 0.5
    assert str((REPO / "data/textures/2k_venus_atmosphere.jpg").resolve()) in filepaths("Venus")
    assert str((REPO / "data/dem/venus_magellan_normal_2k.png").resolve()) in filepaths("Venus")
    assert data["Venus"]["normal_strengths"] == [PINNED_DEM_NORMAL_STRENGTH]
    assert data["Venus"]["venus_cloud_has_normal_link"] is False
    assert data["Venus"]["venus_surface_has_normal_link"] is True
    assert str((REPO / "data/dem/venus_magellan_normal_2k.png").resolve()) in filepaths("Venus_Radar")
    assert data["Venus_Radar"]["normal_strengths"] == [PINNED_DEM_NORMAL_STRENGTH]

    # 4. Moon: pinned LROC WAC mosaic + existing pinned LOLA normal
    assert str((REPO / "data/moons/moon_wac_2k.jpg").resolve()) in filepaths("Moon")
    assert str((REPO / "data/textures/2k_moon_normal.png").resolve()) in filepaths("Moon")
    assert data["Moon"]["normal_strengths"] == [0.35]

    # 5. Europa: pinned USGS mosaic, no invented normal
    assert str((REPO / "data/moons/europa_mosaic_2k.jpg").resolve()) in filepaths("Europa")
    assert data["Europa"]["normal_strengths"] == []
    assert str((REPO / "data/moons/europa_mosaic_2k.jpg").resolve()) in filepaths("Europa_Cutaway")

    # 6. Titan: pinned USGS mosaic, no invented normal
    assert str((REPO / "data/moons/titan_mosaic_2k.jpg").resolve()) in filepaths("Titan")
    assert data["Titan"]["normal_strengths"] == []
