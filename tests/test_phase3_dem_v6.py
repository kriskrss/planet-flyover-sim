"""Rig v6 Phase 3 part A: DEM fetch/pin tooling, manifest, normal maps.

No network and no downloads: fetch is exercised through an injected
mock opener returning a few bytes. The shipped manifest is honestly
UNPINNED until a real first fetch pins digests.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools import fetch_dem as fd

REPO = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO / "data" / "dem_manifest.json"


def _manifest() -> dict:
    return fd.load_manifest(MANIFEST_PATH)


def _product(manifest: dict, pid: str = "mars_mola_normal_2k") -> dict:
    return copy.deepcopy(fd.get_product(manifest, pid))


def _unpin(manifest: dict) -> dict:
    for prod in manifest["products"]:
        prod["pin"] = {"sha256": None, "size_bytes": None,
                       "download_url": None, "retrieved_on": None}
        prod["unpinned_reason"] = "test fixture"
    return manifest


# ------------------------------------------------------------------ manifest

def test_shipped_manifest_valid_2k_and_within_budget():
    manifest = _manifest()
    assert fd.validate_manifest(manifest) == []
    assert manifest["budget"]["max_total_bytes"] == 25 * 1024 * 1024
    assert sum(p["max_bytes"] for p in manifest["products"]) <= 25 * 1024 * 1024
    kinds = {p["id"]: p["kind"] for p in manifest["products"]}
    assert kinds == {
        "mars_mola_normal_2k": "dem_normal",
        "mercury_mdis_normal_2k": "dem_normal",
        "venus_magellan_normal_2k": "dem_normal",
        "moon_wac_2k": "mosaic",
        "europa_mosaic_2k": "mosaic",
        "titan_mosaic_2k": "mosaic",
    }
    for prod in manifest["products"]:
        assert (prod["width"], prod["height"]) == (2048, 1024)
        assert prod["local_path"].startswith(("data/dem/", "data/moons/"))
        assert "PDS" in prod["source"]["product_id"] or "USGS" in prod["source"]["product_id"]


def test_shipped_manifest_is_pinned_with_provenance():
    # Mac derive-mac Dec 18, 2026 pinned all six from USGS sources.
    manifest = _manifest()
    for prod in manifest["products"]:
        pin = prod["pin"]
        assert len(pin["sha256"]) == 64
        assert 0 < pin["size_bytes"] <= prod["max_bytes"]
        assert pin["derived"]["source_sha256"]
        assert "planetarymaps.usgs.gov" in pin["derived"]["source_url"]
    rows = fd.manifest_status(manifest, REPO)
    assert {r["status"] for r in rows} <= {"PINNED_OK", "PINNED_MISSING"}


def test_slope_gain_disclosed_for_dem_only():
    manifest = _manifest()
    for prod in manifest["products"]:
        record = fd.slope_gain_disclosure(prod)
        if prod["kind"] == "dem_normal":
            assert record["slope_gain"] == prod["slope_gain"] > 0
            assert f"{prod['slope_gain']:g}" in record["text"]
            assert "not measured topography" in record["text"]
        else:
            assert record is None
            assert prod["slope_gain"] is None


@pytest.mark.parametrize("mutate,fragment", [
    (lambda m: m.update(schema_version=2), "schema_version"),
    (lambda m: m["products"][0].update(width=4096), "2048x1024"),
    (lambda m: m["products"][0].update(local_path="data/textures/x.png"), "gitignored"),
    (lambda m: m["products"][0].update(slope_gain=None), "slope_gain"),
    (lambda m: m["products"][0].update(slope_gain_disclosure="steeper"), "disclosure"),
    (lambda m: m["products"][3].update(slope_gain=1.5), "mosaics carry no slope_gain"),
    (lambda m: m["products"][0]["pin"].update(sha256="XYZ"), "64 lowercase hex"),
    (lambda m: m["products"][0]["pin"].update(sha256=None, size_bytes=10), "UNPINNED"),
    (lambda m: m["products"][0].update(max_bytes=99 * 1024 * 1024), "budget"),
    (lambda m: m["products"].append(copy.deepcopy(m["products"][0])), "duplicate"),
])
def test_manifest_schema_rejects_bad_records(mutate, fragment):
    manifest = _manifest()
    mutate(manifest)
    errors = fd.validate_manifest(manifest)
    assert any(fragment in e for e in errors), errors


def test_binaries_gitignored_manifest_not():
    ignored = subprocess.run(
        ["git", "check-ignore", "data/dem/mars_mola_normal_2k.png",
         "data/moons/moon_wac_2k.jpg", "data/dem/x.png.part"],
        cwd=REPO, capture_output=True, text=True)
    assert ignored.returncode == 0
    assert len(ignored.stdout.splitlines()) == 3
    tracked = subprocess.run(
        ["git", "check-ignore", "data/dem_manifest.json", "data/DEM_SOURCES.md",
         "tools/fetch_dem.py", "tests/test_phase3_dem_v6.py"],
        cwd=REPO, capture_output=True, text=True)
    assert tracked.returncode == 1  # none ignored


def test_dem_sources_doc_states_gain_and_pin_state():
    doc = (REPO / "data" / "DEM_SOURCES.md").read_text(encoding="utf-8")
    for token in ("UNPINNED", "Slope gain", "1.5", "2.0", "2048x1024",
                  "dem_manifest.json", "fetch_dem.py", "not measured topography"):
        assert token in doc


# --------------------------------------------------------------- normal maps

def test_flat_height_is_neutral_normal():
    rgb = fd.height_to_normal_rgb(np.zeros((8, 16)), slope_gain=1.5)
    assert rgb.shape == (8, 16, 3) and rgb.dtype == np.uint8
    assert (rgb == np.array([128, 128, 255], dtype=np.uint8)).all()


def test_eastward_ramp_tilts_normal_west_and_gain_scales_it():
    ramp = np.tile(np.arange(16, dtype=float), (8, 1))  # rises eastward
    gentle = fd.height_to_normal_rgb(ramp, slope_gain=0.1)
    steep = fd.height_to_normal_rgb(ramp, slope_gain=2.0)
    # Interior pixel: nx negative (R below 128), ny neutral, gain bites.
    assert gentle[4, 8, 0] < 128 and gentle[4, 8, 1] == 128
    assert steep[4, 8, 0] < gentle[4, 8, 0]
    assert steep[4, 8, 2] < gentle[4, 8, 2]
    # Exact encoding: dx = gain * 1 per pixel, n = (-dx, 0, 1)/norm.
    dx = 2.0
    expected_r = round((0.5 + 0.5 * -dx / np.hypot(dx, 1.0)) * 255)
    assert steep[4, 8, 0] == expected_r


def test_southward_ramp_tilts_normal_north():
    ramp = np.tile(np.arange(8, dtype=float)[:, None], (1, 16))  # rises southward
    rgb = fd.height_to_normal_rgb(ramp, slope_gain=1.0)
    assert rgb[4, 8, 1] > 128  # +Y up: normal leans north
    assert rgb[4, 8, 0] == 128


def test_longitude_seam_wraps_no_cliff():
    # Smooth periodic height: seam columns must look like interior ones.
    lon = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    height = np.tile(np.sin(lon), (16, 1))
    rgb = fd.height_to_normal_rgb(height, slope_gain=1.0)
    seam_step = np.abs(rgb[:, 0].astype(int) - rgb[:, -1].astype(int)).max()
    inner_step = np.abs(np.diff(rgb.astype(int), axis=1)).max()
    assert seam_step <= inner_step + 1


def test_normal_derivation_rejects_bad_input():
    with pytest.raises(ValueError):
        fd.height_to_normal_rgb(np.zeros(8), slope_gain=1.0)
    with pytest.raises(ValueError):
        fd.height_to_normal_rgb(np.full((4, 4), np.nan), slope_gain=1.0)
    with pytest.raises(ValueError):
        fd.height_to_normal_rgb(np.zeros((4, 4)), slope_gain=0.0)
    with pytest.raises(ValueError):
        fd.height_to_normal_rgb(np.zeros((4, 4)), slope_gain=1.0, meters_per_pixel=0.0)


def test_derive_normal_map_is_2k_with_disclosure():
    manifest = _manifest()
    product = _product(manifest, "venus_magellan_normal_2k")
    rng = np.random.default_rng(7)
    height = rng.normal(size=(64, 128)).cumsum(axis=1)
    rgb, disclosure = fd.derive_normal_map(height, product)
    assert rgb.shape == (1024, 2048, 3)
    assert disclosure["slope_gain"] == 2.0
    assert "2" in disclosure["text"]
    with pytest.raises(fd.ManifestError):
        fd.derive_normal_map(height, _product(manifest, "moon_wac_2k"))


def test_resize_height_bilinear_wraps_and_clamps():
    height = np.array([[0.0, 10.0], [20.0, 30.0]])
    out = fd.resize_height_bilinear(height, 4, 4)
    assert out.shape == (4, 4)
    assert out.min() >= 0.0 and out.max() <= 30.0
    same = fd.resize_height_bilinear(height, 2, 2)
    assert np.allclose(same, height)


# --------------------------------------------------------------------- fetch

def _mock_opener(payload: bytes, seen: list[str] | None = None):
    def opener(url: str):
        if seen is not None:
            seen.append(url)
        yield payload[:3]
        yield payload[3:]
    return opener


def test_fetch_unpinned_refused_without_pin(tmp_path: Path):
    product = _product(_unpin(_manifest()))
    with pytest.raises(fd.FetchError, match="UNPINNED"):
        fd.fetch_product(product, tmp_path, url="https://example.test/x.png",
                         opener=_mock_opener(b"data"))
    assert not (tmp_path / product["local_path"]).exists()


def test_fetch_unpinned_needs_direct_url(tmp_path: Path):
    product = _product(_unpin(_manifest()))
    with pytest.raises(fd.FetchError, match="no direct download URL"):
        fd.fetch_product(product, tmp_path, pin=True, opener=_mock_opener(b"data"))


def test_first_fetch_pin_roundtrip(tmp_path: Path):
    manifest = _unpin(_manifest())
    manifest_path = tmp_path / "dem_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    product = _product(manifest)
    payload = b"fake-png-bytes" * 10
    seen: list[str] = []
    report = fd.fetch_product(
        product, tmp_path, url="https://example.test/mars.png", pin=True,
        opener=_mock_opener(payload, seen))
    assert seen == ["https://example.test/mars.png"]
    assert report["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["size_bytes"] == len(payload)
    assert report["slope_gain_disclosure"]["slope_gain"] == 1.5
    assert (tmp_path / product["local_path"]).read_bytes() == payload

    pinned = fd.pin_product(manifest_path, product["id"],
                            sha256=report["sha256"], size_bytes=report["size_bytes"],
                            download_url=report["download_url"],
                            retrieved_on="2026-12-16")
    assert pinned["pin"]["retrieved_on"] == "2026-12-16"
    reloaded = fd.load_manifest(manifest_path)
    row = fd.product_status(fd.get_product(reloaded, product["id"]), tmp_path)
    assert row["status"] == "PINNED_OK"


def test_pinned_fetch_verifies_and_mismatch_discards(tmp_path: Path):
    manifest = _manifest()
    product = _product(manifest)
    payload = b"pinned-bytes"
    product["pin"] = {"sha256": hashlib.sha256(payload).hexdigest(),
                      "size_bytes": len(payload),
                      "download_url": "https://example.test/mars.png",
                      "retrieved_on": "2026-12-16"}
    dest = tmp_path / product["local_path"]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"previous-good")

    with pytest.raises(fd.ChecksumMismatch):
        fd.fetch_product(product, tmp_path, opener=_mock_opener(b"tampered!!"))
    assert dest.read_bytes() == b"previous-good"  # untouched
    assert not list(dest.parent.glob("*.part"))  # download discarded

    report = fd.fetch_product(product, tmp_path, opener=_mock_opener(payload))
    assert report["status"] == "PINNED_OK"
    assert dest.read_bytes() == payload
    assert fd.product_status(product, tmp_path)["status"] == "PINNED_OK"
    dest.write_bytes(b"corrupt")
    assert fd.product_status(product, tmp_path)["status"] == "PINNED_MISMATCH"
    dest.unlink()
    assert fd.product_status(product, tmp_path)["status"] == "PINNED_MISSING"


def test_fetch_aborts_past_max_bytes_cap(tmp_path: Path):
    product = _product(_manifest())
    product["max_bytes"] = 8
    with pytest.raises(fd.FetchError, match="cap"):
        fd.fetch_product(product, tmp_path, url="https://example.test/big.png",
                         pin=True, opener=_mock_opener(b"x" * 64))
    dest = tmp_path / product["local_path"]
    assert not dest.exists()
    assert not list(dest.parent.glob("*.part"))


def test_fetch_rejects_non_https(tmp_path: Path):
    product = _product(_manifest())
    with pytest.raises(fd.FetchError, match="https"):
        fd.fetch_product(product, tmp_path, url="http://example.test/x.png",
                         pin=True, opener=_mock_opener(b"data"))


def test_pin_product_revalidates_before_writing(tmp_path: Path):
    manifest_path = tmp_path / "dem_manifest.json"
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
    before = manifest_path.read_text(encoding="utf-8")
    with pytest.raises(fd.ManifestError):
        fd.pin_product(manifest_path, "mars_mola_normal_2k", sha256="nope",
                       size_bytes=10, download_url="https://example.test/x.png")
    assert manifest_path.read_text(encoding="utf-8") == before


def test_cli_status_and_verify_no_network(capsys):
    assert fd.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "DEM UNPINNED" not in out
    assert "slope_gain=1.5" in out and "slope_gain=2" in out
    # Derived binaries are gitignored; verify passes only where
    # they exist (Mac), so accept either honest outcome here.
    assert fd.main(["verify"]) in (0, 1)
    capsys.readouterr()


def test_cli_fetch_pin_with_mock_opener(tmp_path: Path, capsys):
    manifest_path = tmp_path / "dem_manifest.json"
    manifest_path.write_text(json.dumps(_unpin(_manifest())), encoding="utf-8")
    payload = b"moon-mosaic"
    rc = fd.main(
        ["--manifest", str(manifest_path), "--root", str(tmp_path),
         "fetch", "--id", "moon_wac_2k", "--pin",
         "--url", "https://example.test/moon.jpg"],
        opener=_mock_opener(payload))
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PINNED_OK"
    reloaded = fd.load_manifest(manifest_path)
    moon = fd.get_product(reloaded, "moon_wac_2k")
    assert moon["pin"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert fd.product_status(moon, tmp_path)["status"] == "PINNED_OK"
