"""Rig v5 Phase 3: finish the v4 surfaces."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PROOFS = ("probes-saturn-cassini", "inside-europa-ocean",
          "sky-eclipse-track", "g5-solar-storm")


def test_wedge_points_sector_removed():
    from blender_kit.v4_builders import wedge_sphere_points

    pts = wedge_sphere_points(1.0, 105.0)
    assert len(pts) > 100
    import math

    angs = [abs(math.degrees(math.atan2(y, x))) for x, y, _ in pts]
    assert min(angs) >= 52.5 - 8.0  # sector around +x is empty


def test_dem_manifest_and_status(tmp_path: Path):
    from tools.bootstrap_data import DEM_PRODUCTS, dem_status

    assert len(DEM_PRODUCTS) >= 6
    assert all("PDS" in p["product_id"] or "USGS" in p["product_id"]
               for p in DEM_PRODUCTS)
    rows = dem_status(REPO / "data")
    assert all(r["status"] in ("UNPINNED", "PINNED_OK") for r in rows)


def test_indic_shaping_and_numeric_parity():
    from hud_overlay.indic_render import render_text_image, shape_text
    from hud_overlay.localize import localize_cards, numbers_in

    glyphs = shape_text("किताब 123", "hi")
    assert glyphs and all(g["glyph_id"] > 0 for g in glyphs)
    img = render_text_image("किताब 123", "hi", size_px=40)
    assert img.size[0] > 20 and np.asarray(img.split()[3]).max() > 0
    cards = [{"id": "c1", "header": "EUROPA 1561 KM", "headline": ["ICE"],
              "takeaway": "", "rows": []}]
    out = localize_cards(cards, "hi", {"c1": {"header": "यूरोपा 1561 KM"}})
    assert numbers_in(out[0]["header"]) == ["1561"]
    with pytest.raises(ValueError):
        localize_cards(cards, "hi", {"c1": {"header": "यूरोपा 999 KM"}})


def test_bridge_card_renders_in_house_style(tmp_path: Path):
    from tools.build_compilation import plan_compilation, render_bridge_card, write_bridge_cards

    img = render_bridge_card("inside-europa-ocean", "Inside Europa")
    assert img.size == (1080, 1920)
    # Opaque RGB: the card layer is alpha-composited onto black in
    # render_bridge_card because the execute concat encodes
    # yuv420p and would drop alpha unpremultiplied. House style
    # means the pill actually drew: non-black pixels present, and
    # the surround is opaque black, not transparent.
    assert img.mode == "RGB"
    assert np.asarray(img).max() > 0
    assert img.getpixel((5, 5)) == (0, 0, 0)
    plan = plan_compilation([
        {"slug": "a", "master": "a.mp4", "duration_sec": 40.0},
        {"slug": "b", "master": "b.mp4", "duration_sec": 40.0},
        {"slug": "c", "master": "c.mp4", "duration_sec": 40.0}])
    written = write_bridge_cards(plan, tmp_path / "bridges")
    assert len(written) == 2 and all(Path(p).exists() for p in written)


def test_pixel_depth_metrics_on_sample_video(tmp_path: Path):
    import subprocess

    vid = tmp_path / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=s=270x480:d=2:r=10",
         "-pix_fmt", "yuv420p", str(vid)], check=True, timeout=120)
    from verify.verify_pixel_gate import pixel_depth_metrics, verify_pixels

    depth = pixel_depth_metrics(vid, 2.0)
    assert depth["contrast"] is not None and depth["contrast"] >= 1.0
    report = verify_pixels(vid, expect_width=270, expect_height=480,
                           expect_duration_sec=2.0)
    assert report["metrics"]["depth"]["contrast"] is not None


@pytest.mark.parametrize("slug", PROOFS)
def test_proof_film_bakes_and_claims(slug: str, tmp_path: Path):
    from sim_core.bake import bake_film
    from verify.verify_claims import check_packaging

    import yaml

    spec = yaml.safe_load((REPO / "films" / slug / "spec.yaml").read_text())
    assert spec["schema_version"] == 3
    assert spec["hud"]["format"] == "five_cards_v1"
    assert len(spec["hud"]["cards"]) == 5
    bake_film(REPO / "films" / slug / "spec.yaml", tmp_path / "out")
    summary = json.loads((tmp_path / "out/truth_summary.json").read_text())
    errors, _ = check_packaging(spec["packaging"], summary)
    assert errors == []
    script = (REPO / "films" / slug / "SCRIPT.md").read_text()
    assert "Display scaling" in script or "display scaling" in script
