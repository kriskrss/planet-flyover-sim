"""Rig v6 Phase 1: native-res Mach gate, card WCAG contrast, visual craft."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
H, W = 1920, 1080


def _radial_glow(amp=60.0, decay=2.2):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - 540) / 540) ** 2 + ((yy - 960) / 960) ** 2)
    return amp * np.exp(-r * decay) + 4.0


def test_mach_detector_flags_quantized_staircase():
    from verify.verify_pixel_gate import mach_banding_score

    stair = np.clip(np.round(_radial_glow()), 0, 255).astype(np.uint8)
    got = mach_banding_score(stair)
    assert got["tiles"] > 50
    assert got["score"] > 0.06  # Carbon banded floor; measured ~0.75


def test_mach_detector_passes_tpdf_dithered_gradient():
    from hud_overlay.composite import tpdf_dither_rgb24
    from verify.verify_pixel_gate import mach_banding_score

    glow = (_radial_glow() / 255.0).astype(np.float32)
    rgb = np.stack([glow] * 3, axis=-1)
    dithered = tpdf_dither_rgb24(rgb, seed=7)[..., 0]
    got = mach_banding_score(dithered)
    # +-4 LSB dither leaves no smooth tiles (score None) or a
    # score far under the 0.02 ceiling.
    assert got["score"] is None or got["score"] < 0.008


def test_mach_detector_ignores_flat_field_and_stars():
    from verify.verify_pixel_gate import mach_banding_score

    flat = np.full((H, W), 5, np.uint8)
    assert mach_banding_score(flat)["score"] is None  # no gradient tiles
    rng = np.random.default_rng(1)
    stars = flat.copy()
    stars.flat[rng.integers(0, H * W, 4000)] = 220
    got = mach_banding_score(stars)
    assert got["score"] is None or got["score"] < 0.02


def test_mach_detector_excludes_card_box():
    from verify.verify_pixel_gate import mach_banding_score

    stair = np.clip(np.round(_radial_glow()), 0, 255).astype(np.uint8)
    whole = mach_banding_score(stair)["score"]
    boxed = mach_banding_score(
        stair, exclude_boxes=[(0, 0, W, H)])["score"]
    assert whole > 0.06 and boxed is None


def _label_pill_frame():
    """Decoded-state label pill on flat sky (Cassini card5 shape).

    Flat sky at luma 7, one flat dark label pill at luma 12 with
    bright text. After encode the pill interior grain is smoothed
    flat (synthetic encodes at the +-4 LSB cap measured worst
    pill tile 0.06..0.10 under every grain/encode variant), so
    the pill tiles are the only qualifying gradient tiles in the
    frame and their flat interior drives the whole score.
    """
    frame = np.full((H, W), 7, np.uint8)
    frame[800:880, 320:640] = 12
    frame[825:845, 360:600] = 230
    return frame, (312, 792, 648, 888)  # pill box padded 8px


def test_mach_label_pill_tile_is_hud_not_scene_banding():
    from verify.verify_pixel_gate import MAX_BANDING, mach_banding_score

    frame, pill_box = _label_pill_frame()
    blind = mach_banding_score(frame)
    assert blind["score"] > MAX_BANDING, blind
    assert blind["worst_tile"]["y"] in (768, 832), blind
    aware = mach_banding_score(frame, exclude_boxes=[pill_box])
    assert aware["score"] is None or aware["score"] <= MAX_BANDING


def test_mach_calibration_holds_with_pill_box_excluded():
    """Excluding HUD pills does not blind the gate to scene banding."""
    from hud_overlay.composite import tpdf_dither_rgb24
    from verify.verify_pixel_gate import MAX_BANDING, mach_banding_score

    _frame, pill_box = _label_pill_frame()
    stair = np.clip(np.round(_radial_glow()), 0, 255).astype(np.uint8)
    got = mach_banding_score(stair, exclude_boxes=[pill_box])
    assert got["score"] > 0.06, got  # staircase still fails hard
    glow = (_radial_glow() / 255.0).astype(np.float32)
    rgb = np.stack([glow] * 3, axis=-1)
    dithered = tpdf_dither_rgb24(rgb, seed=7)[..., 0]
    got = mach_banding_score(dithered, exclude_boxes=[pill_box])
    assert got["score"] is None or got["score"] <= MAX_BANDING, got


def test_label_pin_boxes_by_frame_cassini():
    from hud_overlay.hud_boxes import label_pin_boxes_by_frame
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/probes-saturn-cassini/spec.yaml")
    frame = {"anchors": {
        "Saturn": {"u": 540, "v": 960, "z_cam": 10,
                   "in_frame": True, "r_px": 60},
        "Cassini": {"u": 760, "v": 820, "z_cam": 10,
                    "in_frame": True, "r_px": 20},
    }}
    by_frame = label_pin_boxes_by_frame(spec, [frame] * 90)
    assert len(by_frame) == 90
    assert len(by_frame[45]) == 2, by_frame[45]
    for x0, y0, x1, y1 in by_frame[45]:
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H


def test_pixel_depth_excludes_label_boxes(monkeypatch):
    from pathlib import Path

    import verify.verify_pixel_gate as gate

    frame, pill_box = _label_pill_frame()
    monkeypatch.setattr(
        gate, "_frame_gray_native", lambda *a, **k: frame)
    cards = [{"id": "c5_ref", "preset": "reference_end_card",
              "u_start": 0.82, "u_end": 0.98, "header": "REF",
              "rows": [{"label": "Distance", "value": "1 AU"}],
              "takeaway": ""}]
    blind = gate.pixel_depth_metrics(
        Path("master.mp4"), 45.0, cards=cards, truth={})
    assert blind["banding"] > gate.MAX_BANDING, blind
    aware = gate.pixel_depth_metrics(
        Path("master.mp4"), 45.0, cards=cards, truth={},
        label_exclude_boxes={0: [pill_box]})
    assert aware["banding"] is None, aware
    assert aware["banding_frames"][0]["label_exclude_boxes"] == 1
    assert aware["banding_frames"][0]["worst_tile"] is None


def _voyager_cards():
    import yaml

    spec = yaml.safe_load(
        (REPO / "films/voyager-light-day-v3/spec.yaml").read_text())
    return spec["hud"]["cards"]


def test_card_contrast_all_five_cards_pass_wcag():
    from hud_overlay.five_cards import card_box, render_card_image
    from verify.verify_pixel_gate import card_contrast_ratio

    truth = {"voyager_1_dist_au": 173.14}
    for card in _voyager_cards():
        frame = Image.new("RGB", (W, H), (5, 7, 11))
        layer = render_card_image(card, truth)
        frame.paste(layer, (0, 0), layer)
        box = card_box(card, truth)
        crop = np.asarray(
            frame.crop(tuple(int(v) for v in box)).convert("L"))
        got = card_contrast_ratio(crop)
        assert got["contrast"] is not None and got["contrast"] >= 4.5, (
            card["id"], got)


def test_card_contrast_rejects_grey_on_grey_and_blank():
    from verify.verify_pixel_gate import card_contrast_ratio

    crop = np.full((200, 800), 170, np.uint8)
    crop[80:110, 100:600] = 195  # faint text block
    assert card_contrast_ratio(crop)["contrast"] < 4.5
    blank = np.full((200, 800), 12, np.uint8)
    assert card_contrast_ratio(blank)["contrast"] is None


def test_pixel_depth_with_cards_on_synthetic_master(tmp_path: Path):
    """End-to-end: five card midpoints decoded native-res from mp4."""
    from hud_overlay.five_cards import render_card_image
    from verify.verify_pixel_gate import pixel_depth_metrics

    cards = _voyager_cards()
    truth = {"voyager_1_dist_au": 173.14}
    glow = (_radial_glow() / 255.0).astype(np.float32)
    from hud_overlay.composite import tpdf_dither_rgb24

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    duration, fps = 5.0, 5
    for idx in range(int(duration * fps)):
        t_sec = idx / fps
        rgb = np.stack([glow] * 3, axis=-1)
        frame = Image.fromarray(tpdf_dither_rgb24(rgb, seed=idx))
        for card in cards:
            if card["u_start"] * duration <= t_sec < card["u_end"] * duration:
                layer = render_card_image(card, truth)
                frame.paste(layer, (0, 0), layer)
        frame.save(frames_dir / f"frame_{idx:04d}.png")
    vid = tmp_path / "master.mp4"
    from hud_overlay.composite import (
        MASTER_CRF, MASTER_PIX_FMT, MASTER_PRESET, X264_PARAMS)

    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps),
         "-i", str(frames_dir / "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", MASTER_PIX_FMT,
         "-crf", str(MASTER_CRF),
         "-preset", MASTER_PRESET,
         "-x264-params", X264_PARAMS, str(vid)],
        check=True, timeout=300)
    depth = pixel_depth_metrics(vid, duration, cards=cards, truth=truth)
    assert depth["contrast_source"] == "card_boxes_wcag"
    assert len(depth["card_contrast"]) == 5
    assert all(r["contrast"] is not None and r["contrast"] >= 4.5
               for r in depth["card_contrast"]), depth["card_contrast"]
    # Production encode contract (+-4 dither, psy-rd) keeps decoded
    # banding under the 0.02 hard ceiling; None = no smooth tiles.
    assert depth["banding"] is None or depth["banding"] <= 0.02
    assert len(depth["banding_frames"]) == 5


# --- visual craft -----------------------------------------------------------

def test_occupancy_bounds_catch_speck_and_blowout():
    from verify.verify_visual_craft import check_visual_craft

    speck = np.full((H, W), 5, np.uint8)
    speck[950:970, 530:550] = 200
    report = check_visual_craft(speck, speck)
    assert not report["passed"]
    assert any("occupancy" in e for e in report["errors"])

    blowout = np.full((H, W), 90, np.uint8)
    assert not check_visual_craft(blowout, blowout)["passed"]

    hero = np.full((H, W), 5, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    hero[(xx - 540) ** 2 + (yy - 960) ** 2 < 330 ** 2] = 120
    report = check_visual_craft(hero, hero)
    assert report["passed"], report
    assert 0.045 <= report["metrics"]["frames"]["frame_0000"]["occupancy"] <= 0.58


def test_occupancy_excludes_card_boxes():
    from verify.verify_visual_craft import scene_occupancy

    frame = np.full((H, W), 5, np.uint8)
    frame[190:460, 64:1016] = 200  # card 1 box only
    assert scene_occupancy(frame) > 0.1
    assert scene_occupancy(frame, exclude_boxes=[(64, 190, 1016, 460)]) == 0.0


def test_golden_roundtrip_and_ssim_floor(tmp_path: Path):
    from verify.verify_visual_craft import (
        check_visual_craft, golden_budget, update_golden)

    hero = np.full((H, W), 5, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    hero[(xx - 540) ** 2 + (yy - 960) ** 2 < 330 ** 2] = 120
    metrics = update_golden("test-film", hero, hero, root=tmp_path)
    assert metrics["frames"]["frame_0000"]["bytes"] < 30 * 1024
    assert golden_budget(tmp_path)["within_budget"]

    same = check_visual_craft(hero, hero, slug="test-film",
                              golden_root=tmp_path)
    assert same["passed"], same
    assert same["metrics"]["frames"]["frame_0000"]["ssim"] >= 0.88

    moved = np.roll(hero, 300, axis=1)
    diff = check_visual_craft(moved, hero, slug="test-film",
                              golden_root=tmp_path)
    assert not diff["passed"]
    assert any("SSIM" in e for e in diff["errors"])


def test_missing_golden_warns_not_silent(tmp_path: Path):
    from verify.verify_visual_craft import check_visual_craft

    hero = np.full((H, W), 40, np.uint8)
    hero[:100] = 5
    report = check_visual_craft(hero, hero, slug="no-such-film",
                                golden_root=tmp_path)
    assert report["metrics"]["frames"]["frame_0000"]["golden_status"] == "missing"
    assert any("golden" in w for w in report["warnings"])


def test_surface_std_and_halo_excess_helpers():
    from verify.verify_visual_craft import halo_excess, surface_std

    flat = np.full((H, W), 5, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((xx - 540) ** 2 + (yy - 960) ** 2)
    flat[dist < 200] = 100
    assert surface_std(flat, (540, 960), 200) < 0.045
    assert halo_excess(flat, (540, 960), 200) < 0.03

    glow = flat.copy()
    glow[(dist >= 200) & (dist < 340)] = 60
    textured = glow.copy()
    textured[dist < 200] = (60 + (xx[dist < 200] % 90)).astype(np.uint8)
    assert surface_std(textured, (540, 960), 200) > 0.045
    assert halo_excess(glow, (540, 960), 200) >= 0.03


def test_golden_frames_readme_present():
    readme = REPO / "tests/golden_frames/README.md"
    assert readme.is_file()
    assert "update-golden" in readme.read_text()


def _hero_frame():
    hero = np.full((H, W), 5, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    hero[(xx - 540) ** 2 + (yy - 960) ** 2 < 330 ** 2] = 120
    return hero


def test_thumbnail_hero_disc_passes_speck_and_flat_fail():
    from verify.verify_visual_craft import check_visual_craft

    hero = _hero_frame()
    report = check_visual_craft(hero, hero)
    assert report["passed"], report
    thumb = report["metrics"]["thumbnail"]
    assert thumb["size"] == [270, 480]
    assert 0.045 <= thumb["occupancy"] <= 0.58
    assert thumb["contrast_p98_p50"] >= 0.15

    speck = np.full((H, W), 5, np.uint8)
    speck[950:970, 530:550] = 200
    report = check_visual_craft(speck, hero)
    assert not report["passed"]
    assert any("thumbnail occupancy" in e for e in report["errors"])
    assert any("thumbnail contrast" in e for e in report["errors"])
    assert report["metrics"]["thumbnail"]["contrast_p98_p50"] < 0.15

    flat = np.full((H, W), 90, np.uint8)
    report = check_visual_craft(flat, hero)
    assert not report["passed"]
    assert any("thumbnail contrast" in e for e in report["errors"])
    assert report["metrics"]["thumbnail"]["contrast_p98_p50"] == 0.0


def test_thumbnail_excludes_card1_box():
    from verify.verify_visual_craft import check_visual_craft, thumbnail_metrics

    hero = _hero_frame()
    card_box = (64, 190, 1016, 460)
    framed = hero.copy()
    framed[190:460, 64:1016] = 255  # bright card 1 over dark space
    plain = thumbnail_metrics(hero)
    excluded = thumbnail_metrics(framed, exclude_boxes=[card_box])
    assert abs(excluded["occupancy"] - plain["occupancy"]) < 0.03
    assert excluded["contrast_p98_p50"] >= 0.15
    # A bright card alone must not fake a readable hero thumbnail.
    card_only = np.full((H, W), 5, np.uint8)
    card_only[190:460, 64:1016] = 255
    got = thumbnail_metrics(card_only, exclude_boxes=[card_box])
    assert got["occupancy"] == 0.0 and got["contrast_p98_p50"] == 0.0
    report = check_visual_craft(framed, hero, exclude_boxes_0=[card_box])
    assert report["passed"], report


def _synthetic_spec(tmp_path: Path, duration=10.0, fps=25):
    # A schema-valid spec: visual craft loads the real spec for
    # HUD exclusion boxes, so the fixture must pass load_spec.
    import yaml

    cards = [
        {"id": "c1_hook", "preset": "hook_payoff_card",
         "u_start": 0.0, "u_end": 0.16,
         "headline": ["A signal takes a day"],
         "counter_key": "dist_au", "counter_label": "Distance",
         "counter_unit": "AU", "counter_fmt": "{:.1f}"},
        {"id": "c3_beat", "preset": "beat_card",
         "u_start": 0.4, "u_end": 0.6, "header": "1. THE MOON",
         "rows": [{"label": "Signal time", "value": "1.3 seconds"}]},
    ]
    spec = {"schema_version": 3, "slug": "synthetic-visual-craft",
            "duration_sec": duration,
            "fps": fps, "resolution": [W, H],
            "hook_opening": {"mode": "payoff_frame_zero"},
            "timeline": {"kind": "integrated_clock",
                         "start_yr": 0.0,
                         "clock_schedule": [
                             {"t_sec": 0.0,
                              "rate_yr_per_sec": 0.05,
                              "label": "SIM TIME"},
                             {"t_sec": duration,
                              "rate_yr_per_sec": 0.05,
                              "label": "SIM TIME"}]},
            "actors": [{"id": "main", "kind": "kepler_bodies",
                        "bodies": [{"name": "Earth",
                                    "semi_major_au": 1.0,
                                    "eccentricity": 0.0,
                                    "period_yr": 1.0,
                                    "m0_deg": 0.0}]}],
            "scale_map": {"scheme": "solar_system_log_v1",
                          "inner_scale": 3.0},
            "camera": {"rig": "continuous_orbit",
                       "dist_interp": "log",
                       "raw_keyframe_waiver_reason":
                           "synthetic visual-craft gate fixture",
                       "keyframes": [
                           {"t_sec": 0.0, "dist": 18.0,
                            "elev_deg": 18.0, "azim_deg": -162.0,
                            "target": "sun"},
                           {"t_sec": duration, "dist": 40.0,
                            "elev_deg": 24.0, "azim_deg": -132.0,
                            "target": "sun"}]},
            "hud": {"format": "five_cards_v1",
                    "min_card_gap_sec": 0.0,
                    "cards": [cards[0],
                {"id": "c2_beat", "preset": "beat_card",
                 "u_start": 0.2, "u_end": 0.36, "header": "2. MARS",
                 "rows": [{"label": "Signal time",
                           "value": "3 minutes"}]},
                cards[1],
                {"id": "c4_beat", "preset": "beat_card",
                 "u_start": 0.64, "u_end": 0.8,
                 "header": "3. JUPITER",
                 "rows": [{"label": "Signal time",
                           "value": "33 minutes"}]},
                {"id": "c5_ref", "preset": "reference_end_card",
                 "u_start": 0.84, "u_end": 1.0,
                 "header": "REFERENCE",
                 "rows": [{"label": "Distance",
                           "value": "173.1 AU"}]},
            ]}}
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return spec_path, cards


def _paint_card(frame, card, truth):
    from hud_overlay.five_cards import card_box

    box = card_box(card, truth, size=(W, H))
    out = frame.copy()
    out[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 255
    return out


def test_visual_craft_cli_out_dir_preview_comp(tmp_path: Path, capsys):
    """--out-dir/--spec: preview_comp nearest 0/mid, cards excluded."""
    import json

    from verify.verify_visual_craft import main

    spec_path, cards = _synthetic_spec(tmp_path)
    truth = {"dist_au": 173.14}
    out_dir = tmp_path / "out"
    comp = out_dir / "preview_comp"
    comp.mkdir(parents=True)
    (out_dir / "truth_summary.json").write_text(json.dumps(truth))
    hero = _hero_frame()
    speck = np.full((H, W), 5, np.uint8)
    speck[950:970, 530:550] = 200
    # Mid target is frame 125 (10s at 25fps): 124 hero, 249 speck.
    Image.fromarray(_paint_card(hero, cards[0], truth)).save(
        comp / "frame_0000.png")
    Image.fromarray(_paint_card(hero, cards[1], truth)).save(
        comp / "frame_0124.png")
    Image.fromarray(speck).save(comp / "frame_0249.png")

    rc = main(["--out-dir", str(out_dir), "--spec", str(spec_path),
               "--golden-root", str(tmp_path / "goldens")])
    report = json.loads(capsys.readouterr().out)
    assert rc == 0 and report["passed"], report
    assert report["source"]["mode"] == "preview_comp"
    assert report["source"]["slug"] == "synthetic-visual-craft"
    assert report["source"]["frame_mid"].endswith("frame_0124.png")
    # Missing goldens warn; occupancy + thumbnail still hard-gated.
    assert any("golden" in w for w in report["warnings"])
    assert report["metrics"]["thumbnail"]["contrast_p98_p50"] >= 0.15
    # Bright painted cards excluded: occupancy stays hero-only.
    for name in ("frame_0000", "frame_mid"):
        assert report["metrics"]["frames"][name]["occupancy"] < 0.25, report
    assert report["metrics"]["thumbnail"]["occupancy"] < 0.25


def test_visual_craft_cli_master_and_out_dir_fallback(tmp_path: Path, capsys):
    """--master extracts 0/mid; --out-dir alone falls back to master."""
    import json

    from verify.verify_visual_craft import main

    spec_path, cards = _synthetic_spec(tmp_path, duration=2.0, fps=25)
    truth = {"dist_au": 173.14}
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "truth_summary.json").write_text(json.dumps(truth))
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    hero = _hero_frame()
    for idx in range(50):
        card = cards[0] if idx < 8 else cards[1] if 20 <= idx < 30 else None
        frame = _paint_card(hero, card, truth) if card else hero
        Image.fromarray(frame).save(frames_dir / f"frame_{idx:04d}.png")
    master = out_dir / "master.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", "25",
         "-i", str(frames_dir / "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
         "-preset", "ultrafast", str(master)],
        check=True, timeout=300)

    for argv in (
            ["--out-dir", str(out_dir), "--spec", str(spec_path),
             "--master", str(master)],
            ["--out-dir", str(out_dir), "--spec", str(spec_path),
             "--master"],
            ["--out-dir", str(out_dir), "--spec", str(spec_path)]):
        rc = main(argv + ["--golden-root", str(tmp_path / "goldens")])
        report = json.loads(capsys.readouterr().out)
        assert rc == 0 and report["passed"], (argv, report)
        assert report["source"]["mode"] == "master"
        assert report["source"]["t_mid"] == 1.0
        assert report["metrics"]["thumbnail"]["contrast_p98_p50"] >= 0.15


def _panning_sky_frames(kind, n_frames=60):
    """Near-flat dark gradient, slow pan, bright disc/stars.

    Reproduces the Dec 16, 2026 Mac-rebuild Mach fails
    (planets-at-moon-distance 0.0493, ton618-kerr 0.0326,
    same-stars recut 0.0354 vs ceiling 0.02): slope well under
    1 LSB per 64px tile, so x264 motion-compensates the gradient
    and discards per-pixel white dither. White +-4 at crf 16
    scored 0.028..0.124 decoded on these fixtures.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(3)
    star_x = rng.integers(0, W, 1500)
    star_y = rng.integers(0, H, 1500)
    for idx in range(n_frames):
        shift = idx * 2.0
        if kind == "dark_blue":
            v = 6 + 7 * (((yy + shift) % H) / H) \
                + 2 * np.sin((xx - shift) / W * 6.28)
            rgb = np.stack([v * 0.55, v * 0.85, v * 1.7], axis=-1)
            rgb[star_y, (star_x + idx * 2) % W] = 200
        else:  # warm field with a bright disc, planets card-5-like
            v = 44 + 14 * (((yy + idx * 1.5) % H) / H) \
                + 3 * np.sin((xx + idx) / W * 3.14159)
            rgb = np.stack([v * 1.23, v * 0.94, v * 0.40], axis=-1)
            r = np.sqrt((xx - (540 + idx * 2.0)) ** 2
                        + (yy - (700 + idx * 1.0)) ** 2)
            disc = np.clip((420 - r) / 60, 0, 1)[..., None]
            rgb = rgb * (1 - disc) \
                + np.array([190, 150, 90], np.float32) * disc
            rgb[star_y[:900], star_x[:900]] = 220
        yield (rgb / 255.0).astype(np.float32)


def test_panning_near_flat_sky_encode_under_banding_ceiling(tmp_path):
    """Two-scale sky grain +-5 + crf 15/aq 1.00 holds the ceiling.

    Encodes through the production pipe (encode_master_pipe
    defaults) at the dither amplitude the three failing specs
    declare, then scores decoded native-res frames with the
    production metric. Ceiling is the unchanged 0.02; measured
    0.0003..0.0011 on these fixtures Dec 16, 2026.
    """
    import wave

    from hud_overlay.composite import encode_master_pipe
    from verify.verify_pixel_gate import MAX_BANDING, mach_banding_score

    assert MAX_BANDING == 0.02
    wav = tmp_path / "silence.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00\x00\x00" * 48000 * 2)
    # Control: without grain the dark-blue fixture encodes
    # terraced and fails the ceiling, so the pass below is the
    # grain + encode contract, not an easy fixture.
    control_vid = tmp_path / "control.mp4"
    encode_master_pipe(_panning_sky_frames("dark_blue"), wav,
                       control_vid, fps=30, width=W, height=H,
                       dither=False)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "0.5", "-i",
         str(control_vid), "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True, timeout=120).stdout
    control = mach_banding_score(
        np.frombuffer(raw, dtype=np.uint8).reshape(H, W))["score"]
    assert control is not None and control > MAX_BANDING, control
    for kind in ("dark_blue", "warm_disc"):
        vid = tmp_path / f"{kind}.mp4"
        encode_master_pipe(_panning_sky_frames(kind), wav, vid,
                           fps=30, width=W, height=H,
                           dither_amplitude_lsb=5.0)
        for at_sec in (0.5, 1.5):
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", str(at_sec),
                 "-i", str(vid), "-frames:v", "1", "-f", "rawvideo",
                 "-pix_fmt", "gray", "-"],
                capture_output=True, timeout=120).stdout
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(H, W)
            got = mach_banding_score(frame)
            assert got["score"] is None or got["score"] <= MAX_BANDING, (
                kind, at_sec, got)


def test_visual_craft_hud_boxes_are_drawn_boxes():
    """Occupancy excludes the HUD boxes composite actually draws,
    at the time it draws them.

    Spark closure Dec 16, 2026: visual craft built a spec stub
    without hud, so mission/Lissajous boxes sat at legacy slots
    (Cassini pill excluded y180, drawn y377; Jupiter Lissajous
    excluded x676..1016, drawn x550..890). Spark closure Dec 17,
    2026: the static set was excluded at every time, including
    Jupiter t=0/22.5 before the panel fades in at 25-32 s.
    Assert drawn positions and timing, not resolver equality.
    Labels on with no anchors must warn, not count pills as
    scene silently.
    """
    from verify.verify_visual_craft import _hud_exclude_boxes

    cassini = REPO / "films/probes-saturn-cassini/spec.yaml"
    per_time, warnings = _hud_exclude_boxes(
        cassini, (1080, 1920), times=(0.0, 10.0), dirs=[])
    assert per_time[0] and per_time[0][0][1] == 377.0, per_time
    assert per_time[1] == per_time[0]
    assert any("screen_anchors" in w for w in warnings)

    jupiter = REPO / "films/jupiter-moons-laplace-resonance/spec.yaml"
    per_time, warnings = _hud_exclude_boxes(
        jupiter, (1080, 1920), times=(0.0, 22.5, 36.0), dirs=[])
    panel = (550.0, 423.0, 890.0, 1067.0)
    assert panel not in per_time[0]
    assert panel not in per_time[1]
    assert panel in per_time[2]
    assert any("screen_anchors" in w for w in warnings)
