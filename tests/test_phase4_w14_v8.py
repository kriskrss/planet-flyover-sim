"""Rig v8 Phase 4 (W1.4) tests: motion gate, V3/V5/luma/banding/BH fixes, adaptive dither, multithreaded composite."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def _encode_rgb_frames(frames: list[np.ndarray], out_mp4: Path, fps: int = 30) -> Path:
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-preset", "ultrafast",
            "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0
    return out_mp4


def _make_textured_scene(h: int = 640, w: int = 360) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), [5, 7, 11], dtype=np.float32)
    # Textured planet + ring + stars
    dist = np.hypot(xx - w * 0.5, yy - h * 0.48)
    disc = dist <= 85.0
    tex = 0.55 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 8.0) + 0.1 * np.sin((xx + yy) / 11.0)
    img[disc, 0] = np.clip(tex[disc] * 210, 0, 255)
    img[disc, 1] = np.clip(tex[disc] * 175, 0, 255)
    img[disc, 2] = np.clip(tex[disc] * 120, 0, 255)
    # Deterministic stars
    rng = np.random.default_rng(123)
    for _ in range(180):
        sy = int(rng.integers(20, h - 20))
        sx = int(rng.integers(20, w - 20))
        img[sy - 1:sy + 2, sx - 1:sx + 2] = 225.0
    return np.clip(img, 0, 255).astype(np.uint8)


# --- 1 & 2. OpenCV motion gate + synthetic fixtures ---


def test_verify_motion_requires_opencv_and_fails_loud_when_absent(monkeypatch):
    import verify.verify_motion as vm

    cv2 = vm._require_cv2()
    assert hasattr(cv2, "calcOpticalFlowFarneback")
    assert hasattr(cv2, "findHomography")
    assert hasattr(cv2, "estimateAffinePartial2D")
    assert hasattr(cv2, "goodFeaturesToTrack")

    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(RuntimeError, match="opencv-python-headless"):
        vm.verify_motion("nonexistent.mp4")


def test_motion_gate_fails_frozen_frame_with_6lsb_dither(tmp_path: Path):
    from verify.verify_motion import verify_motion

    base = _make_textured_scene(640, 360).astype(np.float32)
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(45):  # 1.5s @ 30fps
        tpdf = (
            rng.random(base.shape, dtype=np.float32)
            + rng.random(base.shape, dtype=np.float32)
            - 1.0
        ) * 6.0
        frames.append(np.clip(np.round(base + tpdf), 0, 255).astype(np.uint8))

    mp4 = _encode_rgb_frames(frames, tmp_path / "frozen_6lsb.mp4", fps=30)
    res_s1 = verify_motion(mp4, stride=1)
    res_s2 = verify_motion(mp4, stride=2)
    assert res_s1["passed"] is False, res_s1
    assert res_s2["passed"] is False, res_s2
    assert any("FROZEN_WINDOW" in e for e in res_s1["errors"]), res_s1["errors"]
    assert any("FROZEN_WINDOW" in e for e in res_s2["errors"]), res_s2["errors"]


def test_motion_gate_fails_ken_burns_still_pan_zoom_and_with_counter(tmp_path: Path):
    import cv2
    from verify.verify_motion import verify_motion

    base = _make_textured_scene(640, 360)
    h, w = base.shape[:2]
    cx, cy = w * 0.5, h * 0.5

    kb_plain = []
    kb_counter = []
    for f in range(90):  # 3.0s @ 30fps
        t = f / 90.0
        scale = 1.0 + 0.14 * t
        tx, ty = -18.0 * t, -20.0 * t
        M = np.array(
            [[scale, 0.0, cx * (1.0 - scale) + tx], [0.0, scale, cy * (1.0 - scale) + ty]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kb_plain.append(warped)

        with_cnt = warped.copy()
        # Animated HUD counter in bottom-left safe zone (inside default bottom HUD mask)
        cv2.putText(
            with_cnt,
            f"ORBITS {f * 13:04d}",
            (18, 560),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 210, 125),
            2,
        )
        kb_counter.append(with_cnt)

    mp4_plain = _encode_rgb_frames(kb_plain, tmp_path / "kb_plain.mp4", fps=30)
    mp4_cnt = _encode_rgb_frames(kb_counter, tmp_path / "kb_counter.mp4", fps=30)

    r_plain = verify_motion(mp4_plain)
    r_cnt = verify_motion(mp4_cnt)
    assert r_plain["passed"] is False, r_plain
    assert any("KEN_BURNS_STILL_PAN_ZOOM" in e for e in r_plain["errors"]), r_plain["errors"]
    assert r_cnt["passed"] is False, r_cnt
    assert any("KEN_BURNS_STILL_PAN_ZOOM" in e for e in r_cnt["errors"]), r_cnt["errors"]


def test_motion_gate_passes_real_parallax_and_deforming_motion(tmp_path: Path):
    import cv2
    from verify.verify_motion import verify_motion

    h, w = 640, 360
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for f in range(90):  # 3.0s @ 30fps
        img = np.full((h, w, 3), [5, 7, 11], dtype=np.uint8)
        ang1 = 0.09 * f
        ang2 = -0.14 * f
        # Primary orbiting planet with internal rotating bands
        p1x = int(w * 0.5 + 95 * math.cos(ang1))
        p1y = int(h * 0.46 + 115 * math.sin(ang1))
        d1 = np.hypot(xx - p1x, yy - p1y)
        m1 = d1 <= 38
        band = (140 + 80 * np.sin((xx - p1x) / 4.5 + f * 0.25)).astype(np.uint8)
        img[m1, 0] = band[m1]
        img[m1, 1] = np.clip(band[m1].astype(int) - 25, 0, 255).astype(np.uint8)
        img[m1, 2] = 95

        # Counter-orbiting second planet (independent velocity -> parallax/non-rigid)
        p2x = int(w * 0.5 + 125 * math.cos(ang2 + 1.2))
        p2y = int(h * 0.46 + 75 * math.sin(ang2 + 1.2))
        cv2.circle(img, (p2x, p2y), 24, (110, 195, 245), -1)

        # Growing orbital chord connecting the two bodies
        cv2.line(img, (p1x, p1y), (p2x, p2y), (180, 160, 110), 2)
        # Borderless HUD text at top and bottom (must not cause false-fail)
        cv2.putText(img, "VENUS + EARTH", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (168, 230, 207), 2)
        cv2.putText(img, f"{f:03d} DAYS", (20, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 210, 125), 2)
        frames.append(img)

    mp4 = _encode_rgb_frames(frames, tmp_path / "real_parallax.mp4", fps=30)
    r_s1 = verify_motion(mp4, stride=1)
    r_s2 = verify_motion(mp4, stride=2)
    assert r_s1["passed"] is True, r_s1["errors"]
    assert r_s2["passed"] is True, r_s2["errors"]


# --- 3. V3 / V5 / _as_luma / Banding / verify_bh_shadow (P1-6) ---


def test_v3_gradient_std_rejects_flat_cutout_passes_textured_disc():
    from verify.visual_bar_v7 import GRADIENT_STD_PLASMA_MIN, gradient_std

    h, w = 480, 480
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - 240.0, yy - 240.0)
    r = 120.0

    # Flat white circle on black space: sharp outer rim at dist==r, flat interior.
    flat_circle = np.zeros((h, w, 3), dtype=np.uint8)
    flat_circle[dist <= r] = 240
    g_flat = gradient_std(flat_circle, (240.0, 240.0), r)
    assert g_flat < GRADIENT_STD_PLASMA_MIN, f"flat cutout leaked past V3: {g_flat}"

    # Textured plasma disc: rich interior filaments.
    plasma = np.zeros((h, w, 3), dtype=np.uint8)
    tex = np.clip(130 + 95 * np.sin(xx / 5.0) * np.cos(yy / 6.0), 0, 255).astype(np.uint8)
    for c in range(3):
        plasma[..., c] = np.where(dist <= r, tex, 5)
    g_plasma = gradient_std(plasma, (240.0, 240.0), r)
    assert g_plasma >= GRADIENT_STD_PLASMA_MIN, f"textured plasma failed V3: {g_plasma}"


def test_v5_checks_all_sampled_u_not_only_mid():
    from verify.visual_bar_v7 import check_v7

    # Build a passing structured frame + a whiteout frame + an underexposed frame.
    h, w = 480, 270
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - w / 2, yy - h / 2)
    disc = dist <= 75
    tex = 0.55 + 0.35 * np.sin(xx / 5.0) * np.cos(yy / 7.0)
    good = np.zeros((h, w, 3), dtype=float)
    for c, tint in enumerate((0.4, 0.6, 1.0)):
        good[..., c] = np.where(disc, tex * tint, 0.01)
    good += (np.clip(1.0 - dist / 160.0, 0, 1) ** 2 * 0.16)[..., None]
    good[dist < 18] = 0.95
    good_u8 = np.clip(good * 255, 0, 255).astype(np.uint8)

    whiteout = good_u8.copy()
    whiteout[100:260, 40:230] = 255  # >15% clipped whiteout

    dim = (good_u8.astype(float) * 0.30).astype(np.uint8)

    anchor = {
        "name": "TON 618", "u": w / 2, "v": h / 2, "r_px": 75,
        "in_frame": True, "visual_kind": "plasma", "emissive": True, "featured": True,
    }
    # Blowout at u=0.0 while u=0.50 (mid) is clean -> MUST FAIL naming u=0.00.
    samples_blowout = [
        {"u": 0.0, "frame": whiteout, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.25, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.50, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.85, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
    ]
    r_blow = check_v7(samples_blowout, banding=0.005, wcag=7.0, adjacent_occupancies=[(0.2, 0.2)] * 4, awe=True)
    assert any("V5 white_frac" in e and "u=0.00" in e for e in r_blow["errors"]), r_blow["errors"]
    assert len(r_blow["metrics"]["v5_per_u"]) == 4

    # Under-exposure at u=0.85 while u=0.50 is clean -> MUST FAIL naming u=0.85.
    samples_dim = [
        {"u": 0.0, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.25, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.50, "frame": good_u8, "exclude_boxes": [], "anchors": [anchor]},
        {"u": 0.85, "frame": dim, "exclude_boxes": [], "anchors": [anchor]},
    ]
    r_dim = check_v7(samples_dim, banding=0.005, wcag=7.0, adjacent_occupancies=[(0.2, 0.2)] * 4, awe=True)
    assert any("V5 p99.5" in e and "u=0.85" in e for e in r_dim["errors"]), r_dim["errors"]


def test_as_luma_dtype_guard_and_bt709_parity(tmp_path: Path):
    from verify.verify_visual_craft import _as_luma

    # uint8 near-black (1s) must stay 1, never multiply by 255!
    u8_2d = np.ones((32, 32), dtype=np.uint8)
    u8_3d = np.ones((32, 32, 3), dtype=np.uint8)
    assert int(_as_luma(u8_2d).max()) == 1
    assert int(_as_luma(u8_3d).max()) == 1

    # float 0..1 scales to 0..255 with BT.709
    f32_3d = np.zeros((16, 16, 3), dtype=np.float32)
    f32_3d[..., 0] = 1.0  # pure red -> BT.709 = 0.2126 * 255 = 54 (BT.601 would be 76)
    assert int(_as_luma(f32_3d)[0, 0]) == round(0.2126 * 255.0)

    # PIL RGB and saved PNG path match NumPy BT.709 exactly
    rgb_u8 = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb_u8[..., 0] = 255
    pil_img = Image.fromarray(rgb_u8, mode="RGB")
    png_path = tmp_path / "red.png"
    pil_img.save(png_path)
    np_luma = _as_luma(rgb_u8)
    pil_luma = _as_luma(pil_img)
    path_luma = _as_luma(png_path)
    assert np.array_equal(np_luma, pil_luma)
    assert np.array_equal(np_luma, path_luma)
    assert int(np_luma[0, 0]) == 54


def test_banding_clean_sky_passes_and_scales_with_resolution():
    import verify.verify_pixel_gate as gate

    # Flat #05070B clean sky at 720x1280: >90% dark pixels, tiles==0, flat_tiles>0 -> PASS clean sky.
    h, w = 1280, 720
    sky = np.full((h, w), 7, dtype=np.uint8)
    b = gate.mach_banding_score(sky)
    assert b["score"] is None
    assert b["tiles"] == 0
    assert b["flat_tiles"] > 0
    assert b["frame_px"] == h * w

    depth = {
        "contrast": 9.0,
        "banding": None,
        "ssim": None,
        "card_contrast": [{"card": 1, "at_sec": 1.0, "contrast": 9.0}],
        "banding_frames": [{"card": 1, "at_sec": 1.0, **b}],
        "contrast_source": "card_boxes_wcag",
    }
    orig = gate.pixel_depth_metrics
    gate.pixel_depth_metrics = lambda *a, **k: depth
    try:
        errors, warnings, metrics = [], [], {}
        gate._apply_pixel_depth(
            Path("x.mp4"), 10.0, [], metrics, errors, warnings,
            None, None, None, None, cards=[{"id": "c1"}], width=w, height=h,
        )
    finally:
        gate.pixel_depth_metrics = orig
    assert not errors, errors
    assert depth["banding_status"] == "pass_clean_sky"

    # Unexplained dark unscored frame scales with h*w (720*1280, NOT 1080*1920):
    # 50% of 720*1280 = 460,800 px (< 40% of 1080*1920 = 829,440), so old hardcoded
    # threshold would have missed it while h*w catches it.
    depth_unexp = {
        "contrast": 9.0,
        "banding": None,
        "ssim": None,
        "card_contrast": [{"card": 1, "at_sec": 1.0, "contrast": 9.0}],
        "banding_frames": [{
            "card": 1, "at_sec": 1.0, "score": None, "tiles": 0,
            "dark_px": 0, "dark_total_px": int(0.50 * h * w),
            "flat_tiles": 0, "steep_tiles": 0, "frame_px": h * w,
        }],
        "contrast_source": "card_boxes_wcag",
    }
    gate.pixel_depth_metrics = lambda *a, **k: depth_unexp
    try:
        errors2, warnings2, metrics2 = [], [], {}
        gate._apply_pixel_depth(
            Path("x.mp4"), 10.0, [], metrics2, errors2, warnings2,
            None, None, None, None, cards=[{"id": "c1"}], width=w, height=h,
        )
    finally:
        gate.pixel_depth_metrics = orig
    assert any("unscored" in e for e in errors2), errors2


def test_verify_bh_shadow_reads_baked_truth_and_fails_2x_wrong_radius(tmp_path: Path):
    from verify.verify_bh_shadow import shadow_radius_km, verify_baked_bh_truth

    pinned = json.loads((REPO / "data" / "scale_ladders_pinned.json").read_text())["black_holes"]
    sgra = next(r for r in pinned if r["name"] == "Sagittarius A*")
    ok_mass = float(sgra["mass_msun"])

    # Valid baked truth + anchors -> PASS
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    np.savez(
        good_dir / "truth_frames.npz",
        actor_ladder_names=np.array(["Sagittarius A*"]),
        actor_ladder_sizes=np.array([ok_mass]),
        bh_shadow_radius_km=np.array([shadow_radius_km(ok_mass)]),
    )
    (good_dir / "screen_anchors.json").write_text(
        json.dumps({"frames": [{"anchors": {"Sagittarius A*": {"r_px": 120.0, "in_frame": True}}}]})
    )
    assert verify_baked_bh_truth(good_dir, pinned) == []

    # 2x wrong BH radius / mass in truth_frames.npz -> FAIL
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    np.savez(
        bad_dir / "truth_frames.npz",
        actor_ladder_names=np.array(["Sagittarius A*"]),
        actor_ladder_sizes=np.array([ok_mass * 2.0]),
        bh_shadow_radius_km=np.array([shadow_radius_km(ok_mass) * 2.0]),
    )
    errs = verify_baked_bh_truth(bad_dir, pinned)
    assert len(errs) >= 2, errs
    assert any("Sagittarius A*" in e for e in errs)


# --- 4 & 5. Adaptive dither, occupancy floor, gate wiring, composite determinism ---


def test_adaptive_dither_zero_grain_on_flat_sky_and_clamped_cap():
    from hud_overlay.composite import (
        DEFAULT_DITHER_AMPLITUDE_LSB,
        MAX_DITHER_AMPLITUDE_LSB,
        _spec_dither_amplitude,
        tpdf_dither_rgb24,
    )
    from types import SimpleNamespace

    assert DEFAULT_DITHER_AMPLITUDE_LSB == MAX_DITHER_AMPLITUDE_LSB == 1.5

    # Flat #05070B sky: grad == 0 -> strictly ZERO grain!
    sky = np.zeros((256, 256, 3), dtype=np.float32)
    sky[..., 0] = 5.0 / 255.0
    sky[..., 1] = 7.0 / 255.0
    sky[..., 2] = 11.0 / 255.0
    plain = np.clip(np.round(sky * 255.0), 0, 255).astype(np.uint8)
    dithered_sky = tpdf_dither_rgb24(sky, seed=42, amplitude_lsb=6.0)
    assert np.array_equal(dithered_sky, plain), "Flat sky must receive 0 grain"

    # Dark gradient: receives adaptive dither, strictly clamped to <= 1.5 LSB even if caller asks 6.0.
    yy, xx = np.mgrid[0:256, 0:256]
    grad = np.clip((6.0 + (xx + yy) * 0.12) / 255.0, 0.0, 1.0).astype(np.float32)
    rgb = np.stack([grad] * 3, axis=-1)
    plain_g = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    d6 = tpdf_dither_rgb24(rgb, seed=9, amplitude_lsb=6.0)
    d15 = tpdf_dither_rgb24(rgb, seed=9, amplitude_lsb=1.5)
    assert np.array_equal(d6, d15)
    assert not np.array_equal(d15, plain_g)
    assert int(np.abs(d15.astype(int) - plain_g.astype(int)).max()) <= 2

    # Spec clamping
    fake_spec = SimpleNamespace(look=SimpleNamespace(dither_amplitude_lsb=6.0))
    assert _spec_dither_amplitude(fake_spec) == 1.5


def test_occupancy_luma_above_dither_floor_and_composite_parallel_determinism(tmp_path: Path):
    from hud_overlay.composite import _pipe_frames_parallel, tpdf_dither_rgb24
    from verify.verify_visual_craft import OCCUPANCY_LUMA

    assert OCCUPANCY_LUMA == 14

    # Verify _pipe_frames_parallel produces byte-identical frames for workers=1 vs workers=4
    h, w = 160, 90
    yy, xx = np.mgrid[0:h, 0:w]
    n_frames = 12

    def make_rgb(idx: int) -> bytes:
        g = np.clip((8.0 + (xx + yy + idx * 2) * 0.15) / 255.0, 0.0, 1.0).astype(np.float32)
        rgb = np.stack([g, g * 0.9, g * 1.1], axis=-1)
        return tpdf_dither_rgb24(rgb, seed=idx).tobytes()

    wav = tmp_path / "silence.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00\x00\x00" * 48000)

    out1 = _pipe_frames_parallel(n_frames, make_rgb, wav, tmp_path / "w1.mp4", fps=30, width=w, height=h, workers=1)
    out4 = _pipe_frames_parallel(n_frames, make_rgb, wav, tmp_path / "w4.mp4", fps=30, width=w, height=h, workers=4)

    raw1 = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out1), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    raw4 = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    assert raw1 == raw4


def test_gate_results_wires_motion_and_pixel_gate_for_ig_mp4(tmp_path: Path, monkeypatch):
    import tools.gate_results as gr

    assert "verify_motion" in gr.GATES["film_cd"]
    film = tmp_path / "film"
    (film / "out").mkdir(parents=True)
    (film / "spec.yaml").write_text("slug: wire-test\nduration_sec: 10\n")
    (film / "out" / "master.mp4").write_bytes(b"master")
    (film / "out" / "ig.mp4").write_bytes(b"ig")

    calls: list[list[str]] = []

    def fake_run(command, cwd, repo_root):
        calls.append(command)
        return {"command": command, "returncode": 0, "output_tail": ["ok"]}

    monkeypatch.setattr(gr, "_run", fake_run)
    record = gr.write_gate_results(film)
    assert record["passed"] is True
    motion_calls = [c for c in calls if c[2] == "verify.verify_motion"]
    pixel_calls = [c for c in calls if c[2] == "verify.verify_pixel_gate"]
    assert any("master.mp4" in a for c in motion_calls for a in c)
    assert any("ig.mp4" in a for c in motion_calls for a in c)
    assert any("master.mp4" in a for c in pixel_calls for a in c)
    assert any("ig.mp4" in a for c in pixel_calls for a in c)


def test_verify_pixels_catches_frame0_banding_and_honest_10bit_decode(tmp_path: Path):
    """verify_pixels samples Frame 0 + multiple u honestly without 10-bit swscale dither hiding terraces."""
    from verify.verify_pixel_gate import BANDING_SAMPLE_US, verify_pixels

    h, w = 640, 360
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    # Quantized Mach staircase on frame 0 only; clean flat #05070B sky on all later frames.
    stair_u8 = np.clip(np.round(48.0 * np.exp(-r * 2.2) + 6.0), 0, 255).astype(np.uint8)
    stair_rgb = np.stack([stair_u8, stair_u8, stair_u8], axis=-1)
    clean_rgb = np.full((h, w, 3), [5, 7, 11], dtype=np.uint8)

    # Encode 10-bit master where ONLY frame 0 has the quantized staircase (frames 1..59 clean sky).
    mp4 = tmp_path / "f0_stair_10bit.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-profile:v", "high10", "-pix_fmt", "yuv420p10le",
            "-crf", "16", "-preset", "ultrafast", str(mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(stair_rgb.tobytes())
    for _ in range(59):
        proc.stdin.write(clean_rgb.tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0

    rep = verify_pixels(
        mp4, expect_width=w, expect_height=h,
        expect_duration_sec=2.0, expect_fps=30.0,
        has_cards=False,
    )
    assert rep["passed"] is False, rep
    assert any("Mach banding" in e for e in rep["errors"]), rep["errors"]
    sampled_us = [f.get("u") for f in rep["metrics"]["depth"]["banding_frames"]]
    assert sampled_us == list(BANDING_SAMPLE_US)
    assert rep["metrics"]["depth"]["banding_frames"][0]["score"] > 0.02


def test_production_encode_holds_frame0_banding_under_015_both_master_and_ig(tmp_path: Path):
    """Production CRF 18/19 + intra-preserving x264 params + <=1.5 LSB adaptive dither hold <=0.015 on Frame 0 both master and ig."""
    from hud_overlay.composite import (
        IG_CRF,
        MASTER_CRF,
        MASTER_PIX_FMT,
        MASTER_PRESET,
        X264_PARAMS,
        _pipe_frames_parallel,
        encode_ig_mp4,
        tpdf_dither_rgb24,
    )
    from verify.verify_pixel_gate import verify_pixels

    h, w = 640, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    base_glow = np.clip((52.0 * np.exp(-r * 2.2) + 5.0) / 255.0, 0.0, 1.0).astype(np.float32)

    def render_fn(idx: int) -> bytes:
        shift = np.float32(idx * 0.002)
        g = np.clip(base_glow + shift * (r < 0.8), 0.0, 1.0)
        rgb = np.stack([g, g * np.float32(0.95), g * np.float32(0.85)], axis=-1)
        return tpdf_dither_rgb24(rgb, seed=idx, amplitude_lsb=1.5).tobytes()

    wav = tmp_path / "silence.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00\x00\x00" * 48000 * 2)

    master = tmp_path / "master.mp4"
    ig = tmp_path / "ig.mp4"
    _pipe_frames_parallel(
        60, render_fn, wav, master, fps=30, width=w, height=h,
        crf=MASTER_CRF, preset=MASTER_PRESET, x264_params=X264_PARAMS,
        pix_fmt=MASTER_PIX_FMT, workers=4,
    )
    encode_ig_mp4(master, ig, duration_sec=2.0, crf=IG_CRF, preset=MASTER_PRESET, x264_params=X264_PARAMS)

    for label, mp4 in (("master", master), ("ig", ig)):
        rep = verify_pixels(
            mp4, expect_width=w, expect_height=h,
            expect_duration_sec=2.0, expect_fps=30.0,
            has_cards=False,
        )
        assert rep["passed"] is True, (label, rep["errors"])
        b = rep["metrics"]["depth"]["banding"]
        assert b is None or b <= 0.015, (label, b, rep["metrics"]["depth"]["banding_frames"])
