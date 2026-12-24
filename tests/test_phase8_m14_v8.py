"""Rig v8 Phase 8 (M1.4) tests: split_view.py + hybrid_overlay.py.

Covers:
- Dual-camera frame synchronization & zero sync drift (frame + coordinate time).
- Exact Schwarzschild dual proper-time clock dilation (flat vs curved).
- Strict zero-tpad enforcement (source inspection + short-clip rejection + cloned-frame scan).
- Strict zero aspect-ratio mask drift (exact match accepted; 16:9 / 4:3 / warped rejected loud).
- Explicit trim_to_spec behavior on longer clips vs unconditional refusal on shorter clips.
- Borderless safe-zone verification (no five_cards boxes).
- HybridSpec transport='hybrid_overlay' + hash-bound gate_record / gate_results validation.
- End-to-end short proof render + real OpenCV verify_motion PASS (and Ken-Burns FAIL).
"""

from __future__ import annotations

import inspect
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blender_kit import split_view
from blender_kit.split_view import (
    SplitViewConfig,
    SplitViewError,
    aspect_drift_pct,
    compose_dual_frame_dirs,
    compose_split_frame,
    compute_dual_proper_time_clocks,
    pane_geometry,
    render_dual_clock_overlay,
    render_spacetime_dilation_proof,
    schwarzschild_dilation_factor,
    validate_dual_streams,
)
from hud_overlay.safe_zones import BBox, is_box_in_safe_zone
from sim_core.spec_schema import HybridSpec
from tools import hybrid_overlay
from tools.gate_record import compile_pack
from tools.gate_results import HYBRID_OVERLAY_SCHEMA, validate_hybrid_overlay_report
from tools.hybrid_overlay import (
    HybridOverlayError,
    composite_hybrid_overlay,
    compute_aspect_and_mask_drift,
    detect_cloned_frames,
    generate_synthetic_turbulent_base,
    probe_video_strict,
    render_borderless_counter_overlay,
    validate_base_clip,
)


def _encode_rgb_frames_mp4(frames: np.ndarray, out_mp4: Path, fps: int = 30) -> Path:
    n, h, w, _ = frames.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "ultrafast",
        "-an",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(frames, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    assert proc.wait() == 0, err
    return out_mp4


# ---------------------------------------------------------------------------
# 1. No-tpad contract (static & runtime)
# ---------------------------------------------------------------------------

def test_zero_tpad_in_split_view_and_hybrid_overlay_source():
    """Neither module may construct an ffmpeg tpad filter."""
    sv_src = inspect.getsource(split_view)
    ho_src = inspect.getsource(hybrid_overlay)
    assert "tpad=" not in sv_src
    assert "tpad=" not in ho_src
    assert "stop_mode=clone" not in sv_src
    assert "stop_mode=clone" not in ho_src


# ---------------------------------------------------------------------------
# 2. Split-screen geometry, sync lock, and Schwarzschild dual clocks
# ---------------------------------------------------------------------------

def test_pane_geometry_top_bottom_and_left_right():
    pa, pb, div = pane_geometry(1080, 1920, "top_bottom", divider_px=2)
    assert pa.width == 1080 and pb.width == 1080
    assert pa.height == pb.height == 959
    assert div == (0, 959, 1080, 961)
    assert pa.height + (div[3] - div[1]) + pb.height == 1920

    pl, pr, div_lr = pane_geometry(1080, 1920, "left_right", divider_px=2)
    assert pl.height == pr.height == 1920
    assert pl.width == pr.width == 539
    assert div_lr == (539, 0, 541, 1920)
    assert pl.width + (div_lr[2] - div_lr[0]) + pr.width == 1080


def test_schwarzschild_dual_proper_time_clocks_exact():
    # Hovering at r = 1.5 r_s (photon sphere): dtau/dt = sqrt(1 - 2/3) = sqrt(1/3)
    factor = schwarzschild_dilation_factor(1.5)
    assert abs(factor - math.sqrt(1.0 / 3.0)) < 1e-12

    # Hovering at r = 4/3 r_s: exact 0.5000 dilation
    assert abs(schwarzschild_dilation_factor(4.0 / 3.0) - 0.5) < 1e-12

    # Circular geodesic at ISCO r = 3 r_s: beta = sqrt(1/6) => dtau/dt = sqrt(1/2)
    isco_factor = schwarzschild_dilation_factor(3.0, orbital_beta=math.sqrt(1.0 / 6.0))
    assert abs(isco_factor - math.sqrt(0.5)) < 1e-12

    # Inside or on event horizon must fail loud
    with pytest.raises(SplitViewError):
        schwarzschild_dilation_factor(1.0)
    with pytest.raises(SplitViewError):
        schwarzschild_dilation_factor(0.8)

    clocks = compute_dual_proper_time_clocks(90, fps=30.0, r_over_rs=1.5, sim_time_scale=4.0)
    assert len(clocks) == 90
    assert clocks[0].frame_index == 0 and clocks[0].tau_flat_sec == 0.0 and clocks[0].tau_curved_sec == 0.0
    for prev, nxt in zip(clocks, clocks[1:]):
        assert nxt.frame_index == prev.frame_index + 1
        assert nxt.t_coord_sec > prev.t_coord_sec
        assert nxt.tau_flat_sec > prev.tau_flat_sec
        assert nxt.tau_curved_sec > prev.tau_curved_sec
        # Curved clock always ticks strictly slower than flat clock
        assert (nxt.tau_curved_sec - prev.tau_curved_sec) < (nxt.tau_flat_sec - prev.tau_flat_sec)
        ratio = nxt.tau_curved_sec / nxt.tau_flat_sec
        assert abs(ratio - factor) < 1e-12


def test_split_stream_sync_rejects_mismatched_counts_and_aspect():
    pa, pb, _ = pane_geometry(1080, 1920, "top_bottom", divider_px=2)
    good_a = [np.zeros((pa.height, pa.width, 3), dtype=np.uint8) for _ in range(4)]
    good_b = [np.zeros((pb.height, pb.width, 3), dtype=np.uint8) for _ in range(4)]
    info = validate_dual_streams(good_a, good_b, pane_a=pa, pane_b=pb, expected_count=4)
    assert info["max_frame_drift"] == 0
    assert info["max_aspect_drift_pct"] == 0.0
    assert info["tpad_used"] is False

    # Mismatched frame counts -> fail loud, never pad
    with pytest.raises(SplitViewError, match="SYNC_COUNT_MISMATCH"):
        validate_dual_streams(good_a, good_b[:3], pane_a=pa, pane_b=pb)

    # Expected count mismatch -> fail loud
    with pytest.raises(SplitViewError, match="EXPECTED_COUNT_MISMATCH"):
        validate_dual_streams(good_a, good_b, pane_a=pa, pane_b=pb, expected_count=6)

    # Wrong aspect ratio on pane B -> fail loud
    bad_b = [np.zeros((540, 960, 3), dtype=np.uint8) for _ in range(4)]
    with pytest.raises(SplitViewError, match="ASPECT_DRIFT_PANE_B"):
        validate_dual_streams(good_a, bad_b, pane_a=pa, pane_b=pb)


def test_dual_clock_overlay_inside_safe_zone():
    cfg = SplitViewConfig(width=1080, height=1920, fps=30, layout="top_bottom")
    clocks = compute_dual_proper_time_clocks(30, fps=30.0, r_over_rs=1.5)
    img, boxes = render_dual_clock_overlay(clocks[-1], cfg)
    assert img.size == (1080, 1920)
    assert len(boxes) == 2
    for name, box in boxes:
        bb = BBox(box[0], box[1], box[2], box[3], kind="clock", label_id=name)
        assert is_box_in_safe_zone(bb, width=1080, height=1920)[0], f"{name} outside safe zone: {box}"


def test_compose_dual_frame_dirs_sync_and_aspect(tmp_path):
    cfg = SplitViewConfig(width=270, height=480, fps=30, layout="top_bottom", divider_px=2)
    pa, pb, _ = pane_geometry(cfg.width, cfg.height, cfg.layout, cfg.divider_px)
    dir_a = tmp_path / "cam_a"
    dir_b = tmp_path / "cam_b"
    dir_a.mkdir()
    dir_b.mkdir()
    for i in range(10):
        a = np.zeros((pa.height, pa.width, 3), dtype=np.uint8)
        b = np.zeros((pb.height, pb.width, 3), dtype=np.uint8)
        a[:, (i * 12) % pa.width : ((i * 12) % pa.width) + 20] = (40, 160, 220)
        b[(i * 9) % pb.height : ((i * 9) % pb.height) + 20, :] = (230, 170, 60)
        Image.fromarray(a).save(dir_a / f"frame_{i:04d}.png")
        Image.fromarray(b).save(dir_b / f"frame_{i:04d}.png")

    rep = compose_dual_frame_dirs(
        dir_a, dir_b, tmp_path / "out", config=cfg, run_motion_gate=False
    )
    assert rep["frames"] == 10
    assert rep["max_frame_drift"] == 0
    assert rep["max_time_drift_sec"] == 0.0
    assert rep["tpad_used"] is False
    assert rep["sync"]["max_aspect_drift_pct"] == 0.0
    assert Path(rep["master_mp4"]).is_file()
    assert Path(rep["ig_mp4"]).is_file()


# ---------------------------------------------------------------------------
# 3. Hybrid overlay: aspect-ratio mask drift, no-tpad, trim, cloned frames
# ---------------------------------------------------------------------------

def test_aspect_and_mask_drift_zero_on_exact_9x16():
    exact = compute_aspect_and_mask_drift(1080, 1920, 1080, 1920)
    assert exact["aspect_drift_pct"] == 0.0
    assert exact["mask_drift_px"] == 0.0

    scaled = compute_aspect_and_mask_drift(540, 960, 1080, 1920)
    assert scaled["aspect_drift_pct"] == 0.0
    assert scaled["mask_drift_px"] == 0.0

    # Landscape 16:9 into 9:16 has huge drift
    bad = compute_aspect_and_mask_drift(1920, 1080, 1080, 1920)
    assert bad["aspect_drift_pct"] > 100.0
    assert bad["mask_drift_px"] > 100.0

    # Non-square SAR correction works cleanly
    anamorphic = compute_aspect_and_mask_drift(540, 1920, 1080, 1920, sar_num=2, sar_den=1)
    assert anamorphic["aspect_drift_pct"] == 0.0
    assert anamorphic["mask_drift_px"] == 0.0


def test_hybrid_overlay_rejects_short_clip_no_tpad_and_aspect_mismatch(tmp_path):
    # 1) Short 9:16 clip (20 frames when 30 expected) -> SHORT_CLIP_NO_TPAD
    short_mp4 = tmp_path / "short_9x16.mp4"
    generate_synthetic_turbulent_base(short_mp4, n_frames=20, fps=30, width=360, height=640)
    with pytest.raises(HybridOverlayError, match="SHORT_CLIP_NO_TPAD"):
        validate_base_clip(
            short_mp4, target_width=1080, target_height=1920, expected_fps=30.0, expected_frames=30
        )
    # Even with trim_to_spec=True, short clips MUST NEVER be padded
    with pytest.raises(HybridOverlayError, match="SHORT_CLIP_NO_TPAD"):
        validate_base_clip(
            short_mp4,
            target_width=1080,
            target_height=1920,
            expected_fps=30.0,
            expected_frames=30,
            trim_to_spec=True,
        )

    # 2) Long clip fails without trim_to_spec, succeeds cleanly with trim_to_spec=True
    with pytest.raises(HybridOverlayError, match="LONG_CLIP_NEEDS_TRIM"):
        validate_base_clip(
            short_mp4, target_width=1080, target_height=1920, expected_fps=30.0, expected_frames=12
        )
    ok_trim = validate_base_clip(
        short_mp4,
        target_width=1080,
        target_height=1920,
        expected_fps=30.0,
        expected_frames=12,
        trim_to_spec=True,
    )
    assert ok_trim["frames_out"] == 12
    assert ok_trim["trimmed"] is True
    assert ok_trim["tpad_used"] is False
    assert ok_trim["aspect_drift_pct"] == 0.0
    assert ok_trim["mask_drift_px"] == 0.0

    # 3) Mismatched 16:9 aspect clip -> ASPECT_MISMATCH (no silent crop/stretch)
    wide_mp4 = tmp_path / "wide_16x9.mp4"
    generate_synthetic_turbulent_base(wide_mp4, n_frames=20, fps=30, width=640, height=360)
    with pytest.raises(HybridOverlayError, match="ASPECT_MISMATCH"):
        validate_base_clip(
            wide_mp4, target_width=1080, target_height=1920, expected_fps=30.0, expected_frames=20
        )


def test_detect_cloned_frames_catches_tpad_duplicates(tmp_path):
    # Create 15 moving frames + 5 cloned tail frames (simulating tpad=stop_mode=clone)
    h, w = 160, 90
    frames = np.zeros((20, h, w, 3), dtype=np.uint8)
    for i in range(15):
        frames[i, 20 + i * 5 : 40 + i * 5, 20:70] = (120, 180, 230)
    for i in range(15, 20):
        frames[i] = frames[14]
    scan = detect_cloned_frames(frames)
    assert scan["cloned_count"] >= 5

    # And composite_hybrid_overlay must fail loud on cloned frames
    mp4 = _encode_rgb_frames_mp4(frames, tmp_path / "cloned.mp4", fps=30)
    with pytest.raises(HybridOverlayError, match="CLONED_FRAMES_DETECTED"):
        composite_hybrid_overlay(
            mp4,
            tmp_path / "out",
            target_width=90,
            target_height=160,
            expected_fps=30.0,
            expected_frames=20,
            run_motion_gate=False,
        )


def test_borderless_counter_overlay_safe_zone():
    tel = hybrid_overlay.default_overlay_telemetry(30, 30.0)
    img, boxes = render_borderless_counter_overlay((1080, 1920), 15, 30, 30.0, tel)
    assert img.size == (1080, 1920)
    assert len(boxes) == 3
    for name, box in boxes:
        bb = BBox(box[0], box[1], box[2], box[3], kind="overlay", label_id=name)
        assert is_box_in_safe_zone(bb, width=1080, height=1920)[0], f"{name} outside safe zone: {box}"


# ---------------------------------------------------------------------------
# 4. Schema + gate binding for hybrid_overlay route
# ---------------------------------------------------------------------------

def test_hybrid_overlay_spec_and_gate_binding(tmp_path):
    spec_obj = HybridSpec.model_validate({"enabled": True, "transport": "hybrid_overlay"})
    assert spec_obj.enabled is True
    assert spec_obj.transport == "hybrid_overlay"

    film = tmp_path / "overlay-film"
    (film / "out").mkdir(parents=True)
    spec_path = film / "spec.yaml"
    spec_path.write_text(
        "slug: overlay-film\n"
        "duration_sec: 1.0\n"
        "fps: 30\n"
        "resolution: [1080, 1920]\n"
        "hybrid:\n"
        "  enabled: true\n"
        "  transport: hybrid_overlay\n",
        encoding="utf-8",
    )
    master = film / "out" / "master.mp4"
    master.write_bytes(b"fake-master-bytes-for-hash-binding")

    from tools.gate_results import sha256_file

    spec_sha = sha256_file(spec_path)
    master_sha = sha256_file(master)

    valid_report = {
        "schema": HYBRID_OVERLAY_SCHEMA,
        "slug": "overlay-film",
        "generation_route": "hybrid_overlay",
        "instagram_ai_label": True,
        "tpad_used": False,
        "cloned_frames": 0,
        "aspect_drift_pct": 0.0,
        "spec_sha256": spec_sha,
        "master_sha256": master_sha,
        "passed": True,
        "motion_gate_base": {"passed": True},
        "motion_gate_master": {"passed": True},
    }
    ok, blockers = validate_hybrid_overlay_report(
        valid_report, slug="overlay-film", spec_sha256=spec_sha, master_sha256=master_sha
    )
    assert ok and not blockers

    # Missing or failed motion_gate_base fails validation loud
    missing_base = {k: v for k, v in valid_report.items() if k != "motion_gate_base"}
    ok_mb, blockers_mb = validate_hybrid_overlay_report(
        missing_base, slug="overlay-film", spec_sha256=spec_sha, master_sha256=master_sha
    )
    assert not ok_mb and any("motion_gate_base" in b for b in blockers_mb)

    failed_base = dict(valid_report, motion_gate_base={"passed": False})
    ok_fb, blockers_fb = validate_hybrid_overlay_report(
        failed_base, slug="overlay-film", spec_sha256=spec_sha, master_sha256=master_sha
    )
    assert not ok_fb and any("motion_gate_base" in b for b in blockers_fb)

    # Tpad or aspect drift fails validation loud
    bad_tpad = dict(valid_report, tpad_used=True)
    ok_bad, blockers_bad = validate_hybrid_overlay_report(
        bad_tpad, slug="overlay-film", spec_sha256=spec_sha, master_sha256=master_sha
    )
    assert not ok_bad and any("tpad" in b for b in blockers_bad)

    (film / "out" / "hybrid_overlay_report.json").write_text(
        json.dumps(valid_report), encoding="utf-8"
    )
    pack = compile_pack(film)
    assert pack["generation_route"] == "hybrid_overlay"
    assert pack["instagram_ai_label"] is True
    assert pack["hybrid_verified"] is True


# ---------------------------------------------------------------------------
# 5. End-to-end mini proofs + real OpenCV verify_motion PASS
# ---------------------------------------------------------------------------

def test_end_to_end_split_view_and_hybrid_overlay_pass_motion_gate(tmp_path):
    # Mini 45-frame (1.5s) proofs at 360x640 (exact 9:16) to verify real OpenCV
    # Farneback optical flow + RANSAC Ken-Burns motion gate PASS in seconds.
    split_rep = render_spacetime_dilation_proof(
        tmp_path / "split_proof",
        n_frames=45,
        fps=30,
        width=360,
        height=640,
        r_over_rs=1.5,
        sim_time_scale=4.0,
        run_motion_gate=True,
    )
    assert split_rep["passed"] is True
    assert split_rep["max_frame_drift"] == 0
    assert split_rep["max_time_drift_sec"] == 0.0
    assert split_rep["max_aspect_drift_pct"] == 0.0
    assert split_rep["tpad_used"] is False
    assert split_rep["physics"]["clock_ratio_error"] < 1e-6
    assert split_rep["motion_gate_master"]["passed"] is True
    assert split_rep["motion_gate_ig"]["passed"] is True
    assert len(split_rep["motion_gate_master"]["metrics"]["hud_exclude_boxes_360x640"]) >= 5
    # Flat and curved panes must visibly differ
    assert all(m > 0.01 for m in split_rep["pane_luma_mad_keyframes"])

    base_mp4 = tmp_path / "syn_base.mp4"
    generate_synthetic_turbulent_base(base_mp4, n_frames=45, fps=30, width=360, height=640)
    ov_rep = composite_hybrid_overlay(
        base_mp4,
        tmp_path / "overlay_proof",
        target_width=360,
        target_height=640,
        expected_fps=30.0,
        expected_frames=45,
        base_source_kind="synthetic_base_no_gen_clip_on_disk",
        run_motion_gate=True,
    )
    assert ov_rep["passed"] is True
    assert ov_rep["tpad_used"] is False
    assert ov_rep["cloned_frames"] == 0
    assert ov_rep["aspect_drift_pct"] == 0.0
    assert ov_rep["mask_drift_px"] == 0.0
    assert ov_rep["sync_drift_frames"] == 0
    assert ov_rep["generation_route"] == "hybrid_overlay"
    assert ov_rep["instagram_ai_label"] is True
    assert ov_rep["motion_gate_base"]["passed"] is True
    assert ov_rep["motion_gate_master"]["passed"] is True
    assert ov_rep["motion_gate_ig"]["passed"] is True
    assert len(ov_rep["motion_gate_master"]["metrics"]["hud_exclude_boxes_360x640"]) >= 5


def test_hybrid_overlay_rejects_ken_burns_still_pan_zoom(tmp_path):
    """Adversarial Ken-Burns still+pan clip MUST fail loud and never be laundered by overlays."""
    import cv2

    from verify.verify_motion import verify_motion

    n_frames, w, h = 65, 360, 640
    # Deterministic textured still canvas (no particles/sparkles; rich low/mid-freq structure)
    cw, ch = w + 160, h + 160
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    base_tex = (
        0.50
        + 0.22 * np.sin(xx * 0.055 + 1.4 * np.cos(yy * 0.032))
        + 0.16 * np.cos(yy * 0.068 - xx * 0.029)
        + 0.12 * np.sin((xx * 0.091) + (yy * 0.083))
    )
    # Add distinct textured crater-like spots for strong LK corner features
    for cx, cy, rad, amp in (
        (180, 220, 26, 0.35),
        (310, 340, 32, -0.32),
        (240, 480, 28, 0.30),
        (150, 560, 24, -0.28),
        (350, 520, 30, 0.34),
        (270, 190, 22, -0.30),
    ):
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / float(rad * rad)
        base_tex += amp * np.exp(-r2) * np.cos(np.sqrt(r2) * 3.0)
    still = np.clip(base_tex, 0.05, 0.95)
    still_rgb = np.stack(
        [
            np.clip(still * 240.0 + 10.0, 0, 255),
            np.clip(still * 195.0 + 20.0, 0, 255),
            np.clip((1.0 - 0.5 * still) * 180.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Pure 2D pan (+ subtle zoom) over the single still frame -> textbook Ken-Burns
    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for i in range(n_frames):
        dx = 20.0 + i * 0.85
        dy = 20.0 + i * 0.55
        zoom = 1.0 + 0.04 * (i / float(n_frames - 1))
        mat = np.array(
            [[zoom, 0.0, -dx], [0.0, zoom, -dy]],
            dtype=np.float32,
        )
        frames[i] = cv2.warpAffine(
            still_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

    kb_mp4 = _encode_rgb_frames_mp4(frames, tmp_path / "adv_ken_burns.mp4", fps=30)

    # Raw base must fail verify_motion specifically for KEN_BURNS_STILL_PAN_ZOOM
    raw_res = verify_motion(kb_mp4, exclude_boxes=())
    assert raw_res["passed"] is False
    assert any("KEN_BURNS_STILL_PAN_ZOOM" in e for e in raw_res["errors"]), raw_res["errors"]

    # composite_hybrid_overlay must fail loud BEFORE compositing (never launder past gate)
    out_dir = tmp_path / "kb_out"
    with pytest.raises(
        HybridOverlayError, match=r"MOTION_GATE_FAIL.*KEN_BURNS_STILL_PAN_ZOOM"
    ):
        composite_hybrid_overlay(
            kb_mp4,
            out_dir,
            target_width=w,
            target_height=h,
            expected_fps=30.0,
            expected_frames=n_frames,
            run_motion_gate=True,
        )
    assert not (out_dir / "hybrid_overlay_report.json").exists()
