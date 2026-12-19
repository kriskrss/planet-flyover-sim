"""Rig v7 Phase 2 hybrid pipeline, synthetic frames only.

No generation spend, no posting: Flow is pack/ingest of a local
synthetic clip, Veo is ledger arithmetic with an injected fake.
"""

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from tools.gate_record import compile_pack
from tools.hybrid_restyle import (
    HybridError,
    check_veo_budget,
    export_subject_masks,
    export_wordless_base,
    flow_ingest,
    guide_boost_frame,
    parse_hybrid,
    prompt,
    veo_request_pack,
    write_flow_pack,
)
from verify.verify_hybrid_restyle import (
    check,
    check_sequence,
    lobe_occupancy,
    restore_anchor_matte,
)

W, H, N = 108, 192, 12


def synthetic_frame(idx, *, neptune=True, lobe=True):
    """Wordless base frame: Neptune disc plus Fermi-style lobes."""
    yy, xx = np.mgrid[0:H, 0:W]
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    if lobe:
        for cy in (55, 137):
            d = ((xx - 54) / 34.0) ** 2 + ((yy - cy) / 42.0) ** 2
            glow = np.clip(1.0 - d, 0, 1) * 150
            frame[..., 2] = np.maximum(frame[..., 2], glow.astype(np.uint8))
            frame[..., 0] = np.maximum(
                frame[..., 0], (glow * 0.4).astype(np.uint8))
    if neptune:
        d = np.sqrt((xx - 54) ** 2 + (yy - 160) ** 2)
        frame[d <= 14] = (70, 170, 240)
    # Slow drift so frozen-frame detection has moving base frames.
    frame[10 + idx, 10:20] = 200
    return frame


def write_film(tmp_path, *, transport="flow_pack", extra_hybrid=""):
    film = tmp_path / "film"
    (film / "out" / "frames_3d").mkdir(parents=True)
    (film / "spec.yaml").write_text(
        "slug: synthetic-hybrid\n"
        "duration_sec: 0.4\nfps: 30\n"
        f"resolution: [{W}, {H}]\n"
        "hybrid:\n  enabled: true\n"
        f"  transport: {transport}\n"
        "  style_preset: volumetric_gas\n"
        "  protected_anchors: [Neptune]\n"
        + extra_hybrid)
    anchors = {"width": W, "height": H, "fps": 30, "frames": []}
    for i in range(N):
        Image.fromarray(synthetic_frame(i)).save(
            film / "out" / "frames_3d" / f"frame_{i:04d}.png")
        anchors["frames"].append({"frame": i, "anchors": {
            "Neptune": {"u": 54, "v": 160, "r_px": 14,
                        "in_frame": True}}})
    (film / "out" / "screen_anchors.json").write_text(json.dumps(anchors))
    return film


def test_guard():
    a = np.zeros((200, 200), dtype=np.uint8)
    a[60:140, 60:140] = 200
    assert check(a, a, [{"name": "Neptune", "center": (100, 100),
                         "r_px": 30}])["passed"]


def test_prompt_no_text():
    text = prompt({"hybrid": {"protected_anchors": ["Neptune"]}})
    assert "No text" in text
    assert "Neptune" in text
    assert "watermark" in text


def test_hybrid_schema_rejects_unknown_and_unbudgeted_veo():
    with pytest.raises(Exception):
        parse_hybrid({"hybrid": {"enabled": True, "bogus": 1}})
    with pytest.raises(Exception):
        parse_hybrid({"hybrid": {"enabled": True,
                                 "transport": "veo_api"}})
    ok = parse_hybrid({"hybrid": {
        "enabled": True, "transport": "veo_api",
        "veo_credit_budget": 100, "veo_credits_per_clip": 40}})
    assert ok["transport"] == "veo_api"


def test_subject_masks_npz(tmp_path):
    film = write_film(tmp_path)
    info = export_subject_masks(
        film / "out" / "screen_anchors.json",
        film / "out" / "subject_masks.npz")
    assert info["names"] == ["Neptune"]
    with np.load(film / "out" / "subject_masks.npz") as z:
        assert z["x_px"].shape == (N, 1)
        assert z["r_px"][0, 0] == 14
        assert z["in_frame"].all()


def test_guide_boost_lifts_faint_shell_only():
    faint = np.zeros((100, 100, 3), dtype=np.uint8)
    faint[20:80, 20:80] = 8  # drawn shell under the luma-10 floor
    boosted = guide_boost_frame(faint)
    assert lobe_occupancy(faint) == 0.0
    assert lobe_occupancy(boosted) > 0.30
    assert boosted[0, 0].max() == 0  # true black stays black
    healthy = synthetic_frame(0)
    assert np.array_equal(guide_boost_frame(healthy), healthy)


def test_wordless_base_and_flow_pack(tmp_path):
    film = write_film(tmp_path)
    record = export_wordless_base(film)
    assert record["wordless"] is True
    assert (film / "out" / "base_3d.mp4").exists()
    assert (film / "out" / "subject_masks.npz").exists()
    manifest = write_flow_pack(film)
    pack = film / "out" / "flow_pack"
    assert (pack / "prompt.txt").exists()
    assert (pack / "exports").is_dir()
    assert (film / "out" / "flow_pack.zip").exists()
    assert "No text" in manifest["prompt"]


def test_flow_ingest_normalizes_exact_frames(tmp_path):
    film = write_film(tmp_path)
    export_wordless_base(film)
    write_flow_pack(film)
    # Synthetic Flow export at the wrong size and short count.
    clip = film / "out" / "flow_pack" / "exports" / "restyled.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi",
         "-i", "color=c=navy:s=90x160:r=24:d=0.3",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True)
    record = flow_ingest(film)
    assert record["frames"] == N
    with Image.open(
            film / "out" / "frames_restyled" / "frame_0000.png") as img:
        assert img.size == (W, H)


def test_veo_budget_ledger_no_spend(tmp_path):
    film = write_film(
        tmp_path, transport="veo_api",
        extra_hybrid="  veo_credit_budget: 100\n"
                     "  veo_credits_per_clip: 40\n")
    ledger = tmp_path / "budget_ledger.json"
    ledger.write_text(json.dumps(
        {"budget_credits": 50, "spent_credits": 20, "entries": []}))
    spec = {"hybrid": {"enabled": True, "transport": "veo_api",
                       "veo_credit_budget": 100,
                       "veo_credits_per_clip": 40}}
    with pytest.raises(HybridError):  # 30 left in ledger < 40 clip
        check_veo_budget(spec, ledger)
    ledger.write_text(json.dumps(
        {"budget_credits": 500, "spent_credits": 20, "entries": []}))
    request = veo_request_pack(film, ledger_path=ledger)
    assert request["status"] == "awaiting_execution_no_spend"
    after = json.loads(ledger.read_text())
    assert after["spent_credits"] == 20  # checked, not debited
    # Injected executor is the only debit path.
    request = veo_request_pack(
        film, ledger_path=ledger,
        executor=lambda req: tmp_path / "clip.mp4")
    assert request["status"] == "executed"
    assert json.loads(ledger.read_text())["spent_credits"] == 60


def test_neptune_guard_blocks_hidden_planet_and_restore_fixes():
    base = synthetic_frame(0)
    hidden = synthetic_frame(0, neptune=False)
    anchors = [{"name": "Neptune", "center": (54, 160), "r_px": 14}]
    result = check(base, hidden, anchors)
    assert not result["passed"]
    assert any("Neptune Guard" in e for e in result["errors"])
    fixed = restore_anchor_matte(base, hidden, anchors, alpha=0.85)
    assert check(base, fixed, anchors)["passed"]
    # Feather: far outside 1.15r the restyle is untouched.
    assert np.array_equal(fixed[0:20], hidden[0:20])


def test_fermi_lobe_occupancy_gate():
    strong = synthetic_frame(0)
    weak = synthetic_frame(0, lobe=False)
    assert lobe_occupancy(strong) >= 0.10
    result = check(strong, weak, [])
    assert not result["passed"]
    assert any("lobe occupancy" in e or "correlation" in e
               for e in result["errors"])


def test_card_zone_rejects_generator_text():
    base = synthetic_frame(0)
    dirty = base.copy()
    dirty[8:12, 8:100] = 255
    dirty[16:20, 8:100] = 255
    dirty[24:28, 8:60] = 255
    result = check(base, dirty, [])
    assert any("card-zone" in e for e in result["errors"])


def test_sequence_frozen_and_count_lock(tmp_path):
    film = write_film(tmp_path)
    restyled = film / "out" / "frames_restyled"
    restyled.mkdir()
    for i in range(N):
        Image.fromarray(synthetic_frame(0)).save(
            restyled / f"frame_{i:04d}.png")  # frozen restyle
    payload = json.loads(
        (film / "out" / "screen_anchors.json").read_text())
    report = check_sequence(
        film / "out" / "frames_3d", restyled,
        anchors_payload=payload, protected_anchors=["Neptune"],
        expected_size=(W, H), expected_count=N)
    assert not report["passed"]
    assert report["metrics"]["frozen_frames"]


def test_upload_pack_ai_label_and_waiver_block(tmp_path):
    film = write_film(tmp_path)
    pack = compile_pack(film)
    assert pack["generation_route"] == "hybrid_restyle"
    assert pack["instagram_ai_label"] is True
    assert pack["publish_approved"] is False  # no verified restyle yet
    # Forged/unbound records must not approve (Dec 18 binding fix):
    # arbitrary gate names and a hybrid report with no spec/master
    # hashes compile publish_approved false. Bound records are
    # covered in tests/test_gate_binding.py.
    (film / "out" / "hybrid_report.json").write_text(json.dumps(
        {"verification": {"passed": True}}))
    (film / "out" / "master.mp4").write_bytes(b"x")
    (film / "out" / "gate_results.json").write_text(json.dumps(
        {"gates": {f"g{i}": True for i in range(7)}}))
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert pack["hybrid_verified"] is False
    assert pack["publish_blockers"]
    spec = (film / "spec.yaml").read_text()
    (film / "spec.yaml").write_text(
        spec + "look:\n  occupancy_waiver_reason: weak shell\n")
    pack = compile_pack(film)
    assert pack["publish_approved"] is False
    assert pack["waivers"] == ["look.occupancy_waiver_reason"]


def test_build_restores_neptune_then_upload_pack(tmp_path):
    from tools.hybrid_restyle import build_hybrid

    film = write_film(tmp_path)
    restyled = film / "out" / "frames_restyled"
    restyled.mkdir()
    for i in range(N):
        # Restyle hid Neptune on every frame (Dec 17 defect).
        Image.fromarray(synthetic_frame(i, neptune=False)).save(
            restyled / f"frame_{i:04d}.png")
    record = build_hybrid(film, skip_composite=True, sample_every=3)
    assert record["restored_anchors"] == ["Neptune"]
    assert record["verification"]["passed"]
    assert record["upload_pack"]["instagram_ai_label"] is True
    assert (film / "out" / "upload_pack.json").exists()
    assert (film / "out" / "hybrid_report.json").exists()
