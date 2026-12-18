"""Rig v4 Phase 1: scratch GC, gate record, pixel gate, animatic."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from tools.animatic import project, render_frame, write_animatic
from tools.gate_record import compile_pack, write_gate_record
from tools.scratch_gc import apply_gc, scan
from verify.verify_pixel_gate import verify_pixels

REPO = Path(__file__).resolve().parents[1]


def _scratch(root: Path, slug: str, age_hours: float, name="frames_3d"):
    d = root / "films" / slug / "out" / name
    d.mkdir(parents=True)
    f = d / "frame_0000.png"
    f.write_bytes(b"x" * 1000)
    old = time.time() - age_hours * 3600
    os.utime(f, (old, old))
    return d


def test_gc_dry_run_candidates_and_apply(tmp_path):
    old = _scratch(tmp_path, "old-film", 100)
    fresh = _scratch(tmp_path, "new-film", 1)
    master = tmp_path / "films" / "old-film" / "out" / "master.mp4"
    master.write_bytes(b"m" * 10)
    cands = scan(tmp_path, max_age_hours=72)
    assert [c["slug"] for c in cands] == ["old-film"]
    assert cands[0]["bytes"] == 1000
    result = apply_gc(cands)
    assert result["deleted_dirs"] == 1 and result["freed_bytes"] == 1000
    assert not old.exists() and fresh.exists() and master.exists()


def test_gc_refuses_protected(tmp_path):
    d = _scratch(tmp_path, "film", 100)
    m = d / "master.mp4"; m.write_bytes(b"m")
    old = time.time() - 100 * 3600; os.utime(m, (old, old))
    result = apply_gc(scan(tmp_path, 72))
    assert result["deleted_dirs"] == 0 and result["errors"]
    assert d.exists()


def _film(tmp_path: Path) -> Path:
    film = tmp_path / "demo"
    (film / "out").mkdir(parents=True)
    (film / "spec.yaml").write_text(
        "slug: demo\nschema_version: 3\nduration_sec: 45\n"
        "packaging:\n  title: Demo Title Here\n")
    (film / "out" / "truth_summary.json").write_text(json.dumps(
        {"disclosures": ["Display scaling is compressed."]}))
    (film / "out" / "master.mp4").write_bytes(b"fake-master")
    return film


def test_gate_record_pack_and_md(tmp_path):
    film = _film(tmp_path)
    pack = write_gate_record(film)
    assert pack["title"] == "Demo Title Here"
    assert pack["youtube_ai_synthetic_scene"] is True
    assert "ig.mp4" in pack["missing_artefacts"]
    assert pack["artefacts"]["master.mp4"]["bytes"] == 11
    gate = (film / "GATE.md").read_text()
    assert "YouTube AI disclosure: Yes" in gate
    assert "ig.mp4: MISSING" in gate
    assert json.loads((film / "out" / "upload_pack.json").read_text())["slug"] == "demo"
    assert compile_pack(film)["artefacts"]["master.mp4"]["sha256"] == \
        pack["artefacts"]["master.mp4"]["sha256"]


def test_pixel_gate_missing_and_synthetic(tmp_path):
    assert not verify_pixels(tmp_path / "nope.mp4")["passed"]
    import shutil, subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    master = tmp_path / "master.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "color=c=0x223344:s=1080x1920:r=30:d=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(master)],
        check=True, timeout=120)
    report = verify_pixels(master, expect_duration_sec=2, expect_fps=30)
    # Flat dark synthetic: banding unscored on a dark frame fails.
    assert not report["passed"]
    assert any("dark-sky" in e for e in report["errors"])
    assert report["metrics"]["probe"]["frames"] == 60
    bad = verify_pixels(master, expect_width=720, expect_height=1280)
    assert not bad["passed"]


def test_project_center_and_behind():
    uv, z = project(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]]),
                    [0, 0, 10], [0, 0, 0], [0, 1, 0], 540, 960)
    assert abs(uv[0, 0] - 270) < 1 and abs(uv[0, 1] - 480) < 1
    assert z[0] > 0 and z[1] < 0


def test_animatic_on_voyager_proof(tmp_path):
    film = REPO / "films" / "voyager-light-day-v3"
    if not (film / "out" / "truth_frames.npz").exists():
        pytest.skip("voyager bake not present")
    img = render_frame(film, 0)
    assert img.size == (540, 960)
    assert len(set(img.getdata())) > 5  # trails, bodies, card drawn
