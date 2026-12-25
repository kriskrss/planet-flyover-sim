"""Phase 1 Proposal D2 tests: Gate B0 NumPy visibility, smart previews, sharding, and sync."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from blender_kit.preview_plan import build_annotated_contact_sheet, select_preview_frames
from sim_core.spec_schema import load_spec
from tools.render_sharded import run_sharded_render
from verify.verify_visibility import verify_visibility

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gate_b0_subsecond_pass_on_brief45_films() -> None:
    for slug in ("the-gravity-sheet", "a-well-with-no-sun"):
        film_dir = REPO_ROOT / "films" / slug
        res = verify_visibility(film_dir / "out", film_dir / "spec.yaml")
        assert res.passed, f"{slug} failed Gate B0: {res.errors}"
        assert res.metrics["elapsed_sec"] < 0.5, f"{slug} Gate B0 took {res.metrics['elapsed_sec']}s >= 0.5s"


def test_gate_b0_catches_funnel_rim_occlusion_and_tiny_hero(tmp_path: Path) -> None:
    src_dir = REPO_ROOT / "films" / "a-well-with-no-sun"
    work_out = tmp_path / "out"
    shutil.copytree(src_dir / "out", work_out, ignore=shutil.ignore_patterns("*.mp4", "frames_*", "gate_frames", "preview_*"))

    # Lower camera elevation at planet_bound stop (frame 375, t=12.5s) behind the outer sheet rim
    manifest = json.loads((work_out / "frame_manifest.json").read_text(encoding="utf-8"))
    fr = manifest["frames"][375]
    # Body is seated near (5.0, 0.0, -7.14); placing camera low at (18.0, -14.0, -4.5) shoots straight through the funnel wall
    fr["cam_pos"] = [18.0, -14.0, -4.5]
    (work_out / "frame_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    res = verify_visibility(work_out, src_dir / "spec.yaml")
    assert not res.passed
    assert res.metrics["occluded_frames"] >= 1
    assert res.metrics["elapsed_sec"] < 0.5

    # Also test tiny-hero diameter rejection (restore clear elevated cam_pos first).
    # Under the corrected 37.30 deg portrait horizontal FOV (Fix 5 / Fix 14),
    # frame 375 at cam_dist=57.0 projects to ~23.21 px (normal frames >= 59.6 px).
    fr["cam_pos"] = [5.0, -45.0, 35.0]
    fr["cam_dist"] = 57.0
    (work_out / "frame_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    res_tiny = verify_visibility(work_out, src_dir / "spec.yaml", min_hero_px=26.0)
    assert not res_tiny.passed
    assert res_tiny.metrics["min_hero_diameter_px"] < 26.0


def test_keyframe_smart_previews_and_annotated_sheet(tmp_path: Path) -> None:
    film_dir = REPO_ROOT / "films" / "the-well-ladder"
    manifest = json.loads((film_dir / "out" / "frame_manifest.json").read_text(encoding="utf-8"))
    frames = select_preview_frames(manifest, spec_path=film_dir / "spec.yaml", max_frames=10)
    assert len(frames) >= 6
    assert frames == sorted(set(frames))

    items = []
    for f in frames[:4]:
        p = tmp_path / f"f_{f:04d}.png"
        Image.new("RGB", (270, 480), (10, 20, 35)).save(p)
        fr_m = manifest["frames"][f]
        items.append(
            {
                "frame": f,
                "path": p,
                "t_sec": fr_m["t_sec"],
                "cam_dist": fr_m["cam_dist"],
                "cam_elev_deg": fr_m["cam_elev_deg"],
                "cam_azim_deg": fr_m["cam_azim_deg"],
                "hero_px": 42.0,
            }
        )
    sheet_path = build_annotated_contact_sheet(items, tmp_path / "preview_sheet.png", cols=2, tile_width=270, tile_height=480)
    assert sheet_path.exists()
    with Image.open(sheet_path) as im:
        assert im.size == (540, (480 + 44) * 2)


def test_sharded_render_jobs2(tmp_path: Path) -> None:
    from tests.blender_env import skip_without_metal_render

    skip_without_metal_render()
    film_dir = REPO_ROOT / "films" / "voyager-light-day-v3"
    src_manifest = json.loads((film_dir / "out" / "frame_manifest.json").read_text(encoding="utf-8"))
    sub_manifest = dict(src_manifest)
    sub_frames = [dict(src_manifest["frames"][i], frame=i) for i in range(6)]
    sub_manifest["frames"] = sub_frames
    sub_manifest["num_frames"] = 6
    m_path = tmp_path / "frame_manifest.json"
    m_path.write_text(json.dumps(sub_manifest), encoding="utf-8")

    out_dir = tmp_path / "shard_out"
    stats = run_sharded_render(
        template="composable",
        spec_path=film_dir / "spec.yaml",
        truth_path=film_dir / "out" / "truth_frames.npz",
        out_dir=out_dir,
        jobs=2,
        samples=4,
        manifest_path=m_path,
    )
    assert stats["jobs"] == 2
    assert stats["frames"] == 6
    pngs = sorted((out_dir / "frames_3d").glob("frame_*.png"))
    assert len(pngs) == 6
    anchors = json.loads((out_dir / "screen_anchors.json").read_text(encoding="utf-8"))
    assert anchors["num_frames"] == 6
    assert [f["frame"] for f in anchors["frames"]] == [0, 1, 2, 3, 4, 5]


def test_sync_dry_run_takes_only_an_approved_and_unchanged_film(tmp_path: Path) -> None:
    out = tmp_path / "films" / "a-film" / "out"
    out.mkdir(parents=True)
    (out / "master.mp4").write_bytes(b"the film")
    digest = hashlib.sha256(b"the film").hexdigest()

    def sync(slug: str, **pack) -> subprocess.CompletedProcess:
        (out / "upload_pack.json").write_text(json.dumps(pack), encoding="utf-8")
        return subprocess.run([str(REPO_ROOT / "scripts" / "sync_to_channel.sh"), slug, "--dry-run"],
                              cwd=tmp_path, capture_output=True, text=True, check=False)

    good = {"publish_approved": True, "artefacts": {"master.mp4": {"sha256": digest}}}
    ok = sync("a-film", **good)
    assert ok.returncode == 0, ok.stderr
    assert "DRY RUN:" in ok.stdout
    assert sync("nonexistent-slug", **good).returncode != 0
    assert sync("a-film", **{**good, "publish_approved": False}).returncode != 0
    changed = sync("a-film", publish_approved=True, artefacts={"master.mp4": {"sha256": "0" * 64}})
    assert changed.returncode != 0 and "does not match" in changed.stderr
