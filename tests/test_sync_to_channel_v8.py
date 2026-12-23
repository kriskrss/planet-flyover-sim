"""Phase 1 rig-v8 tests: sync_to_channel.sh upload_pack.json gating & refusal paths."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SYNC_SCRIPT = REPO / "scripts" / "sync_to_channel.sh"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_fixture(
    tmp_path: Path,
    slug: str = "demo-film",
    *,
    master_bytes: bytes | None = b"fake-master-mp4",
    ig_bytes: bytes | None = b"fake-ig-mp4",
    pack: dict | str | None = None,
    include_gate: bool = True,
) -> Path:
    film_dir = tmp_path / "films" / slug
    out_dir = film_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_bytes is not None:
        (out_dir / "master.mp4").write_bytes(master_bytes)
    if ig_bytes is not None:
        (out_dir / "ig.mp4").write_bytes(ig_bytes)
    if include_gate:
        (film_dir / "GATE.md").write_text("# Gate record\n", encoding="utf-8")
    if pack is not None:
        text = pack if isinstance(pack, str) else json.dumps(pack, indent=2)
        (out_dir / "upload_pack.json").write_text(text, encoding="utf-8")
    return tmp_path


def _run_sync(work_dir: Path, slug: str = "demo-film") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SYNC_SCRIPT), slug, "--dry-run"],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )


def test_sync_accepts_approved_upload_pack_with_valid_shas(tmp_path: Path) -> None:
    master = b"master-video-bytes"
    ig = b"ig-video-bytes"
    pack = {
        "schema_version": 3,
        "slug": "demo-film",
        "publish_approved": True,
        "artefacts": {
            "master.mp4": {"bytes": len(master), "sha256": _sha256(master)},
            "ig.mp4": {"bytes": len(ig), "sha256": _sha256(ig)},
        },
    }
    work = _make_fixture(tmp_path, master_bytes=master, ig_bytes=ig, pack=pack, include_gate=True)
    proc = _run_sync(work)
    assert proc.returncode == 0, proc.stderr
    assert "DRY RUN: rsync -avz" in proc.stdout
    assert "films/demo-film/out/master.mp4" in proc.stdout
    assert "films/demo-film/out/ig.mp4" in proc.stdout
    assert "films/demo-film/out/upload_pack.json" in proc.stdout
    assert "films/demo-film/GATE.md" in proc.stdout


def test_sync_accepts_approved_upload_pack_without_gate_md(tmp_path: Path) -> None:
    master = b"master-only"
    pack = {
        "publish_approved": True,
        "artefacts": {"master.mp4": {"sha256": _sha256(master)}},
    }
    work = _make_fixture(tmp_path, master_bytes=master, ig_bytes=None, pack=pack, include_gate=False)
    proc = _run_sync(work)
    assert proc.returncode == 0, proc.stderr
    assert "DRY RUN: rsync -avz" in proc.stdout
    assert "GATE.md" not in proc.stdout


def test_sync_refuses_missing_upload_pack(tmp_path: Path) -> None:
    work = _make_fixture(tmp_path, pack=None)
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "Missing upload pack" in proc.stderr


def test_sync_refuses_unparseable_upload_pack(tmp_path: Path) -> None:
    work = _make_fixture(tmp_path, pack="{not valid json")
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "Unparseable upload pack" in proc.stderr


@pytest.mark.parametrize("bad_val", [False, None, "true", 1, []])
def test_sync_refuses_when_publish_approved_is_not_true(tmp_path: Path, bad_val) -> None:
    pack = {"publish_approved": bad_val, "publish_blockers": ["gate_pending"]}
    work = _make_fixture(tmp_path, pack=pack)
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "publish_approved" in proc.stderr


def test_sync_refuses_missing_master_mp4(tmp_path: Path) -> None:
    pack = {"publish_approved": True}
    work = _make_fixture(tmp_path, master_bytes=None, pack=pack)
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "Missing deliverable" in proc.stderr


def test_sync_refuses_master_sha256_mismatch(tmp_path: Path) -> None:
    pack = {
        "publish_approved": True,
        "artefacts": {"master.mp4": {"sha256": "0" * 64}},
    }
    work = _make_fixture(tmp_path, master_bytes=b"actual-bytes", ig_bytes=None, pack=pack)
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "master.mp4 SHA-256" in proc.stderr


def test_sync_refuses_ig_sha256_mismatch(tmp_path: Path) -> None:
    master = b"good-master"
    pack = {
        "publish_approved": True,
        "artefacts": {
            "master.mp4": {"sha256": _sha256(master)},
            "ig.mp4": {"sha256": "f" * 64},
        },
    }
    work = _make_fixture(tmp_path, master_bytes=master, ig_bytes=b"bad-ig", pack=pack)
    proc = _run_sync(work)
    assert proc.returncode != 0
    assert "ig.mp4 SHA-256" in proc.stderr
