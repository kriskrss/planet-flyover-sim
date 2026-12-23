"""Rig v3 F1.4: data bootstrap verify and fetch logic."""

import hashlib
from pathlib import Path

from tools.bootstrap_data import (
    GENERATORS,
    URL_MANIFEST,
    fetch_data,
    parse_checksums,
    sha256_file,
    verify_data,
)


def make_data(tmp_path, files):
    """files: {rel path: bytes or None for missing}. Returns data dir."""
    data = tmp_path / "data"
    data.mkdir()
    lines = []
    for rel, content in files.items():
        digest = hashlib.sha256(content or b"pinned").hexdigest()
        lines.append(f"{digest}  {rel}")
        if content is not None:
            target = data / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    (data / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


def test_parse_checksums(tmp_path):
    path = tmp_path / "checksums.sha256"
    path.write_text("# comment\nabc123  de421.bsp\ndef456 *fonts/Play-Bold.ttf\n", encoding="utf-8")
    assert parse_checksums(path) == {"de421.bsp": "abc123", "fonts/Play-Bold.ttf": "def456"}


def test_verify_statuses(tmp_path):
    data = make_data(tmp_path, {"ok.bin": b"good", "gone.bin": None, "bad.bin": b"wrong"})
    # bad.bin pinned hash is for b"wrong" in make_data, so corrupt it after.
    (data / "bad.bin").write_bytes(b"corrupt")
    statuses = {item["path"]: item["status"] for item in verify_data(data)}
    assert statuses == {"ok.bin": "OK", "gone.bin": "MISSING", "bad.bin": "MISMATCH"}


def test_url_manifest_covers_ephemerides_and_hyg():
    assert URL_MANIFEST["de421.bsp"].endswith("/de421.bsp")
    assert "naif.jpl.nasa.gov" in URL_MANIFEST["de440s.bsp"]
    assert "codeberg.org/astronexus/hyg" in URL_MANIFEST["hyg_v44.csv.gz"]
    assert GENERATORS["textures/galaxy_disk.png"] == "tools/paint_galaxy.py"


def test_fetch_installs_only_matching_download(tmp_path):
    data = make_data(tmp_path, {"de421.bsp": None})
    # Pin the hash of the bytes the fake downloader will serve.
    payload = b"fake ephemeris"
    (data / "checksums.sha256").write_text(
        f"{hashlib.sha256(payload).hexdigest()}  de421.bsp\n", encoding="utf-8"
    )

    def downloader(url, dest):
        Path(dest).write_bytes(payload)

    results = fetch_data(data, downloader=downloader)
    assert results[0]["status"] == "FETCHED"
    assert (data / "de421.bsp").read_bytes() == payload


def test_fetch_discards_mismatching_download_and_keeps_old_file(tmp_path):
    data = make_data(tmp_path, {"de440s.bsp": b"old bytes"})
    # Pin a hash the old file does not match, so fetch tries a download.
    (data / "checksums.sha256").write_text(
        f"{hashlib.sha256(b'pinned bytes').hexdigest()}  de440s.bsp\n", encoding="utf-8"
    )

    def downloader(url, dest):
        Path(dest).write_bytes(b"not the pinned bytes")

    results = fetch_data(data, downloader=downloader)
    assert results[0]["status"] == "DOWNLOAD_MISMATCH"
    assert (data / "de440s.bsp").read_bytes() == b"old bytes"


def test_fetch_never_touches_matching_file(tmp_path):
    data = make_data(tmp_path, {"de421.bsp": b"already good"})

    def downloader(url, dest):
        raise AssertionError("downloader must not run for a matching file")

    results = fetch_data(data, downloader=downloader)
    assert results[0]["status"] == "OK"
    assert (data / "de421.bsp").read_bytes() == b"already good"


def test_fetch_reports_manual_without_url(tmp_path):
    data = make_data(tmp_path, {"soundfonts/UprightPianoKW-20220221.sf2": None})
    results = fetch_data(data, downloader=lambda url, dest: None)
    assert results[0]["status"] == "MANUAL"


def test_fetch_failure_is_reported(tmp_path):
    data = make_data(tmp_path, {"de421.bsp": None})

    def downloader(url, dest):
        raise OSError("network down")

    results = fetch_data(data, downloader=downloader)
    assert results[0]["status"] == "FETCH_FAILED"
    assert not (data / "de421.bsp").exists()


def test_galaxy_generator_wired_but_not_run_for_temp_dir(tmp_path):
    data = make_data(tmp_path, {"textures/galaxy_disk.png": None})
    called = []

    def runner(*args, **kwargs):
        called.append(args)

    results = fetch_data(data, galaxy_runner=runner)
    # The paint script writes into the repo data folder only, so a temp
    # data dir reports MANUAL and the script does not run.
    assert results[0]["status"] == "MANUAL"
    assert called == []


def test_sha256_file(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_bootstrap_has_no_stale_dem_list_and_verify_data_has_zero_unpinned():
    import subprocess
    import sys

    from tools import bootstrap_data

    assert not hasattr(bootstrap_data, "DEM_PRODUCTS")
    assert not hasattr(bootstrap_data, "dem_status")

    repo_root = Path(__file__).resolve().parent.parent
    boot_proc = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "bootstrap_data.py"), "--verify-only"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert boot_proc.returncode == 0, boot_proc.stderr

    dem_proc = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "fetch_dem.py"), "status"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dem_proc.returncode == 0, dem_proc.stderr

    combined = boot_proc.stdout + "\n" + dem_proc.stdout
    unpinned_lines = [ln for ln in combined.splitlines() if "UNPINNED" in ln]
    pinned_ok_lines = [ln for ln in dem_proc.stdout.splitlines() if ln.startswith("DEM PINNED_OK ")]
    assert unpinned_lines == [], f"Unexpected UNPINNED lines: {unpinned_lines}"
    assert len(pinned_ok_lines) == 6, f"Expected 6 DEM PINNED_OK lines, got {pinned_ok_lines}"
