"""Rig v3 repo hygiene gate (plan section 6, public GitHub repo).

Asserts the tracked tree stays clean: no file over 2 MB, no rendered
masters or binary kernels, no obvious secret assignments, and the
.gitignore rules that keep those files out in the first place.

Pre-existing violations at introduction (Dec 15, 2026): none. The
tracked tree at b076530 had no file over 2 MB, no tracked
.mp4/.wav/.bsp, and no secret-pattern matches outside tests and docs,
so these tests run strict with no xfail carve-outs.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_TRACKED_BYTES = 2 * 1024 * 1024
BANNED_SUFFIXES = (".mp4", ".wav", ".bsp")

# Assignment of a quoted non-empty literal to a secret-looking name.
# Placeholders and env lookups do not match: the value must be a quoted
# literal of at least 8 chars with no spaces or angle brackets.
SECRET_RE = re.compile(
    r"""(?i)\b(api[_-]?key|password|passwd|secret|access[_-]?token|auth[_-]?token|token)"""
    r"""\s*[:=]\s*['"]([^'"\s<>]{8,})['"]"""
)
PLACEHOLDER_VALUES = {
    "changeme",
    "password",
    "placeholder",
    "redacted",
    "xxxxxxxx",
    "your-api-key",
    "your_api_key",
}


def _tracked_files() -> list[str]:
    if shutil.which("git") is None:
        pytest.skip("git not available")
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        pytest.skip(f"git ls-files failed: {proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line]


def test_no_tracked_file_over_2mb() -> None:
    oversized = []
    for rel in _tracked_files():
        path = REPO_ROOT / rel
        if path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            oversized.append(f"{rel} ({path.stat().st_size} bytes)")
    assert not oversized, "tracked files over 2 MB:\n" + "\n".join(oversized)


def test_no_tracked_masters_or_kernels() -> None:
    banned = [
        rel
        for rel in _tracked_files()
        if rel.lower().endswith(BANNED_SUFFIXES)
    ]
    assert not banned, "tracked .mp4/.wav/.bsp files:\n" + "\n".join(banned)


def test_no_obvious_secret_assignments() -> None:
    hits = []
    for rel in _tracked_files():
        # Tests legitimately contain the patterns and fixtures; docs
        # legitimately describe them. Everything else must be clean.
        if rel.startswith("tests/") or rel.endswith(".md"):
            continue
        path = REPO_ROOT / rel
        if not path.is_file() or path.stat().st_size > MAX_TRACKED_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = SECRET_RE.search(line)
            if match and match.group(2).lower() not in PLACEHOLDER_VALUES:
                hits.append(f"{rel}:{lineno}: {match.group(1)} assignment")
    assert not hits, "possible secrets in tracked files:\n" + "\n".join(hits)


def test_gitignore_covers_outputs_audio_and_kernels() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required = {
        "films/**/out*/",
        "*.wav",
        "data/horizons_pinned/",
        "data/experiment_ledger.jsonl",
    }
    missing = required - lines
    assert not missing, f".gitignore missing rules: {sorted(missing)}"
