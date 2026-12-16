"""Blender environment split for tests (Rig v5 Phase 1).

Blender render tests abort with -6 when no Metal device exists
(headless or CI machines). Those runs skip with the reason instead
of failing, so a red suite always means a logic failure. On a Mac
with a working Metal device the tests run as tests.
"""
from __future__ import annotations

import pytest

METAL_MARKER = "Could not initialize Metal"


def blender_output(proc) -> str:
    out = getattr(proc, "stdout", "") or ""
    err = getattr(proc, "stderr", "") or ""
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    if isinstance(err, bytes):
        err = err.decode("utf-8", "replace")
    return f"{out}\n{err}"


def skip_if_no_metal(proc) -> None:
    """Skip the calling test when Blender died for lack of Metal."""
    if METAL_MARKER in blender_output(proc):
        pytest.skip("no default Metal device available: "
                    "Blender render test needs a Metal Mac")


def require_blender_ok(proc, label: str = "Blender") -> None:
    """Skip on missing Metal, otherwise assert a clean Blender run."""
    skip_if_no_metal(proc)
    assert proc.returncode == 0, (
        f"{label} failed:\n{blender_output(proc)}")


_PROBE_DONE = False
_PROBE_OK = True


def skip_without_metal_render() -> None:
    """Skip when a probe EEVEE render dies for lack of Metal.

    For tests that reach Blender through a library call (no captured
    subprocess to inspect). The probe renders one tiny frame, once.
    """
    global _PROBE_DONE, _PROBE_OK
    if not _PROBE_DONE:
        _PROBE_DONE = True
        import subprocess
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "probe.py"
            script.write_text(
                "import bpy\n"
                "bpy.context.scene.render.engine = 'BLENDER_EEVEE'\n"
                "bpy.context.scene.render.resolution_x = 16\n"
                "bpy.context.scene.render.resolution_y = 16\n"
                f"bpy.context.scene.render.filepath = {str(Path(td) / 'p.png')!r}\n"
                "bpy.ops.render.render(write_still=True)\n",
                encoding="utf-8")
            proc = subprocess.run(
                ["blender", "-b", "--python-use-system-env", "--python", str(script)],
                capture_output=True, text=True, check=False)
            _PROBE_OK = METAL_MARKER not in blender_output(proc)
    if not _PROBE_OK:
        pytest.skip("no default Metal device available: "
                    "Blender render test needs a Metal Mac")
