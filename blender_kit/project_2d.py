"""Per-frame 3D-to-2D camera projection and screen_anchors.json writer/loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

try:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
except ImportError:
    bpy = None  # type: ignore[assignment]
    world_to_camera_view = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]


def project_world_points(
    scene: Any,
    cam_obj: Any,
    named_points_xyz: Mapping[str, Any],
    extra_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Project 3D world coordinates to top-left pixel coordinates (u, v, z_cam, in_frame)."""
    if bpy is None or world_to_camera_view is None or Vector is None:
        raise RuntimeError("project_world_points must run inside Blender (bpy is unavailable).")

    bpy.context.view_layer.update()
    width = float(scene.render.resolution_x)
    height = float(scene.render.resolution_y)

    anchors: dict[str, dict[str, Any]] = {}
    for name, xyz in named_points_xyz.items():
        vec = Vector((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        co = world_to_camera_view(scene, cam_obj, vec)
        u = float(co.x) * width
        v = (1.0 - float(co.y)) * height
        z_cam = float(co.z)
        in_frame = (z_cam > 0.0) and (0.0 <= u <= width) and (0.0 <= v <= height)

        entry: dict[str, Any] = {
            "u": round(u, 4),
            "v": round(v, 4),
            "z_cam": round(z_cam, 6),
            "in_frame": bool(in_frame),
        }
        if extra_meta and name in extra_meta:
            entry.update(extra_meta[name])
        anchors[name] = entry
    return anchors


def write_screen_anchors(
    path: Path | str,
    width: int,
    height: int,
    fps: int,
    frames_data: list[dict[str, Any]],
) -> Path:
    """Write per-frame 2D anchor projections to screen_anchors.json."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "num_frames": len(frames_data),
        "frames": frames_data,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_screen_anchors(path: Path | str) -> dict[str, Any]:
    """Load a previously exported screen_anchors.json file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
