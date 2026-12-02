"""Camera-graded parametric sheet mesh for gravity_grid films.

One fixed 384 x 384 quad topology. World positions are graded around the
camera target with a cubic density curve, so vertices stay fine near the
focus and coarse at the rim. Heights and shading come from
sim_core.gravity_sheet: the sheet is recomputed in world coordinates every
frame, so the surface never crawls as the grading centre moves.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def gravity_core() -> Any:
    """Load sim_core.gravity_sheet without triggering the package __init__.

    Inside Blender, the system python has no astropy, and sim_core's
    __init__ imports it. gravity_sheet.py itself needs only numpy, so load
    it straight from its file when the package import fails.
    """
    try:
        import sim_core.gravity_sheet as core

        return core
    except ImportError:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "sim_core" / "gravity_sheet.py"
        spec = importlib.util.spec_from_file_location("gravity_sheet_core", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


evaluate_sheet_height_and_normals = gravity_core().evaluate_sheet_height_and_normals


def graded_axis(res: int) -> np.ndarray:
    """Cubic-graded coordinates in [-1, 1]: g(u) = 0.14u + 0.86u^3."""
    u = np.linspace(-1.0, 1.0, int(res), dtype=np.float64)
    return 0.14 * u + 0.86 * u**3


def build_graded_sheet_grid(res: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return (unit grid xy (N, 2), quad faces) for a res x res sheet."""
    axis = graded_axis(res)
    gx, gy = np.meshgrid(axis, axis)
    uv = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    faces: list[tuple[int, int, int, int]] = []
    r = int(res)
    for j in range(r - 1):
        row = j * r
        nxt = (j + 1) * r
        for i in range(r - 1):
            a = row + i
            faces.append((a, a + 1, nxt + i + 1, nxt + i))
    return uv, faces


def create_sheet_object(name: str, res: int, material: Any) -> Any:
    """Create the sheet mesh object once, with smooth-shaded quads."""
    import bpy

    uv, faces = build_graded_sheet_grid(res)
    verts = np.zeros((len(uv), 3), dtype=np.float64)
    mesh = bpy.data.meshes.new(f"{name}Mesh")
    mesh.from_pydata(verts.tolist(), [], [tuple(f) for f in faces])
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, uv


def update_sheet(
    obj: Any,
    uv: np.ndarray,
    center_xy: tuple[float, float],
    half_extent: float,
    wells: list[dict[str, Any]],
    throat: dict[str, Any] | None,
) -> None:
    """Recompute positions and smooth normals for one frame.

    Vertices are stored in object-local coordinates (offsets from the
    grading centre) and the object itself sits at the centre, so the
    material's Object coordinates measure true distance from the focus;
    the sheet height is still evaluated in world coordinates.
    """
    world_xy = np.empty_like(uv)
    world_xy[:, 0] = center_xy[0] + uv[:, 0] * float(half_extent)
    world_xy[:, 1] = center_xy[1] + uv[:, 1] * float(half_extent)
    z, _normals = evaluate_sheet_height_and_normals(world_xy, wells, throat=throat)
    coords = np.empty((len(uv), 3), dtype=np.float64)
    coords[:, 0] = uv[:, 0] * float(half_extent)
    coords[:, 1] = uv[:, 1] * float(half_extent)
    coords[:, 2] = z
    mesh = obj.data
    mesh.vertices.foreach_set("co", coords.astype(np.float32).ravel())
    mesh.update()
    obj.location = (float(center_xy[0]), float(center_xy[1]), 0.0)
