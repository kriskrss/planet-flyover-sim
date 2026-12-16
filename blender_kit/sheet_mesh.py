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


def build_uniform_sheet_grid(res: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return uniform (unit grid uv in [-1, 1]^2, quad faces) for a res x res sheet."""
    axis = np.linspace(-1.0, 1.0, int(res), dtype=np.float64)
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


# Single-entry cache for uv_warp_multi_well (Brief 49, Fix #2): when the
# well configuration (x, y, eps, r_cut), throat, and centre are unchanged
# across frames, the warped world_xy is reused instead of recomputed.
_WARP_CACHE: dict[str, Any] = {"key": None, "result": None}

# Radial vertices targeted across every throat diameter [-2*eps, +2*eps];
# the audit floor is 24, so aim above it for margin.
_TARGET_ACROSS = 26.0


def _warp_cache_key(
    base_uv: np.ndarray,
    center_xy: tuple[float, float],
    half_extent: float,
    wells: list[dict[str, Any]],
    throat: dict[str, Any] | None,
    max_pull: float,
    n_iters: int,
) -> tuple[Any, ...]:
    key: list[Any] = [
        id(base_uv),
        base_uv.shape,
        float(base_uv[0, 0]),
        float(base_uv[-1, -1]),
        float(center_xy[0]),
        float(center_xy[1]),
        float(half_extent),
        float(max_pull),
        int(n_iters),
    ]
    for w in wells:
        key.append(
            (
                float(w["x"]),
                float(w["y"]),
                float(w["eps"]),
                float(w.get("r_cut", 8.0)),
            )
        )
    if throat is not None:
        key.append(
            (
                "throat",
                float(throat["x"]),
                float(throat["y"]),
                float(throat.get("rh", 0.55)),
                float(throat.get("r_cut", 30.0)),
            )
        )
    return tuple(key)


def uv_warp_multi_well(
    base_uv: np.ndarray,
    center_xy: tuple[float, float],
    half_extent: float,
    wells: list[dict[str, Any]],
    throat: dict[str, Any] | None = None,
    max_pull: float = 0.82,
    n_iters: int = 3,
) -> np.ndarray:
    """Apply smooth Jacobian-safe multi-focus density attraction around every active well.

    Maps uniform base_uv in [-1, 1]^2 to world (x, y) coordinates, pulling nearby
    grid vertices inward toward every well center (x_i, y_i) with strength weighted
    by 1 / eps_i so narrow throats (eps <= 0.6) receive >= 24 radial vertices
    across the throat diameter [-2*eps, +2*eps] and wider ladder funnels gain
    2-4x vertex density, without global cross-pinching or folded quads.

    Brief 49 (Fix #2): wells are applied sequentially with per-well pull
    fractions instead of one summed displacement throttled by a global
    tanh cap. The old cap divided every well's pull by the SUM of all
    wells' Gaussian weights, so a narrow throat sitting on a big well's
    slope (or among ladder neighbours) lost most of its attraction and
    landed at ~7 radial vertices across instead of >= 24. A per-well
    Gaussian pull p -> p - g(p) * (p - c) with peak fraction A <= 0.86
    has det(J) = (1 - (g + r g')) (1 - g) > 0 everywhere (the radial
    factor peaks at 1 + 0.446*A), so sequential composition is fold-free.
    Each well's weights are evaluated as one vectorized numpy block over
    the vertices in its capture box, and the result is cached while the
    well configuration and centre stay unchanged across frames.
    """
    cache_key = _warp_cache_key(base_uv, center_xy, half_extent, wells, throat, max_pull, n_iters)
    if _WARP_CACHE["key"] == cache_key and _WARP_CACHE["result"] is not None:
        return np.array(_WARP_CACHE["result"], dtype=np.float64)

    he = float(half_extent)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    p = np.empty_like(base_uv, dtype=np.float64)
    p[:, 0] = cx + base_uv[:, 0] * he
    p[:, 1] = cy + base_uv[:, 1] * he

    # Base grid spacing in world units (uniform grids: first-row step).
    n_verts = len(base_uv)
    res_est = int(round(n_verts**0.5))
    if res_est * res_est == n_verts and res_est > 1:
        spacing = abs(float(base_uv[1, 0]) - float(base_uv[0, 0])) * he
    else:
        spacing = 2.0 * he / max(1, res_est - 1)

    # Gather candidate centres first (wells on the sheet only: a well
    # centred off the sheet cannot form a throat on it, and the old
    # 1.15*he filter let far off-sheet wells drag the rim into folds).
    raw: list[tuple[float, float, float, float, bool]] = []  # x, y, eps/rh, r_cut, is_throat
    for w in wells:
        wx = float(w["x"])
        wy = float(w["y"])
        if abs(wx - cx) > he or abs(wy - cy) > he:
            continue
        eps = max(float(w["eps"]), 0.20)
        r_cut = max(float(w.get("r_cut", 8.0)), 2.5 * eps)
        raw.append((wx, wy, eps, r_cut, False))

    if throat is not None:
        tx = float(throat["x"])
        ty = float(throat["y"])
        if abs(tx - cx) <= he and abs(ty - cy) <= he:
            rh = max(float(throat.get("rh", 0.55)), 0.35)
            raw.append((tx, ty, rh, float(throat.get("r_cut", 30.0)), True))

    # Nearest-neighbour distances cap each well's sigma: with ladder
    # rungs 6.5 units apart and sigma ~6, a neighbour's Gaussian tail
    # still pulls with fraction ~0.26 at the well's own centre, dragging
    # the whole vertex cluster off the throat it belongs to (measured:
    # Earth's cluster centred 2.6 units toward Jupiter). Capping sigma
    # at 0.50 * d_nearest keeps the tail at the neighbour near ~13% of
    # peak, which the neighbour's own pull (applied after, see below)
    # re-centres to a small residue, while isolated wells keep their
    # legacy capture width.
    centers: list[tuple[float, float, float, float]] = []
    for idx, (wx, wy, eps, r_cut, is_throat) in enumerate(raw):
        d_nn = min(
            (
                float(np.hypot(wx - ox, wy - oy))
                for jdx, (ox, oy, _e, _r, _t) in enumerate(raw)
                if jdx != idx
            ),
            default=float("inf"),
        )
        if is_throat:
            sigma_legacy = max(5.0 * eps, min(r_cut * 0.85, 0.24 * he), 3.0)
            amp = min(float(max_pull), 0.45 + 0.50 / (1.0 + 0.6 * eps))
        else:
            sigma_legacy = max(6.0 * eps, min(r_cut * 0.95, 0.24 * he), 2.4)
            # Stronger pull for narrower throats (1/eps), capped strictly
            # below 1 to keep det(J) > 0. Compact wells (eps <= 1.35) use
            # the hotter schedule: at the legacy 0.674 for eps = 1.0 the
            # composed map's pre-image of the throat window is only ~3.5
            # units wide (~15 vertices across), short of the 24 floor.
            if eps <= 1.35:
                amp = min(float(max_pull), 0.55 + 0.45 / (1.0 + 0.7 * eps))
            else:
                amp = min(0.84, 0.35 + 0.55 / (1.0 + 0.7 * eps))
            # Deficit boost: if the unwarped grid puts fewer than
            # _TARGET_ACROSS vertices across this throat's diameter, raise
            # the pull (up to the fold-safe cap) toward supplying it.
            base_across = (4.0 * eps) / max(spacing, 1e-9) + 1.0
            if base_across < _TARGET_ACROSS:
                passes = max(1, int(n_iters))
                total_slope = base_across / _TARGET_ACROSS
                per_pass_slope = total_slope ** (1.0 / passes)
                amp = max(amp, min(float(max_pull), 1.0 - per_pass_slope))
            amp = min(amp, float(max_pull))
        sigma = min(sigma_legacy, max(0.50 * d_nn, 2.6 * eps))
        centers.append((wx, wy, sigma, amp, eps))

    # Broad wells first, narrow throats last, so a narrow well's own pull
    # is the final word in its neighbourhood. (An earlier draft gave the
    # sheet-centre "featured" well the last word instead; when that well
    # is broad, its tail drags narrow neighbours' clusters off their
    # throats — Sirius B fell to 1 across — so the privilege was removed.)
    centers.sort(key=lambda c: -c[2])

    if not centers:
        _WARP_CACHE["key"] = cache_key
        _WARP_CACHE["result"] = p
        return np.array(p, dtype=np.float64)

    # Sequential per-well radial remaps, each evaluated as one vectorized
    # numpy block over the vertices inside the well's capture box
    # (4.5*sigma, where the Gaussian is below 4e-5 of peak). Weights are
    # recomputed at the CURRENT positions for every well: freezing them
    # at pass start while positions move under earlier wells lets a point
    # dragged across a neighbour's centre overshoot it and fold quads
    # (measured: 3,721 inverted quads on the ladder centred on the Sun).
    # A true radial remap p -> p - g(p) * (p - c) per well keeps
    # det(J) > 0, and the composition of such remaps keeps it too.
    def _apply(wells_seq: list[tuple[float, float, float, float, float]]) -> None:
        for wx, wy, sigma, amp, _eps in wells_seq:
            reach = 4.5 * sigma
            sel = (
                (p[:, 0] > wx - reach)
                & (p[:, 0] < wx + reach)
                & (p[:, 1] > wy - reach)
                & (p[:, 1] < wy + reach)
            )
            if not np.any(sel):
                continue
            dx = p[sel, 0] - wx
            dy = p[sel, 1] - wy
            g = amp * np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            p[sel, 0] -= g * dx
            p[sel, 1] -= g * dy

    for _ in range(max(1, int(n_iters))):
        _apply(centers)

    # Clamp strictly to sheet boundary so rim fade remains intact.
    p[:, 0] = np.clip(p[:, 0], cx - he, cx + he)
    p[:, 1] = np.clip(p[:, 1], cy - he, cy + he)
    _WARP_CACHE["key"] = cache_key
    _WARP_CACHE["result"] = p
    return np.array(p, dtype=np.float64)


def create_sheet_object(
    name: str,
    res: int,
    material: Any,
    uniform: bool = True,
) -> tuple[Any, np.ndarray]:
    """Create the sheet mesh object once, with smooth-shaded quads."""
    import bpy

    uv, faces = build_uniform_sheet_grid(res) if uniform else build_graded_sheet_grid(res)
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
    multi_well: bool = True,
) -> None:
    """Recompute positions and exact analytic normals for one frame.

    Vertices are stored in object-local coordinates (offsets from the
    sheet centre) and the object itself sits at the centre, so the
    material's Object coordinates measure true distance from the centre;
    the sheet height and world-space grid lines use world coordinates.
    """
    if multi_well:
        world_xy = uv_warp_multi_well(
            uv,
            center_xy=center_xy,
            half_extent=half_extent,
            wells=wells,
            throat=throat,
        )
    else:
        world_xy = np.empty_like(uv)
        world_xy[:, 0] = center_xy[0] + uv[:, 0] * float(half_extent)
        world_xy[:, 1] = center_xy[1] + uv[:, 1] * float(half_extent)

    z, normals = evaluate_sheet_height_and_normals(world_xy, wells, throat=throat)
    coords = np.empty((len(uv), 3), dtype=np.float64)
    coords[:, 0] = world_xy[:, 0] - float(center_xy[0])
    coords[:, 1] = world_xy[:, 1] - float(center_xy[1])
    coords[:, 2] = z
    mesh = obj.data
    mesh.vertices.foreach_set("co", coords.astype(np.float32).ravel())
    n_attr = mesh.attributes.get("analytic_normal")
    if n_attr is None:
        n_attr = mesh.attributes.new(name="analytic_normal", type="FLOAT_VECTOR", domain="POINT")
    n_attr.data.foreach_set("vector", normals.astype(np.float32).ravel())
    mesh.update()
    obj.location = (float(center_xy[0]), float(center_xy[1]), 0.0)
