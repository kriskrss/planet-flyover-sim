"""Closure round 4: Wonder+Spark audit leftovers.

Limb patch winding at source, spin-race end-frame projection, and
series look colours (palette/background/home pin/trail) wired or
rejected instead of silently ignored (Neon C10/H12/H14, ARCH-06).
"""
from __future__ import annotations

import math

import numpy as np
import pytest


def test_limb_patch_faces_point_outward() -> None:
    from sim_core.limb_foreground import limb_patch_mesh

    patch = limb_patch_mesh(grid_n=9)
    verts, faces = patch["verts"], patch["faces"]
    normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                       verts[faces[:, 2]] - verts[faces[:, 0]])
    centres = verts[faces].mean(axis=1)
    dots = np.einsum("ij,ij->i", normals, centres)
    assert (dots > 0).all(), f"{int((dots < 0).sum())} inward faces"


def test_spin_race_end_frame_holds_all_eight() -> None:
    import yaml

    from blender_kit.camera_rigs import spherical_camera_basis
    from sim_core.script_shapes import comparative_lineup
    from sim_core.shot_design import compile_shot

    spec = yaml.safe_load(open(
        "films/planet-day-lengths-spin-race/spec.yaml"))
    compiled = compile_shot(spec["camera"]["shot"],
                            float(spec["duration_sec"]))
    end = compiled.keyframes[-1]
    dist = float(end["dist"])
    x_right, y_up, z_back = spherical_camera_basis(
        float(end["elev_deg"]), float(end["azim_deg"]))
    rows = comparative_lineup(duration_sec=float(spec["duration_sec"]))
    target = np.array(next(r["position_units"] for r in rows
                           if r["body"] == "Jupiter"), dtype=float)
    half_w = dist * math.tan(math.radians(compiled.fov_x_deg / 2.0))
    u_s, v_s = end["screen_uv"]
    aim = (target + (0.5 - u_s) * 2.0 * half_w * x_right
           + (0.5 - v_s) * 2.0 * half_w * (1920 / 1080) * y_up)
    cam = aim + dist * z_back
    tan_half = math.tan(math.radians(compiled.fov_x_deg / 2.0))
    for row in rows:
        rel = np.array(row["position_units"], dtype=float) - cam
        depth = -float(rel @ z_back)
        u = 0.5 + float(rel @ x_right) / (2.0 * depth * tan_half)
        r_u = float(row["display_radius_units"]) / (
            2.0 * depth * tan_half)
        assert 0.0 <= u - r_u and u + r_u <= 1.0, (
            f"{row['body']} crops at end frame: u={u:.3f} r={r_u:.3f}")


def test_series_look_colours_wired_or_rejected() -> None:
    from sim_core.spec_schema import LookSpec

    # background drives the runner's bg_hex consumer.
    assert LookSpec(background="#112233").bg_hex == "#112233"
    with pytest.raises(ValueError, match="disagree"):
        LookSpec(background="#112233", bg_hex="#05070B")
    # palette names the house palette only; anything else is loud.
    assert LookSpec(palette="observatory_dark").palette == \
        "observatory_dark"
    with pytest.raises(ValueError):
        LookSpec(palette="neon")
    with pytest.raises(ValueError, match="RRGGBB"):
        LookSpec(home_pin_color="cyan")


def test_home_pin_colour_reaches_drawn_pixels() -> None:
    from hud_overlay.five_cards import render_labels_image

    anchors = {"anchors": {"Earth": {
        "u": 0.5, "v": 0.5, "z_cam": 10.0, "in_frame": True,
        "r_px": 40.0}}}
    img = render_labels_image(
        anchors, size=(1080, 1920), max_labels=0,
        home_pin={"enabled": True, "target": "earth",
                  "label": "YOU ARE HERE", "color": "#112233"})
    colours = {px[:3] for px in img.getdata() if px[3] > 0}
    assert (0x11, 0x22, 0x33) in colours
