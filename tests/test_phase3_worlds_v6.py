"""Rig v6 Phase 3 part B: hero worlds.

Solid 3D Europa cutaway with real cross-section walls, Earth hero
texture stack, aurora ovals, glowing dipole loops, magnetopause bow
edge, solar-wind streaks, eclipse umbra track. Headless-safe: pure
geometry/math plus source assertions on the lazy-bpy builders
(EEVEE pixel checks run on the Mac).
Scope: blender_kit/v4_builders.py, blender_kit/materials.py,
blender_kit/morphology.py, sim_core/interior.py,
sim_core/magnetosphere.py.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from blender_kit import materials as mat
from blender_kit import morphology as mo
from blender_kit import v4_builders as v4
from sim_core import magnetosphere as ms
from sim_core.interior import (
    cross_section_wall_area,
    cutaway_disclosure,
    cutaway_wall_normals,
    cutaway_wall_visibility,
    display_layers,
    get_model,
    layer_at_radius,
    wedge_volume_fraction,
)

REPO = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _func_src(rel: str, name: str) -> str:
    src = _src(rel)
    start = src.index(f"def {name}(")
    nxt = src.find("\ndef ", start + 1)
    return src[start:] if nxt == -1 else src[start:nxt]


def _signed_volume(data: dict) -> float:
    v = data["verts"]
    return sum(
        float(np.dot(v[f[0]], np.cross(v[f[i]], v[f[i + 1]]))) / 6.0
        for f in data["faces"] for i in range(1, len(f) - 1))


# ------------------------------------------------------------- Europa solid


def test_display_layers_europa_true_scale() -> None:
    layers = display_layers(get_model("europa"), radius_units=6.0)
    assert [d.kind for d in layers] == [
        "metallic_core", "silicate_mantle", "subsurface_ocean", "ice_crust"]
    assert layers[0].r_inner_units == 0.0
    assert layers[-1].r_outer_units == pytest.approx(6.0)
    # Europa shells are thick enough to draw true: ice 20 km = 0.077 u.
    assert layers[-1].thickness_units == pytest.approx(20 / 1560.8 * 6)
    assert all(d.thickness_exaggeration == pytest.approx(1.0) for d in layers)
    assert "true relative thickness" in cutaway_disclosure(get_model("europa"))
    radii = [d.r_outer_units for d in layers]
    assert radii == sorted(radii)


def test_display_layers_earth_crust_lifted_and_disclosed() -> None:
    layers = display_layers(get_model("earth"), radius_units=6.0)
    crust = layers[-1]
    assert crust.thickness_units == pytest.approx(0.055)  # floor applied
    assert crust.thickness_exaggeration > 2.0
    assert layers[-1].r_outer_units == pytest.approx(6.0)  # surface unmoved
    assert all(d.thickness_units >= 0.055 - 1e-9 for d in layers)
    text = cutaway_disclosure(get_model("earth"))
    assert "rock crust drawn" in text and "x true thickness" in text
    with pytest.raises(ValueError):
        display_layers(get_model("earth"), radius_units=0.0)


def test_wall_area_and_wedge_fraction() -> None:
    # Semicircular annulus; core wall is a half-disc.
    assert cross_section_wall_area(0.0, 2.0) == pytest.approx(2 * math.pi)
    assert cross_section_wall_area(5.69, 6.0) == pytest.approx(
        0.5 * math.pi * (36.0 - 5.69**2))
    assert wedge_volume_fraction(105.0) == pytest.approx(105 / 360)
    with pytest.raises(ValueError):
        cross_section_wall_area(2.0, 2.0)
    assert layer_at_radius(get_model("europa"), 1500.0).kind == "subsurface_ocean"
    assert layer_at_radius(get_model("europa"), 1560.8).kind == "ice_crust"


def test_cutaway_wall_visibility_oblique_never_flat() -> None:
    normals = cutaway_wall_normals(105.0)
    for n in normals:
        assert np.linalg.norm(n) == pytest.approx(1.0)
    # Wedge centre: both walls turned toward camera equally.
    a, b = cutaway_wall_visibility((1.0, 0.0, 0.0), 105.0)
    assert a == b == pytest.approx(math.sin(math.radians(52.5)))
    # Oblique inside the wedge: one wall dominates, neither vanishes
    # until the camera leaves the wedge.
    for az_deg in range(-50, 51, 10):
        az = math.radians(az_deg)
        vis = cutaway_wall_visibility((math.cos(az), math.sin(az), 0.35), 105.0)
        assert max(vis) > 0.45, az_deg
    # Behind the body both walls face away.
    assert cutaway_wall_visibility((-1.0, 0.0, 0.0), 105.0) == (0.0, 0.0)


@pytest.mark.parametrize("r_inner,r_outer", [(5.69, 6.0), (2.5, 5.62), (0.0, 2.5)])
def test_cutaway_shell_is_watertight_solid(r_inner: float, r_outer: float) -> None:
    # Builder resolution: faceted volume lands within 1% of analytic.
    data = mo.cutaway_shell_mesh_data(r_inner, r_outer, 105.0)
    verts = [tuple(np.round(p, 9)) for p in data["verts"]]
    edges: Counter = Counter()
    for face in data["faces"]:
        for a, b in zip(face, face[1:] + face[:1]):
            if verts[a] != verts[b]:
                edges[tuple(sorted((verts[a], verts[b])))] += 1
    # Every geometric edge shared by exactly two faces: closed solid.
    assert set(edges.values()) == {2}
    # Signed volume matches the analytic sector shell.
    expected = (1 - 105 / 360) * 4 / 3 * math.pi * (r_outer**3 - r_inner**3)
    assert _signed_volume(data) == pytest.approx(expected, rel=0.01)
    # Outer, inner (absent for core) and wall faces all present.
    counts = np.bincount(data["face_material"], minlength=3)
    assert counts[0] > 0 and counts[2] > 0
    assert (counts[1] > 0) == (r_inner > 0)
    # Walls shade flat, spherical surfaces smooth.
    smooth = data["face_smooth"]
    assert not smooth[data["face_material"] == 2].any()
    assert smooth[data["face_material"] != 2].all()
    assert data["uvs"].min() >= 0.0 and data["uvs"].max() <= 1.0


def test_cutaway_walls_are_planar_and_wedge_is_empty() -> None:
    data = mo.cutaway_shell_mesh_data(5.62, 6.0, 105.0,
                                      n_lat=18, n_lon=36, n_radial=3)
    verts = data["verts"]
    wall_faces = [f for f, m in zip(data["faces"], data["face_material"])
                  if m == 2]
    half_faces = len(wall_faces) // 2
    normals = cutaway_wall_normals(105.0)
    for group, normal in ((wall_faces[:half_faces], normals[0]),
                          (wall_faces[half_faces:], normals[1])):
        idx = sorted({i for f in group for i in f})
        # Every wall vertex lies in its wall plane through the centre.
        assert np.abs(verts[idx] @ np.array(normal)).max() < 1e-9
        radii = np.linalg.norm(verts[idx], axis=1)
        assert radii.min() >= 5.62 - 1e-9 and radii.max() <= 6.0 + 1e-9
    # No vertex inside the removed wedge (poles excepted).
    xy = np.linalg.norm(verts[:, :2], axis=1)
    lon = np.abs(np.arctan2(verts[:, 1], verts[:, 0]))
    assert (lon[xy > 0.1] >= math.radians(52.5) - 1e-9).all()
    with pytest.raises(ValueError):
        mo.cutaway_shell_mesh_data(6.0, 6.0)
    with pytest.raises(ValueError):
        mo.cutaway_shell_mesh_data(0.0, 6.0, wedge_deg=360.0)


def test_cutaway_rim_points() -> None:
    for side, sign in (("start", 1), ("end", -1)):
        pts = mo.cutaway_rim_points(6.0, 105.0, side=side)
        assert np.linalg.norm(pts, axis=1) == pytest.approx(6.0)
        lon = np.arctan2(pts[:, 1], pts[:, 0])
        assert np.abs(lon[1:-1] - sign * math.radians(52.5)).max() < 1e-9
        assert pts[0, 2] == pytest.approx(-6.0)
        assert pts[-1, 2] == pytest.approx(6.0)


def test_interior_builder_source_is_solid() -> None:
    src = _func_src("blender_kit/v4_builders.py", "build_interior_cutaway")
    assert "cutaway_shell_mesh_data" in src
    assert "make_europa_cutaway_material" in src
    assert "cutaway_rim_points" in src
    assert "display_layers" in src
    assert "_cut_wedge" not in _src("blender_kit/v4_builders.py")
    # Headless: builder refuses without bpy, pure helpers still work.
    with pytest.raises(RuntimeError):
        v4.build_interior_cutaway(get_model("europa"))


# -------------------------------------------------------------- Earth hero


def test_earth_hero_texture_stack_complete() -> None:
    plan = mat.earth_hero_texture_plan()
    assert set(plan) == {"day", "clouds", "specular", "normal", "night"}
    assert mat.earth_hero_missing_textures() == []
    assert all(info["exists"] for info in plan.values())
    assert mat.earth_hero_missing_textures("/nonexistent") == list(plan)
    src = _func_src("blender_kit/materials.py", "make_earth_hero_material")
    assert "make_planet_pbr_material" in src
    assert "earth_hero_missing_textures" in src  # no silent flat blue
    with pytest.raises(FileNotFoundError):
        mat.make_earth_hero_material(textures_dir="/nonexistent")


def test_aurora_color_and_alpha_profiles() -> None:
    assert mat.aurora_color(0.0) == mat.AURORA_COLOR_STOPS[0][1]  # green
    assert mat.aurora_color(1.0) == mat.AURORA_COLOR_STOPS[-1][1]  # violet
    # Storm pulls violet down: mid-curtain is more violet (bluer).
    assert mat.aurora_color(0.5, storm=1.0)[2] > mat.aurora_color(0.5)[2]
    assert mat.aurora_alpha(0.0) == pytest.approx(1.0)
    assert mat.aurora_alpha(1.0) == pytest.approx(0.12)
    assert mat.aurora_alpha(0.5) < mat.aurora_alpha(0.1)


def test_glow_strength_helpers() -> None:
    assert mat.dipole_glow_strength(2.0) == pytest.approx(2.6)
    assert mat.dipole_glow_strength(8.5) < mat.dipole_glow_strength(2.0)
    assert mat.dipole_glow_strength(8.5) > 0.7  # still glowing, not invisible
    assert mat.bow_edge_alpha(82.0) > mat.bow_edge_alpha(0.0)
    assert mat.bow_edge_alpha(82.0) > mat.bow_edge_alpha(170.0)
    assert mat.solar_wind_streak_strength(300.0) == pytest.approx(0.8)
    assert mat.solar_wind_streak_strength(900.0) == pytest.approx(2.2)
    assert mat.solar_wind_streak_strength(2000.0) == pytest.approx(2.2)


# ----------------------------------------------------------- magnetosphere


def test_dipole_loops_footpoints_and_planes() -> None:
    assert ms.dipole_footpoint_latitude_deg(6.6) == pytest.approx(67.1, abs=0.1)
    loop = ms.dipole_loop_points(6.6, azimuth_deg=0.0)
    radii = np.linalg.norm(loop, axis=1)
    assert radii[0] == pytest.approx(1.0) and radii[-1] == pytest.approx(1.0)
    assert radii.max() == pytest.approx(6.6, rel=0.01)
    # Different meridians are different planes, same radii profile.
    other = ms.dipole_loop_points(6.6, azimuth_deg=90.0)
    assert not np.allclose(loop, other)
    assert np.linalg.norm(other, axis=1) == pytest.approx(radii)
    loops = ms.dipole_loop_set()
    assert len(loops) == len(ms.DIPOLE_LOOP_L_SHELLS) * 8
    assert 6.6 in ms.DIPOLE_LOOP_L_SHELLS  # GEO shell drawn


def test_auroral_ovals_both_hemispheres_and_storm() -> None:
    north = ms.auroral_oval_points(67.0, "north")
    south = ms.auroral_oval_points(67.0, "south")
    assert np.linalg.norm(north, axis=1) == pytest.approx(1.03)
    assert np.allclose(north[0], north[-1])  # closed ring
    assert north[:, 2].mean() > 0.8 and south[:, 2].mean() < -0.8
    # Both ovals ring opposite ends of ONE magnetic axis tilted
    # +11 deg: north centre x > 0, south centre x < 0 (H7: the
    # sign-flipped south tilt put the south oval 22 deg off pole).
    assert north[:, 0].mean() > 0.05
    assert south[:, 0].mean() < -0.05
    # Oval centres are antipodal (nightside offset aside).
    nc = north.mean(axis=0); sc = south.mean(axis=0)
    cosang = float(nc @ sc / (np.linalg.norm(nc) * np.linalg.norm(sc)))
    assert cosang < -0.99
    # Storm latitude is lower, so the oval ring is wider.
    quiet_lat = ms.auroral_oval_latitude_deg(ms.dynamic_pressure_npa(5, 400), 0)
    storm_lat = ms.auroral_oval_latitude_deg(ms.dynamic_pressure_npa(20, 800), -20)
    quiet = ms.auroral_oval_points(quiet_lat, "north")
    storm = ms.auroral_oval_points(storm_lat, "north")
    assert np.linalg.norm(storm[:, :2], axis=1).mean() > \
        np.linalg.norm(quiet[:, :2], axis=1).mean()
    equatorward, poleward = ms.auroral_oval_band(64.0, width_deg=6.0)
    assert np.linalg.norm(poleward[:, :2], axis=1).mean() < \
        np.linalg.norm(equatorward[:, :2], axis=1).mean()
    with pytest.raises(ValueError):
        ms.auroral_oval_points(67.0, "east")


def test_aurora_curtain_mesh_data() -> None:
    data = mo.aurora_curtain_mesh_data(64.0, "north", radius=0.816,
                                       height=0.14)
    verts = data["verts"]
    m = len(verts) // 2
    assert len(data["faces"]) == m - 1
    assert np.linalg.norm(verts[:m], axis=1) == pytest.approx(0.816)
    assert np.linalg.norm(verts[m:], axis=1) == pytest.approx(0.816 + 0.14)
    alpha = data["aurora_alpha"]
    assert alpha[:m].max() == pytest.approx(1.0)
    assert alpha[m:].max() < alpha[:m].max()  # fades with height
    assert set(np.unique(data["aurora_height"])) == {0.0, 1.0}
    south = mo.aurora_curtain_mesh_data(64.0, "south", radius=0.816,
                                        height=0.14)
    assert south["verts"][:, 2].mean() < 0


def test_bow_edge_ring_on_shue_surface() -> None:
    r0, alpha = 5.7, 0.45  # G5-compressed nose inside GEO
    ring = ms.magnetopause_bow_edge_points(r0, alpha, theta_deg=80.0)
    assert np.allclose(ring[0], ring[-1])
    assert ring[:, 0] == pytest.approx(ring[0, 0])  # planar ring
    expected_r = ms.magnetopause_radius_re(math.radians(80.0), r0, alpha)
    assert np.linalg.norm(ring, axis=1) == pytest.approx(expected_r)
    shock = ms.magnetopause_bow_edge_points(
        r0, alpha, theta_deg=72.0, scale=ms.BOW_SHOCK_STANDOFF_FACTOR)
    assert ms.bow_shock_standoff_re(r0) == pytest.approx(1.30 * r0)
    assert np.linalg.norm(shock, axis=1).mean() > expected_r
    assert "1.30x" in ms.magnetosphere_hero_disclosure()


def test_solar_wind_streaks_deflect_outside_shell() -> None:
    r0, alpha = 5.7, 0.45
    streaks = ms.solar_wind_streaks(r0, alpha, n_streaks=60)
    assert streaks.shape == (60, 28, 3)
    # Deterministic and flowing Sun-to-tail in x order.
    assert np.array_equal(streaks, ms.solar_wind_streaks(r0, alpha, n_streaks=60))
    assert (np.diff(streaks[:, :, 0], axis=1) < 0).all()
    pts = streaks.reshape(-1, 3)
    radii = np.linalg.norm(pts, axis=1)
    theta = np.arccos(np.clip(pts[:, 0] / radii, -1, 1))
    obstacle = np.array([ms.magnetopause_radius_re(t, r0, alpha)
                         for t in theta])
    dayside = theta <= math.radians(125.0)
    assert (radii[dayside] >= obstacle[dayside]).all()
    # Downwind every streak flows outside the flank radius.
    flank = ms.magnetopause_radius_re(math.pi / 2, r0, alpha)
    assert np.linalg.norm(streaks[:, -1, 1:], axis=1).min() >= flank
    # Upstream the wind is still nearly straight.
    assert np.linalg.norm(streaks[:, 0, 1:], axis=1).max() <= 16.0


def test_magnetosphere_builder_source_is_hero() -> None:
    src = _func_src("blender_kit/v4_builders.py", "build_magnetosphere_shell")
    for token in ("make_earth_hero_material", "build_aurora_curtains",
                  "build_dipole_loops", "magnetopause_bow_edge_points",
                  "solar_wind_streaks", "make_magnetopause_bow_material"):
        assert token in src, token
    # No more flat blue Earth as the primary material.
    assert src.index("make_earth_hero_material") < src.index("0.20, 0.45, 0.95")
    with pytest.raises(RuntimeError):
        v4.build_magnetosphere_shell(10.0, 0.5)
    morph_src = _src("blender_kit/morphology.py")
    assert "def build_dipole_loops(" in morph_src
    assert "bevel_depth" in _func_src("blender_kit/morphology.py",
                                      "build_dipole_loops")
    mat_src = _src("blender_kit/materials.py")
    for token in ("make_aurora_curtain_material", "aurora_height",
                  "make_dipole_loop_material", "make_umbra_track_material",
                  "umbra_alpha"):
        assert token in mat_src, token


# ------------------------------------------------------------ umbra track


def test_umbra_track_centers_on_sphere() -> None:
    center = np.array([10.0, 0.0, 0.0])
    centers = v4.umbra_track_centers(center, 2.0, (1.0, 0.0, 0.0),
                                     (0.0, 1.0, 0.0), arc_deg=70.0, n=49)
    assert np.linalg.norm(centers - center, axis=1) == pytest.approx(2.0)
    assert centers[0] == pytest.approx(center + [2.0, 0.0, 0.0])
    start = (centers[0] - center) / 2.0
    end = (centers[-1] - center) / 2.0
    assert math.degrees(math.acos(float(start @ end))) == pytest.approx(70.0)
    # Non-orthogonal track direction is orthonormalised, same track.
    tilted = v4.umbra_track_centers(center, 2.0, (1.0, 0.0, 0.0),
                                    (5.0, 1.0, 0.0), arc_deg=70.0, n=49)
    assert tilted == pytest.approx(centers)
    with pytest.raises(ValueError):
        v4.umbra_track_centers(center, 2.0, (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    assert v4.umbra_spot_angular_radius_deg(0.16, 1.0) == pytest.approx(
        math.degrees(math.asin(0.16)))


def test_umbra_spot_mesh_data() -> None:
    data = mo.umbra_spot_mesh_data((1.0, 0.0, 0.0), 1.0, 0.16)
    assert np.linalg.norm(data["verts"], axis=1) == pytest.approx(1.004)
    assert data["umbra_alpha"][0] == 1.0  # centre fully dark
    assert data["umbra_alpha"].min() == pytest.approx(0.0)  # soft edge
    # Hard umbra: most of the cap stays at full darkness.
    assert (data["umbra_alpha"] == 1.0).mean() > 0.5
    penumbra = mo.umbra_spot_mesh_data((1.0, 0.0, 0.0), 1.0, 0.42,
                                       edge_softness=1.0)
    assert penumbra["angular_radius_deg"] > data["angular_radius_deg"]
    assert (penumbra["umbra_alpha"] == 1.0).mean() < 0.1
    src = _func_src("blender_kit/v4_builders.py", "build_eclipse_umbra_track")
    assert "umbra_spot_mesh_data" in src and "make_umbra_track_material" in src
    cone_src = _func_src("blender_kit/v4_builders.py",
                         "build_eclipse_cone_between")
    assert "earth_radius_units" in cone_src
    assert "build_eclipse_umbra_track" in cone_src
    with pytest.raises(RuntimeError):
        v4.build_eclipse_umbra_track((0, 0, 0), 1.0, (1, 0, 0), (0, 1, 0), 0.16)


def test_phase3_declaration_kwargs_accepted() -> None:
    """scene_runner passes declared features explicitly, True or False."""
    import inspect

    interior = inspect.signature(v4.build_interior_cutaway).parameters
    for name in ("solid_cutaway_walls", "hero_world_texture", "dem_slope_gain"):
        assert name in interior
    mag = inspect.signature(v4.build_magnetosphere_shell).parameters
    for name in ("aurora_ovals", "dipole_loops", "magnetopause_bow_edge",
                 "solar_wind_streaks", "hero_world_texture",
                 "aurora_oval_lat_deg", "dem_slope_gain"):
        assert name in mag
    eclipse = inspect.signature(v4.build_eclipse_cone_between).parameters
    for name in ("eclipse_umbra_track", "hero_world_texture", "dem_slope_gain"):
        assert name in eclipse
    # Explicit False keeps the legacy render paths in the builders.
    assert "if not solid_cutaway_walls" in _func_src(
        "blender_kit/v4_builders.py", "build_interior_cutaway")
    assert "magnetopause_bow_edge is False" in _func_src(
        "blender_kit/v4_builders.py", "build_magnetosphere_shell")
