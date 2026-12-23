"""Hero framing, the Kerr local observer and fall, and the real Sun."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sim_core.kerr import horizon_rg

REPO = Path(__file__).resolve().parent.parent
FILM = REPO / "films" / "ton618-fall-to-horizon" / "spec.yaml"


@pytest.fixture(scope="module")
def raytracer():
    pytest.importorskip("mlx.core")
    from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX

    return KerrRaytracerMLX(sky_width=512, sky_height=256)


@pytest.mark.parametrize("r,falling", [
    (40.0, False), (10.0, False), (6.0, False),
    (10.0, True), (4.0, True), (2.05, True)])
def test_local_observer_sees_the_exact_shadow_size(raytracer, r, falling):
    """Closed form: Synge's static angle, then aberration for the faller."""
    from sim_core.kerr_raytracer_mlx import KerrCameraConfig

    sin_psi = 3 * math.sqrt(3) * math.sqrt(1 - 2 / r) / r
    psi = math.asin(sin_psi) if r > 3 else math.pi - math.asin(sin_psi)
    v = math.sqrt(2 / r) if falling else 0.0
    want = math.degrees(math.acos((math.cos(psi) + v) / (1 + v * math.cos(psi))))
    res = raytracer.render_frame(KerrCameraConfig(
        width=800, height=800, a_star=0.0, observer="local", infall_beta=v,
        r_obs_rg=r, inclination_deg=90.0, fov_x_deg=120.0, step_size=0.02,
        max_steps=600, r_disk_out_rg=6.01), return_captured=True)
    rows = np.nonzero(res["captured"][:, 400])[0]
    half = 0.5 * (rows.max() - rows.min() + 1)
    got = math.degrees(math.atan(half * math.tan(math.radians(60)) / 400))
    assert got == pytest.approx(want, abs=0.15)


def test_free_fall_rate_matches_the_geodesic():
    from sim_core.kerr_camera import fall_rates, free_fall_time

    for r, a, th in [(30.0, 0.6, 1.3), (5.0, 0.9, 1.0), (2.2, 0.6, 1.4)]:
        exact = -math.sqrt(2 * r * (r * r + a * a)) / (r * r + (a * math.cos(th)) ** 2)
        assert fall_rates(r, th, a, 1.0)[0] == pytest.approx(exact, rel=1e-9)
    # Without spin: tau = (2/3) (r0^1.5 - r1^1.5) / sqrt(2).
    want = 2 / 3 * (40 ** 1.5 - 2 ** 1.5) / math.sqrt(2)
    assert free_fall_time(40, 2, math.pi / 2, 0.0) == pytest.approx(want, rel=1e-5)


def test_fall_film_track_reaches_the_horizon_on_its_own_clock():
    from sim_core.kerr_camera import bake_track
    from sim_core.spec_schema import load_spec

    spec = load_spec(FILM)
    track, truth = bake_track(spec, spec.actors[0])
    r = track["r_rg"]
    start = int(13.0 * spec.fps)
    assert truth["kerr_reaches_stop"]
    assert r[-1] == pytest.approx(1.03 * horizon_rg(0.6))
    assert np.all(np.diff(r[start:]) <= 1e-9)
    assert np.abs(np.diff(np.log(r))).max() < 0.05  # no jump where the fall takes over
    days = track["days_to_horizon"]
    assert days[0] == pytest.approx(truth["kerr_fall_days"]) and days[-1] < 0.5
    assert np.all(np.diff(days) <= 1e-9)
    # What the gates read must be the path that is drawn.
    for key in spec.camera.keyframes[:-1]:
        at = np.interp(key.t_sec, np.arange(len(r)) / spec.fps, r)
        assert key.dist == pytest.approx(at, rel=0.01)


def test_disc_turbulence_does_not_wind_up(raytracer):
    from sim_core.kerr_raytracer_mlx import KerrCameraConfig

    def roughness(style, t):
        img = raytracer.render_frame(KerrCameraConfig(
            width=270, height=480, r_obs_rg=30, inclination_deg=20,
            fov_x_deg=60, disk_style=style, sim_time=t, dither_lsb=0)).astype(float)
        return np.abs(np.diff(img.sum(axis=2), axis=0)).mean()

    early, late = roughness("plasma", 100.0), roughness("plasma", 3100.0)
    assert late == pytest.approx(early, rel=0.25)


def test_iris_is_smooth_and_follows_the_light():
    from sim_core.kerr_raytracer_mlx import iris_exposure

    e = iris_exposure(np.r_[np.full(60, 0.6), np.full(60, 6.0)], fps=30)
    assert e[0] > 8 * e[-1] and np.all(np.diff(e) <= 1e-12)
    assert np.abs(np.diff(np.log(e))).max() < 0.07


@pytest.mark.parametrize("duration", [20.0, 36.0, 60.0])
@pytest.mark.parametrize("side", ["left", "right"])
def test_hero_crop_fills_the_opening_frame(duration, side):
    from sim_core.shot_design import HERO_CROP_AREA, compile_shot, hero_visible_area

    shot = compile_shot({"preset": "hero_crop_pullback", "hero": "Sun",
                         "hero_radius_units": 1.0, "handedness": side}, duration)
    u, v = shot.keyframes[0]["screen_uv"]
    fill = shot.metrics["fill_frac_frame0"]
    assert HERO_CROP_AREA[0] <= hero_visible_area(fill, (u, v)) <= HERO_CROP_AREA[1]
    assert u + fill / 2 > 1.0 or u - fill / 2 < 0.0
    assert shot.metrics["zoom_ratio_end_start"] >= 2.5
    assert hero_visible_area(0.5, (0.5, 0.5)) == pytest.approx(
        math.pi * 270 ** 2 / (1080 * 1920), rel=1e-3)


def test_oversized_fill_stays_out_of_other_presets():
    from sim_core.shot_design import compile_shot

    with pytest.raises(ValueError, match="fill"):
        compile_shot({"preset": "oblique_cutaway_orbit", "hero": "Sun",
                      "hero_radius_units": 1.0, "fill_frac": 1.05}, 45.0)


def test_real_sun_is_textured_gold_with_a_corona(tmp_path):
    mac = "/Applications/Blender.app/Contents/MacOS/Blender"
    blender = shutil.which("blender") or (mac if Path(mac).exists() else None)
    if blender is None:
        pytest.skip("Blender unavailable")
    script = tmp_path / "sun.py"
    script.write_text(f"""
import sys
sys.path.insert(0, {str(REPO)!r})
import bpy
from blender_kit.compat_53 import reset_scene, configure_eevee_render
from blender_kit.real_sun import build_real_sun
scene = reset_scene()
configure_eevee_render(scene, width=240, height=240, samples=8, fps=30)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
scene.collection.objects.link(cam); scene.camera = cam
cam.location = (0, -8, 0); cam.rotation_euler = (1.5707963, 0, 0)
build_real_sun("Sun", 1.0, (0, 0, 0), cam)
scene.render.filepath = {str(tmp_path / "sun.png")!r}
bpy.ops.render.render(write_still=True)
""")
    subprocess.run([blender, "-b", "--python-use-system-env",
                    "--python-exit-code", "1", "--python", str(script)],
                   check=True, capture_output=True, timeout=120)
    from PIL import Image

    px = np.asarray(Image.open(tmp_path / "sun.png").convert("RGB"), float)
    yy, xx = np.mgrid[0:240, 0:240]
    lum = px.mean(axis=2)
    # Find the disc from the picture so the lens does not matter.
    disc = lum > 0.45 * lum[110:130, 110:130].mean()
    radius = math.sqrt(disc.sum() / math.pi)
    rr = np.hypot(xx - 119.5, yy - 119.5) / radius
    face = px[rr < 0.8]
    red, _, blue = face.mean(axis=0)
    assert red > 1.6 * blue                      # gold, not white
    assert face.mean(axis=1).std() > 8           # structure, not a flat disc
    assert (face.min(axis=1) > 245).mean() < 0.02  # not blown out
    assert lum[(rr > 1.1) & (rr < 1.3)].mean() > 3 * lum[rr > 3.0].mean() + 2


def test_gate_runner_checks_the_shadow_of_a_kerr_film():
    import yaml

    from tools.gate_results import _raw_has_black_hole
    from verify.verify_bh_shadow import spec_has_black_hole
    from sim_core.spec_schema import load_spec

    assert _raw_has_black_hole(yaml.safe_load(FILM.read_text()))
    assert spec_has_black_hole(load_spec(FILM))
