"""Regression tests for the Carbon review items closed on Dec 23, 2026."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent


def test_capped_sheet_floor_normals_point_up():
    from sim_core.gravity_sheet import evaluate_sheet_height_and_normals

    wells = [{"x": 0.0, "y": 0.0, "W": 40.0, "eps": 1.0, "r_cut": 20.0}]
    z, n = evaluate_sheet_height_and_normals(
        np.array([[0.5, 0.0], [8.0, 0.0]]), wells, z_cap=-17.0)
    assert z[0] == -17.0 and np.allclose(n[0], [0.0, 0.0, 1.0])
    assert z[1] > -17.0 and abs(n[1][0]) > 0.1


def test_parabolic_minimum_exact_on_uneven_samples():
    from sim_core.galactic_probes import parabolic_minimum

    t = np.array([0.0, 1.0, 1.3, 4.0])
    t_min, d_min = parabolic_minimum(t, 2.0 + 3.0 * (t - 1.6) ** 2)
    assert t_min == pytest.approx(1.6, abs=1e-12)
    assert d_min == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("size", [(1080, 1920), (720, 1280)])
def test_caption_box_clears_platform_safe_zone(size):
    from hud_overlay.phrase_captions import place_caption
    from hud_overlay.safe_zones import BBox, is_box_in_safe_zone

    box = BBox(*map(float, place_caption([], *size)), kind="c", label_id="c")
    assert is_box_in_safe_zone(box, *size) == (True, [])


def test_long_caption_text_stays_inside_its_box():
    from hud_overlay.composite import _phrase_caption_layers

    spec = SimpleNamespace(duration_sec=10.0)
    layer, = _phrase_caption_layers(
        [{"start_sec": 0.0, "end_sec": 5.0, "text": "W" * 42}], spec, [],
        1.0, 30, 1080, 1920, hud_boxes={})
    x0, _, x1, _ = layer.getbbox()
    assert x0 >= 84 and x1 <= 891


def test_looping_score_keeps_level_at_the_seam(tmp_path):
    import soundfile as sf

    from audio_kit.score_gen import generate_score
    from audio_kit.slow_swell import SwellParams

    def edge_ratio(**kw):
        path = tmp_path / "s.wav"
        generate_score(path, duration_sec=8.0, pulse_tick=False, **kw)
        audio, sr = sf.read(path)
        n = int(0.025 * sr)
        rms = lambda x: math.sqrt(float(np.mean(x ** 2)))
        return rms(audio[-n:]) / rms(audio[-4 * n:-3 * n])

    assert edge_ratio() < 0.35  # one-shot scores still fade out
    assert edge_ratio(swell_params=SwellParams()) > 0.7


def test_ring_swarm_cannot_declare_capture():
    from sim_core.spec_schema import ParticleSwarmActorSpec

    capture = {"capture_radius_rs": 2.6, "period_source": "test"}
    base = {"kind": "particle_swarm", "id": "s"}
    with pytest.raises(ValueError, match="distribution ring"):
        ParticleSwarmActorSpec(**base, distribution="ring", capture=capture)


def test_calibration_edits_only_its_own_block(tmp_path):
    from tools.calibrate_proofs import apply_changes, read_spec_values

    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "scale_map:\n  zoom_ratio: 99.0  # not the camera\n"
        "camera:\n  shot:\n    zoom_ratio: 7.0  # keep me\n"
        "look: # comment\n  dither_amplitude_lsb: 6.0\n")
    assert read_spec_values(spec)["zoom_ratio"] == 7.0
    apply_changes(spec, {"zoom_ratio": 8.87, "vignette_strength": 0.05})
    text = spec.read_text()
    raw = yaml.safe_load(text)
    assert raw["scale_map"]["zoom_ratio"] == 99.0
    assert raw["camera"]["shot"]["zoom_ratio"] == 8.87
    assert raw["look"] == {"vignette_strength": 0.05,
                           "dither_amplitude_lsb": 6.0}
    assert "# keep me" in text and "# comment" in text
    with pytest.raises(ValueError, match="fill_frac"):
        apply_changes(spec, {"fill_frac": 0.5})
    assert spec.read_text() == text


def test_calibration_edits_every_real_spec_shape(tmp_path):
    from tools.calibrate_proofs import apply_changes, read_spec_values

    spec = tmp_path / "spec.yaml"
    for src in sorted((REPO / "films").glob("*/spec.yaml")):
        spec.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        changes = {"vignette_strength": 0.07}
        if "zoom_ratio" in read_spec_values(spec):
            changes["zoom_ratio"] = 5.55
        apply_changes(spec, changes)
        got = read_spec_values(spec)
        assert {k: got[k] for k in changes} == changes, src


def test_on_screen_text_is_linted(tmp_path):
    from verify.verify_spec import verify_spec

    raw = yaml.safe_load(
        (REPO / "films/ton618-kerr-strands-and-subrings/spec.yaml").read_text())
    raw["packaging"]["title"] += " \u2014 now"
    raw["hud"]["cards"][1]["rows"][0]["label"] += " \u2014"
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    errors = "\n".join(verify_spec(path).errors)
    assert "packaging.title: contains forbidden em dash" in errors
    assert "hud.cards[1].rows[0].label: contains forbidden em dash" in errors


def test_blocked_gate_record_exits_2_and_disclosure_policy(tmp_path):
    from tools.gate_record import compile_pack, main

    spec = tmp_path / "spec.yaml"
    spec.write_text("slug: x\n")
    assert main([str(tmp_path)]) == 2
    assert compile_pack(tmp_path)["youtube_ai_synthetic_scene"] is True
    off = "slug: x\npackaging: {youtube_ai_synthetic_scene: false}\n"
    spec.write_text(off)
    assert compile_pack(tmp_path)["youtube_ai_synthetic_scene"] is False
    spec.write_text(off + "hybrid: {enabled: true}\n")
    pack = compile_pack(tmp_path)
    assert pack["youtube_ai_synthetic_scene"] is True
    assert any("generated footage" in b for b in pack["publish_blockers"])


@pytest.mark.parametrize("duration", [30.0, 45.0, 60.0])
def test_default_scale_ladder_shot_compiles(duration):
    from sim_core.shot_design import compile_shot

    assert compile_shot({"preset": "scale_engulf_pullback",
                         "hero": "origin",
                         "hero_radius_units": 1.0}, duration)


def test_zero_view_posts_count_in_cohort():
    from tools.analytics_loop import join, outlier_multiples

    rows = [{"slug": s, "views": v, "age_hours": 24}
            for s, v in [("a", 0), ("b", 100), ("c", 300)]]
    out = {r["slug"]: r for r in outlier_multiples(
        join([{"slug": r["slug"]} for r in rows], rows))}
    assert out["a"]["outlier_multiple"] == 0.0
    assert out["c"]["outlier_multiple"] == 3.0


def test_failed_shard_stops_its_siblings(tmp_path, monkeypatch):
    from tools import render_sharded

    fake = tmp_path / "blender"
    fake.write_text(f"#!{sys.executable}\nimport sys, time\n"
                    "i = sys.argv.index('--frame-start')\n"
                    "sys.exit(3) if sys.argv[i + 1] == '0' else time.sleep(60)\n")
    fake.chmod(0o755)
    (tmp_path / "frame_manifest.json").write_text(json.dumps(
        {"width": 8, "height": 8, "fps": 30, "frames": [{}] * 8}))
    (tmp_path / "truth_frames.npz").write_bytes(b"x")
    children = []
    real = subprocess.Popen
    monkeypatch.setattr(render_sharded.subprocess, "Popen",
                        lambda *a, **k: children.append(real(*a, **k)) or children[-1])
    with pytest.raises(RuntimeError, match="shard 0 exited with code 3"):
        render_sharded.run_sharded_render(
            "composable", REPO / "films/ton618-vs-1000-pulsars/spec.yaml",
            tmp_path / "truth_frames.npz", tmp_path, jobs=2,
            blender_bin=str(fake))
    assert len(children) == 2 and all(p.poll() is not None for p in children)


def test_narration_reaches_the_shipped_audio(tmp_path, monkeypatch):
    import soundfile as sf

    from audio_kit import narrate

    sr = 48000
    t = np.arange(4 * sr) / sr
    voice = np.where((t > 1) & (t < 3), 0.3 * np.sin(2 * np.pi * 300 * t), 0)
    sf.write(tmp_path / "voice.wav", voice, sr)
    sf.write(tmp_path / "score_raw.wav", 0.2 * np.sin(2 * np.pi * 90 * t), sr)
    spec = SimpleNamespace(
        duration_sec=4.0, hud=SimpleNamespace(format="minimal_narrated_v1"),
        narration=SimpleNamespace(audio_path="voice.wav", beats_path=None,
                                  script="", markers={}, music_duck_db=-14.0))
    monkeypatch.setattr(narrate, "load_spec", lambda _p: spec)
    narrate.build(tmp_path / "spec.yaml", tmp_path)
    audio, _ = sf.read(tmp_path / "score.wav")
    power = np.abs(np.fft.rfft(audio[sr * 3 // 2:sr * 5 // 2, 0]))
    assert power[300] > 3 * power[90]
    spec.narration.audio_path = None
    with pytest.raises(ValueError, match="without a voice"):
        narrate.build(tmp_path / "spec.yaml", tmp_path)
    makefile = (REPO / "Makefile").read_text()
    assert makefile.count("-m audio_kit.narrate") == 2


def test_orbitals_are_normalized_and_schedule_is_continuous():
    from sim_core.orbitals import (
        check_state, orbital_schedule, psi, radius_enclosing)

    for state in [(1, 0, 0), (2, 1, 0), (3, 2, 1), (4, 3, -2)]:
        half = 1.5 * radius_enclosing(state)
        axis = np.linspace(-half, half, 81)
        x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
        total = float((psi(state, x, y, z) ** 2).sum()) * (axis[1] - axis[0]) ** 3
        assert total == pytest.approx(1.0, abs=5e-3), state
    index, mix = orbital_schedule([(1, 0, 0), (2, 1, 0), (3, 2, 0)], 300, 0.45)
    assert index[0] == 0 and index[-1] == 2
    assert np.abs(np.diff(index + mix)).max() < 0.05
    with pytest.raises(ValueError, match="invalid orbital"):
        check_state((2, 2, 0))


def test_specs_can_reach_the_volume_renderer():
    from sim_core.spec_schema import LookSpec

    look = LookSpec(render_engine="cycles_metal")
    assert look.render_engine == "cycles_metal" and look.volume_builders is None
    assert LookSpec().render_engine == "eevee"


def test_retired_hybrid_keys_load_only_when_disabled():
    from sim_core.spec_schema import HybridSpec

    old = {"transport": "flow_pack", "style_preset": "volumetric_gas"}
    assert HybridSpec.model_validate({"enabled": False, **old}).enabled is False
    with pytest.raises(ValueError):
        HybridSpec.model_validate({"enabled": True, **old})


def test_each_planet_gets_its_own_sunward_key_light(tmp_path):
    """Near and far planets render equally bright (point light left far ones black)."""
    import shutil

    mac = "/Applications/Blender.app/Contents/MacOS/Blender"
    blender = shutil.which("blender") or (mac if Path(mac).exists() else None)
    if blender is None:
        pytest.skip("Blender unavailable")
    script = tmp_path / "keys.py"
    script.write_text(f"""
import sys, json
sys.path.insert(0, {str(REPO)!r})
import bpy, numpy as np
from blender_kit.compat_53 import reset_scene, configure_eevee_render
from blender_kit.scene_runner import (
    _ensure_sun_lights, _ensure_body_key_lights, _orient_directional_light)
scene = reset_scene()
configure_eevee_render(scene, width=200, height=100, samples=8, fps=30)
def ball(name, x, r=1.0):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, 0, 0))
    o = bpy.context.active_object; o.name = name; return o
sun, near, far = ball("Sun", 0, 0.5), ball("Near", 6), ball("Far", 40)
light, _ = _ensure_sun_lights(scene, np.array([1.0, 0, 0]), sun)
keys = _ensure_body_key_lights(scene, light, {{"Near": near, "Far": far}})
for k in keys.values():
    _orient_directional_light(k, np.array([-1.0, 0, 0]))
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
scene.collection.objects.link(cam); scene.camera = cam
cam.data.type = "ORTHO"; cam.data.ortho_scale = 4.0
cam.rotation_euler = (1.5707963, 0, 0)
out = {{}}
for o in (near, far):
    cam.location = (o.location.x, -20, 0)
    scene.render.filepath = {str(tmp_path)!r} + "/" + o.name + ".png"
    bpy.ops.render.render(write_still=True)
""")
    subprocess.run([blender, "-b", "--python-use-system-env",
                    "--python-exit-code", "1", "--python", str(script)],
                   check=True, capture_output=True, timeout=120)
    from PIL import Image

    lit, dark = [], []
    for name in ("Near", "Far"):
        px = np.asarray(Image.open(tmp_path / f"{name}.png").convert("L"), float)
        lit.append(px[45:55, 60:75].mean())    # limb facing the Sun
        dark.append(px[45:55, 125:140].mean())
    assert min(lit) > 60 and abs(lit[0] - lit[1]) < 5
    assert max(dark) < 0.5 * min(lit)


def test_borderless_hypothetical_film_states_it_in_the_question():
    from verify.verify_claims import check_hypothetical_card1_guard

    spec = {"packaging": {"hypothetical": True, "hypothetical_basis": "x"},
            "hud": {"format": "minimal_narrated_v1"},
            "hook_opening": {"question": "Can Jupiter do this?"}}
    assert any("hook_opening.question" in e
               for e in check_hypothetical_card1_guard(spec))
    spec["hook_opening"]["question"] = "Hypothetical: can Jupiter do this?"
    assert check_hypothetical_card1_guard(spec, "Hypothetical flyby.") == []
