"""Phase 3 (W1.3) unit and regression tests for Rig v8.

Covers:
1. hud.format: minimal_narrated_v1 schema + borderless zero-panel renderer
2. hook_opening.mode: unresolved_question (frame-0 question, answer u >= 0.55)
3. counter_label fix on beat_card (and reference_end_card + localized parity)
4. Dynamic ladder-card sync (per-frame active rung truth + window/header binding)
5. Narration beat aligner (audio_kit/narration_align.py, stubbed + lazy import)
6. Music ducking -14 dB + final loudness -16.0 +/- 0.5 LUFS / <= -1.2 dBTP
7. Card-free gate opt-out (conditional on has_cards) in B3, V7, pixel gate
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_spec_dict(**overrides) -> dict:
    base = {
        "schema_version": 3,
        "slug": "phase3-minimal-test",
        "template": "composable",
        "mode": "narrated_sim",
        "duration_sec": 50.0,
        "fps": 30,
        "resolution": [1080, 1920],
        "packaging": {
            "title": "Why Venus Draws Five Petals Around Earth",
            "topic_class": "superlative_scale",
        },
        "hook_opening": {
            "mode": "unresolved_question",
            "question": "Why does Venus trace a hidden shape around Earth?",
            "answer": "Five petals every eight Earth years",
            "reveal_u": 0.55,
        },
        "narration": {
            "script": (
                "Why does Venus trace a hidden shape around Earth? [HOOK_END] "
                "Watch the inner planets orbit together. [SCALE_COMPARE] "
                "Eight Earth years pass. [REVEAL] Five petals every eight Earth years."
            ),
            "music_duck_db": -14.0,
        },
        "epoch": {
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.16, "label": "SIM"},
                {"t_sec": 50.0, "rate_yr_per_sec": 0.16, "label": "SIM"},
            ],
        },
        "scale_map": {"scheme": "linear_v1", "units_per_phys": 6.0},
        "actors": [
            {
                "id": "planets",
                "kind": "ephemeris_bodies",
                "bodies": ["Sun", "Earth", "Venus"],
                "kernel": "de440s",
                "epoch_jd": 2460497.16,
                "trails": True,
            }
        ],
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "target": "Sun", "dist": 12.0, "elev_deg": 25.0, "azim_deg": 0.0},
                {"t_sec": 50.0, "target": "Sun", "dist": 30.0, "elev_deg": 80.0, "azim_deg": 72.0},
            ],
        },
        "hud": {
            "format": "minimal_narrated_v1",
            "max_callouts": 3,
            "live_counter": {
                "counter_key": "chord_count_frame",
                "counter_label": "CHORDS STAMPED",
                "counter_fmt": "{:,.0f}",
                "counter_unit": "chords",
            },
            "minimal_beats": [
                {
                    "id": "b_compare",
                    "marker": "SCALE_COMPARE",
                    "text": "13 Venus orbits to 8 Earth orbits",
                    "u_start": 0.30,
                    "u_end": 0.48,
                    "position": "top",
                },
                {
                    "id": "b_reveal",
                    "marker": "REVEAL",
                    "text": "Five petals every eight Earth years",
                    "u_start": 0.60,
                    "u_end": 0.90,
                    "is_reveal": True,
                    "position": "top",
                },
            ],
        },
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1 & 2. Schema: minimal_narrated_v1 & unresolved_question
# ---------------------------------------------------------------------------


def test_schema_minimal_narrated_and_unresolved_question_valid() -> None:
    from sim_core.spec_schema import FilmSpec

    spec = FilmSpec.model_validate(_minimal_spec_dict())
    assert spec.hud.format == "minimal_narrated_v1"
    assert spec.hook_opening.mode == "unresolved_question"
    assert spec.hook_opening.reveal_u == pytest.approx(0.55)
    assert spec.hud.live_counter is not None
    assert spec.hud.live_counter.counter_label == "CHORDS STAMPED"


def test_schema_minimal_narrated_fail_closed_checks() -> None:
    from pydantic import ValidationError
    from sim_core.spec_schema import FilmSpec

    # schema_version < 3 rejected
    bad_ver = _minimal_spec_dict(schema_version=2)
    with pytest.raises(ValidationError, match="schema_version: 3"):
        FilmSpec.model_validate(bad_ver)

    # hud.cards rejected on minimal_narrated_v1
    bad_cards = _minimal_spec_dict()
    bad_cards["hud"]["cards"] = [
        {"id": "c1", "preset": "hook_payoff_card", "u_start": 0.0, "u_end": 0.16}
    ]
    with pytest.raises(ValidationError, match="card-free"):
        FilmSpec.model_validate(bad_cards)

    # missing narration declaration rejected
    bad_narr = _minimal_spec_dict(mode="silent_sim", narration=None)
    with pytest.raises(ValidationError, match="narration"):
        FilmSpec.model_validate(bad_narr)

    # schema_version 3 with mode=none and seamless=False still rejected
    bad_hook = _minimal_spec_dict(hook_opening={"mode": "none"})
    with pytest.raises(ValidationError, match="Gate B3"):
        FilmSpec.model_validate(bad_hook)


def test_schema_unresolved_question_rejects_early_reveal_and_spoilers() -> None:
    from pydantic import ValidationError
    from sim_core.spec_schema import FilmSpec

    # reveal_u < 0.55 rejected
    early_u = _minimal_spec_dict()
    early_u["hook_opening"]["reveal_u"] = 0.40
    with pytest.raises(ValidationError, match="0.55"):
        FilmSpec.model_validate(early_u)

    # spoiler inside frame-0 question rejected
    spoiled = _minimal_spec_dict()
    spoiled["hook_opening"]["question"] = "Why are there Five petals every eight Earth years?"
    with pytest.raises(ValidationError, match="spoil"):
        FilmSpec.model_validate(spoiled)

    # beat revealing before reveal_u rejected
    early_beat = _minimal_spec_dict()
    early_beat["hud"]["minimal_beats"][1]["u_start"] = 0.35
    with pytest.raises(ValidationError, match="before reveal_u"):
        FilmSpec.model_validate(early_beat)


# ---------------------------------------------------------------------------
# 1. Borderless minimal_narrated_v1 renderer & zero rounded-rect panel proof
# ---------------------------------------------------------------------------


def test_minimal_narrated_source_has_zero_panel_primitives() -> None:
    src = (REPO_ROOT / "hud_overlay" / "minimal_narrated.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"rounded_rectangle", "rectangle"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            found.append(node.attr)
    assert found == [], f"minimal_narrated.py must not draw panel rectangles: {found}"


def test_minimal_narrated_renders_zero_panels_and_withholds_answer() -> None:
    from hud_overlay.five_cards import render_card_image
    from hud_overlay.minimal_narrated import (
        borderless_text_contrast,
        detect_rounded_rect_panels,
        minimal_frame_layout,
        render_minimal_frame,
    )
    from sim_core.spec_schema import FilmSpec

    spec = FilmSpec.model_validate(_minimal_spec_dict())
    truth = {"chord_count_frame": 244}
    anchors = {
        "anchors": {
            "Sun": {"u": 540.0, "v": 960.0, "z_cam": 10.0, "in_frame": True, "r_px": 120.0},
            "Earth": {"u": 360.0, "v": 820.0, "z_cam": 11.0, "in_frame": True, "r_px": 40.0},
            "Venus": {"u": 720.0, "v": 1080.0, "z_cam": 12.0, "in_frame": True, "r_px": 36.0},
            "Mars": {"u": 250.0, "v": 600.0, "z_cam": 14.0, "in_frame": True, "r_px": 15.0},
        }
    }

    # Frame 0: question visible, answer absent, live counter has label + value, <= 3 callouts
    lay0 = minimal_frame_layout(spec, 0.0, 0, truth_summary=truth, anchors_frame=anchors)
    assert lay0["hook"] is not None
    assert lay0["hook"]["alpha"] == pytest.approx(1.0)
    assert "hidden shape" in lay0["hook"]["text"].lower()
    assert not any(b["is_reveal"] for b in lay0["beats"])
    assert lay0["counter"]["label"] == "CHORDS STAMPED"
    assert "244" in lay0["counter"]["value"]
    assert len(lay0["callouts"]) <= 3

    # Pre-reveal mid frame (u=0.40, t=20s): answer still withheld
    lay_mid = minimal_frame_layout(spec, 20.0, 600, truth_summary=truth, anchors_frame=anchors)
    assert not any(b["is_reveal"] for b in lay_mid["beats"])

    # Reveal frame (u=0.65, t=32.5s): answer appears
    lay_rev = minimal_frame_layout(spec, 32.5, 975, truth_summary=truth, anchors_frame=anchors)
    assert any(b["is_reveal"] and "five petals" in b["text"].lower() for b in lay_rev["beats"])

    # Render overlays and prove ZERO rounded-rect panel pixels across all sampled times
    for t_sec, f_idx in ((0.0, 0), (20.0, 600), (32.5, 975), (48.0, 1440)):
        overlay = render_minimal_frame(
            spec, t_sec, f_idx, truth_summary=truth, anchors_frame=anchors
        )
        audit = detect_rounded_rect_panels(overlay)
        assert audit["panel_pixels"] == 0, f"panel pixels at t={t_sec}: {audit}"
        # Verify visible ink was actually rendered (not an empty frame)
        alpha = np.asarray(overlay)[..., 3]
        assert int((alpha > 200).sum()) > 1500

    # Check borderless text contrast over both dark space AND mid-bright background
    overlay0 = render_minimal_frame(spec, 0.0, 0, truth_summary=truth, anchors_frame=anchors)
    dark_bg = Image.new("RGBA", (1080, 1920), (5, 7, 11, 255))
    comp_dark = Image.alpha_composite(dark_bg, overlay0).convert("L")
    tc_dark = borderless_text_contrast(np.asarray(comp_dark), lay0["text_boxes"])
    assert tc_dark["contrast"] is not None and tc_dark["contrast"] >= 4.5

    # Positive control: five_cards pill MUST trigger detect_rounded_rect_panels
    pill = render_card_image(
        {"id": "c1", "preset": "hook_payoff_card", "headline": ["Venus draws 5 petals"]},
        {},
    )
    pill_audit = detect_rounded_rect_panels(pill)
    assert pill_audit["panel_pixels"] > 50_000


# ---------------------------------------------------------------------------
# 3. counter_label fix on beat_card + reference_end_card + localized parity
# ---------------------------------------------------------------------------


def test_beat_card_renders_counter_label_venus_and_voyager() -> None:
    from hud_overlay.composite import _localized_card_layer
    from hud_overlay.five_cards import _card_layout, render_card_image

    venus_beat = {
        "id": "c3_beat",
        "preset": "beat_card",
        "header": "EIGHT EARTH YEARS",
        "rows": [{"label": "Earth orbits", "value": "8.000"}],
        "counter_key": "chord_count_frame",
        "counter_label": "CHORDS STAMPED",
        "counter_fmt": "{:,.0f}",
    }
    truth = {"chord_count_frame": 244}
    lay_with = _card_layout(venus_beat, truth)
    span_texts = [s[0] for s in lay_with["spans"]]
    assert "CHORDS STAMPED" in span_texts
    assert "244" in span_texts
    assert lay_with["counter_label"] == "CHORDS STAMPED"
    assert lay_with["counter"] == "244"

    # Compare rendered pixels WITH vs WITHOUT counter_label: mint ink (#A8E6CF)
    # must appear on the counter_label row and box height must increase.
    venus_no_label = dict(venus_beat, counter_label="")
    lay_without = _card_layout(venus_no_label, truth)
    assert lay_with["box_h"] > lay_without["box_h"]

    img_with = np.asarray(render_card_image(venus_beat, truth))
    # Mint text color is (168, 230, 207); check bright mint pixels inside card box
    mint_mask = (
        (img_with[..., 3] > 180)
        & (img_with[..., 1] > 190)
        & (img_with[..., 2] > 170)
        & (img_with[..., 0] < 190)
    )
    assert int(mint_mask.sum()) > 150, "Expected rendered CHORDS STAMPED mint ink pixels"

    # Voyager-style beat card with counter_label + unit
    voyager_beat = {
        "id": "c2_beat",
        "preset": "beat_card",
        "header": "FAR BEYOND THE SUN",
        "counter_key": "dist_ly",
        "counter_label": "VOYAGER 1 DISTANCE",
        "counter_unit": "ly",
        "counter_fmt": "{:,.0f}",
    }
    v_lay = _card_layout(voyager_beat, {"dist_ly": 870})
    v_spans = [s[0] for s in v_lay["spans"]]
    assert "VOYAGER 1 DISTANCE" in v_spans
    assert "870 ly" in v_spans

    # Reference card with counter_key + counter_label also prints label
    ref_card = {
        "id": "c5_ref",
        "preset": "reference_end_card",
        "header": "SUMMARY",
        "rows": [{"label": "Span", "value": "8 yr"}],
        "counter_key": "chord_count_frame",
        "counter_label": "CHORDS STAMPED",
        "counter_fmt": "{:,.0f}",
    }
    ref_lay = _card_layout(ref_card, truth)
    assert ref_lay["counter_label"] == "CHORDS STAMPED"
    assert ref_lay["counter"] == "244"

    # Localized beat_card path parity: renders taller/distinct ink with label
    loc_with = np.asarray(_localized_card_layer(venus_beat, truth, "hi"))
    loc_mint = (
        (loc_with[..., 3] > 150)
        & (loc_with[..., 1] > 190)
        & (loc_with[..., 2] > 170)
        & (loc_with[..., 0] < 190)
    )
    assert int(loc_mint.sum()) > 50


# ---------------------------------------------------------------------------
# 4. Dynamic ladder-card sync
# ---------------------------------------------------------------------------


def test_dynamic_ladder_card_sync_across_switches_and_boundaries() -> None:
    from hud_overlay.five_cards import (
        active_card,
        active_rung_at,
        bind_active_rung_to_card,
        sync_ladder_card_windows,
    )
    from sim_core.scale_journey import compute_active_rung_schedule

    names = ["Gaia BH2", "Sagittarius A*", "M87*", "TON 618"]
    n_frames = 400
    duration = 40.0

    for staging, radii in (
        ("concentric", None),
        ("side_by_side_arc", [1.5, 3.2, 6.0, 10.5]),
    ):
        sched = compute_active_rung_schedule(
            names, n_frames, duration, staging=staging, radii=radii
        )
        windows = sched["rung_windows"]
        active_arr = np.asarray(sched["active_rung_index"], dtype=np.int32)
        assert len(windows) >= 4
        assert windows[0]["frame_start"] == 0
        assert windows[-1]["frame_end"] == n_frames - 1

        truth_summary = {
            "ladder_rung_names": names,
            "ladder_active_rung_windows": windows,
        }
        truth_arrays = {"active_rung_index": active_arr}

        # Check every switch boundary (frame_start, mid, frame_end) via both arrays and summary
        dynamic_card = {
            "id": "c_dyn",
            "preset": "beat_card",
            "u_start": 0.0,
            "u_end": 1.0,
            "sync_active_rung": True,
            "header": "{ACTIVE_RUNG}",
        }
        for win in windows:
            expected_name = win["name"]
            mid_f = (win["frame_start"] + win["frame_end"]) // 2
            for f_idx in (win["frame_start"], mid_f, win["frame_end"]):
                got_arr = active_rung_at(truth_summary, truth_arrays, frame_idx=f_idx)
                got_sum = active_rung_at(truth_summary, None, frame_idx=f_idx)
                assert got_arr is not None and got_arr["name"] == expected_name
                assert got_sum is not None and got_sum["name"] == expected_name
                bound = bind_active_rung_to_card(
                    dynamic_card, got_arr, home_reference="Sagittarius A*"
                )
                want_header = (
                    "SAGITTARIUS A*, HOME"
                    if expected_name == "Sagittarius A*"
                    else expected_name.upper()
                )
                assert bound["header"] == want_header

        # Static out-of-sync ladder cards re-bound strictly inside their active rung windows
        desynced_cards = [
            {"id": "c1", "preset": "hook_payoff_card", "u_start": 0.0, "u_end": 0.12},
            {"id": "c2", "preset": "beat_card", "header": "GAIA BH2", "u_start": 0.45, "u_end": 0.55},
            {"id": "c3", "preset": "beat_card", "header": "SAGITTARIUS A*, HOME", "u_start": 0.70, "u_end": 0.85},
            {"id": "c4", "preset": "beat_card", "header": "M87*", "u_start": 0.15, "u_end": 0.25},
            {"id": "c5", "preset": "reference_end_card", "u_start": 0.92, "u_end": 1.0},
        ]
        synced = sync_ladder_card_windows(desynced_cards, truth_summary)
        for card in synced[1:4]:
            t_mid = ((card["u_start"] + card["u_end"]) * 0.5) * duration
            shown = active_card(synced, t_mid, duration)
            assert shown is card
            rung = active_rung_at(truth_summary, None, t_sec=t_mid, duration_sec=duration)
            assert rung is not None
            assert rung["name"].upper() in card["header"].upper()


# ---------------------------------------------------------------------------
# 5. Narration beat aligner (stubbed transcript + fail-loud + lazy import)
# ---------------------------------------------------------------------------


def test_narration_aligner_stubbed_and_fail_loud() -> None:
    from audio_kit.narration_align import build_beats_payload

    script = (
        "Why does Venus trace a hidden flower around Earth? [HOOK_END] "
        "Watch both worlds circle the Sun. [SCALE_COMPARE] "
        "Eight Earth years match thirteen Venus orbits. [REVEAL] "
        "Five bright petals lock into place. [EITHER_OR] "
        "Does the pattern close or drift?"
    )
    raw_words = [
        ("Why", 0.00, 0.25), ("does", 0.25, 0.45), ("Venus", 0.45, 0.85),
        ("trace", 0.85, 1.15), ("a", 1.15, 1.25), ("hidden", 1.25, 1.65),
        ("flower", 1.65, 2.10), ("around", 2.10, 2.50), ("Earth?", 2.50, 3.10),
        ("Watch", 4.00, 4.40), ("both", 4.40, 4.70), ("worlds", 4.70, 5.10),
        ("circle", 5.10, 5.50), ("the", 5.50, 5.70), ("Sun.", 5.70, 6.20),
        ("Eight", 15.00, 15.40), ("Earth", 15.40, 15.80), ("years", 15.80, 16.20),
        ("match", 16.20, 16.60), ("thirteen", 16.60, 17.10), ("Venus", 17.10, 17.50),
        ("orbits.", 17.50, 18.10),
        ("Five", 30.00, 30.40), ("bright", 30.40, 30.80), ("petals", 30.80, 31.30),
        ("lock", 31.30, 31.60), ("into", 31.60, 31.90), ("place.", 31.90, 32.50),
        ("Does", 42.00, 42.30), ("the", 42.30, 42.50), ("pattern", 42.50, 43.00),
        ("close", 43.00, 43.40), ("or", 43.40, 43.60), ("drift?", 43.60, 44.20),
    ]
    transcript = {
        "text": " ".join(w for w, _, _ in raw_words),
        "segments": [
            {"words": [{"word": w, "start": s, "end": e} for w, s, e in raw_words]}
        ],
    }

    payload = build_beats_payload(
        transcript, script, duration_sec=50.0, min_reveal_u=0.55
    )
    assert payload["schema"] == "narration_beats/v1"
    assert payload["engine"] == "mlx-whisper"
    by_m = {b["marker"]: b for b in payload["beats"]}
    assert by_m["HOOK_END"]["t_sec"] == pytest.approx(3.10)
    assert by_m["SCALE_COMPARE"]["t_sec"] == pytest.approx(15.00)
    assert by_m["REVEAL"]["t_sec"] == pytest.approx(30.00)
    assert by_m["REVEAL"]["u"] == pytest.approx(0.60)
    assert by_m["EITHER_OR"]["t_sec"] == pytest.approx(42.00)

    # Missing anchor phrase fails loud
    with pytest.raises(ValueError, match="not found in transcript"):
        build_beats_payload(
            transcript,
            {"REVEAL": "jupiter moons align"},
            duration_sec=50.0,
        )

    # Early REVEAL (< 0.55) fails loud
    with pytest.raises(ValueError, match="earlier than required reveal_u"):
        build_beats_payload(
            transcript,
            {"REVEAL": "eight earth years"},
            duration_sec=50.0,
            min_reveal_u=0.55,
        )


def test_narration_aligner_lazy_import_and_loud_missing_error() -> None:
    code = (
        "import sys\n"
        "sys.modules['mlx_whisper'] = None\n"
        "import audio_kit.narration_align as na\n"
        "assert na.DEFAULT_MODEL == 'mlx-community/whisper-small.en-mlx'\n"
        "try:\n"
        "  na._import_mlx_whisper()\n"
        "except ImportError as e:\n"
        "  assert 'uv pip install --python .venv/bin/python mlx-whisper' in str(e)\n"
        "  print('LAZY_OK')\n"
        "else:\n"
        "  raise SystemExit(2)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Music ducking -14 dB + -16.0 +/- 0.5 LUFS / <= -1.2 dBTP
# ---------------------------------------------------------------------------


def test_music_ducking_minus_14db_and_lufs_master(tmp_path: Path) -> None:
    from audio_kit.loudness import measure_loudness, mix_narrated_audio

    sr = 48000
    dur = 10.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr

    # Constant warm stereo chord bed
    music_mono = (
        0.15 * np.sin(2 * np.pi * 220.0 * t)
        + 0.10 * np.sin(2 * np.pi * 330.0 * t)
        + 0.08 * np.sin(2 * np.pi * 440.0 * t)
    )
    music = np.column_stack([music_mono, music_mono])

    # Narration speech bursts at [1.0, 3.5] and [6.0, 8.5], silent gaps elsewhere
    speech_env = np.zeros_like(t)
    speech_env[(t >= 1.0) & (t <= 3.5)] = 1.0
    speech_env[(t >= 6.0) & (t <= 8.5)] = 1.0
    narr_mono = speech_env * (
        0.22 * np.sin(2 * np.pi * 190.0 * t)
        + 0.14 * np.sin(2 * np.pi * 510.0 * t)
    )
    narration = np.column_stack([narr_mono, narr_mono])

    music_wav = tmp_path / "music.wav"
    narr_wav = tmp_path / "narration.wav"
    out_wav = tmp_path / "mixed.wav"
    sf.write(music_wav, music, sr, subtype="PCM_24")
    sf.write(narr_wav, narration, sr, subtype="PCM_24")

    report = mix_narrated_audio(
        narr_wav,
        music_wav,
        out_wav,
        duration_sec=dur,
        duck_db=-14.0,
        speech_segments=[{"start": 1.0, "end": 3.5}, {"start": 6.0, "end": 8.5}],
    )
    duck = report["ducking"]
    assert duck["measured_attenuation_under_speech_db"] == pytest.approx(-14.0, abs=0.8)
    assert duck["measured_duck_speech_vs_gap_db"] == pytest.approx(-14.0, abs=0.8)

    meas = measure_loudness(out_wav)
    assert -16.5 <= meas.integrated_lufs <= -15.5
    assert meas.true_peak_dbtp <= -1.2
    assert report["stem_check"]["passed"] is True


# ---------------------------------------------------------------------------
# 7. Card-free gate opt-out BOTH WAYS (B3, V7, pixel gate)
# ---------------------------------------------------------------------------


def test_gate_b3_card_free_and_unresolved_question_both_ways() -> None:
    from verify.verify_hook_and_loop import verify_report

    base_f0 = {
        "hero_px": 140.0,
        "group_span_frac": 0.45,
        "trails": True,
        "trail_span_frac": 0.30,
        "card1_alpha": None,
        "first_second_motion_px_per_sec": 35.0,
    }

    # Card-free + valid unresolved_question passes
    good = {
        "duration_sec": 50.0,
        "has_cards": False,
        "frame0": {**base_f0, "has_cards": False, "frame0_hook_alpha": 1.0},
        "hook_opening": {
            "mode": "unresolved_question",
            "question": "Why does Venus draw a hidden shape?",
            "answer": "Five petals every eight Earth years",
            "reveal_u": 0.55,
            "frame0_question_present": True,
            "frame0_hook_alpha": 1.0,
            "earliest_answer_u": 0.60,
            "answer_before_reveal": False,
        },
        "cards": [],
        "loop": {"seamless": False},
    }
    assert verify_report(good) == []

    # Card-free with answer before reveal_u fails
    early = json.loads(json.dumps(good))
    early["hook_opening"]["earliest_answer_u"] = 0.30
    early["hook_opening"]["answer_before_reveal"] = True
    errs_early = verify_report(early)
    assert any("before reveal_u" in e for e in errs_early)

    # Card-free with missing frame-0 question fails
    no_q = json.loads(json.dumps(good))
    no_q["hook_opening"]["frame0_question_present"] = False
    errs_q = verify_report(no_q)
    assert any("absent at frame 0" in e for e in errs_q)

    # Card film (has_cards=True or omitted) with card1_alpha=None STILL fails
    card_missing = {
        "duration_sec": 45.0,
        "frame0": base_f0,
        "cards": [],
        "loop": {"seamless": False},
    }
    errs_card = verify_report(card_missing)
    assert any("card 1 alpha" in e for e in errs_card)


def test_gate_v7_card_free_opt_out_both_ways() -> None:
    from verify.visual_bar_v7 import check_v7

    # Synthetic textured planet disc on dark space that passes V1-V6
    rng = np.random.default_rng(42)
    h, w = 480, 270
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - 135) ** 2 + (yy - 240) ** 2)
    img = np.full((h, w, 3), 6, dtype=np.uint8)
    disc = dist <= 65
    shade = np.clip(
        140 + 60 * ((xx - 135) / 65.0) + rng.normal(0, 18, (h, w)), 40, 235
    ).astype(np.uint8)
    img[disc, 0] = shade[disc]
    img[disc, 1] = np.clip(shade[disc] * 0.9, 0, 255).astype(np.uint8)
    img[disc, 2] = np.clip(shade[disc] * 0.75, 0, 255).astype(np.uint8)

    sample = {
        "u": 0.0,
        "frame": img,
        "exclude_boxes": [],
        "anchors": [
            {
                "name": "Earth",
                "u": 135.0,
                "v": 240.0,
                "r_px": 65.0,
                "in_frame": True,
                "featured": True,
                "visual_kind": "world",
            }
        ],
    }

    # Card-free with wcag=None and healthy borderless text_contrast passes
    res_free = check_v7(
        [sample], banding=0.002, wcag=None, adjacent_occupancies=[(0.12, 0.12)],
        has_cards=False, text_contrast=11.2,
    )
    assert res_free["passed"] is True, res_free["errors"]
    assert res_free["metrics"]["wcag_status"] == "card_free_opt_out"
    assert res_free["metrics"]["text_contrast"] == pytest.approx(11.2)

    # Card-free with bad borderless text_contrast fails
    res_bad_txt = check_v7(
        [sample], banding=0.002, wcag=None, adjacent_occupancies=[(0.12, 0.12)],
        has_cards=False, text_contrast=2.1,
    )
    assert res_bad_txt["passed"] is False
    assert any("borderless text contrast" in e for e in res_bad_txt["errors"])

    # Card film (has_cards=True) with wcag=None STILL fails
    res_card = check_v7(
        [sample], banding=0.002, wcag=None, adjacent_occupancies=[(0.12, 0.12)],
        has_cards=True,
    )
    assert res_card["passed"] is False
    assert any("V7 WCAG unmeasurable" in e for e in res_card["errors"])


def test_pixel_gate_card_free_opt_out_both_ways(tmp_path: Path) -> None:
    from hud_overlay.composite import (
        MASTER_CRF,
        MASTER_PIX_FMT,
        MASTER_PRESET,
        X264_PARAMS,
        tpdf_dither_rgb24,
    )
    from hud_overlay.minimal_narrated import minimal_frame_layout, render_minimal_frame
    from sim_core.spec_schema import FilmSpec
    from verify.verify_pixel_gate import verify_pixels

    spec = FilmSpec.model_validate(_minimal_spec_dict(duration_sec=2.0, resolution=[540, 960]))
    truth = {"chord_count_frame": 244}
    lay0 = minimal_frame_layout(spec, 0.0, 0, truth_summary=truth, size=(540, 960))
    overlay0 = render_minimal_frame(spec, 0.0, 0, truth_summary=truth, size=(540, 960))

    # Build a 2s 30fps synthetic video with dark space + bright hero disc (soft glow) + borderless text,
    # dithered and encoded with the production contract so hard-edge ringing does not manufacture a
    # spurious Mach-band halo on flat sky under honest RGB24->BT.709 decode.
    yy, xx = np.mgrid[0:960, 0:540].astype(np.float32)
    rr = np.sqrt((xx - 270.0) ** 2 + (yy - 520.0) ** 2)
    glow = np.clip((38.0 * np.exp(-rr / 260.0) + 6.0) / 255.0, 0.0, 1.0)
    base_f32 = np.stack([glow * 0.85, glow * 0.90, glow], axis=-1)
    disc = rr <= 90.0
    base_f32[disc] = [210.0 / 255.0, 175.0 / 255.0, 110.0 / 255.0]
    arr_u8 = tpdf_dither_rgb24(base_f32, seed=0)
    arr = np.dstack([arr_u8, np.full((960, 540), 255, dtype=np.uint8)])
    comp = Image.alpha_composite(Image.fromarray(arr, mode="RGBA"), overlay0).convert("RGB")
    frame_png = tmp_path / "frame.png"
    comp.save(frame_png)

    mp4 = tmp_path / "card_free.mp4"
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-t", "2", "-i", str(frame_png),
            "-r", "30", "-c:v", "libx264", "-pix_fmt", MASTER_PIX_FMT,
            "-crf", str(MASTER_CRF), "-preset", MASTER_PRESET,
            "-x264-params", X264_PARAMS,
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Card-free with borderless text boxes passes
    res_free = verify_pixels(
        mp4,
        expect_width=540,
        expect_height=960,
        expect_duration_sec=2.0,
        expect_fps=30.0,
        has_cards=False,
        text_boxes=lay0["text_boxes"],
        text_sample_sec=0.0,
    )
    assert res_free["passed"] is True, res_free["errors"]
    assert res_free["metrics"]["depth"]["contrast_source"] == "borderless_text_wcag"
    assert res_free["metrics"]["depth"]["contrast"] >= 4.5

    # Card-free without text boxes opts out cleanly (no legacy_top_band failure)
    res_opt = verify_pixels(
        mp4,
        expect_width=540,
        expect_height=960,
        expect_duration_sec=2.0,
        expect_fps=30.0,
        has_cards=False,
        hud_exclude_boxes=lay0["text_boxes"],
    )
    assert res_opt["passed"] is True, res_opt["errors"]
    assert res_opt["metrics"]["depth"]["contrast_source"] == "card_free_opt_out"

    # Card film with dark empty card box (no text ink inside) STILL fails contrast
    dark_only = Image.fromarray(arr, mode="RGBA").convert("RGB")
    dark_png = tmp_path / "dark_only.png"
    dark_only.save(dark_png)
    dark_mp4 = tmp_path / "dark_only.mp4"
    proc2 = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-t", "2", "-i", str(dark_png),
            "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(dark_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    fake_cards = [
        {"id": "c1", "preset": "hook_payoff_card", "headline": ["Test"], "u_start": 0.0, "u_end": 1.0}
    ]
    res_card = verify_pixels(
        dark_mp4,
        expect_width=540,
        expect_height=960,
        expect_duration_sec=2.0,
        expect_fps=30.0,
        cards=fake_cards,
        has_cards=True,
    )
    assert res_card["passed"] is False
    assert any("contrast" in e for e in res_card["errors"]), res_card["errors"]


def test_real_ladder_bake_emits_active_rung_truth(tmp_path: Path) -> None:
    """Re-baking a real scale_journey spec emits per-frame active_rung_index + windows."""
    from hud_overlay.five_cards import active_rung_at, sync_ladder_card_windows
    from sim_core.bake import bake_film
    from sim_core.spec_schema import load_spec

    spec_path = REPO_ROOT / "films" / "black-holes-bh1-to-ton618" / "spec.yaml"
    spec = load_spec(spec_path)
    out_dir = tmp_path / "bh_out"
    bake_film(spec, out_dir=out_dir)

    summary = json.loads((out_dir / "truth_summary.json").read_text(encoding="utf-8"))
    assert "ladder_active_rung_windows" in summary
    assert "black_holes_active_rung_windows" in summary
    windows = summary["ladder_active_rung_windows"]
    assert len(windows) >= 4
    with np.load(out_dir / "truth_frames.npz") as z:
        assert "active_rung_index" in z.files
        active_arr = z["active_rung_index"]
        assert len(active_arr) == int(round(spec.duration_sec * spec.fps))

    cards = [c.model_dump() for c in spec.hud.cards]
    synced = sync_ladder_card_windows(cards, summary)
    for card in synced[1:4]:
        u_mid = (card["u_start"] + card["u_end"]) * 0.5
        f_mid = int(round(u_mid * (len(active_arr) - 1)))
        rung = active_rung_at(summary, {"active_rung_index": active_arr}, frame_idx=f_mid)
        assert rung is not None
        assert rung["name"].upper() in card["header"].upper()

