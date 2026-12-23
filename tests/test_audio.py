"""Tests for FluidSynth score generation, EBU R128 loudness, and verify_film Gate C/D."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audio_kit.loudness import check_audio_stem, measure_loudness, normalize_audio
from audio_kit.score_gen import generate_score
from hud_overlay.composite import encode_frames_dir_dithered
from verify.verify_film import verify_film


def test_score_gen_loudness_and_verify_film_pipeline(tmp_path: Path) -> None:
    raw_wav = tmp_path / "score_raw.wav"
    norm_wav = tmp_path / "score.wav"
    frames_dir = tmp_path / "frames"
    gate_dir = tmp_path / "gate_frames"
    master_mp4 = tmp_path / "master.mp4"

    duration_sec = 6.0
    fps = 30
    n_frames = int(round(duration_sec * fps))

    # 1. Generate original piano + organ + clock tick score via FluidSynth.
    generate_score(raw_wav, duration_sec=duration_sec, key="D_minor", bpm=72, pulse_tick=True)
    assert raw_wav.exists()

    # 2. Normalize to -16.0 LUFS with -1.2 dBTP pre-AAC true-peak ceiling.
    wav_loud = normalize_audio(raw_wav, norm_wav, target_lufs=-16.0, true_peak_ceiling_dbtp=-1.2)
    assert -18.0 <= wav_loud.integrated_lufs <= -14.0
    assert wav_loud.true_peak_dbtp <= -1.2 + 0.05

    stem = check_audio_stem(norm_wav, expected_duration_sec=duration_sec)
    assert stem["passed"] is True, f"Stem check failed: {stem['errors']}"

    # 3. Render 180 synthetic moving frames (1080x1920) and mux with normalized WAV.
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in range(n_frames):
        img = Image.new("RGB", (1080, 1920), (5, 7, 11))
        draw = ImageDraw.Draw(img)
        cx = 220 + int(640 * (0.5 + 0.45 * np.sin(0.08 * f)))
        cy = 480 + int(640 * (0.5 + 0.45 * np.cos(0.06 * f)))
        draw.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], fill=(255, 210, 125))
        draw.rectangle([120, 1400, 120 + (f * 4) % 720, 1425], fill=(76, 201, 240))
        img.save(frames_dir / f"frame_{f:04d}.png", format="PNG")

    encode_frames_dir_dithered(frames_dir, norm_wav, master_mp4, fps=fps, width=1080, height=1920)
    assert master_mp4.exists()

    # 4. Run full Gate C/D verification on finished MP4 (including post-AAC loudness).
    res = verify_film(
        mp4_path=master_mp4,
        expected_width=1080,
        expected_height=1920,
        expected_fps=fps,
        expected_frames=n_frames,
        mode="silent_sim",
        frames_dir=frames_dir,
        gate_frames_dir=gate_dir,
        num_extract=15,
    )
    assert res.passed is True, f"verify_film failed: {res.errors}"
    assert res.metrics["probe"]["moov_before_mdat"] is True
    assert res.metrics["probe"]["nb_frames"] == n_frames
    assert res.metrics["motion_scan"]["frozen_pairs"] == 0
    assert res.metrics["motion_scan"]["black_frames"] == 0
    assert -18.0 <= res.metrics["audio_loudness"]["integrated_lufs"] <= -14.0
    assert res.metrics["audio_loudness"]["true_peak_dbtp"] <= -1.0
    assert len(res.extracted_frames) == 15
