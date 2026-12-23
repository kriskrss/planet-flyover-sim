"""EBU R128 loudness measurement, -1.2 dBTP limiting, and audio stem checks."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# House mastering target: -16 LUFS integrated, -1.2 dBTP true-peak
# ceiling before the AAC mux, so post-AAC peaks stay under -1.0 dBTP.
TARGET_LUFS = -16.0
TRUE_PEAK_CEILING_DBTP = -1.2
DEFAULT_MUSIC_DUCK_DB = -14.0
DEFAULT_DUCK_ATTACK_MS = 35.0
DEFAULT_DUCK_RELEASE_MS = 220.0
DEFAULT_DUCK_HOLD_MS = 120.0


@dataclass(frozen=True)
class LoudnessMeasurement:
    """EBU R128 integrated loudness, loudness range, and true peak summary."""

    integrated_lufs: float
    lra_lu: float
    true_peak_dbtp: float


def measure_loudness(media_path: Path | str) -> LoudnessMeasurement:
    """Measure integrated LUFS, LRA, and true peak (dBTP) using FFmpeg ebur128."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg ebur128 failed ({proc.returncode}): {proc.stderr}")

    stderr = proc.stderr
    summary_idx = stderr.rfind("Integrated loudness:")
    tail = stderr[summary_idx:] if summary_idx != -1 else stderr

    i_match = re.search(r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", tail)
    lra_match = re.search(r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", tail)
    tp_match = re.search(r"True peak:\s*\n\s*Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", tail)

    if not (i_match and lra_match and tp_match):
        raise RuntimeError(f"Could not parse ebur128 summary from FFmpeg output:\n{tail}")

    return LoudnessMeasurement(
        integrated_lufs=float(i_match.group(1)),
        lra_lu=float(lra_match.group(1)),
        true_peak_dbtp=float(tp_match.group(1)),
    )


def normalize_audio(
    in_wav: Path | str,
    out_wav: Path | str,
    target_lufs: float = TARGET_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
    max_iters: int = 4,
) -> LoudnessMeasurement:
    """Normalize WAV to target LUFS with alimiter true-peak ceiling before AAC mux."""
    src = Path(in_wav)
    dst = Path(out_wav)
    if not src.exists():
        raise FileNotFoundError(f"Input WAV not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    limit_linear = max(0.0625, min(1.0, 10.0 ** (float(true_peak_ceiling_dbtp) / 20.0)))

    with tempfile.TemporaryDirectory() as tmp_dir:
        work_src = Path(tmp_dir) / "cur.wav"
        work_dst = Path(tmp_dir) / "next.wav"
        shutil.copy2(src, work_src)

        measured = measure_loudness(work_src)
        for _ in range(max_iters):
            gain_db = float(target_lufs) - measured.integrated_lufs
            # Apply gain and soft lookahead limiting with auto-level disabled.
            afilter = (
                f"volume={gain_db:+.3f}dB,"
                f"alimiter=level_in=1:level_out=1:limit={limit_linear:.6f}"
                f":attack=5:release=50:level=false"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(work_src),
                "-af",
                afilter,
                "-c:a",
                "pcm_s24le",
                "-ar",
                "48000",
                str(work_dst),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg normalize failed ({proc.returncode}): {proc.stderr}")

            measured = measure_loudness(work_dst)
            shutil.move(str(work_dst), str(work_src))
            if (
                abs(measured.integrated_lufs - float(target_lufs)) <= 0.35
                and measured.true_peak_dbtp <= float(true_peak_ceiling_dbtp) + 0.05
            ):
                break

        shutil.copy2(work_src, dst)

    return measure_loudness(dst)


def master_continuous_score(
    in_wav: Path | str,
    out_wav: Path | str,
    target_lufs: float = TARGET_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> LoudnessMeasurement:
    """Master one continuous score WAV to the house loudness target.

    A compilation carries a single score over its whole duration
    instead of per-episode stems, so the score is mastered once, as
    one piece, to -16 LUFS with the -1.2 dBTP pre-AAC ceiling. The
    measurement returned is of the mastered file, read back after
    the gain and limiter pass.
    """
    if not -30.0 <= float(target_lufs) <= -10.0:
        raise ValueError(f"target_lufs out of range: {target_lufs!r}")
    if not -6.0 <= float(true_peak_ceiling_dbtp) <= 0.0:
        raise ValueError(
            f"true_peak_ceiling_dbtp out of range: {true_peak_ceiling_dbtp!r}")
    if Path(in_wav).resolve() == Path(out_wav).resolve():
        raise ValueError("continuous score input and output must differ")
    return normalize_audio(
        in_wav,
        out_wav,
        target_lufs=float(target_lufs),
        true_peak_ceiling_dbtp=float(true_peak_ceiling_dbtp),
    )


def check_audio_stem(
    wav_path: Path | str,
    expected_duration_sec: float,
    duration_tol_sec: float = 0.04,
    max_silence_sec: float = 1.5,
    edge_click_threshold: float = 0.03,
) -> dict[str, Any]:
    """Validate WAV duration, finite samples, absence of silence gaps, and clean fades."""
    path = Path(wav_path)
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    duration_sec = float(len(audio)) / float(sr)
    errors: list[str] = []

    if not np.all(np.isfinite(audio)):
        errors.append("Audio contains non-finite (NaN or Inf) samples")

    if abs(duration_sec - float(expected_duration_sec)) > duration_tol_sec:
        errors.append(
            f"Audio duration {duration_sec:.4f} s differs from {expected_duration_sec:.4f} s"
        )

    # Measure longest interior silence gap (excluding 0.15 s fade boundaries).
    win = max(1, int(0.05 * sr))
    pad_edge = int(0.15 * sr)
    interior = audio[pad_edge : max(pad_edge, len(audio) - pad_edge)]
    max_silent_run_sec = 0.0
    if len(interior) >= win:
        n_win = len(interior) // win
        rms = np.sqrt(np.mean(interior[: n_win * win].reshape(n_win, win, -1) ** 2, axis=(1, 2)))
        silent = rms < 1e-4
        run = 0
        best_run = 0
        for flag in silent:
            run = run + 1 if flag else 0
            best_run = max(best_run, run)
        max_silent_run_sec = best_run * (win / float(sr))
        if max_silent_run_sec > max_silence_sec:
            errors.append(
                f"Interior silence gap {max_silent_run_sec:.2f} s exceeds {max_silence_sec:.2f} s"
            )

    edge_head = float(np.max(np.abs(audio[: min(8, len(audio))]))) if len(audio) else 0.0
    edge_tail = float(np.max(np.abs(audio[-min(8, len(audio)) :]))) if len(audio) else 0.0
    if edge_head > edge_click_threshold or edge_tail > edge_click_threshold:
        errors.append(
            f"Hard click at audio boundary (head={edge_head:.4f}, tail={edge_tail:.4f})"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "sample_rate": int(sr),
        "duration_sec": round(duration_sec, 4),
        "max_silent_run_sec": round(max_silent_run_sec, 4),
        "edge_head_peak": round(edge_head, 6),
        "edge_tail_peak": round(edge_tail, 6),
    }


def _decode_to_stereo_48k(media_path: Path | str, duration_sec: float | None = None) -> tuple[np.ndarray, int]:
    """Decode any WAV/MP3 audio file to 48 kHz stereo float64 array."""
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")
    sr = 48000
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_tmp = Path(tmp_dir) / "decoded.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-ac",
            "2",
            "-ar",
            str(sr),
            "-c:a",
            "pcm_f64le",
            str(wav_tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg decode failed for {src}: {proc.stderr}")
        audio, got_sr = sf.read(wav_tmp, dtype="float64", always_2d=True)
        if got_sr != sr:
            raise RuntimeError(f"Expected {sr} Hz after decode, got {got_sr}")

    if duration_sec is not None:
        target_len = int(round(float(duration_sec) * sr))
        if len(audio) < target_len:
            pad = np.zeros((target_len - len(audio), audio.shape[1]), dtype=np.float64)
            audio = np.vstack([audio, pad])
        elif len(audio) > target_len:
            audio = audio[:target_len]
    return audio, sr


def compute_speech_duck_envelope(
    narration: np.ndarray,
    sr: int,
    *,
    duck_db: float = DEFAULT_MUSIC_DUCK_DB,
    attack_ms: float = DEFAULT_DUCK_ATTACK_MS,
    release_ms: float = DEFAULT_DUCK_RELEASE_MS,
    hold_ms: float = DEFAULT_DUCK_HOLD_MS,
    speech_segments: list[dict[str, float]] | None = None,
    rms_threshold_dbfs: float = -42.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth per-sample linear gain envelope for -14 dB music ducking.

    Uses a deterministic NumPy gain envelope:
    - Speech mask comes from aligned speech_segments (when supplied) unioned
      with short-window narration RMS energy above rms_threshold_dbfs, extended
      by hold_ms to prevent pumping between words.
    - Gain transitions smoothly via exponential attack (attack_ms) and release
      (release_ms) filters between 0 dB (gap) and duck_db (speech).

    Returns (gain_linear, speech_mask_bool) of shape (N,).
    """
    if duck_db > 0.0:
        raise ValueError(f"duck_db must be <= 0.0, got {duck_db!r}")
    mono = np.mean(np.abs(narration), axis=1) if narration.ndim == 2 else np.abs(narration)
    n = len(mono)
    if n == 0:
        return np.ones(0, dtype=np.float64), np.zeros(0, dtype=bool)

    # Frame-level RMS activity (10 ms hop) for fast, exact speech detection.
    hop = max(1, int(round(0.010 * sr)))
    win = max(1, int(round(0.025 * sr)))
    n_frames = (n + hop - 1) // hop
    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(n_frames) * hop
    ends = np.minimum(n, starts + win)
    frame_rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / np.maximum(1, ends - starts)))
    thresh_lin = 10.0 ** (float(rms_threshold_dbfs) / 20.0)
    active_frames = frame_rms >= thresh_lin

    if speech_segments:
        seg_frames = np.zeros(n_frames, dtype=bool)
        for seg in speech_segments:
            s_f = max(0, int(np.floor(float(seg["start"]) * sr / hop)))
            e_f = min(n_frames, int(np.ceil(float(seg["end"]) * sr / hop)))
            if e_f > s_f:
                seg_frames[s_f:e_f] = True
        active_frames = active_frames | seg_frames

    # Apply hold extension so short consonant gaps stay smoothly ducked.
    hold_frames = max(0, int(round((float(hold_ms) / 1000.0) * sr / hop)))
    if hold_frames > 0 and np.any(active_frames):
        held = active_frames.copy()
        run = 0
        for idx in range(n_frames):
            if active_frames[idx]:
                run = hold_frames
                held[idx] = True
            elif run > 0:
                held[idx] = True
                run -= 1
        active_frames = held

    # Exponential attack / release smoothing in dB domain at hop rate, then
    # linearly interpolate to sample rate for click-free ducking.
    att_sec = max(1e-4, float(attack_ms) / 1000.0)
    rel_sec = max(1e-4, float(release_ms) / 1000.0)
    dt_hop = hop / float(sr)
    att_coeff = 1.0 - float(np.exp(-dt_hop / att_sec))
    rel_coeff = 1.0 - float(np.exp(-dt_hop / rel_sec))

    env_db = np.zeros(n_frames, dtype=np.float64)
    cur_db = float(duck_db) if active_frames[0] else 0.0
    for idx in range(n_frames):
        target_db = float(duck_db) if active_frames[idx] else 0.0
        coeff = att_coeff if target_db < cur_db else rel_coeff
        cur_db += coeff * (target_db - cur_db)
        env_db[idx] = cur_db

    sample_pos = np.arange(n, dtype=np.float64) / float(hop)
    frame_pos = np.arange(n_frames, dtype=np.float64)
    sample_db = np.interp(sample_pos, frame_pos, env_db)
    gain_lin = 10.0 ** (sample_db / 20.0)
    speech_mask = active_frames[np.minimum(n_frames - 1, np.arange(n) // hop)]
    return gain_lin, speech_mask


def duck_music_under_speech(
    music: np.ndarray,
    narration: np.ndarray,
    sr: int,
    *,
    duck_db: float = DEFAULT_MUSIC_DUCK_DB,
    attack_ms: float = DEFAULT_DUCK_ATTACK_MS,
    release_ms: float = DEFAULT_DUCK_RELEASE_MS,
    hold_ms: float = DEFAULT_DUCK_HOLD_MS,
    speech_segments: list[dict[str, float]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Duck stereo/mono music array by duck_db under narration speech.

    Returns (ducked_music, metrics_dict) including measured RMS levels in
    dBFS during speech vs non-speech gaps and the achieved ducking delta.
    """
    n = min(len(music), len(narration))
    music_c = np.asarray(music[:n], dtype=np.float64)
    narr_c = np.asarray(narration[:n], dtype=np.float64)
    gain, speech_mask = compute_speech_duck_envelope(
        narr_c,
        sr,
        duck_db=duck_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        hold_ms=hold_ms,
        speech_segments=speech_segments,
    )
    ducked = music_c * (gain[:, None] if music_c.ndim == 2 else gain)

    # Measure steady-state ducking inside core speech vs core gap regions
    # (trimming transition edges by attack/release so measurement reflects
    # settled ducking level rather than ramp midpoints).
    def _rms_dbfs(arr: np.ndarray, mask: np.ndarray) -> float | None:
        if not np.any(mask):
            return None
        sub = arr[mask]
        rms = float(np.sqrt(np.mean(sub ** 2)))
        if rms <= 1e-12:
            return -120.0
        return float(20.0 * np.log10(rms))

    # Measure gain-only delta on the actual gain envelope AND actual stem RMS
    # during speech vs gap windows.
    gap_mask = ~speech_mask
    # Steady-state core masks: exclude samples within release_ms of a transition
    pad = max(1, int(round((max(attack_ms, release_ms) / 1000.0) * sr)))
    speech_core = speech_mask.copy()
    gap_core = gap_mask.copy()
    transitions = np.where(speech_mask[1:] != speech_mask[:-1])[0]
    for t_idx in transitions:
        lo = max(0, t_idx - pad)
        hi = min(n, t_idx + pad + 1)
        speech_core[lo:hi] = False
        gap_core[lo:hi] = False
    if not np.any(speech_core):
        speech_core = speech_mask
    if not np.any(gap_core):
        gap_core = gap_mask

    unducked_speech_db = _rms_dbfs(music_c, speech_core)
    ducked_speech_db = _rms_dbfs(ducked, speech_core)
    ducked_gap_db = _rms_dbfs(ducked, gap_core)

    envelope_speech_db = (
        float(20.0 * np.log10(max(1e-12, float(np.mean(gain[speech_core])))))
        if np.any(speech_core)
        else None
    )
    envelope_gap_db = (
        float(20.0 * np.log10(max(1e-12, float(np.mean(gain[gap_core])))))
        if np.any(gap_core)
        else None
    )
    # Stem reduction under speech (ducked vs unducked during speech) and
    # speech-vs-gap delta on the ducked music stem.
    stem_attenuation_db = (
        round(ducked_speech_db - unducked_speech_db, 3)
        if ducked_speech_db is not None and unducked_speech_db is not None
        else None
    )
    speech_vs_gap_db = (
        round(ducked_speech_db - ducked_gap_db, 3)
        if ducked_speech_db is not None and ducked_gap_db is not None
        else None
    )
    metrics = {
        "method": "numpy_gain_envelope",
        "target_duck_db": float(duck_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "hold_ms": float(hold_ms),
        "speech_frac": round(float(np.mean(speech_mask)), 4) if n else 0.0,
        "music_speech_rms_dbfs": round(ducked_speech_db, 3) if ducked_speech_db is not None else None,
        "music_gap_rms_dbfs": round(ducked_gap_db, 3) if ducked_gap_db is not None else None,
        "music_unducked_speech_rms_dbfs": round(unducked_speech_db, 3) if unducked_speech_db is not None else None,
        "measured_duck_speech_vs_gap_db": speech_vs_gap_db,
        "measured_attenuation_under_speech_db": stem_attenuation_db,
        "envelope_speech_db": round(envelope_speech_db, 3) if envelope_speech_db is not None else None,
        "envelope_gap_db": round(envelope_gap_db, 3) if envelope_gap_db is not None else None,
    }
    return ducked, metrics


def _apply_edge_fades(audio: np.ndarray, sr: int, fade_sec: float = 0.025) -> np.ndarray:
    """Apply short cosine head/tail fades so audio boundaries are click-free."""
    out = audio.copy()
    n_fade = min(len(out) // 2, max(1, int(round(fade_sec * sr))))
    if n_fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade)))
        if out.ndim == 2:
            out[:n_fade] *= ramp[:, None]
            out[-n_fade:] *= ramp[::-1, None]
        else:
            out[:n_fade] *= ramp
            out[-n_fade:] *= ramp[::-1]
    return out


def mix_narrated_audio(
    narration_path: Path | str,
    music_path: Path | str,
    out_wav: Path | str,
    *,
    duration_sec: float,
    duck_db: float = DEFAULT_MUSIC_DUCK_DB,
    attack_ms: float = DEFAULT_DUCK_ATTACK_MS,
    release_ms: float = DEFAULT_DUCK_RELEASE_MS,
    hold_ms: float = DEFAULT_DUCK_HOLD_MS,
    speech_segments: list[dict[str, float]] | None = None,
    narration_target_lufs: float = -16.5,
    music_bed_lufs: float = -18.5,
    target_lufs: float = TARGET_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> dict[str, Any]:
    """Mix narration + -14 dB ducked music bed and master to -16 LUFS / <= -1.2 dBTP.

    Steps:
    1. Decode narration and music to 48 kHz stereo of exact duration_sec.
    2. Normalize narration stem to narration_target_lufs and music bed to
       music_bed_lufs (so unducked music sits warm in gaps and drops -14 dB
       under speech, ~16 dB below narration during speech).
    3. Apply smooth NumPy gain-envelope ducking (attack_ms / release_ms /
       hold_ms) to the music bed.
    4. Sum narration + ducked music, apply 25 ms edge fades, and master with
       normalize_audio() to target_lufs (-16.0 LUFS) and <= -1.2 dBTP.
    5. Verify final loudness with measure_loudness() and return full report.
    """
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = float(duration_sec)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        narr_raw, sr = _decode_to_stereo_48k(narration_path, duration_sec=dur)
        music_raw, _ = _decode_to_stereo_48k(music_path, duration_sec=dur)

        narr_in = tmp / "narr_in.wav"
        narr_norm_path = tmp / "narr_norm.wav"
        music_in = tmp / "music_in.wav"
        music_norm_path = tmp / "music_norm.wav"
        sf.write(narr_in, narr_raw, sr, subtype="PCM_24")
        sf.write(music_in, music_raw, sr, subtype="PCM_24")

        narr_meas = normalize_audio(
            narr_in,
            narr_norm_path,
            target_lufs=narration_target_lufs,
            true_peak_ceiling_dbtp=-1.5,
        )
        music_meas = normalize_audio(
            music_in,
            music_norm_path,
            target_lufs=music_bed_lufs,
            true_peak_ceiling_dbtp=-2.0,
        )

        narr_norm, _ = sf.read(narr_norm_path, dtype="float64", always_2d=True)
        music_norm, _ = sf.read(music_norm_path, dtype="float64", always_2d=True)
        n = min(len(narr_norm), len(music_norm))
        narr_norm = narr_norm[:n]
        music_norm = music_norm[:n]

        ducked_music, duck_metrics = duck_music_under_speech(
            music_norm,
            narr_norm,
            sr,
            duck_db=duck_db,
            attack_ms=attack_ms,
            release_ms=release_ms,
            hold_ms=hold_ms,
            speech_segments=speech_segments,
        )

        mixed = _apply_edge_fades(narr_norm + ducked_music, sr, fade_sec=0.025)
        pre_master = tmp / "mix_pre_master.wav"
        sf.write(pre_master, mixed, sr, subtype="PCM_24")

        final_meas = normalize_audio(
            pre_master,
            dst,
            target_lufs=target_lufs,
            true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
        )

    stem_check = check_audio_stem(dst, expected_duration_sec=dur)
    return {
        "out_wav": str(dst),
        "duration_sec": dur,
        "narration_stem": asdict(narr_meas),
        "music_bed_pre_duck": asdict(music_meas),
        "ducking": duck_metrics,
        "final_loudness": asdict(final_meas),
        "stem_check": stem_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize WAV loudness and true peak via FFmpeg.")
    parser.add_argument("input_wav", type=Path, help="Input WAV path")
    parser.add_argument("output_wav", type=Path, help="Normalized output WAV path")
    parser.add_argument("--target-lufs", type=float, default=TARGET_LUFS, help="Target integrated LUFS")
    parser.add_argument("--true-peak", type=float, default=TRUE_PEAK_CEILING_DBTP, help="Pre-AAC true peak ceiling (dBTP)")
    args = parser.parse_args()

    result = normalize_audio(
        args.input_wav,
        args.output_wav,
        target_lufs=args.target_lufs,
        true_peak_ceiling_dbtp=args.true_peak,
    )
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
