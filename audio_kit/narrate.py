"""Build step for spoken narration: align beats, then mix voice over score.

``make bake`` runs ``--align-only`` so the preview HUD already follows the
spoken words; ``make score`` runs the full step, which replaces score.wav
with the ducked narration mix. Films without a narration track are a no-op.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from audio_kit.loudness import mix_narrated_audio
from audio_kit.narration_align import align_narration, load_narration_beats
from sim_core.spec_schema import FilmSpec, load_spec


def _resolve(spec_path: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else spec_path.parent / p


def ensure_beats(spec: FilmSpec, spec_path: Path, out_dir: Path,
                 audio: Path) -> dict | None:
    """Aligned beats for this narration, or None when none are authored."""
    out_json = out_dir / "narration_beats.json"
    if spec.narration.markers or re.search(r"\[[A-Z_]+\]", spec.narration.script):
        hook = spec.hook_opening
        return align_narration(
            audio, spec.narration.markers or spec.narration.script, out_json,
            duration_sec=float(spec.duration_sec),
            min_reveal_u=(hook.reveal_u
                          if hook.mode == "unresolved_question" else None))
    if spec.narration.beats_path:
        return load_narration_beats(_resolve(spec_path, spec.narration.beats_path))
    return None


def build(spec_path: Path, out_dir: Path, align_only: bool = False) -> dict | None:
    spec = load_spec(spec_path)
    if spec.narration is None or not spec.narration.audio_path:
        trial = getattr(spec, "format_trial", None)
        if spec.hud.format == "minimal_narrated_v1" and not getattr(trial, "text_only", False):
            raise ValueError(
                f"{spec_path}: hud.format minimal_narrated_v1 needs "
                "narration.audio_path; the film would ship without a voice")
        return None
    audio = _resolve(spec_path, spec.narration.audio_path)
    if not audio.is_file():
        raise FileNotFoundError(f"narration audio not found: {audio}")
    out_dir.mkdir(parents=True, exist_ok=True)
    beats = ensure_beats(spec, spec_path, out_dir, audio)
    if align_only:
        return beats
    report = mix_narrated_audio(
        audio, out_dir / "score_raw.wav", out_dir / "score.wav",
        duration_sec=float(spec.duration_sec),
        duck_db=float(spec.narration.music_duck_db),
        speech_segments=(beats or {}).get("speech_segments") or None)
    (out_dir / "loudness_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--align-only", action="store_true")
    args = ap.parse_args(argv)
    result = build(args.spec, args.out_dir, args.align_only)
    print("no narration track" if result is None
          else f"narration {'aligned' if args.align_only else 'mixed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
