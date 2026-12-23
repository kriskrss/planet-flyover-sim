"""Narration beat aligner using mlx-whisper word timestamps (Rig v8 W1.3).

Takes a narration audio file (.wav or .mp3) plus authored beat markers
([HOOK_END], [REVEAL], [SCALE_COMPARE], [EITHER_OR], or explicit
marker -> anchor-phrase mappings), transcribes with mlx-whisper
(model mlx-community/whisper-small.en-mlx, word_timestamps=True), and
writes out/narration_beats.json mapping each marker to its spoken-word
timestamp.

mlx_whisper is imported lazily so the rest of the rig and unit test
suite run cleanly on hosts without Apple Silicon / mlx-whisper. When
transcription is invoked without mlx-whisper installed, it fails loud
with the exact install command and never falls back to another engine
or hand-timed beats.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mlx-community/whisper-small.en-mlx"
SCHEMA = "narration_beats/v1"
DEFAULT_MIN_REVEAL_U = 0.55

_MARKER_RE = re.compile(r"\[([A-Z][A-Z0-9_]*)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

# Markers that naturally mark the end of the preceding spoken phrase
# rather than the onset of the following phrase.
_END_MARKERS = frozenset({"HOOK_END", "OUTRO_END", "BEAT_END"})


def _import_mlx_whisper():
    """Lazily import mlx_whisper, failing loud with install guidance."""
    try:
        import mlx_whisper  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "mlx-whisper is required for narration beat alignment. "
            "Install it into the rig venv with: "
            "uv pip install --python .venv/bin/python mlx-whisper"
        ) from exc
    return mlx_whisper


def normalize_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens for deterministic transcript matching."""
    return _TOKEN_RE.findall((text or "").lower())


def strip_markers(script_text: str) -> str:
    """Return clean spoken narration text with [MARKER] tags removed."""
    cleaned = _MARKER_RE.sub(" ", script_text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_marked_script(
    script_text: str,
    anchor_words: int = 3,
) -> list[dict[str, str]]:
    """Extract ordered marker specs from inline [MARKER] script text.

    Each returned item has:
      - marker: e.g. "HOOK_END", "REVEAL", "SCALE_COMPARE", "EITHER_OR"
      - anchor_phrase: spoken words adjacent to the marker
      - align: "end" for *_END markers (trailing words before marker),
               "start" for onset markers (leading words after marker)
    """
    text = str(script_text or "")
    matches = list(_MARKER_RE.finditer(text))
    if not matches:
        return []

    specs: list[dict[str, str]] = []
    n_words = max(1, int(anchor_words))
    for match in matches:
        marker = match.group(1).strip().upper()
        before = strip_markers(text[: match.start()])
        after = strip_markers(text[match.end() :])
        is_end = marker in _END_MARKERS or marker.endswith("_END")
        if is_end:
            tokens = normalize_tokens(before)
            if not tokens:
                raise ValueError(
                    f"Marker [{marker}] has no preceding spoken words to anchor to"
                )
            phrase = " ".join(tokens[-n_words:])
            align = "end"
        else:
            tokens = normalize_tokens(after)
            if not tokens:
                tokens = normalize_tokens(before)
                if not tokens:
                    raise ValueError(
                        f"Marker [{marker}] has no surrounding spoken words to anchor to"
                    )
                phrase = " ".join(tokens[-n_words:])
                align = "end"
            else:
                phrase = " ".join(tokens[:n_words])
                align = "start"
        specs.append({
            "marker": marker,
            "anchor_phrase": phrase,
            "align": align,
        })
    return specs


def normalize_marker_specs(
    markers: str | dict[str, Any] | list[dict[str, Any]],
    anchor_words: int = 3,
) -> list[dict[str, str]]:
    """Normalize inline script, dict mapping, or list of marker dicts."""
    if isinstance(markers, str):
        return parse_marked_script(markers, anchor_words=anchor_words)
    if isinstance(markers, dict):
        out: list[dict[str, str]] = []
        for raw_key, raw_val in markers.items():
            marker = str(raw_key).strip().strip("[]").upper()
            if isinstance(raw_val, dict):
                phrase = str(raw_val.get("anchor_phrase") or raw_val.get("phrase") or "").strip()
                align = str(
                    raw_val.get("align")
                    or ("end" if marker in _END_MARKERS or marker.endswith("_END") else "start")
                ).strip().lower()
            else:
                phrase = str(raw_val or "").strip()
                align = "end" if marker in _END_MARKERS or marker.endswith("_END") else "start"
            if not phrase:
                raise ValueError(f"Marker {marker!r} has an empty anchor_phrase")
            out.append({"marker": marker, "anchor_phrase": phrase, "align": align})
        return out
    if isinstance(markers, list):
        out = []
        for item in markers:
            if not isinstance(item, dict):
                raise ValueError(f"Marker entry must be a dict, got {type(item).__name__}")
            marker = str(item.get("marker") or "").strip().strip("[]").upper()
            phrase = str(item.get("anchor_phrase") or item.get("phrase") or "").strip()
            align = str(
                item.get("align")
                or ("end" if marker in _END_MARKERS or marker.endswith("_END") else "start")
            ).strip().lower()
            if not marker or not phrase:
                raise ValueError(f"Marker entry needs non-empty marker and anchor_phrase: {item!r}")
            out.append({"marker": marker, "anchor_phrase": phrase, "align": align})
        return out
    raise TypeError(f"Unsupported markers input type: {type(markers).__name__}")


def extract_words_from_transcript(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten mlx-whisper transcript segments into word timestamp dicts."""
    words: list[dict[str, Any]] = []
    if isinstance(transcript.get("words"), list) and transcript["words"]:
        raw_words = transcript["words"]
    else:
        raw_words = []
        for seg in transcript.get("segments") or []:
            if isinstance(seg, dict):
                raw_words.extend(seg.get("words") or [])

    for entry in raw_words:
        if not isinstance(entry, dict):
            continue
        raw_text = str(entry.get("word", entry.get("text", ""))).strip()
        if not raw_text:
            continue
        start = float(entry["start"])
        end = float(entry["end"])
        if end < start:
            end = start
        tokens = normalize_tokens(raw_text)
        if not tokens:
            continue
        # If whisper returns a compound token like "244" or "five-petal",
        # split into normalized sub-tokens spanning the same interval so
        # phrase matching stays deterministic.
        if len(tokens) == 1:
            words.append({
                "word": raw_text,
                "norm": tokens[0],
                "start": round(start, 4),
                "end": round(end, 4),
            })
        else:
            span = (end - start) / len(tokens)
            for idx, tok in enumerate(tokens):
                words.append({
                    "word": raw_text if idx == 0 else tok,
                    "norm": tok,
                    "start": round(start + idx * span, 4),
                    "end": round(start + (idx + 1) * span, 4),
                })
    return words


def _merge_speech_segments(
    words: list[dict[str, Any]],
    bridge_gap_sec: float = 0.30,
) -> list[dict[str, float]]:
    """Merge consecutive spoken words into speech intervals."""
    if not words:
        return []
    segments: list[dict[str, float]] = [
        {"start": float(words[0]["start"]), "end": float(words[0]["end"])}
    ]
    for w in words[1:]:
        s, e = float(w["start"]), float(w["end"])
        if s <= segments[-1]["end"] + bridge_gap_sec:
            segments[-1]["end"] = max(segments[-1]["end"], e)
        else:
            segments.append({"start": s, "end": e})
    return [
        {"start": round(seg["start"], 4), "end": round(seg["end"], 4)}
        for seg in segments
    ]


def _find_subsequence(
    haystack: list[str],
    needle: list[str],
    start_idx: int = 0,
) -> int | None:
    """Return start index of exact normalized token subsequence, or None."""
    n = len(needle)
    if n == 0 or n > len(haystack):
        return None
    for idx in range(max(0, start_idx), len(haystack) - n + 1):
        if haystack[idx : idx + n] == needle:
            return idx
    if start_idx > 0:
        for idx in range(0, min(start_idx, len(haystack) - n + 1)):
            if haystack[idx : idx + n] == needle:
                return idx
    return None


def align_markers_to_words(
    words: list[dict[str, Any]],
    markers: str | dict[str, Any] | list[dict[str, Any]],
    duration_sec: float,
    min_reveal_u: float | None = None,
    anchor_words: int = 3,
) -> list[dict[str, Any]]:
    """Map authored markers to spoken-word timestamps. Fails loud if missing.

    If min_reveal_u is provided (e.g. 0.55 for unresolved_question), fails
    loud when a REVEAL marker lands before min_reveal_u.
    """
    duration = float(duration_sec)
    if duration <= 0.0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec!r}")
    if not words:
        raise ValueError("Transcript contains zero words; cannot align narration beats")

    marker_specs = normalize_marker_specs(markers, anchor_words=anchor_words)
    norms = [
        str(w.get("norm") or (normalize_tokens(str(w.get("word", ""))) or [""])[0])
        for w in words
    ]

    beats: list[dict[str, Any]] = []
    cursor = 0
    for spec in marker_specs:
        marker = spec["marker"]
        phrase = spec["anchor_phrase"]
        align = spec["align"]
        needle = normalize_tokens(phrase)
        if not needle:
            raise ValueError(f"Marker [{marker}] anchor phrase {phrase!r} has no tokens")

        found = _find_subsequence(norms, needle, start_idx=cursor)
        if found is None:
            preview = " ".join(norms[:40])
            raise ValueError(
                f"Narration marker [{marker}] anchor phrase {phrase!r} "
                f"(tokens {needle}) not found in transcript: {preview!r}"
            )

        if align == "end":
            word_idx = found + len(needle) - 1
            t_sec = float(words[word_idx]["end"])
        else:
            word_idx = found
            t_sec = float(words[word_idx]["start"])

        u = max(0.0, min(1.0, t_sec / duration))
        if (
            min_reveal_u is not None
            and marker == "REVEAL"
            and u < float(min_reveal_u) - 1e-6
        ):
            raise ValueError(
                f"Narration marker [REVEAL] landed at u={u:.4f} "
                f"(t={t_sec:.3f}s / {duration:.2f}s), earlier than "
                f"required reveal_u={float(min_reveal_u):.2f}"
            )

        beats.append({
            "marker": marker,
            "anchor_phrase": phrase,
            "align": align,
            "word_index": int(word_idx),
            "t_sec": round(t_sec, 4),
            "u": round(u, 5),
        })
        cursor = found + len(needle)

    return beats


def transcribe_with_mlx_whisper(
    audio_path: Path | str,
    model: str = DEFAULT_MODEL,
) -> tuple[dict[str, Any], float]:
    """Run mlx_whisper.transcribe with word timestamps. Never falls back."""
    src = Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"Narration audio not found: {src}")
    mlx_whisper = _import_mlx_whisper()
    t0 = time.perf_counter()
    result = mlx_whisper.transcribe(
        str(src),
        path_or_hf_repo=model,
        word_timestamps=True,
    )
    elapsed = time.perf_counter() - t0
    if not isinstance(result, dict):
        raise RuntimeError(
            f"mlx_whisper.transcribe returned unexpected type {type(result).__name__}"
        )
    return result, elapsed


def _probe_audio_duration(audio_path: Path) -> float:
    """Measure audio duration via soundfile or ffprobe."""
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    import subprocess

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return float(proc.stdout.strip())
    raise RuntimeError(f"Could not determine audio duration for {audio_path}")


def build_beats_payload(
    transcript: dict[str, Any],
    markers: str | dict[str, Any] | list[dict[str, Any]],
    duration_sec: float,
    *,
    audio_path: Path | str = "",
    model: str = DEFAULT_MODEL,
    inference_sec: float | None = None,
    min_reveal_u: float | None = None,
    anchor_words: int = 3,
) -> dict[str, Any]:
    """Build narration_beats.json payload from a transcript dict and markers."""
    words = extract_words_from_transcript(transcript)
    beats = align_markers_to_words(
        words,
        markers,
        duration_sec=duration_sec,
        min_reveal_u=min_reveal_u,
        anchor_words=anchor_words,
    )
    speech_segments = _merge_speech_segments(words)
    speech_span = (
        max(0.001, words[-1]["end"] - words[0]["start"]) if words else float(duration_sec)
    )
    wpm = (len(words) / speech_span) * 60.0 if words else 0.0
    public_words = [
        {"word": w["word"], "start": w["start"], "end": w["end"]} for w in words
    ]
    return {
        "schema": SCHEMA,
        "engine": "mlx-whisper",
        "model": model,
        "audio_path": str(audio_path),
        "duration_sec": round(float(duration_sec), 4),
        "word_count": len(public_words),
        "wpm": round(wpm, 2),
        "inference_sec": round(float(inference_sec), 4) if inference_sec is not None else None,
        "text": str(transcript.get("text") or " ".join(w["word"] for w in public_words)).strip(),
        "words": public_words,
        "beats": beats,
        "speech_segments": speech_segments,
    }


def align_narration(
    audio_path: Path | str,
    markers: str | dict[str, Any] | list[dict[str, Any]],
    out_json: Path | str | None = None,
    *,
    duration_sec: float | None = None,
    model: str = DEFAULT_MODEL,
    min_reveal_u: float | None = None,
    anchor_words: int = 3,
) -> dict[str, Any]:
    """Transcribe narration audio with mlx-whisper and align beat markers."""
    src = Path(audio_path)
    transcript, elapsed = transcribe_with_mlx_whisper(src, model=model)
    dur = float(duration_sec) if duration_sec is not None else _probe_audio_duration(src)
    payload = build_beats_payload(
        transcript,
        markers,
        duration_sec=dur,
        audio_path=src,
        model=model,
        inference_sec=elapsed,
        min_reveal_u=min_reveal_u,
        anchor_words=anchor_words,
    )
    if out_json is not None:
        dst = Path(out_json)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_narration_beats(path: Path | str) -> dict[str, Any]:
    """Load and lightly validate an out/narration_beats.json file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"narration_beats.json not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{p}: expected schema {SCHEMA!r}, got {data.get('schema')!r}")
    return data


def beat_lookup(beats_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map UPPERCASE marker name -> beat entry dict."""
    out: dict[str, dict[str, Any]] = {}
    for entry in beats_payload.get("beats") or []:
        if isinstance(entry, dict) and entry.get("marker"):
            out[str(entry["marker"]).upper()] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Align authored narration beat markers using mlx-whisper."
    )
    parser.add_argument("--audio", type=Path, required=True, help="Narration .wav or .mp3")
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Text file with inline [MARKER] tags",
    )
    parser.add_argument(
        "--markers-json",
        type=Path,
        default=None,
        help="JSON file mapping marker -> anchor phrase (or list of marker dicts)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for narration_beats.json",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Film duration in seconds (default: narration audio duration)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"mlx-whisper model repo (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--min-reveal-u",
        type=float,
        default=None,
        help="Fail loud if [REVEAL] lands before this normalized time u (e.g. 0.55)",
    )
    args = parser.parse_args(argv)

    if args.script is not None:
        markers: Any = args.script.read_text(encoding="utf-8")
    elif args.markers_json is not None:
        markers = json.loads(args.markers_json.read_text(encoding="utf-8"))
    else:
        parser.error("Provide either --script or --markers-json")

    payload = align_narration(
        args.audio,
        markers,
        out_json=args.out,
        duration_sec=args.duration,
        model=args.model,
        min_reveal_u=args.min_reveal_u,
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "model": payload["model"],
                "word_count": payload["word_count"],
                "wpm": payload["wpm"],
                "inference_sec": payload["inference_sec"],
                "beats": payload["beats"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
