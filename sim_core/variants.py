"""One-bake multi-duration variant compiler logic for Rig v3 Phase 2.

D4 default: 45s is the house default, 54 to 60s for cosmic zooms and
ladders, and a 30s cut is emitted alongside during the length experiment.
Cards are authored once in normalized beat space u in [0, 1]. One physics
bake then compiles to 30s, 45s, and 60s packages with retimed cards,
edit cues, and telemetry. The 30s cut reuses the 60s 3D plates by exact
2 to 1 even-frame striding, so it costs no extra Blender render.
"""

from __future__ import annotations

import copy


def retime_cards(cards, duration_sec, min_hold_sec=2.0, min_gap_sec=1.5):
    """Convert card u windows to seconds for one cut duration.

    Each input card is a dict with u_start and u_end in [0, 1]. The
    returned cards are copies with t_start, t_end, and hold_sec added.
    Ideal times are u * duration_sec. When an ideal hold is shorter than
    min_hold_sec, the hold extends into the following gap first. When an
    ideal gap is shorter than min_gap_sec, the next card shifts later and
    its hold shrinks before any later card moves. Raises ValueError when
    the minimum holds and gaps cannot fit inside the duration.
    """
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    if min_hold_sec <= 0 or min_gap_sec < 0:
        raise ValueError("min_hold_sec must be positive, min_gap_sec nonnegative")
    cards = list(cards)
    n = len(cards)
    if n == 0:
        return []
    needed = n * min_hold_sec + (n - 1) * min_gap_sec
    if needed > duration_sec + 1e-9:
        raise ValueError(
            f"{n} cards need {needed:.2f}s at minimum hold and gap, "
            f"duration is {duration_sec:.2f}s"
        )
    prev_u_end = 0.0
    for card in cards:
        u_start = float(card["u_start"])
        u_end = float(card["u_end"])
        if not (0.0 <= u_start < u_end <= 1.0):
            raise ValueError(f"card u window [{u_start}, {u_end}] outside [0, 1] order")
        if u_start < prev_u_end - 1e-9:
            raise ValueError("cards must be ordered and non-overlapping in u space")
        prev_u_end = u_end

    timed = []
    earliest_start = 0.0
    for i, card in enumerate(cards):
        remaining = n - i - 1
        # Latest this card may end while later cards still fit at minimums.
        latest_end = duration_sec - remaining * (min_hold_sec + min_gap_sec)
        ideal_start = float(card["u_start"]) * duration_sec
        ideal_end = float(card["u_end"]) * duration_sec
        start = min(max(ideal_start, earliest_start), latest_end - min_hold_sec)
        end = min(max(ideal_end, start + min_hold_sec), latest_end)
        out = copy.deepcopy(card)
        out["t_start"] = round(start, 6)
        out["t_end"] = round(end, 6)
        out["hold_sec"] = round(end - start, 6)
        timed.append(out)
        earliest_start = end + min_gap_sec
    return timed


def _card_word_count(card):
    words = 0
    for key in ("headline", "header", "takeaway", "text"):
        value = card.get(key)
        if isinstance(value, str):
            words += len(value.split())
        elif isinstance(value, (list, tuple)):
            words += sum(len(str(part).split()) for part in value)
    for row in card.get("rows", []) or []:
        if isinstance(row, dict):
            for key in ("label", "value"):
                if isinstance(row.get(key), str):
                    words += len(row[key].split())
    return words


def variant_package(spec_dict, duration_sec):
    """Build one variant package dict from a spec dict and a duration.

    Reads cards from hud.cards (or top-level cards), packaging, hook, and
    loop fields when present. Returns duration, timed cards, edit cue
    times in seconds, and telemetry fields for the experiment ledger.
    The input spec is not mutated.
    """
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    spec = copy.deepcopy(spec_dict)
    hud = spec.get("hud", {}) or {}
    cards = hud.get("cards") or spec.get("cards") or []
    min_gap = float(hud.get("min_card_gap_sec", 1.5))
    min_hold = float(hud.get("min_card_hold_sec", 2.0))
    timed = retime_cards(cards, duration_sec, min_hold, min_gap)

    peak_u = spec.get("peak_swell_u", hud.get("peak_swell_u"))
    if peak_u is not None:
        t_peak = float(peak_u) * duration_sec
    elif timed:
        t_peak = timed[-1]["t_start"]
    else:
        t_peak = 0.82 * duration_sec

    packaging = spec.get("packaging", {}) or {}
    hook = spec.get("hook_opening", {}) or {}
    loop = spec.get("loop", {}) or {}
    slug = spec.get("slug", "unknown")
    dur_label = f"{duration_sec:g}s"
    title = packaging.get("title", spec.get("title", ""))

    return {
        "slug": slug,
        "duration_sec": float(duration_sec),
        "variant_id": f"{slug}-{dur_label}",
        "cards_timed": timed,
        "edit_cues": {
            "t_hook_frame0": 0.0,
            "cards": [
                {"id": c.get("id", f"card{i + 1}"), "t_start": c["t_start"], "t_end": c["t_end"]}
                for i, c in enumerate(timed)
            ],
            "t_peak_swell": round(t_peak, 6),
            "t_loop_seam": float(duration_sec),
        },
        "telemetry": {
            "slug": slug,
            "variant_id": f"{slug}-{dur_label}",
            "duration_sec": float(duration_sec),
            "hook_mode": hook.get("mode", "payoff_frame_zero"),
            "card_word_counts": [_card_word_count(c) for c in timed],
            "title": title,
            "title_chars": len(title),
            "topic_class": packaging.get("topic_class", spec.get("topic_class")),
            "series_id": spec.get("series_id"),
            "is_news_peg": bool(packaging.get("is_news_peg", spec.get("is_news_peg", False))),
            "peg_lag_hours": packaging.get("peg_lag_hours", spec.get("peg_lag_hours")),
            "loop_seamless": bool(loop.get("seamless", False)),
        },
    }


def stride_indices(n_frames_long, ratio=2):
    """Even-frame indices that stride a long render down to a short cut.

    stride_indices(1800, 2) gives the 900 frame indices of a 30s cut
    taken from a 60s render at 30 fps, with zero pulldown judder.
    """
    if n_frames_long <= 0:
        raise ValueError("n_frames_long must be positive")
    if ratio < 1 or int(ratio) != ratio:
        raise ValueError("ratio must be a positive integer")
    return list(range(0, int(n_frames_long), int(ratio)))


def plan_variant_renders(durations, fps=30):
    """Plan native renders and stride reuse for a set of cut durations.

    A duration that is exactly half of another requested duration strides
    from the longer render (60s to 30s, stride_2x). Every other duration
    renders natively, so 45s renders natively beside a 60s master.
    Returns a dict with one entry per duration plus frame totals.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    durs = sorted({float(d) for d in durations})
    if not durs or any(d <= 0 for d in durs):
        raise ValueError("durations must be positive")
    entries = []
    native_frames = 0
    output_frames = 0
    for dur in durs:
        frames = int(round(dur * fps))
        output_frames += frames
        source = dur * 2.0
        if source in durs:
            entries.append(
                {
                    "duration_sec": dur,
                    "frames": frames,
                    "method": "stride_2x",
                    "stride_from_sec": source,
                    "native_render_frames": 0,
                }
            )
        else:
            native_frames += frames
            entries.append(
                {
                    "duration_sec": dur,
                    "frames": frames,
                    "method": "native",
                    "stride_from_sec": None,
                    "native_render_frames": frames,
                }
            )
    longest_frames = int(round(max(durs) * fps))
    return {
        "fps": fps,
        "durations": entries,
        "native_durations": [e["duration_sec"] for e in entries if e["method"] == "native"],
        "strided_durations": [e["duration_sec"] for e in entries if e["method"] == "stride_2x"],
        "total_native_frames": native_frames,
        "total_output_frames": output_frames,
        "cost_ratio_vs_longest": round(native_frames / longest_frames, 6),
    }
