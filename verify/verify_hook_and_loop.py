"""Gate B3: hook and loop continuity verifier for Rig v3 Phase 2.

Enforces hook-first discipline mechanically. Frame 0 must already show
the hero, pre-rolled trails, Card 1 at full alpha, and a live counter when one is declared.
The first second must move. A seamless loop must close in camera
position, camera orientation, and post-encode pixel difference.

CLI: python -m verify.verify_hook_and_loop report.json
Report JSON shape:
{
  "duration_sec": 45.0,
  "frame0": {"hero_px": 120, "group_span_frac": 0.4, "trails": true,
             "trail_span_frac": 0.3, "card1_alpha": 1.0,
             "counter_text": "+00:00:01.3",
             "first_second_motion_px_per_sec": 40.0},
  "cards": [{"id": "c1_hook", "u_start": 0.0, "u_end": 0.16}],
  "loop": {"seamless": true, "cam_pos": [[0, 0, 10], [0, 0, 10]],
           "cam_quat": [[0, 0, 0, 1], [0, 0, 0, 1]],
           "frame_diff": {"seam_diff": 1.0, "median_interframe_diff": 1.0}}
}
Exit code 0 on pass, 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERO_MIN_PX = 18.0
GROUP_SPAN_MIN_FRAC = 0.22
TRAIL_SPAN_MIN_FRAC = 0.15
MOTION_MIN_PX_PER_SEC = 12.0
LOOP_POS_TOL = 1e-3
LOOP_QUAT_TOL_DEG = 0.1
LOOP_SEAM_DIFF_RATIO = 2.5


def check_hook(frame0, cards=None, duration=None, *,
               hook_opening=None, has_cards=None):
    """Return a list of hook errors. Empty list means the hook passes.

    frame0 keys: hero_px, group_span_frac, trails, trail_span_frac,
    card1_alpha, counter_text, first_second_motion_px_per_sec.
    Hero presence passes on hero_px >= 18 or group_span_frac >= 0.22.
    Trail span is only checked when trails is true. When has_cards is
    True (default when omitted, preserving legacy/card fail-closed
    behaviour), card1_alpha must be 1.0 and the first card must start at
    0. When has_cards is False (card-free minimal_narrated_v1 reels),
    card1_alpha is waived in favour of real hook checks (frame-0
    question present and answer withheld until reveal_u >= 0.55 for
    unresolved_question mode, or frame0_hook_alpha == 1.0).
    """
    errors = []
    frame0 = frame0 or {}
    if duration is not None and duration <= 0:
        errors.append(f"duration must be positive, got {duration}")

    hero_px = frame0.get("hero_px")
    group_span = frame0.get("group_span_frac")
    hero_ok = hero_px is not None and float(hero_px) >= HERO_MIN_PX
    group_ok = group_span is not None and float(group_span) >= GROUP_SPAN_MIN_FRAC
    if not (hero_ok or group_ok):
        errors.append(
            f"frame 0 hero too small: hero_px={hero_px} (need >= {HERO_MIN_PX:g}) "
            f"and group_span_frac={group_span} (need >= {GROUP_SPAN_MIN_FRAC})"
        )

    if frame0.get("trails"):
        trail_span = frame0.get("trail_span_frac")
        if trail_span is None or float(trail_span) < TRAIL_SPAN_MIN_FRAC:
            errors.append(
                f"frame 0 trail span too small: trail_span_frac={trail_span} "
                f"(need >= {TRAIL_SPAN_MIN_FRAC} when trails are on)"
            )

    if has_cards is None:
        effective_has_cards = bool(frame0.get("has_cards", True))
    else:
        effective_has_cards = bool(has_cards)

    hook_info = hook_opening if isinstance(hook_opening, dict) else {}
    hook_mode = str(hook_info.get("mode") or "")

    if effective_has_cards:
        alpha = frame0.get("card1_alpha")
        if alpha is None or abs(float(alpha) - 1.0) > 1e-9:
            errors.append(f"card 1 alpha at frame 0 must be 1.0, got {alpha}")
    elif hook_mode != "unresolved_question":
        # Card-free non-question reel must still show a frame-0 hook.
        h_alpha = frame0.get("frame0_hook_alpha")
        if h_alpha is None or abs(float(h_alpha) - 1.0) > 1e-9:
            errors.append(
                f"card-free frame 0 hook alpha must be 1.0, got {h_alpha}"
            )

    if hook_mode == "unresolved_question":
        question = str(hook_info.get("question") or "").strip()
        answer = str(hook_info.get("answer") or "").strip()
        reveal_u = hook_info.get("reveal_u")
        if not question or not hook_info.get("frame0_question_present"):
            errors.append(
                "unresolved_question hook question is absent at frame 0"
            )
        h_alpha = hook_info.get("frame0_hook_alpha", frame0.get("frame0_hook_alpha"))
        if h_alpha is None or abs(float(h_alpha) - 1.0) > 1e-9:
            errors.append(
                f"unresolved_question frame 0 hook alpha must be 1.0, got {h_alpha}"
            )
        if reveal_u is None or float(reveal_u) < 0.55 - 1e-9:
            errors.append(
                f"unresolved_question reveal_u must be >= 0.55, got {reveal_u}"
            )
        if answer and question and answer.lower() in question.lower():
            errors.append(
                "unresolved_question spoils answer in frame 0 question text"
            )
        if hook_info.get("schedule_error"):
            errors.append(
                f"unresolved_question schedule error: {hook_info['schedule_error']}"
            )
        earliest = hook_info.get("earliest_answer_u")
        if hook_info.get("answer_before_reveal") or (
            earliest is not None
            and reveal_u is not None
            and float(earliest) < float(reveal_u) - 1e-6
        ):
            errors.append(
                f"unresolved_question answer scheduled/rendered at u={earliest} "
                f"before reveal_u={reveal_u}"
            )

    # Counter: required when declared. Legacy reports that carry a
    # counter_text key are held to it; producer reports carry
    # counter_declared plus counter_text (null when undeclared).
    if frame0.get("counter_declared") or (
            "counter_text" in frame0 and "counter_declared" not in frame0):
        counter = frame0.get("counter_text")
        if counter is None or not str(counter).strip():
            errors.append("card 1 counter text at frame 0 is empty")

    motion = frame0.get(
        "first_second_motion_px_per_sec", frame0.get("motion_px_per_sec")
    )
    if motion is None or float(motion) <= MOTION_MIN_PX_PER_SEC:
        errors.append(
            f"first second motion too slow: {motion} px/s "
            f"(need > {MOTION_MIN_PX_PER_SEC:g} px/s)"
        )

    if effective_has_cards and cards:
        first = cards[0]
        start = first.get("u_start", first.get("t_start"))
        if start is None or abs(float(start)) > 1e-9:
            errors.append(f"first card must start at 0, got start={start}")
    return errors


def _quat_angle_deg(q_first, q_last):
    a = np.asarray(q_first, dtype=float)
    b = np.asarray(q_last, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("zero norm quaternion")
    dot = abs(float(np.dot(a / na, b / nb)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def check_loop(cam_pos, cam_quat=None, frame_diff=None, strict=False):
    """Return a list of loop seam errors. Empty list means closure.

    cam_pos is a sequence of camera positions; first and last must match
    within 1e-3. cam_quat is an optional matching quaternion sequence;
    first and last must match within 0.1 degrees. frame_diff is either a
    dict with seam_diff and median_interframe_diff, a (seam, median)
    pair, or a sequence of interframe diffs whose final entry is the
    seam diff. The seam must be at most 2.5x the median interframe diff.
    """
    errors = []
    pos = np.asarray(cam_pos, dtype=float)
    if pos.ndim != 2 or len(pos) < 2:
        return ["cam_pos must be a sequence of at least 2 positions"]
    pos_error = float(np.linalg.norm(pos[-1] - pos[0]))
    if pos_error >= LOOP_POS_TOL:
        errors.append(
            f"loop camera position does not close: error {pos_error:.6g} "
            f"(need < {LOOP_POS_TOL:g})"
        )

    if strict and cam_quat is None:
        errors.append("seamless loop declared but cam_quat missing")
    if cam_quat is not None:
        quats = list(cam_quat)
        if len(quats) < 2:
            errors.append("cam_quat must hold at least 2 quaternions")
        else:
            try:
                angle = _quat_angle_deg(quats[0], quats[-1])
            except ValueError as exc:
                errors.append(f"loop camera quaternion invalid: {exc}")
            else:
                if angle >= LOOP_QUAT_TOL_DEG:
                    errors.append(
                        f"loop camera orientation does not close: "
                        f"{angle:.6g} deg (need < {LOOP_QUAT_TOL_DEG} deg)"
                    )

    if strict and frame_diff is None:
        errors.append("seamless loop declared but frame_diff missing")
    if frame_diff is not None:
        if isinstance(frame_diff, dict):
            seam = frame_diff.get("seam_diff")
            median = frame_diff.get("median_interframe_diff")
        elif isinstance(frame_diff, (list, tuple)) and len(frame_diff) == 2 and np.isscalar(frame_diff[0]):
            seam, median = frame_diff
        else:
            diffs = [float(d) for d in frame_diff]
            if len(diffs) < 2:
                seam = median = None
            else:
                seam = diffs[-1]
                median = float(np.median(diffs[:-1]))
        if seam is None or median is None:
            errors.append("frame_diff must give seam and median interframe diff")
        elif float(seam) > LOOP_SEAM_DIFF_RATIO * float(median):
            errors.append(
                f"loop seam pixel diff too large: seam {float(seam):.6g} "
                f"> {LOOP_SEAM_DIFF_RATIO}x median {float(median):.6g}"
            )
    return errors


def verify_report(report):
    """Run Gate B3 over a report dict. Returns the combined error list."""
    errors = check_hook(
        report.get("frame0", {}),
        cards=report.get("cards"),
        duration=report.get("duration_sec", report.get("duration")),
        hook_opening=report.get("hook_opening"),
        has_cards=report.get("has_cards"),
    )
    loop = report.get("loop") or {}
    if loop.get("seamless", "cam_pos" in loop):
        # Seamless is a claim: every closure field is required.
        # Omitted cam_pos/cam_quat/frame_diff fails, never passes.
        if loop.get("cam_pos") is None:
            errors.append("seamless loop declared but cam_pos missing")
        if loop.get("cam_quat") is None:
            errors.append("seamless loop declared but cam_quat missing")
        if loop.get("frame_diff") is None:
            errors.append("seamless loop declared but frame_diff missing")
        if loop.get("cam_pos") is not None:
            errors.extend(check_loop(
                loop["cam_pos"], loop.get("cam_quat"),
                loop.get("frame_diff"), strict=True))
            # strict check_loop already named missing quat/diff;
            # drop duplicates from the explicit checks above.
            errors = list(dict.fromkeys(errors))
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gate B3 hook and loop verifier")
    parser.add_argument("report", help="Path to Gate B3 report JSON")
    args = parser.parse_args(argv)
    report = json.loads(Path(args.report).read_text())
    errors = verify_report(report)
    if errors:
        print("GATE B3 FAIL")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("GATE B3 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
