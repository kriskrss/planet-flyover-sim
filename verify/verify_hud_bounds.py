"""Gate B2 verifier: 100%-frame HUD collision, safe-zone, slew, and truth checks."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blender_kit.project_2d import load_screen_anchors
from hud_overlay.draw_hud import format_distance
from hud_overlay.layout_solver import FrameLayout, HudLayoutSolver
from hud_overlay.safe_zones import is_box_in_safe_zone
from sim_core.spec_schema import load_spec


@dataclass
class GateB2Result:
    """Structured output of Gate B2 HUD bounds verification."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def verify_hud_bounds(
    anchors_or_path: dict[str, Any] | Path | str | None = None,
    solved_layouts: Sequence[FrameLayout] | None = None,
    truth_npz_path: Path | str | None = None,
    spec_or_path: Any | Path | str | None = None,
    min_margin_px: float = 6.0,
    max_slew_px: float = 15.0,
    cards_per_frame: Sequence[Sequence[Any]] | None = None,
) -> GateB2Result:
    """Verify zero box overlaps, 100% safe-zone compliance, smooth slew, and truth match."""
    errors: list[str] = []
    width = 1080
    height = 1920

    anchors_payload: dict[str, Any] | None = None
    if anchors_or_path is not None:
        if isinstance(anchors_or_path, (Path, str)):
            anchors_payload = load_screen_anchors(anchors_or_path)
        else:
            anchors_payload = anchors_or_path
        width = int(anchors_payload.get("width", 1080))
        height = int(anchors_payload.get("height", 1920))

    spec = (
        load_spec(spec_or_path)
        if isinstance(spec_or_path, (Path, str))
        else spec_or_path
    )

    if spec is not None and getattr(
            spec.hud, "format", "legacy") == "stacked_infographic_v1":
        # Rig v7 P4: nine persistent rows locked to anchors. B2
        # checks every frame: anchors present, rows in the safe
        # zone (x1 <= 890 in the icon stack), no row overlap.
        from hud_overlay.stacked_infographic import check_anchor_lock

        rows = [r.model_dump() for r in spec.hud.stacked_rows]
        frames = (anchors_payload or {}).get("frames", [])
        lock_errors = check_anchor_lock(
            frames, rows, size=(width, height), sample_stride=1)
        return GateB2Result(
            passed=len(lock_errors) == 0,
            errors=lock_errors[:25],
            metrics={
                "frames_checked": len(frames),
                "stacked_rows": len(rows),
                "overlap_count": sum(
                    1 for e in lock_errors if "overlap" in e),
                "safe_zone_violations": sum(
                    1 for e in lock_errors if "safe zone" in e
                    or "icon stack" in e),
                "hud_format": "stacked_infographic_v1",
            },
        )

    if spec is not None and getattr(
            spec.hud, "format", "legacy") == "minimal_narrated_v1":
        from hud_overlay.minimal_narrated import (
            MAX_MINIMAL_CALLOUTS,
            minimal_frame_layout,
            resolve_minimal_schedule,
        )
        from hud_overlay.safe_zones import BBox as _BBox

        frames = (anchors_payload or {}).get("frames", [])
        fps = float(getattr(spec, "fps", 30) or 30)
        truth_summary = {}
        truth_arrays: dict[str, Any] = {}
        beats_payload = None
        search_roots = []
        if truth_npz_path is not None:
            search_roots.append(Path(truth_npz_path).parent)
        if isinstance(anchors_or_path, (Path, str)):
            search_roots.append(Path(anchors_or_path).parent)
        for root in search_roots:
            sp = root / "truth_summary.json"
            if sp.is_file() and not truth_summary:
                truth_summary = json.loads(sp.read_text(encoding="utf-8"))
            bp = root / "narration_beats.json"
            if bp.is_file() and beats_payload is None:
                beats_payload = json.loads(bp.read_text(encoding="utf-8"))
        if truth_npz_path is not None and Path(truth_npz_path).is_file():
            with np.load(Path(truth_npz_path), allow_pickle=False) as z:
                for k in z.files:
                    a = z[k]
                    if a.ndim >= 1 and a.shape[0] > 0 and a.dtype.kind in "fiu":
                        truth_arrays[k] = a

        try:
            sched = resolve_minimal_schedule(
                spec, beats_payload=beats_payload,
                duration_sec=float(spec.duration_sec),
            )
        except Exception as exc:
            return GateB2Result(
                passed=False,
                errors=[f"minimal_narrated_v1 schedule failed: {exc}"],
                metrics={"hud_format": "minimal_narrated_v1"},
            )

        b2_errors: list[str] = []
        ov_cnt = 0
        sz_cnt = 0
        behind_cnt = 0
        max_callouts_seen = 0
        n_check = len(frames) if frames else int(round(float(spec.duration_sec) * fps))
        for f_idx in range(n_check):
            a_frame = frames[f_idx] if f_idx < len(frames) else None
            t_sec = f_idx / fps
            lay = minimal_frame_layout(
                spec,
                t_sec,
                f_idx,
                truth_summary=truth_summary,
                truth_arrays=truth_arrays,
                anchors_frame=a_frame,
                beats_payload=beats_payload,
                schedule=sched,
                size=(width, height),
            )
            callouts = lay.get("callouts") or []
            max_callouts_seen = max(max_callouts_seen, len(callouts))
            if len(callouts) > MAX_MINIMAL_CALLOUTS:
                b2_errors.append(
                    f"Frame {f_idx}: {len(callouts)} callouts exceeds max {MAX_MINIMAL_CALLOUTS}"
                )
            anchor_map = (a_frame or {}).get("anchors") or {}
            for c in callouts:
                rec = anchor_map.get(c["name"])
                if rec and float(rec.get("z_cam", 1.0)) <= 0.0:
                    behind_cnt += 1
                    b2_errors.append(f"Frame {f_idx}: callout {c['name']!r} behind camera")

            counter = lay.get("counter")
            if counter is not None and not str(counter.get("label") or "").strip():
                b2_errors.append(f"Frame {f_idx}: live counter missing counter_label")

            boxes = [
                _BBox(b[0], b[1], b[2], b[3], kind=name, label_id=name)
                for name, b in (lay.get("boxes") or [])
            ]
            for bx in boxes:
                if not is_box_in_safe_zone(bx, width=width, height=height)[0]:
                    sz_cnt += 1
                    if len(b2_errors) < 25:
                        b2_errors.append(
                            f"Frame {f_idx}: {bx.label_id} box ({bx.x0:.1f},{bx.y0:.1f},"
                            f"{bx.x1:.1f},{bx.y1:.1f}) outside safe zone"
                        )
            for i_b in range(len(boxes)):
                for j_b in range(i_b + 1, len(boxes)):
                    ba, bb = boxes[i_b], boxes[j_b]
                    if not (ba.x1 <= bb.x0 or bb.x1 <= ba.x0 or ba.y1 <= bb.y0 or bb.y1 <= ba.y0):
                        ov_cnt += 1
                        if len(b2_errors) < 25:
                            b2_errors.append(
                                f"Frame {f_idx}: overlap between {ba.label_id} and {bb.label_id}"
                            )
        return GateB2Result(
            passed=len(b2_errors) == 0,
            errors=b2_errors[:25],
            metrics={
                "frames_checked": n_check,
                "overlap_count": ov_cnt,
                "safe_zone_violations": sz_cnt,
                "behind_cam_labels": behind_cnt,
                "max_callouts_seen": max_callouts_seen,
                "hud_format": "minimal_narrated_v1",
            },
        )

    has_hud_cards = bool(
        spec is not None
        and (
            getattr(spec.hud, "cards", None)
            or getattr(spec.hud, "name_cards", False)
            or getattr(getattr(spec, "frame", None), "kind", "inertial") == "corotating"
        )
    )
    if spec is not None and getattr(spec.hud, "mode", "full") == "none" and not has_hud_cards:
        # Wordless film with no cards: no hook, no labels, no clock. Nothing to bound.
        return GateB2Result(
            passed=True,
            errors=[],
            metrics={
                "frames_checked": 0,
                "overlap_count": 0,
                "safe_zone_violations": 0,
                "behind_cam_labels": 0,
                "pin_dropped_overlap": 0,
                "min_box_gap_px": 0.0,
                "max_slew_px": 0.0,
                "hud_mode": "none",
            },
        )

    if solved_layouts is None:
        if anchors_payload is None:
            return GateB2Result(
                passed=False,
                errors=["Must supply either solved_layouts or anchors_or_path"],
            )
        hook_lines = list(spec.hook.lines) if (spec is not None and spec.hook is not None) else ["Simulation", "Test"]
        mode = spec.hud.star_label_mode if spec is not None else "right_column_docked"
        max_labels = spec.hud.max_visible_labels if spec is not None else 14
        unit = spec.hud.distance_unit if spec is not None else "ly"
        decimals = spec.hud.distance_decimals if spec is not None else 1

        if cards_per_frame is None and spec is not None:
            from hud_overlay.cards import resolve_cards_for_sequence

            cards_per_frame = resolve_cards_for_sequence(
                spec=spec,
                truth_npz_path=truth_npz_path,
                n_frames=len(anchors_payload["frames"]),
                width=width,
                height=height,
            )

        solver = HudLayoutSolver(
            mode=mode,
            max_visible_labels=max_labels,
            width=width,
            height=height,
        )
        solved_layouts = solver.solve_sequence(
            frames_anchors=anchors_payload["frames"],
            hook_lines=hook_lines,
            distance_unit=unit,
            distance_decimals=decimals,
            cards_per_frame=cards_per_frame,
        )

    overlap_count = 0
    label_pin_boxes_total = 0
    pin_dropped_overlap = 0
    safe_zone_violations = 0
    behind_cam_labels = 0
    max_observed_slew = 0.0
    min_observed_gap = float("inf")
    prev_centers: dict[str, tuple[float, float]] = {}

    truth_data = None
    if truth_npz_path is not None:
        truth_data = np.load(Path(truth_npz_path), allow_pickle=False)

    try:
        truth_names: list[str] = []
        truth_dists: np.ndarray | None = None
        truth_t_yr: np.ndarray | None = None
        if truth_data is not None:
            if "tracked_names" in truth_data.files and "tracked_dist_ly" in truth_data.files:
                truth_names = [str(x) for x in truth_data["tracked_names"]]
                truth_dists = truth_data["tracked_dist_ly"]
            if "t_yr" in truth_data.files:
                truth_t_yr = truth_data["t_yr"]

        name_to_idx = {n: i for i, n in enumerate(truth_names)}
        decimals = spec.hud.distance_decimals if spec is not None else 1
        unit = spec.hud.distance_unit if spec is not None else "ly"


        # Five-card placement sequence (BL-5): composite draws the
        # hysteresis/slew-smoothed placement from
        # label_and_pin_placement_sequence over the whole film, so
        # B2 measures that same sequence: same anchors, same
        # per-frame avoid boxes (active card, static mission /
        # Lissajous slots from hud_boxes, phrase pill), same
        # lookahead. Static slots are laid out clear of every card
        # box, so c1_hook vs mission_segment / lissajous_panel
        # collisions are fixed in the layout, not timed around.
        five_placements = None
        five_static_boxes: list[list] = []
        if (spec is not None
                and getattr(spec.hud, "format", "legacy")
                == "five_cards_v1"
                and anchors_payload is not None):
            from hud_overlay.five_cards import (
                label_and_pin_placement_sequence)
            from hud_overlay.hud_boxes import (
                phrase_caption_box, resolve_frame_hud_boxes)
            from hud_overlay.safe_zones import BBox as _BBox

            hud_boxes = resolve_frame_hud_boxes(
                spec, size=(width, height))
            _phrases = []
            if isinstance(spec_or_path, (Path, str)):
                _cap = Path(spec_or_path).parent / "captions.json"
                if _cap.exists():
                    from hud_overlay.phrase_captions import load_phrases
                    _phrases = load_phrases(_cap)
            avoid_per_frame: list[list] = []
            for f_idx, layout in enumerate(solved_layouts):
                avoid_boxes = [
                    (float(c.box.x0), float(c.box.y0),
                     float(c.box.x1), float(c.box.y1))
                    for c in (getattr(layout, "cards", ()) or ())
                    if float(c.alpha) > 0.004
                ]
                static_boxes = []
                for _kind, _label in (
                        ("lissajous", "lissajous_panel"),
                        ("mission_segment", "mission_segment")):
                    if _kind in hud_boxes:
                        avoid_boxes.append(hud_boxes[_kind])
                        static_boxes.append(_BBox(
                            *hud_boxes[_kind], kind=_kind,
                            label_id=_label))
                if _phrases:
                    from hud_overlay.phrase_captions import active_phrase
                    _t = layout.frame / float(
                        getattr(spec, "fps", 30) or 30)
                    if active_phrase(_phrases, _t) is not None:
                        _pbox = phrase_caption_box(
                            size=(width, height),
                            avoid_boxes=avoid_boxes)
                        if _pbox is not None:
                            avoid_boxes.append(_pbox)
                            static_boxes.append(_BBox(
                                *_pbox, kind="phrase_caption",
                                label_id="phrase_caption"))
                avoid_per_frame.append(avoid_boxes)
                five_static_boxes.append(static_boxes)
            five_placements = label_and_pin_placement_sequence(
                anchors_payload.get("frames", []),
                avoid_per_frame=avoid_per_frame,
                size=(width, height),
                max_labels=(min(5, int(getattr(
                    spec.hud, "max_visible_labels", 5)))
                    if getattr(spec.hud, "show_labels", True)
                    else 0),
                home_pin=dict(getattr(spec.hud, "home_pin", {}) or {}))

        for f_idx, layout in enumerate(solved_layouts):
            anchor_map = (
                anchors_payload["frames"][f_idx]["anchors"]
                if anchors_payload is not None and f_idx < len(anchors_payload.get("frames", []))
                else {}
            )

            active_card_boxes = [
                c.box for c in (getattr(layout, "cards", ()) or ()) if float(c.alpha) > 0.01
            ]
            if spec is not None and (
                getattr(spec.hud, "mode", "full") == "none"
                or getattr(spec.hud, "format", "legacy") == "five_cards_v1"
            ):
                # Five-card films draw no legacy hook/clock. Gate B2
                # measures the card box plus the tracked label boxes
                # and the home-pin box (Rig v5 Phase 2).
                all_boxes = list(active_card_boxes)
                if getattr(spec.hud, "format", "legacy") == "five_cards_v1":
                    from hud_overlay.safe_zones import BBox

                    if five_placements is None or f_idx >= len(
                            five_placements):
                        errors.append(
                            f"Frame {layout.frame} five-card "
                            "placement sequence missing")
                        placement = {"placed": [], "dropped_pin": None}
                    else:
                        placement = five_placements[f_idx]
                        all_boxes.extend(five_static_boxes[f_idx])
                    for item in placement["placed"]:
                        x0, y0, x1, y1 = item["box"]
                        all_boxes.append(BBox(
                            float(x0), float(y0), float(x1), float(y1),
                            kind=item["kind"],
                            label_id=f"{item['kind']}:{item['label']}"))
                    label_pin_boxes_total += len(placement["placed"])
                    for item in placement["placed"]:
                        _name = str(item["label"])
                        if _name in anchor_map and float(
                                anchor_map[_name].get("z_cam", 1.0)) <= 0.0:
                            behind_cam_labels += 1
                            errors.append(
                                f"Frame {layout.frame} placed "
                                f"{item['kind']} '{_name}' while "
                                "z_cam <= 0")
                        _cx = (float(item["box"][0])
                               + float(item["box"][2])) / 2.0
                        _cy = (float(item["box"][1])
                               + float(item["box"][3])) / 2.0
                        _key = f"placed:{item['kind']}:{_name}"
                        if _key in prev_centers:
                            # Euclidean slew between drawn
                            # appearances, however long the gap:
                            # the BL-5 tracker caps movement at
                            # 14 px/frame and re-enters within
                            # the cap, so any larger jump is a
                            # placement teleport.
                            _jump = math.hypot(
                                _cx - prev_centers[_key][0],
                                _cy - prev_centers[_key][1])
                            max_observed_slew = max(
                                max_observed_slew, _jump)
                            if _jump > max_slew_px + 1e-6:
                                errors.append(
                                    f"Frame {layout.frame} placed "
                                    f"{item['kind']} '{_name}' jumped "
                                    f"{_jump:.2f} px > {max_slew_px} px")
                        prev_centers[_key] = (_cx, _cy)
                    dropped_pin = placement["dropped_pin"]
                    if dropped_pin is not None:
                        # Render drops the pin rather than draw it
                        # over the card; that is an honest gate
                        # failure, not a silent pass: an enabled,
                        # visible home pin must place clean.
                        pin_dropped_overlap += 1
                        if len(errors) < 25:
                            errors.append(
                                f"Frame {layout.frame} home pin has no "
                                f"clean placement overlap "
                                f"{float(dropped_pin['overlap']):.0f}"
                            )
            else:
                all_boxes = [layout.hook_box, layout.clock_box] + [lbl.box for lbl in layout.labels] + active_card_boxes
            for box in all_boxes:
                ok, v_msgs = is_box_in_safe_zone(box, width=width, height=height)
                if not ok:
                    safe_zone_violations += 1
                    if len(errors) < 25:
                        errors.append(
                            f"Frame {layout.frame} safe-zone violation for '{box.label_id}': {'; '.join(v_msgs)}"
                        )

            for i in range(len(all_boxes)):
                for j in range(i + 1, len(all_boxes)):
                    a, b = all_boxes[i], all_boxes[j]
                    gap = a.min_distance(b)
                    min_observed_gap = min(min_observed_gap, gap)
                    if a.intersects(b, margin=min_margin_px):
                        overlap_count += 1
                        if len(errors) < 25:
                            errors.append(
                                f"Frame {layout.frame} box collision ({gap:.1f} px < {min_margin_px} px): "
                                f"'{a.label_id}' vs '{b.label_id}'"
                            )

            cur_centers: dict[str, tuple[float, float]] = {}
            for lbl in layout.labels:
                if lbl.name in anchor_map and float(anchor_map[lbl.name].get("z_cam", 1.0)) <= 0.0:
                    behind_cam_labels += 1
                    errors.append(
                        f"Frame {layout.frame} rendered label '{lbl.name}' while z_cam <= 0"
                    )

                cx, cy = lbl.box.center
                cur_centers[lbl.name] = (cx, cy)
                if lbl.name in prev_centers:
                    # Legacy solver labels ride their anchors
                    # horizontally; the slew contract there is the
                    # vertical jump (five_cards placed labels above
                    # get the Euclidean check, ARCH-05 N3).
                    dy = abs(cy - prev_centers[lbl.name][1])
                    max_observed_slew = max(max_observed_slew, dy)
                    if dy > max_slew_px + 1e-6:
                        errors.append(
                            f"Frame {layout.frame} label '{lbl.name}' jumped {dy:.2f} px > {max_slew_px} px"
                        )

                if truth_dists is not None and lbl.name in name_to_idx and f_idx < len(truth_dists):
                    expected_str = format_distance(
                        float(truth_dists[f_idx, name_to_idx[lbl.name]]),
                        unit=unit,
                        decimals=decimals,
                    )
                    if lbl.value_text != expected_str:
                        errors.append(
                            f"Frame {layout.frame} truth mismatch for '{lbl.name}': "
                            f"'{lbl.value_text}' != '{expected_str}'"
                        )

            if truth_t_yr is not None and f_idx < len(truth_t_yr):
                if abs(layout.t_yr - float(truth_t_yr[f_idx])) > 1e-6:
                    errors.append(
                        f"Frame {layout.frame} clock t_yr mismatch: {layout.t_yr} != {truth_t_yr[f_idx]}"
                    )

            prev_centers = {**{k: v for k, v in prev_centers.items()
                               if k.startswith("placed:")},
                            **cur_centers}
    finally:
        if truth_data is not None:
            truth_data.close()

    if min_observed_gap == float("inf"):
        min_observed_gap = 0.0

    metrics = {
        "label_pin_boxes": label_pin_boxes_total,
        "pin_dropped_overlap": pin_dropped_overlap,
        "frames_checked": len(solved_layouts),
        "overlap_count": overlap_count,
        "safe_zone_violations": safe_zone_violations,
        "behind_cam_labels": behind_cam_labels,
        "min_box_gap_px": round(min_observed_gap, 3),
        "max_slew_px": round(max_observed_slew, 3),
    }
    return GateB2Result(passed=len(errors) == 0, errors=errors, metrics=metrics)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate B2 100%-frame HUD geometry checks.")
    parser.add_argument("anchors", type=Path, help="Path to screen_anchors.json")
    parser.add_argument("--spec", type=Path, default=None, help="Optional spec.yaml")
    parser.add_argument("--truth", type=Path, default=None, help="Optional truth_frames.npz")
    parser.add_argument("--min-margin", type=float, default=6.0, help="Minimum gap between boxes (px)")
    parser.add_argument("--max-slew", type=float, default=15.0, help="Maximum label jump per frame, Euclidean (px)")
    args = parser.parse_args()

    result = verify_hud_bounds(
        anchors_or_path=args.anchors,
        truth_npz_path=args.truth,
        spec_or_path=args.spec,
        min_margin_px=args.min_margin,
        max_slew_px=args.max_slew,
    )
    print(
        json.dumps(
            {
                "passed": result.passed,
                "errors": result.errors,
                "metrics": result.metrics,
            },
            indent=2,
        )
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
