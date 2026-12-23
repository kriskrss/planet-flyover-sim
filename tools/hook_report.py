"""Gate B3 hook report producer.

Reads a film spec plus its bake outputs (truth_summary.json,
scene_package.json, frame_manifest.json, truth_frames.npz) and, when
present, screen_anchors.json and preview/comp frames. Writes
hook_report.json in the shape verify.verify_hook_and_loop consumes.

Every field Gate B3 needs is always present. A value that cannot be
measured yet (no anchors and no projection inputs, no frames for the
loop seam diff) is written as null with its source named, so a
seamless claim fails Gate B3 honestly instead of passing on omission.

Hero size, group span, trail span, and first-second motion come from
screen anchors when available, else from projecting baked scene
positions through the frame-manifest camera (same pinhole model as
blender_kit.project_2d). Card 1 alpha and counter come from the spec
cards and truth summary. Loop camera position and quaternion come
from the manifest first/last poses. Loop frame diff comes from
preview/comp PNGs when at least three exist.

CLI:
  python -m tools.hook_report --spec films/<slug>/spec.yaml \
      --out-dir films/<slug>/out [--anchors PATH] [--write PATH]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _camera_basis(cam_pos, cam_target, cam_up):
    fwd = np.asarray(cam_target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fn = float(np.linalg.norm(fwd))
    fwd = fwd / fn if fn > 1e-12 else np.array([0.0, 0.0, -1.0])
    z_back = -fwd
    up_ref = np.asarray(cam_up, dtype=np.float64) if cam_up is not None else np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up_ref / max(float(np.linalg.norm(up_ref)), 1e-12), fwd))) > 0.995:
        up_ref = np.array([0.0, 1.0, 0.0])
    x_right = np.cross(fwd, up_ref)
    xn = float(np.linalg.norm(x_right))
    x_right = x_right / xn if xn > 1e-9 else np.array([1.0, 0.0, 0.0])
    y_up = np.cross(z_back, x_right)
    y_up = y_up / max(float(np.linalg.norm(y_up)), 1e-12)
    return x_right, y_up, z_back


def _quat_wxyz_from_basis(x_right, y_up, z_back) -> list[float]:
    """Camera orientation quaternion (w, x, y, z) from basis columns."""
    m = np.column_stack([x_right, y_up, z_back])
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = [s / 4.0, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s]
    else:
        idx = int(np.argmax(np.diag(m)))
        if idx == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            quat = [(m[2, 1] - m[1, 2]) / s, s / 4.0,
                    (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif idx == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            quat = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                    s / 4.0, (m[1, 2] + m[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            quat = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                    (m[1, 2] + m[2, 1]) / s, s / 4.0]
    norm = float(np.linalg.norm(quat)) or 1.0
    return [float(q / norm) for q in quat]


def _project(points, pose, tan_hx, tan_hy, width, height):
    """Scene points to pixels. Returns (uv, z_cam)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    x_right, y_up, z_back = _camera_basis(
        pose["cam_pos"], pose["cam_target"], pose.get("cam_up"))
    rel = pts - np.asarray(pose["cam_pos"], dtype=np.float64)[None, :]
    cx = rel @ x_right
    cy = rel @ y_up
    z_cam = -(rel @ z_back)
    safe_z = np.where(np.abs(z_cam) > 1e-9, z_cam, 1e-9)
    u = (0.5 + 0.5 * cx / (safe_z * tan_hx)) * width
    v = (0.5 - 0.5 * cy / (safe_z * tan_hy)) * height
    return np.column_stack([u, v]), z_cam


def _span_frac(uv: np.ndarray, width: int, height: int) -> float:
    if len(uv) < 2:
        return 0.0
    extent_x = float(uv[:, 0].max() - uv[:, 0].min()) / max(width, 1)
    extent_y = float(uv[:, 1].max() - uv[:, 1].min()) / max(height, 1)
    return max(extent_x, extent_y)


def _frame_diff(out_dir: Path) -> tuple[dict[str, float] | None, str]:
    """Seam and median interframe diff from rendered PNGs, if present."""
    for sub in ("preview_comp", "frames_comp", "preview_3d", "frames_3d"):
        frames = sorted((out_dir / sub).glob("frame_*.png"))
        if len(frames) < 3:
            continue
        try:
            from PIL import Image

            imgs = []
            for path in frames:
                with Image.open(path) as img:
                    imgs.append(np.asarray(
                        img.convert("L").resize((135, 240)), dtype=np.float64))
        except Exception:
            continue
        diffs = [float(np.mean(np.abs(imgs[i + 1] - imgs[i])))
                 for i in range(len(imgs) - 1)]
        seam = float(np.mean(np.abs(imgs[0] - imgs[-1])))
        return ({"seam_diff": seam,
                 "median_interframe_diff": float(np.median(diffs))},
                f"{sub} ({len(frames)} frames)")
    return None, "no rendered frames yet"


def build_hook_report(spec_path: Path, out_dir: Path,
                      anchors_path: Path | None = None) -> dict[str, Any]:
    from sim_core.spec_schema import load_spec

    spec = load_spec(spec_path)
    summary = _load_json(out_dir / "truth_summary.json")
    package = _load_json(out_dir / "scene_package.json")
    manifest = _load_json(out_dir / "frame_manifest.json")
    anchors = _load_json(anchors_path or (out_dir / "screen_anchors.json"))
    width = int(spec.resolution[0])
    height = int(spec.resolution[1])
    fps = float(spec.fps)
    duration = float(spec.duration_sec)

    # Camera projection inputs from the manifest first pose.
    poses = manifest.get("frames") or []
    from blender_kit.camera_rigs import compute_fov_xy, resolve_effective_lens_mm

    cam_spec = spec.camera
    sensor_fit = str(getattr(cam_spec, "sensor_fit", "HORIZONTAL"))
    fov_x_deg = getattr(cam_spec, "fov_x_deg", None)
    eff_lens = resolve_effective_lens_mm(
        float(getattr(cam_spec, "lens_mm", 30.0)), sensor_fit, fov_x_deg,
        width, height,
        lens_explicit="lens_mm" in getattr(cam_spec, "model_fields_set", set()))
    fov_x, fov_y = compute_fov_xy(
        lens_mm=eff_lens, width=width, height=height,
        sensor_fit=sensor_fit, fov_x_deg=fov_x_deg)
    tan_hx = math.tan(fov_x * 0.5)
    tan_hy = math.tan(fov_y * 0.5)

    actors = package.get("actors") or []
    trails_on = any(bool(a.get("trails")) for a in actors) or any(
        bool(getattr(a, "trails", False)) for a in spec.actors)

    hero_px: float | None = None
    group_span: float | None = None
    trail_span: float | None = None
    motion: float | None = None
    measure_source = "unmeasured"

    anchor_frames = anchors.get("frames") or []
    if anchor_frames:
        first = anchor_frames[0].get("anchors") or {}
        pts = {k: v for k, v in first.items()
               if v.get("in_frame", True) and float(v.get("z_cam", 1.0)) > 0}
        if pts:
            measure_source = "screen_anchors"
            radii = [float(v["r_px"]) for v in pts.values() if v.get("r_px")]
            hero_px = 2.0 * max(radii) if radii else None
            uv = np.array([[v["u"], v["v"]] for v in pts.values()], dtype=np.float64)
            group_span = _span_frac(uv, width, height)
            # Motion: max anchor displacement over the first second.
            # Interpolate anchor positions at t=1.0 s between the
            # bracketing frames: sparse preview anchors (first entry
            # past 1 s at t=15 s) must not turn the first-second
            # hook motion into a 15-second average.
            speeds = []
            for name, v0 in pts.items():
                series = [
                    (float(e.get("t_sec", 0.0)),
                     (e.get("anchors") or {}).get(name))
                    for e in anchor_frames]
                series = [(t, v) for t, v in series if v]
                if len(series) < 2 or series[-1][0] < 1.0:
                    continue
                for (ta, va), (tb, vb) in zip(series, series[1:]):
                    if ta <= 1.0 <= tb:
                        f = (1.0 - ta) / max(tb - ta, 1e-9)
                        u1 = float(va["u"]) + f * (
                            float(vb["u"]) - float(va["u"]))
                        v1 = float(va["v"]) + f * (
                            float(vb["v"]) - float(va["v"]))
                        speeds.append(math.hypot(
                            u1 - float(v0["u"]),
                            v1 - float(v0["v"])) / 1.0)
                        break
            motion = max(speeds) if speeds else None

    truth_path = out_dir / "truth_frames.npz"
    if truth_path.exists() and poses:
        with np.load(truth_path) as truth:
            files = set(truth.files)
            body_pts0: list[np.ndarray] = []
            body_radii: list[float] = []
            trail_pts: list[np.ndarray] = []
            for actor in actors:
                pos_key = actor.get("pos_key")
                if not pos_key or pos_key not in files:
                    continue
                arr = truth[pos_key].astype(np.float64)
                if arr.ndim != 3 or len(arr) < 1:
                    continue
                names = actor.get("names") or []
                radii_units = actor.get("radii_units") or {}
                for idx in range(arr.shape[1]):
                    body_pts0.append(arr[0, idx])
                    name = names[idx] if idx < len(names) else ""
                    body_radii.append(float(radii_units.get(name, 0.22)))
                pre_key = actor.get("trail_preroll_key")
                if pre_key and pre_key in files:
                    pre = truth[pre_key].astype(np.float64)
                    if pre.ndim == 3 and len(pre):
                        trail_pts.append(pre.reshape(-1, 3))
                        trail_pts.append(arr[0])
            if body_pts0:
                pts0 = np.array(body_pts0)
                uv0, z0 = _project(pts0, poses[0], tan_hx, tan_hy, width, height)
                in_front = z0 > 0
                if measure_source == "unmeasured":
                    measure_source = "truth_projection"
                    if np.any(in_front):
                        group_span = _span_frac(uv0[in_front], width, height)
                        diameters = [
                            2.0 * r / (float(z) * tan_hx) * (width * 0.5)
                            for r, z in zip(body_radii, z0) if z > 0]
                        hero_px = max(diameters) if diameters else None
                    # Motion over the first second from baked positions.
                    idx1 = min(int(round(fps)), len(poses) - 1)
                    if idx1 >= 1:
                        later_pts: list[np.ndarray] = []
                        for actor in actors:
                            pos_key = actor.get("pos_key")
                            if not pos_key or pos_key not in files:
                                continue
                            arr = truth[pos_key].astype(np.float64)
                            if arr.ndim == 3 and len(arr) > idx1:
                                later_pts.extend(list(arr[idx1]))
                        if len(later_pts) == len(body_pts0):
                            uv1, z1 = _project(
                                np.array(later_pts), poses[idx1],
                                tan_hx, tan_hy, width, height)
                            both = in_front & (z1 > 0)
                            if np.any(both):
                                dt = idx1 / fps
                                motion = float(np.max(
                                    np.linalg.norm(uv1[both] - uv0[both], axis=1)) / dt)
                if trail_pts:
                    all_trail = np.vstack(trail_pts)
                    uv_t, z_t = _project(
                        all_trail, poses[0], tan_hx, tan_hy, width, height)
                    if np.any(z_t > 0):
                        trail_span = _span_frac(uv_t[z_t > 0], width, height)

    # Camera motion counts: orbiting a concentric subject moves its
    # surface even when the centre anchor is static.
    if poses and len(poses) > int(round(fps)):
        idx1 = min(int(round(fps)), len(poses) - 1)
        # Angular motion about the camera target, not the origin:
        # an off-origin hero orbit read near-zero from origin.
        t0 = np.array(poses[0].get("cam_target") or [0, 0, 0], dtype=np.float64)
        t1 = np.array(poses[idx1].get("cam_target") or t0, dtype=np.float64)
        c0 = np.array(poses[0].get("cam_pos") or poses[0].get("position") or [0, 0, 0], dtype=np.float64) - t0
        c1 = np.array(poses[idx1].get("cam_pos") or poses[idx1].get("position") or [0, 0, 0], dtype=np.float64) - t1
        n0, n1 = np.linalg.norm(c0), np.linalg.norm(c1)
        if n0 > 0 and n1 > 0 and idx1 >= 1:
            cosang = float(np.clip(np.dot(c0, c1) / (n0 * n1), -1.0, 1.0))
            ang = math.acos(cosang)
            focal_px = (width * 0.5) / max(tan_hx, 1e-9)
            cam_motion = ang * focal_px / (idx1 / fps)
            motion = max(motion or 0.0, cam_motion)

    # Card 1 alpha and counter from spec cards plus truth summary.
    # Stacked infographic carries persistent rows, not cards: the
    # nine rows are on screen at full alpha from frame 0, so the
    # hook alpha is 1.0 by construction (schema forbids cards
    # there; measuring card1_alpha as null failed B3 on a film
    # whose hook text never fades in).
    cards = [c.model_dump() for c in (spec.hud.cards or [])]
    hud_format = str(getattr(spec.hud, "format", "legacy") or "legacy")
    hud_mode = str(getattr(spec.hud, "mode", "full") or "full")
    has_cards = hud_format != "minimal_narrated_v1" and hud_mode != "none"
    card1_alpha: float | None = None
    if hud_format == "stacked_infographic_v1" \
            and getattr(spec.hud, "stacked_rows", None):
        card1_alpha = 1.0
    counter_declared = False
    counter_text: str | None = None
    if cards:
        if hud_format == "five_cards_v1":
            from hud_overlay.five_cards import card_alpha, counter_text as _counter

            card1_alpha = float(card_alpha(cards[0], 0.0, duration))
            counter_declared = bool(
                cards[0].get("counter_key") or cards[0].get("truth_key"))
            if counter_declared:
                truth0 = dict(summary)
                key = cards[0].get("counter_key")
                npz = out_dir / "truth_frames.npz"
                if key and key not in truth0 and npz.exists():
                    with np.load(npz) as z:
                        if key in z.files:
                            arr = z[key]
                            idx = cards[0].get("counter_index")
                            truth0[key] = float(arr[0, idx] if arr.ndim > 1 and idx is not None else arr[0])
                counter_text = _counter(cards[0], truth0) or None
        else:
            card1_alpha = 1.0 if float(cards[0].get("t_start_sec", 0.0)) == 0.0 else 0.0

    # Unresolved-question hook & card-free minimal_narrated_v1 reporting.
    hook_opening_spec = getattr(spec, "hook_opening", None)
    hook_mode = str(getattr(hook_opening_spec, "mode", "none") or "none")
    hook_opening_report: dict[str, Any] = {"mode": hook_mode}
    frame0_hook_alpha: float | None = card1_alpha
    if hud_format == "minimal_narrated_v1":
        from hud_overlay.minimal_narrated import (
            _resolve_counter_value,
            minimal_frame_layout,
            resolve_minimal_schedule,
        )

        beats_payload = None
        for cand in (
            out_dir / "narration_beats.json",
            (spec_path.parent / spec.hud.narration_beats_path
             if getattr(spec.hud, "narration_beats_path", None) else None),
            (spec_path.parent / spec.narration.beats_path
             if getattr(spec, "narration", None) and getattr(spec.narration, "beats_path", None) else None),
        ):
            if cand is not None and Path(cand).is_file():
                beats_payload = _load_json(Path(cand))
                break

        truth_arrays0: dict[str, Any] = {}
        npz_path = out_dir / "truth_frames.npz"
        if npz_path.exists():
            with np.load(npz_path) as z:
                for k in z.files:
                    a = z[k]
                    if a.ndim >= 1 and a.shape[0] > 0 and a.dtype.kind in "fiu":
                        truth_arrays0[k] = a

        schedule_error: str | None = None
        sched: dict[str, Any] | None = None
        try:
            sched = resolve_minimal_schedule(
                spec, beats_payload=beats_payload, duration_sec=duration
            )
        except Exception as exc:
            schedule_error = str(exc)

        if sched is not None:
            lay0 = minimal_frame_layout(
                spec,
                0.0,
                0,
                truth_summary=summary,
                truth_arrays=truth_arrays0,
                beats_payload=beats_payload,
                schedule=sched,
                size=(width, height),
            )
            hook0 = lay0.get("hook")
            frame0_hook_alpha = float(hook0["alpha"]) if hook0 else 0.0
            if getattr(spec.hud, "live_counter", None) is not None:
                counter_declared = True
                lbl, val = _resolve_counter_value(
                    spec.hud.live_counter, summary, truth_arrays0, 0
                )
                counter_text = f"{lbl}: {val}" if (lbl and val) else None
        else:
            frame0_hook_alpha = 0.0

        if hook_mode == "unresolved_question":
            q_text = str(getattr(hook_opening_spec, "question", "") or "").strip()
            a_text = str(getattr(hook_opening_spec, "answer", "") or "").strip()
            rev_u = float(getattr(hook_opening_spec, "reveal_u", 0.55) or 0.55)
            earliest = sched["earliest_answer_u"] if sched is not None else None
            # Also inspect narration_beats REVEAL directly even if schedule failed.
            if earliest is None and isinstance(beats_payload, dict):
                for b in beats_payload.get("beats") or []:
                    if isinstance(b, dict) and str(b.get("marker", "")).upper() == "REVEAL":
                        earliest = float(b.get("u", float(b.get("t_sec", 0.0)) / max(duration, 1e-9)))
                        break
            ans_before = bool(
                schedule_error
                or (earliest is not None and float(earliest) < rev_u - 1e-6)
                or (a_text and q_text and a_text.lower() in q_text.lower())
            )
            hook_opening_report = {
                "mode": "unresolved_question",
                "question": q_text,
                "answer": a_text,
                "reveal_u": rev_u,
                "frame0_question_present": bool(q_text and (frame0_hook_alpha or 0.0) >= 0.99),
                "frame0_hook_alpha": frame0_hook_alpha,
                "earliest_answer_u": earliest,
                "answer_before_reveal": ans_before,
                "schedule_error": schedule_error,
            }
    elif hook_mode == "unresolved_question":
        q_text = str(getattr(hook_opening_spec, "question", "") or "").strip()
        a_text = str(getattr(hook_opening_spec, "answer", "") or "").strip()
        rev_u = float(getattr(hook_opening_spec, "reveal_u", 0.55) or 0.55)
        earliest = None
        for c in cards:
            text_blob = " ".join(
                str(x) for x in (c.get("headline") or [])
            ) + " " + str(c.get("header") or "") + " " + str(c.get("takeaway") or "")
            if a_text and a_text.lower() in text_blob.lower():
                cu = float(c.get("u_start") or 0.0)
                if earliest is None or cu < earliest:
                    earliest = cu
        hook_opening_report = {
            "mode": "unresolved_question",
            "question": q_text,
            "answer": a_text,
            "reveal_u": rev_u,
            "frame0_question_present": bool(q_text and (card1_alpha or 0.0) >= 0.99),
            "frame0_hook_alpha": card1_alpha,
            "earliest_answer_u": earliest,
            "answer_before_reveal": bool(
                (earliest is not None and earliest < rev_u - 1e-6)
                or (a_text and q_text and a_text.lower() in q_text.lower())
            ),
            "schedule_error": None,
        }

    # Loop closure fields: always present, null when unmeasurable.
    seamless = bool(getattr(spec.loop, "seamless", False))
    cam_pos = None
    cam_quat = None
    if poses:
        cam_pos = [[float(v) for v in poses[0]["cam_pos"]],
                   [float(v) for v in poses[-1]["cam_pos"]]]
        cam_quat = [
            _quat_wxyz_from_basis(*_camera_basis(
                poses[0]["cam_pos"], poses[0]["cam_target"],
                poses[0].get("cam_up"))),
            _quat_wxyz_from_basis(*_camera_basis(
                poses[-1]["cam_pos"], poses[-1]["cam_target"],
                poses[-1].get("cam_up"))),
        ]
        if seamless:
            # Loop closure is measured at the endpoint pose
            # (t = duration, the frame that would follow the last
            # rendered frame), not at the last rendered frame one
            # step earlier: a moving camera can never match frame 0
            # at duration - 1/fps. Evaluate the rig over the
            # manifest times plus the endpoint, with target bodies
            # at their final baked positions.
            try:
                from blender_kit.camera_rigs import ContinuousOrbitRig

                lookup: dict[str, np.ndarray] = {
                    "origin": np.zeros(3), "centre": np.zeros(3),
                    "center": np.zeros(3), "focus": np.zeros(3),
                }
                if truth_path.exists():
                    with np.load(truth_path) as truth:
                        for actor in actors:
                            pos_key = actor.get("pos_key")
                            if not pos_key or pos_key not in truth.files:
                                continue
                            arr = truth[pos_key].astype(np.float64)
                            if arr.ndim == 2:
                                arr = arr[:, None, :]
                            for idx, name in enumerate(actor.get("names") or []):
                                if idx < arr.shape[1]:
                                    lookup[str(name)] = arr[-1, idx]
                                    lookup[str(name).lower()] = arr[-1, idx]
                rig = ContinuousOrbitRig.from_spec_camera(
                    cam_spec, width=width, height=height)
                times = [float(p["t_sec"]) for p in poses] + [duration]
                seq = rig.evaluate_sequence(times, lookup)
                end_pos, _end_aim, end_x, end_y, end_z = seq[-1]
                cam_pos[1] = [float(v) for v in end_pos]
                cam_quat[1] = _quat_wxyz_from_basis(end_x, end_y, end_z)
            except Exception:
                # Keep the manifest last pose; Gate B3 then fails
                # on the seam honestly rather than passing.
                pass
    frame_diff, diff_source = _frame_diff(out_dir)

    return {
        "slug": spec.slug,
        "schema_version": int(spec.schema_version),
        "duration_sec": duration,
        "hud_format": hud_format,
        "has_cards": has_cards,
        "hook_opening": hook_opening_report,
        "frame0": {
            "hero_px": hero_px,
            "group_span_frac": group_span,
            "trails": bool(trails_on),
            "trail_span_frac": trail_span,
            "has_cards": has_cards,
            "card1_alpha": card1_alpha,
            "frame0_hook_alpha": frame0_hook_alpha,
            "counter_declared": counter_declared,
            "counter_text": counter_text,
            "first_second_motion_px_per_sec": motion,
            "measure_source": measure_source,
        },
        "cards": [
            {"id": c.get("id"), "u_start": c.get("u_start"),
             "u_end": c.get("u_end"), "t_start": c.get("t_start_sec")}
            for c in cards
        ],
        "loop": {
            "seamless": seamless,
            "cam_pos": cam_pos,
            "cam_quat": cam_quat,
            "frame_diff": frame_diff,
            "frame_diff_source": diff_source,
        },
        "trail_preroll": summary.get("trail_preroll"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate B3 hook report producer")
    parser.add_argument("--spec", required=True, help="Path to spec.yaml")
    parser.add_argument("--out-dir", required=True, help="Film out directory")
    parser.add_argument("--anchors", default=None,
                        help="screen_anchors.json path (default: out-dir)")
    parser.add_argument("--write", default=None,
                        help="Report path (default: <out-dir>/hook_report.json)")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    report = build_hook_report(
        Path(args.spec), out_dir,
        Path(args.anchors) if args.anchors else None)
    write_path = Path(args.write) if args.write else out_dir / "hook_report.json"
    write_path.parent.mkdir(parents=True, exist_ok=True)
    write_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"hook report: {write_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
