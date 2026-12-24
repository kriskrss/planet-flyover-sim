"""Black hole shadow and ISCO truth verifier (plan F6.1).

Checks the Schwarzschild horizon r_s = 2GM/c^2, the apparent shadow
radius (3 sqrt(3) / 2) r_s, and the ISCO at 3 r_s against pinned
records, plus range honesty and Solar System comparison rings.

Run: python -m verify.verify_bh_shadow [data/scale_ladders_pinned.json]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

G_SI = 6.67430e-11
C_SI = 299792458.0
MSUN_KG = 1.98847e30
AU_KM = 149597870.7

SHADOW_FACTOR = 3.0 * math.sqrt(3.0) / 2.0  # 2.598076...
ISCO_FACTOR = 3.0  # ISCO radius in r_s for a non-spinning hole

COMPARISON_RINGS_AU = {
    "earth_orbit_1au": 1.0,
    "neptune_orbit_30au": 30.07,
    "voyager_light_day_173au": 173.14,
}

# Rig v6 Phase 2 + D6: jets and dust torus only on the pinned active
# objects. Dormant black holes and Sgr A* get no jets, however good
# they would look. Mirrors sim_core.spec_schema.ACTIVE_JET_BLACK_HOLES;
# kept local so this verifier stays dependency-free.
ACTIVE_JET_BLACK_HOLES = ("M87*", "TON 618")
_JET_NAME_ALIASES = {
    "m87*": "M87*", "m87": "M87*", "messier 87*": "M87*",
    "ton 618": "TON 618", "ton618": "TON 618",
}


def normalize_black_hole_name(name: str) -> str:
    text = " ".join(str(name).strip().split())
    return _JET_NAME_ALIASES.get(text.lower(), text)


def check_jets_request(names, field: str = "black_hole_jets") -> list[str]:
    """Errors for a jets/dust-torus name list. Empty means allowed."""
    errors: list[str] = []
    for name in names or []:
        if normalize_black_hole_name(name) not in ACTIVE_JET_BLACK_HOLES:
            errors.append(
                f"{field} names {name!r}: jets and dust torus are only "
                f"allowed on the pinned active black holes "
                f"{list(ACTIVE_JET_BLACK_HOLES)} (Rig v6 D6); dormant "
                "black holes and Sgr A* get no jets")
    return errors


def schwarzschild_radius_km(mass_msun: float) -> float:
    """Horizon radius r_s = 2GM/c^2 in km. One Sun gives 2.953 km."""
    if mass_msun <= 0:
        raise ValueError("mass_msun must be positive")
    return 2.0 * G_SI * mass_msun * MSUN_KG / (C_SI ** 2) / 1000.0


def shadow_radius_km(mass_msun: float) -> float:
    """Apparent shadow radius, 2.598 r_s, matching EHT definitions."""
    return SHADOW_FACTOR * schwarzschild_radius_km(mass_msun)


def isco_radius_km(mass_msun: float) -> float:
    """Innermost stable circular orbit radius, 3 r_s (non-spinning)."""
    return ISCO_FACTOR * schwarzschild_radius_km(mass_msun)


def comparison_rings(record: dict) -> dict:
    """Which Solar System rings fit inside the shadow radius.

    True means the ring radius is smaller than the shadow radius, so
    the whole orbit fits inside the black disc on screen.
    """
    shadow_au = shadow_radius_km(float(record["mass_msun"])) / AU_KM
    return {
        name: shadow_au > ring_au
        for name, ring_au in COMPARISON_RINGS_AU.items()
    }


def bh_report(record: dict) -> dict:
    """Full truth numbers for one pinned black hole record."""
    mass = float(record["mass_msun"])
    rs = schwarzschild_radius_km(mass)
    shadow = shadow_radius_km(mass)
    report = {
        "name": record.get("name", "?"),
        "mass_msun": mass,
        "rs_km": rs,
        "shadow_radius_km": shadow,
        "shadow_radius_au": shadow / AU_KM,
        "isco_radius_km": isco_radius_km(mass),
        "rings_inside_shadow": comparison_rings(record),
    }
    rng = record.get("mass_range_msun")
    if rng:
        report["shadow_radius_au_range"] = [
            shadow_radius_km(float(rng[0])) / AU_KM,
            shadow_radius_km(float(rng[1])) / AU_KM,
        ]
    return report


def check_bh_record(record: dict) -> list[str]:
    """Errors for one record. Empty list means the record passes."""
    errors: list[str] = []
    name = record.get("name", "<unnamed>")
    if not record.get("name"):
        errors.append("record missing name")
    if not record.get("citation"):
        errors.append(f"{name}: missing citation")
    mass = record.get("mass_msun")
    if mass is None or float(mass) <= 0:
        errors.append(f"{name}: mass_msun must be positive")
        return errors
    mass = float(mass)
    rng = record.get("mass_range_msun")
    if rng is not None:
        lo, hi = float(rng[0]), float(rng[1])
        if not lo < hi:
            errors.append(f"{name}: mass range not ascending")
        if not lo <= mass <= hi:
            errors.append(f"{name}: mass_msun {mass:g} outside range {lo:g} to {hi:g}")
        text = (record.get("display_range_text") or "").lower()
        if "about" not in text and "to" not in text:
            errors.append(
                f"{name}: range record needs about/to wording in display_range_text")
    # Shadow must exceed horizon and sit inside ISCO ordering.
    rs = schwarzschild_radius_km(mass)
    if not rs < shadow_radius_km(mass) < isco_radius_km(mass):
        errors.append(f"{name}: radius ordering r_s < shadow < ISCO broken")
    # Phase 2 jets guard on the pinned record itself: a record that
    # claims jets/dust_torus must be a pinned active object, cited.
    for field in ("jets", "dust_torus"):
        if record.get(field):
            errors.extend(check_jets_request([name], field=field))
            if not record.get("citation"):
                errors.append(f"{name}: {field} claimed without a citation")
    return errors


_BH_BODY_NAMES = {
    "black hole", "ton 618", "ton618", "m87*", "m87", "sgr a*",
    "gaia bh1", "gaia bh2", "gaia bh3", "cygnus x-1",
}


def spec_has_black_hole(spec) -> bool:
    """Any BH actor/body/parent in the spec, not only ladders."""
    for actor in getattr(spec, "actors", []) or []:
        if getattr(actor, "kind", "") in ("kerr_black_hole", "zoom_ladder",
                                          "well_grid", "star_orbits",
                                          "torn_star", "repeat_bites"):
            return True
        if any(getattr(b, "look", "") == "black_hole"
               for b in getattr(actor, "bodies", None) or []):
            return True
        if getattr(actor, "kind", "") == "scale_journey" and \
                getattr(actor, "ladder", "") == "black_holes":
            return True
        td = getattr(actor, "tidal_disruption", None)
        if td is not None and getattr(td, "bh_body", None):
            return True
        if getattr(actor, "capture", None) is not None:
            return True
        names = []
        for body in getattr(actor, "bodies", []) or []:
            names.append(body.get("name") if isinstance(body, dict)
                         else getattr(body, "name", body))
        names += [getattr(actor, "parent_body", None),
                  getattr(actor, "hero", None)]
        for name in names:
            if name and str(name).strip().lower() in _BH_BODY_NAMES:
                return True
    return False


def verify_baked_bh_truth(
    out_dir: Path | str,
    pinned_records: list[dict],
    *,
    rel_tol: float = 0.05,
) -> list[str]:
    """Validate baked truth_frames.npz and screen_anchors.json BH radii.

    Checks actual baked black-hole masses/radii in ``truth_frames.npz`` against
    pinned ``scale_ladders_pinned.json`` records (mass_msun / mass_range_msun
    and derived shadow/Schwarzschild radii) and verifies BH entries in
    ``screen_anchors.json`` carry valid positive radii when in frame.
    """
    import numpy as np

    out = Path(out_dir)
    errors: list[str] = []
    by_name: dict[str, dict] = {}
    for rec in pinned_records:
        raw_name = str(rec.get("name") or "").strip()
        if raw_name:
            by_name[raw_name.lower()] = rec
            norm = normalize_black_hole_name(raw_name).lower()
            by_name[norm] = rec

    truth_npz = out / "truth_frames.npz"
    if truth_npz.is_file():
        with np.load(truth_npz, allow_pickle=False) as z:
            files = set(z.files)
            # 1) Scale-ladder baked names + sizes (sizes are mass_msun for BH ladders).
            for key in sorted(files):
                if not key.endswith("_names"):
                    continue
                sizes_key = key[:-6] + "_sizes"
                if sizes_key not in files:
                    continue
                names = [str(v) for v in z[key].tolist()]
                sizes = np.asarray(z[sizes_key], dtype=float).ravel()
                if len(names) != len(sizes):
                    errors.append(
                        f"truth_frames.npz {key}/{sizes_key} length mismatch "
                        f"({len(names)} vs {len(sizes)})"
                    )
                    continue
                for name, baked_val in zip(names, sizes):
                    rec = by_name.get(name.strip().lower()) or by_name.get(
                        normalize_black_hole_name(name).lower()
                    )
                    if rec is None:
                        continue
                    baked_shadow = shadow_radius_km(float(baked_val)) if baked_val > 0 else 0.0
                    if baked_val <= 0 or not math.isfinite(baked_val):
                        errors.append(
                            f"truth_frames.npz {name}: non-positive baked mass/size {baked_val}"
                        )
                        continue
                    rng = rec.get("mass_range_msun")
                    if rng is not None:
                        lo, hi = float(rng[0]), float(rng[1])
                        if not (lo * (1.0 - rel_tol) <= baked_val <= hi * (1.0 + rel_tol)):
                            errors.append(
                                f"truth_frames.npz {name}: baked mass {baked_val:g} Msun "
                                f"(shadow {baked_shadow:.3g} km) outside pinned range "
                                f"[{lo:g}, {hi:g}] Msun"
                            )
                    else:
                        expected = float(rec["mass_msun"])
                        exp_shadow = shadow_radius_km(expected)
                        if abs(baked_shadow - exp_shadow) / max(exp_shadow, 1e-9) > rel_tol:
                            errors.append(
                                f"truth_frames.npz {name}: baked shadow radius "
                                f"{baked_shadow:.4g} km differs from pinned "
                                f"{exp_shadow:.4g} km (>{rel_tol:.0%})"
                            )

            # 2) Explicit baked shadow / Schwarzschild radius arrays if present.
            for rkey, fn, label in (
                ("bh_shadow_radius_km", shadow_radius_km, "shadow radius"),
                ("shadow_radius_km", shadow_radius_km, "shadow radius"),
                ("bh_rs_km", schwarzschild_radius_km, "Schwarzschild r_s"),
                ("r_s_km", schwarzschild_radius_km, "Schwarzschild r_s"),
            ):
                if rkey not in files:
                    continue
                vals = np.asarray(z[rkey], dtype=float).ravel()
                if vals.size == 0:
                    continue
                # Match against bh_name if stored, else against matching pinned mass.
                bh_names = []
                for nk in ("bh_names", "bh_name", "actor_ladder_names"):
                    if nk in files:
                        raw_n = z[nk]
                        bh_names = (
                            [str(raw_n.item())]
                            if raw_n.ndim == 0
                            else [str(v) for v in raw_n.tolist()]
                        )
                        break
                if bh_names and len(bh_names) == vals.size:
                    pairs = list(zip(bh_names, vals))
                elif bh_names and vals.size == 1:
                    pairs = [(bh_names[-1], float(vals[0]))]
                else:
                    pairs = []
                for bname, baked_r in pairs:
                    rec = by_name.get(bname.strip().lower()) or by_name.get(
                        normalize_black_hole_name(bname).lower()
                    )
                    if rec is None:
                        continue
                    rng = rec.get("mass_range_msun")
                    if rng is not None:
                        lo_r, hi_r = fn(float(rng[0])), fn(float(rng[1]))
                        if not (lo_r * (1.0 - rel_tol) <= baked_r <= hi_r * (1.0 + rel_tol)):
                            errors.append(
                                f"truth_frames.npz {rkey} ({bname}): baked {label} "
                                f"{baked_r:.4g} km outside pinned [{lo_r:.4g}, {hi_r:.4g}] km"
                            )
                    else:
                        exp_r = fn(float(rec["mass_msun"]))
                        if abs(baked_r - exp_r) / max(exp_r, 1e-9) > rel_tol:
                            errors.append(
                                f"truth_frames.npz {rkey} ({bname}): baked {label} "
                                f"{baked_r:.4g} km != pinned {exp_r:.4g} km (>{rel_tol:.0%})"
                            )

            # 3) True-scale comparison ring check (< 0.1% ratio error, Rig v8 M1.1).
            if "comparison_ring_radii_au" in files:
                r_au = np.asarray(z["comparison_ring_radii_au"], dtype=float).ravel()
                if r_au.size != 2 or np.any(r_au <= 0.0) or not np.all(np.isfinite(r_au)):
                    errors.append(
                        f"truth_frames.npz comparison_ring_radii_au invalid: {r_au.tolist()}"
                    )
                else:
                    true_r = float(r_au[0] / r_au[1])
                    for ck in ("comparison_ring_radii_rg", "comparison_ring_drawn_radii"):
                        if ck not in files:
                            continue
                        cv = np.asarray(z[ck], dtype=float).ravel()
                        if cv.size != 2 or np.any(cv <= 0.0) or not np.all(np.isfinite(cv)):
                            errors.append(f"truth_frames.npz {ck} invalid: {cv.tolist()}")
                            continue
                        got_r = float(cv[0] / cv[1])
                        rel_e = abs(got_r - true_r) / true_r
                        if rel_e > 1e-3:
                            errors.append(
                                f"truth_frames.npz {ck} ratio {got_r:.6f} != true ratio "
                                f"{true_r:.6f} (rel_err={rel_e:.4%} > 0.10%)"
                            )

    anchors_path = out / "screen_anchors.json"
    if anchors_path.is_file():
        try:
            anchors_data = json.loads(anchors_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"screen_anchors.json unreadable: {exc}")
            return errors
        frames = anchors_data.get("frames") or []
        bh_seen = 0
        bad_r = 0
        for fr in frames:
            for aname, rec in (fr.get("anchors") or {}).items():
                if not isinstance(rec, dict):
                    continue
                low = aname.strip().lower()
                if low not in by_name and low not in _BH_BODY_NAMES:
                    continue
                bh_seen += 1
                if rec.get("in_frame", True):
                    r_px = float(rec.get("r_px") or 0.0)
                    if not math.isfinite(r_px) or r_px <= 0.0:
                        bad_r += 1
        if bh_seen > 0 and bad_r > 0:
            errors.append(
                f"screen_anchors.json: {bad_r}/{bh_seen} in-frame black-hole "
                "anchor samples have non-positive/non-finite r_px"
            )
    return errors


def verify_comparison_ring_rendered_ratio(
    img_rgb,
    expected_outer_px: float,
    expected_inner_px: float,
    *,
    expected_ratio: float | None = None,
    center_xy: tuple[float, float] | None = None,
    rel_tol: float = 1e-3,
) -> dict:
    """Gate check: rendered comparison-ring pixel-diameter ratio must stay < rel_tol (0.1%).

    Measures both ring pixel diameters directly from ``img_rgb`` (via
    ``sim_core.kerr_raytracer_mlx.measure_comparison_ring_pixels``) and checks
    against ``expected_ratio`` (default ``expected_outer_px / expected_inner_px``).
    """
    from sim_core.kerr_raytracer_mlx import measure_comparison_ring_pixels

    meas = measure_comparison_ring_pixels(
        img_rgb,
        expected_outer_px=float(expected_outer_px),
        expected_inner_px=float(expected_inner_px),
        center_xy=center_xy,
    )
    target_ratio = (
        float(expected_ratio)
        if expected_ratio is not None
        else float(expected_outer_px) / float(expected_inner_px)
    )
    rel_err = abs(float(meas["measured_ratio"]) - target_ratio) / max(target_ratio, 1e-12)
    errors: list[str] = []
    if rel_err >= float(rel_tol):
        errors.append(
            f"rendered comparison ring pixel diameter ratio {meas['measured_ratio']:.5f} "
            f"(D_out={meas['outer_diameter_px']:.3f} px / D_in={meas['inner_diameter_px']:.3f} px) "
            f"differs from expected {target_ratio:.5f} by {rel_err:.4%} (>= {rel_tol:.2%})"
        )
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "outer_diameter_px": float(meas["outer_diameter_px"]),
        "inner_diameter_px": float(meas["inner_diameter_px"]),
        "measured_ratio": float(meas["measured_ratio"]),
        "expected_ratio": target_ratio,
        "rel_error": rel_err,
        "rel_error_pct": rel_err * 100.0,
    }


def verify_drawn_comparison_ring(out_dir: Path) -> list[str]:
    """Measure the drawn true-scale rings on frame 0, when a film has them."""
    anchors = out_dir / "screen_anchors.json"
    frame = out_dir / "frames_3d" / "frame_0000.png"
    if not anchors.is_file() or not frame.is_file():
        return []  # not rendered yet, or frames already cleaned up
    frames = json.loads(anchors.read_text(encoding="utf-8")).get("frames") or [{}]
    radii = frames[0].get("comparison_ring_px")
    if not radii:
        return []
    import numpy as np
    from PIL import Image

    with Image.open(frame) as img:
        rgb = np.asarray(img.convert("RGB"))
    # Review gate: scale error at most 0.5 percent.
    return verify_comparison_ring_rendered_ratio(
        rgb, radii[0], radii[1], rel_tol=5e-3)["errors"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    spec_path_str: str | None = None
    out_dir_str: str | None = None
    if "--out-dir" in argv:
        idx = argv.index("--out-dir")
        out_dir_str = argv[idx + 1]
        argv = argv[:idx] + argv[idx + 2:]
    if "--spec" in argv:
        idx = argv.index("--spec")
        spec_path_str = argv[idx + 1]
        argv = argv[:idx] + argv[idx + 2:]
        from sim_core.spec_schema import load_spec
        spec = load_spec(spec_path_str)
        if not spec_has_black_hole(spec):
            print("FAIL: --spec has no black-hole actor",
                  file=sys.stderr)
            return 1
        jets = list(getattr(spec.look, "black_hole_jets", []) or [])
        torus = list(getattr(spec.look, "black_hole_dust_torus",
                             []) or [])
        errors = check_jets_request(jets) + check_jets_request(
            torus, field="black_hole_dust_torus")
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
    path = Path(argv[0]) if argv else (
        Path(__file__).resolve().parent.parent / "data" / "scale_ladders_pinned.json")
    data = json.loads(path.read_text())
    records = data.get("black_holes", [])
    errors: list[str] = []
    for rec in records:
        errors.extend(check_bh_record(rec))
        rep = bh_report(rec)
        rings = ",".join(k for k, v in rep["rings_inside_shadow"].items() if v)
        print(f"{rep['name']}: mass {rep['mass_msun']:.4g} Msun, "
              f"r_s {rep['rs_km']:.4g} km, "
              f"shadow {rep['shadow_radius_au']:.4g} AU radius, "
              f"rings inside: {rings or 'none'}")
    resolved_out: Path | None = None
    if out_dir_str:
        resolved_out = Path(out_dir_str)
    elif spec_path_str:
        cand = Path(spec_path_str).resolve().parent / "out"
        if (cand / "truth_frames.npz").is_file() or (cand / "screen_anchors.json").is_file():
            resolved_out = cand
    if resolved_out is not None:
        errors.extend(verify_baked_bh_truth(resolved_out, records))
        errors.extend(verify_drawn_comparison_ring(resolved_out))
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"PASS: {len(records)} black hole records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
