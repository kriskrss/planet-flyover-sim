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


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--spec" in argv:
        idx = argv.index("--spec")
        spec_path = argv[idx + 1]
        argv = argv[:idx] + argv[idx + 2:]
        from sim_core.spec_schema import load_spec
        spec = load_spec(spec_path)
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
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"PASS: {len(records)} black hole records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
