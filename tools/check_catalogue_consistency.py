"""Catalogue consistency gate (Rig v5 Phase 2).

Fails when two pinned files give different values for the same named
object and quantity. Shared objects are matched by an explicit alias
table, never by fuzzy name guessing. The termination shock range
must include the Voyager 2 crossing at 83.7 AU that its citation
names. Runs without Blender and without a render.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# cosmic local_group name -> ladder galaxy name, shared quantity.
SHARED_GALAXIES = {
    "SMC": ("Small Magellanic Cloud", "diameter_ly"),
    "Fornax": ("Fornax dwarf spheroidal", "diameter_ly"),
    "M87": ("M87", "diameter_ly"),
    "Milky Way": ("Milky Way", "diameter_ly"),
    "M31": ("M31 Andromeda", "diameter_ly"),
    "M33": ("M33 Triangulum", "diameter_ly"),
    "LMC": ("Large Magellanic Cloud", "diameter_ly"),
    "Segue 2": ("Segue 2", "diameter_ly"),
}
VOYAGER2_TS_AU = 83.7


LADDER_COUNTS = {"galaxies": 12, "black_holes": 12, "stars": 13,
                 "planets": 12, "moons": 12, "nebulae": 9}
LADDER_SIZE_KEY = {"galaxies": "size_ly", "black_holes": "mass_msun",
                   "stars": "radius_km", "planets": "diameter_km",
                   "moons": "diameter_km", "nebulae": "diameter_ly"}
RANGE_CENTRAL = {"mass_range_msun": "mass_msun",
                 "radius_range_rsun": "radius_rsun",
                 "radius_range_km": "radius_km",
                 "diameter_range_km": "diameter_km",
                 "diameter_core_range_ly": "size_ly"}
NEBULA_KINDS = {"planetary_nebula_shell",
                "supernova_remnant_filaments", "hii_emission_complex"}


def check_ladders(ladders: dict) -> list[str]:
    """Rig v7 P4 ladder invariants: counts, sort, ranges, units."""
    errors: list[str] = []
    for ladder, count in LADDER_COUNTS.items():
        rungs = ladders.get(ladder) or []
        if len(rungs) != count:
            errors.append(f"{ladder}: {len(rungs)} rungs, want {count}")
            continue
        size_key = LADDER_SIZE_KEY[ladder]
        sizes = [float(r[size_key]) for r in rungs]
        if sizes != sorted(sizes):
            errors.append(f"{ladder}: rungs not sorted by {size_key}")
        homes = [r["name"] for r in rungs if r.get("is_home")]
        if len(homes) != 1:
            errors.append(f"{ladder}: home rungs {homes}, want one")
        for rung in rungs:
            name = rung.get("name", "?")
            if not str(rung.get("citation") or "").strip():
                errors.append(f"{ladder}/{name}: missing citation")
            display = str(rung.get("display_range_text") or "")
            if ladder in ("planets", "moons") and "km" not in display:
                errors.append(f"{ladder}/{name}: display lacks km unit")
            if ladder in ("galaxies", "nebulae") and "ly" not in display:
                errors.append(f"{ladder}/{name}: display lacks ly unit")
            for range_key, central_key in RANGE_CENTRAL.items():
                raw = rung.get(range_key)
                if raw is None:
                    continue
                lo, hi = float(raw[0]), float(raw[1])
                if not 0.0 < lo < hi:
                    errors.append(
                        f"{ladder}/{name}: {range_key} {raw} invalid")
                central = rung.get(central_key)
                if central is not None and not lo <= float(central) <= hi:
                    errors.append(
                        f"{ladder}/{name}: {central_key} {central} "
                        f"outside {range_key} {raw}")
            if rung.get("disputed") and not str(
                    rung.get("disputed_citation") or "").strip():
                errors.append(
                    f"{ladder}/{name}: disputed without citation")
            if ladder == "nebulae" and rung.get("morphology") \
                    not in NEBULA_KINDS:
                errors.append(
                    f"nebulae/{name}: morphology "
                    f"{rung.get('morphology')!r} not a nebula class")
    ic = next((r for r in ladders.get("galaxies", [])
               if r.get("name") == "IC 1101"), None)
    if ic is None:
        errors.append("galaxies: IC 1101 missing")
    else:
        if float(ic["size_ly"]) != 475000.0:
            errors.append("IC 1101: sort size must be stellar 475,000 ly")
        if [float(v) for v in ic["diameter_core_range_ly"]] != \
                [400000.0, 550000.0]:
            errors.append("IC 1101: stellar range must be 400k-550k ly")
        if float((ic.get("rejected_value") or {}).get("size_ly", 0)) \
                != 3000000.0:
            errors.append("IC 1101: rejected 3,000,000 ly not logged")
    return errors


def check(cosmic: dict, ladders: dict, tol: float = 0.0) -> list[str]:
    errors: list[str] = check_ladders(ladders)
    local = {r["name"]: r for r in cosmic.get("local_group", [])}
    gal = {r["name"]: r for r in ladders.get("galaxies", [])}
    for cname, (lname, key) in SHARED_GALAXIES.items():
        if cname not in local or lname not in gal:
            continue
        a, b = local[cname].get(key), gal[lname].get(key)
        if a is None or b is None:
            errors.append(f"{cname}/{lname}: missing {key} on one side")
            continue
        if abs(float(a) - float(b)) > tol:
            errors.append(
                f"{cname} vs {lname}: {key} {a} != {b} (tol {tol})")
    helio = (cosmic.get("structures") or {}).get("heliosphere") or {}
    rng = helio.get("termination_shock_au") or {}
    lo, hi = rng.get("min"), rng.get("max")
    if lo is None or hi is None or not (float(lo) <= VOYAGER2_TS_AU <= float(hi)):
        errors.append(
            f"termination shock range {rng} excludes the Voyager 2 "
            f"crossing at {VOYAGER2_TS_AU} AU it cites")
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cosmic", type=Path,
                    default=REPO_ROOT / "data/cosmic_structures_pinned.json")
    ap.add_argument("--ladders", type=Path,
                    default=REPO_ROOT / "data/scale_ladders_pinned.json")
    args = ap.parse_args(argv)
    cosmic = json.loads(args.cosmic.read_text(encoding="utf-8"))
    ladders = json.loads(args.ladders.read_text(encoding="utf-8"))
    errors = check(cosmic, ladders)
    for e in errors:
        print(f"ERROR {e}")
    if errors:
        print(f"Catalogue consistency FAIL: {len(errors)} error(s)")
        return 1
    print("Catalogue consistency PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
