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


def check(cosmic: dict, ladders: dict, tol: float = 0.0) -> list[str]:
    errors: list[str] = []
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
