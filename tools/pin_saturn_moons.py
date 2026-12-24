"""Pin JPL's mean orbits of every moon of Saturn: data/saturn_moons_pinned.json.

Usage: python -m tools.pin_saturn_moons <saved copy of ssd.jpl.nasa.gov/sats/elem/>

Orbits come in three frames. All are turned into one: the ecliptic of J2000,
with angles from the equinox. An inclination above 90 degrees means the moon
goes around the opposite way to Saturn's own path around the Sun.
"""
from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

URL = "https://ssd.jpl.nasa.gov/sats/elem/"
CONFIRMED = 293  # JPL discovery list and NASA's Saturn moons page, read Dec 24, 2026
OBLIQUITY = math.radians(23.4392911)
SATURN_POLE = (40.6, 83.5)  # right ascension, declination
TO_ECLIPTIC = np.array([[1, 0, 0],
                        [0, math.cos(OBLIQUITY), math.sin(OBLIQUITY)],
                        [0, -math.sin(OBLIQUITY), math.cos(OBLIQUITY)]])


def plane(ra: float, dec: float) -> np.ndarray:
    """Columns: the plane's node on the equator, 90 degrees along, and its pole."""
    a, d = math.radians(ra), math.radians(dec)
    pole = np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])
    node = np.array([-math.sin(a), math.cos(a), 0.0])
    return np.stack([node, np.cross(pole, node), pole], axis=1)


def to_ecliptic(incl: float, node: float, peri: float, frame: np.ndarray
                ) -> tuple[float, float, float]:
    i, n, w = (math.radians(v) for v in (incl, node, peri))
    line = np.array([math.cos(n), math.sin(n), 0.0])
    pole = np.array([math.sin(i) * math.sin(n), -math.sin(i) * math.cos(n), math.cos(i)])
    near = math.cos(w) * line + math.sin(w) * np.cross(pole, line)
    pole, near = TO_ECLIPTIC @ frame @ pole, TO_ECLIPTIC @ frame @ near
    n2 = math.atan2(pole[0], -pole[1])
    line = np.array([math.cos(n2), math.sin(n2), 0.0])
    w2 = math.atan2(near @ np.cross(pole, line), near @ line)
    return (math.degrees(math.acos(np.clip(pole[2], -1, 1))),
            math.degrees(n2) % 360.0, math.degrees(w2) % 360.0)


def main(path: str) -> None:
    text = Path(path).read_text(errors="replace")
    rows = [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
             for c in re.findall(r"<t[hd].*?</t[hd]>", r, re.S | re.I)]
            for r in re.findall(r"<tr.*?</tr>", text, re.S | re.I)]
    moons = []
    for r in rows:
        if len(r) < 20 or r[1] != "Saturn":
            continue
        a, e, w, mean, i, n, p = (float(v) for v in r[7:14])
        if r[5] != "ecliptic":
            pole = (float(r[16]), float(r[17])) if r[16] else SATURN_POLE
            i, n, w = to_ecliptic(i, n, w, plane(*pole))
        moons.append({"name": r[2].replace("_", " "), "a_km": a, "e": e,
                      "incl": round(i, 3), "node": round(n, 3), "peri": round(w, 3),
                      "mean": mean, "days": p, "solution": r[4]})
    pole = TO_ECLIPTIC @ plane(*SATURN_POLE)[:, 2]
    out = {"source": f"NASA/JPL Solar System Dynamics, Planetary Satellite Mean Elements, {URL}",
           "read": "2026-12-24", "frame": "ecliptic J2000", "confirmed_total": CONFIRMED,
           "confirmed_source": "https://ssd.jpl.nasa.gov/sats/discovery.html and "
                               "https://science.nasa.gov/saturn/moons/",
           "axis_deg": [round(math.degrees(math.acos(pole[2])), 3),
                        round(math.degrees(math.atan2(pole[0], -pole[1])), 3)],
           "moons": moons}
    dest = Path("data/saturn_moons_pinned.json")
    dest.write_text(json.dumps(out, indent=0) + "\n")
    from tools.pin_object import _update_checksums

    _update_checksums(Path("data/checksums.sha256"), dest)
    print(dest, len(moons), "moons,", sum(m["incl"] > 90 for m in moons), "backward, axis",
          out["axis_deg"])


if __name__ == "__main__":
    main(sys.argv[1])
