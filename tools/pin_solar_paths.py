"""Pin real dated places of Voyager 1 and the planets: data/solar_paths_pinned.json.

Usage: python -m tools.pin_solar_paths

Asks NASA/JPL Horizons for Sun-centred places and speeds (ecliptic of J2000, AU and
AU a day). The rows are close together around the flybys and far apart on the long
cruise; sim_core.solar_paths joins them with a smooth curve that uses the speeds.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
SUN, EARTH = "500@10", "500@399"
END = "2027-01-01"
VOYAGER = (("1977-09-05 14:00", "1977-10-05", "1d"), ("1977-10-05", "1979-02-20", "8d"),
           ("1979-02-20", "1979-03-20", "8h"), ("1979-03-20", "1980-11-01", "8d"),
           ("1980-11-01", "1980-11-26", "8h"), ("1980-11-26", "1981-01-10", "3d"),
           ("1981-01-10", END, "120d"), ("2026-12-01", END, "1d"))
# Horizons number, years for one lap, first date (one lap before launch), step.
PLANETS = {"Earth": ("399", 1.0000, "1976-08-01", "16d"),
           "Mars": ("4", 1.8809, "1975-09-01", "30d"),
           "Jupiter": ("5", 11.862, "1965-09-01", "180d"),
           "Saturn": ("6", 29.457, "1948-01-01", "400d"),
           "Uranus": ("7", 84.02, "1893-06-01", "1200d"),
           "Neptune": ("8", 164.8, "1812-06-01", "2400d")}


def rows(target: str, start: str, stop: str, step: str, centre: str = SUN) -> list[list[float]]:
    ask = {"format": "text", "COMMAND": f"'{target}'", "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'",
           "EPHEM_TYPE": "'VECTORS'", "CENTER": f"'{centre}'", "START_TIME": f"'{start}'",
           "STOP_TIME": f"'{stop}'", "STEP_SIZE": f"'{step}'", "VEC_TABLE": "'2'",
           "CSV_FORMAT": "'YES'", "REF_PLANE": "'ECLIPTIC'", "OUT_UNITS": "'AU-D'"}
    request = urllib.request.Request(f"{URL}?{urllib.parse.urlencode(ask)}",
                                     headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        text = answer.read().decode()
    if "$$SOE" not in text:
        raise SystemExit(f"Horizons gave no table for {target}:\n{text[-600:]}")
    out = []
    for line in text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        c = [v.strip() for v in line.split(",")]
        out.append([round(float(c[0]), 4), *(round(float(v), 7) for v in c[2:5]),
                    *(round(float(v), 9) for v in c[5:8])])
    return out


def main() -> None:
    legs = [r for leg in VOYAGER for r in rows("-31", *leg)]
    bodies = {"Voyager 1": {"rows": sorted({r[0]: r for r in legs}.values())}}
    for name, (number, lap, start, step) in PLANETS.items():
        got = rows(number, start, END, step) + rows(number, "2026-12-30", END, "1d")
        bodies[name] = {"lap_years": lap, "rows": sorted({r[0]: r for r in got}.values())}
    out = {"source": f"NASA/JPL Horizons, {URL}", "read": "2026-12-24",
           "frame": "Sun-centred, ecliptic J2000, AU and AU per day, TDB",
           "columns": ["julian_day", "x", "y", "z", "vx", "vy", "vz"],
           "solution": "Voyager_1_ST+refit2022_m. Before 1981 JPL calls the path a rough, "
                       "mission-design one; after that it is a 2022 refit of real tracking.",
           "bodies": bodies}
    dest = Path("data/solar_paths_pinned.json")
    dest.write_text(json.dumps(out, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    from tools.pin_object import _update_checksums

    _update_checksums(Path("data/checksums.sha256"), dest)
    print(dest, dest.stat().st_size, {k: len(v["rows"]) for k, v in bodies.items()})


if __name__ == "__main__":
    main()
