#!/usr/bin/env python3
"""Pin a new object record for the news-peg fast lane (Rig v3 F5.1).

Fetches orbital elements or identity data once, writes an immutable
JSON record under data/pinned/, registers its SHA-256 in
data/checksums.sha256, and appends a source line to data/SOURCES.md.
Re-running for the same object replaces its checksum line and does
not duplicate the source line.

Modes:
  --sbdb DESIGNATION    JPL Small-Body Database elements (network)
  --horizons-id ID      JPL Horizons object data (network)
  --paper-json FILE     local record from a paper or release (offline)

Network failure prints a plain error, exits 2, and writes nothing:
all fetching finishes before any file is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
TIMEOUT_SEC = 30


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug or "object"


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "planet-flyover-sim pin_object"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_sbdb(designation: str) -> dict[str, Any]:
    """SBDB record with orbital elements for one designation."""
    query = urllib.parse.urlencode({"sstr": designation, "full-prec": "true"})
    payload = _fetch_json(f"{SBDB_URL}?{query}")
    if "object" not in payload:
        raise ValueError(f"SBDB has no object matching {designation!r}")
    obj = payload["object"]
    orbit = payload.get("orbit", {})
    elements = {e["name"]: e.get("value") for e in orbit.get("elements", [])}
    return {
        "name": obj.get("fullname") or designation,
        "designation": obj.get("des") or designation,
        "kind": obj.get("kind"),
        "source": "NASA JPL Small-Body Database",
        "source_url": f"{SBDB_URL}?sstr={urllib.parse.quote(designation)}",
        "epoch_jd": orbit.get("epoch"),
        "elements": elements,
        "raw_orbit": orbit,
    }


def fetch_horizons(horizons_id: str) -> dict[str, Any]:
    """Horizons object-data record for a spacecraft or body id."""
    query = urllib.parse.urlencode(
        {
            "format": "json",
            "COMMAND": f"'{horizons_id}'",
            "OBJ_DATA": "'YES'",
            "MAKE_EPHEM": "'NO'",
        }
    )
    payload = _fetch_json(f"{HORIZONS_URL}?{query}")
    result = str(payload.get("result", "")).strip()
    if not result or "No matches found" in result:
        raise ValueError(f"Horizons has no object matching {horizons_id!r}")
    first = result.splitlines()[0].strip()
    return {
        "name": first or horizons_id,
        "designation": horizons_id,
        "source": "NASA JPL Horizons",
        "source_url": f"{HORIZONS_URL}?{query}",
        "object_data_text": result,
    }


def parse_horizons_vectors(text: str) -> list[dict[str, Any]]:
    """Parse a Horizons vector-table $$SOE..$$EOE block into rows.

    Each data line carries JD, calendar date, then X Y Z VX VY VZ in
    km and km/s. Returns [{jd_tdb, pos_km, vel_kms}] in the pinned
    trajectory format sim_core.trajectory reads. Text only, offline.
    """
    rows: list[dict[str, Any]] = []
    inside = False
    for line in str(text).splitlines():
        if "$$SOE" in line:
            inside = True
            continue
        if "$$EOE" in line:
            break
        if not inside:
            continue
        parts = line.replace(",", " ").split()
        try:
            jd = float(parts[0])
        except (IndexError, ValueError):
            continue
        nums: list[float] = []
        for tok in parts[1:]:
            try:
                nums.append(float(tok))
            except ValueError:
                continue
        if len(nums) < 6:
            continue
        rows.append({"jd_tdb": jd, "pos_km": nums[0:3], "vel_kms": nums[3:6]})
    if len(rows) < 2:
        raise ValueError("Horizons vector block holds fewer than 2 states")
    return rows


def fetch_horizons_state_vectors(horizons_id: str, start: str, stop: str,
                                 step: str) -> dict[str, Any]:
    """Horizons state vectors (network) in pinned trajectory format."""
    query = urllib.parse.urlencode({
        "format": "json",
        "COMMAND": f"'{horizons_id}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'500@0'",
        "START_TIME": f"'{start}'",
        "STOP_TIME": f"'{stop}'",
        "STEP_SIZE": f"'{step}'",
        "VEC_TABLE": "'2'",
        "CSV_FORMAT": "'YES'",
    })
    payload = _fetch_json(f"{HORIZONS_URL}?{query}")
    result = str(payload.get("result", ""))
    if "No matches found" in result or "$$SOE" not in result:
        raise ValueError(f"Horizons returned no vectors for {horizons_id!r}")
    return {
        "name": f"Horizons state vectors {horizons_id}",
        "designation": horizons_id,
        "source": "NASA JPL Horizons",
        "source_url": f"{HORIZONS_URL}?{query}",
        "rows": parse_horizons_vectors(result),
    }


def load_paper_record(path: Path) -> dict[str, Any]:
    """Validate a local paper/release record. Works offline."""
    record = json.loads(Path(path).read_text())
    if not isinstance(record, dict):
        raise ValueError("paper record must be a JSON object")
    if not str(record.get("name", "")).strip():
        raise ValueError("paper record requires a name")
    if not str(record.get("source", "")).strip() and not str(
        record.get("citation", "")
    ).strip():
        raise ValueError("paper record requires source or citation")
    if not any(k in record for k in ("elements", "values", "rows")):
        raise ValueError("paper record requires one of: elements, values, rows")
    record.setdefault("source", record.get("citation"))
    return record


def _update_checksums(checksums_path: Path, pinned_file: Path) -> None:
    digest = hashlib.sha256(pinned_file.read_bytes()).hexdigest()
    try:
        rel = pinned_file.resolve().relative_to(checksums_path.parent.resolve())
        entry_path = rel.as_posix()
    except ValueError:
        entry_path = pinned_file.name
    lines = []
    if checksums_path.exists():
        lines = [
            ln
            for ln in checksums_path.read_text().splitlines()
            if ln.strip() and not ln.rstrip().endswith(f"  {entry_path}")
        ]
    lines.append(f"{digest}  {entry_path}")
    checksums_path.write_text("\n".join(lines) + "\n")


def _append_source(sources_path: Path, record: dict[str, Any], pinned_file: Path) -> None:
    marker = f"pinned/{pinned_file.name}"
    existing = sources_path.read_text() if sources_path.exists() else ""
    if marker in existing:
        return
    line = (
        f"- `{marker}`: {record.get('name')} pinned {date.today().isoformat()} "
        f"from {record.get('source')} ({record.get('source_url', 'local record')}).\n"
    )
    with sources_path.open("a") as fh:
        if existing and not existing.endswith("\n"):
            fh.write("\n")
        fh.write(line)


def pin_record(
    record: dict[str, Any],
    out_dir: Path,
    data_dir: Path | None = None,
) -> Path:
    """Write the pinned JSON and register checksum and source. Idempotent."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record.setdefault("pinned_on", date.today().isoformat())
    pinned_file = out_dir / f"{slugify(record.get('designation') or record['name'])}.json"
    tmp = pinned_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(pinned_file)
    data = Path(data_dir) if data_dir else REPO_ROOT / "data"
    _update_checksums(data / "checksums.sha256", pinned_file)
    _append_source(data / "SOURCES.md", record, pinned_file)
    return pinned_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sbdb", metavar="DESIGNATION")
    group.add_argument("--horizons-id", metavar="ID")
    group.add_argument("--horizons-vectors", metavar="ID",
                       help="pin Horizons state vectors, needs --start/--stop/--step")
    group.add_argument("--paper-json", metavar="FILE")
    parser.add_argument("--start", default=None)
    parser.add_argument("--stop", default=None)
    parser.add_argument("--step", default="1d")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "pinned"))
    args = parser.parse_args(argv)
    try:
        if args.sbdb:
            record = fetch_sbdb(args.sbdb)
        elif args.horizons_vectors:
            if not args.start or not args.stop:
                print("pin_object: --horizons-vectors needs --start and --stop",
                      file=sys.stderr)
                return 2
            record = fetch_horizons_state_vectors(
                args.horizons_vectors, args.start, args.stop, args.step)
        elif args.horizons_id:
            record = fetch_horizons(args.horizons_id)
        else:
            record = load_paper_record(Path(args.paper_json))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"pin_object: network fetch failed, nothing written: {exc}", file=sys.stderr)
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"pin_object: {exc}", file=sys.stderr)
        return 2
    pinned = pin_record(record, Path(args.out_dir))
    print(f"pinned {record.get('name')} -> {pinned}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
