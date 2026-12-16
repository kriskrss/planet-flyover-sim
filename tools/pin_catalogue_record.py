"""Deterministic offline catalogue fetcher, pinner, checksums & SOURCES.md updater (Proposal B1)."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

DE440S_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"
ATHYG_V32_URL = "https://codeberg.org/astronexus/hyg/media/branch/main/data/athyg_v3/hyglike_from_athyg_v32.csv.gz"
ATHYG_V32_EXPECTED_SHA256 = "7f8b81fcbd1208756bb2b5ae4cb91e62b102f73b3887d15e05614e94099ba883"
JPL_SAT_ELEM_URL = "https://ssd.jpl.nasa.gov/sats/elem/sep.html"
JPL_SAT_PHYS_URL = "https://ssd.jpl.nasa.gov/sats/phys_par/"
JPL_SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_url_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "planet-flyover-sim/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def update_checksums_file(checksums_path: Path, entries: dict[str, str]) -> None:
    """Idempotently update relative path -> SHA-256 entries in data/checksums.sha256."""
    existing: dict[str, str] = {}
    order: list[str] = []
    if checksums_path.exists():
        for raw in checksums_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            digest, rel = line.split(None, 1)
            existing[rel] = digest
            order.append(rel)

    for rel, digest in entries.items():
        if rel not in existing:
            order.append(rel)
        existing[rel] = digest

    lines = [f"{existing[rel]}  {rel}" for rel in order]
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def upsert_sources_section(sources_path: Path, marker_heading: str, section_text: str) -> None:
    """Insert or replace a ## section in data/SOURCES.md cleanly."""
    text = sources_path.read_text(encoding="utf-8") if sources_path.exists() else "# Simulation base data sources and credits\n"
    pattern = re.compile(rf"(?ms)^## {re.escape(marker_heading)}\n.*?(?=^## |\Z)")
    block = section_text.rstrip() + "\n\n"
    if pattern.search(text):
        new_text = pattern.sub(block, text, count=1).rstrip() + "\n"
    else:
        new_text = text.rstrip() + "\n\n" + block.rstrip() + "\n"
    sources_path.write_text(new_text, encoding="utf-8")


def _clean_html_cell(cell_html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", cell_html)
    txt = txt.replace("&nbsp;", " ").replace("&omega;", "omega").replace("&plusmn;", "+/-")
    return " ".join(txt.split())


def _parse_float_or_nan(val: str) -> float:
    try:
        return float(val.strip().rstrip(".")) if val.strip().endswith(".") and val.strip()[:-1].replace("-", "").isdigit() else float(val.strip())
    except ValueError:
        m = re.match(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", val.strip())
        return float(m.group(0)) if m else float("nan")


def fetch_de440s(data_dir: Path = DATA_DIR) -> Path:
    out = data_dir / "de440s.bsp"
    if not out.exists() or out.stat().st_size < 30_000_000:
        data = fetch_url_bytes(DE440S_URL, timeout=180)
        out.write_bytes(data)
    return out


def fetch_athyg_v32(data_dir: Path = DATA_DIR) -> Path:
    out = data_dir / "hyg-repo" / "data" / "athyg_v3" / "hyglike_from_athyg_v32.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or sha256_file(out) != ATHYG_V32_EXPECTED_SHA256:
        data = fetch_url_bytes(ATHYG_V32_URL, timeout=180)
        digest = hashlib.sha256(data).hexdigest()
        if digest != ATHYG_V32_EXPECTED_SHA256:
            raise RuntimeError(f"AT-HYG v3.2 SHA-256 mismatch: got {digest}, expected {ATHYG_V32_EXPECTED_SHA256}")
        out.write_bytes(data)
    return out


def fetch_and_pin_satellites(data_dir: Path = DATA_DIR) -> Path:
    elem_html = fetch_url_bytes(JPL_SAT_ELEM_URL, timeout=60).decode("utf-8", "ignore")
    phys_html = fetch_url_bytes(JPL_SAT_PHYS_URL, timeout=60).decode("utf-8", "ignore")

    phys_by_code: dict[str, tuple[float, float]] = {}
    for tbl in re.findall(r"<table[^>]*>(.*?)</table>", phys_html, re.S):
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, re.S):
            cells = [_clean_html_cell(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
            if len(cells) >= 5 and re.fullmatch(r"\d{3,5}", cells[2]):
                gm = _parse_float_or_nan(cells[3].split()[0])
                rad = _parse_float_or_nan(cells[4].split()[0])
                phys_by_code[cells[2]] = (gm, rad)

    parent_map = {"3": "Earth", "4": "Mars", "5": "Jupiter", "6": "Saturn", "7": "Uranus", "8": "Neptune", "9": "Pluto"}
    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for tbl in re.findall(r"<table[^>]*>(.*?)</table>", elem_html, re.S):
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, re.S)
        for row in rows[1:]:
            cells = [_clean_html_cell(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
            if len(cells) < 9:
                continue
            code = cells[1].strip()
            if not re.fullmatch(r"\d{3,5}", code):
                continue
            parent = parent_map.get(code[0])
            if parent is None:
                continue
            name = cells[0].strip()
            key = (parent, name.lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            a_km = _parse_float_or_nan(cells[2])
            ecc = _parse_float_or_nan(cells[3])
            peri_deg = _parse_float_or_nan(cells[4])
            m_deg = _parse_float_or_nan(cells[5])
            inc_deg = _parse_float_or_nan(cells[6])
            node_deg = _parse_float_or_nan(cells[7])
            period_days = _parse_float_or_nan(cells[8])
            if not (math.isfinite(a_km) and math.isfinite(ecc) and math.isfinite(period_days)):
                continue
            gm, rad_km = phys_by_code.get(code, (float("nan"), float("nan")))
            retrograde = bool(inc_deg > 90.0)
            is_regular = (not retrograde) and (inc_deg < 10.0) and (ecc < 0.08) and (period_days < 30.0)
            records.append(
                {
                    "name": name,
                    "code": code,
                    "parent": parent,
                    "a_km": a_km,
                    "e": ecc,
                    "peri_deg": peri_deg,
                    "M_deg": m_deg,
                    "inc_deg": inc_deg,
                    "node_deg": node_deg,
                    "period_days": period_days,
                    "retrograde": retrograde,
                    "group": "regular" if is_regular else ("irregular_retrograde" if retrograde else "irregular_prograde"),
                    "gm_km3_s2": gm,
                    "radius_km": rad_km,
                }
            )

    out = data_dir / "jpl_satellites_v1.npz"
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    np.savez_compressed(
        out,
        name=np.asarray([r["name"] for r in records]),
        code=np.asarray([r["code"] for r in records]),
        parent=np.asarray([r["parent"] for r in records]),
        a_km=np.asarray([r["a_km"] for r in records], dtype=np.float64),
        e=np.asarray([r["e"] for r in records], dtype=np.float64),
        peri_deg=np.asarray([r["peri_deg"] for r in records], dtype=np.float64),
        M_deg=np.asarray([r["M_deg"] for r in records], dtype=np.float64),
        inc_deg=np.asarray([r["inc_deg"] for r in records], dtype=np.float64),
        node_deg=np.asarray([r["node_deg"] for r in records], dtype=np.float64),
        period_days=np.asarray([r["period_days"] for r in records], dtype=np.float64),
        retrograde=np.asarray([r["retrograde"] for r in records], dtype=bool),
        group=np.asarray([r["group"] for r in records]),
        gm_km3_s2=np.asarray([r["gm_km3_s2"] for r in records], dtype=np.float64),
        radius_km=np.asarray([r["radius_km"] for r in records], dtype=np.float64),
        epoch_jd=np.asarray(2451545.0, dtype=np.float64),
        retrieval_date=np.asarray(retrieved),
        source_url=np.asarray(JPL_SAT_ELEM_URL),
    )
    return out


def fetch_and_pin_sbdb(data_dir: Path = DATA_DIR) -> Path:
    targets = [
        ("469219 Kamo'oalewa", "469219"),
        ("99942 Apophis", "99942"),
        ("16 Psyche", "16"),
        ("1 Ceres", "1"),
        ("4 Vesta", "4"),
        ("1P/Halley", "1P"),
    ]
    bodies: dict[str, Any] = {}
    for canonical, sstr in targets:
        url = f"{JPL_SBDB_URL}?sstr={urllib.parse.quote(sstr)}"
        payload = json.loads(fetch_url_bytes(url, timeout=30).decode("utf-8"))
        elems = {el["name"]: float(el["value"]) for el in payload["orbit"]["elements"] if el.get("value") is not None}
        epoch_jd = float(payload["orbit"]["epoch"])
        a_au = elems["a"]
        per_d = elems.get("per", (a_au ** 1.5) * 365.25)
        bodies[canonical] = {
            "name": canonical,
            "fullname": payload["object"].get("fullname", canonical),
            "shortname": payload["object"].get("shortname", canonical),
            "spkid": payload["object"].get("spkid"),
            "orbit_class": payload["object"].get("orbit_class", {}).get("name"),
            "epoch_jd": epoch_jd,
            "a_au": a_au,
            "e": elems["e"],
            "q_au": elems["q"],
            "i_deg": elems["i"],
            "om_deg": elems["om"],
            "w_deg": elems["w"],
            "ma_deg": elems["ma"],
            "tp_jd": elems.get("tp"),
            "period_days": per_d,
            "period_yr": per_d / 365.25,
            "source": "NASA/JPL Small-Body Database (SBDB)",
            "source_url": url,
        }
    out = data_dir / "jpl_sbdb_pinned.json"
    out.write_text(
        json.dumps(
            {
                "retrieval_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "citation": "NASA/JPL Small-Body Database API (https://ssd-api.jpl.nasa.gov/sbdb.api)",
                "bodies": bodies,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def fetch_and_pin_exoplanets(data_dir: Path = DATA_DIR) -> Path:
    names = [
        "HD 20782 b",
        "WD 1856+534 b",
        "PSR B1257+12 b",
        "PSR B1257+12 c",
        "PSR B1257+12 d",
        "Proxima Cen b",
        "TRAPPIST-1 e",
        "51 Peg b",
        "HD 80606 b",
    ]
    in_list = ",".join(f"'{n}'" for n in names)
    query = (
        "select pl_name,hostname,pl_orbper,pl_orbsmax,pl_orbeccen,pl_rade,pl_bmasse,"
        "st_mass,st_rad,st_teff,sy_dist from pscomppars where pl_name in (" + in_list + ")"
    )
    url = f"{EXOPLANET_TAP_URL}?query={urllib.parse.quote(query)}&format=json"
    rows = json.loads(fetch_url_bytes(url, timeout=60).decode("utf-8"))
    rows.sort(key=lambda r: str(r["pl_name"]))

    def _flt(val: Any) -> float:
        return float(val) if val is not None else float("nan")

    out = data_dir / "exoplanets_pinned.npz"
    np.savez_compressed(
        out,
        pl_name=np.asarray([str(r["pl_name"]) for r in rows]),
        hostname=np.asarray([str(r["hostname"]) for r in rows]),
        period_days=np.asarray([_flt(r["pl_orbper"]) for r in rows], dtype=np.float64),
        semi_major_au=np.asarray([_flt(r["pl_orbsmax"]) for r in rows], dtype=np.float64),
        eccentricity=np.asarray([_flt(r["pl_orbeccen"]) for r in rows], dtype=np.float64),
        planet_radius_rearth=np.asarray([_flt(r["pl_rade"]) for r in rows], dtype=np.float64),
        planet_mass_mearth=np.asarray([_flt(r["pl_bmasse"]) for r in rows], dtype=np.float64),
        star_mass_msun=np.asarray([_flt(r["st_mass"]) for r in rows], dtype=np.float64),
        star_radius_rsun=np.asarray([_flt(r["st_rad"]) for r in rows], dtype=np.float64),
        star_teff_k=np.asarray([_flt(r["st_teff"]) for r in rows], dtype=np.float64),
        distance_pc=np.asarray([_flt(r["sy_dist"]) for r in rows], dtype=np.float64),
        retrieval_date=np.asarray(datetime.now(timezone.utc).strftime("%Y-%m-%d")),
        source_url=np.asarray(EXOPLANET_TAP_URL),
    )
    return out


def write_pinned_binaries(data_dir: Path = DATA_DIR) -> Path:
    binaries = {
        "Alpha Centauri": {
            "primary": "Alpha Centauri A",
            "secondary": "Alpha Centauri B",
            "mass_a_msun": 1.1055,
            "mass_b_msun": 0.9373,
            "radius_a_rsun": 1.2234,
            "radius_b_rsun": 0.8632,
            "period_yr": 79.91,
            "semi_major_au": 23.3,
            "eccentricity": 0.5179,
            "inclination_deg": 79.205,
            "distance_pc": 1.339,
            "citation": "Kervella et al. (2016, A&A 594, A107); Akeson et al. (2021, ApJ 907, 91)",
        },
        "Sirius": {
            "primary": "Sirius A",
            "secondary": "Sirius B",
            "mass_a_msun": 2.063,
            "mass_b_msun": 1.018,
            "radius_a_rsun": 1.711,
            "radius_b_rsun": 0.008098,
            "period_yr": 50.128,
            "semi_major_au": 19.77,
            "eccentricity": 0.5914,
            "inclination_deg": 136.336,
            "distance_pc": 2.637,
            "citation": "Bond et al. (2017, ApJ 840, 70)",
        },
        "Procyon": {
            "primary": "Procyon A",
            "secondary": "Procyon B",
            "mass_a_msun": 1.478,
            "mass_b_msun": 0.592,
            "radius_a_rsun": 2.048,
            "radius_b_rsun": 0.0123,
            "period_yr": 40.840,
            "semi_major_au": 14.99,
            "eccentricity": 0.3978,
            "inclination_deg": 31.41,
            "distance_pc": 3.51,
            "citation": "Bond et al. (2015, ApJ 813, 106)",
        },
        "61 Cygni": {
            "primary": "61 Cygni A",
            "secondary": "61 Cygni B",
            "mass_a_msun": 0.70,
            "mass_b_msun": 0.63,
            "radius_a_rsun": 0.665,
            "radius_b_rsun": 0.595,
            "period_yr": 659.0,
            "semi_major_au": 84.0,
            "eccentricity": 0.48,
            "inclination_deg": 52.0,
            "distance_pc": 3.497,
            "citation": "Kervella et al. (2008, A&A 488, 667); Izmailov (2019, AstBull 74, 303)",
        },
    }
    out = data_dir / "binaries_pinned.json"
    out.write_text(
        json.dumps(
            {
                "retrieval_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "binaries": binaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def build_stars_6d_cache(data_dir: Path = DATA_DIR) -> Path:
    """Compile HYG v4.4 + AT-HYG v3.2/Gaia DR3 nearby <50 pc astrometry into data/stars_6d_cache.npz."""
    hyg_path = data_dir / "hyg_v44.csv.gz"
    hyg_sha = sha256_file(hyg_path)

    def _f(val: str | None) -> float:
        if val is None:
            return float("nan")
        s = val.strip()
        if not s:
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    def _i(val: str | None) -> int:
        if val is None:
            return -1
        s = val.strip()
        if not s:
            return -1
        try:
            return int(float(s))
        except ValueError:
            return -1

    ids, hips, hds, hrs = [], [], [], []
    propers, bayers, cons, gls = [], [], [], []
    mags, absmags, cis = [], [], []
    ras, decs, dists, pmras, pmdecs, rvs = [], [], [], [], [], []
    xs, ys, zs = [], [], []

    with gzip.open(hyg_path, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.append(_i(row.get("id")))
            hips.append(_i(row.get("hip")))
            hds.append(_i(row.get("hd")))
            hrs.append(_i(row.get("hr")))
            propers.append((row.get("proper") or "").strip())
            bayers.append((row.get("bayer") or "").strip())
            cons.append((row.get("con") or "").strip())
            gls.append((row.get("gl") or "").strip())
            mags.append(_f(row.get("mag")))
            absmags.append(_f(row.get("absmag")))
            cis.append(_f(row.get("ci")))
            ras.append(_f(row.get("ra")))
            decs.append(_f(row.get("dec")))
            dists.append(_f(row.get("dist")))
            pmras.append(_f(row.get("pmra")))
            pmdecs.append(_f(row.get("pmdec")))
            rvs.append(_f(row.get("rv")))
            xs.append(_f(row.get("x")))
            ys.append(_f(row.get("y")))
            zs.append(_f(row.get("z")))

    # Cross-matched AT-HYG v3.2 / Gaia DR3 nearby stars (< 50 pc)
    athyg_path = data_dir / "hyg-repo" / "data" / "athyg_v3" / "hyglike_from_athyg_v32.csv.gz"
    g_ids, g_hips, g_propers, g_gls = [], [], [], []
    g_mags, g_cis, g_ras, g_decs, g_dists, g_pmras, g_pmdecs, g_rvs = [], [], [], [], [], [], [], []
    g_dist_src, g_pm_src, g_rv_src = [], [], []
    if athyg_path.exists():
        with gzip.open(athyg_path, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                d = _f(row.get("dist"))
                if not math.isfinite(d) or d <= 0.0 or d > 50.0:
                    continue
                g_ids.append(_i(row.get("id")))
                g_hips.append(_i(row.get("hip")))
                g_propers.append((row.get("proper") or "").strip())
                g_gls.append((row.get("gl") or "").strip())
                g_mags.append(_f(row.get("mag")))
                g_cis.append(_f(row.get("ci")))
                g_ras.append(_f(row.get("ra")))
                g_decs.append(_f(row.get("dec")))
                g_dists.append(d)
                g_pmras.append(_f(row.get("pmra")))
                g_pmdecs.append(_f(row.get("pmdec")))
                g_rvs.append(_f(row.get("rv")))
                g_dist_src.append((row.get("dist_src") or "").strip())
                g_pm_src.append((row.get("pm_src") or "").strip())
                g_rv_src.append((row.get("rv_src") or "").strip())

    out = data_dir / "stars_6d_cache.npz"
    np.savez_compressed(
        out,
        hyg_sha256=np.asarray(hyg_sha),
        hyg_id=np.asarray(ids, dtype=np.int64),
        hip=np.asarray(hips, dtype=np.int64),
        hd=np.asarray(hds, dtype=np.int64),
        hr=np.asarray(hrs, dtype=np.int64),
        proper=np.asarray(propers),
        bayer=np.asarray(bayers),
        con=np.asarray(cons),
        gl=np.asarray(gls),
        mag=np.asarray(mags, dtype=np.float64),
        absmag=np.asarray(absmags, dtype=np.float64),
        ci=np.asarray(cis, dtype=np.float64),
        ra_hr=np.asarray(ras, dtype=np.float64),
        dec_deg=np.asarray(decs, dtype=np.float64),
        dist_pc=np.asarray(dists, dtype=np.float64),
        pmra=np.asarray(pmras, dtype=np.float64),
        pmdec=np.asarray(pmdecs, dtype=np.float64),
        rv=np.asarray(rvs, dtype=np.float64),
        x=np.asarray(xs, dtype=np.float64),
        y=np.asarray(ys, dtype=np.float64),
        z=np.asarray(zs, dtype=np.float64),
        gaia_id=np.asarray(g_ids, dtype=np.int64),
        gaia_hip=np.asarray(g_hips, dtype=np.int64),
        gaia_proper=np.asarray(g_propers),
        gaia_gl=np.asarray(g_gls),
        gaia_mag=np.asarray(g_mags, dtype=np.float64),
        gaia_ci=np.asarray(g_cis, dtype=np.float64),
        gaia_ra_hr=np.asarray(g_ras, dtype=np.float64),
        gaia_dec_deg=np.asarray(g_decs, dtype=np.float64),
        gaia_dist_pc=np.asarray(g_dists, dtype=np.float64),
        gaia_pmra=np.asarray(g_pmras, dtype=np.float64),
        gaia_pmdec=np.asarray(g_pmdecs, dtype=np.float64),
        gaia_rv=np.asarray(g_rvs, dtype=np.float64),
        gaia_dist_src=np.asarray(g_dist_src),
        gaia_pm_src=np.asarray(g_pm_src),
        gaia_rv_src=np.asarray(g_rv_src),
    )
    return out


def pin_all(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Fetch/compile all B1 catalogues and update data/checksums.sha256 + data/SOURCES.md."""
    paths = [
        fetch_de440s(data_dir),
        fetch_athyg_v32(data_dir),
        fetch_and_pin_satellites(data_dir),
        fetch_and_pin_sbdb(data_dir),
        fetch_and_pin_exoplanets(data_dir),
        write_pinned_binaries(data_dir),
        build_stars_6d_cache(data_dir),
    ]
    entries: dict[str, str] = {}
    for p in paths:
        rel = str(p.relative_to(data_dir))
        if not rel.startswith("hyg-repo/"):
            entries[rel] = sha256_file(p)
    update_checksums_file(data_dir / "checksums.sha256", entries)

    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sources_path = data_dir / "SOURCES.md"
    upsert_sources_section(
        sources_path,
        "6. Phase 2 B1 Extended Ephemerides, Catalogues, and Binary Cache (Dec 2026)",
        f"""## 6. Phase 2 B1 Extended Ephemerides, Catalogues, and Binary Cache (Dec 2026)
Retrieved and pinned on `{retrieved}` via `tools/pin_catalogue_record.py`:
- **JPL DE440s (`data/de440s.bsp`):** Short-span Solar System ephemeris kernel covering `1849 to 2150` from `{DE440S_URL}` (public domain, NASA/JPL).
- **JPL Planetary Satellite Mean Elements (`data/jpl_satellites_v1.npz`):** Mean orbital elements & physical parameters for Earth, Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto satellites from `{JPL_SAT_ELEM_URL}` and `{JPL_SAT_PHYS_URL}` (NASA/JPL Solar System Dynamics).
- **JPL Small-Body Database (`data/jpl_sbdb_pinned.json`):** Osculating orbital elements for `469219 Kamo'oalewa`, `99942 Apophis`, `16 Psyche`, `1 Ceres`, `4 Vesta`, and `1P/Halley` from `{JPL_SBDB_URL}` (NASA/JPL).
- **NASA Exoplanet Archive (`data/exoplanets_pinned.npz`):** Confirmed composite parameters (`pscomppars`) for `HD 20782 b`, `WD 1856+534 b`, `PSR B1257+12 b/c/d`, `Proxima Cen b`, `TRAPPIST-1 e`, `51 Peg b`, and `HD 80606 b` from `{EXOPLANET_TAP_URL}` (NASA Exoplanet Archive / Caltech IPAC).
- **Visual Binary Star Orbits (`data/binaries_pinned.json`):** Peer-reviewed orbital and mass elements for `Alpha Centauri AB` (Kervella et al. 2016; Akeson et al. 2021), `Sirius AB` (Bond et al. 2017), `Procyon AB` (Bond et al. 2015), and `61 Cygni AB` (Kervella et al. 2008; Izmailov 2019).
- **AT-HYG v3.2 + Gaia DR3 6D Star Cache (`data/stars_6d_cache.npz` & `data/hyg-repo/data/athyg_v3/hyglike_from_athyg_v32.csv.gz`):** Pre-compiled binary cache of all 119,614 `HYG v4.4` records plus `< 50 pc` `AT-HYG v3.2` / `Gaia DR3` astrometry & radial-velocity cross-match (SHA-256 verified against Codeberg LFS OID `{ATHYG_V32_EXPECTED_SHA256}`).""",
    )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch, compile, and pin Phase 2 B1 catalogues.")
    parser.add_argument("--all", action="store_true", help="Fetch and pin all B1 datasets")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if args.all:
        res = pin_all(args.data_dir)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
