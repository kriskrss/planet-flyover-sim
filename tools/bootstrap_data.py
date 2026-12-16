"""Fresh clone data bootstrap (Rig v3, F1.4).

Reads data/checksums.sha256. Verify mode reports OK, MISSING, or
MISMATCH per file. Fetch mode downloads files with a known URL, checks
the sha256, and only then puts the file in place. A file that already
matches is never overwritten. A download that does not match the pinned
hash is thrown away and the old file, if any, stays untouched.

Sources are recorded in data/SOURCES.md. Files with no direct URL are
reported as MANUAL. Derived textures from tools/fetch_b2_textures.py and
the SoundFont fall in that group.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

_NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets"
_SSS = "https://www.solarsystemscope.com/textures/download"

# Known download URLs, keyed by path relative to data/. A URL here does
# not promise a hash match. Fetch mode verifies before it installs.
URL_MANIFEST: dict[str, str] = {
    "de421.bsp": f"{_NAIF}/de421.bsp",
    "de440s.bsp": f"{_NAIF}/de440s.bsp",
    "hyg_v44.csv.gz": (
        "https://codeberg.org/astronexus/hyg/media/branch/main/"
        "data/hyg/CURRENT/hyg_v44.csv.gz"
    ),
    # Play and JetBrains Mono are OFL. Upstream now ships variable fonts,
    # so these may not match the pinned static files. Hash check decides.
    "fonts/Play-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/play/Play%5Bwght%5D.ttf",
    "fonts/Play-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/play/Play%5Bwght%5D.ttf",
    "fonts/JetBrainsMono-Medium.ttf": (
        "https://github.com/JetBrains/JetBrainsMono/raw/master/fonts/variable/JetBrainsMono%5Bwght%5D.ttf"
    ),
    # Noto Indic (OFL) for the uharfbuzz shaping renderer (Rig v5).
    # Variable fonts upstream, so the pinned hash decides, as with Play.
    "fonts/NotoSansDevanagari.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/"
        "NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf"
    ),
    "fonts/NotoSansTelugu.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/notosanstelugu/"
        "NotoSansTelugu%5Bwdth%2Cwght%5D.ttf"
    ),
}
for _name in (
    "2k_earth_daymap.jpg", "2k_jupiter.jpg", "2k_mars.jpg", "2k_mercury.jpg",
    "2k_neptune.jpg", "2k_saturn.jpg", "2k_saturn_ring_alpha.png",
    "2k_stars.jpg", "2k_sun.jpg", "2k_uranus.jpg", "2k_venus_surface.jpg",
    "2k_moon.jpg", "2k_venus_atmosphere.jpg", "2k_earth_clouds.jpg",
    "2k_earth_nightmap.jpg",
):
    URL_MANIFEST[f"textures/{_name}"] = f"{_SSS}/{_name}"

# DEM and moon products (Rig v5 Phase 3). PDS/USGS identifiers from
# data/DEM_SOURCES.md. Manifest and status only: fetch is deferred
# (URLs are landing pages). Binaries land outside git (data/dem,
# data/moons) and pin by SHA-256 at first verified fetch, once the
# fetch path lands.
DEM_PRODUCTS: list[dict[str, str]] = [
    {"path": "dem/mars_mola.img", "product_id": "MGS MOLA MEGDR (PDS Geosciences Node)",
     "url": "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/"},
    {"path": "dem/mercury_mdis.img", "product_id": "MESSENGER MLA/MDIS global DEM (PDS Geosciences Node)",
     "url": "https://pds-geosciences.wustl.edu/messenger/"},
    {"path": "dem/venus_magellan.img", "product_id": "Magellan global radar altimetry (PDS Geosciences Node)",
     "url": "https://pds-geosciences.wustl.edu/mgn/"},
    {"path": "moons/moon_wac.jpg", "product_id": "LROC WAC global mosaic (USGS Astrogeology)",
     "url": "https://astrogeology.usgs.gov/search/map/Moon/"},
    {"path": "moons/europa_mosaic.jpg", "product_id": "Voyager/Galileo Europa mosaic (USGS Astrogeology)",
     "url": "https://astrogeology.usgs.gov/search/map/Europa/"},
    {"path": "moons/titan_mosaic.jpg", "product_id": "Cassini ISS Titan mosaic (USGS Astrogeology)",
     "url": "https://astrogeology.usgs.gov/search/map/Titan/"},
]


def dem_status(data_dir: str | Path = DEFAULT_DATA_DIR,
               checksums_path: str | Path | None = None) -> list[dict]:
    """Per-product state: PINNED_OK, PINNED_MISSING, PINNED_MISMATCH,
    or UNPINNED (no checksum line yet, nothing verified)."""
    data = Path(data_dir)
    pinned = parse_checksums(checksums_path or data / "checksums.sha256")
    rows = []
    for prod in DEM_PRODUCTS:
        rel = prod["path"]
        target = data / rel
        expected = pinned.get(rel)
        if expected is None:
            status = "UNPINNED"
        elif not target.exists():
            status = "PINNED_MISSING"
        elif sha256_file(target) == expected:
            status = "PINNED_OK"
        else:
            status = "PINNED_MISMATCH"
        rows.append({**prod, "status": status,
                     "sha256": sha256_file(target) if target.exists() else None})
    return rows


# Deterministic procedural files and the script that builds them.
# paint_galaxy.py uses rng seed 710 and writes data/textures/galaxy_disk.png
# in the repo. PNG bytes can still differ across Pillow versions, so the
# result is hash checked like any download.
GENERATORS: dict[str, str] = {
    "textures/galaxy_disk.png": "tools/paint_galaxy.py",
}


def parse_checksums(checksums_path: str | Path) -> dict[str, str]:
    """Parse a sha256sum file into {relative path: hex digest}."""
    entries: dict[str, str] = {}
    for line in Path(checksums_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts
        entries[name.lstrip("*").strip()] = digest.lower()
    return entries


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    checksums_path: str | Path | None = None,
) -> list[dict]:
    """Report OK, MISSING, or MISMATCH for every pinned file."""
    data = Path(data_dir)
    checksums = Path(checksums_path) if checksums_path else data / "checksums.sha256"
    results = []
    for rel, expected in sorted(parse_checksums(checksums).items()):
        target = data / rel
        if not target.exists():
            status = "MISSING"
        elif sha256_file(target) == expected:
            status = "OK"
        else:
            status = "MISMATCH"
        results.append({"path": rel, "status": status, "expected_sha256": expected})
    return results


def _download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "planet-flyover-sim bootstrap"})
    with urllib.request.urlopen(request) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def regenerate_galaxy_disk(data_dir: Path, runner: Callable = subprocess.run) -> bool:
    """Run tools/paint_galaxy.py. It writes into the repo data folder.

    Returns False when data_dir is not the repo data folder, because the
    script has a fixed output path.
    """
    if Path(data_dir).resolve() != DEFAULT_DATA_DIR.resolve():
        return False
    runner(
        [sys.executable, str(REPO_ROOT / GENERATORS["textures/galaxy_disk.png"])],
        cwd=str(REPO_ROOT),
        check=True,
    )
    return True


def fetch_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    checksums_path: str | Path | None = None,
    downloader: Callable[[str, Path], None] = _download,
    galaxy_runner: Callable = subprocess.run,
) -> list[dict]:
    """Fetch or rebuild every pinned file that is missing or wrong.

    Status values: OK, FETCHED, GENERATED, MANUAL, DOWNLOAD_MISMATCH,
    FETCH_FAILED, MISMATCH. Only hash matching bytes are installed.
    """
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    results = []
    for item in verify_data(data, checksums_path):
        rel, expected = item["path"], item["expected_sha256"]
        if item["status"] == "OK":
            results.append({**item, "action": "kept"})
            continue

        target = data / rel
        if rel in GENERATORS:
            try:
                ran = regenerate_galaxy_disk(data, runner=galaxy_runner)
            except Exception as exc:  # script failure is reported, not hidden
                results.append({**item, "status": "FETCH_FAILED", "action": f"generator failed: {exc}"})
                continue
            if ran and target.exists() and sha256_file(target) == expected:
                results.append({**item, "status": "GENERATED", "action": GENERATORS[rel]})
            elif ran:
                results.append({
                    **item,
                    "status": "MISMATCH",
                    "action": "regenerated with rng seed 710 but bytes do not match the pinned hash",
                })
            else:
                results.append({**item, "status": "MANUAL", "action": f"run {GENERATORS[rel]} in the repo"})
            continue

        url = URL_MANIFEST.get(rel)
        if not url:
            results.append({**item, "status": "MANUAL", "action": "no direct URL, see data/SOURCES.md"})
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                tmp = Path(handle.name)
            downloader(url, tmp)
        except Exception as exc:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            results.append({**item, "status": "FETCH_FAILED", "action": f"{url}: {exc}"})
            continue
        if sha256_file(tmp) == expected:
            tmp.replace(target)
            results.append({**item, "status": "FETCHED", "action": url})
        else:
            tmp.unlink(missing_ok=True)
            results.append({
                **item,
                "status": "DOWNLOAD_MISMATCH",
                "action": f"download from {url} did not match the pinned hash, discarded",
            })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or fetch pinned data files")
    parser.add_argument("--verify-only", action="store_true", help="report only, download nothing")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    if args.verify_only:
        results = verify_data(data_dir)
    else:
        results = fetch_data(data_dir)
    bad = 0
    for item in results:
        line = f"{item['status']} {item['path']}"
        if item.get("action"):
            line += f" ({item['action']})"
        print(line)
        if item["status"] not in ("OK", "FETCHED", "GENERATED"):
            bad += 1
    print(f"{len(results) - bad}/{len(results)} pinned files ready")
    # DEM and moon products: report state every run. UNPINNED is the
    # deferred state (no fetch yet, see RIG-V5.md) and does not fail;
    # a pinned product missing or mismatched does.
    for row in dem_status(data_dir):
        print(f"DEM {row['status']} {row['path']} ({row['product_id']})")
        if row["status"] in ("PINNED_MISSING", "PINNED_MISMATCH"):
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
