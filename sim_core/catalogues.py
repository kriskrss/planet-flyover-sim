"""Star catalogues (HYG v4.4 + AT-HYG/Gaia DR3 cache), ephemerides (DE421/DE440s), satellites, SBDB, exoplanets, and binaries."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import Galactocentric, SkyCoord
from jplephem.spk import SPK

from sim_core.constants import (
    AU_TO_KM,
    DAYS_PER_JULIAN_YR,
    DEFAULT_R0_KPC,
    PC_TO_LY,
    default_data_dir,
)

STAR_ALIASES: dict[str, str] = {
    "alpha centauri": "Rigil Kentaurus",
    "alpha centauri a": "Rigil Kentaurus",
    "alpha centauri b": "Toliman",
    "proxima": "Proxima Centauri",
    "barnards star": "Barnard's Star",
    "barnard star": "Barnard's Star",
}

_DE421_CHAINS: dict[str, list[tuple[int, int]]] = {
    "sun": [(0, 10)],
    "mercury": [(0, 1), (1, 199)],
    "venus": [(0, 2), (2, 299)],
    "earth": [(0, 3), (3, 399)],
    "moon": [(0, 3), (3, 301)],
    "mars": [(0, 4), (4, 499)],
    "jupiter": [(0, 5)],
    "saturn": [(0, 6)],
    "uranus": [(0, 7)],
    "neptune": [(0, 8)],
    "pluto": [(0, 9)],
}

# DE440s carries no Mars-centre segment (4, 499): the Mars system
# barycentre segment (0, 4) is the state, Phobos and Deimos mass
# being negligible at film scale (the same treatment Jupiter and
# the outer planets already get above). DE421 has the centre
# segment and is used as-is. Only this one centre leg may fall
# back; any other missing segment still raises, so a kernel that
# lacks Earth centre, for example, cannot pass silently.
_BARYCENTRE_FALLBACK_LEGS: dict[str, tuple[int, int]] = {
    "mars": (4, 499),
}


def _parse_float(value: str | None) -> float:
    if value is None:
        return float("nan")
    text = value.strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _normalize_query(name: str) -> str:
    cleaned = " ".join(name.strip().split()).lower()
    gliese_match = re.fullmatch(r"gliese\s+(.+)", cleaned)
    if gliese_match:
        return f"gl {gliese_match.group(1)}"
    return cleaned


@dataclass(frozen=True)
class StarRecord:
    """Resolved HYG star record with heliocentric and galactocentric 6D state vectors."""

    hyg_id: int
    hip: int | None
    proper: str
    bayer: str
    con: str
    gl: str
    mag: float
    ci: float
    ra_hr: float
    dec_deg: float
    dist_pc: float
    dist_ly: float
    pmra_mas_yr: float
    pmdec_mas_yr: float
    rv_kms: float
    helio_pos_pc: np.ndarray
    helio_vel_kms: np.ndarray
    gc_pos_kpc: np.ndarray
    gc_vel_kpc_myr: np.ndarray
    gc_vel_kms: np.ndarray
    has_complete_kinematics: bool


def sun_galactocentric_state(
    r0_kpc: float = DEFAULT_R0_KPC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the Sun's J2000 Galactocentric position (kpc) and velocity (kpc/Myr, km/s)."""
    gc_frame = Galactocentric(galcen_distance=r0_kpc * u.kpc)
    sun_icrs = SkyCoord(
        ra=0.0 * u.deg,
        dec=0.0 * u.deg,
        distance=1e-12 * u.pc,
        pm_ra_cosdec=0.0 * u.mas / u.yr,
        pm_dec=0.0 * u.mas / u.yr,
        radial_velocity=0.0 * u.km / u.s,
        frame="icrs",
    )
    sun_gc = sun_icrs.transform_to(gc_frame)
    pos_kpc = sun_gc.cartesian.xyz.to(u.kpc).value.astype(np.float64)
    vel_kpc_myr = sun_gc.velocity.d_xyz.to(u.kpc / u.Myr).value.astype(np.float64)
    vel_kms = sun_gc.velocity.d_xyz.to(u.km / u.s).value.astype(np.float64)
    return pos_kpc, vel_kpc_myr, vel_kms


_PROCESS_STARS_CACHE: dict[str, tuple[float, dict[str, np.ndarray], dict[str, Any]]] = {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HYGCatalogue:
    """Loader and 6D coordinate converter for the local HYG v4.4 star database (with fast 6D cache)."""

    def __init__(self, csv_gz_path: Path | str | None = None, use_cache: bool = True) -> None:
        if csv_gz_path is None:
            csv_gz_path = default_data_dir() / "hyg_v44.csv.gz"
        self.path = Path(csv_gz_path)
        if not self.path.exists():
            raise FileNotFoundError(f"HYG catalogue not found at {self.path}")

        self._rows_cache: list[dict[str, str]] | None = None
        self._cache: dict[str, np.ndarray] | None = None
        self._by_proper: dict[str, int] = {}
        self._by_gl: dict[str, int] = {}
        self._by_bayer_con: dict[str, int] = {}
        self._by_hip: dict[int, int] = {}
        self._by_hd: dict[int, int] = {}
        self._by_hr: dict[int, int] = {}
        self._by_id: dict[int, int] = {}

        cache_path = self.path.parent / "stars_6d_cache.npz"
        if use_cache and cache_path.exists() and self._try_load_npz_cache(cache_path):
            return
        self._load_csv()

    @property
    def has_vector_cache(self) -> bool:
        return self._cache is not None

    @property
    def rows(self) -> list[dict[str, str]]:
        if self._rows_cache is not None:
            return self._rows_cache
        assert self._cache is not None
        c = self._cache
        n = len(c["hyg_id"])
        out: list[dict[str, str]] = []
        for i in range(n):
            out.append(
                {
                    "id": str(int(c["hyg_id"][i])),
                    "hip": "" if c["hip"][i] < 0 else str(int(c["hip"][i])),
                    "hd": "" if c["hd"][i] < 0 else str(int(c["hd"][i])),
                    "hr": "" if c["hr"][i] < 0 else str(int(c["hr"][i])),
                    "proper": str(c["proper"][i]),
                    "bayer": str(c["bayer"][i]),
                    "con": str(c["con"][i]),
                    "gl": str(c["gl"][i]),
                    "mag": "" if not math.isfinite(float(c["mag"][i])) else repr(float(c["mag"][i])),
                    "absmag": "" if not math.isfinite(float(c["absmag"][i])) else repr(float(c["absmag"][i])),
                    "ci": "" if not math.isfinite(float(c["ci"][i])) else repr(float(c["ci"][i])),
                    "ra": "" if not math.isfinite(float(c["ra_hr"][i])) else repr(float(c["ra_hr"][i])),
                    "dec": "" if not math.isfinite(float(c["dec_deg"][i])) else repr(float(c["dec_deg"][i])),
                    "dist": "" if not math.isfinite(float(c["dist_pc"][i])) else repr(float(c["dist_pc"][i])),
                    "pmra": "" if not math.isfinite(float(c["pmra"][i])) else repr(float(c["pmra"][i])),
                    "pmdec": "" if not math.isfinite(float(c["pmdec"][i])) else repr(float(c["pmdec"][i])),
                    "rv": "" if not math.isfinite(float(c["rv"][i])) else repr(float(c["rv"][i])),
                    "x": "" if not math.isfinite(float(c["x"][i])) else repr(float(c["x"][i])),
                    "y": "" if not math.isfinite(float(c["y"][i])) else repr(float(c["y"][i])),
                    "z": "" if not math.isfinite(float(c["z"][i])) else repr(float(c["z"][i])),
                }
            )
        self._rows_cache = out
        return out

    def _try_load_npz_cache(self, cache_path: Path) -> bool:
        key = str(cache_path.resolve())
        mtime = float(cache_path.stat().st_mtime)
        cached = _PROCESS_STARS_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            self._cache = cached[1]
            idx_maps = cached[2]
            self._by_proper = idx_maps["by_proper"]
            self._by_gl = idx_maps["by_gl"]
            self._by_bayer_con = idx_maps["by_bayer_con"]
            self._by_hip = idx_maps["by_hip"]
            self._by_hd = idx_maps["by_hd"]
            self._by_hr = idx_maps["by_hr"]
            self._by_id = idx_maps["by_id"]
            return True

        with np.load(cache_path, allow_pickle=False) as d:
            if "hyg_sha256" not in d.files:
                return False
            # Fast check: compare size/sha only on first process load
            if str(d["hyg_sha256"]) != _file_sha256(self.path):
                return False
            arrs = {k: d[k] for k in d.files}

        n = len(arrs["hyg_id"])
        propers = arrs["proper"].tolist()
        gls = arrs["gl"].tolist()
        bayers = arrs["bayer"].tolist()
        cons = arrs["con"].tolist()
        ids = arrs["hyg_id"].tolist()
        hips = arrs["hip"].tolist()
        hds = arrs["hd"].tolist()
        hrs = arrs["hr"].tolist()

        for idx in range(n):
            p = propers[idx].strip().lower()
            if p and p not in self._by_proper:
                self._by_proper[p] = idx
            gl = " ".join(gls[idx].strip().split()).lower()
            if gl and gl not in self._by_gl:
                self._by_gl[gl] = idx
            b = bayers[idx].strip().lower()
            c = cons[idx].strip().lower()
            if b and c:
                bc = f"{b} {c}"
                if bc not in self._by_bayer_con:
                    self._by_bayer_con[bc] = idx
            self._by_id[ids[idx]] = idx
            if hips[idx] >= 0 and hips[idx] not in self._by_hip:
                self._by_hip[hips[idx]] = idx
            if hds[idx] >= 0 and hds[idx] not in self._by_hd:
                self._by_hd[hds[idx]] = idx
            if hrs[idx] >= 0 and hrs[idx] not in self._by_hr:
                self._by_hr[hrs[idx]] = idx

        self._cache = arrs
        _PROCESS_STARS_CACHE[key] = (
            mtime,
            arrs,
            {
                "by_proper": self._by_proper,
                "by_gl": self._by_gl,
                "by_bayer_con": self._by_bayer_con,
                "by_hip": self._by_hip,
                "by_hd": self._by_hd,
                "by_hr": self._by_hr,
                "by_id": self._by_id,
            },
        )
        return True

    def _load_csv(self) -> None:
        self._rows_cache = []
        with gzip.open(self.path, "rt", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                self._rows_cache.append(row)
                proper = (row.get("proper") or "").strip().lower()
                if proper and proper not in self._by_proper:
                    self._by_proper[proper] = idx

                gl = " ".join((row.get("gl") or "").strip().split()).lower()
                if gl and gl not in self._by_gl:
                    self._by_gl[gl] = idx

                bayer = (row.get("bayer") or "").strip().lower()
                con = (row.get("con") or "").strip().lower()
                if bayer and con:
                    key = f"{bayer} {con}"
                    if key not in self._by_bayer_con:
                        self._by_bayer_con[key] = idx

                hyg_id = _parse_int(row.get("id"))
                if hyg_id is not None:
                    self._by_id[hyg_id] = idx
                hip = _parse_int(row.get("hip"))
                if hip is not None and hip not in self._by_hip:
                    self._by_hip[hip] = idx
                hd = _parse_int(row.get("hd"))
                if hd is not None and hd not in self._by_hd:
                    self._by_hd[hd] = idx
                hr = _parse_int(row.get("hr"))
                if hr is not None and hr not in self._by_hr:
                    self._by_hr[hr] = idx

    def _resolve_row_index(self, query: str | int) -> int:
        if isinstance(query, int):
            if query in self._by_id:
                return self._by_id[query]
            raise KeyError(f"HYG id {query} not found")

        raw = query.strip()
        if not raw:
            raise KeyError("Empty star query")

        norm = _normalize_query(raw)
        if norm in self._by_proper:
            return self._by_proper[norm]

        alias_target = STAR_ALIASES.get(norm)
        if alias_target is not None:
            alias_norm = alias_target.lower()
            if alias_norm in self._by_proper:
                return self._by_proper[alias_norm]

        if norm in self._by_gl:
            return self._by_gl[norm]

        if norm in self._by_bayer_con:
            return self._by_bayer_con[norm]

        hip_match = re.fullmatch(r"hip\s*(\d+)", norm)
        if hip_match:
            hip_num = int(hip_match.group(1))
            if hip_num in self._by_hip:
                return self._by_hip[hip_num]

        hd_match = re.fullmatch(r"hd\s*(\d+)", norm)
        if hd_match:
            hd_num = int(hd_match.group(1))
            if hd_num in self._by_hd:
                return self._by_hd[hd_num]

        hr_match = re.fullmatch(r"hr\s*(\d+)", norm)
        if hr_match:
            hr_num = int(hr_match.group(1))
            if hr_num in self._by_hr:
                return self._by_hr[hr_num]

        if norm.isdigit():
            hyg_id = int(norm)
            if hyg_id in self._by_id:
                return self._by_id[hyg_id]

        raise KeyError(f"Star '{query}' not found in HYG catalogue")

    def _build_star_record(
        self,
        hyg_id: int,
        hip: int | None,
        proper: str,
        bayer: str,
        con: str,
        gl: str,
        mag: float,
        ci: float,
        ra_hr: float,
        dec_deg: float,
        dist_pc: float,
        pmra: float,
        pmdec: float,
        rv: float,
        r0_kpc: float = DEFAULT_R0_KPC,
    ) -> StarRecord:
        has_kin = (
            math.isfinite(ra_hr)
            and math.isfinite(dec_deg)
            and math.isfinite(dist_pc)
            and dist_pc > 0.0
            and math.isfinite(pmra)
            and math.isfinite(pmdec)
            and math.isfinite(rv)
        )

        if has_kin:
            coord = SkyCoord(
                ra=ra_hr * u.hourangle,
                dec=dec_deg * u.deg,
                distance=dist_pc * u.pc,
                pm_ra_cosdec=pmra * u.mas / u.yr,
                pm_dec=pmdec * u.mas / u.yr,
                radial_velocity=rv * u.km / u.s,
                frame="icrs",
            )
            helio_pos_pc = coord.cartesian.xyz.to(u.pc).value.astype(np.float64)
            helio_vel_kms = coord.velocity.d_xyz.to(u.km / u.s).value.astype(np.float64)

            gc_frame = Galactocentric(galcen_distance=r0_kpc * u.kpc)
            gc = coord.transform_to(gc_frame)
            gc_pos_kpc = gc.cartesian.xyz.to(u.kpc).value.astype(np.float64)
            gc_vel_kpc_myr = gc.velocity.d_xyz.to(u.kpc / u.Myr).value.astype(np.float64)
            gc_vel_kms = gc.velocity.d_xyz.to(u.km / u.s).value.astype(np.float64)
            dist_ly = float(dist_pc * PC_TO_LY)
        else:
            nan3 = np.full(3, np.nan, dtype=np.float64)
            helio_pos_pc = nan3.copy()
            helio_vel_kms = nan3.copy()
            gc_pos_kpc = nan3.copy()
            gc_vel_kpc_myr = nan3.copy()
            gc_vel_kms = nan3.copy()
            dist_ly = float(dist_pc * PC_TO_LY) if math.isfinite(dist_pc) else float("nan")

        return StarRecord(
            hyg_id=hyg_id,
            hip=hip,
            proper=proper,
            bayer=bayer,
            con=con,
            gl=gl,
            mag=mag,
            ci=ci,
            ra_hr=ra_hr,
            dec_deg=dec_deg,
            dist_pc=dist_pc,
            dist_ly=dist_ly,
            pmra_mas_yr=pmra,
            pmdec_mas_yr=pmdec,
            rv_kms=rv,
            helio_pos_pc=helio_pos_pc,
            helio_vel_kms=helio_vel_kms,
            gc_pos_kpc=gc_pos_kpc,
            gc_vel_kpc_myr=gc_vel_kpc_myr,
            gc_vel_kms=gc_vel_kms,
            has_complete_kinematics=has_kin,
        )

    def _index_to_6d_state(self, idx: int, r0_kpc: float = DEFAULT_R0_KPC) -> StarRecord:
        assert self._cache is not None
        c = self._cache
        hip_v = int(c["hip"][idx])
        return self._build_star_record(
            hyg_id=int(c["hyg_id"][idx]),
            hip=None if hip_v < 0 else hip_v,
            proper=str(c["proper"][idx]),
            bayer=str(c["bayer"][idx]),
            con=str(c["con"][idx]),
            gl=str(c["gl"][idx]),
            mag=float(c["mag"][idx]),
            ci=float(c["ci"][idx]),
            ra_hr=float(c["ra_hr"][idx]),
            dec_deg=float(c["dec_deg"][idx]),
            dist_pc=float(c["dist_pc"][idx]),
            pmra=float(c["pmra"][idx]),
            pmdec=float(c["pmdec"][idx]),
            rv=float(c["rv"][idx]),
            r0_kpc=r0_kpc,
        )

    def to_6d_state(
        self,
        row: dict[str, str],
        r0_kpc: float = DEFAULT_R0_KPC,
    ) -> StarRecord:
        """Convert one HYG CSV row into a 6D heliocentric and galactocentric StarRecord."""
        return self._build_star_record(
            hyg_id=int(row["id"]),
            hip=_parse_int(row.get("hip")),
            proper=(row.get("proper") or "").strip(),
            bayer=(row.get("bayer") or "").strip(),
            con=(row.get("con") or "").strip(),
            gl=(row.get("gl") or "").strip(),
            mag=_parse_float(row.get("mag")),
            ci=_parse_float(row.get("ci")),
            ra_hr=_parse_float(row.get("ra")),
            dec_deg=_parse_float(row.get("dec")),
            dist_pc=_parse_float(row.get("dist")),
            pmra=_parse_float(row.get("pmra")),
            pmdec=_parse_float(row.get("pmdec")),
            rv=_parse_float(row.get("rv")),
            r0_kpc=r0_kpc,
        )

    def get_star(
        self,
        query: str | int,
        r0_kpc: float = DEFAULT_R0_KPC,
        source: str = "hyg",
    ) -> StarRecord:
        """Resolve a star by proper name, alias, Gliese ID, Bayer designation, HIP, or HYG ID."""
        idx = self._resolve_row_index(query)
        if source == "gaia_dr3" and self._cache is not None and "gaia_id" in self._cache:
            c = self._cache
            hid = int(c["hyg_id"][idx])
            matches = np.where(c["gaia_id"] == hid)[0]
            if len(matches) > 0:
                gi = int(matches[0])
                ghip = int(c["gaia_hip"][gi])
                return self._build_star_record(
                    hyg_id=int(c["gaia_id"][gi]),
                    hip=None if ghip < 0 else ghip,
                    proper=str(c["gaia_proper"][gi]) or str(c["proper"][idx]),
                    bayer=str(c["bayer"][idx]),
                    con=str(c["con"][idx]),
                    gl=str(c["gaia_gl"][gi]) or str(c["gl"][idx]),
                    mag=float(c["gaia_mag"][gi]),
                    ci=float(c["gaia_ci"][gi]),
                    ra_hr=float(c["gaia_ra_hr"][gi]),
                    dec_deg=float(c["gaia_dec_deg"][gi]),
                    dist_pc=float(c["gaia_dist_pc"][gi]),
                    pmra=float(c["gaia_pmra"][gi]),
                    pmdec=float(c["gaia_pmdec"][gi]),
                    rv=float(c["gaia_rv"][gi]),
                    r0_kpc=r0_kpc,
                )
        if self._cache is not None:
            return self._index_to_6d_state(idx, r0_kpc=r0_kpc)
        return self.to_6d_state(self.rows[idx], r0_kpc=r0_kpc)

    def nearby_stars_gaia_dr3(
        self,
        max_dist_pc: float = 50.0,
        r0_kpc: float = DEFAULT_R0_KPC,
        limit: int = 200,
    ) -> list[StarRecord]:
        """Return nearby stars from the AT-HYG v3.2 / Gaia DR3 cross-matched cache sorted by distance."""
        if self._cache is None or "gaia_dist_pc" not in self._cache:
            raise RuntimeError("Gaia DR3 nearby cache not loaded (stars_6d_cache.npz missing)")
        c = self._cache
        d = c["gaia_dist_pc"]
        mask = np.isfinite(d) & (d > 0.0) & (d <= float(max_dist_pc)) & np.isfinite(c["gaia_rv"])
        idxs = np.where(mask)[0]
        order = idxs[np.argsort(d[idxs])]
        out: list[StarRecord] = []
        for gi in order[: int(limit)]:
            ghip = int(c["gaia_hip"][gi])
            out.append(
                self._build_star_record(
                    hyg_id=int(c["gaia_id"][gi]),
                    hip=None if ghip < 0 else ghip,
                    proper=str(c["gaia_proper"][gi]),
                    bayer="",
                    con="",
                    gl=str(c["gaia_gl"][gi]),
                    mag=float(c["gaia_mag"][gi]),
                    ci=float(c["gaia_ci"][gi]),
                    ra_hr=float(c["gaia_ra_hr"][gi]),
                    dec_deg=float(c["gaia_dec_deg"][gi]),
                    dist_pc=float(c["gaia_dist_pc"][gi]),
                    pmra=float(c["gaia_pmra"][gi]),
                    pmdec=float(c["gaia_pmdec"][gi]),
                    rv=float(c["gaia_rv"][gi]),
                    r0_kpc=r0_kpc,
                )
            )
        return out

    def brightest_named_stars(
        self,
        n: int = 20,
        r0_kpc: float = DEFAULT_R0_KPC,
    ) -> list[StarRecord]:
        """Return the top n brightest stars with proper IAU names (excluding Sol)."""
        if self._cache is not None:
            c = self._cache
            propers = c["proper"]
            mags = c["mag"]
            idxs = [i for i, p in enumerate(propers) if p and p != "Sol"]
            idxs.sort(key=lambda i: float(mags[i]))
            return [self._index_to_6d_state(i, r0_kpc=r0_kpc) for i in idxs[:n]]
        named = [
            row
            for row in self.rows
            if (row.get("proper") or "").strip() and (row.get("proper") or "").strip() != "Sol"
        ]
        named.sort(key=lambda r: _parse_float(r.get("mag")))
        return [self.to_6d_state(row, r0_kpc=r0_kpc) for row in named[:n]]

    def background_stars(self, mag_limit: float = 6.5) -> dict[str, np.ndarray]:
        """Return vectorized heliocentric positions (pc), magnitudes, and B-V color indices."""
        if self._cache is not None:
            c = self._cache
            mag = c["mag"]
            x, y, z = c["x"], c["y"], c["z"]
            not_sol = c["proper"] != "Sol"
            mask = (
                not_sol
                & np.isfinite(mag)
                & (mag <= float(mag_limit))
                & np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
            )
            ci = c["ci"][mask]
            ci_out = np.where(np.isfinite(ci), ci, 0.5)
            return {
                "hyg_id": c["hyg_id"][mask].astype(np.int64),
                "pos_pc": np.column_stack([x[mask], y[mask], z[mask]]).astype(np.float64),
                "mag": mag[mask].astype(np.float64),
                "ci": ci_out.astype(np.float64),
            }

        ids: list[int] = []
        pos_list: list[list[float]] = []
        mags: list[float] = []
        cis: list[float] = []

        for row in self.rows:
            if (row.get("proper") or "").strip() == "Sol":
                continue
            mag = _parse_float(row.get("mag"))
            if not math.isfinite(mag) or mag > mag_limit:
                continue
            x = _parse_float(row.get("x"))
            y = _parse_float(row.get("y"))
            z = _parse_float(row.get("z"))
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            ci = _parse_float(row.get("ci"))
            ids.append(int(row["id"]))
            pos_list.append([x, y, z])
            mags.append(mag)
            cis.append(ci if math.isfinite(ci) else 0.5)

        return {
            "hyg_id": np.asarray(ids, dtype=np.int64),
            "pos_pc": np.asarray(pos_list, dtype=np.float64),
            "mag": np.asarray(mags, dtype=np.float64),
            "ci": np.asarray(cis, dtype=np.float64),
        }


class JPLEphemeris:
    """Offline Solar System state vector loader backed by JPL DE421 or DE440s."""

    def __init__(self, bsp_path: Path | str | None = None, kernel: str = "de421") -> None:
        if bsp_path is None:
            fname = "de440s.bsp" if str(kernel).strip().lower() == "de440s" else "de421.bsp"
            bsp_path = default_data_dir() / fname
        self.path = Path(bsp_path)
        if not self.path.exists():
            raise FileNotFoundError(f"JPL kernel not found at {self.path}")
        self._spk = SPK.open(str(self.path))

    @staticmethod
    def _chain_for(body: str) -> list[tuple[int, int]]:
        key = body.strip().lower()
        if key not in _DE421_CHAINS:
            raise KeyError(f"Unsupported DE421 body '{body}'")
        return _DE421_CHAINS[key]

    def state_ssb_km(self, body: str, jd: float = 2451545.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_km, vel_km_per_day) relative to Solar System Barycenter at Julian date."""
        pos = np.zeros(3, dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        for center, target in self._chain_for(body):
            if (center, target) not in self._spk.pairs:
                if _BARYCENTRE_FALLBACK_LEGS.get(
                        body.strip().lower()) == (center, target):
                    # Recorded, never silent: bake summary reads
                    # used_fallbacks into ephemeris_fallbacks.
                    if not hasattr(self, "used_fallbacks"):
                        self.used_fallbacks = set()
                    self.used_fallbacks.add(
                        f"{body}: kernel has no centre segment, "
                        "system barycentre segment used")
                    continue
                raise KeyError((center, target))
            seg_pos, seg_vel = self._spk[center, target].compute_and_differentiate(jd)
            pos += np.asarray(seg_pos, dtype=np.float64)
            vel += np.asarray(seg_vel, dtype=np.float64)
        return pos, vel

    def state_ssb(self, body: str, jd: float = 2451545.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_au, vel_au_per_yr) relative to Solar System Barycenter at Julian date."""
        pos_km, vel_km_day = self.state_ssb_km(body, jd=jd)
        pos_au = pos_km / AU_TO_KM
        vel_au_yr = (vel_km_day / AU_TO_KM) * DAYS_PER_JULIAN_YR
        return pos_au, vel_au_yr

    def state_heliocentric(self, body: str, jd: float = 2451545.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_au, vel_au_per_yr) relative to the Sun at Julian date."""
        pos_b, vel_b = self.state_ssb(body, jd=jd)
        if body.strip().lower() == "sun":
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        pos_s, vel_s = self.state_ssb("Sun", jd=jd)
        return pos_b - pos_s, vel_b - vel_s

    def close(self) -> None:
        self._spk.close()


def _kepler_state_from_elements(
    a_val: float,
    ecc: float,
    inc_deg: float,
    node_deg: float,
    peri_deg: float,
    m0_deg: float,
    period_val: float,
    dt_vals: np.ndarray,
) -> np.ndarray:
    """Propagate Keplerian orbital elements across dt_vals (same units as period_val)."""
    n_rad = 2.0 * math.pi / max(float(period_val), 1e-12)
    m_arr = math.radians(float(m0_deg)) + n_rad * np.asarray(dt_vals, dtype=np.float64)
    ea = m_arr + float(ecc) * np.sin(m_arr)
    for _ in range(12):
        f = ea - float(ecc) * np.sin(ea) - m_arr
        fp = 1.0 - float(ecc) * np.cos(ea)
        ea = ea - f / np.maximum(fp, 1e-12)
    b = float(a_val) * math.sqrt(max(1.0 - float(ecc) ** 2, 1e-12))
    x_orb = float(a_val) * (np.cos(ea) - float(ecc))
    y_orb = b * np.sin(ea)
    inc = math.radians(float(inc_deg))
    node = math.radians(float(node_deg))
    argp = math.radians(float(peri_deg))
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    px, py, pz = cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si
    qx, qy, qz = -cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si
    return np.column_stack([px * x_orb + qx * y_orb, py * x_orb + qy * y_orb, pz * x_orb + qz * y_orb])


class SatelliteCatalogue:
    """Offline NASA/JPL SSD planetary satellite mean-element catalogue (`jpl_satellites_v1.npz`)."""

    def __init__(self, npz_path: Path | str | None = None) -> None:
        self.path = Path(npz_path) if npz_path is not None else (default_data_dir() / "jpl_satellites_v1.npz")
        if not self.path.exists():
            raise FileNotFoundError(f"Satellite catalogue not found at {self.path}")
        with np.load(self.path, allow_pickle=False) as d:
            self._data = {k: d[k] for k in d.files}
        self._records: list[dict[str, Any]] = []
        n = len(self._data["name"])
        for i in range(n):
            self._records.append(
                {
                    "name": str(self._data["name"][i]),
                    "code": str(self._data["code"][i]),
                    "parent": str(self._data["parent"][i]),
                    "a_km": float(self._data["a_km"][i]),
                    "e": float(self._data["e"][i]),
                    "peri_deg": float(self._data["peri_deg"][i]),
                    "M_deg": float(self._data["M_deg"][i]),
                    "inc_deg": float(self._data["inc_deg"][i]),
                    "node_deg": float(self._data["node_deg"][i]),
                    "period_days": float(self._data["period_days"][i]),
                    "retrograde": bool(self._data["retrograde"][i]),
                    "group": str(self._data["group"][i]),
                    "gm_km3_s2": float(self._data["gm_km3_s2"][i]),
                    "radius_km": float(self._data["radius_km"][i]),
                }
            )
        self.epoch_jd = float(self._data.get("epoch_jd", 2451545.0))

    def list_moons(
        self,
        parent: str | None = None,
        group: str | None = None,
        retrograde: bool | None = None,
    ) -> list[dict[str, Any]]:
        out = self._records
        if parent is not None:
            p = parent.strip().lower()
            out = [r for r in out if r["parent"].lower() == p]
        if group is not None:
            g = group.strip().lower()
            out = [r for r in out if r["group"].lower() == g]
        if retrograde is not None:
            out = [r for r in out if r["retrograde"] is bool(retrograde)]
        return out

    def get(self, name: str, parent: str | None = None) -> dict[str, Any]:
        q = name.strip().lower()
        p = parent.strip().lower() if parent else None
        for r in self._records:
            if p and r["parent"].lower() != p:
                continue
            if r["name"].lower() == q or r["code"] == name.strip():
                return r
        raise KeyError(f"Satellite '{name}' not found in JPL satellite catalogue")

    def propagate_orbit_km(self, name: str, jd_array: np.ndarray, parent: str | None = None) -> np.ndarray:
        rec = self.get(name, parent=parent)
        return _kepler_state_from_elements(
            a_val=rec["a_km"],
            ecc=rec["e"],
            inc_deg=rec["inc_deg"],
            node_deg=rec["node_deg"],
            peri_deg=rec["peri_deg"],
            m0_deg=rec["M_deg"],
            period_val=rec["period_days"],
            dt_vals=np.asarray(jd_array, dtype=np.float64) - self.epoch_jd,
        )


class SmallBodyCatalogue:
    """Offline pinned NASA/JPL Small-Body Database orbital catalogue (`jpl_sbdb_pinned.json`)."""

    def __init__(self, json_path: Path | str | None = None) -> None:
        self.path = Path(json_path) if json_path is not None else (default_data_dir() / "jpl_sbdb_pinned.json")
        if not self.path.exists():
            raise FileNotFoundError(f"SBDB catalogue not found at {self.path}")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.bodies: dict[str, dict[str, Any]] = payload["bodies"]

    def list_names(self) -> list[str]:
        return list(self.bodies.keys())

    def get(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        for k, v in self.bodies.items():
            if q == k.lower() or q == str(v.get("shortname", "")).lower() or q == str(v.get("spkid", "")).lower():
                return v
        for k, v in self.bodies.items():
            if q in k.lower() or q in str(v.get("fullname", "")).lower():
                return v
        raise KeyError(f"Small body '{query}' not found in pinned SBDB catalogue")


class ExoplanetCatalogue:
    """Offline pinned NASA Exoplanet Archive catalogue (`exoplanets_pinned.npz`)."""

    def __init__(self, npz_path: Path | str | None = None) -> None:
        self.path = Path(npz_path) if npz_path is not None else (default_data_dir() / "exoplanets_pinned.npz")
        if not self.path.exists():
            raise FileNotFoundError(f"Exoplanet catalogue not found at {self.path}")
        with np.load(self.path, allow_pickle=False) as d:
            self._rows: list[dict[str, Any]] = []
            for i in range(len(d["pl_name"])):
                self._rows.append(
                    {
                        "pl_name": str(d["pl_name"][i]),
                        "hostname": str(d["hostname"][i]),
                        "period_days": float(d["period_days"][i]),
                        "semi_major_au": float(d["semi_major_au"][i]),
                        "eccentricity": float(d["eccentricity"][i]),
                        "planet_radius_rearth": float(d["planet_radius_rearth"][i]),
                        "planet_mass_mearth": float(d["planet_mass_mearth"][i]),
                        "star_mass_msun": float(d["star_mass_msun"][i]),
                        "star_radius_rsun": float(d["star_radius_rsun"][i]),
                        "star_teff_k": float(d["star_teff_k"][i]),
                        "distance_pc": float(d["distance_pc"][i]),
                    }
                )

    def list_names(self) -> list[str]:
        return [r["pl_name"] for r in self._rows]

    def get(self, pl_name: str) -> dict[str, Any]:
        q = " ".join(pl_name.strip().lower().split())
        for r in self._rows:
            if " ".join(r["pl_name"].lower().split()) == q:
                return r
        raise KeyError(f"Exoplanet '{pl_name}' not found in pinned NASA Exoplanet Archive table")


class BinaryStarCatalogue:
    """Offline pinned visual binary orbital and physical catalogue (`binaries_pinned.json`)."""

    def __init__(self, json_path: Path | str | None = None) -> None:
        self.path = Path(json_path) if json_path is not None else (default_data_dir() / "binaries_pinned.json")
        if not self.path.exists():
            raise FileNotFoundError(f"Binary star catalogue not found at {self.path}")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.binaries: dict[str, dict[str, Any]] = payload["binaries"]

    def list_names(self) -> list[str]:
        return list(self.binaries.keys())

    def get(self, name: str) -> dict[str, Any]:
        q = name.strip().lower()
        for k, v in self.binaries.items():
            if q == k.lower() or q == v["primary"].lower() or q == v["secondary"].lower() or q.startswith(k.lower()):
                return v
        raise KeyError(f"Binary system '{name}' not found in pinned binary catalogue")

    def relative_orbit_au(self, name: str, t_yr_array: np.ndarray) -> np.ndarray:
        rec = self.get(name)
        return _kepler_state_from_elements(
            a_val=rec["semi_major_au"],
            ecc=rec["eccentricity"],
            inc_deg=rec["inclination_deg"],
            node_deg=0.0,
            peri_deg=0.0,
            m0_deg=0.0,
            period_val=rec["period_yr"],
            dt_vals=np.asarray(t_yr_array, dtype=np.float64),
        )
