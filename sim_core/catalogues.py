"""Star catalogue (HYG v4.4) and planetary ephemeris (JPL DE421) loaders."""

from __future__ import annotations

import csv
import gzip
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


class HYGCatalogue:
    """Loader and 6D coordinate converter for the local HYG v4.4 star database."""

    def __init__(self, csv_gz_path: Path | str | None = None) -> None:
        if csv_gz_path is None:
            csv_gz_path = default_data_dir() / "hyg_v44.csv.gz"
        self.path = Path(csv_gz_path)
        if not self.path.exists():
            raise FileNotFoundError(f"HYG catalogue not found at {self.path}")

        self.rows: list[dict[str, str]] = []
        self._by_proper: dict[str, int] = {}
        self._by_gl: dict[str, int] = {}
        self._by_bayer_con: dict[str, int] = {}
        self._by_hip: dict[int, int] = {}
        self._by_hd: dict[int, int] = {}
        self._by_hr: dict[int, int] = {}
        self._by_id: dict[int, int] = {}
        self._load()

    def _load(self) -> None:
        with gzip.open(self.path, "rt", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                self.rows.append(row)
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

    def to_6d_state(
        self,
        row: dict[str, str],
        r0_kpc: float = DEFAULT_R0_KPC,
    ) -> StarRecord:
        """Convert one HYG CSV row into a 6D heliocentric and galactocentric StarRecord."""
        hyg_id = int(row["id"])
        hip = _parse_int(row.get("hip"))
        proper = (row.get("proper") or "").strip()
        bayer = (row.get("bayer") or "").strip()
        con = (row.get("con") or "").strip()
        gl = (row.get("gl") or "").strip()

        mag = _parse_float(row.get("mag"))
        ci = _parse_float(row.get("ci"))
        ra_hr = _parse_float(row.get("ra"))
        dec_deg = _parse_float(row.get("dec"))
        dist_pc = _parse_float(row.get("dist"))
        pmra = _parse_float(row.get("pmra"))
        pmdec = _parse_float(row.get("pmdec"))
        rv = _parse_float(row.get("rv"))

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

    def get_star(self, query: str | int, r0_kpc: float = DEFAULT_R0_KPC) -> StarRecord:
        """Resolve a star by proper name, alias, Gliese ID, Bayer designation, HIP, or HYG ID."""
        idx = self._resolve_row_index(query)
        return self.to_6d_state(self.rows[idx], r0_kpc=r0_kpc)

    def brightest_named_stars(
        self,
        n: int = 20,
        r0_kpc: float = DEFAULT_R0_KPC,
    ) -> list[StarRecord]:
        """Return the top n brightest stars with proper IAU names (excluding Sol)."""
        named = [
            row
            for row in self.rows
            if (row.get("proper") or "").strip() and (row.get("proper") or "").strip() != "Sol"
        ]
        named.sort(key=lambda r: _parse_float(r.get("mag")))
        return [self.to_6d_state(row, r0_kpc=r0_kpc) for row in named[:n]]

    def background_stars(self, mag_limit: float = 6.5) -> dict[str, np.ndarray]:
        """Return vectorized heliocentric positions (pc), magnitudes, and B-V color indices."""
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
    """Offline Solar System state vector loader backed by JPL DE421."""

    def __init__(self, bsp_path: Path | str | None = None) -> None:
        if bsp_path is None:
            bsp_path = default_data_dir() / "de421.bsp"
        self.path = Path(bsp_path)
        if not self.path.exists():
            raise FileNotFoundError(f"JPL DE421 kernel not found at {self.path}")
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
