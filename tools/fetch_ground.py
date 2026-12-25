"""Fetch real ground for a flight: only the piece we need of a huge public map.

    python -m tools.fetch_ground mars_coprates

Reads a few thousand rows of a NASA/USGS map over the network and saves one small file,
data/dem/ground/<site>.npz, as seen from straight above the site. Usually under 40 MB.
"""
from __future__ import annotations

import http.client
import json
import math
import struct
import sys
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SITES, OUT = ROOT / "data" / "ground_sites.json", ROOT / "data" / "dem" / "ground"
TYPES = {1: "B", 2: "s", 3: "H", 4: "I", 12: "d", 16: "Q"}


class Remote:
    """A file on a server, read in pieces."""

    def __init__(self, url: str) -> None:
        self.here = threading.local()
        for _ in range(4):
            self.at = urllib.parse.urlsplit(url)
            c = http.client.HTTPSConnection(self.at.netloc, timeout=60)
            c.request("HEAD", self.at.path, headers={"User-Agent": "ground-fetch/1.0"})
            r = c.getresponse()
            r.read()
            c.close()
            if r.status not in (301, 302, 307, 308):
                break
            url = urllib.parse.urljoin(url, r.headers["Location"])
            if not urllib.parse.urlsplit(url).scheme == "https":
                raise SystemExit("The server sent us somewhere that isn't secure")
        if r.status != 200:
            raise SystemExit(f"The server answered {r.status}")

    def read(self, start: int, size: int) -> bytes:
        for tries in range(5):
            try:
                if getattr(self.here, "c", None) is None:
                    self.here.c = http.client.HTTPSConnection(self.at.netloc, timeout=60)
                self.here.c.request("GET", self.at.path, headers={
                    "Range": f"bytes={start}-{start + size - 1}", "User-Agent": "ground-fetch/1.0"})
                r = self.here.c.getresponse()
                if r.status != 206:
                    r.close()
                    raise OSError(f"status {r.status}")
                got = r.read()
                if len(got) == size:
                    return got
            except (OSError, http.client.HTTPException):
                pass
            self.here.c = None
        raise SystemExit("The server stopped answering. Try again later")


class Map:
    """An uncompressed TIFF whose strips are single rows, one colour after another."""

    def __init__(self, url: str) -> None:
        self.f = Remote(url)
        head = self.f.read(0, 16)
        self.e = "<" if head[:2] == b"II" else ">"
        big = struct.unpack(self.e + "H", head[2:4])[0] == 43
        at = struct.unpack(self.e + ("Q" if big else "I"), head[8:16] if big else head[4:8])[0]
        size, n = (20, struct.unpack(self.e + "Q", self.f.read(at, 8))[0]) if big else (12, struct.unpack(self.e + "H", self.f.read(at, 2))[0])
        raw, self.tags = self.f.read(at + (8 if big else 2), size * n), {}
        for k in range(n):
            e = raw[k * size:(k + 1) * size]
            tag, kind = struct.unpack(self.e + "HH", e[:4])
            count = struct.unpack(self.e + ("Q" if big else "I"), e[4:12] if big else e[4:8])[0]
            if kind not in TYPES:
                continue
            need, value = count * struct.calcsize(TYPES[kind]), e[12:] if big else e[8:]
            if need > len(value):
                value = self.f.read(struct.unpack(self.e + ("Q" if big else "I"), value)[0], need)
            self.tags[tag] = value[:need] if kind == 2 else np.frombuffer(value[:need], self.e + TYPES[kind])
        t = self.tags
        self.w, self.h, self.bands = int(t[256][0]), int(t[257][0]), int(t.get(277, [1])[0])
        self.kind = np.dtype({(16, 2): "i2", (8, 1): "u1", (16, 1): "u2"}[int(t[258][0]), int(t.get(339, [1])[0])]).newbyteorder(self.e)
        if int(t[259][0]) != 1 or int(t[278][0]) != 1 or (self.bands > 1 and int(t[284][0]) != 2):
            raise SystemExit("This map is stored in a way the tool can't read")
        self.rows = t[273]

    def patch(self, y0: int, y1: int, step: int, x0: int, width: int) -> np.ndarray:
        """Rows y0 to y1, every `step`, and `width` columns from x0, going round the back if it has to."""
        size = self.kind.itemsize
        parts = [(x0 % self.w, min(width, self.w - x0 % self.w))]
        if parts[0][1] < width:
            parts.append((0, width - parts[0][1]))
        jobs = [(b, y) for b in range(self.bands) for y in range(max(y0, 0), min(y1, self.h), step)]

        def row(job):
            start = int(self.rows[job[0] * self.h + job[1]])
            return b"".join(self.f.read(start + a * size, n * size) for a, n in parts)

        with ThreadPoolExecutor(12) as pool:
            got = np.frombuffer(b"".join(pool.map(row, jobs)), self.kind)
        return got.reshape(self.bands, -1, width)[:, :, ::step]


def from_above(m: Map, about: dict, lat: float, lon: float, side_km: float, cells: int) -> np.ndarray:
    """The map around a place, on a flat grid touching the planet there: x east, y north."""
    import cv2

    radius, per_km = about["radius_km"], m.w / (2 * math.pi * about["radius_km"])
    v = ((np.arange(cells) + 0.5) / cells - 0.5) * side_km / radius
    x, y = np.meshgrid(v, v)
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    a, o = math.radians(lat), math.radians(lon)
    lats = np.arcsin(np.clip(z * math.sin(a) + y * math.cos(a), -1, 1))
    lons = np.arctan2(x, z * math.cos(a) - y * math.sin(a)) + o
    px = (lons - math.radians(about["left_lon"])) * radius * per_km
    py = (math.pi / 2 - lats) * radius * per_km
    step = max(1, int(side_km / cells * per_km * 0.75))
    x0, x1, y0, y1 = int(px.min()) - 3 * step, int(px.max()) + 4 * step, int(py.min()) - 3 * step, int(py.max()) + 4 * step
    y0 = max(y0, 0)
    got = m.patch(y0, y1, step, x0, (x1 - x0) // step * step)
    print(f"  {side_km:g} km: {got.shape[1]} rows of {got.shape[2]}", flush=True)
    gx, gy = ((px - 0.5 - x0) / step).astype(np.float32), ((py - 0.5 - y0) / step).astype(np.float32)
    out = []
    for band in got:
        band = band.astype(np.float32)
        if m.kind.kind == "i":
            hole = band <= -32000
            if hole.any():
                band[hole] = np.median(band[~hole]) if (~hole).any() else 0
        out.append(cv2.remap(band, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out, axis=-1)


def main() -> int:
    book = json.loads(SITES.read_text())
    if len(sys.argv) != 2 or sys.argv[1] not in book["sites"]:
        raise SystemExit(__doc__ + "\nPlaces: " + ", ".join(book["sites"]))
    name, site = sys.argv[1], book["sites"][sys.argv[1]]
    save = {"lat": site["lat"], "lon": site["lon"], "outer_km": site["outer_km"], "inner_km": site["inner_km"]}
    for what in ("height", "colour"):
        if what not in site:
            continue
        about = book["maps"][site[what]]
        print(f"{name}: {what}", flush=True)
        m = Map(about["url"])
        for part in ("outer", "inner"):
            km = site[part + "_km"]
            cells = min(2048, int(km * 1000 / about["meters"] * 1.1))
            got = from_above(m, about, site["lat"], site["lon"], km, cells)
            if what == "height":
                save[f"{part}_height"] = np.round(got[..., 0] * about["scale_m"]).astype(np.int16)
            else:
                save[f"{part}_colour"] = np.clip(np.round(got), 0, 255).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", **save)
    print(f"{OUT / (name + '.npz')}  {(OUT / (name + '.npz')).stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
