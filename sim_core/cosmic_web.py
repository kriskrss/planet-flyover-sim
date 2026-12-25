"""The real galaxies around us, and the way gravity makes them stream.

Lengths are millions of parsecs (Mpc), we sit at the origin, x points to the
middle of the Milky Way and z to its north pole. Positions come from the 2MASS
Redshift Survey (Huchra et al. 2012). Its owners ask that the files are not
passed on, so they live in ``data/local-only`` and are never committed.

Distance is recession speed over 70 km/s per Mpc, so it is approximate. Galaxies
falling about inside a cluster look stretched along our line of sight; each
cluster is squeezed back to be as deep as it is wide. The streams come from the
galaxies' own light standing in for mass, in the simplest theory of gravity on
large scales. They are a guide to the real flow, not a measurement of it.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent.parent / "data" / "local-only" / "2mrs"
TABLE = HERE / "raw" / "catalog" / "2mrs_1175_done.dat"
SHA256 = "bdcde897dc888e3ecc4123064de47dd15e8d7a7f3fc714d1f379bdde8b70042d"   # the .tgz
GET_IT = ("the galaxy map is missing: download 2mrs_v240.tgz from "
          "http://tdc-www.harvard.edu/2mrs/ and unpack it into data/local-only/2mrs/raw")
H0 = 70.0
SPEED = 620.0                         # km/s, our group of galaxies against the oldest light
REACH = 230.0                         # farther out the survey sees too few galaxies
BOX, CELLS, SMOOTH = 640.0, 160, 5.0
# Neighbours whose speed says nothing about their distance (Mpc).
NEAR = {"MESSIER_031": 0.78, "MESSIER_033": 0.86, "MESSIER_032": 0.78, "MESSIER_110": 0.80,
        "MESSIER_081": 3.6, "MESSIER_082": 3.5, "NGC_5128": 3.7, "NGC_0253": 3.5,
        "MESSIER_083": 4.6, "NGC_4945": 3.6, "MESSIER_094": 4.7, "MESSIER_101": 6.6,
        "MESSIER_051a": 8.0, "NGC_6946": 7.0, "IC_0342": 3.3, "NGC_2403": 3.2,
        "Circinus_Galaxy": 4.2, "MAFFEI_1": 3.4}


def toward(l: float, b: float) -> np.ndarray:
    l, b = math.radians(l), math.radians(b)
    return np.array([math.cos(b) * math.cos(l), math.cos(b) * math.sin(l), math.sin(b)])


HEADING = toward(276.0, 30.0)         # where our group moves
PLACES = {                            # direction and distance of the famous crowds
    "Home": np.zeros(3),
    "Virgo": 16.5 * toward(283.8, 74.4),
    "Great Attractor": 68.0 * toward(325.3, -7.2),
    "Shapley": 200.0 * toward(312.0, 30.7),
    "Perseus": 74.0 * toward(150.6, -13.3),
    "Coma": 100.0 * toward(58.1, 88.0),
}

MIDDLE = np.array([11.0, -40.0, 9.0])       # of our home supercluster, as the streams draw it
# Film seconds: when each crowd lights up, our own stream runs out, our supercluster
# turns gold, and all the other streams appear.
LIT = {"Great Attractor": 11.8, "Virgo": 15.0, "Shapley": 28.8, "Perseus": 28.8, "Coma": 28.8}
OURS, GOLD, FLOW = (14.4, 17.6), (17.4, 21.4), (27.2, 31.2)
TAGS = {                              # words, small second line, first and last second
    "Great Attractor": ("Great Attractor", "about 220 million light years", 12.0, 15.6),
    "Virgo": ("Virgo", "", 15.4, 18.0),
    "Home": ("You are here", "", 21.0, 27.0),
    "Shapley": ("Shapley", "", 30.0, 34.6),
    "Perseus": ("Perseus", "", 30.0, 34.6),
    "Coma": ("Coma", "", 30.0, 34.6),
}


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    for key, p in {**PLACES, "Between": 0.45 * PLACES["Great Attractor"],
                    "Supercluster": MIDDLE}.items():
        if key.lower() == name.strip().lower():
            return np.array(p)
    raise ValueError(f"unknown camera target {name!r}: use Home, Between, Supercluster or a crowd's name")


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _groups(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Friends of friends, reaching much farther along the line of sight."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(p).query_pairs(7.0, output_type="ndarray")
    a, b = pairs.T
    mid = p[a] + p[b]
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    gap = p[a] - p[b]
    along = np.abs(np.sum(gap * mid, axis=1))
    across = np.sqrt(np.maximum(np.sum(gap * gap, axis=1) - along ** 2, 0.0))
    ok = (across < 0.42 * np.clip((d[a] + d[b]) / 100.0, 0.35, 2.2)) & (along < 5.5)
    n = len(p)
    return connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), (n, n)),
                                directed=False)[1]


@lru_cache(maxsize=1)
def galaxies() -> dict[str, np.ndarray]:
    if not TABLE.exists():
        raise FileNotFoundError(GET_IT)
    rows = [x.split() for x in TABLE.read_text().splitlines() if not x.startswith("#")]
    l, b, k, v = (np.array([float(r[i]) for r in rows]) for i in (3, 4, 5, 24))
    name = np.array([r[28] if len(r) > 28 else "" for r in rows])
    u = np.stack([np.cos(np.radians(b)) * np.cos(np.radians(l)),
                  np.cos(np.radians(b)) * np.sin(np.radians(l)), np.sin(np.radians(b))], 1)
    # Speeds as seen from our group of galaxies (Karachentsev & Makarov 1996).
    d = (v + 316.0 * (u @ toward(93.0, -4.0))) / H0
    known = np.isin(name, list(NEAR))
    d[known] = [NEAR[x] for x in name[known]]
    # Virgo's galaxies fall about so fast that speed cannot place them: put them together.
    virgo = (u @ toward(283.8, 74.4) > math.cos(math.radians(6.5))) & (v < 2700.0) & ~known
    d[virgo] = 16.5 + np.random.default_rng(3).normal(0.0, 1.1, virgo.sum())
    known |= virgo
    ok = (d > 2.0) & (d < REACH) | known
    u, d, k, b, known, name = u[ok], d[ok], k[ok], b[ok], known[ok], name[ok]
    g = _groups(u * d[:, None], d)
    order = np.argsort(g, kind="stable")
    cut = np.flatnonzero(np.diff(g[order])) + 1
    size = np.ones(len(d))
    for m in np.split(order, cut):
        size[m] = len(m)
        m = m[~known[m]]
        if len(m) < 5:
            continue
        mid, middle = np.median(d[m]), u[m].mean(axis=0)
        wide = mid * np.sqrt(np.sum((u[m] - middle) ** 2, axis=1).mean() / 2.0)
        deep = np.std(d[m])
        d[m] = mid + (d[m] - mid) * min(1.0, wide / max(deep, 1e-6))
    light = 10.0 ** (-0.4 * (k - 25.0 - 5.0 * np.log10(d) + 24.2))    # 1 is a typical big galaxy
    return {"p": u * d[:, None], "d": d, "b": b, "light": light, "crowd": size, "left_out":
            np.array(int((~ok).sum())), "listed": np.array(len(ok)), "name": name}


@lru_cache(maxsize=1)
def flow() -> tuple[np.ndarray, np.ndarray]:
    """Stream speed (km/s, three grids) and how crowded each cell is."""
    g = galaxies()
    p, d, light, b = g["p"], g["d"], g["light"], g["b"]
    # Far away only the brightest galaxies are listed; make up for the rest.
    faint = 10.0 ** (-0.4 * (11.75 - 25.0 - 5.0 * np.log10(d) + 24.2))
    w = light * np.minimum(np.exp(faint), 12.0)
    # The strip our own galaxy hides is filled from the strips beside it (for the pull only).
    edge = (np.abs(b) > 5.0) & (np.abs(b) < 10.0)
    nb = np.radians(np.sign(b[edge]) * (10.0 - np.abs(b[edge])))
    lon = np.arctan2(p[edge, 1], p[edge, 0])
    fill = d[edge, None] * np.stack([np.cos(nb) * np.cos(lon), np.cos(nb) * np.sin(lon), np.sin(nb)], 1)
    q, w = np.concatenate([p, fill]), np.concatenate([w, w[edge]])
    cell = BOX / CELLS
    x = (np.arange(CELLS) + 0.5) * cell - BOX / 2
    rho, _ = np.histogramdd(q, bins=CELLS, range=[[-BOX / 2, BOX / 2]] * 3, weights=w)
    rr = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    inside = rr < REACH
    delta = np.where(inside, rho / rho[inside].mean() - 1.0, 0.0)
    k = 2 * np.pi * np.fft.fftfreq(CELLS, cell)
    kz = 2 * np.pi * np.fft.rfftfreq(CELLS, cell)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    f = np.fft.rfftn(delta) * np.exp(-0.5 * k2 * SMOOTH ** 2)
    crowd = np.fft.irfftn(f, s=delta.shape)
    k2[0, 0, 0] = 1.0
    push = 1j * H0 * 0.42 * f / k2                 # growth over light bias, about 0.42
    push[0, 0, 0] = 0.0
    v = np.stack([np.fft.irfftn(push * kk, s=delta.shape) for kk in
                  (k[:, None, None], k[None, :, None], kz[None, None, :])], -1)
    return v.astype(np.float32), crowd.astype(np.float32)


def speed_at(p: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    v = flow()[0]
    c = (np.asarray(p, dtype=np.float64) + BOX / 2).T / (BOX / CELLS) - 0.5
    return np.stack([map_coordinates(v[..., i], c, order=1, mode="nearest") for i in range(3)], -1)


TRACE = 90


def _drift(x: np.ndarray, step: float) -> np.ndarray:
    """One step along the pull; slow places are crossed slowly."""
    v = speed_at(x)
    mid = x + 0.5 * step * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 140.0)
    v = speed_at(mid)
    return x + step * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 140.0)


def _settle(x: np.ndarray) -> np.ndarray:
    """Where each place ends up when it follows the pull to the end."""
    for _ in range(260):
        v = speed_at(x)
        x = x + 1.5 * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 60.0)
    return x


@lru_cache(maxsize=1)
def our_end() -> np.ndarray:
    return _settle(np.zeros((1, 3)))[0]


def is_ours(x: np.ndarray) -> np.ndarray:
    """A supercluster is every place whose stream ends where ours does (Tully et al. 2014)."""
    return np.linalg.norm(_settle(np.array(x, dtype=np.float64)) - our_end(), axis=1) < 8.0


@lru_cache(maxsize=1)
def our_galaxies() -> np.ndarray:
    g = galaxies()
    out = np.zeros(len(g["d"]), dtype=bool)
    near = np.flatnonzero(g["d"] < 150.0)
    out[near] = is_ours(g["p"][near])
    return out


@lru_cache(maxsize=1)
def streams(count: int = 2600, home: int = 1300) -> dict[str, np.ndarray]:
    """Lines that follow the pull from scattered starts to wherever it leads.

    The first is ours, then come those of our own supercluster, then all the rest.
    """
    rng = np.random.default_rng(11)

    def scatter(n: int) -> np.ndarray:
        d = rng.normal(size=(n, 3))
        return d * (150.0 * rng.random(n) ** (1 / 3) / np.linalg.norm(d, axis=1))[:, None]

    d = scatter(count)
    d = d[~is_ours(d)]
    box = MIDDLE + rng.uniform(-90.0, 90.0, (16000, 3))
    inside = box[is_ours(box)][:home]
    x = np.concatenate([np.zeros((1, 3)), inside, d])
    path = [x.copy()]
    for _ in range(TRACE - 1):
        x = _drift(x, 0.9)
        path.append(x.copy())
    p = np.stack(path, 1)                        # stream, step, xyz
    names = [n for n in PLACES if n != "Home"]
    far = np.stack([np.linalg.norm(p[:, -1] - PLACES[n], axis=1) for n in names], 1)
    ends = np.where(far.min(axis=1) < 32.0, far.argmin(axis=1), -1)
    ours = np.arange(len(p)) <= len(inside)
    return {"p": p, "ends": ends, "names": np.array(names), "ours": ours,
            "length": np.linalg.norm(np.diff(p, axis=1), axis=2).sum(axis=1)}


def bake_web(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t = np.arange(int(round(float(spec.duration_sec) * float(spec.fps)))) / float(spec.fps)
    g, v = galaxies(), speed_at(np.zeros((1, 3)))[0]
    fast = float(np.linalg.norm(v))
    end = streams()["p"][0, -1]
    truth = {"web_speed_km_s": SPEED, "web_galaxies_listed": int(g["listed"]),
             "web_galaxies_drawn": int(len(g["d"])),
             "web_calculated_pull_km_s": round(fast, 1),
             "web_pull_off_measured_deg": round(math.degrees(math.acos(float(v @ HEADING) / fast)), 1),
             "web_galaxies_in_our_supercluster": int(our_galaxies().sum()),
             "web_our_supercluster_long_mpc": round(float(np.ptp(np.percentile(
                 galaxies()["p"][our_galaxies()], [2, 98], axis=0), axis=0).max()), 0),
             "web_our_stream_ends_short_mpc": round(float(np.linalg.norm(end - PLACES["Great Attractor"])), 1)}
    return {"km": SPEED * t}, truth
