"""A spiral loses its gas inside the Norma Cluster, for gas_stripping films.

Lengths are kiloparsecs, time is millions of years, speeds kpc per million years.
The scene sits still with the cluster: its giant galaxy is at the origin.

The spiral follows a real orbit in the cluster's pull, passing its middle at the
measured speed of ESO 137-001. Its gas is test particles in the spiral's own
pull, pushed by the hot gas it flies through (Gunn & Gott 1972): push = density
x speed squared / how much gas lies there. Particles do not push on each other,
swirls in the wind are a formula, and the wind starts more suddenly than in life.

Bright cluster galaxies start at their places in the 2MASS Redshift Survey
(Huchra et al. 2012). Its owners ask that the files are not passed on, so they
live in ``data/local-only`` and are never committed.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

TABLE = Path(__file__).resolve().parent.parent / "data" / "local-only" / "2mrs" / "raw" \
    / "catalog" / "2mrs_1175_done.dat"
GET_IT = ("the galaxy map is missing: download 2mrs_v240.tgz from "
          "http://tdc-www.harvard.edu/2mrs/ and unpack it into data/local-only/2mrs/raw")
G = 4.4985e-12                        # kpc^3 / Msun / Myr^2
KMS = 1.02271e-3                      # kpc per Myr
MPH = 2.23694e3                       # miles an hour in one km/s
LY = 3261.56                          # light years in one kpc

# -- the clock ------------------------------------------------------------
RATES = (9.0, 12.0, 150.0)            # million years a film second: falling in, stripping, the end
UP1, UP2 = (10.0, 13.0), (25.6, 29.0)
T0 = -125.0                           # cluster time at film second 0; closest pass is at 0


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _area(t, a: float, b: float):
    x = np.clip((np.asarray(t, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return (b - a) * (x ** 3 - 0.5 * x ** 4) + np.maximum(np.asarray(t) - b, 0.0)


def clock(t):
    """Million years, zero at the closest pass, at film second t."""
    return T0 + RATES[0] * np.asarray(t, dtype=np.float64) + (RATES[1] - RATES[0]) * _area(t, *UP1) \
        + (RATES[2] - RATES[1]) * _area(t, *UP2)


# -- the cluster ----------------------------------------------------------
M200, R200, CONC = 1.0e15, 2050.0, 5.0      # Suns, kpc: about the measured mass
SIGMA = 925.0                               # km/s along one line of sight (Woudt et al. 2008)
SPEED = 2010.0                              # km/s, "nearly 4.5 million miles an hour"
CLOSEST = 230.0                             # kpc; on the sky it is seen 180 from the middle
HEADING = np.array([0.0, 0.44, 0.898])     # the way it flies at the closest pass
ASIDE = np.array([-0.93, 0.2884, -0.2279])  # from the giant to the spiral at that moment
ASIDE = ASIDE - (ASIDE @ HEADING) * HEADING
ASIDE = ASIDE / np.linalg.norm(ASIDE)
HEADING = HEADING / np.linalg.norm(HEADING)
SPAN, STEP = (-400.0, 1900.0), 2.0
LOS = np.array([0.80, 0.52, 0.30]) / np.linalg.norm([0.80, 0.52, 0.30])   # away from us


def cluster_pull(p: np.ndarray) -> np.ndarray:
    """Pull of the cluster's mass, spread out the way simulations find (NFW)."""
    rs = R200 / CONC
    r = np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1.0)
    x = r / rs
    inside = M200 * (np.log1p(x) - x / (1 + x)) / (math.log1p(CONC) - CONC / (1 + CONC))
    return -G * inside * p / r ** 3


def _fly(p: np.ndarray, v: np.ndarray, start: float, table: np.ndarray) -> np.ndarray:
    """Leapfrog both ways from ``start`` onto the shared time table."""
    out = np.empty((len(table), *p.shape), np.float64)
    i0 = int(np.argmin(np.abs(table - start)))
    for way in (1, -1):
        x, u = p.copy(), v.copy()
        a = cluster_pull(x)
        i = i0
        while 0 <= i < len(table):
            out[i] = x
            h = u + 0.5 * way * STEP * a
            x = x + way * STEP * h
            a = cluster_pull(x)
            u = h + 0.5 * way * STEP * a
            i += way
    return out


@lru_cache(maxsize=1)
def path() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(SPAN[0], SPAN[1] + STEP, STEP)
    return t, _fly(CLOSEST * ASIDE[None], SPEED * KMS * HEADING[None], 0.0, t)[:, 0]


def _at(table: np.ndarray, when):
    """Smooth position (and speed) between table rows, by a cubic through four of them."""
    k = (np.asarray(when, dtype=np.float64) - SPAN[0]) / STEP
    i = np.clip(np.floor(k).astype(int), 1, len(table) - 3)
    f = (k - i).reshape(np.shape(k) + (1,) * (table.ndim - 1))
    a, b, c, d = table[i - 1], table[i], table[i + 1], table[i + 2]
    m0, m1 = 0.5 * (c - a), 0.5 * (d - b)
    p = b + f * (m0 + f * (3 * (c - b) - 2 * m0 - m1 + f * (2 * (b - c) + m0 + m1)))
    v = (m0 + f * (2 * (3 * (c - b) - 2 * m0 - m1) + 3 * f * (2 * (b - c) + m0 + m1))) / STEP
    return p, v


def spiral(when) -> np.ndarray:
    return _at(path()[1], when)[0]


def spiral_speed(when) -> np.ndarray:
    return _at(path()[1], when)[1]


def hot_gas(when) -> np.ndarray:
    """Density of the hot gas at the spiral, one at the closest pass. The start is sharpened."""
    r = np.linalg.norm(spiral(when), axis=-1)
    core = (1.0 + (CLOSEST / 200.0) ** 2) / (1.0 + (r / 200.0) ** 2)
    return core ** 0.95 * _s((np.asarray(when) + 40.0) / 45.0)


# -- the spiral's own pull ------------------------------------------------
DISC, DISC_A, DISC_B = 1.3e10, 2.6, 0.35
BULGE, BULGE_A = 2.0e9, 0.5
HALO, HALO_A = 2.5e11, 20.0
SCALE, EDGE = 2.9, 12.5               # stars: half the light inside 4.9 kpc, as measured
ARMS, PITCH, PATTERN = 2, 17.0, 0.0165
NORMAL = np.array([-0.50, -0.12, 0.857])


def _basis() -> np.ndarray:
    n = NORMAL / np.linalg.norm(NORMAL)
    a = np.cross([0.0, 1.0, 0.0], n)
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(n, a), n])


DISC_AXES = _basis()                  # rows: two across the disc, then its axis


def turn_rate(r: np.ndarray) -> np.ndarray:
    """How fast a star at radius r goes round, radians per million years."""
    r = np.maximum(np.asarray(r, dtype=np.float64), 0.05)
    v2 = G * (DISC * r ** 2 / (r ** 2 + (DISC_A + DISC_B) ** 2) ** 1.5
              + BULGE * r / (r + BULGE_A) ** 2 + HALO * r / (r + HALO_A) ** 2)
    return np.sqrt(v2) / r


class Gas:
    """Gas and the stars born from it, in the disc's own axes, on the graphics chip."""

    DT = 0.5
    BEGIN, STOP = -130.0, 420.0
    EVERY = 10.0

    def __init__(self, clouds: int = 5200, each: int = 76, sites: int = 330, brood: int = 16) -> None:
        import mlx.core as mx

        self.m = mx
        rng = np.random.default_rng(31)

        def disc(n):
            r = rng.gamma(2.0, 3.3, n * 3)
            r = r[(r > 0.25) & (r < 13.5)][:n]
            ang = rng.uniform(-math.pi, math.pi, n)
            # Clouds gather on the arms.
            lane = ang + np.log(np.maximum(r, 1.0) / 3.4) / math.tan(math.radians(PITCH))
            gap = 2 * math.pi / ARMS
            off = lane - 0.35 - np.round((lane - 0.35) / gap) * gap
            pull = rng.random(n) < 0.62
            return r, ang - np.where(pull, off * rng.uniform(0.75, 1.0, n), 0.0)

        r, a = disc(clouds)
        size = rng.uniform(0.10, 0.42, clouds) * (0.6 + r / 9.0)
        c = np.repeat(np.arange(clouds), each)
        n = len(c)
        rough = rng.normal(size=(n, 3)) * size[c, None] * np.array([1.0, 1.0, 0.35])
        # One cloud holds dense lumps and thin edges; the thin parts are blown out first.
        thin_cloud = np.exp(rng.normal(0.0, 0.75, clouds))
        thin = thin_cloud[c] * np.exp(rng.normal(0.0, 0.42, n))
        pos = np.stack([r[c] * np.cos(a[c]), r[c] * np.sin(a[c]), rng.normal(0, 0.07, clouds)[c]], 1) + rough
        # Nurseries: a small group of stars-to-be inside a dense lump.
        q = rng.choice(np.flatnonzero((r > 2.0) & (r < 11.0)), sites, replace=False)
        w = np.repeat(np.arange(sites), brood)
        young = pos[q * each][w] * [1, 1, 0] + rng.normal(0, 0.035, (len(w), 3))
        pos = np.concatenate([pos, young])
        thin = np.concatenate([thin, (thin_cloud[q] * rng.uniform(0.7, 2.4, sites))[w]])
        far = 1.8 + rng.exponential(8.2, sites)
        self.leave = mx.array(np.concatenate([np.full(n, 1e9), far[w]]).astype(np.float32))
        self.n_gas, self.n_new = n, len(w)
        self.site = w
        rad = np.hypot(pos[:, 0], pos[:, 1])
        self.r0 = rad
        self.thin = thin
        self.catch = mx.array((4.2e-4 * np.exp(np.minimum(rad, 14.0) / 4.0) * thin).astype(np.float32))
        om = turn_rate(rad)
        vel = np.stack([-pos[:, 1] * om, pos[:, 0] * om, np.zeros(len(pos))], 1)
        vel[:, :2] += rng.normal(0, 0.004, (len(pos), 2))
        # Swirls: smooth sideways-only waves carried along by the wind.
        k = rng.normal(size=(14, 3))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        k *= 2 * math.pi / np.geomspace(3.2, 30.0, 14)[:, None]
        d = np.cross(k, rng.normal(size=(14, 3)))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d *= 0.42 * (np.geomspace(3.2, 30.0, 14)[:, None] / 30.0) ** 0.33
        self.k, self.d = mx.array(k.astype(np.float32)), mx.array(d.astype(np.float32))
        self.ph = rng.uniform(0, 2 * math.pi, 14)
        self.kn = k
        self.keep: dict[int, tuple] = {}
        self.x, self.v = mx.array(pos.astype(np.float32)), mx.array(vel.astype(np.float32))
        self.born = mx.array(np.full(len(pos), 1e9, np.float32))
        self.step = 0                 # steps since BEGIN
        self.drift = np.zeros(3)      # how far the wind has blown
        self._save()

    def _save(self) -> None:
        self.keep[self.step] = (self.x, self.v, self.born, self.drift.copy())

    @property
    def now(self) -> float:
        return self.BEGIN + self.step * self.DT

    def _accel(self, x, v, when: float):
        m = self.m
        r2 = x[:, 0] ** 2 + x[:, 1] ** 2
        b = m.sqrt(x[:, 2] ** 2 + DISC_B ** 2)
        down = (r2 + (DISC_A + b) ** 2) ** -1.5
        s = m.sqrt(r2 + x[:, 2] ** 2 + 0.01)
        ball = G * (BULGE / (s * (s + BULGE_A) ** 2) + HALO / (s * (s + HALO_A) ** 2))
        flat = G * DISC * down
        a = -x * m.stack([flat + ball, flat + ball, flat * (DISC_A + b) / b + ball], 1)
        rho = float(hot_gas(when))
        if rho > 0.0:
            wind = DISC_AXES @ -spiral_speed(when)
            u = wind / np.linalg.norm(wind)
            behind = m.maximum(x @ m.array(u.astype(np.float32)), 0.0)
            ph = m.array((self.ph - self.kn @ self.drift).astype(np.float32))
            swirl = m.sin(x @ self.k.T + ph) @ self.d
            gust = m.array(wind.astype(np.float32)) + swirl * (0.35 + 0.65 * m.clip(behind / 14.0, 0, 1))[:, None]
            rel = gust - v
            speed = m.sqrt((rel * rel).sum(axis=1))
            # Lifted clouds swell and catch more wind.
            catch = self.catch * (1.0 + 0.05 * m.minimum(behind, 26.0))
            catch = m.where(self.born < 1e8, 0.0, catch)        # stars feel no wind
            a = a + (rho * catch * speed)[:, None] * rel
            self._u, self._behind = u, behind
        else:
            self._behind = None
        return a

    def _forward(self) -> None:
        m, dt = self.m, self.DT
        t = self.now
        a = self._accel(self.x, self.v, t)
        half = self.v + 0.5 * dt * a
        self.x = self.x + dt * half
        self.v = half + 0.5 * dt * self._accel(self.x, half, t + dt)
        if self._behind is not None:
            self.born = m.where((self.born > 1e8) & (self._behind > self.leave), t + dt, self.born)
        self.drift = self.drift + dt * (DISC_AXES @ -spiral_speed(t))
        self.step += 1
        m.eval(self.x, self.v, self.born)
        if self.step % int(self.EVERY / dt) == 0 and self.step not in self.keep:
            self._save()

    def to(self, when: float):
        """Positions, speeds and birth times at this moment."""
        when = min(max(when, self.BEGIN), self.STOP)
        want = int(math.floor((when - self.BEGIN) / self.DT + 1e-9))
        best = max(k for k in self.keep if k <= want)
        if want < self.step or best > self.step:
            self.x, self.v, self.born, self.drift = self.keep[best]
            self.step = best
        while self.step < want:
            self._forward()
        return self.x + self.v * (when - self.now), self.v, self.born


# -- the crowd ------------------------------------------------------------
@lru_cache(maxsize=1)
def crowd() -> dict[str, Any]:
    """Cluster galaxies: orbits (time, galaxy, xyz), drawn radius, light and kind.

    kind: 0 round and golden, 1 golden disc, 2 blue spiral.
    """
    if not TABLE.exists():
        raise FileNotFoundError(GET_IT)
    rng = np.random.default_rng(2)
    rows = [x.split() for x in TABLE.read_text().splitlines() if not x.startswith("#")]
    ra, dec, k, v = (np.array([float(r[i]) for r in rows]) for i in (1, 2, 5, 24))
    kind = np.array([r[22] for r in rows])
    ra0, dec0 = 243.766, -60.907                      # ESO 137-006, the giant in the middle
    x, y = (ra - ra0) * np.cos(np.radians(dec)), dec - dec0
    ok = (np.hypot(x, y) < 1.9) & (np.abs(v - 4871.0) < 2700.0)
    kpc = 68000.0 * math.pi / 180.0                   # one degree at 68 million parsecs
    sky = np.stack([x[ok], y[ok]], 1) * kpc
    light = 10.0 ** (-0.4 * (k[ok] - 9.5))
    speed, listed = v[ok] - 4871.0, kind[ok]
    centre = np.argmin(np.hypot(*sky.T))
    keep = np.arange(len(sky)) != centre
    sky, light, speed, listed = sky[keep], light[keep], speed[keep], listed[keep]
    real = len(sky)
    # Depth is unknown: draw it from the same spread as the places on the sky.
    depth = rng.permutation(np.hypot(*sky.T)) * rng.choice([-1, 1], real) * rng.uniform(0.3, 1.0, real)
    e1 = np.cross([0, 0, 1.0], LOS)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(LOS, e1)
    p = sky[:, :1] * e1 + sky[:, 1:] * e2 + depth[:, None] * LOS
    u = speed[:, None] * LOS + rng.normal(0, SIGMA, (real, 1)) * e1 + rng.normal(0, SIGMA, (real, 1)) * e2
    # Fainter ones, invented, spread like the real ones.
    faint = 520
    r = rng.gamma(2.0, 420.0, faint).clip(60.0, 3000.0)
    d = rng.normal(size=(faint, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    slow = 1.0 / np.sqrt(1.0 + r / 2200.0)
    p = np.concatenate([p, d * r[:, None]])
    u = np.concatenate([u, rng.normal(0, SIGMA, (faint, 3)) * slow[:, None]])
    light = np.concatenate([light, 0.05 + 0.25 * rng.random(faint) ** 2.5])
    spiral_like = np.array([s[:1] in "123456789" and s[:2] not in ("98", "20", "19") for s in listed])
    early = np.array([s.startswith("-") for s in listed])
    pick = rng.random(real)
    kinds = np.where(early, np.where(pick < 0.6, 0, 1), np.where(spiral_like, 2, np.where(pick < 0.5, 1, 0)))
    kinds = np.concatenate([kinds, np.where(rng.random(faint) < 0.12 + 0.25 * (r > 900), 2,
                                            rng.integers(0, 2, faint))])
    t = path()[0]
    return {"t": t, "p": _fly(p, u * KMS, -60.0, t).astype(np.float32), "real": real, "kind": kinds,
            "light": light, "r": 10.0 * np.clip(light, 0.04, 6.0) ** 0.42}


def crowd_at(when: float) -> np.ndarray:
    return _at(crowd()["p"], when)[0]


# Other spirals that dive through during the last shot: when each passes closest.
DIVERS = 26


@lru_cache(maxsize=1)
def divers() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(19)
    t = path()[0]
    end = float(clock(35.0))
    close = np.linspace(130.0, end + 10.0, DIVERS) + rng.uniform(-30, 30, DIVERS)
    d = rng.normal(size=(DIVERS, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.cross(d, rng.normal(size=(DIVERS, 3)))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    far = rng.uniform(180.0, 560.0, DIVERS)
    p = np.stack([_fly((far[i] * d[i])[None], (rng.uniform(1500, 2000) * KMS * a[i])[None],
                       2.0 * round(close[i] / 2.0), t)[:, 0] for i in range(DIVERS)], 1)
    return {"p": p, "close": close, "spin": rng.uniform(0, 2 * math.pi, DIVERS)}


# -- for the rig ----------------------------------------------------------
def camera_lookup(name: str, t: float = 0.0) -> np.ndarray:
    key = name.strip().lower()
    if key == "spiral":
        return spiral(float(clock(t)))
    if key == "cluster":
        return np.zeros(3)
    if key == "tail":                 # a little way behind the spiral
        w = float(clock(t))
        v = spiral_speed(w)
        return spiral(w) - 26.0 * v / np.linalg.norm(v)
    raise ValueError(f"unknown camera target {name!r}: use Spiral, Tail or Cluster")


def bake_norma(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t = np.arange(int(round(float(spec.duration_sec) * float(spec.fps)))) / float(spec.fps)
    when = clock(t)
    v = float(np.linalg.norm(spiral_speed(0.0))) / KMS
    track = {"myr": when - T0, "spiral": spiral(when), "speed": spiral_speed(when)}
    truth = {"norma_speed_km_s": round(v, 1), "norma_speed_mph_million": round(v * MPH / 1e6, 3),
             "norma_gas_f_million": 180.0, "norma_distance_mly": 220.0,
             "norma_tail_ly": round(80.0 * LY, -4)}
    return track, truth
