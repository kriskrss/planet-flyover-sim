"""Our galaxy's far future, for far_future films.

Three things on one clock: two small galaxies falling into ours, the merger with
Andromeda (from galaxy_merger), and the real galaxies around us (cosmic_web)
carried off as space stretches.

Units and axes are those of galaxy_merger: kpc, million years, solar masses, and
the usual galactic axes turned half a turn about x. ``flip`` turns the galaxy
map (millions of parsecs) into the same axes.

The small galaxies start from their measured places and speeds today: Sagittarius
from Vasiliev and Belokurov 2020 (arXiv 2006.02929), the Large Magellanic Cloud
from Vasiliev, Belokurov and Erkal 2021 (arXiv 2009.10726). Friction on the Cloud
is tuned so that it merges 2.4 billion years from now (Cautun et al. 2019, arXiv
1809.09116; their range is 1.6 to 3.6).
"""
from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

from sim_core import galaxy_merger as gm

AXES = np.array([1.0, -1.0, -1.0])      # galaxy map or usual galactic axes -> scene
H0, MATTER = 70.0, 0.31                 # km/s per Mpc, share of matter; the rest is steady dark energy
MPC_TO_MLY = 3.26156
HORIZON_GYR = 100.0                     # about when nothing beyond our own galaxy is within reach
SETTLED_GYR = 7.0                       # the merged galaxy's own clock slows down after this
SLOW_GYR_S = 0.08                       # and moves at most this fast

# Today's place (kpc) and speed (km/s) about the middle of the Milky Way, usual axes.
SGR = {"x": (17.5, 2.5, -6.5), "v": (237.9, -24.3, 209.0)}
LMC = {"x": (-0.6, -41.3, -27.1), "v": (-63.9, -213.8, 206.6)}
SGR_START, LMC_START, HAND_OVER = -3000.0, -900.0, gm.CONTACT_MYR
DT = 1.0
LMC_HALO = 1.5e11                       # what friction acts on (Erkal et al.: at least 1.2e11)
LMC_DRAG = 2.95                         # tuned: merged 2.4 billion years from now
GONE_KPC = 10.0                         # closer than this counts as merged, as in Cautun et al.


def flip(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) * AXES


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# -- clocks ---------------------------------------------------------------
def sim_actor(actor: Any, duration: float) -> NS:
    """The merger's own clock: the counter's, until the merged galaxy has settled."""
    keys = [tuple(k) for k in actor.clock_keys if k[1] <= SETTLED_GYR + 1e-9]
    t, y = keys[-1]
    while t < duration - 1e-9:
        t = min(t + 1.0, duration)
        y += SLOW_GYR_S * (t - keys[-1][0])
        keys.append((t, y))
    return NS(clock_keys=keys, spin_cap=actor.spin_cap, star_count=actor.star_count)


def counter_gyr(actor: Any, t) -> np.ndarray:
    """Billions of years from now, as the counter shows it."""
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    kt, ky = (np.array([k[i] for k in actor.clock_keys], dtype=np.float64) for i in (0, 1))
    sl = _pchip_slopes(kt, ky)
    one = [_eval_pchip(kt, ky, sl, float(min(max(x, kt[0]), kt[-1]))) for x in np.atleast_1d(t)]
    return np.array(one) if np.ndim(t) else float(one[0])


# -- stretching space -----------------------------------------------------
def stretch(gyr) -> np.ndarray:
    """How much farther apart far galaxies are than today, for steady dark energy."""
    dark = 1.0 - MATTER
    rate = 1.5 * math.sqrt(dark) * H0 * 1.022712e-3          # per billion years
    now = math.asinh(math.sqrt(dark / MATTER))
    return (MATTER / dark) ** (1 / 3) * np.sinh(now + rate * np.asarray(gyr, dtype=np.float64)) ** (2 / 3)


# -- the small galaxies ---------------------------------------------------
def _drag(x, v, k: float) -> np.ndarray:
    """Chandrasekhar's friction in the Milky Way's halo, in its simplest form."""
    r = math.sqrt(float(x @ x)) + 1e-9
    rho = gm.MW.halo * gm.MW.halo_a / (2.0 * math.pi * (r + 1.0) * (r + gm.MW.halo_a) ** 3)
    speed = float(np.linalg.norm(v))
    a = speed / (math.sqrt(2.0) * 155.0 * gm.KMS)
    part = math.erf(a) - 2.0 * a / math.sqrt(math.pi) * math.exp(-a * a)
    return -k * 4.0 * math.pi * gm.G ** 2 * rho * part * v / speed ** 3


def _path(start: dict, first: float, k: float) -> dict[str, np.ndarray]:
    """One small galaxy's path about the Milky Way, from ``first`` to HAND_OVER."""
    x0, v0 = flip(start["x"]), flip(start["v"]) * gm.KMS
    sides = []
    for sign, end in ((-1.0, first), (1.0, HAND_OVER)):
        n, h = int(round(abs(end) / DT)), sign * DT
        x, v, out = x0.copy(), v0.copy(), [x0.copy()]

        def acc(x, v):
            return gm.pull_of(gm.MW, x) + (_drag(x, v, k) if k > 0.0 else 0.0)

        for _ in range(n):
            half = v + 0.5 * h * acc(x, v)
            x = x + h * half
            v = half + 0.5 * h * acc(x, half)
            out.append(x.copy())
        sides.append(np.array(out))
    return {"t": np.arange(first, HAND_OVER + 0.5 * DT, DT),
            "x": np.concatenate([sides[0][:0:-1], sides[1]])}


@lru_cache(maxsize=1)
def dwarfs() -> dict[str, dict[str, np.ndarray]]:
    """Path, mass still holding together (G M) and size of both small galaxies."""
    s = _path(SGR, SGR_START, 0.0)
    # About 3 billion suns three billion years ago, 0.4 today, gone within a billion.
    t = s["t"]
    mass = np.where(t < 0.0, 4e8 * (3e9 / 4e8) ** np.clip(-t / 3000.0, 0.0, 1.0),
                    4e8 * (1.0 - _s(t / 900.0)))
    s.update(gm=gm.G * mass, soft=0.9)
    c = _path(LMC, LMC_START, LMC_DRAG * LMC_HALO)
    d = np.linalg.norm(c["x"], axis=1)
    # Tides strip it once it is back within 45 kpc.
    back = (c["t"] > 600.0) & (d < 45.0)
    c.update(gm=gm.G * 2.6e10 * np.exp(-np.cumsum(back) * DT / 260.0), soft=2.6)
    return {"Sagittarius": s, "Large Magellanic Cloud": c}


def dwarf_at(name: str, myr: float) -> np.ndarray:
    """Place about the Milky Way's centre."""
    p = dwarfs()[name]
    return np.array([np.interp(myr, p["t"], p["x"][:, k]) for k in range(3)])


def cloud_merges_myr() -> float:
    c = dwarfs()["Large Magellanic Cloud"]
    d = np.linalg.norm(c["x"], axis=1)
    return float(c["t"][np.argmax((c["t"] > 0.0) & (d < GONE_KPC))])


def make_dwarf_stars(count: int, seed: int = 31) -> dict[str, np.ndarray]:
    """Stars of both small galaxies about their own centres, at the start of each path."""
    rng, out = np.random.default_rng(seed), {}
    for name, p in dwarfs().items():
        g, a = float(p["gm"][0]), float(p["soft"])
        if name == "Sagittarius":                     # a round Plummer ball
            r = a / np.sqrt(np.clip(rng.random(count) * 0.97, 1e-6, None) ** (-2 / 3) - 1.0)
            q = np.zeros(0)
            while len(q) < count:
                u, w = rng.random((2, 4 * count))
                q = np.concatenate([q, u[0.1 * w < u * u * (1.0 - u * u) ** 3.5]])
            d, e = rng.normal(size=(2, count, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            x = r[:, None] * d
            v = (q[:count] * np.sqrt(2.0 * g) * (r * r + a * a) ** -0.25)[:, None] * e
        else:                                         # a turning disc, as the Cloud is
            r = np.minimum(rng.gamma(2.0, 1.45, count), 9.0)
            ang = rng.uniform(0.0, 2.0 * math.pi, count)
            vc = np.sqrt(g * r * r / (r * r + a * a) ** 1.5)
            n = flip((0.25, 0.80, 0.55))
            n /= np.linalg.norm(n)
            e1 = np.cross(n, [0.0, 0.0, 1.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            x = (r * np.cos(ang))[:, None] * e1 + (r * np.sin(ang))[:, None] * e2 \
                + rng.normal(0.0, 0.35, (count, 1)) * n
            v = (vc * -np.sin(ang))[:, None] * e1 + (vc * np.cos(ang))[:, None] * e2 \
                + rng.normal(0.0, 0.10, (count, 3)) * vc[:, None]
        out[name] = np.concatenate([x, v], 1)
    return out


_FALL_SOURCE = r"""
// Stars of a small galaxy, in the Milky Way's pull and their own galaxy's.
uint i = thread_position_in_grid.x;
int g = which[i];
float3 p = float3(x[3u * i], x[3u * i + 1u], x[3u * i + 2u]);
float3 u = float3(v[3u * i], v[3u * i + 1u], v[3u * i + 2u]);
int n = steps[0];
float h = dt[0];
for (int k = 0; k <= n; ++k) {
    const device float* t = table + 8 * k + 4 * g;      // place xyz and G m
    float3 d = float3(t[0], t[1], t[2]) - p;
    float q = dot(d, d) + soft[g];
    float3 acc = merger_pull(p, gal, 1.0f) + d * (t[3] / (q * sqrt(q)));
    u += acc * h * ((k == 0 || k == n) ? 0.5f : 1.0f);
    if (k < n) p += u * h;
}
xo[3u * i] = p.x; xo[3u * i + 1u] = p.y; xo[3u * i + 2u] = p.z;
vo[3u * i] = u.x; vo[3u * i + 1u] = u.y; vo[3u * i + 2u] = u.z;
"""
SMALL = ("Sagittarius", "Large Magellanic Cloud")
KEEP_MYR = 300.0


class SmallGalaxies:
    """Stars of both small galaxies at any moment, about the Milky Way's centre.

    Until Andromeda arrives they feel the Milky Way and their own galaxy. From
    then on they are test stars of the merger, like all the others.
    """

    def __init__(self, count: int, end: float, mover: gm.Mover) -> None:
        m = self.m = mover.m
        self.mover, self.count = mover, count
        packs = make_dwarf_stars(count)
        self.kernel = m.fast.metal_kernel(
            name="far_future_fall", input_names=["x", "v", "which", "table", "gal", "soft", "steps", "dt"],
            output_names=["xo", "vo"], header=gm._STEP_HEADER, source=_FALL_SOURCE)
        self.which = m.array(np.repeat(np.arange(2, dtype=np.int32), count))
        self.soft = m.array(np.array([dwarfs()[n]["soft"] ** 2 for n in SMALL], np.float32))
        self.parent = m.array(np.zeros(2 * count, np.int32))
        first = [m.array(packs[n].astype(np.float32)) for n in SMALL]
        for i, name in enumerate(SMALL):
            c = dwarfs()[name]
            at, u = c["x"][0], (c["x"][1] - c["x"][0]) / DT
            first[i] = first[i] + m.array(np.concatenate([at, u]).astype(np.float32))
        # Bring Sagittarius up to the moment where the Cloud's path begins.
        only = self._fall(first[0][:, :3], first[0][:, 3:], SGR_START, LMC_START,
                          self.which[:count])
        self.x = m.concatenate([only[0], first[1][:, :3]])
        self.v = m.concatenate([only[1], first[1][:, 3:]])
        self.now = LMC_START
        self.to(0.0)
        self.kept = {0.0: (self.x, self.v)}
        for t in np.arange(KEEP_MYR, end, KEEP_MYR):
            self.to(float(t))
            self.kept[float(t)] = (self.x, self.v)
        self.to(0.0)

    def _table(self, times: np.ndarray) -> np.ndarray:
        rows = []
        for name in SMALL:
            p = dwarfs()[name]
            rows += [np.interp(times, p["t"], p["x"][:, k]) for k in range(3)]
            rows.append(np.interp(times, p["t"], p["gm"]))
        return np.stack(rows, 1).astype(np.float32)

    def _fall(self, x, v, t0: float, t1: float, which):
        m = self.m
        while t1 - t0 > 1e-9:
            end = min(t1, t0 + 100.0)
            n = max(1, int(math.ceil(end - t0 - 1e-9)))
            size = int(which.shape[0])
            x, v = self.kernel(
                inputs=[x, v, which, m.array(self._table(np.linspace(t0, end, n + 1)).reshape(-1)),
                        self.mover.gal, self.soft, m.array(np.array([n], np.int32)),
                        m.array(np.array([(end - t0) / n], np.float32))],
                grid=(size, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(size, 3), (size, 3)], output_dtypes=[m.float32, m.float32])
            m.eval(x, v)
            t0 = end
        return x, v

    def to(self, myr: float):
        if myr < self.now or myr - self.now > 1.5 * KEEP_MYR and getattr(self, "kept", None):
            self.now = max(t for t in self.kept if t <= max(myr, 0.0))
            self.x, self.v = self.kept[self.now]
        if self.now < HAND_OVER:
            mid = min(myr, HAND_OVER)
            self.x, self.v = self._fall(self.x, self.v, self.now, mid, self.which)
            self.now = mid
        if myr > self.now:
            self.x, self.v = self.mover.move(self.x, self.v, self.parent, self.now, myr)
            self.now = myr
        return self.x, self.v


# -- the film -------------------------------------------------------------
# Film seconds: opening glow fades, each small galaxy lights up and settles down,
# the pull back into the map, and when its streams are gone.
OPENING = (4.4, 6.4)
SHOW = {"Sagittarius": (3.9, 5.6, 9.6, 11.6), "Large Magellanic Cloud": (8.4, 10.0, 14.0, 16.0)}
PULL_BACK = (20.6, 24.4)
FAR_MPC = 0.47                         # camera distance in the map, thousands of Mpc
TAGS = {                               # words, first and last second
    "Great Attractor": ("Great Attractor", 0.7, 4.4),
    "Sagittarius": ("Sagittarius dwarf", 5.2, 9.2),
    "Large Magellanic Cloud": ("Large Magellanic Cloud", 10.2, 13.2),
    "Andromeda": ("Andromeda", 15.7, 17.4),
    "Great Attractor later": ("Great Attractor", 23.8, 26.8),
}


def attractor() -> np.ndarray:
    from sim_core.cosmic_web import PLACES

    return flip(PLACES["Great Attractor"])


def attractor_mly(gyr) -> np.ndarray:
    return float(np.linalg.norm(attractor())) * MPC_TO_MLY * stretch(gyr)


def far_position(home: np.ndarray, pos: np.ndarray, t: float) -> np.ndarray:
    """The second camera, in millions of parsecs from our galaxy: same view, much farther back."""
    off = (np.asarray(pos) - home) / 1000.0
    k = float(_s((t - PULL_BACK[0]) / (PULL_BACK[1] - PULL_BACK[0])))
    away = float(np.linalg.norm(off))
    return off / away * math.exp((1.0 - k) * math.log(away) + k * math.log(1000.0 * FAR_MPC))


def screen_track(spec: Any, actor: Any, times: np.ndarray, width: int = 1080, height: int = 1920
                 ) -> dict[str, np.ndarray]:
    """Pixel x, y and depth of each named thing at each film second."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    duration = float(spec.duration_sec)
    table = gm.film_clock(sim_actor(actor, duration), duration)
    gyr, out = counter_gyr(actor, np.asarray(times)), {}
    for t, g in zip(times, gyr):
        now = float(np.interp(t, table["t"], table["clock"]))
        c = gm.centres(now)
        pos, _aim, right, up, back = rig.evaluate_full(float(t), lambda name, at: gm.target_point(
            name, float(np.interp(at, table["t"], table["clock"]))))
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(float(t))) * 0.5)
        there = {"Milky Way": c[0] - pos, "Andromeda": c[1] - pos,
                 "Great Attractor": attractor() * float(stretch(g)) - far_position(c[0], pos, float(t))}
        for name in SMALL:
            there[name] = c[0] + dwarf_at(name, min(now, HAND_OVER)) - pos
        for name, d in there.items():
            z = -float(d @ back)
            s = max(z, 1e-3)
            out.setdefault(name, []).append((0.5 * width + f * float(d @ right) / s,
                                             0.5 * height - f * float(d @ up) / s, z))
    return {k: np.array(v) for k, v in out.items()}


def bake_future(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    duration = float(spec.duration_sec)
    t = np.arange(int(round(duration * float(spec.fps)))) / float(spec.fps)
    clock = gm.film_clock(sim_actor(actor, duration), duration)
    myr = np.interp(t, clock["t"], clock["clock"])
    gyr = counter_gyr(actor, t)
    c = gm.centres(myr)
    pos = np.stack([c[:, 0], c[:, 1], 0.5 * (c[:, 0] + c[:, 1])], 1)
    mark, s = gm.milestones(), dwarfs()["Sagittarius"]
    ahead = (s["t"] > 0.0) & (s["t"] < 1500.0)
    truth = {
        "future_cloud_merges_gyr": cloud_merges_myr() / 1000.0,
        "future_andromeda_first_pass_gyr": mark["first_pass_myr"] / 1000.0,
        "future_andromeda_merged_gyr": mark["merged_myr"] / 1000.0,
        "future_sagittarius_near_kpc": float(np.linalg.norm(s["x"][ahead], axis=1).min()),
        "future_sagittarius_far_kpc": float(np.linalg.norm(s["x"][ahead], axis=1).max()),
        "future_attractor_today_mly": float(attractor_mly(0.0)),
        "future_attractor_20_gyr_mly": float(attractor_mly(20.0)),
        "future_attractor_40_gyr_mly": float(attractor_mly(40.0)),
        "future_stretch_at_end": float(stretch(gyr[-1])),
        "future_end_gyr": float(gyr[-1]),
        "future_star_count": int(actor.star_count) + 2 * int(actor.small_star_count),
    }
    return {"clock_gyr": gyr, "clock_shown_gyr": np.round(gyr, 1), "sim_gyr": myr / 1000.0,
            "positions": pos, "attractor_mly": attractor_mly(gyr),
            "names": np.asarray(["Milky Way", "Andromeda", "Midpoint"])}, truth
