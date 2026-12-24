"""Milky Way and Andromeda: one simulated path to a merger, for galaxy_merger.

Two heavy centres, each with a dark halo, a bulge and a disc, fall together
under gravity and friction. Millions of light test stars move in their pull.
Nothing about the tails is drawn in: they are where gravity puts the stars.

Start: the measured position and velocity of Andromeda and the tilt of both
discs (van der Marel et al. 2012, ApJ 753, 8 and 9), with the sideways speed
and the masses inside their published ranges. Friction is a drag term tuned so
the timing stays close to that team's full simulation: first pass 3.97 billion
years from now at 35 kpc, widest gap 172 kpc at 4.79, merger at 6.29. Here:
3.84 at 35, 147 at 4.68, and 6.4.

Units: kpc, million years, solar masses. Scene axes are the usual galactic
ones turned half a turn about x, so the Sun circles counterclockwise and
Andromeda sits above the disc: scene = (x, -y, -z).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

G = 4.4985e-12  # kpc^3 / Msun / Myr^2
KMS = 1.02271e-3  # kpc per Myr
KPC_TO_LY = 3261.56

M31_POS = np.array([-378.9, -612.7, 283.1])
# Measured closing speed, 109 km/s. The sideways speed, 26 km/s, is inside the
# measured range (17, and under 34 at one sigma).
M31_VEL_KMS = np.array([73.0, 70.7, -47.9])
R_SUN = 8.2


@dataclass(frozen=True)
class Galaxy:
    virial: float  # published virial mass
    halo: float
    halo_a: float
    disc: float
    disc_a: float
    disc_b: float
    bulge: float
    bulge_a: float
    spin: tuple[float, float, float]
    scale: float  # exponential scale length of the stars
    edge: float  # where the disc of stars fades out
    arms: int
    pitch_deg: float
    pattern: float  # turning rate of the spiral pattern, radians per Myr


MW = Galaxy(1.35e12, 1.70e12, 62.5, 7.5e10, 3.0, 0.30, 1.0e10, 0.45, (0.0, 0.0, 1.0),
            3.2, 16.5, 4, 13.0, 0.0245)
M31 = Galaxy(1.35e12, 1.64e12, 62.5, 1.2e11, 5.0, 0.42, 1.9e10, 0.70, (-0.412, 0.767, 0.492),
             5.2, 25.0, 2, 8.5, 0.0170)
GALAXIES = (MW, M31)
TOTAL = np.array([g.halo + g.disc + g.bulge for g in GALAXIES])

# Drag: 1 / (time in Myr), and the distance inside which it acts, in kpc.
DRAG = ((330.0, 45.0), (60.0, 10.0))
DRAG_SPLIT = (6.0, 30.0)
ORBIT_DT = 0.25
ORBIT_END = 9000.0
MERGED_KPC = 5.0
# Before this the discs are far apart, so each one is followed on its own.
CONTACT_MYR = 3350.0
RAMP_MYR = 100.0
SETTLE_MYR = 900.0
# From the second pass on, the discs stop pulling as two smooth plates. Their
# mass breaks into heavy pieces that move with the stars and pull on everything,
# which is what mixes two flat discs into one round galaxy.
BREAK_MYR = (5450.0, 5900.0)
PIECES = 260
PIECE_SOFT = 2.0
PIECE_DT = 1.0


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# -- the two centres ------------------------------------------------------
def _centre_pull(d: float) -> float:
    """Closing pull between the two centres at distance d, per million years^2."""
    out = 0.0
    for g in GALAXIES:
        soft = g.disc_a + g.disc_b
        out += G * (g.halo / (d + g.halo_a) ** 2 + g.bulge / (d + g.bulge_a) ** 2
                    + g.disc * d / (d * d + soft * soft) ** 1.5)
    return out


_ORBIT: dict[str, np.ndarray] = {}


def orbit() -> dict[str, np.ndarray]:
    """Path of both centres from today: t, x (n, 2, 3), sep and the rest."""
    if _ORBIT:
        return _ORBIT
    n = int(ORBIT_END / ORBIT_DT) + 1
    x = M31_POS.copy()
    v = M31_VEL_KMS * KMS
    # The Milky Way starts at rest in the source; use the shared centre of mass.
    share = np.array([-TOTAL[1], TOTAL[0]]) / TOTAL.sum()
    rel, pull, drag = (np.empty((n, 3)) for _ in range(3))

    def drag_rate(d):
        return sum(1.0 / (t * (1.0 + (d / r) ** 2) ** 2) for t, r in DRAG)

    def parts(x, v):
        d = float(np.linalg.norm(x))
        return -_centre_pull(d) * x / math.hypot(d, 0.8), -drag_rate(d) * v

    a, f = parts(x, v)
    for i in range(n):
        rel[i], pull[i], drag[i] = x, a, f
        half = v + 0.5 * ORBIT_DT * (a + f)
        x = x + ORBIT_DT * half
        a, f = parts(x, half)
        v = half + 0.5 * ORBIT_DT * (a + f)
    _ORBIT.update(t=np.arange(n) * ORBIT_DT, x=rel[:, None] * share[None, :, None],
                  sep=np.linalg.norm(rel, axis=1), rel=rel, pull=pull, drag=drag)
    return _ORBIT


def milestones() -> dict[str, float]:
    """First pass, widest gap after it, second pass and merger, Myr and kpc."""
    o = orbit()
    d, t = o["sep"], o["t"]
    turn = np.flatnonzero((d[1:-1] - d[:-2]) * (d[2:] - d[1:-1]) <= 0) + 1
    late = np.flatnonzero(d > MERGED_KPC)[-1] + 1
    p1, ap, p2 = turn[:3]
    return {"first_pass_myr": float(t[p1]), "first_pass_kpc": float(d[p1]),
            "widest_myr": float(t[ap]), "widest_kpc": float(d[ap]),
            "second_pass_myr": float(t[p2]), "merged_myr": float(t[min(late, len(t) - 1)])}


def centres(clock) -> np.ndarray:
    """Positions of both centres at clock time(s), in million years."""
    o = orbit()
    c = np.asarray(clock, dtype=np.float64)
    return np.stack([np.stack([np.interp(c, o["t"], o["x"][:, g, k]) for k in range(3)], -1)
                     for g in range(2)], -2)


# -- star orbits ----------------------------------------------------------
def basis(gal: Galaxy) -> np.ndarray:
    """Rows: two axes in the disc, then its spin axis."""
    n = np.array(gal.spin) / np.linalg.norm(gal.spin)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = ref - n * (ref @ n)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(n, u), n])


def pull_of(gal: Galaxy, p: np.ndarray, disc_left: float = 1.0) -> np.ndarray:
    """Acceleration at p from one galaxy's halo, bulge and disc (numpy)."""
    p = np.asarray(p, dtype=np.float64)
    n = np.array(gal.spin) / np.linalg.norm(gal.spin)
    r = np.sqrt((p * p).sum(-1, keepdims=True) + 1e-4)
    out = -G * gal.halo * p / (r * (r + gal.halo_a) ** 2)
    out = out - G * gal.bulge * p / (r * (r + gal.bulge_a) ** 2)
    a, b = gal.disc_a, gal.disc_b
    z = (p @ n)[..., None]
    q = np.sqrt(z * z + b * b)
    d = (r * r - z * z + (a + q) ** 2) ** 1.5
    return out - G * gal.disc * disc_left * ((p - z * n) + n * z * (a + q) / q) / d


def rotation(gal: Galaxy, radius) -> np.ndarray:
    """Circular speed in the disc plane, kpc per Myr."""
    e = basis(gal)
    r = np.asarray(radius, dtype=np.float64)
    return np.sqrt(np.maximum(-(pull_of(gal, r[..., None] * e[0]) @ e[0]) * r, 0.0))


def make_disc(gal: Galaxy, n: int, rng, *, warm: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Stars on nearly circular orbits: positions and velocities about the centre."""
    r = np.zeros(0)
    while len(r) < n:
        x = rng.gamma(2.0, gal.scale, 2 * n)
        keep = rng.random(len(x)) < 1.0 / (1.0 + np.exp((x - gal.edge) / (0.07 * gal.edge)))
        r = np.concatenate([r, x[keep & (x > 0.25)]])
    r = r[:n]
    grid = np.linspace(0.02, 3.0 * gal.edge, 1500)
    om = rotation(gal, grid) / grid
    kap = np.sqrt(np.maximum(grid * np.gradient(om ** 2, grid) + 4.0 * om ** 2, 1e-9))
    e = basis(gal)
    up = grid[:, None] * e[0] + 0.05 * e[2]
    nu = np.sqrt(np.maximum(-(pull_of(gal, up) @ e[2]) / 0.05, 1e-9))
    O, K, N = (np.interp(r, grid, q) for q in (om, kap, nu))
    # Radial swing: about 35 km/s near the Sun, more inside, less outside.
    swing = warm * 34.0 * KMS * np.exp(-(r - 2.5 * gal.scale) / (2.0 * gal.scale))
    swing = np.minimum(swing, 0.28 * O * r) / K
    amp = np.clip(swing * np.sqrt(-2.0 * np.log(rng.random(n) + 1e-12)), 0.0, 0.6 * r)
    a, b, c = rng.uniform(0.0, 2.0 * math.pi, (3, n))
    big = r + amp * np.cos(a)
    vr = -K * amp * np.sin(a)
    vt = O * r * r / big
    tall = warm * gal.disc_b * 0.85 * np.sqrt(-np.log(rng.random(n) + 1e-12))
    z, vz = tall * np.cos(b), -N * tall * np.sin(b)
    cs, sn = np.cos(c), np.sin(c)
    pos = np.stack([big * cs, big * sn, z], 1) @ e
    vel = np.stack([vr * cs - vt * sn, vr * sn + vt * cs, vz], 1) @ e
    return pos, vel


def make_bulge(gal: Galaxy, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    s = np.sqrt(rng.random(n) * 0.80)
    r = gal.bulge_a * s / (1.0 - s)
    grid = np.geomspace(0.01, 60.0, 900)
    e = basis(gal)
    # Halfway between the pull in the plane and along the axis.
    g = 0.5 * (np.linalg.norm(pull_of(gal, grid[:, None] * e[0]), axis=1)
               + np.linalg.norm(pull_of(gal, grid[:, None] * e[2]), axis=1))
    rho = 1.0 / (grid * (grid + gal.bulge_a) ** 3)
    f = rho * g
    tail = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * np.diff(grid))[::-1])[::-1], [0.0]])
    sig = np.sqrt(np.interp(r, grid, tail / rho))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    v = np.clip(rng.normal(size=(n, 3)), -2.2, 2.2) * sig[:, None]
    return d * r[:, None], v


GROUPS = ("mw_disc", "mw_bulge", "mw_dust", "m31_disc", "m31_bulge", "m31_dust", "suns")
SUN_TRIALS = 1500


def make_particles(star_count: int, seed: int = 26) -> dict[str, Any]:
    """Every test particle at the start, with its group and parent galaxy."""
    rng = np.random.default_rng(seed)
    sizes = {"mw_disc": 0.40, "mw_bulge": 0.09, "mw_dust": 0.09,
             "m31_disc": 0.40, "m31_bulge": 0.11, "m31_dust": 0.10}
    pos, vel, parent, spans, at = [], [], [], {}, 0
    for name, share in sizes.items():
        g = 0 if name.startswith("mw") else 1
        n = int(star_count * share)
        if name.endswith("bulge"):
            p, v = make_bulge(GALAXIES[g], n, rng)
        else:
            p, v = make_disc(GALAXIES[g], n, rng, warm=0.33 if name.endswith("dust") else 1.0)
        pos.append(p)
        vel.append(v)
        parent.append(np.full(n, g))
        spans[name] = (at, at + n)
        at += n
    return {"pos": np.concatenate(pos).astype(np.float32),
            "vel": np.concatenate(vel).astype(np.float32),
            "parent": np.concatenate(parent).astype(np.int32), "spans": spans}


def sun_trials(seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Possible Suns: all start at the Sun's place today, on almost its orbit.

    A few percent of doubt in the Sun's speed is enough to lose track of where
    on its circle it will be when Andromeda arrives, so every one is allowed.
    """
    rng = np.random.default_rng(seed)
    v = float(rotation(MW, np.array(R_SUN)))
    vel = np.stack([rng.normal(0.0, 10.0 * KMS, SUN_TRIALS),
                    -v * rng.normal(1.0, 0.03, SUN_TRIALS),
                    rng.normal(0.0, 6.0 * KMS, SUN_TRIALS)], 1)
    pos = np.tile([-R_SUN, 0.0, 0.0], (SUN_TRIALS, 1))
    return pos.astype(np.float32), vel.astype(np.float32)


_STEP_SOURCE = r"""
// inputs: x, v, parent galaxy, table of both centres, galaxy sizes, steps, dt
uint i = thread_position_in_grid.x;
int g = parent[i];
float3 p = float3(x[3u * i], x[3u * i + 1u], x[3u * i + 2u]);
float3 u = float3(v[3u * i], v[3u * i + 1u], v[3u * i + 2u]);
int n = steps[0];
float h = dt[0];
for (int k = 0; k <= n; ++k) {
    const device float* t = table + 8 * k;  // rel xyz, frame xyz, on, disc left
    float3 rel = float3(t[0], t[1], t[2]) * (g == 0 ? 1.0f : -1.0f);
    float on = t[6];
    float3 acc = merger_pull(p, gal + 9 * g, t[7]);
    // The other galaxy's pull here, less the acceleration of our own centre.
    if (on > 0.0f)
        acc += on * (merger_pull(p - rel, gal + 9 * (1 - g), t[7])
                     - share[g] * float3(t[3], t[4], t[5]));
    float loose = 1.0f - t[7];
    if (loose > 0.0f) {
        // Both ends of the step know where every heavy piece is.
        float3 here = p + share[g] * float3(t[0], t[1], t[2]);
        const device float* w = pieces + 4 * count[0] * k;
        float3 sum = float3(0.0f);
        for (int j = 0; j < count[0]; ++j) {
            float3 d = float3(w[4 * j], w[4 * j + 1], w[4 * j + 2]) - here;
            float q = dot(d, d) + soft[0];
            sum += d * (w[4 * j + 3] / (q * sqrt(q)));
        }
        acc += loose * sum;
    }
    u += acc * h * ((k == 0 || k == n) ? 0.5f : 1.0f);
    if (k < n) p += u * h;
}
xo[3u * i] = p.x; xo[3u * i + 1u] = p.y; xo[3u * i + 2u] = p.z;
vo[3u * i] = u.x; vo[3u * i + 1u] = u.y; vo[3u * i + 2u] = u.z;
"""
_STEP_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
inline float3 merger_pull(float3 p, const device float* g, float disc_left) {
    // g: GM and size of halo, bulge; GM, a, b of the disc; spin axis x, y (z > 0)
    float3 n = float3(g[7], g[8], 0.0f);
    n.z = sqrt(max(1.0f - n.x * n.x - n.y * n.y, 0.0f));
    float r2 = dot(p, p) + 1e-4f;
    float r = sqrt(r2);
    float3 o = -p * (g[0] / (r * (r + g[1]) * (r + g[1])) + g[2] / (r * (r + g[3]) * (r + g[3])));
    float a = g[5], b = g[6];
    float z = dot(p, n);
    float q = sqrt(z * z + b * b);
    float d = r2 - z * z + (a + q) * (a + q);
    d = d * sqrt(d);
    return o - disc_left * g[4] * ((p - z * n) + n * (z * (a + q) / q)) / d;
}
"""


def disc_left(t) -> np.ndarray:
    """Share of each disc's mass still pulling as one smooth plate."""
    lo, hi = BREAK_MYR
    return 1.0 - _smooth((np.asarray(t, dtype=np.float64) - lo) / (hi - lo))


def piece_table(pieces: dict[str, np.ndarray], times: np.ndarray) -> np.ndarray:
    """Heavy pieces at each time: (times, pieces, xyz and G m)."""
    f = np.clip((times - pieces["t"][0]) / PIECE_DT, 0.0, len(pieces["t"]) - 1.001)
    i = f.astype(int)
    w = (f - i)[:, None, None]
    p = pieces["x"][i] * (1.0 - w) + pieces["x"][i + 1] * w
    gm = np.broadcast_to(pieces["gm"][None, :, None], (*p.shape[:2], 1))
    return np.concatenate([p, gm], 2).astype(np.float32)


def follow_pieces(x: np.ndarray, v: np.ndarray, parent: np.ndarray, end: float
                  ) -> dict[str, np.ndarray]:
    """Paths of the heavy pieces, which also pull on each other.

    x and v are star positions about their own centre at BREAK_MYR[0].
    """
    o = orbit()
    t = np.arange(BREAK_MYR[0], end + 3 * PIECE_DT, PIECE_DT)
    at = lambda a, now: np.array([np.interp(now, o["t"], a[:, k]) for k in range(3)])  # noqa: E731
    share = np.array([-TOTAL[1], TOTAL[0]]) / TOTAL.sum()
    gm = np.array([G * GALAXIES[g].disc / max((parent == g).sum(), 1) for g in parent])
    drift = np.gradient(o["rel"], ORBIT_DT, axis=0)
    p = x + share[parent][:, None] * at(o["rel"], t[0])
    u = v + share[parent][:, None] * at(drift, t[0])

    def accel(p, now):
        rel, left = at(o["rel"], now), float(disc_left(now))
        out = sum(pull_of(GALAXIES[g], p - share[g] * rel, left) for g in (0, 1))
        d = p[None] - p[:, None]
        q = ((d * d).sum(-1) + PIECE_SOFT ** 2) ** -1.5
        return out + (1.0 - left) * (d * (q * gm[None])[..., None]).sum(1)

    path = np.empty((len(t), len(p), 3), np.float32)
    a = accel(p, t[0])
    for i, now in enumerate(t):
        path[i] = p
        u = u + 0.5 * PIECE_DT * a
        p = p + PIECE_DT * u
        a = accel(p, now + PIECE_DT)
        u = u + 0.5 * PIECE_DT * a
    return {"t": t, "x": path, "gm": gm}


class Mover:
    """Moves every test particle through time on the GPU."""

    def __init__(self, pieces: dict[str, np.ndarray] | None = None) -> None:
        from sim_core.kerr_raytracer_mlx import require_mlx

        m = self.m = require_mlx()
        rows = []
        for g in GALAXIES:
            s = np.array(g.spin) / np.linalg.norm(g.spin)
            rows += [G * g.halo, g.halo_a, G * g.bulge, g.bulge_a, G * g.disc, g.disc_a,
                     g.disc_b, s[0], s[1]]
        self.gal = m.array(np.array(rows, dtype=np.float32))
        self.pieces = pieces
        self.share = m.array(np.array([-TOTAL[1], TOTAL[0]], np.float32) / float(TOTAL.sum()))
        self.kernel = m.fast.metal_kernel(
            name="merger_step", input_names=["x", "v", "parent", "table", "gal", "share",
                                               "steps", "dt", "pieces", "count", "soft"],
            output_names=["xo", "vo"], header=_STEP_HEADER, source=_STEP_SOURCE)

    def table(self, times: np.ndarray) -> np.ndarray:
        o = orbit()
        at = lambda a: np.stack([np.interp(times, o["t"], a[:, k]) for k in range(3)], 1)  # noqa: E731
        on = _smooth((times - CONTACT_MYR) / RAMP_MYR)
        # Stars bound to a centre are slowed with it while the galaxies are apart.
        # Once the centres overlap, friction acts on the centres alone.
        shared = _smooth((np.interp(times, o["t"], o["sep"]) - DRAG_SPLIT[0])
                         / (DRAG_SPLIT[1] - DRAG_SPLIT[0]))
        frame = at(o["pull"]) + at(o["drag"]) * (1.0 - shared)[:, None]
        return np.concatenate([at(o["rel"]), frame, on[:, None],
                               disc_left(times)[:, None]], 1).astype(np.float32)

    def move(self, x, v, parent, t0: float, t1: float, max_dt: float = 0.5):
        """Advance from t0 to t1 (million years of star time)."""
        m = self.m
        while t1 - t0 > 1e-9:
            end = min(t1, t0 + 100 * max_dt)
            n = max(1, int(math.ceil((end - t0) / max_dt - 1e-9)))
            times = np.linspace(t0, end, n + 1)
            heavy, count = np.zeros((8, 4), np.float32), 0
            if self.pieces is not None and end > BREAK_MYR[0]:
                heavy = piece_table(self.pieces, times)
                count = heavy.shape[1]
            size = int(parent.shape[0])
            x, v = self.kernel(
                inputs=[x, v, parent, m.array(self.table(times)), self.gal,
                        self.share, m.array(np.array([n], np.int32)),
                        m.array(np.array([(end - t0) / n], np.float32)),
                        m.array(heavy.reshape(-1)), m.array(np.array([count], np.int32)),
                        m.array(np.array([PIECE_SOFT ** 2], np.float32))],
                grid=(size, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(size, 3), (size, 3)], output_dtypes=[m.float32, m.float32])
            m.eval(x, v)
            t0 = end
        return x, v


def choose_sun(first: np.ndarray, last: np.ndarray, clear: np.ndarray) -> int:
    """The trial whose final distance is the middle one, among clear ones."""
    r = np.linalg.norm(last, axis=1)
    target = float(np.median(r))
    score = np.abs(np.log(np.maximum(r, 1e-3) / target)) + np.where(clear, 0.0, 10.0)
    return int(np.argmin(score))


# -- film clock -----------------------------------------------------------
def film_clock(actor: Any, duration: float) -> dict[str, np.ndarray]:
    """Clock (Myr from today) and star time for a fine grid of film seconds.

    Star time equals the clock once the galaxies are close. Before that the
    clock runs billions of years in seconds, so the spin of the discs is shown
    slower than it is: star time then moves at most ``spin_cap`` Myr a second.
    """
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    kt = np.array([k[0] for k in actor.clock_keys], dtype=np.float64)
    ky = np.array([k[1] for k in actor.clock_keys], dtype=np.float64) * 1000.0
    sl = _pchip_slopes(kt, ky)
    n = int(round((duration + 0.2) * 240)) + 1
    t = np.linspace(-0.1, duration + 0.1, n)
    clock = np.array([_eval_pchip(kt, ky, sl, float(min(max(x, kt[0]), kt[-1]))) for x in t])
    rate = np.gradient(clock, t)
    capped = np.where(clock < CONTACT_MYR, np.minimum(rate, float(actor.spin_cap)), rate)
    star = np.concatenate([[0.0], np.cumsum(0.5 * (capped[1:] + capped[:-1]) * np.diff(t))])
    k = int(np.argmax(clock >= CONTACT_MYR))
    star = star - star[k] + clock[k]
    star = np.where(clock >= CONTACT_MYR, clock, star)
    return {"t": t, "clock": clock, "star": star}


def target_point(name: str, clock: float, sun: np.ndarray | None = None) -> np.ndarray:
    c = centres(clock)
    low = name.strip().lower()
    if low == "milky way":
        return c[0]
    if low == "andromeda":
        return c[1]
    if low == "midpoint":
        return 0.5 * (c[0] + c[1])
    if low == "sun" and sun is not None:
        return np.asarray(sun)
    raise ValueError(f"unknown galaxy_merger camera target {name!r}")


def simulation_key(star_count: int, start: float, end: float) -> str:
    text = json.dumps([[vars(g) for g in GALAXIES], DRAG, star_count, round(start, 3),
                       round(end, 3), SETTLE_MYR, BREAK_MYR, PIECES, PIECE_SOFT, PIECE_DT, CONTACT_MYR, RAMP_MYR,
                       FREEZE_MYR, SNAP_MYR, "suns that graze no piece", DRAG_SPLIT, list(M31_VEL_KMS), SUN_TRIALS])
    return hashlib.sha256((text + _STEP_SOURCE + _STEP_HEADER).encode()).hexdigest()[:16]


# -- the whole run --------------------------------------------------------
# Spiral arms are a light pattern until the first pass. Then, over FADE_MYR,
# each star settles on the light it had at that moment and gravity moves it.
FREEZE_MYR = 3840.0
FADE_MYR = 500.0
SNAP_MYR = 150.0
SUN_DT = 2.0


def snapshot_times(start: float, end: float) -> list[float]:
    marks = {start, FREEZE_MYR, BREAK_MYR[0]}
    marks.update(np.arange(math.ceil(start / SNAP_MYR), end / SNAP_MYR) * SNAP_MYR)
    return sorted(float(t) for t in marks if start <= t < end)


def simulate(actor: Any, duration: float, save_to: Path | None = None) -> dict[str, Any]:
    """Run the film's whole star simulation on the GPU, in a few seconds.

    Returns the Sun's path about the Milky Way's centre and the heavy pieces.
    With ``save_to``, also writes half-precision snapshots of every star.
    """
    clock = film_clock(actor, duration)
    start, end = float(clock["star"][0]) - 1.0, float(clock["star"][-1]) + 2.0
    count = int(actor.star_count)
    key = simulation_key(count, start, end)
    info = save_to / "run.npz" if save_to is not None else None
    if info is not None and info.is_file():
        with np.load(info) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in z.files}
    pack = make_particles(count)
    mv = Mover()
    m = mv.m
    x, v, parent = (m.array(pack[k]) for k in ("pos", "vel", "parent"))
    x, v = mv.move(x, v, parent, start - SETTLE_MYR, start)
    if save_to is not None:
        save_to.mkdir(parents=True, exist_ok=True)
        for old in save_to.glob("*.np[yz]"):
            old.unlink()
    pieces, now = None, start
    for t in snapshot_times(start, end):
        x, v = mv.move(x, v, parent, now, t)
        now = t
        if t == BREAK_MYR[0]:
            rng = np.random.default_rng(3)
            pick = np.concatenate([rng.choice(np.arange(*pack["spans"][n]), PIECES // 2,
                                              replace=False) for n in ("mw_disc", "m31_disc")])
            pieces = follow_pieces(np.array(x)[pick].astype(np.float64),
                                   np.array(v)[pick].astype(np.float64),
                                   pack["parent"][pick], end)
            mv.pieces = pieces
        if save_to is not None:
            np.save(save_to / f"stars_{t:07.1f}.npy", np.concatenate(
                [np.array(x), np.array(v)], 1).astype(np.float16))
    # Every possible Sun, then the one with a middling fate.
    sx, sv = (m.array(a) for a in sun_trials())
    sp = m.array(np.zeros(SUN_TRIALS, np.int32))
    times = np.arange(start, end + SUN_DT, SUN_DT)
    paths = np.empty((len(times), SUN_TRIALS, 3), np.float32)
    paths[0] = np.array(sx)
    for i in range(1, len(times)):
        sx, sv = mv.move(sx, sv, sp, float(times[i - 1]), float(times[i]))
        paths[i] = np.array(sx)
    r = np.linalg.norm(paths, axis=2)
    late = r[-int(700.0 / SUN_DT):]
    final = np.median(late, axis=0)
    # Skip near-straight plunges, whose trail would hide behind the core.
    clear = (late.min(axis=0) > 0.35 * late.max(axis=0)) & (r.max(axis=0) < 60.0)
    # The heavy pieces stand in for millions of stars. A Sun that grazes one
    # would be kicked by something that is not really there.
    late_on = times >= BREAK_MYR[0]
    home = centres(times[late_on])[:, 0]
    heavy = np.stack([piece_table(pieces, times[late_on][i:i + 1])[0, :, :3] - home[i]
                      for i in range(int(late_on.sum()))])
    graze = np.array([np.linalg.norm(heavy - paths[late_on][:, k, None], axis=2).min()
                      if clear[k] else 0.0 for k in range(SUN_TRIALS)])
    calm = graze > min(PIECE_SOFT, np.quantile(graze[clear], 0.8))
    pick = choose_sun(final[:, None], final[:, None], clear & calm)
    out = {"key": np.asarray(key), "sun_t": times, "sun_x": paths[:, pick].astype(np.float64),
           "bound_share": np.float64((r[-1] < 100.0).mean()),
           "farther_share": np.float64((final > R_SUN).mean()),
           "piece_t": pieces["t"], "piece_x": pieces["x"], "piece_gm": pieces["gm"],
           "start": np.float64(start), "end": np.float64(end)}
    if info is not None:
        np.savez(info, **out)
    return out


def bake_merger(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    duration = float(spec.duration_sec)
    n = int(round(duration * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    clock = film_clock(actor, duration)
    myr = np.interp(t, clock["t"], clock["clock"])
    star = np.interp(t, clock["t"], clock["star"])
    run = simulate(actor, duration)
    c = centres(myr)
    sun = c[:, 0] + np.stack([np.interp(star, run["sun_t"], run["sun_x"][:, k])
                              for k in range(3)], 1)
    pos = np.stack([sun, c[:, 0], c[:, 1], 0.5 * (c[:, 0] + c[:, 1])], 1)
    mark = milestones()
    truth = {
        "merger_distance_mly": float(np.linalg.norm(M31_POS)) * KPC_TO_LY / 1e6,
        "merger_closing_kms": -float(M31_VEL_KMS @ M31_POS / np.linalg.norm(M31_POS)),
        "merger_sideways_kms": float(np.linalg.norm(np.cross(
            M31_VEL_KMS, M31_POS / np.linalg.norm(M31_POS)))),
        "merger_first_pass_gyr": mark["first_pass_myr"] / 1000.0,
        "merger_first_pass_kly": mark["first_pass_kpc"] * KPC_TO_LY / 1000.0,
        "merger_widest_gyr": mark["widest_myr"] / 1000.0,
        "merger_second_pass_gyr": mark["second_pass_myr"] / 1000.0,
        "merger_done_gyr": mark["merged_myr"] / 1000.0,
        "merger_end_gyr": float(myr[-1]) / 1000.0,
        "merger_star_count": int(actor.star_count),
        "merger_mass_each_msun": MW.virial,
        "merger_disc_tilt_deg": math.degrees(math.acos(
            np.dot(MW.spin, M31.spin) / np.linalg.norm(M31.spin))),
        "merger_suns_kept_share": float(run["bound_share"]),
        "merger_suns_farther_out_share": float(run["farther_share"]),
        # Nearest star over the width of the Sun: 4.24 ly against 1.39 million km.
        "merger_star_gap_in_suns": 4.2465 * 9.4607e12 / 1.3914e6,
    }
    return {"clock_gyr": myr / 1000.0, "clock_shown_gyr": np.round(myr / 1000.0, 1), "star_myr": star, "positions": pos,
            "separation_kpc": np.linalg.norm(c[:, 1] - c[:, 0], axis=1),
            "names": np.asarray(["Sun", "Milky Way", "Andromeda", "Midpoint"])}, truth


def screen_track(spec: Any, positions: np.ndarray, width: int, height: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel x, y and depth of the Sun and both centres in every frame."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    names = ["sun", "milky way", "andromeda", "midpoint"]
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    fps, out = float(spec.fps), []
    for i, points in enumerate(positions):
        pos, _aim, right, up, back = rig.evaluate_full(
            i / fps, lambda name, _t, p=points: p[names.index(name.lower())])
        q = (points - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        out.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe, z))
    x, y, z = (np.stack(a) for a in zip(*out))
    return x, y, z
