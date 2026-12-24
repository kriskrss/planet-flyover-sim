"""Draws a planet_birth film: cloud, disc, young Sun, dust and planets.

The cloud and the gas disc are ray marched on the GPU with shadows cast from the
young Sun. The disc's surface (rings, gaps, wakes, swirls) is a polar map made
fresh for every frame, so it follows the planets' real places in the picture.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import planet_birth as pb
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.star_orbits import curve
from sim_core.sun_voyage_render import TEXTURE, TRAIL_RGB
from sim_core.well_grid_render import _STAR_SOURCE, WellGridRenderer

MAP_R, MAP_A = 640, 1536

_VOLUME_SOURCE = r"""
// p: 0 W,1 H,2 cx,3 cy,4 f, 5-7 pos, 8-10 right, 11-13 up, 14-16 back,
// 17 cloud radius, 18 flat, 19 wind, 20 disc share, 21 star light, 22 core glow,
// 23 sky light, 24 cloud share, 25 r_in, 26 r_out, 27 haze, 28 seed, 29 drift,
// 30 body count, then 4 per body (x,y,z,r)
struct Cloud {
    static float at(float3 q, constant float* p) {
        float R = p[17];
        float3 s = float3(q.xy, q.z / p[18]);
        float d = length(s) / R;
        if (d > 1.25f) return 0.0f;
        // Falling gas winds up: the inside turns further than the outside.
        float a = p[19] / (0.22f + d);
        float c = cos(a), n = sin(a);
        float3 u = float3(c * s.x + n * s.y, -n * s.x + c * s.y, s.z) / R;
        float3 w = float3(kerr_fbm3(u * 2.3f + 3.1f), kerr_fbm3(u * 2.3f + 17.7f),
                          kerr_fbm3(u * 2.3f + 31.9f)) - 0.47f;
        float3 v = u * 3.0f + 2.3f * w + float3(0.0f, 0.0f, p[29]);
        float big = kerr_fbm3(v + 9.0f);
        float ridge = 1.0f - abs(2.0f * kerr_fbm3(v * 2.1f + 5.0f) - 0.94f);
        float fine = kerr_fbm3(v * 6.3f + 2.0f);
        float edge = 1.0f - smoothstep(0.30f, 1.0f, d + 0.75f * (0.47f - big));
        float body = smoothstep(0.46f, 0.78f, big * 0.74f + 0.24f * ridge * ridge + 0.18f * fine);
        return edge * (0.015f + 2.6f * body * body) * (0.55f + 0.7f / (0.25f + 2.2f * d));
    }
};
struct Disc {
    static float at(float3 q, constant float* p, const device float* smap) {
        float r = length(q.xy);
        if (r < p[25] || r > p[26]) return 0.0f;
        float h = 0.040f * r * pow(r / 14.0f, 0.25f);
        float z = q.z / h;
        if (abs(z) > 3.4f) return 0.0f;
        float x = log(r / p[25]) / log(p[26] / p[25]) * float(MR - 1);
        float y = fract(atan2(q.y, q.x) / 6.2831853f) * float(MA);
        int x0 = clamp(int(x), 0, MR - 2), y0 = int(y) % MA, y1 = (y0 + 1) % MA;
        float fx = x - float(x0), fy = fract(y);
        float s = mix(mix(smap[x0 * MA + y0], smap[x0 * MA + y1], fy),
                      mix(smap[(x0 + 1) * MA + y0], smap[(x0 + 1) * MA + y1], fy), fx);
        return s * exp(-0.5f * z * z) / h;
    }
};
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float3 X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]);
float3 B = float3(p[14], p[15], p[16]), O = float3(p[5], p[6], p[7]);
float3 D = normalize((px.x - p[2]) / p[4] * X - (px.y - p[3]) / p[4] * Y - B);
float share = p[20], cshare = p[24];
float bound = max(cshare > 0.001f ? 1.25f * p[17] : 0.0f, share > 0.001f ? p[26] : 0.0f);
float b = dot(O, D), c2 = dot(O, O) - bound * bound, disc = b * b - c2;
float3 col = float3(0.0f), T = float3(1.0f);
if (disc > 0.0f && bound > 0.0f) {
    float t0 = max(-b - sqrt(disc), 0.05f), t1 = -b + sqrt(disc);
    for (int k = 0; k < int(p[30]); ++k) {
        float3 oc = O - float3(p[31 + 4 * k], p[32 + 4 * k], p[33 + 4 * k]);
        float rr = p[34 + 4 * k];
        float bb = dot(oc, D), q = bb * bb - dot(oc, oc) + rr * rr;
        if (q > 0.0f && -bb - sqrt(q) > 0.0f) t1 = min(t1, -bb - sqrt(q));
    }
    if (cshare < 0.001f && abs(D.z) > 1e-5f) {
        // Only the slab that holds the disc.
        float top = 3.4f * 0.040f * p[26] * pow(p[26] / 14.0f, 0.25f);
        float a = (top - O.z) / D.z, e = (-top - O.z) / D.z;
        t0 = max(t0, min(a, e)); t1 = min(t1, max(a, e));
    }
    float t = t0 + 0.6f * kerr_hash3(float3(px * 0.37f, p[28])) * 0.4f;
    float g = 0.45f;
    for (int n = 0; n < 190 && t < t1; ++n) {
        float3 q = O + t * D;
        float r = max(length(q), 0.4f), rc = max(length(q.xy), 2.0f);
        float h = 0.040f * rc * pow(rc / 14.0f, 0.25f);
        float ds = 1e3f;
        if (share > 0.001f)
            ds = max(0.34f * h, (abs(q.z) - 3.0f * h) * 0.55f / max(abs(D.z), 0.12f));
        if (cshare > 0.001f) ds = min(ds, max(p[17] / 34.0f, share > 0.001f ? 0.0f : 0.0f));
        ds = clamp(ds, 0.05f + 0.004f * t, 9.0f);
        float jt = kerr_hash3(float3(px * 0.61f, float(n) + p[28]));
        float3 s = q + D * ds * (jt - 0.5f) * 0.9f;
        float rho_c = cshare > 0.001f ? cshare * Cloud::at(s, p) * 38.0f / p[17] * 0.040f : 0.0f;
        float rho_d = share > 0.001f ? share * Disc::at(s, p, smap) * p[27] : 0.0f;
        float rho = rho_c + rho_d;
        if (rho > 1e-4f) {
            // Shadow toward the young Sun.
            float tau = 0.0f;
            float3 L = -s / max(length(s), 0.4f);
            if (rho_d > 1e-4f) {
                float u0 = 1.0f;
                for (int k = 0; k < 7; ++k) {
                    float u1 = u0 * 0.74f, um = 0.5f * (u0 + u1);
                    tau += share * Disc::at(s * um, p, smap) * p[27] * (u0 - u1) * r * 0.24f;
                    u0 = u1;
                }
            }
            if (rho_c > 1e-4f) {
                float len = min(r, 0.55f * p[17]);
                for (int k = 0; k < 4; ++k) {
                    float a = (float(k) + 0.5f) / 4.0f;
                    tau += cshare * Cloud::at(s + L * len * a * a, p) * 38.0f / p[17] * 0.040f
                        * len * 2.0f * a / 4.0f;
                }
            }
            float3 dim = exp(-tau * float3(0.70f, 1.05f, 1.60f));
            float mu = clamp(dot(L, -D), -1.0f, 1.0f);
            float ph = 0.62f + 0.85f * (1.0f - g * g) / pow(1.0f + g * g + 2.0f * g * mu, 1.5f) * 0.45f;
            float3 star = p[21] * float3(1.0f, 0.70f, 0.40f) * 13.0f / pow(r * r + 9.0f, 0.55f);
            // The hidden warm heart of the falling cloud.
            star += p[22] * float3(1.0f, 0.42f, 0.13f) * 420.0f / (r * r + 55.0f);
            float3 src = star * dim * ph;
            if (rho_c > 1e-4f) {
                // Cool starlight from outside, stronger on edges that face it.
                float3 key = normalize(float3(-0.45f, 0.55f, 0.70f));
                float ahead = cshare * Cloud::at(s + key * 0.10f * p[17], p) * 38.0f / p[17] * 0.040f;
                float lit = exp(-ahead * 0.55f * p[17]);
                float3 sky = mix(float3(0.07f, 0.26f, 0.60f), float3(0.62f, 0.17f, 0.24f),
                                 smoothstep(-0.65f, 0.75f, (0.8f * s.x + s.z) / p[17]
                                            + 1.1f * (kerr_fbm3(s * 3.0f / p[17] + 4.0f) - 0.47f)));
                src += p[23] * sky * (0.03f + 1.5f * lit * lit) * rho_c / rho;
            }
            // Icy dust beyond the distance where water freezes looks bluer.
            src *= mix(float3(1.0f), float3(0.50f, 0.80f, 1.75f),
                       smoothstep(11.0f, 30.0f, r) * rho_d / rho);
            float3 ext = rho * float3(0.75f, 1.0f, 1.35f);
            float3 step = exp(-ext * ds);
            col += T * src * (1.0f - step) * float3(1.0f, 0.90f, 0.76f);
            T *= step;
            if (T.r < 0.01f) break;
        }
        t += ds;
    }
}
out[i * 6u] = col.r; out[i * 6u + 1u] = col.g; out[i * 6u + 2u] = col.b;
out[i * 6u + 3u] = T.r; out[i * 6u + 4u] = T.g; out[i * 6u + 5u] = T.b;
"""


class PlanetBirthRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.where = pb.camera_lookup(self.duration)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        root = Path(__file__).resolve().parent.parent / "data" / "textures"
        self.tex = {}
        for name, stem in TEXTURE.items():
            img = np.asarray(Image.open(root / f"{stem}.jpg").convert("RGB"), np.float32) / 255
            self.tex[name] = m.array(np.where(
                img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4))
        ring = np.asarray(Image.open(root / "2k_saturn_ring_alpha.png").convert("RGBA"),
                          np.float32) / 255.0
        self.ring = m.array(ring[ring.shape[0] // 2] ** np.array([2.2, 2.2, 2.2, 1.0]))
        self.star_kernel = m.fast.metal_kernel(
            name="birth_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        # Metal needs the helper structs outside the kernel body.
        cut = _VOLUME_SOURCE.index("uint i = thread_position")
        head = _VOLUME_SOURCE[:cut].replace("constant float* p", "const device float* p")
        self.volume_kernel = m.fast.metal_kernel(
            name="birth_volume", input_names=["p", "smap"], output_names=["out"],
            header=_METAL_HEADER + f"\n#define MR {MAP_R}\n#define MA {MAP_A}\n" + head,
            source=_VOLUME_SOURCE[cut:])
        self._setup_map()
        self._setup_grains(int(actor.grain_count))
        rng = np.random.default_rng(19)
        d = np.concatenate([rng.normal(size=(15000, 3)),
                            (rng.normal(size=(26000, 3)) * [1.0, 1.0, 0.13]) @ self._tilt()])
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = np.concatenate([0.03 + 0.60 * rng.random(15000) ** 9,
                                         0.02 + 0.20 * rng.random(26000) ** 6])
        self.far_rgb = np.array([0.80, 0.88, 1.0]) + rng.random((41000, 1)) * [0.2, 0.0, -0.3]
        self._setup_band(rng)

    def _setup_band(self, rng) -> None:
        """Soft light of the Milky Way with dark lanes, as a cloud of far points."""
        n = 420_000
        lon = rng.uniform(-math.pi, math.pi, n)
        lat = rng.normal(0.0, 0.12, n)
        k = rng.normal(size=(26, 2)) * np.linspace(2.0, 26.0, 26)[:, None]
        ph = rng.uniform(0, 2 * math.pi, 26)
        amp = 1.0 / (1.0 + np.linspace(0.0, 4.5, 26))
        noise = sum(a * np.sin(q[0] * lon + 2.2 * q[1] * lat + p) for a, q, p in zip(amp, k, ph))
        noise = noise / math.sqrt(0.5 * float((amp ** 2).sum()))
        lane = np.exp(-((lat - 0.030 * noise) / 0.040) ** 2)
        w = np.exp(0.95 * noise - 0.45) * (1.0 - 0.92 * lane) * (0.55 + 0.45 * np.cos(lon))
        p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
        self.band = (p @ self._tilt()).astype(np.float32)
        warm = np.exp(-(lat / 0.10) ** 2)[:, None]
        rgb = np.array([0.42, 0.58, 1.0]) * (1 - warm) + np.array([1.0, 0.66, 0.42]) * warm
        self.band_rgb = (rgb * np.maximum(w, 0.0)[:, None]).astype(np.float32)

    @staticmethod
    def _tilt() -> np.ndarray:
        """Rows: the band's centre, the direction along it, and its pole.

        It crosses the last view at a slant above the planets.
        """
        az, el, slant = math.radians(330.0), math.radians(2.0), math.radians(58.0)
        out = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        side = np.array([-math.sin(az), math.cos(az), 0.0])
        up = np.cross(out, side)
        along = math.cos(slant) * side + math.sin(slant) * up
        return np.stack([out, along, np.cross(out, along)])

    @staticmethod
    def _pole(name: str) -> np.ndarray:
        tilt = math.radians({"Earth": 23.4, "Mars": 25.2, "Jupiter": 3.1, "Saturn": 26.7,
                             "Uranus": 97.8, "Neptune": 28.3}.get(name, 1.0))
        return np.array([math.sin(tilt) * 0.8, math.sin(tilt) * 0.6, math.cos(tilt)])

    # -- the disc's surface -------------------------------------------------
    def _setup_map(self) -> None:
        m = self.m
        lo, hi = pb.DISC
        self.map_r = lo * (hi / lo) ** (np.arange(MAP_R) / (MAP_R - 1.0))
        self.map_a = np.arange(MAP_A) * 2.0 * math.pi / MAP_A
        rng = np.random.default_rng(8)
        n = 64
        self.modes = (np.concatenate([rng.integers(1, 9, n // 2), rng.integers(9, 40, n // 2)]),
                      np.concatenate([rng.normal(0, 9.0, n // 2), rng.normal(0, 45.0, n // 2)]),
                      rng.uniform(0, 2 * math.pi, (2, n)))
        self.mr = m.array(self.map_r.astype(np.float32))[:, None]
        self.ma = m.array(self.map_a.astype(np.float32))[None, :]
        self.mw = m.array(pb.omega(self.map_r).astype(np.float32))[:, None]
        self.wakes = {p: m.array(pb.wake_angle(p, self.map_r).astype(np.float32))[:, None]
                      for p in pb.GIANTS}

    def disc_map(self, t: float):
        """Dust and gas over the disc: rings, gaps, wakes and sheared swirls."""
        m = self.m
        r = self.map_r
        base = (r / 9.0) ** -1.25 * np.exp(-(r / 39.0) ** 7) * pb.smooth((r - 2.7) / 1.2)
        base = base * pb.rings(r, t) * (0.05 + 0.95 * pb.gap(r, t)) * (0.03 * np.exp(-(r / 12.0) ** 2) + pb.gas_left(r, t))
        lnr = m.log(self.mr)
        # Swirls ride with the gas. Two sets take turns, so shear never winds
        # them into fine grooves.
        span, swirl = 7.0, 0.0
        for j in range(2):
            x = t / span + 0.5 * j
            age = (x - math.floor(x) - 0.5) * span
            w = math.sin(math.pi * (x - math.floor(x))) ** 2
            a = self.ma - self.mw * age - 0.02 * t
            mm, k, ph = self.modes
            part = 0.0
            for q in range(len(mm)):
                amp = 1.0 / math.sqrt(1.0 + mm[q] / 6.0)
                part = part + amp * m.sin(float(mm[q]) * a + float(k[q]) * lnr
                                          + float(ph[j, q]))
            swirl = swirl + w * part / math.sqrt(0.25 * len(mm))
        s = m.array(base.astype(np.float32))[:, None] * m.exp(0.48 * swirl)
        for p in pb.GIANTS:
            g = float(pb.growth(p, t - 0.5)) * pb.WAKE[p]
            if g < 0.01:
                continue
            rp = pb.orbit_r(p)
            da = self.ma - float(pb.angle(p, t, self.duration)) - self.wakes[p]
            da = da - 2.0 * math.pi * m.round(da / (2.0 * math.pi))
            off = m.abs(self.mr - rp)
            width = 0.30 + 0.045 * off
            crest = m.exp(-0.5 * (da * self.mr / width) ** 2 * 0.35)
            far = m.exp(-off / (0.75 * rp)) * m.clip((off - 0.5) / 1.5, 0.0, 1.0)
            s = s * (1.0 + 2.1 * g * crest * far)
        return s.reshape(-1).astype(m.float32)

    # -- the volume ---------------------------------------------------------
    @staticmethod
    def burst(t: float) -> float:
        """The flash as the star lights: fast up, slow down."""
        x = t - pb.IGNITE - 0.45
        return 1.6 * math.exp(-(x / (0.32 if x < 0.0 else 1.05)) ** 2)

    def state(self, t: float) -> dict[str, float]:
        fall = float(pb.smooth((t - 2.5) / (pb.FORM[1] - 2.5)))
        form = float(pb.smooth((t - pb.FORM[0]) / (pb.FORM[1] - pb.FORM[0])))
        lit = float(pb.smooth((t - pb.IGNITE) / 0.9))
        return {"radius": 62.0 * (1.0 - fall) + 40.0 * fall,
                "flat": 1.0 * (1.0 - fall) + 0.13 * fall,
                "wind": 0.10 + 0.05 * t + 1.05 * fall,
                "disc": form, "cloud": max(0.0, 1.0 - float(pb.smooth(
                    (t - pb.FORM[0] - 1.0) / 5.2))),
                "star": lit + self.burst(t),
                # A hush before the light: the hidden glow sinks, then the star fires.
                "core": (0.75 + 1.6 * fall) * (1.0 - lit) * (1.0 - 0.86 * float(
                    pb.smooth((t - 9.4) / 2.0))), "ignite": lit}

    def volume(self, cam, t: float, seed: int, bodies):
        m, k = self.m, 2 if self.w >= 700 else 1
        s = self.state(t)
        a = self.actor
        w, h = -(-self.w // k), -(-self.h // k)
        share = s["disc"]
        balls = [v for b in bodies for v in (*b["p"], b["r"])]
        p = [w, h, cam["cx"] / k, cam["cy"] / k, cam["f"] / k, *cam["pos"],
             *cam["axes"].reshape(-1), s["radius"], s["flat"], s["wind"], share,
             s["star"] * float(a.star_light), s["core"] * float(a.core_glow),
             float(a.sky_light), s["cloud"], *pb.DISC, float(a.haze), float(seed % 64),
             0.020 * t, len(bodies), *balls, 0.0]
        out = self.volume_kernel(
            inputs=[m.array(np.asarray(p, dtype=np.float32)), self.disc_map(t)],
            grid=(w * h, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(w * h * 6,)], output_dtypes=[m.float32])[0].reshape(h, w, 6)
        out = self._blur(out, 0.65)
        if k > 1:
            out = _resize_linear(out, h * k, w * k)[: self.h, : self.w]
        return out[..., :3], out[..., 3:]

    # -- dust grains --------------------------------------------------------
    def _setup_grains(self, n: int) -> None:
        m = self.m
        rng = np.random.default_rng(4)
        r = np.exp(rng.uniform(math.log(3.0), math.log(41.0), n * 2))
        r = r[rng.random(len(r)) < (r / 41.0) ** 0.9 + 0.05][: int(n * 0.72)]
        belt = rng.normal(0.5 * sum(pb.BELT), 0.27 * (pb.BELT[1] - pb.BELT[0]), int(n * 0.09))
        outer = rng.normal(0.5 * sum(pb.KUIPER), 0.30 * (pb.KUIPER[1] - pb.KUIPER[0]),
                           int(n * 0.07))
        # Clumps: many grains that draw together around a few hundred centres.
        lumps = 900
        lr = np.exp(rng.uniform(math.log(4.0), math.log(34.0), lumps))
        lr[:40] = pb.orbit_r("Jupiter") + rng.normal(0.0, 1.6, 40)
        which = rng.integers(0, lumps, n - len(r) - len(belt) - len(outer))
        self.kind = m.array(np.concatenate([
            np.zeros(len(r)), np.ones(len(belt)), np.full(len(outer), 2.0),
            np.full(len(which), 3.0)]).astype(np.float32))
        r_all = np.concatenate([r, belt, outer, lr[which]])
        ang = rng.uniform(0, 2 * math.pi, len(r_all))
        la = rng.uniform(0, 2 * math.pi, lumps)
        ang[-len(which):] = la[which]
        z = rng.normal(0.0, 1.0, len(r_all)) * 0.30 * pb.height(r_all)
        z[len(r):len(r) + len(belt)] = rng.normal(0.0, 0.16, len(belt))
        z[len(r) + len(belt):len(r) + len(belt) + len(outer)] = rng.normal(0.0, 0.42, len(outer))
        off = np.zeros((len(r_all), 3))
        ball = rng.normal(size=(len(which), 3)) * (0.12 + 1.1 * rng.random((lumps, 1))[which] ** 3)
        off[-len(which):] = ball
        z[-len(which):] = 0.0
        level = 0.25 + rng.pareto(2.1, len(r_all)).clip(0.0, 16.0)
        f = lambda a: m.array(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
        self.gr, self.ga, self.gz, self.goff = f(r_all), f(ang), f(z), f(off)
        self.gw, self.gl = f(pb.omega(r_all)), f(level)
        self.gmix = f(rng.random((len(r_all), 1)))
        self.per = 1.2e6 / n

    def grains(self, cam, t: float, mean_t):
        """Dust on its own orbit: sparkle, clumps, and the belts left at the end."""
        m = self.m
        on = float(pb.smooth((t - 9.5) / 4.0))
        if on < 0.005:
            return 0.0
        tight = float(pb.smooth((t - 13.5) / 6.5))
        eaten = float(pb.smooth((t - 21.0) / 5.0))
        left = float(pb.smooth((t - pb.CLEAR[0]) / (pb.CLEAR[1] - pb.CLEAR[0])))
        size = 3.0 * (1.0 - tight) + 0.13 * tight
        r = m.maximum(self.gr + self.goff[:, 0] * size, 2.0)
        a = self.ga + self.gw * t + self.goff[:, 1] * size * 1.6 / m.maximum(self.gr, 3.0)
        z = self.gz + self.goff[:, 2] * size * 0.30
        # Grains look up how much the giants have left at their distance.
        table = m.array((pb.gap(self.map_r, t) * pb.rings(self.map_r, t)).astype(np.float32))
        x = m.log(m.clip(r, *pb.DISC) / pb.DISC[0]) / math.log(pb.DISC[1] / pb.DISC[0])
        there = m.take(table, m.clip(x * (MAP_R - 1), 0, MAP_R - 1).astype(m.int32))
        level = m.where(self.kind < 0.5, there * (1.0 - 0.985 * left),
                        m.where(self.kind < 1.5, 0.30 + 0.05 * left,
                                m.where(self.kind < 2.5, 0.25 + 0.45 * left,
                                        (0.25 + 0.45 * tight) * (1.0 - eaten))))
        pts = m.stack([r * m.cos(a), r * m.sin(a), z], axis=1)
        x, y, depth = self.project_gpu(cam, pts)
        near = m.clip(cam["f"] / m.maximum(depth, 0.3) / (18.0 * self.sc), 0.02, 9.0)
        sun = 1.0 / (1.0 + (r / 17.0) ** 1.3)
        amp = float(self.actor.grain_gain) * on * self.per * self.sc ** 2 * self.gl * level \
            * near ** 0.9 * sun * m.clip((depth - 0.6) / 1.2, 0.0, 1.0)
        for b in mean_t:
            if b["r_px"] > 0.8:
                amp = m.where((depth > b["z"]) & ((x - b["x"]) ** 2 + (y - b["y"]) ** 2
                                                < b["r_px"] ** 2), 0.0, amp)
        rgb = m.array([1.0, 0.62, 0.28]) * (1.0 - self.gmix) + m.array([1.0, 0.86, 0.66]) \
            * self.gmix
        ice = m.clip((r - 9.5) / 9.0, 0.0, 1.0)[:, None] * (0.35 + 0.65 * self.gmix)
        rgb = rgb * (1.0 - ice) + m.array([0.30, 0.52, 1.0]) * ice
        return self.splat(x, y, rgb * amp[:, None], 0.72 * max(self.sc, 0.65), reach=1)

    # -- bodies ---------------------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, self.where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    def placed(self, cam, t: float) -> list[dict[str, Any]]:
        out = []
        for name in ("Sun", *pb.PLANETS):
            if name == "Sun":
                p, r = np.zeros(3), pb.SUN_R * float(pb.smooth((t - pb.IGNITE + 0.35) / 0.6))
            else:
                p = pb.position(name, t, self.duration)
                r = pb.PLANETS[name][1] * float(pb.growth(name, t)) ** 0.6
            if r < 0.02:
                continue
            x, y, z = (float(v) for v in self.project(cam, p))
            if z > 1.02 * r:
                out.append({"name": name, "p": p, "x": x, "y": y, "z": z, "r": r, "kind": "star",
                            "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 0.01))})
        return sorted(out, key=lambda b: -b["z"])

    def orbits(self, cam, t: float, bodies):
        """Thin orbit lines, brighter just behind each planet."""
        m = self.m
        show = float(pb.smooth((t - 27.5) / 3.0))
        if show < 0.01:
            return 0.0
        xs, ys, cols = [], [], []
        for name in pb.PLANETS:
            r = pb.orbit_r(name)
            a = float(pb.angle(name, t, self.duration)) - np.linspace(0.0, 2 * math.pi, 721)
            x, y, z = self.project(cam, np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1))
            u = np.linspace(0.0, 1.0, 721)
            level = 0.11 + 0.75 * np.maximum(1.0 - u / 0.42, 0.0) ** 1.6
            width = np.full(len(z), 1.3 * self.sc)
            self._line(x, y, z, width, show * level, TRAIL_RGB[name], bodies, name, xs, ys, cols)
        img = m.zeros((self.h, self.w, 3))
        for s0 in {a[0] for a in xs}:
            px, py, c = (np.concatenate([v[1] for v in q if v[0] == s0]) for q in (xs, ys, cols))
            img = img + self.splat(m.array(px.astype(np.float32)), m.array(py.astype(np.float32)),
                                   m.array(c.astype(np.float32)), s0)
        return img

    def sky(self, cam, t: float):
        m = self.m
        img = WellGridRenderer.backdrop(self, cam)
        level = float(curve(self.actor.band_keys, t))
        if level > 0.005:
            k = 4
            w, h = -(-self.w // k), -(-self.h // k)
            q = self.band @ cam["axes"].T.astype(np.float32)
            ok = q[:, 2] < -0.2
            q, rgb = q[ok], self.band_rgb[ok]
            x = (cam["cx"] - cam["f"] * q[:, 0] / q[:, 2]) / k
            y = (cam["cy"] + cam["f"] * q[:, 1] / q[:, 2]) / k
            soft = self.splat(m.array(x.astype(np.float32)), m.array(y.astype(np.float32)),
                              m.array(rgb), 1.0, w, h)
            soft = self._blur(soft, 1.5 * max(self.sc, 0.5)) * level * 0.022 * self.sc ** 2
            img = img + _resize_linear(soft, h * k, w * k)[: self.h, : self.w]
        return img * float(curve(self.actor.star_keys, t))

    def light(self, t: float, vol, jitter=(0.0, 0.0)):
        m = self.m
        cam = self.camera(t, jitter)
        bodies = self.placed(cam, t)
        img = self.sky(cam, t)
        img = img + self.orbits(cam, t, bodies)
        lit = self.state(t)["ignite"]
        for b in bodies:
            if abs(b["x"] - self.w / 2) > self.w / 2 + 7 * b["r_px"] + 60 or \
                    abs(b["y"] - self.h / 2) > self.h / 2 + 7 * b["r_px"] + 60:
                continue
            if b["name"] == "Sun":
                light, cover = self.star(b, cam, t)
                light, cover = light * lit * 2.2 / (1.0 + 6.0 * self.burst(t)), cover * lit
            elif b["r_px"] < 1.3:
                d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
                dot = m.exp(-0.5 * d2 / (1.1 * self.sc) ** 2)[..., None]
                light, cover = dot * m.array(TRAIL_RGB[b["name"]]) * b["r_px"], 0.0
            else:
                light, cover = self.planet(b, cam, np.zeros(3), 0.35 * t)
                # Newborn planets still glow from within.
                young = 1.0 - float(pb.smooth((t - pb.PLANETS[b["name"]][3][1]) / 4.0))
                light = light * (1.0 + 0.6 * young * m.array([1.0, 0.1, -0.5])) \
                    + 0.05 * young * cover * m.array([1.0, 0.24, 0.05])
                if b["name"] == "Saturn":
                    old = float(pb.smooth((t - 26.5) / 3.0))
                    rl, rc, near = self.rings(b, cam)
                    rl, rc = rl * old, rc * old
                    img = img * (1.0 - rc) + rl
                    img = img * (1.0 - cover) + light
                    light, cover = rl * near, rc * near
            img = img * (1.0 - cover) + light
        glow, clear = vol
        sun = next((b for b in bodies if b["name"] == "Sun"), None)
        if sun is not None:
            # Glare around the bright young star, with a burst as it lights up.
            d = m.sqrt((self.px - sun["x"]) ** 2 + (self.py - sun["y"]) ** 2) / max(
                sun["r_px"], 14.0 * self.sc)
            burst = self.burst(t)
            halo = 0.55 * m.exp(-m.maximum(d - 1.0, 0.0) / 0.9) + 0.13 / (1.0 + (d / 2.2) ** 2) ** 1.6
            ray = m.exp(-m.abs(self.px - sun["x"]) / (60.0 * self.sc)) * m.exp(
                -0.5 * ((self.py - sun["y"]) / (1.8 * self.sc)) ** 2)
            glow = glow + (halo * 0.75 * lit * (d > 0.9)
                           + burst * (1.5 * halo) + ray * (
                0.05 * lit + 1.1 * burst))[..., None] * m.array([1.0, 0.60, 0.27])
            glow = glow + (5.0 * burst * m.exp(-0.5 * (d / 1.35) ** 2))[..., None] \
                * m.array([1.0, 0.93, 0.80])
        dust = self.grains(cam, t, bodies)
        return img * clear + glow + dust * (0.35 + 0.65 * clear)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        cam = self.camera(t)
        vol = self.volume(cam, t, seed, self.placed(cam, t))
        m.eval(*vol)
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            total = total + m.minimum(self.light(at, vol, (
                _halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)), 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam = self.camera(t)
        bodies = self.placed(cam, t)
        s = self.state(t)
        if s["cloud"] > 0.05:
            # The first subject: the cloud, out to where its ragged edge ends.
            x, y, z = (float(v) for v in self.project(cam, np.zeros(3)))
            bodies.append({"name": "Cloud", "x": x, "y": y, "z": z,
                           "r_px": cam["f"] * 0.75 * s["radius"] / z})
        return {b["name"]: {
            "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
            "r_px": round(b["r_px"], 4),
            "in_frame": bool(0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h),
            "label_alpha": 0.0} for b in bodies}


def render_birth_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                      width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = PlanetBirthRenderer(spec, actor, width, height)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(r.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": r.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "planet_birth", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
