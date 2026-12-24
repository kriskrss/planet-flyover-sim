"""Draws a sun_voyage film: Sun, planets, trails and a particle Milky Way.

Everything is drawn on the GPU in linear light from one perspective camera.
Each frame averages several instants across the shutter, which gives both
motion blur and anti-aliasing.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.sun_voyage import (
    PLANETS,
    R0_UNITS,
    SUN_RADIUS,
    ecliptic_axes,
    path_table,
    planet_position,
    sun_position,
)

TRAIL_RGB = {
    "Sun": (1.0, 0.56, 0.16), "Mercury": (0.62, 0.55, 0.50),
    "Venus": (1.0, 0.72, 0.32), "Earth": (0.16, 0.46, 1.0),
    "Mars": (1.0, 0.24, 0.10), "Jupiter": (0.95, 0.60, 0.34),
    "Saturn": (0.98, 0.80, 0.46), "Uranus": (0.26, 0.90, 0.88),
    "Neptune": (0.20, 0.32, 1.0),
    "Moon": (0.72, 0.72, 0.74), "Io": (1.0, 0.82, 0.36), "Europa": (0.86, 0.78, 0.68),
    "Ganymede": (0.66, 0.62, 0.58), "Callisto": (0.56, 0.52, 0.48),
    "Enceladus": (0.80, 0.90, 1.0), "Titan": (1.0, 0.66, 0.24),
}
TEXTURE = {"Mercury": "2k_mercury", "Venus": "2k_venus_atmosphere",
           "Earth": "2k_earth_daymap", "Mars": "2k_mars", "Jupiter": "2k_jupiter",
           "Saturn": "2k_saturn", "Uranus": "2k_uranus", "Neptune": "2k_neptune"}
RING = (1.24, 2.27)  # Saturn's rings in planet radii

_SUN_SOURCE = r"""
// params: W, H, cx, cy, r_px, time, right xyz, up xyz, back xyz
uint i = thread_position_in_grid.x;
int W = int(params[0]);
float2 p = float2(float(int(i) % W) + 0.5f - params[2],
                  params[3] - float(int(i) / W) - 0.5f) / params[4];
float3 X = float3(params[6], params[7], params[8]);
float3 Y = float3(params[9], params[10], params[11]);
float3 Z = float3(params[12], params[13], params[14]);
float t = params[5];
float r = length(p);
float4 o = float4(0.0f);
float cover = clamp((1.0f - r) * params[4] + 0.5f, 0.0f, 1.0f);
if (cover > 0.0f) {
    float mu = sqrt(max(1.0f - r * r, 0.0f));
    float3 n = p.x * X + p.y * Y + mu * Z + 7.0f;
    float3 w = float3(kerr_fbm3(n * 2.6f + t * 0.05f),
                      kerr_fbm3(n * 2.6f + 11.3f - t * 0.04f),
                      kerr_fbm3(n * 2.6f + 23.9f)) - 0.47f;
    float3 q = n + 0.55f * w;
    float broad = smoothstep(0.32f, 0.62f, kerr_fbm3(q * 3.4f + 0.06f * t));
    float ridge = 1.0f - abs(2.0f * kerr_fbm3(q * 9.0f - 0.10f * t) - 0.94f);
    float cells = kerr_fbm3(q * 27.0f + 0.22f * t);
    float heat = 0.46f * broad + 0.38f * ridge * ridge + 0.34f * (cells - 0.25f);
    float active = smoothstep(0.56f, 0.70f, kerr_fbm3(q * 2.1f + 41.0f));
    float spot = active * smoothstep(0.56f, 0.66f, kerr_fbm3(q * 8.0f + 5.0f));
    heat = clamp(heat + 0.30f * active, 0.0f, 1.25f);
    float3 c = mix(float3(0.42f, 0.030f, 0.002f), float3(1.0f, 0.23f, 0.020f),
                   smoothstep(0.12f, 0.55f, heat));
    c = mix(c, float3(1.0f, 0.62f, 0.16f), smoothstep(0.50f, 0.98f, heat));
    c *= (0.55f + 1.45f * heat * heat) * (1.0f - 0.82f * spot);
    c *= 0.50f + 0.50f * mu;
    c += float3(1.0f, 0.20f, 0.02f) * pow(1.0f - mu, 3.0f) * 0.75f;
    o.rgb = c * 1.12f;
}
if (r > 0.985f && r < 3.8f) {
    float2 d = p / max(r, 1e-4f);
    float reach = 1.0f / (r * r);
    float s = kerr_fbm3(float3(d * 2.4f, r * 0.35f - 0.10f * t));
    float f = kerr_fbm3(float3(d * 8.5f, r * 0.55f - 0.16f * t));
    float rays = 0.30f + 1.05f * smoothstep(0.30f, 0.68f, s) * (0.55f + 0.75f * f);
    float glow = 0.62f * pow(reach, 1.75f) * rays + 0.050f * reach;
    // Loops of cooler gas standing on parts of the edge.
    float h = r - 1.0f;
    float where = smoothstep(0.52f, 0.66f, kerr_fbm3(float3(d * 1.9f, 8.3f)));
    float loops = 1.0f - abs(2.0f * kerr_fbm3(
        float3(d * 11.0f + 2.0f * s, h * 9.0f - 0.12f * t)) - 0.94f);
    float prom = where * smoothstep(0.55f, 0.95f, loops) * exp(-h / 0.055f);
    float fade = 1.0f - smoothstep(1.8f, 3.8f, r);
    o.rgb += (1.0f - cover) * fade * (glow * float3(1.0f, 0.36f, 0.085f)
             + prom * float3(1.5f, 0.24f, 0.03f));
}
out[i * 4u] = o.r; out[i * 4u + 1u] = o.g; out[i * 4u + 2u] = o.b;
out[i * 4u + 3u] = cover;
"""


def make_galaxy(count: int, seed: int = 15) -> dict[str, np.ndarray]:
    """Seeded barred spiral. Arm layout is illustrative, sizes are realistic.

    Returns star points, smooth gas points and dust points in scene units.
    """
    rng = np.random.default_rng(seed)
    pitch = math.tan(math.radians(13.0))
    bends = [(0.050, 3, 47.0, 0.4), (0.040, 7, 31.0, 2.1), (0.030, 13, 19.0, 4.0),
             (0.022, 23, 11.0, 1.2)]
    sr = np.clip(rng.gamma(3.2, 105.0, 420), 120.0, 900.0)
    sk = rng.integers(0, 4, 420)
    sa = 0.35 + sk * 0.5 * math.pi - np.log(np.maximum(sr, 60.0) / 230.0) / pitch
    spurs = np.stack([sr, sa + rng.normal(0.0, 0.07, 420), rng.uniform(18.0, 85.0, 420),
                      rng.uniform(0.05, 0.42, 420)], 1)

    def arm_offset(r, ang):
        """Signed angle to the nearest of four arms (two of them strong)."""
        phase = ang + np.log(np.maximum(r, 60.0) / 230.0) / pitch
        k = np.round((phase - 0.35) / (0.5 * math.pi))
        return phase - 0.35 - k * 0.5 * math.pi, k.astype(int) % 2

    def disc(n, scale, thick, tight, share, r_min=40.0):
        r = np.concatenate([rng.gamma(2.0, scale, n * 2)])
        r = r[(r > r_min) & (r < 1010.0)][:n]
        ang = rng.uniform(-math.pi, math.pi, len(r))
        off, minor = arm_offset(r, ang)
        # Pull a share of the points toward their arm.
        pull = rng.random(len(r)) < share * np.where(minor == 1, 0.72, 1.0)
        width = tight * (0.75 + 0.5 * rng.random(len(r)))
        ang = np.where(pull, ang - off + rng.normal(0.0, 1.0, len(r)) * width, ang)
        # Ragged arms: shared bends, then short spurs that trail off outward.
        wob = sum(a * np.sin(k * ang + r / q + ph) for a, k, q, ph in bends)
        ang = ang + np.where(pull, wob, 0.35 * wob)
        spur = pull & (rng.random(len(r)) < 0.34)
        which = rng.integers(0, len(spurs), len(r))
        run = rng.random(len(r)) ** 1.6
        sr, sa, length, lean = spurs[which].T
        jitter = rng.normal(0.0, 1.0, (2, len(r))) * (5.0 + 9.0 * run)
        r = np.where(spur, sr + length * run + jitter[0], r)
        ang = np.where(spur, sa - lean * run + jitter[1] / np.maximum(sr, 60.0), ang)
        z = rng.laplace(0.0, thick, len(r)) * (1.0 + (r / 900.0) ** 3)
        return np.stack([r * np.cos(ang), r * np.sin(ang), z], 1), r, pull

    def bulge(n, a):
        p = rng.normal(size=(n, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        p *= (a * rng.gamma(1.7, 0.55, n))[:, None]
        p *= np.array([1.55, 0.72, 0.52])
        c, s = math.cos(math.radians(27.0)), math.sin(math.radians(27.0))
        return p @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    stars, r, in_arm = disc(int(count * 0.80), 185.0, 5.5, 0.185, 0.74)
    core = bulge(count - len(stars), 118.0)
    n = len(stars)
    blue, warm = np.array([0.42, 0.60, 1.0]), np.array([1.0, 0.70, 0.42])
    mix = np.clip((r - 130.0) / 260.0, 0.0, 1.0)[:, None] * np.where(in_arm, 1.0, 0.45)[:, None]
    rgb = warm * (1.0 - mix) + blue * mix
    rgb = rgb * (0.75 + 0.5 * rng.random((n, 1)))
    lum = 0.22 + rng.pareto(1.9, n).clip(0.0, 26.0)
    knots = in_arm & (rng.random(n) < 0.035) & (r > 170.0)
    rgb[knots] = np.array([1.0, 0.20, 0.34])
    lum[knots] *= 2.6
    core_rgb = np.array([1.0, 0.72, 0.40]) * (0.8 + 0.4 * rng.random((len(core), 1)))
    gas, gr, garm = disc(int(count * 0.16), 190.0, 5.0, 0.17, 0.80)
    gmix = np.clip((gr - 110.0) / 250.0, 0.0, 1.0)[:, None]
    gas_rgb = np.array([1.0, 0.64, 0.34]) * (1 - gmix) + np.array([0.25, 0.40, 0.95]) * gmix
    core_gas = bulge(int(count * 0.05), 105.0)
    # Dust hugs the inner edge of each arm, in a thinner layer than the stars.
    dust, dr, darm = disc(int(count * 0.16), 175.0, 1.9, 0.105, 0.80, 95.0)
    lag = 0.12
    c, s = math.cos(lag), math.sin(lag)
    dust = dust @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
    return {
        "stars": f32(np.concatenate([stars, core])),
        "stars_rgb": f32(np.concatenate([rgb * lum[:, None], core_rgb * 0.95])),
        "gas": f32(np.concatenate([gas, core_gas])),
        "gas_rgb": f32(np.concatenate([
            gas_rgb * np.where(garm, 1.15, 0.45)[:, None],
            np.tile([1.7, 1.02, 0.50], (len(core_gas), 1))])),
        "dust": f32(dust), "dust_w": f32(np.where(darm, 1.05, 0.40) * rng.gamma(0.7, 1.4, len(dust))),
    }


class VoyageRenderer:
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.gain = float(actor.wave_gain)
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.table = path_table(actor.speed_keys, self.duration)
        g = make_galaxy(int(actor.star_count))
        # More points means finer grain, not a brighter galaxy.
        self.per_point = 1.5e6 / int(actor.star_count)
        self.g = {k: m.array(v) for k, v in g.items()}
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
        self.sun_kernel = m.fast.metal_kernel(
            name="voyage_sun", input_names=["params"], output_names=["out"],
            header=_METAL_HEADER, source=_SUN_SOURCE)
        rng = np.random.default_rng(7)
        d = rng.normal(size=(9000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.03 + 0.20 * rng.random(9000) ** 7

    # -- camera -----------------------------------------------------------
    def path(self, t: float) -> float:
        return float(np.interp(t, *self.table))

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        def where(name: str, at: float) -> np.ndarray:
            if name.lower() == "sun":
                return sun_position(self.path(at), self.gain)
            return np.zeros(3)

        pos, _aim, right, up, back = self.rig.evaluate_full(t, where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    def project(self, cam, p):
        q = (np.asarray(p) - cam["pos"]) @ cam["axes"].T
        z = -q[..., 2]
        safe = np.where(z > 1e-3, z, 1e-3)
        return (cam["cx"] + cam["f"] * q[..., 0] / safe,
                cam["cy"] - cam["f"] * q[..., 1] / safe, z)

    def project_gpu(self, cam, pts):
        m = self.m
        q = (pts - m.array(cam["pos"].astype(np.float32))) @ m.array(
            cam["axes"].T.astype(np.float32))
        z = -q[:, 2]
        safe = m.maximum(z, 1e-3)
        return (cam["cx"] + cam["f"] * q[:, 0] / safe,
                cam["cy"] - cam["f"] * q[:, 1] / safe, z)

    # -- drawing ----------------------------------------------------------
    def splat(self, x, y, rgb, sigma: float, w: int | None = None,
              h: int | None = None, reach: int | None = None):
        """Add soft points on the GPU. ``rgb`` is zero for hidden points."""
        m = self.m
        w, h = w or self.w, h or self.h
        r = reach or max(1, int(math.ceil(2.6 * sigma)))
        ok = (x > -r) & (x < w + r) & (y > -r) & (y < h + r)
        rgb = m.where(ok[:, None], rgb, 0.0)
        x = m.where(ok, x, -1000.0)
        y = m.where(ok, y, -1000.0)
        ix, iy = m.floor(x), m.floor(y)
        img = m.zeros((h * w + 1, rgb.shape[1]))
        for dy in range(-r, r + 1):
            gy = m.exp(-0.5 * ((iy + dy + 0.5 - y) / sigma) ** 2)
            for dx in range(-r, r + 1):
                px, py = ix + dx, iy + dy
                inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
                k = m.where(inside, py * w + px, h * w).astype(m.int32)
                g = gy * m.exp(-0.5 * ((ix + dx + 0.5 - x) / sigma) ** 2)
                img = img.at[k].add(rgb * g[:, None])
        return img[:-1].reshape(h, w, rgb.shape[1])

    def flux(self, z, near: float):
        """Inverse-square brightness, capped for the closest points."""
        m = self.m
        return m.where(z > 0.5, m.minimum((620.0 / m.maximum(z, 0.5)) ** 2, near), 0.0)

    def smooth_layers(self, cam):
        """Glowing gas and the dust that dims it, at one eighth size."""
        m = self.m
        k = 4
        w, h = -(-self.w // k), -(-self.h // k)
        x, y, z = self.project_gpu(cam, self.g["gas"])
        size = (self.w / 1080.0) ** 2 * self.per_point
        # Nearby points would show as blobs, so they fade out.
        def clear(z):
            q = m.clip((z - 90.0) / 420.0, 0.0, 1.0)
            return q * q * (3.0 - 2.0 * q)

        gas = self.splat(x / k, y / k, self.g["gas_rgb"] * (
            self.flux(z, 160.0) * clear(z) * 0.0046 * size)[:, None], 1.3, w, h)
        x, y, z = self.project_gpu(cam, self.g["dust"])
        tau = self.splat(x / (k / 2), y / (k / 2), (
            self.g["dust_w"] * self.flux(z, 90.0) * clear(z) * 0.034 * size)[:, None], 1.3,
            2 * w, 2 * h)
        gas = self._blur(gas, 1.6)
        return (_resize_linear(gas, h * k, w * k)[: self.h, : self.w],
                _resize_linear(self._blur(tau, 1.0), h * k, w * k)[: self.h, : self.w])

    def _blur(self, img, sigma: float):
        m = self.m
        r = int(math.ceil(3 * sigma))
        x = m.arange(-r, r + 1, dtype=m.float32)
        g = m.exp(-0.5 * (x / sigma) ** 2)
        g = g / g.sum()
        c = int(img.shape[2])
        kv = m.broadcast_to(g.reshape(1, -1, 1, 1), (c, 2 * r + 1, 1, 1))
        kh = m.broadcast_to(g.reshape(1, 1, -1, 1), (c, 1, 2 * r + 1, 1))
        out = m.conv2d(img[None], kv, padding=(r, 0), groups=c)
        return m.conv2d(out, kh, padding=(0, r), groups=c)[0]

    def visible_stars(self, cam):
        """The stars near the frame; the rest are skipped for this frame."""
        m = self.m
        x, y, z = self.project_gpu(cam, self.g["stars"])
        mx, my = 0.06 * self.w, 0.06 * self.h
        ok = np.array((z > 0.4) & (x > -mx) & (x < self.w + mx)
                      & (y > -my) & (y < self.h + my))
        k = m.array(np.flatnonzero(ok).astype(np.int32))
        return self.g["stars"][k], self.g["stars_rgb"][k]

    def points(self, cam, stars, stars_rgb):
        m = self.m
        x, y, z = self.project_gpu(cam, stars)
        size = self.sc * self.sc * self.per_point ** 0.75
        img = self.splat(x, y, stars_rgb * (
            self.flux(z, 9.0) * 0.21 * size)[:, None], 0.62 * max(self.sc, 0.6),
                         reach=1)
        q = self.far @ cam["axes"].T
        fz = np.maximum(-q[:, 2], 1e-3)
        level = np.where(-q[:, 2] > 0.05, self.far_level, 0.0)
        fx, fy = cam["cx"] + cam["f"] * q[:, 0] / fz, cam["cy"] - cam["f"] * q[:, 1] / fz
        return img + self.splat(
            m.array(fx.astype(np.float32)), m.array(fy.astype(np.float32)),
            m.array((level[:, None] * [0.8, 0.88, 1.0]).astype(np.float32)), 0.8 * self.sc)

    def bodies(self, s: float, cam) -> list[dict[str, Any]]:
        out = []
        for name in ("Sun", *PLANETS):
            p = sun_position(s, self.gain) if name == "Sun" \
                else planet_position(name, s, self.gain)
            r = SUN_RADIUS if name == "Sun" else PLANETS[name][2]
            x, y, z = (float(v) for v in self.project(cam, p))
            if z < 0.4:
                continue
            out.append({"name": name, "p": p, "x": x, "y": y, "z": z,
                        "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 0.01))})
        return sorted(out, key=lambda b: -b["z"])

    def sun(self, b, cam, t: float):
        """Surface and corona. Far away it becomes a small steady glow."""
        m = self.m
        r_px = max(b["r_px"], 3.4 * self.sc)
        params = np.array([self.w, self.h, b["x"], b["y"], r_px, t,
                           *cam["axes"].reshape(-1)], dtype=np.float32)
        out = self.sun_kernel(
            inputs=[m.array(params)], grid=(self.w * self.h, 1, 1),
            threadgroup=(256, 1, 1), output_shapes=[(self.w * self.h * 4,)],
            output_dtypes=[m.float32])[0].reshape(self.h, self.w, 4)
        # A thin horizontal lens flare, stronger once the Sun is a point.
        far = 1.0 - min(1.0, b["r_px"] / (26.0 * self.sc))
        dx, dy = (self.px - b["x"]) / self.sc, (self.py - b["y"]) / self.sc
        flare = m.exp(-m.abs(dx) / (70.0 + 1.1 * r_px / self.sc)) * m.exp(
            -0.5 * (dy / 1.5) ** 2) * (0.12 + 0.28 * far)
        spark = far * 1.6 * m.exp(-0.5 * (dx * dx + dy * dy) / 4.6 ** 2)
        extra = (flare + spark)[..., None] * m.array([1.0, 0.62, 0.28])
        return out[..., :3] + extra, out[..., 3:]

    def planet(self, b, cam, sun_p, spin: float):
        m = self.m
        name, r = b["name"], b["r_px"]
        x, y = (self.px - b["x"]) / r, (b["y"] - self.py) / r
        rr = m.sqrt(x * x + y * y)
        cover = m.clip((1.0 - rr) * r + 0.5, 0.0, 1.0)
        z = m.sqrt(m.maximum(1.0 - rr * rr, 0.0))
        cut = m.maximum(rr, 1.0)
        x, y = x / cut, y / cut
        axes = cam["axes"]
        n = [x * float(axes[0, i]) + y * float(axes[1, i]) + z * float(axes[2, i])
             for i in range(3)]
        sun = sun_p - b["p"]
        sun = sun / np.linalg.norm(sun)
        lit = sum(n[i] * float(sun[i]) for i in range(3))
        pole = self._pole(name)
        e1 = np.cross(pole, [0.31, 0.95, 0.05])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(pole, e1)
        g = [sum(n[i] * float(v[i]) for i in range(3)) for v in (e1, e2, pole)]
        tex = self.tex[name]
        h, w = int(tex.shape[0]), int(tex.shape[1])
        u = ((m.arctan2(g[1], g[0]) - spin) / (2.0 * math.pi)) % 1.0 * w - 0.5
        v = m.clip((0.5 - m.arcsin(m.clip(g[2], -1.0, 1.0)) / math.pi) * h - 0.5, 0, h - 1.001)
        x0, y0 = m.floor(u), m.floor(v)
        tx, ty = (u - x0)[..., None], (v - y0)[..., None]
        xi, yi = x0.astype(m.int32), y0.astype(m.int32)
        flat = tex.reshape(-1, 3)
        def at(dx, dy):
            return m.take(flat, m.minimum(yi + dy, h - 1) * w + (xi + dx) % w, axis=0)
        col = ((at(0, 0) * (1 - tx) + at(1, 0) * tx) * (1 - ty)
               + (at(0, 1) * (1 - tx) + at(1, 1) * tx) * ty)
        day = m.clip((lit + 0.12) / 1.12, 0.0, 1.0)[..., None]
        rim = ((1.0 - z) ** 3)[..., None]
        light = col * (day * 1.75 * m.array([1.0, 0.94, 0.86]) + 0.32) \
            + rim * m.array(TRAIL_RGB[name]) * (0.10 + 0.40 * day)
        return light * cover[..., None], cover[..., None]

    @staticmethod
    def _pole(name: str) -> np.ndarray:
        tilt = math.radians({"Earth": 23.4, "Mars": 25.2, "Jupiter": 3.1, "Saturn": 26.7,
                             "Uranus": 97.8, "Neptune": 28.3}.get(name, 1.0))
        e = ecliptic_axes()
        return math.cos(tilt) * e[2] + math.sin(tilt) * e[0]

    def rings(self, b, cam):
        """Saturn's rings: (light, coverage, nearer-than-planet mask)."""
        m = self.m
        pole = cam["axes"] @ self._pole("Saturn")
        if abs(pole[2]) < 0.02:
            pole[2] = 0.02
        x, y = (self.px - b["x"]) / b["r_px"], (b["y"] - self.py) / b["r_px"]
        z = -(x * float(pole[0]) + y * float(pole[1])) / float(pole[2])
        rho = m.sqrt(x * x + y * y + z * z)
        f = (rho - RING[0]) / (RING[1] - RING[0])
        n = int(self.ring.shape[0])
        c = m.take(self.ring, m.clip(f * n, 0, n - 1).astype(m.int32), axis=0)
        edge = m.clip(f * 40.0, 0.0, 1.0) * m.clip((1.0 - f) * 40.0, 0.0, 1.0)
        cover = (c[..., 3] * edge * 0.92)[..., None]
        light = m.array([0.95, 0.80, 0.58]) * (0.35 + 0.65 * c[..., :3]) * cover
        return light, cover, (z > 0.0)[..., None]

    def trail_points(self, s: float, cam, bodies):
        """Points along every trail, spaced under a pixel apart on screen."""
        dist = cam["dist"]
        wide = min(1.0, max(0.0, math.log(dist / 60.0) / math.log(12.0)))
        xs, ys, cols = [], [], []
        curtain = 4.0 * float(self.actor.curtain) * wide
        for name in ("Sun", *PLANETS):
            # Far out only the Sun's own path stays; planet trails shorten.
            length = (90.0 + 14.0 * dist) if name == "Sun" else (26.0 + 3.0 * min(dist, 150.0))
            length = min(length, s + float(self.actor.preroll))
            step = max(0.05, min((8.0 if name == "Sun" else PLANETS[name][1] / 60.0),
                                 dist / 60.0))
            q = np.linspace(s, s - length, max(200, int(length / step)))
            p = sun_position(q, self.gain) if name == "Sun" \
                else planet_position(name, q, self.gain)
            x, y, z = self.project(cam, p)
            back = (s - q) / length
            level = np.maximum(1.0 - back, 0.0) ** (1.1 if name == "Sun" else 1.7)
            world = (0.13 if name == "Sun" else 0.050) * (1.0 - 0.7 * back)
            width = cam["f"] * world / np.maximum(z, 0.3)
            if name == "Sun":
                width = np.maximum(width, 1.5 * self.sc * (1.0 - 0.5 * back))
            gain = (0.85 + 0.75 * wide if name == "Sun" else 0.46 - 0.10 * wide)
            self._line(x, y, z, width, level * gain, TRAIL_RGB[name], bodies, name,
                       xs, ys, cols)
        if curtain > 0.01:
            # Fine vertical lines from the Sun's path down to the mid-plane.
            top = np.arange(math.floor(s / 7.0) * 7.0, max(s - 2300.0, -float(
                self.actor.preroll)), -7.0)
            p = sun_position(top, self.gain)
            for pt, q in zip(p, top):
                seg = np.linspace(pt, pt * [1.0, 1.0, 0.0], 5)
                x, y, z = self.project(cam, seg)
                fade = (1.0 - (s - q) / 2300.0) ** 1.4
                self._line(x, y, z, np.zeros(5), np.linspace(0.17, 0.03, 5) * curtain * fade,
                           (0.55, 0.62, 0.95), [], "", xs, ys, cols)
        if not xs:
            return {}
        return {k: (np.concatenate([a[1] for a in xs if a[0] == k]),
                    np.concatenate([a[1] for a in ys if a[0] == k]),
                    np.concatenate([a[1] for a in cols if a[0] == k]))
                for k in {a[0] for a in xs}}

    def _line(self, x, y, z, width, level, rgb, bodies, own, xs, ys, cols) -> None:
        ok = (z[:-1] > 0.3) & (z[1:] > 0.3)
        big = 2.0 * max(self.w, self.h)
        ok &= (np.abs(x[:-1] - self.w / 2) < big) & (np.abs(y[:-1] - self.h / 2) < big)
        i = np.where(ok)[0]
        if not len(i):
            return
        gap = 0.75
        seg = np.hypot(x[i + 1] - x[i], y[i + 1] - y[i])
        n = np.clip(np.ceil(seg / gap).astype(int), 1, 4000)
        k = np.repeat(np.arange(len(i)), n)
        f = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
        def at(a):
            return a[i][k] + f * (a[i + 1] - a[i])[k]
        px, py, pz, pw, pl = at(x), at(y), at(z), at(width), at(level)
        hidden = np.zeros(len(px), dtype=bool)
        for b in bodies:
            if b["r_px"] > 1.5 and b["name"] != own:
                hidden |= (pz > b["z"]) & (
                    np.hypot(px - b["x"], py - b["y"]) < b["r_px"])
        own_b = next((b for b in bodies if b["name"] == own), None)
        if own_b is not None:
            # Stop just short of the body, so the soft line never smears over it.
            hidden |= np.hypot(px - own_b["x"], py - own_b["y"]) < (
                own_b["r_px"] + (0.9 * np.clip(pw, 0.0, 9.0) if own_b["r_px"] > 3 else 0.0))
        inside = (px > -20) & (px < self.w + 20) & (py > -20) & (py < self.h + 20) & ~hidden
        px, py, pw, pl = px[inside], py[inside], pw[inside], pl[inside]
        spacing = np.minimum(seg / n, gap)[k][inside]
        sig = np.clip(pw, 0.72 * self.sc, 9.0)
        # Thin far lines dim instead of shrinking below a pixel.
        thin = np.clip(pw / (0.72 * self.sc), 0.55, 1.0)
        for lo, hi, s0 in ((0.0, 1.1, 0.8), (1.1, 1.9, 1.5), (1.9, 3.4, 2.6),
                           (3.4, 6.0, 4.6), (6.0, 99.0, 7.4)):
            sel = (sig >= lo) & (sig < hi)
            if sel.any():
                amp = pl[sel] * thin[sel] * spacing[sel] / (2.507 * s0) * 1.15
                xs.append((s0, px[sel]))
                ys.append((s0, py[sel]))
                cols.append((s0, amp[:, None] * np.asarray(rgb)[None, :]))

    # -- frame ------------------------------------------------------------
    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        gas, tau = self.smooth_layers(self.camera(t))
        dim = m.exp(-tau * m.array([0.80, 1.05, 1.35]))
        stars = self.visible_stars(self.camera(t))
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            cam = self.camera(at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5))
            s = self.path(at)
            img = (self.points(cam, *stars) + gas) * dim
            # Roll off the edge-on band, so planets in front of it stay clear.
            img = img / (1.0 + img.max(axis=-1, keepdims=True) / 0.85)
            bodies = self.bodies(s, cam)
            sun_p = sun_position(s, self.gain)
            for b in bodies:
                if b["name"] == "Sun":
                    light, cover = self.sun(b, cam, at)
                elif b["r_px"] < 0.35 * self.sc:
                    continue
                elif b["r_px"] < 1.3:
                    # Too small for a surface: keep it as a clean dot.
                    d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
                    dot = m.exp(-0.5 * d2 / (1.05 * self.sc) ** 2)[..., None]
                    light, cover = dot * m.array(TRAIL_RGB[b["name"]]) * b["r_px"], 0.0
                else:
                    light, cover = self.planet(b, cam, sun_p, 0.5 * at)
                    if b["name"] == "Saturn":
                        rl, rc, near = self.rings(b, cam)
                        img = img * (1.0 - rc) + rl
                        img = img * (1.0 - cover) + light
                        front = rc * near
                        light, cover = rl * near, front
                img = img * (1.0 - cover) + light
            lines = m.zeros_like(img)
            for s0, (x, y, c) in self.trail_points(s, cam, bodies).items():
                # Wide soft lines are drawn small and scaled up.
                k = 4 if s0 > 4.0 else 2 if s0 > 2.0 else 1
                w, h = -(-self.w // k), -(-self.h // k)
                part = self.splat(
                    m.array((x / k).astype(np.float32)), m.array((y / k).astype(np.float32)),
                    m.array(c.astype(np.float32)), s0 / k, w, h)
                if k > 1:
                    part = _resize_linear(part, h * k, w * k)[: self.h, : self.w]
                lines = lines + part
            # A trail hides the stars behind it instead of adding to them.
            hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
            img = img * (1.0 - hide) + lines
            total = total + m.minimum(img, 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam = self.camera(t)
        near = min(1.0, max(0.0, (float(self.actor.label_max_dist) - cam["dist"])
                            / (0.25 * float(self.actor.label_max_dist))))
        out = {}
        for b in self.bodies(self.path(t), cam):
            out[b["name"]] = {
                "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
                "r_px": round(b["r_px"], 4),
                "in_frame": bool(0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h),
                "label_alpha": round(near, 4) if b["name"] == "Earth" else 0.0}
        return out


def render_voyage_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                       width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    vr = VoyageRenderer(spec, actor, width, height)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(vr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": vr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "sun_voyage", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
