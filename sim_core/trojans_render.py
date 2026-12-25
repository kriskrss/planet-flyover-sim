"""Draws a trojan_swarms film: thousands of real asteroid orbits around the Sun.

Asteroids near the camera are rocks lit by the Sun; the rest are glowing points.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import trojans as tj
from sim_core.earth_laps_render import EarthLapsRenderer
from sim_core.kerr_raytracer_mlx import _METAL_HEADER, KerrRaytracerMLX, require_mlx
from sim_core.well_grid_render import _STAR_SOURCE, WellGridRenderer

SUN_R, JUPITER_R = 0.26, 0.17         # drawn far too big, or neither could be seen
ROCKS = 40
GOLD, BLUE = np.array([1.0, 0.47, 0.11]), np.array([0.12, 0.42, 1.0])

_HEAD = _METAL_HEADER + r"""
static inline float tj_hash(float3 p) {
    p = fract(p * float3(0.1031f, 0.1030f, 0.0973f)); p += dot(p, p.yzx + 33.33f);
    return fract((p.x + p.y) * p.z);
}
static inline float tj_noise(float3 p) {
    float3 i = floor(p), f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    float v[4];
    for (int k = 0; k < 4; k++) {
        float3 q = i + float3(0.0f, float(k & 1), float(k >> 1));
        v[k] = mix(tj_hash(q), tj_hash(q + float3(1, 0, 0)), f.x);
    }
    return mix(mix(v[0], v[1], f.y), mix(v[2], v[3], f.y), f.z);
}
// How far the surface stands out at direction q (length about one).
static inline float tj_lump(float3 q, float seed, float fine) {
    float3 s = q + seed * float3(3.1f, 5.7f, 7.3f);
    float h = 0.62f * (tj_noise(s * 1.3f) - 0.5f) + 0.26f * (tj_noise(s * 3.1f) - 0.5f);
    float pit = tj_noise(s * 4.6f + 9.0f);
    h -= 0.13f * smoothstep(0.66f, 0.82f, pit);
    h += fine * (0.09f * (tj_noise(s * 8.0f) - 0.5f) + 0.05f * (tj_noise(s * 19.0f) - 0.5f));
    return h;
}
"""

_ROCK = r"""
// p: W,H,cx,cy,f,n, axes9; rocks: x,y,z,r, seed,spin,sx,sy,sz,tone,light (view space)
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4];
float3 D = normalize(float3((px.x - p[2]) / f, (p[3] - px.y) / f, -1.0f));
float3x3 A = float3x3(float3(p[6], p[7], p[8]), float3(p[9], p[10], p[11]), float3(p[12], p[13], p[14]));
float3 col = float3(0.0f);
float cover = 0.0f;
for (int k = 0; k < int(p[5]) && cover < 0.5f; ++k) {
    const device float* q = rocks + k * 11;
    float3 C = float3(q[0], q[1], q[2]);
    float r = q[3], b = dot(D, C), R = 1.42f * r;
    float d2 = dot(C, C) - b * b;
    if (b <= 0.0f || d2 > R * R) continue;
    float t = max(b - sqrt(R * R - d2), 1e-4f), end = b + sqrt(R * R - d2);
    float c = cos(q[5]), s = sin(q[5]);
    float3x3 T = float3x3(float3(c, s, 0), float3(-s, c, 0), float3(0, 0, 1)) * A;
    float3 o = T * (-C) / r, d = T * D;             // the rock's own space, radius one
    bool hit = false;
    float3 P;
    for (int n = 0; n < 48 && t < end; ++n) {
        P = o + d * (t / r);
        float gap = length(P * float3(1.0f, 1.22f, 1.12f)) - 1.0f - tj_lump(normalize(P), q[4], 0.0f);
        if (gap < 0.004f) { hit = true; break; }
        t += gap * r * 0.62f;
    }
    if (!hit) continue;
    float e = max(0.012f, 1.2f * b / (f * r));
    float3 N0 = normalize(P), g;
    for (int a = 0; a < 3; ++a) {
        float3 h = float3(0.0f); h[a] = e;
        float3 u = P + h, v = P - h;
        g[a] = (length(u * float3(1.0f, 1.22f, 1.12f)) - tj_lump(normalize(u), q[4], 1.0f))
             - (length(v * float3(1.0f, 1.22f, 1.12f)) - tj_lump(normalize(v), q[4], 1.0f));
    }
    float3 N = normalize(g), S = T * float3(q[6], q[7], q[8]);
    float mu = dot(N, S), shade = smoothstep(-0.12f, 0.25f, dot(N0, S));
    float mark = 0.75f + 0.5f * tj_noise(N0 * 5.0f + q[4]);
    float3 skin = mix(float3(0.34f, 0.21f, 0.14f), float3(0.42f, 0.35f, 0.30f), q[9]) * mark;
    float edge = pow(1.0f - max(-dot(N, d), 0.0f), 3.0f);
    col = skin * (6.5f * max(mu, 0.0f) * shade + 0.030f) * float3(1.0f, 0.94f, 0.86f)
        + float3(1.0f, 0.75f, 0.48f) * 0.35f * edge * max(mu + 0.25f, 0.0f) * shade;
    col *= q[10];
    cover = 1.0f;
}
out[i * 4] = col.x; out[i * 4 + 1] = col.y; out[i * 4 + 2] = col.z; out[i * 4 + 3] = cover;
"""


class TrojanRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX | None = None) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        root = Path(__file__).resolve().parent.parent / "data" / "textures"
        img = np.asarray(Image.open(root / "2k_jupiter.jpg").convert("RGB"), np.float32) / 255
        self.tex = {"Jupiter": m.array(np.where(img <= 0.04045, img / 12.92,
                                                ((img + 0.055) / 1.055) ** 2.4))}
        self.star_kernel = m.fast.metal_kernel(
            name="trojan_sun", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        self.rock_kernel = m.fast.metal_kernel(
            name="trojan_rocks", input_names=["p", "rocks"], output_names=["out"],
            header=_HEAD, source=_ROCK)
        rng = np.random.default_rng(7)
        d = rng.normal(size=(14000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.010 + 0.40 * rng.random(14000) ** 14
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((14000, 1)) * [0.2, 0.0, -0.3]
        self.still = self.far
        o = tj.orbits()
        n = self.count = o["h"].size
        self.lead = o["lead"]
        bright = np.clip(10.0 ** (-0.2 * (o["h"] - 14.0)), 0.25, 5.0)
        self.size = 0.0085 * bright ** 0.8                 # drawn radius, au
        self.level = 0.10 + 0.30 * bright ** 1.5
        tint = rng.random((n, 1))
        self.rgb = np.where(self.lead[:, None], GOLD + tint * [0.0, 0.16, 0.12],
                            BLUE + tint * [0.16, 0.16, 0.0])
        self.seed, self.spin, self.tone = rng.random(n) * 40.0, rng.uniform(-1.0, 1.0, n), rng.random(n)

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, tj.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1]}

    def shown(self, t: float) -> np.ndarray:
        """How brightly each asteroid is lit; the second swarm waits its turn."""
        return np.where(self.lead, 1.0, float(tj._s((t - tj.SECOND[0]) / (tj.SECOND[1] - tj.SECOND[0]))))

    def body(self, cam, name: str, p: np.ndarray, r: float) -> dict[str, Any]:
        x, y, z = (float(v) for v in self.project(cam, p))
        return {"name": name, "p": p, "x": x, "y": y, "z": z, "r": r,
                "kind": "star" if name == "Sun" else "planet",
                "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 1e-4)) if z > r else 0.0}

    def _dots(self, x, y, rgb, sigma: float):
        a = self.m.array
        return self.splat(a(x.astype(np.float32)), a(y.astype(np.float32)), a(rgb.astype(np.float32)), sigma)

    def line(self, cam, p: np.ndarray, rgb: np.ndarray, level: np.ndarray, width: float):
        """A path drawn as close dots, evenly bright however far away."""
        x, y, z = self.project(cam, p)
        gap = np.hypot(np.gradient(x), np.gradient(y))
        ok = (z > 0.05) & (gap < 60.0)
        lv = np.where(ok, np.minimum(gap, 6.0) * level, 0.0)
        return self._dots(np.where(ok, x, -1e3), y, lv[:, None] * rgb, width * self.sc)

    def guides(self, t: float, cam):
        """Jupiter's orbit, and the triangle between the Sun, Jupiter and the swarm."""
        s, img = tj._s, 0.0
        on = float(s((t - 9.0) / 2.5))
        if on > 0.0:
            yr = float(tj.years(t)) + np.linspace(-11.862, 0.0, 5000)
            tail = 0.30 + 0.70 * np.linspace(0.0, 1.0, 5000) ** 6
            img = self.line(cam, tj.jupiter_still(yr) @ tj.turn(t).T, np.array([1.0, 0.72, 0.45]),
                            0.16 * on * tail, 0.95)
        tri = float(s((t - 14.2) / 1.2) * (1.0 - s((t - 18.6) / 1.4)))
        if tri > 0.0:
            j = tj.jupiter(t)
            c, d = math.cos(math.pi / 3), math.sin(math.pi / 3)
            top = np.array([c * j[0] - d * j[1], d * j[0] + c * j[1], j[2]])
            corners, k = [np.zeros(3), j, top, np.zeros(3)], np.linspace(0.0, 1.0, 1500)[:, None]
            grow = float(s((t - 14.2) / 2.0))
            p = np.concatenate([a + k * (b - a) for a, b in zip(corners, corners[1:])])
            lv = np.where(np.linspace(0, 1, len(p)) <= grow, 0.10 * tri, 0.0)
            img = img + self.line(cam, p, np.array([0.55, 0.92, 0.82]), lv, 1.0)
        return img

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam = self.camera(t, jitter)
        self.far = self.still @ tj.turn(t).T
        img = self.backdrop(cam)
        lines = self.guides(t, cam)
        img = img + lines
        sun = self.body(cam, "Sun", np.zeros(3), SUN_R)
        jup = self.body(cam, "Jupiter", tj.jupiter(t), JUPITER_R)
        p = tj.swarm(t)
        x, y, z = self.project(cam, p)
        lit = self.shown(t)
        near = np.maximum(z, 0.02)
        r_px = np.where(z > 0.03, cam["f"] * self.size / near, 0.0)
        big = tj._s((r_px / self.sc - 1.6) / 1.4) * (1.0 - tj._s((z - 2.5) / 2.0))   # near ones are rocks
        for b in sorted((sun, jup), key=lambda b: -b["z"]):
            if b["z"] <= 1.05 * b["r"] or abs(b["x"] - self.w / 2) > self.w / 2 + 6 * b["r_px"] + 40:
                continue
            if b["name"] == "Sun":
                c, cover = self.star(b, cam, 0.4 * t)
            else:
                c, cover = self.planet(b, cam, np.zeros(3), 0.5 * t + 2.2)
                c = 1.25 * m.maximum(c, 0.0) ** 1.35       # richer bands: it is far off and small
                rr = m.sqrt((self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2) / max(b["r_px"], 1e-3)
                c = c + 0.22 * (m.exp(-m.maximum(rr - 1.0, 0.0) / 0.35)[..., None] * (1.0 - cover)) \
                    * m.array([1.0, 0.62, 0.36])
            img = img * (1.0 - cover) + c
        # Points behind the Sun or Jupiter are hidden by them.
        for b in (sun, jup):
            lit = np.where((z > b["z"]) & (np.hypot(x - b["x"], y - b["y"]) < b["r_px"]), 0.0, lit)
        flux = np.minimum((9.0 / near) ** 0.8, 3.0) * float(self.actor.point_gain)
        seen = np.where(z > 0.03, lit * self.level * flux * (1.0 - big), 0.0)
        img = img + self._dots(np.where(z > 0.03, x, -1e3), y, seen[:, None] * self.rgb, max(0.85 * self.sc, 0.55))
        wide = seen * (self.level > 0.8) * 0.10
        pick = wide > 0.0
        if pick.any():
            img = img + self._dots(x[pick], y[pick], wide[pick, None] * self.rgb[pick], 2.6 * self.sc)
        return self.rocks(t, cam, p, x, y, z, r_px, big * lit, img)

    def rocks(self, t: float, cam, p, x, y, z, r_px, show, img):
        m = self.m
        ok = (show > 0.0) & (z > 0.045) & (x > -2 * r_px) & (x < self.w + 2 * r_px) \
            & (y > -2 * r_px) & (y < self.h + 2 * r_px)
        pick = np.flatnonzero(ok)
        if not pick.size:
            return img
        pick = pick[np.argsort(-r_px[pick])[:ROCKS]]
        pick = pick[np.argsort(z[pick])]
        q = (p[pick] - cam["pos"]) @ cam["axes"].T
        s = -p[pick] / np.linalg.norm(p[pick], axis=1, keepdims=True) @ cam["axes"].T
        grow = np.sqrt(show[pick])
        rows = np.column_stack([q, self.size[pick] * grow, self.seed[pick], self.spin[pick] * 0.55 * t,
                                s, self.tone[pick]])
        # Rocks that drift behind the words fall into shadow, so the words stay clear.
        s_ = tj._s
        near_text = s_((820.0 * self.sc - x[pick] + r_px[pick]) / (160.0 * self.sc)) \
            * s_((400.0 * self.sc - y[pick] + r_px[pick]) / (160.0 * self.sc))
        rows = np.column_stack([rows, 1.0 - 0.90 * near_text])
        # Columns of the matrix that takes the view back to the picture's frame.
        a = cam["axes"]
        head = [self.w, self.h, cam["cx"], cam["cy"], cam["f"], len(pick), *a.reshape(-1)]
        out = self.rock_kernel(
            inputs=[m.array(np.array(head, np.float32)), m.array(rows.astype(np.float32).reshape(-1))],
            grid=(self.w * self.h, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.w * self.h * 4,)], output_dtypes=[m.float32])[0].reshape(self.h, self.w, 4)
        return img * (1.0 - out[..., 3:]) + out[..., :3]

    frame = EarthLapsRenderer.frame

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}

        def put(b: dict[str, Any]) -> None:
            if b["z"] > 0.05:
                out[b["name"]] = {
                    "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
                    "r_px": round(b["r_px"], 4), "label_alpha": 0.0,
                    "in_frame": bool(0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h)}

        put(self.body(cam, "Sun", np.zeros(3), SUN_R))
        put(self.body(cam, "Jupiter", tj.jupiter(t), JUPITER_R))
        p = tj.swarm(t)
        put(self.body(cam, "Leading swarm", np.median(p[self.lead], axis=0), 0.5))
        if t > tj.SECOND[0]:
            put(self.body(cam, "Trailing swarm", np.median(p[~self.lead], axis=0), 0.5))
        return out


def render_trojan_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                       width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = TrojanRenderer(spec, actor, width, height)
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
                        "rate_label": str(fr.get("rate_label", "")), "anchors": r.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "trojan_swarms", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
