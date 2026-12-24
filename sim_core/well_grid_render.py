"""Draws a well_grid film: planets, stars and black holes in one glowing grid.

The grid is found by marching each pixel's ray to the curved sheet on the GPU,
so its lines stay sharp from a close-up of Earth to the final wide view.
Black holes come from the Kerr raytracer. Everything is added in linear light.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import well_grid as wg
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrCameraConfig,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    require_mlx,
)
from sim_core.sun_voyage_render import VoyageRenderer

# Glow each body casts on the grid: linear colour, strength.
LIGHT = {
    "Earth": ((0.20, 0.50, 1.0), 0.7), "Jupiter": ((1.0, 0.62, 0.36), 0.6),
    "Sun": ((1.0, 0.50, 0.12), 3.2), "Sirius B": ((0.55, 0.75, 1.0), 4.0),
    "Arcturus": ((1.0, 0.20, 0.05), 2.6), "Cygnus X-1": ((1.0, 0.52, 0.20), 3.5),
    "Sagittarius A*": ((1.0, 0.50, 0.20), 2.4),
}
# low, middle and high surface colours, cell scale, contrast, glow strength
STAR = {
    "Sun": ((0.42, 0.030, 0.002), (1.0, 0.23, 0.020), (1.0, 0.62, 0.16), 1.0, 1.0, 1.0),
    "Sirius B": ((0.55, 0.72, 1.0), (0.72, 0.86, 1.0), (0.95, 0.98, 1.0), 1.6, 0.18, 1.5),
    "Arcturus": ((0.20, 0.006, 0.001), (0.85, 0.075, 0.010), (1.0, 0.34, 0.07), 0.42, 1.0, 0.75),
}
DISC_OUT_RG = 9.0

_SHEET_SOURCE = r"""
// p: W,H,cx,cy,f, pos3, right3, up3, back3, t, n; then n*12 body rows
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4];
float3 O = float3(p[5], p[6], p[7]);
float3 X = float3(p[8], p[9], p[10]), Y = float3(p[11], p[12], p[13]);
float3 Z = float3(p[14], p[15], p[16]);
int n = int(p[18]);
float2 s = float2((px.x - p[2]) / f, (p[3] - px.y) / f);
float3 raw = s.x * X + s.y * Y - Z;       // one unit of view depth
float len = length(raw);
float3 D = raw / len;
// Opaque balls hide the grid behind them; a hole splits it into two layers.
float stop = 1e9f, split = 1e9f;
for (int b = 0; b < n; ++b) {
    const device float* q = p + 19 + b * 12;
    float2 d = float2(px.x - q[7], px.y - q[8]);
    float rr = length(d) / max(q[9], 1e-3f);
    if (q[6] > 0.5f) {
        if (rr < q[11]) split = min(split, q[10] * len);
    } else if (rr < 1.0f && q[10] > 0.0f) {
        stop = min(stop, (q[10] - q[5] * sqrt(1.0f - rr * rr)) * len);
    }
}
float3 nearc = float3(0.0f), farc = float3(0.0f);
float clearN = 1.0f, clearF = 1.0f;
float t = 0.05f;
if (D.z < -1e-5f) t = max(t, (0.3f - O.z) / D.z);
else if (O.z > 0.3f) t = 1e9f;
float gap0 = 1e9f, t0 = t;
bool first = true;
for (int k = 0; k < 420 && t < min(stop, 900.0f); ++k) {
    float3 P = O + t * D;
    if (P.z > 0.4f && D.z > 0.0f) break;
    float h = 0.0f; float2 g = float2(0.0f);
    float3 lamp = float3(0.0f);
    float hole = 0.0f; float2 nd = float2(1.0f); float nr = 1e9f;
    for (int b = 0; b < n; ++b) {
        const device float* q = p + 19 + b * 12;
        float2 d = P.xy - float2(q[0], q[1]);
        float rho = max(length(d), 1e-5f);
        float rc = q[2], fall = exp(-(rho / q[4]) * (rho / q[4]));
        float v;
        if (rho >= rc) {
            v = -q[3] * rc / rho * fall;
            g += d / rho * (-v) * (1.0f / rho + 2.0f * rho / (q[4] * q[4]));
        } else if (q[6] > 0.5f) {
            v = -q[3] - 40.0f;             // no floor
            hole = 1.0f;
        } else {
            float r = q[5], e = exp(-(rc / q[4]) * (rc / q[4]));
            float bowl = sqrt(max(r * r - rho * rho, 0.0f));
            v = -q[3] * e + 0.6f * r - bowl;
            g += d / max(bowl, 0.05f * r);
        }
        h += v;
        if (rho / rc < nr) { nr = rho / rc; nd = d; }
    }
    float gap = P.z - h;
    float slope2 = dot(g, g);
    if (!first && gap * gap0 <= 0.0f && hole < 0.5f) {
        float u = gap0 / (gap0 - gap);
        float th = mix(t0, t, clamp(u, 0.0f, 1.0f));
        if (th < stop) {
            float3 Q = O + th * D;
            float3 N = normalize(float3(-g.x, -g.y, 1.0f));
            float dn = dot(D, N);
            dn = (abs(dn) < 0.03f) ? (dn < 0.0f ? -0.03f : 0.03f) : dn;
            float3 dx = th / (f * len) * (X - D * dot(X, N) / dn);
            float3 dy = th / (f * len) * (Y - D * dot(Y, N) / dn);
            // Square grid at two spacings that hand over smoothly.
            float foot = th / (f * len);
            float lev = log2(max(foot * 46.0f, 1e-6f)) * 0.5f;
            float base = floor(lev), mixl = smoothstep(0.35f, 0.95f, lev - base);
            float line = 0.0f;
            for (int a = 0; a < 3; ++a) {
                float sp = pow(4.0f, base + float(a));
                float amp = a == 0 ? 0.095f * (1.0f - mixl) : a == 1 ? mix(0.58f, 0.095f, mixl)
                                                             : mix(1.0f, 0.58f, mixl);
                float2 fw = float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y)));
                float2 off = abs(fract(Q.xy / sp + 0.5f) - 0.5f) * sp;
                float half_px = a == 0 ? 0.75f : a == 1 ? 0.95f : 1.25f;
                half_px *= p[0] / 1080.0f;
                float2 c = exp(-0.5f * pow(off / max(fw * half_px, 1e-6f), 2.0f));
                c *= clamp(sp / (fw * 7.0f), 0.0f, 1.0f);
                line = max(line, amp * max(c.x, c.y));
            }
            // Steep walls: spokes and rings around the well instead.
            float steep = smoothstep(0.7f, 1.8f, sqrt(slope2));
            if (steep > 0.0f) {
                float rho = max(length(nd), 1e-5f);
                float ang = atan2(nd.y, nd.x) / 6.2831853f * 28.0f;
                float2 td = float2(-nd.y, nd.x) / (rho * rho) * 28.0f / 6.2831853f;
                float aw = length(float2(dot(td, dx.xy), dot(td, dy.xy)));
                float ao = abs(fract(ang + 0.5f) - 0.5f);
                float zl = log2(max(length(float2(dx.z, dy.z)) * 30.0f, 1e-6f));
                float zb = floor(zl), zm = zl - zb;
                float zw = max(length(float2(dx.z, dy.z)), 1e-6f);
                float s1 = pow(2.0f, zb), s2 = 2.0f * s1;
                float r1 = exp(-0.5f * pow(abs(fract(Q.z / s1 + 0.5f) - 0.5f) * s1 / zw, 2.0f));
                float r2 = exp(-0.5f * pow(abs(fract(Q.z / s2 + 0.5f) - 0.5f) * s2 / zw, 2.0f));
                float w = max(exp(-0.5f * pow(ao / max(aw, 1e-6f), 2.0f))
                              * clamp(1.0f / (aw * 9.0f), 0.0f, 1.0f),
                              max(r1 * (1.0f - zm), r2) * 0.55f);
                line = mix(line, w, steep);
            }
            for (int b = 0; b < n; ++b) {
                const device float* q = p + 19 + b * 12;
                const device float* e = p + 19 + n * 12 + b * 4;
                float2 d = Q.xy - float2(q[0], q[1]);
                float reach = q[5] * (q[6] > 0.5f ? 5.0f : 1.9f);
                lamp += float3(e[0], e[1], e[2]) * e[3]
                    / (1.0f + dot(d, d) / (reach * reach)) / (1.0f + dot(d, d) / (reach * reach));
            }
            float deep = clamp(-Q.z / 30.0f, 0.0f, 1.0f);
            float3 cold = mix(float3(0.030f, 0.13f, 0.42f), float3(0.20f, 0.10f, 0.62f), deep);
            // Fades with distance, and into the dark of a bottomless well.
            float far = exp(-pow(th / p[17], 2.0f));
            float sink = exp(-pow(max(-Q.z - 14.0f, 0.0f) / 22.0f, 2.0f));
            float3 col = (cold * 1.35f + lamp * 0.62f) * line * far * sink;
            col += (cold * 0.002f + lamp * 0.0015f) * far * sink;   // faint film
            float veil = 1.0f - 0.10f * far;
            if (th < split) { nearc += col * clearN; clearN *= veil * (1.0f - 0.45f * line * far); }
            else { farc += col * clearF; clearF *= veil * (1.0f - 0.45f * line * far); }
        }
    }
    if (hole > 0.5f) { first = true; }
    else { gap0 = gap; t0 = t; first = false; }
    float lo = 0.0022f * t;
    t += clamp(0.55f * abs(gap) / sqrt(1.0f + slope2), lo, 0.05f * t + 0.5f);
    if (P.z < -75.0f) break;
}
out[i * 8u] = nearc.x; out[i * 8u + 1u] = nearc.y; out[i * 8u + 2u] = nearc.z;
out[i * 8u + 3u] = clearN;
out[i * 8u + 4u] = farc.x; out[i * 8u + 5u] = farc.y; out[i * 8u + 6u] = farc.z;
out[i * 8u + 7u] = clearF;
"""

_STAR_SOURCE = r"""
// p: W,H,cx,cy,r, t, axes9, lo3, mid3, hi3, cell, contrast, glow
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 q = float2(float(int(i) % W) + 0.5f - p[2],
                  p[3] - float(int(i) / W) - 0.5f) / p[4];
float3 X = float3(p[6], p[7], p[8]), Y = float3(p[9], p[10], p[11]);
float3 Z = float3(p[12], p[13], p[14]);
float3 lo = float3(p[15], p[16], p[17]), md = float3(p[18], p[19], p[20]);
float3 hi = float3(p[21], p[22], p[23]);
float cell = p[24], con = p[25], glow = p[26], t = p[5];
float r = length(q);
float4 o = float4(0.0f);
float cover = clamp((1.0f - r) * p[4] + 0.5f, 0.0f, 1.0f);
if (cover > 0.0f) {
    float mu = sqrt(max(1.0f - r * r, 0.0f));
    float3 n = (q.x * X + q.y * Y + mu * Z) * cell + 7.0f;
    float3 w = float3(kerr_fbm3(n * 2.6f + t * 0.05f),
                      kerr_fbm3(n * 2.6f + 11.3f - t * 0.04f),
                      kerr_fbm3(n * 2.6f + 23.9f)) - 0.47f;
    float3 u = n + 0.55f * w;
    float broad = smoothstep(0.32f, 0.62f, kerr_fbm3(u * 3.4f + 0.06f * t));
    float ridge = 1.0f - abs(2.0f * kerr_fbm3(u * 9.0f - 0.10f * t) - 0.94f);
    float cells = kerr_fbm3(u * 27.0f + 0.22f * t);
    float heat = 0.46f * broad + 0.38f * ridge * ridge + 0.34f * (cells - 0.25f);
    float active = smoothstep(0.56f, 0.70f, kerr_fbm3(u * 2.1f + 41.0f));
    heat = clamp(heat + 0.30f * active, 0.0f, 1.25f);
    heat = mix(0.80f, heat, con);
    float3 c = mix(lo, md, smoothstep(0.12f, 0.55f, heat));
    c = mix(c, hi, smoothstep(0.50f, 0.98f, heat));
    c *= (0.55f + 1.45f * heat * heat) * (0.50f + 0.50f * mu);
    c += md * pow(1.0f - mu, 3.0f) * 0.75f;
    o.rgb = c * 1.12f * (con < 0.5f ? 1.9f : 1.0f);
}
if (r > 0.985f && r < 3.0f) {
    float2 d = q / max(r, 1e-4f);
    float reach = 1.0f / (r * r);
    float s = kerr_fbm3(float3(d * 2.4f, r * 0.35f - 0.10f * t));
    float g = kerr_fbm3(float3(d * 8.5f, r * 0.55f - 0.16f * t));
    float rays = 0.30f + 1.05f * smoothstep(0.30f, 0.68f, s) * (0.55f + 0.75f * g);
    float a = 0.62f * pow(reach, 1.75f) * rays + 0.018f * reach;
    a *= 1.0f - smoothstep(1.3f, 3.0f, r);
    o.rgb += (1.0f - cover) * a * glow * mix(md, hi, 0.35f);
}
out[i * 4u] = o.r; out[i * 4u + 1u] = o.g; out[i * 4u + 2u] = o.b;
out[i * 4u + 3u] = cover;
"""


class WellGridRenderer(VoyageRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.centres = wg.body_centres()
        self.table = wg.well_table()
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        root = Path(__file__).resolve().parent.parent / "data" / "textures"

        def tex(stem: str) -> np.ndarray:
            img = np.asarray(Image.open(root / f"{stem}.jpg").convert("RGB"), np.float32) / 255
            return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)

        cloud = tex("2k_earth_clouds")
        self.tex = {"Earth": m.array(tex("2k_earth_daymap") * (1 - 0.9 * cloud) + 0.9 * cloud),
                    "Jupiter": m.array(tex("2k_jupiter"))}
        self.sheet_kernel = m.fast.metal_kernel(
            name="well_sheet", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_SHEET_SOURCE)
        self.star_kernel = m.fast.metal_kernel(
            name="well_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        rng = np.random.default_rng(7)
        d = rng.normal(size=(14000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.03 + 0.55 * rng.random(14000) ** 9
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((14000, 1)) * [0.2, 0.0, -0.3]
        self._make_sparks(rng, int(actor.spark_count))

    def _make_sparks(self, rng: Any, count: int) -> None:
        """Dust that circles every well, spread evenly in log distance."""
        per = count // len(self.table)
        rows = []
        for i, (_x, _y, rc, depth, _reach, r, _hole) in enumerate(self.table):
            q = r * 1.04 * np.exp(rng.uniform(0.0, math.log(9.0), per))
            speed = 0.55 * math.sqrt(depth) * r ** -0.35 * (q / r) ** -1.5
            rows.append(np.stack([np.full(per, i), q, rng.uniform(0, 2 * math.pi, per),
                                  speed, 0.15 + rng.pareto(2.2, per).clip(0, 9.0)], 1))
        self.sparks = np.concatenate(rows)

    # -- camera -----------------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, wg.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        dist = self.rig.evaluate_spherical(t)[0]
        # Far things sink into the dark, so the next body is always a surprise.
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "reach": 42.0 + 1.9 * dist,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": dist}

    def placed(self, cam) -> list[dict[str, Any]]:
        out = []
        for i, name in enumerate(wg.NAMES):
            x, y, z = (float(v) for v in self.project(cam, self.centres[i]))
            r = float(self.table[i, 5])
            out.append({"name": name, "i": i, "p": self.centres[i], "x": x, "y": y, "z": z,
                        "r": r, "kind": wg.BODIES[name].kind,
                        "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 0.01)) if z > r
                        else 0.0})
        return out

    # -- layers -----------------------------------------------------------
    def _kernel(self, kernel, params, channels: int):
        m = self.m
        return kernel(
            inputs=[m.array(np.asarray(params, dtype=np.float32))],
            grid=(self.w * self.h, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.w * self.h * channels,)],
            output_dtypes=[m.float32])[0].reshape(self.h, self.w, channels)

    def sheet(self, cam, bodies):
        """((near light, near clearness), (far light, far clearness))."""
        rows, lamps = [], []
        for b in bodies:
            row = self.table[b["i"]]
            rows += [*row, b["x"], b["y"], max(b["r_px"], 1e-3),
                     b["z"] if b["z"] > b["r"] else -1.0, 0.5 * DISC_OUT_RG * 1.25]
            rgb, level = LIGHT[b["name"]]
            lamps += [*rgb, level]
        out = self._kernel(self.sheet_kernel, [
            self.w, self.h, cam["cx"], cam["cy"], cam["f"], *cam["pos"],
            *cam["axes"].reshape(-1), cam["reach"], len(bodies), *rows, *lamps], 8)
        return (out[..., :3], out[..., 3:4]), (out[..., 4:7], out[..., 7:8])

    def star(self, b, cam, t: float):
        lo, md, hi, cell, contrast, glow = STAR[b["name"]]
        r_px = max(b["r_px"], 2.2 * self.sc)
        # A star that fills the view keeps its glow close, or it floods the frame.
        glow *= min(1.0, (0.24 * self.w / r_px) ** 1.6)
        out = self._kernel(self.star_kernel, [
            self.w, self.h, b["x"], b["y"], r_px, t, *cam["axes"].reshape(-1),
            *lo, *md, *hi, cell, contrast, glow], 4)
        light = out[..., :3]
        if b["kind"] == "white_dwarf":
            m = self.m
            dx, dy = (self.px - b["x"]) / r_px, (self.py - b["y"]) / r_px
            cross = m.exp(-m.abs(dx) / 3.2) * m.exp(-0.5 * (dy / 0.05) ** 2) \
                + m.exp(-m.abs(dy) / 2.2) * m.exp(-0.5 * (dx / 0.05) ** 2)
            halo = 0.30 / (1.0 + (dx * dx + dy * dy) / 2.2) ** 1.7
            light = light + (0.35 * cross + halo)[..., None] * m.array([0.50, 0.72, 1.0])
        return light, out[..., 3:]

    def hole(self, b, cam, t: float):
        """(light, coverage) of one ray-traced hole, drawn in its own window."""
        m = self.m
        rg = 0.5 * b["r"]
        rg_px = cam["f"] * rg / b["z"]
        half = 1.9 * DISC_OUT_RG * rg_px + 8.0
        x0, x1 = max(0, int(b["x"] - half)), min(self.w, int(b["x"] + half) + 1)
        y0, y1 = max(0, int(b["y"] - half)), min(self.h, int(b["y"] + half) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4 or rg_px < 0.05:
            return None
        w, h = x1 - x0, y1 - y0
        away = cam["pos"] - b["p"]
        dist = float(np.linalg.norm(away))
        a = self.actor
        cfg = KerrCameraConfig(
            width=w, height=h, a_star=float(a.spin_a_star), r_obs_rg=b["z"] / rg,
            inclination_deg=90.0 - math.degrees(math.asin(away[2] / dist)),
            azimuth_deg=math.degrees(math.atan2(away[1], away[0])),
            fov_x_deg=math.degrees(2.0 * math.atan(0.5 * w / cam["f"])),
            shift_px=(b["x"] - 0.5 * (x0 + x1), b["y"] - 0.5 * (y0 + y1)),
            sim_time=300.0 + float(a.disk_m_per_sec) * t, disk_style="plasma",
            r_disk_out_rg=DISC_OUT_RG, disk_exposure=float(a.disk_exposure),
            star_exposure=0.0, bg_rgb_linear=(0.0, 0.0, 0.0))
        hdr, captured = self.rt.render_frame_raw(cfg)
        hdr = m.minimum(hdr, 14.0)
        solid = m.maximum(m.clip(hdr.max(axis=-1) * 2.2, 0.0, 0.96),
                          captured.astype(m.float32))[..., None]
        pad = [(y0, self.h - y1), (x0, self.w - x1), (0, 0)]
        return m.pad(hdr, pad), m.pad(solid, pad)

    def sparkle(self, cam, bodies, t: float, layer_z: float | None = None):
        m = self.m
        i = self.sparks[:, 0].astype(int)
        q, a0, speed, level = self.sparks[:, 1:].T
        a = a0 + speed * t
        x = self.table[i, 0] + q * np.cos(a)
        y = self.table[i, 1] + q * np.sin(a)
        z = wg.sheet_height(x, y) + 0.012 * q
        sx, sy, depth = self.project(cam, np.stack([x, y, z], 1))
        size_px = cam["f"] * self.table[i, 5] / np.maximum(depth, 1e-3)
        ok = (depth > 0.2) & (sx > -4) & (sx < self.w + 4) & (sy > -4) & (sy < self.h + 4)
        for b in bodies:
            reach = b["r_px"] * (1.0 if b["kind"] != "black_hole" else 2.6)
            ok &= ~((depth > b["z"]) & (np.hypot(sx - b["x"], sy - b["y"]) < reach))
        # Quiet around bodies that are small on screen, so they stay clean.
        lit = level * np.clip(size_px / (60.0 * self.sc), 0.0, 1.0) ** 0.8
        lit = lit * np.exp(-(q / self.table[i, 5] - 1.0) / 3.5)
        lit = lit * np.exp(-(np.maximum(-z - 9.0, 0.0) / 9.0) ** 2) \
            * np.exp(-(depth / cam["reach"]) ** 4)
        ok &= lit > 0.004
        rgb = np.array([LIGHT[n][0] for n in wg.NAMES])[i[ok]] * 0.75 + 0.25
        return self.splat(m.array(sx[ok].astype(np.float32)), m.array(sy[ok].astype(np.float32)),
                          m.array((0.42 * lit[ok][:, None] * rgb).astype(np.float32)),
                          0.85 * self.sc)

    def backdrop(self, cam):
        m = self.m
        q = self.far @ cam["axes"].T
        fz = np.maximum(-q[:, 2], 1e-3)
        level = np.where(-q[:, 2] > 0.05, self.far_level, 0.0)
        x, y = cam["cx"] + cam["f"] * q[:, 0] / fz, cam["cy"] - cam["f"] * q[:, 1] / fz
        return self.splat(m.array(x.astype(np.float32)), m.array(y.astype(np.float32)),
                          m.array((level[:, None] * self.far_rgb).astype(np.float32)),
                          0.8 * self.sc) + m.array([0.0010, 0.0016, 0.0032])

    # -- frame ------------------------------------------------------------
    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam = self.camera(t, jitter)
        bodies = self.placed(cam)
        (near, near_clear), (far, far_clear) = self.sheet(cam, bodies)
        img = self.backdrop(cam) * far_clear + far
        for b in sorted(bodies, key=lambda b: -b["z"]):
            if b["z"] <= 1.05 * b["r"]:
                continue
            if b["kind"] == "black_hole":
                drawn = self.hole(b, cam, t)
                if drawn is None:
                    continue
                light, cover = drawn
            elif b["r_px"] < 0.3 or abs(b["x"] - self.w / 2) > self.w / 2 + 6 * b["r_px"] + 40 \
                    or abs(b["y"] - self.h / 2) > self.h / 2 + 6 * b["r_px"] + 40:
                continue
            elif b["kind"] == "planet":
                # Lit from the upper left, so the side facing us is clear.
                key = b["p"] + 50.0 * (0.42 * cam["axes"][2] - 0.75 * cam["axes"][0]
                                       + 0.50 * cam["axes"][1])
                light, cover = self.planet(b, cam, key, 0.22 * t + 2.2)
                rr = m.sqrt((self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2) / b["r_px"]
                air = m.exp(-m.maximum(rr - 1.0, 0.0) / 0.05)[..., None] * (1.0 - cover)
                light = light + 0.30 * air * m.array(LIGHT[b["name"]][0])
            else:
                light, cover = self.star(b, cam, t)
            seen = math.exp(-(b["z"] / cam["reach"]) ** 4)
            img = img * (1.0 - seen * cover) + seen * light
        return img * near_clear + near + self.sparkle(cam, bodies, t)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            total = total + m.minimum(self.light(
                at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)), 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        return {b["name"]: {
            "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
            "r_px": round(b["r_px"], 4),
            "in_frame": bool(b["z"] > b["r"] and 0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h),
            "label_alpha": 0.0} for b in self.placed(self.camera(t)) if b["z"] > b["r"]}


def render_well_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path,
                     rt: KerrRaytracerMLX, *, width: int, height: int, fps: int,
                     force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    wr = WellGridRenderer(spec, actor, width, height, rt)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(wr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": wr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "well_grid", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
