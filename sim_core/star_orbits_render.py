"""Draws a star_orbits film: measured stars, their trails and Sagittarius A*.

Stars are glows drawn on the GPU, S2 gets a real surface up close, and the
black hole is ray traced at its true size. Everything is added in linear light.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import star_orbits as so
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.well_grid_render import _STAR_SOURCE, WellGridRenderer

STAR_RGB = {"e": (0.42, 0.62, 1.0), "l": (1.0, 0.50, 0.16), "?": (0.86, 0.88, 1.0)}
# Trail tints. Young stars run from deep blue to teal and violet so crossing
# loops can be told apart; old stars stay amber.
YOUNG = ((0.10, 0.30, 1.0), (0.08, 0.62, 1.0), (0.34, 0.24, 1.0), (0.10, 0.85, 0.85),
         (0.62, 0.30, 1.0), (0.20, 0.45, 1.0))
OLD = ((1.0, 0.36, 0.08), (1.0, 0.22, 0.12))
GOLD, WHITE_HOT = (1.0, 0.60, 0.17), (1.0, 0.90, 0.72)
# S2's surface: low, middle, high colour, cell scale, contrast, glow.
S2_SURFACE = ((0.10, 0.30, 1.0), (0.36, 0.60, 1.0), (0.92, 0.97, 1.0), 1.7, 0.42, 1.5)
S2_RADIUS_AU = 7.0  # drawn, a few hundred times life size
LAP_POINTS = 900
SPECK_BOX_AU = 1100.0
LINE_SIGMA = np.array([0.8, 1.15, 1.65, 2.4, 3.4, 4.9, 7.0, 10.0])
SPECK_SMEAR = 3.0  # speck streaks last this many shutters

_GLOW_SOURCE = r"""
// p: W, H, n, scale; then n rows of x, y, core px, level, r, g, b, spike
uint i = thread_position_in_grid.x;
int W = int(p[0]); int n = int(p[2]); float s = p[3];
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float3 o = float3(0.0f);
for (int k = 0; k < n; ++k) {
    const device float* q = p + 4 + k * 8;
    float2 d = px - float2(q[0], q[1]);
    float c = q[2], r2 = dot(d, d) / (c * c);
    if (r2 > 1600.0f) continue;
    float3 tint = float3(q[4], q[5], q[6]);
    float core = exp(-0.5f * r2 * 1.6f);
    float edge = 1.0f - smoothstep(12.0f, 40.0f, sqrt(r2));
    float halo = 0.26f / pow(1.0f + r2 / 2.6f, 1.25f) * edge;
    float2 a = abs(d) / c;
    float thin = 0.30f;
    float ray = exp(-a.x / 5.5f) * exp(-0.5f * a.y * a.y / (thin * thin))
              + exp(-a.y / 4.0f) * exp(-0.5f * a.x * a.x / (thin * thin));
    o += q[3] * (core * mix(tint, float3(1.0f), 0.72f) * 2.6f + halo * tint
                 + q[7] * ray * mix(tint, float3(1.0f), 0.35f));
}
out[i * 3u] = o.x; out[i * 3u + 1u] = o.y; out[i * 3u + 2u] = o.z;
"""


class StarOrbitRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.clock = so.film_clock(actor, self.duration)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        self.star_kernel = m.fast.metal_kernel(
            name="orbit_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        self.glow_kernel = m.fast.metal_kernel(
            name="orbit_glow", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_GLOW_SOURCE)
        kinds = [so.ORBITS[n][7] for n in so.NAMES]
        young = iter(range(10_000))
        old = iter(range(10_000))
        self.trail_rgb = [OLD[next(old) % 2] if k == "l" else YOUNG[next(young) % 6]
                          for k in kinds]
        self.trail_rgb[so.HERO] = GOLD
        self.star_rgb = np.array([STAR_RGB[k] for k in kinds])
        # Brighter stars are drawn a little larger.
        mag = np.array([so.ORBITS[n][8] for n in so.NAMES])
        self.star_px = 6.4 * 10.0 ** (-0.045 * (mag - 14.0))
        rng = np.random.default_rng(7)
        d = rng.normal(size=(7000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.02 + 0.34 * rng.random(7000) ** 9
        self.far_rgb = np.array([1.0, 0.86, 0.72]) + rng.random((7000, 1)) * [-0.25, 0.0, 0.28]
        # Specks at rest that stream past on the ride. Decorative.
        self.specks = rng.random((int(actor.speck_count), 3))
        self.speck_level = 0.25 + rng.pareto(2.4, int(actor.speck_count)).clip(0.0, 5.0)

    # -- camera and time --------------------------------------------------
    def year(self, t: float) -> float:
        return float(np.interp(t, *self.clock))

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(
            t, so.camera_lookup(self.year(t)))
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    # -- layers -----------------------------------------------------------
    def glows(self, rows):
        m = self.m
        if not rows:
            return m.zeros((self.h, self.w, 3))
        p = np.concatenate([[self.w, self.h, len(rows), self.sc], np.ravel(rows)])
        return self._kernel(self.glow_kernel, p, 3)

    def trails(self, t: float, cam, ecc, hero_body):
        """Each star's own path behind it, from its orbit and nothing else."""
        a = self.actor
        xs, ys, cols = [], [], []
        others = so.curve(a.others_keys, t)
        for i, name in enumerate(so.NAMES):
            hero = i == so.HERO
            share = so.curve(a.hero_trail_keys if hero else a.trail_keys, t)
            level = so.curve(a.hero_keys, t) if hero else others
            if share <= 1e-3 or level <= 1e-3:
                continue
            # Even steps in eccentric anomaly put points where the path bends.
            n = max(24, int(LAP_POINTS * share))
            back = np.linspace(0.0, 1.0, n)
            e = ecc[i] - back * share * 2.0 * math.pi
            x, y, z = self.project(cam, so.place(e, i))
            near = np.clip(cam["dist"] / np.maximum(z, 1e-3), 0.35, 1.25)
            fade = (1.0 - back) ** 1.5
            floor = 0.34 * min(1.0, max(0.0, (share - 0.55) / 0.35))
            # A full loop never closes on its star, so the head stays clear.
            glow = level * near * (floor * np.minimum(1.0, 9.0 * (1.0 - back))
                                   + (1.0 - floor) * fade)
            if hero:
                # A comet tail: as wide as the star, thinning over a few tens of AU.
                run = np.linalg.norm(so.place(e, i) - so.place(ecc[i], i), axis=1)
                world = 0.34 * S2_RADIUS_AU * np.exp(-run / 26.0)
                width = np.maximum(cam["f"] * world / np.maximum(z, 0.3),
                                   1.9 * self.sc * (1.0 - 0.35 * back))
            else:
                width = np.full(n, 1.25 * self.sc) * np.sqrt(near)
            bodies = [hero_body] if hero_body is not None else []
            self._line(x, y, z, width, glow, self.trail_rgb[i], bodies, name, xs, ys, cols)
            if hero:
                r = so.EL["a"][i] * (1.0 - so.EL["e"][i] * np.cos(e))
                fast = (so.speed_kms(r, i) / 7752.0) ** 2
                self._line(x, y, z, 0.45 * width, glow * fast * 1.3, WHITE_HOT, bodies, name,
                           xs, ys, cols)
        m = self.m
        lines = m.zeros((self.h, self.w, 3))
        for s0 in sorted({k for k, _ in xs}):
            x, y, c = (np.concatenate([v for k, v in lst if k == s0]) for lst in (xs, ys, cols))
            k = 4 if s0 > 4.0 else 2 if s0 > 2.0 else 1
            w, h = -(-self.w // k), -(-self.h // k)
            part = self.splat(m.array((x / k).astype(np.float32)),
                              m.array((y / k).astype(np.float32)),
                              m.array(c.astype(np.float32)), s0 / k, w, h)
            if k > 1:
                part = _resize_linear(part, h * k, w * k)[: self.h, : self.w]
            lines = lines + part
        return lines

    def _line(self, x, y, z, width, level, rgb, bodies, own, xs, ys, cols) -> None:
        """As the parent draws it, but widths blend, so a tail tapers smoothly."""
        ok = (z[:-1] > 0.3) & (z[1:] > 0.3)
        big = 2.0 * max(self.w, self.h)
        ok &= (np.abs(x[:-1] - self.w / 2) < big) & (np.abs(y[:-1] - self.h / 2) < big)
        i = np.flatnonzero(ok)
        if not len(i):
            return
        seg = np.hypot(x[i + 1] - x[i], y[i + 1] - y[i])
        n = np.clip(np.ceil(seg / 0.75).astype(int), 1, 4000)
        k = np.repeat(np.arange(len(i)), n)
        f = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
        px, py, pz, pw, pl = (a[i][k] + f * (a[i + 1] - a[i])[k]
                              for a in (x, y, z, width, level))
        keep = (px > -40) & (px < self.w + 40) & (py > -40) & (py < self.h + 40)
        for b in bodies:
            far = np.hypot(px - b["x"], py - b["y"])
            keep &= far > (0.92 * b["r_px"] if b["name"] == own else
                           np.where(pz > b["z"], b["r_px"], 0.0))
        px, py, pw, pl = px[keep], py[keep], pw[keep], pl[keep]
        if not len(px):
            return
        space = np.minimum(seg / n, 0.75)[k][keep]
        floor = 0.72 * self.sc
        thin = np.clip(pw / floor, 0.55, 1.0)
        at = np.interp(np.log(np.clip(pw, LINE_SIGMA[0], LINE_SIGMA[-1])),
                       np.log(LINE_SIGMA), np.arange(len(LINE_SIGMA)))
        rgb = np.asarray(rgb)[None, :]
        for j, s0 in enumerate(LINE_SIGMA):
            share = np.clip(1.0 - np.abs(at - j), 0.0, 1.0)
            sel = share > 1e-3
            if sel.any():
                amp = (pl * thin * space * share)[sel] / (2.507 * s0) * 1.15
                xs.append((s0, px[sel]))
                ys.append((s0, py[sel]))
                cols.append((s0, amp[:, None] * rgb))

    def stream(self, t: float, shutter: float):
        """Resting specks, smeared by the ride's own motion."""
        level = so.curve(self.actor.speck_keys, t)
        if level <= 1e-3 or not len(self.specks):
            return 0.0
        m = self.m
        half = 0.5 * SPECK_SMEAR * shutter
        c0, c1 = self.camera(max(t - half, 0.0)), self.camera(min(t + half, self.duration))
        box = SPECK_BOX_AU
        p = (self.specks - c0["pos"] / box + 0.5) % 1.0 - 0.5
        p = p * box + c0["pos"]
        x0, y0, z0 = self.project(c0, p)
        x1, y1, z1 = self.project(c1, p)
        gap = np.max(np.abs(p - c0["pos"]), axis=1) / (0.5 * box)
        ok = (z0 > 0.05 * box) & (z1 > 0.05 * box) & (np.abs(x0 - self.w / 2) < self.w)
        seg = np.hypot(x1 - x0, y1 - y0)
        ok &= seg < 0.8 * self.w
        lit = self.speck_level * np.clip(1.0 - gap, 0.0, 1.0) * np.clip(
            c0["dist"] / np.maximum(z0, 1e-3), 0.0, 1.6)
        i = np.flatnonzero(ok & (lit > 0.01))
        n = np.clip(np.ceil(seg[i] / (0.9 * self.sc)).astype(int), 1, 900)
        k = np.repeat(i, n)
        u = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
        x, y = x0[k] + u * (x1 - x0)[k], y0[k] + u * (y1 - y0)[k]
        amp = 1.1 * level * lit[k] / np.repeat(n, n) ** 0.62
        return self.splat(m.array(x.astype(np.float32)), m.array(y.astype(np.float32)),
                          m.array((amp[:, None] * [0.62, 0.78, 1.0]).astype(np.float32)),
                          0.85 * self.sc)

    def hero_surface(self, b, cam, t: float):
        lo, md, hi, cell, contrast, glow = S2_SURFACE
        out = self._kernel(self.star_kernel, [
            self.w, self.h, b["x"], b["y"], b["r_px"], t, *cam["axes"].reshape(-1),
            *lo, *md, *hi, cell, contrast, glow], 4)
        return out[..., :3], out[..., 3:]

    # -- frame ------------------------------------------------------------
    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        a = self.actor
        cam = self.camera(t, jitter)
        ecc = so.anomaly_at(self.year(t))
        pos = so.place(ecc)
        x, y, z = self.project(cam, pos)
        h = so.HERO
        hero = None
        if z[h] > 1.2 * S2_RADIUS_AU:
            hero = {"name": "S2", "x": float(x[h]), "y": float(y[h]), "z": float(z[h]),
                    "r_px": float(cam["f"] * S2_RADIUS_AU / z[h])}
        img = self.backdrop(cam)
        lines = self.trails(t, cam, ecc, hero if hero and hero["r_px"] > 3 else None)
        hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
        img = img * (1.0 - hide) + lines
        others, own = so.curve(a.star_keys, t), so.curve(a.hero_keys, t)
        rows = []
        for i in range(len(so.NAMES)):
            if z[i] < 0.3 or not (-300 < x[i] < self.w + 300 and -300 < y[i] < self.h + 300):
                continue
            size = float(np.clip((cam["dist"] / z[i]) ** 0.5, 0.45, 1.7)) * self.star_px[i]
            level = own if i == h else others
            rgb = self.star_rgb[i]
            if i == h:
                # The glow hands over to the surface as S2 grows.
                grown = min(1.0, max(0.0, hero["r_px"] / self.sc - 5.0) / 9.0) if hero else 0.0
                level *= 1.0 - 0.45 * grown
                size *= 1.15
                if hero:
                    size = max(size, 0.55 * hero["r_px"] / self.sc)
            if level > 1e-3:
                rows.append((x[i], y[i], size * self.sc, level, *rgb, 0.16))
        hole_on = so.curve(a.hole_keys, t)
        cx, cy, cz = (float(v) for v in self.project(cam, np.zeros(3)))
        shadow_px = cam["f"] * math.sqrt(27.0) * so.RG_AU / max(cz, 1e-3)
        if hole_on > 1e-3 and cz > 0.3:
            # Once too small to see, a small warm glow keeps its place.
            tiny = 1.0 - min(1.0, shadow_px / (5.0 * self.sc))
            if tiny > 0.0:
                rows.append((cx, cy, 4.2 * self.sc, 1.5 * hole_on * tiny, 1.0, 0.46, 0.14, 0.0))
        img = img + self.glows(rows)
        if hero is not None and hero["r_px"] > 5.0 * self.sc \
                and abs(hero["x"] - self.w / 2) < self.w / 2 + 4 * hero["r_px"] \
                and abs(hero["y"] - self.h / 2) < self.h / 2 + 4 * hero["r_px"]:
            light, cover = self.hero_surface(hero, cam, t)
            k = min(1.0, (hero["r_px"] / self.sc - 5.0) / 9.0) * min(own, 1.0)
            img = img * (1.0 - k * cover) + k * light
        if hole_on > 1e-3 and cz > 0.3 and shadow_px > 0.5 * self.sc:
            drawn = self.hole({"r": 2.0 * so.RG_AU, "x": cx, "y": cy, "z": cz,
                               "p": np.zeros(3)}, cam, t)
            if drawn is not None:
                light, cover = drawn
                img = img * (1.0 - hole_on * cover) + hole_on * light
        return img

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            total = total + m.minimum(self.light(
                at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)), 12.0)
            m.eval(total)
        hdr = total / float(count) + self.stream(t, shutter_sec)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam = self.camera(t)
        pts = {n: p for n, p in zip(so.NAMES, so.positions(self.year(t)))}
        pts["Centre"] = np.zeros(3)
        out = {}
        for i, (name, p) in enumerate(pts.items()):
            x, y, z = (float(v) for v in self.project(cam, p))
            if z <= 0.3:
                continue
            r = math.sqrt(27.0) * so.RG_AU if name == "Centre" else S2_RADIUS_AU
            size = cam["f"] * r / z
            if name != "Centre":
                size = max(size if name == "S2" else 0.0, self.star_px[i] * self.sc)
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                         "r_px": round(size, 4),
                         "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                         "label_alpha": 0.0}
        return out


def render_orbits_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path,
                       rt: KerrRaytracerMLX, *, width: int, height: int, fps: int,
                       force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    sr = StarOrbitRenderer(spec, actor, width, height, rt)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(sr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": sr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "star_orbits", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
