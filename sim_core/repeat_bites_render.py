"""Draws a repeat_bites film: a star that is bitten, survives and comes back.

The star's surface, the ray-traced hole and the soft gas light come from the
torn_star renderer. New here: gas that leaves a star which stays whole, a disc
that is there from the start and flashes after each bite, and a cool blue disc
so the star's orange gas stands out against it.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import repeat_bites as rb
from sim_core import torn_star as ts
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    require_mlx,
)
from sim_core.star_orbits import curve
from sim_core.torn_star_render import TornStarRenderer, _smooth
from sim_core.well_grid_render import _STAR_SOURCE

HEAT_AT = np.array([0.0, 0.25, 0.45, 0.62, 0.80, 1.0])
GAS_RGB = np.array([(0.50, 0.05, 0.01), (1.0, 0.18, 0.015), (1.0, 0.36, 0.05),
                    (1.0, 0.60, 0.20), (1.0, 0.86, 0.66), (0.72, 0.84, 1.0)])


class RepeatBitesRenderer(TornStarRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.base = actor
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.clock = rb.film_clock(actor, self.duration)
        self.bites = rb.bite_times(actor, self.duration)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        self.star_kernel = m.fast.metal_kernel(
            name="bitten_surface", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        self._setup_gas(int(actor.particle_count))
        dust = np.random.default_rng(23)
        self.speck_at = dust.random((2600, 3))
        self.speck_level = 0.20 + dust.pareto(2.4, 2600).clip(0.0, 4.0) * 0.35
        rng = np.random.default_rng(11)
        d = np.concatenate([rng.normal(size=(30000, 3)),
                            rng.normal(size=(14000, 3)) * [1.0, 1.0, 0.16]])
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = np.concatenate([0.004 + 0.60 * rng.random(30000) ** 22,
                                         0.012 + 0.10 * rng.random(14000) ** 8])
        self.far_rgb = np.array([0.82, 0.88, 1.0]) + rng.random((44000, 1)) * [0.2, 0.0, -0.3]

    def _setup_gas(self, count: int) -> None:
        g = self.g = rb.gas(count, int(self.base.bites))
        n = len(g["e"])
        rng = np.random.default_rng(5)
        t_axis, tau_axis = self.clock
        self.left_sec = np.interp(g["left"], tau_axis, t_axis, right=1e9)
        self.grain = (0.35 + rng.pareto(2.6, n).clip(0.0, 9.0)) \
            * (0.25 + 1.6 * rng.random(rb.STRANDS)[g["strand"]] ** 2)
        # Clumps along each strand, so its motion can be followed.
        phase = 6.3 * rng.random((3, rb.STRANDS))[:, g["strand"]]
        clump = sum(np.sin(g["late"] * v + p) for v, p in zip((0.9, 2.1, 4.7), phase))
        self.grain = self.grain * np.exp(0.42 * clump)
        self.heat0 = 0.47 + 0.09 * rng.standard_normal(rb.STRANDS)[g["strand"]] \
            + 0.05 * rng.standard_normal(n)
        idx = self.hit_idx = np.flatnonzero(g["bound"] & (g["hit"] < tau_axis[-1]))
        self.hit_sec = np.interp(g["hit"][idx], tau_axis, t_axis)
        at = np.empty((len(idx), 3))
        # Each particle's own place at its own moment of return.
        e, a = g["e"][idx], g["a"][idx]
        mean = g["n"][idx] * (g["hit"][idx] - g["t_peri"][idx]) - 2.0 * math.pi
        ecc = ts.kepler(mean, e)
        xo, yo = a * (np.cos(ecc) - e), a * np.sqrt(1.0 - e * e) * np.sin(ecc)
        f = np.arctan2(yo, xo)
        ang = g["turn"][idx] * (f + 2.0 * math.pi + e * np.sin(f) - g["g0"][idx])
        c, s = np.cos(ang), np.sin(ang)
        at = (xo * c - yo * s)[:, None] * g["p"][idx] + (xo * s + yo * c)[:, None] * g["q"][idx]
        # The disc flashes when each bite's gas really arrives.
        own = g["bite"][idx]
        self.arrive = [float(np.quantile(self.hit_sec[own == k], 0.03))
                       for k in range(int(self.base.bites)) if (own == k).any()]
        self.hit_r = np.maximum(np.hypot(at[:, 0], at[:, 1]), 3.0)
        self.hit_phi, self.hit_z = np.arctan2(at[:, 1], at[:, 0]), at[:, 2]
        lo, hi = rb.DISC_RG
        self.disc_r = lo * (hi / lo) ** (rng.random(len(idx)) ** 1.1)
        self.disc_z = rng.normal(0.0, 0.015, len(idx)) * self.disc_r

    def tau(self, t: float) -> float:
        return float(np.interp(t, *self.clock))

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, rb.camera_lookup(self.tau(t)))
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    # -- gas ----------------------------------------------------------------
    def gas_state(self, t: float):
        g, tau = self.g, self.tau(t)
        n = len(g["e"])
        pos, heat = np.full((n, 3), 1e7), np.zeros(n)
        level = np.zeros(n)
        free = np.flatnonzero((g["left"] <= tau) & ~((g["hit"] <= tau) & g["bound"]))
        if len(free):
            pos[free], _ = ts.orbit_positions(g, tau, free)
            r = np.sqrt((pos[free] ** 2).sum(1))
            age = tau - g["left"][free]
            hot = np.exp(-age / 28.0)
            heat[free] = self.heat0[free] + 0.24 * hot \
                - 0.13 * _smooth(np.log10(np.maximum(r, 30.0) / 30.0) / 1.2)
            level[free] = self.grain[free] * _smooth(age / 5.0) \
                * np.clip((600.0 / np.maximum(r, 1.0)), 0.0, 1.0)
        live = (t > self.hit_sec)
        if live.any():
            i = self.hit_idx[live]
            age = t - self.hit_sec[live]
            w = _smooth(age / rb.SETTLE_SEC)
            rf = self.disc_r[live]
            rad = np.exp(np.log(self.hit_r[live]) * (1.0 - w) + np.log(rf) * w)
            spin = float(self.base.disc_turn) * (rf / 8.0) ** -1.5
            run = np.where(age < rb.SETTLE_SEC, age * age / (2.0 * rb.SETTLE_SEC),
                           age - 0.5 * rb.SETTLE_SEC)
            phi = self.hit_phi[live] + spin * run + 1.7 * np.log(self.hit_r[live] / rad)
            pos[i, 0], pos[i, 1] = rad * np.cos(phi), rad * np.sin(phi)
            pos[i, 2] = self.hit_z[live] * (1.0 - w) + self.disc_z[live] * w
            flash = np.exp(-age / 0.45)
            heat[i] = 0.52 + 0.10 * w + 0.25 * flash
            # It joins the disc and fades into it before the next bite.
            level[i] = np.minimum(self.grain[i], 4.0) * (0.5 + 0.45 * flash) \
                * np.exp(-np.maximum(age - 1.2, 0.0) / 1.8)
        return pos, np.clip(heat, 0.0, 1.0), level

    def particles(self, t: float):
        pos, heat, level = self.gas_state(t)
        rgb = np.stack([np.interp(heat, HEAT_AT, GAS_RGB[:, k]) for k in range(3)], axis=1)
        rgb *= (level * (0.35 + 1.3 * heat * heat))[:, None]
        return pos, rgb.astype(np.float32)

    # -- the star, always whole ------------------------------------------------
    def surface(self, cam, t: float, tau: float):
        m = self.m
        c = rb.centre(tau)
        x, y, z = (float(v) for v in self.project(cam, c))
        if z <= rb.STAR_R * 1.05:
            return None
        r_px = cam["f"] * rb.STAR_R / math.sqrt(z * z - rb.STAR_R ** 2)
        light, cover = self.star({"name": "Sun", "kind": "star", "x": x, "y": y, "r_px": r_px},
                                 cam, t)
        light = light * (0.62 + 0.38 * cover)
        q = rb.stretch(tau)
        toward = cam["axes"] @ (-c / np.linalg.norm(c))
        ax = np.array([toward[0], -toward[1]])
        flat = float(np.hypot(*ax))
        if q > 0.004 and flat > 1e-3:
            ax = ax / flat
            # Seen end on, the long axis points at the camera and does not show.
            thin = 1.0 / math.sqrt(1.0 + q)
            long = math.sqrt((flat * (1.0 + q)) ** 2 + (1.0 - flat ** 2) * thin ** 2)
            dx, dy = self.px - x, self.py - y
            u = dx * float(ax[0]) + dy * float(ax[1])
            v = -dx * float(ax[1]) + dy * float(ax[0])
            u, v = u / long, v / thin
            light, cover = self.warp(light, x + u * float(ax[0]) - v * float(ax[1]),
                                     y + u * float(ax[1]) + v * float(ax[0])), \
                self.warp(cover, x + u * float(ax[0]) - v * float(ax[1]),
                          y + u * float(ax[1]) + v * float(ax[0]))
        return light, cover

    def warp(self, img, sx, sy):
        m = self.m
        sx, sy = m.clip(sx - 0.5, 0.0, self.w - 1.001), m.clip(sy - 0.5, 0.0, self.h - 1.001)
        ix, iy = m.floor(sx).astype(m.int32), m.floor(sy).astype(m.int32)
        fx, fy = (sx - ix)[..., None], (sy - iy)[..., None]
        flat, at = img.reshape(self.h * self.w, img.shape[2]), iy * self.w + ix
        top = m.take(flat, at, axis=0) * (1 - fx) + m.take(flat, at + 1, axis=0) * fx
        low = m.take(flat, at + self.w, axis=0) * (1 - fx) \
            + m.take(flat, at + self.w + 1, axis=0) * fx
        return top * (1 - fy) + low * fy

    # -- the disc ----------------------------------------------------------------
    def flare_level(self, t: float) -> float:
        """How much brighter the disc is: up fast as the gas arrives, down slowly."""
        out = 0.0
        for b in self.arrive:
            age = t - b + 0.3
            if age > 0.0:
                out += float(_smooth(age / 1.1)) * math.exp(-max(age - 1.1, 0.0) / 1.5)
        return out

    def disc(self, cam, t: float):
        cx, cy, cz = (float(v) for v in self.project(cam, np.zeros(3)))
        if cz <= 2.0:
            return None, cx, cy, cz
        gain = 1.0 + float(self.base.flare_gain) * self.flare_level(t)
        self.actor = self.base.model_copy(update={
            "disk_exposure": float(self.base.disk_exposure) * gain})
        drawn = self.hole({"r": 2.0, "x": cx, "y": cy, "z": cz, "p": np.zeros(3)}, cam, t)
        self.actor = self.base
        if drawn is not None:
            m = self.m
            light, cover = drawn
            lum = (light * m.array([0.35, 0.45, 0.20])).sum(axis=-1, keepdims=True)
            k = m.clip(lum / 2.2, 0.0, 1.0)
            cool = m.array([0.10, 0.24, 1.0]) * (1.0 - k) + m.array([0.62, 0.84, 1.0]) * k
            b = float(self.base.disc_blue)
            light = light * (1.0 - b) + 1.35 * lum * cool * b
            # The flash: a wide soft glow around the hole as the gas arrives.
            size = max(cam["f"] * 6.5 / cz, 1.0)
            d2 = ((self.px - cx) ** 2 + (self.py - cy) ** 2) / size ** 2
            hole = cam["f"] * math.sqrt(27.0) / cz
            clear = m.clip((m.sqrt(d2) * size - 0.95 * hole) / (0.25 * hole), 0.0, 1.0)
            halo = 0.13 * float(self.base.flare_gain) * min(self.flare_level(t), 1.2) \
                * m.exp(-0.9 * d2) * clear
            light = light + halo[..., None] * m.array([0.34, 0.56, 1.0])
            drawn = light, cover
        return drawn, cx, cy, cz

    # -- frame ----------------------------------------------------------------
    def light(self, t: float, jitter=(0.0, 0.0), state=None):
        cam, tau = self.camera(t, jitter), self.tau(t)
        img = self.backdrop(cam)
        drawn, cx, cy, cz = self.disc(cam, t)
        surf = self.surface(cam, t, tau)
        near = float(self.project(cam, rb.centre(tau))[2]) < cz

        def over(under, layer):
            return under if layer is None else under * (1.0 - layer[1]) + layer[0]

        for layer in ((drawn, surf) if near else (surf, drawn)):
            img = over(img, layer)
        if state is not None:
            shadow = cam["f"] * math.sqrt(27.0) / max(cz, 1.0)
            img = img + self.gas_light(cam, state[0], state[1], cz, (cx, cy), shadow, 1.0)
        return img

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.base.samples)
        t0, t1 = max(t - 0.5 * shutter_sec, 0.0), min(t + 0.5 * shutter_sec, self.duration)
        p0, c0 = self.particles(t0)
        p1, c1 = self.particles(t1)
        # Gas that appears during the shutter must not streak in from nowhere.
        fresh = p0[:, 0] > 9e6
        p0[fresh], out = p1[fresh], p1[:, 0] > 9e6
        c1[out] = 0.0
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            u = (i + 0.5) / count
            state = (p0 + u * (p1 - p0), c0 + np.float32(u) * (c1 - c0))
            total = total + m.minimum(self.light(
                t0 + u * (t1 - t0), (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5),
                state), 12.0)
            m.eval(total)
        hdr = total / float(count) + self.specks(t, shutter_sec)
        hdr = hdr + _bloom_mlx(hdr, float(self.base.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.base.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, tau, out = self.camera(t), self.tau(t), {}
        for name, p, r in (("Hole", np.zeros(3), math.sqrt(27.0)),
                           ("Star", rb.centre(tau), rb.STAR_R)):
            x, y, z = (float(v) for v in self.project(cam, p))
            if z > 1.0:
                out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                             "r_px": round(cam["f"] * r / z, 4),
                             "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                             "label_alpha": 0.0}
        return out


def render_bites_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path,
                      rt: KerrRaytracerMLX, *, width: int, height: int, fps: int,
                      force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = RepeatBitesRenderer(spec, actor, width, height, rt)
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
    return {"renderer": "repeat_bites", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
