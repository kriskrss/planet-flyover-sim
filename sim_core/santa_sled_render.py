"""Draws a santa_sled film: sled, reindeer, star snow, galaxy and snowman.

Builds on VoyageRenderer without changing it. Solid figures come from
santa_figures and share one depth picture, so nearer things hide farther ones.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import santa_figures as fig
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
)
from sim_core.santa_sled import (
    BUBBLE_UNITS,
    SUN_AT,
    TEAM,
    camera_lookup,
    frame_at,
    orbit_offset,
    planet_place,
    ramp,
    sled_point,
    smooth_keys,
    sun_radius,
)
from sim_core.sun_voyage import PLANETS, R0_UNITS, sun_position
from sim_core.sun_voyage_render import TRAIL_RGB, VoyageRenderer

SNOW_TILE = 360.0
SNOW_POINTS = 700_000
SPRAY_POINTS = 90_000
SPRAY_TILE = 60.0
GALLOP_HZ = 1.55


def melt_state(m: float) -> dict[str, float]:
    """How a snowman at 0 becomes the two real lobes at 1."""
    return {"shape": ramp(m, 0.12, 0.85), "low": 1.0,
            "dress": 1.0 - ramp(m, 0.0, 0.28), "solid": 1.0 - ramp(m, 0.30, 0.80),
            "glow": ramp(m, 0.22, 0.90),
            "grow": ramp(m, 0.12, 0.72)}


class SantaRenderer(VoyageRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        super().__init__(spec, actor, width, height)
        m = self.m
        self.where = camera_lookup(actor, self.duration)
        # Distance in sled lengths, so the spray keeps its pace as the sled grows.
        tt, ss = self.table
        size = np.array([smooth_keys(actor.scale_keys, x) for x in tt])
        self.run = np.concatenate([[0.0], np.cumsum(
            np.diff(ss) * 2.0 / (size[1:] + size[:-1]))])
        # Mirrored, so the arms trail behind the direction of spin.
        flip = m.array([1.0, -1.0, 1.0])
        for k in ("stars", "gas", "dust"):
            self.g[k] = self.g[k] * flip
        # A colder, snowier disc. The core stays warm.
        for k in ("stars_rgb", "gas_rgb"):
            c = self.g[k]
            white = c.max(axis=-1, keepdims=True) * m.array([0.80, 0.91, 1.0])
            cold = m.clip((c[:, 2:] - c[:, :1]) * 4.0, 0.0, 1.0)
            self.g[k] = c + (white - c) * 0.42 * cold

        def program(name, header, source):
            return m.fast.metal_kernel(name=name, input_names=["params"],
                                       output_names=["out"],
                                       header=_METAL_HEADER + header, source=source)
        self.figure_kernel = program("santa_figure", fig.SHAPES, fig.FIGURE_SOURCE)
        self.snowman_kernel = program("santa_snowman", fig.SNOWMAN_SHAPES, fig.SNOWMAN_SOURCE)
        self.snow_kernel = program("santa_snow", fig.SNOW_SHAPES, fig.SNOW_SOURCE)
        rng = np.random.default_rng(24)
        f32 = lambda a: m.array(np.asarray(a, dtype=np.float32))  # noqa: E731
        n = SNOW_POINTS
        side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        self.flake_q = f32(rng.random(n) * SNOW_TILE)
        self.flake_l = f32(side * 150.0 * rng.random(n) ** 2.6)
        self.flake_z = f32(np.abs(rng.normal(0.0, 1.0, n)) ** 2 * 0.10)
        self.flake_w = f32(0.25 + rng.pareto(1.9, n).clip(0.0, 14.0))
        self.flake_ph = f32(rng.random(n) * 6.283)
        n = SPRAY_POINTS
        side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        self.spray_q = f32(rng.random(n) * SPRAY_TILE)
        self.spray_y0 = f32(side * (0.62 + rng.normal(0.0, 0.07, n)))
        up = rng.gamma(2.2, 0.19, n)
        self.spray_vy = f32(side * (0.10 + 0.55 * rng.random(n)) * (0.5 + up))
        self.spray_vz = f32(up)
        self.spray_w = f32(0.3 + rng.pareto(2.0, n).clip(0.0, 9.0))
        self.spray_x0 = f32(1.7 - 3.4 * rng.random(n) ** 1.4)

        n = 7000
        d = rng.normal(size=(n, 3))
        self.magic_d = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.magic_r = rng.random(n) ** 0.6
        self.magic_w = 0.3 + rng.pareto(2.0, n).clip(0.0, 9.0)
        n = 200_000
        self.wake_u = f32(rng.random(n))
        self.wake_side = f32(np.where(rng.random(n) < 0.5, -1.0, 1.0))
        self.wake_g, self.wake_h = f32(rng.normal(size=n)), f32(rng.normal(size=n))
        self.wake_w = f32(0.25 + rng.pareto(1.9, n).clip(0.0, 12.0))

    # -- state --------------------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, self.where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    def scale(self, t: float) -> float:
        return smooth_keys(self.actor.scale_keys, t)

    def melt(self, t: float) -> dict[str, float]:
        return melt_state(smooth_keys(self.actor.melt_keys, t))

    def real(self, t: float) -> float:
        return smooth_keys(self.actor.real_keys, t)

    def _run(self, kernel, params, w: int, h: int):
        m = self.m
        out = kernel(inputs=[m.array(np.asarray(params, dtype=np.float32))],
                     grid=(w * h, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(w * h * 5,)], output_dtypes=[m.float32])[0]
        out = out.reshape(h, w, 5)
        return out[..., :3], out[..., 3:4], out[..., 4:5]

    # -- figures --------------------------------------------------------------
    def snowman(self, cam, t: float):
        st = self.melt(t)
        # He turns to keep his face toward us, looking a little toward the sled.
        eye = cam["pos"]
        size = float(self.actor.snowman_size)
        size += (1.0 - size) * st["grow"]
        hide = smooth_keys(self.actor.hide_keys, t)
        drop = 5.8 * size * hide
        yaw = math.atan2(eye[1], eye[0])
        sled = self.where("Sled", t)
        lead = math.atan2(sled[1], sled[0]) - yaw
        yaw += 0.42 * math.sin((lead + math.pi) % (2.0 * math.pi) - math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        lamp = turn @ (eye / np.linalg.norm(eye) * 0.55 + cam["axes"][1] * 0.75
                       - cam["axes"][0] * 0.62)
        return self._run(self.snowman_kernel, [
            self.w, self.h, cam["cx"], cam["cy"], cam["f"], st["shape"], st["low"],
            st["dress"], BUBBLE_UNITS / 100.0, t, st["solid"] * (hide < 0.999),
            st["glow"] * float(self.actor.bubble_glow),
            *(turn @ eye / 100.0 + [0.0, 0.0, drop]), *(turn @ cam["axes"][0]), *(turn @ cam["axes"][1]),
            *(turn @ cam["axes"][2]), *lamp,
            max(self.near_snow(cam), float(drop > 0.0)), drop, size], self.w, self.h)

    def figure(self, cam, kind: int, origin, axes, scale: float, lamp, phase, lead,
               bound, mid, cover=1.0):
        """One reindeer (0) or the sled (1): its window and what to draw there."""
        centre = origin + scale * (mid[0] * axes[0] + mid[1] * axes[2])
        x, y, z = (float(v) for v in self.project(cam, centre))
        if z < 0.05 * scale:
            return None
        r = cam["f"] * bound * scale / max(z - 0.6 * bound * scale, 0.35 * z) + 3.0
        x0, x1 = max(0, int(x - r)), min(self.w, int(x + r) + 1)
        y0, y1 = max(0, int(y - r)), min(self.h, int(y + r) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2 or r < 3.6:
            return None
        light, cover, depth = self._run(self.figure_kernel, [
            x1 - x0, y1 - y0, x0, y0, cam["cx"], cam["cy"], cam["f"], scale, kind, phase,
            lead, bound, mid[0], mid[1], *(axes @ (cam["pos"] - origin) / scale),
            *(axes @ cam["axes"][0]), *(axes @ cam["axes"][1]), *(axes @ cam["axes"][2]),
            *(axes @ (lamp - origin) / scale),
            *(axes @ (np.array([0.0, 0.0, 300.0]) - origin) / scale),
            float(self.actor.lamp), float(self.actor.sky_light), cover], x1 - x0, y1 - y0)
        return (slice(y0, y1), slice(x0, x1)), light, cover, depth

    def over(self, img, near, box, light, cover, depth):
        """Put a solid layer over the picture wherever it is nearest."""
        a = cover * (depth < near[box])
        img[box] = img[box] * (1.0 - a) + light * a
        near[box] = self.m.where(a > 0.5, depth, near[box])
        return img, near

    # -- snow -----------------------------------------------------------------
    def on_path(self, q, left, height):
        """World points from path distance, distance to the left and height."""
        m = self.m
        ang = math.pi - q / R0_UNITS
        r = R0_UNITS + left
        return m.stack([r * m.cos(ang), r * m.sin(ang), height], axis=1)

    def near_snow(self, cam) -> float:
        """How strongly the close snow shows: it gives way to the galaxy."""
        return 1.0 - ramp(math.log(cam["dist"]), math.log(55.0), math.log(260.0))

    def ground(self, cam, s: float, scale: float, lamp, level: float):
        gain = self.gain
        z0 = float(sun_position(s, gain)[2])
        slope = float(sun_position(s + 1.0, gain)[2] - sun_position(s - 1.0, gain)[2]) / 2
        light, cover, depth = self._run(self.snow_kernel, [
            self.w, self.h, cam["cx"], cam["cy"], cam["f"], s, scale,
            float(self.actor.snow_reach), R0_UNITS, z0, slope, float(self.actor.lamp),
            *cam["pos"], *cam["axes"].reshape(-1), *lamp, level,
            float(self.actor.snow_front)], self.w, self.h)
        return light, cover, depth

    def hidden(self, x, y, z, near):
        """1 where a point is in front of the solid picture, else 0."""
        m = self.m
        ix = m.clip(m.floor(x), 0, self.w - 1).astype(m.int32)
        iy = m.clip(m.floor(y), 0, self.h - 1).astype(m.int32)
        return (z < m.take(near.reshape(-1), iy * self.w + ix) + 0.02 * z).astype(m.float32)

    def flakes(self, cam, near, t: float, s: float, scale: float, level: float):
        m = self.m
        a = (self.flake_q - s + 0.3 * SNOW_TILE) % SNOW_TILE - 0.3 * SNOW_TILE
        q = a + s
        lane = m.exp(-((self.flake_l / (2.3 * scale)) ** 4))
        z0 = float(sun_position(s, self.gain)[2])
        slope = float(sun_position(s + 1.0, self.gain)[2]
                      - sun_position(s - 1.0, self.gain)[2]) / 2
        p = self.on_path(q, self.flake_l, z0 + slope * a + (
            self.flake_z + 0.02) * (1.0 - 0.8 * lane) + 0.05)
        x, y, z = self.project_gpu(cam, p)
        ends = m.clip((0.7 * SNOW_TILE - a) / 60.0, 0.0, 1.0) * m.clip(
            (a + 0.3 * SNOW_TILE) / 30.0, 0.0, 1.0)
        twinkle = 0.65 + 0.35 * m.sin(self.flake_ph + 2.6 * t * (1.0 + self.flake_w % 1.0))
        flux = m.minimum((26.0 / m.maximum(z, 0.5)) ** 2, 3.0) * (z > 0.6)
        w = self.flake_w * twinkle * flux * ends * level * 0.21 * self.sc ** 1.2
        w = w * self.hidden(x, y, z, near)
        return self.splat(x, y, w[:, None] * m.array([0.72, 0.86, 1.0]),
                          0.72 * max(self.sc, 0.6))

    def spray(self, cam, near, t: float, s: float, scale: float):
        """Snow thrown up by the runners, falling back behind the sled."""
        m = self.m
        tile = SPRAY_TILE
        run = float(np.interp(t, self.table[0], self.run))
        lag = (run - self.spray_q) % tile  # distance since it was thrown
        back = lag / 6.0
        h = self.spray_vz * back * 2.4 - 1.15 * back * back
        alive = (h > 0.0).astype(m.float32)
        # The rows close in at the end of its flight, so nothing pops.
        a = (self.spray_x0 - 0.80 * lag) * scale
        left = (self.spray_y0 + self.spray_vy * back * 2.1) * scale
        z0 = float(sun_position(s, self.gain)[2])
        slope = float(sun_position(s + 1.0, self.gain)[2]
                      - sun_position(s - 1.0, self.gain)[2]) / 2
        p = self.on_path(a + s, left, z0 + slope * a + (h + 0.05) * scale)
        x, y, z = self.project_gpu(cam, p)
        size = m.minimum((24.0 * scale / m.maximum(z, 0.5)) ** 2, 5.0) * (z > 0.6 * scale)
        w = self.spray_w * alive * m.exp(-back * 0.9) * size * 0.20 * self.sc ** 1.2
        w = w * self.hidden(x, y, z, near)
        warm = m.exp(-((a / scale + 0.6) ** 2 + (left / scale) ** 2) / 7.0)[:, None]
        rgb = m.array([0.74, 0.87, 1.0]) * (1.0 - warm) + m.array([1.7, 1.12, 0.62]) * warm
        return self.splat(x, y, w[:, None] * rgb, 0.85 * max(self.sc, 0.6))

    def wake(self, cam, near, s: float, scale: float):
        """Star snow left in two ploughed banks along the way travelled."""
        m = self.m
        wide = ramp(math.log(cam["dist"]), math.log(45.0), math.log(420.0))
        if wide <= 0.01:
            return 0.0
        n = self.wake_u.shape[0]
        length = min(120.0 + 1.5 * cam["dist"], s + float(self.actor.preroll))
        # Each grain keeps its place on the path until the tail passes it.
        tile = 2600.0
        lag = (s - self.wake_u * tile) % tile
        fade = m.clip(1.0 - lag / length, 0.0, 1.0) ** 1.3 * (lag > 1.7 * scale)
        size = min(scale, 9.0)
        spread = self.wake_side * size * (0.95 + 0.55 * m.abs(self.wake_g))
        z0 = sun_position(np.linspace(s - tile, s, 256), self.gain)[:, 2]
        k = m.clip((1.0 - lag / tile) * 255.0, 0.0, 254.999)
        i = m.floor(k).astype(m.int32)
        zs = m.array(z0.astype(np.float32))
        z = zs[i] + (k - i) * (zs[i + 1] - zs[i])
        p = self.on_path(s - lag, spread, z + m.abs(self.wake_h) * 0.35 * size)
        x, y, depth = self.project_gpu(cam, p)
        w = self.wake_w * fade * wide * m.minimum((1500.0 / m.maximum(depth, 1.0)) ** 2, 6.0)
        w = w * self.hidden(x, y, depth, near) * (2.0e5 / n) * 0.036 * self.sc ** 1.5
        return self.splat(x, y, w[:, None] * m.array([0.80, 0.92, 1.0]),
                          0.72 * max(self.sc, 0.6))

    # -- lines ------------------------------------------------------------------
    def magic(self, cam, lamp, real: float):
        """A puff of gold sparks while the real scene turns into the sled."""
        level = 4.0 * real * (1.0 - real)
        if level < 0.01:
            return 0.0
        out = self.magic_r * (3.0 + 17.0 * (1.0 - real))
        fwd = np.array([0.0, 1.0, 0.0]) * 5.0 * (1.0 - real)
        x, y, z = self.project(cam, lamp + fwd + self.magic_d * out[:, None])
        w = self.magic_w * level * np.minimum((16.0 / np.maximum(z, 0.5)) ** 2, 4.0) \
            * (z > 0.8) * 0.20 * self.sc ** 1.2
        f32 = lambda a: self.m.array(np.asarray(a, np.float32))  # noqa: E731
        return self.splat(f32(x), f32(y), f32(w[:, None] * [1.5, 1.05, 0.55]),
                          0.95 * max(self.sc, 0.6))

    def real_trails(self, s: float, scale: float, cam, bodies, real, xs, ys, cols):
        """The Sun's and planets' own trails, as in sun-around-milky-way."""
        lift = sled_point(s, scale, self.gain, SUN_AT) - sun_position(s, self.gain)
        level = ramp(real, 0.25, 0.95)
        for name in ("Sun", *PLANETS):
            own = name == "Sun"
            length = 230.0 if own else 26.0 + 3.0 * cam["dist"]
            q = np.linspace(s, s - length, 1400)
            p = lift + sun_position(q, self.gain)
            if not own:
                p = p + orbit_offset(name, q, self.gain)
            x, y, z = self.project(cam, p)
            back = (s - q) / length
            width = cam["f"] * (0.13 if own else 0.050) * (1.0 - 0.7 * back) \
                / np.maximum(z, 0.3)
            self._line(x, y, z, width, level * (0.85 if own else 0.46) * np.maximum(
                1.0 - back, 0.0) ** (1.1 if own else 1.7), TRAIL_RGB[name], bodies, name,
                xs, ys, cols)

    def lines(self, cam, t: float, s: float, scale: float, near, real: float, bodies):
        """Reins, and far out the ploughed track that shows the way travelled."""
        xs, ys, cols = [], [], []

        def seen(x, y, z):
            """0 where the snowman stands in front of a point of a line."""
            f32 = lambda a: self.m.array(np.asarray(a, np.float32))  # noqa: E731
            return np.array(self.hidden(f32(x), f32(y), f32(z), near))

        if real > 0.25:
            self.real_trails(s, scale, cam, bodies, real, xs, ys, cols)
        for y in (0.30, -0.30) if real < 0.4 else ():
            pts = [(1.12, y, 1.42)] + [(x - 0.1, y * 1.25, 1.45) for x in
                                       sorted({v[0] for v in TEAM.values()})]
            fine = []
            for a, b in zip(pts, pts[1:]):
                k = np.linspace(0.0, 1.0, 14)[:, None]
                seg = np.array(a) + k * (np.array(b) - np.array(a))
                seg[:, 2] -= 0.16 * np.sin(np.pi * k[:, 0])
                fine.append(seg)
            p = np.array([sled_point(s, scale, self.gain, q) for q in np.concatenate(fine)])
            x, yy, z = self.project(cam, p)
            self._line(x, yy, z, cam["f"] * 0.016 * scale / np.maximum(z, 0.3),
                       seen(x, yy, z) * (1.0 - ramp(real, 0.0, 0.4)) * (
                           0.55 - 0.40 * ramp(cam["dist"], 60.0, 400.0)),
                       (1.0, 0.62, 0.22), [], "", xs, ys, cols)
        wide = ramp(math.log(cam["dist"]), math.log(45.0), math.log(420.0))
        if wide > 0.01:
            length = min(120.0 + 1.5 * cam["dist"], s + float(self.actor.preroll))
            q = np.linspace(s - 1.8 * scale, s - length, 1500)
            back = (s - q) / length
            fwd_p = sun_position(q, self.gain)
            for side in (0.75, -0.75):
                r = (R0_UNITS + side * scale) / R0_UNITS
                x, y, z = self.project(cam, fwd_p * [r, r, 1.0])
                width = np.maximum(cam["f"] * 0.07 * scale / np.maximum(z, 0.3),
                                   0.9 * self.sc)
                self._line(x, y, z, width, 0.40 * wide * seen(x, y, z)
                           * np.maximum(1.0 - back, 0.0) ** 1.2,
                           (1.0, 0.76, 0.42), [], "", xs, ys, cols)
        out = self.m.zeros((self.h, self.w, 3))
        for s0 in sorted({a[0] for a in xs}):
            x, y, c = (np.concatenate([a[1] for a in v if a[0] == s0]) for v in (xs, ys, cols))
            k = 4 if s0 > 4.0 else 2 if s0 > 2.0 else 1
            w, h = -(-self.w // k), -(-self.h // k)
            f32 = lambda a: self.m.array(np.asarray(a, np.float32))  # noqa: E731
            part = self.splat(f32(x / k), f32(y / k), f32(c), s0 / k, w, h)
            if k > 1:
                part = _resize_linear(part, h * k, w * k)[: self.h, : self.w]
            out = out + part
        return out

    # -- galaxy -------------------------------------------------------------------
    def galaxy(self, cam, man):
        """Gas and dust, with whatever stands behind the snowman hidden."""
        keep = self.g["gas_rgb"]
        x, y, z = self.project_gpu(cam, self.g["gas"])
        self.g["gas_rgb"] = keep * self.behind(x, y, z, man)[:, None]
        try:
            gas, tau = self.smooth_layers(cam)
        finally:
            self.g["gas_rgb"] = keep
        return gas, tau

    def behind(self, x, y, z, man):
        m = self.m
        _light, solid, depth = man
        ix = m.clip(m.floor(x), 0, self.w - 1).astype(m.int32)
        iy = m.clip(m.floor(y), 0, self.h - 1).astype(m.int32)
        k = iy * self.w + ix
        ok = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
        return 1.0 - ok * (z > m.take(depth.reshape(-1), k)) * m.take(solid.reshape(-1), k)

    def team(self, s: float, scale: float):
        for i, (name, (x, y, r)) in enumerate(TEAM.items()):
            p, axes = frame_at(s + scale * x, self.gain)
            yield i, name, p + scale * y * axes[1], axes, r

    def body(self, cam, name: str, p, r: float) -> dict[str, Any]:
        x, y, z = (float(v) for v in self.project(cam, p))
        return {"name": name, "p": p, "x": x, "y": y, "z": z,
                "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 0.01))}

    # -- frame ----------------------------------------------------------------------
    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        mid = self.camera(t)
        gas, tau = self.galaxy(mid, self.snowman(mid, t))
        dim = m.exp(-tau * m.array([0.80, 1.05, 1.35]))
        stars, stars_rgb = self.visible_stars(mid)
        total = m.zeros((self.h, self.w, 3))
        everywhere = (slice(0, self.h), slice(0, self.w))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            cam = self.camera(at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5))
            s, scale = self.path(at), self.scale(at)
            man = self.snowman(cam, at)
            x, y, z = self.project_gpu(cam, stars)
            img = (self.points(cam, stars, stars_rgb * self.behind(x, y, z, man)[:, None])
                   + gas) * dim
            img = img / (1.0 + img.max(axis=-1, keepdims=True) / 0.85)
            img = img + man[0]
            near = m.where(man[1] > 0.5, man[2], 1e9)
            man_near = near
            lamp = sled_point(s, scale, self.gain, SUN_AT)
            real = self.real(at)
            level = self.near_snow(cam) * (1.0 - ramp(real, 0.25, 0.95))
            if level > 0.01:
                light, cover, depth = self.ground(cam, s, scale, lamp, level)
                img = img * (1.0 - cover) + light * cover
                near = m.where(cover > 0.35, m.minimum(depth, near), near)
                img = img + self.flakes(cam, near, at, s, scale, level)
            bodies = []
            gallop = 2.0 * math.pi * GALLOP_HZ * at
            for k, name, p, axes, r in self.team(s, scale):
                got = self.figure(cam, 0, p, axes, scale, lamp,
                                  gallop + 1.9 * (k // 2) + 0.7 * (k % 2),
                                  1.0 if name == "Neptune" else 0.0, 1.75, (0.28, 1.42),
                                  1.0 - ramp(real, 0.08, 0.50)) if real < 0.5 else None
                if got:
                    img, near = self.over(img, near, *got)
                hop = 0.09 * (1.0 + math.sin(gallop + 1.9 * (k // 2) + 0.7 * (k % 2) + 0.8))
                spot, size = planet_place(name, s, scale, self.gain, real)
                b = self.body(cam, name, spot + scale * hop * (1.0 - real) * axes[2], size)
                bodies.append(b)
                if b["z"] < 0.4 or b["r_px"] < 1.2:
                    continue
                light, cover = self.planet(b, cam, lamp, 0.5 * at)
                depth = m.full((self.h, self.w, 1), b["z"] - 0.5 * size)
                if name == "Saturn":
                    rl, rc, front = self.rings(b, cam)
                    a = rc * (1.0 - front) * (depth < near)
                    img = img * (1.0 - a) + rl * (a > 0.0)
                img, near = self.over(img, near, everywhere, light / m.maximum(cover, 1e-4),
                                      cover, depth)
                if name == "Saturn":
                    a = rc * front * (depth <= near)
                    img = img * (1.0 - a) + rl * (a > 0.0)
            p, axes = frame_at(s, self.gain)
            got = self.figure(cam, 1, p, axes, scale, lamp, gallop, 0.0, 2.45, (0.15, 1.25),
                              1.0 - ramp(real, 0.25, 0.75)) if real < 0.75 else None
            if got:
                img, near = self.over(img, near, *got)
            sun_r = sun_radius(scale, real)
            b = self.body(cam, "Sun", lamp, sun_r)
            bodies.append(b)
            if b["z"] > 0.4:
                light, cover = self.sun(b, cam, at)
                shown = (near > b["z"] - 0.2 * sun_r).astype(m.float32)
                img = img * (1.0 - cover * shown) + light * (0.22 + 0.78 * shown) * (
                    man_near > b["z"])
            lines = self.lines(cam, at, s, scale, man_near, real, bodies)
            hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
            img = img * (1.0 - hide) + lines + (1.0 - ramp(real, 0.0, 0.6)) * self.spray(
                cam, near, at, s, scale) + self.wake(cam, near, s, scale) \
                + self.magic(cam, lamp, real)
            total = total + m.minimum(img, 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, s, scale, real = self.camera(t), self.path(t), self.scale(t), self.real(t)
        bodies = [self.body(cam, "Sun", sled_point(s, scale, self.gain, SUN_AT),
                            sun_radius(scale, real))]
        for name in TEAM:
            bodies.append(self.body(cam, name, *planet_place(name, s, scale, self.gain, real)))
        if smooth_keys(self.actor.hide_keys, t) < 0.5:
            bodies.append(self.body(cam, "Snowman", np.array([
                0.0, 0.0, 230.0 * float(self.actor.snowman_size)]),
                                    250.0 * float(self.actor.snowman_size)))
        return {b["name"]: {
            "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
            "r_px": round(b["r_px"], 4),
            "in_frame": bool(b["z"] > 0 and 0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h),
            "label_alpha": 0.0} for b in bodies}


def render_santa_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                      width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = SantaRenderer(spec, actor, width, height)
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
    return {"renderer": "santa_sled", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
