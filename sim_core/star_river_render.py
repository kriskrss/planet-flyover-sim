"""Draws a star_river film: the Sun, its planets and thousands of real stars.

Every star point is a catalogue star, as bright as it would look from the
camera. Only the spiral galaxy behind the first half is a model. The film ends
on the ground, where the same stars make the night sky.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from sim_core import kit_tags
from sim_core import star_river as sr
from sim_core.earth_laps_render import EarthLapsRenderer
from sim_core.kerr_raytracer_mlx import _METAL_HEADER, _resize_linear, require_mlx
from sim_core.sun_voyage import PLANETS, R0_UNITS, SUN_RADIUS
from sim_core.sun_voyage_render import (
    _SUN_SOURCE,
    TEXTURE,
    TRAIL_RGB,
    VoyageRenderer,
    make_galaxy,
)
from sim_core.well_grid_render import _STAR_SOURCE

GOLD = np.array(TRAIL_RGB["Sun"])
# Drawn radius in units (far too big), the smallest drawn radius in pixels, colours for the
# surface from dark to light, and the trail.
FAMOUS_LOOK = {
    "Alpha Centauri": (1.7, 7.0, (0.60, 0.22, 0.03), (1.0, 0.62, 0.20), (1.0, 0.88, 0.58), (1.0, 0.80, 0.42)),
    "Sirius": (2.4, 9.0, (0.16, 0.30, 0.80), (0.46, 0.68, 1.0), (0.90, 0.96, 1.0), (0.40, 0.66, 1.0)),
    "Vega": (3.6, 9.0, (0.18, 0.28, 0.80), (0.52, 0.66, 1.0), (0.92, 0.95, 1.0), (0.56, 0.62, 1.0)),
    "Arcturus": (7.5, 11.0, (0.50, 0.08, 0.01), (1.0, 0.34, 0.06), (1.0, 0.70, 0.30), (1.0, 0.30, 0.08)),
}
FAMOUS_ON, RIVER_ON, TRAILS_OFF = (4.4, 6.0), (8.6, 11.6), (16.6, 19.4)
GALAXY_OFF = (14.8, 18.0)
SHRINK = (12.0, 17.5)                  # the enlarged solar system goes back towards a point
GROUND = (17.8, 21.0)                  # the horizon comes up
TAGS = (("Our Sun", "", 6.2, 17.2), ("Alpha Centauri", "", 5.9, 8.5), ("Sirius", "", 5.9, 8.5),
        ("Vega", "", 8.6, 11.6), ("Arcturus", "falling behind us", 8.6, 17.6),
        ("Big Dipper", "", 20.6, 24.4))
DIPPER_BLUE = np.array([0.50, 0.72, 1.0])


def star_rgb(ci: np.ndarray) -> np.ndarray:
    """Colour of a star from its catalogue colour index, a little richer than life."""
    ci = np.clip(ci, -0.4, 2.0)
    stops = np.array([-0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    rgb = np.array([[0.48, 0.64, 1.0], [0.66, 0.79, 1.0], [0.95, 0.95, 1.0], [1.0, 0.87, 0.66],
                    [1.0, 0.70, 0.40], [1.0, 0.54, 0.24], [1.0, 0.42, 0.16]])
    return np.stack([np.interp(ci, stops, rgb[:, k]) for k in range(3)], 1)


class StarRiverRenderer(VoyageRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc, self.fps = width / 1080.0, float(spec.fps)
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        g = make_galaxy(int(actor.star_count))
        for k in ("stars", "gas", "dust"):
            # The shared model winds its arms the wrong way for how the galaxy turns.
            # Its mirror image trails, as real arms do, and points the bar the right way too.
            g[k][:, 1] *= -1.0
        self.per_point = 1.5e6 / int(actor.star_count)
        self.g = {k: m.array(v) for k, v in g.items()}
        self.far, self.far_level = np.array([[0.0, 0.0, 1.0]]), np.zeros(1)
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
            name="river_sun", input_names=["params"], output_names=["out"],
            header=_METAL_HEADER, source=_SUN_SOURCE)
        self.star_kernel = m.fast.metal_kernel(
            name="river_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        self.cat = sr.stars()
        self.rgb = star_rgb(self.cat["ci"])
        self.river = np.flatnonzero(self.cat["river"])
        self.river_v = sr.round_galaxy(self.river)
        # A few bright leaders over many faint followers, by true brightness.
        self.lum = np.clip(0.30 * 10.0 ** (-0.13 * (self.cat["absmag"][self.river] - 3.5)), 0.07, 1.0)
        self.special = np.zeros(len(self.rgb), dtype=bool)
        self.special[list(self.cat["famous"].values())] = True
        self.dipper = self.cat["dipper"]
        rng = np.random.default_rng(31)
        self.beat = rng.uniform(1.1, 3.6, (2, len(self.rgb)))
        self.phase = rng.uniform(0.0, 2.0 * math.pi, (2, len(self.rgb)))
        self._make_ground()
        self.tags = self._plan_tags(spec)

    # -- where things are ---------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, axes = sr.view(self.rig, t)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": pos, "axes": axes, "f": f, "cx": 0.5 * self.w + jitter[0],
                "cy": 0.5 * self.h + jitter[1], "dist": float(np.linalg.norm(pos))}

    def galaxy_camera(self, t: float, cam) -> dict[str, Any]:
        """The same view in the model galaxy, at its own small scale, with the Sun moving."""
        turn = -float(self.actor.galaxy_drift) * t / R0_UNITS
        c, s = math.cos(turn), math.sin(turn)
        spin = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ sr.FLIP
        near = 70.0 * math.log(1.0 + cam["dist"] / 70.0) / cam["dist"]
        pos = spin @ (np.array([-R0_UNITS, 0.0, -1.4]) + cam["pos"] * near)
        return {**cam, "pos": pos, "axes": cam["axes"] @ spin.T}

    def scale(self, t: float) -> float:
        return 1.0 - 0.94 * float(sr._s((t - SHRINK[0]) / (SHRINK[1] - SHRINK[0])))

    def body(self, cam, name: str, p, r: float) -> dict[str, Any]:
        x, y, z = (float(v) for v in self.project(cam, np.asarray(p, dtype=np.float64)))
        return {"name": name, "p": np.asarray(p), "x": x, "y": y, "z": z, "r": r,
                "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 0.01))}

    def solar(self, t: float, yr: float, cam) -> list[dict[str, Any]]:
        k, s = self.scale(t), yr * sr.SUN_SPEED
        out = [self.body(cam, "Sun", np.zeros(3), SUN_RADIUS * k)]
        if t < TRAILS_OFF[1]:              # specks by now, and we are about to fly past them
            out += [self.body(cam, n, k * sr.planet_offset(n, s), PLANETS[n][2] * k) for n in PLANETS]
        return sorted((b for b in out if b["z"] > 0.4), key=lambda b: -b["z"])

    def famous(self, t: float, yr: float, cam) -> list[dict[str, Any]]:
        on = float(sr._s((t - FAMOUS_ON[0]) / (FAMOUS_ON[1] - FAMOUS_ON[0]))
                   * (1.0 - sr._s((t - TRAILS_OFF[0]) / (TRAILS_OFF[1] - TRAILS_OFF[0]))))
        out = []
        for name, i in self.cat["famous"].items():
            r, least = FAMOUS_LOOK[name][:2]
            b = self.body(cam, name, sr.places(yr, [i])[0], r)
            b.update(on=on, r_px=max(b["r_px"], least * self.sc) * max(on, 0.05) ** 0.5)
            if b["z"] > r:
                out.append(b)
        return sorted(out, key=lambda b: -b["z"])

    @staticmethod
    def nearness(cam, z):
        """Far stars sink into the dark, so the river has depth."""
        return np.clip((0.95 * cam["dist"] / np.maximum(z, 1.0)) ** 1.7, 0.0, 1.5)

    # -- drawing --------------------------------------------------------------
    def dots(self, x, y, rgb, sigma: float):
        a = self.m.array
        return self.splat(a(np.asarray(x, np.float32)), a(np.asarray(y, np.float32)),
                          a(np.asarray(rgb, np.float32)), sigma)

    def twinkle(self, t: float, pick=slice(None)) -> np.ndarray:
        """Seen through the Earth's air, stars flicker; out in space they do not."""
        up = float(sr._s((t - GROUND[0]) / (GROUND[1] - GROUND[0])))
        a = np.sin(2.0 * math.pi * self.beat[:, pick] * t + self.phase[:, pick])
        return 1.0 + 0.30 * up * (a[0] + 0.7 * a[1])

    def sky(self, t: float, yr: float, cam):
        """Every catalogue star, as bright as it would look from here."""
        p = sr.places(yr)
        x, y, z = self.project(cam, p)
        pc = np.linalg.norm(p - cam["pos"], axis=1) / sr.UNITS_PER_LY / sr.LY_PER_PC
        mag = self.cat["absmag"] + 5.0 * np.log10(np.maximum(pc, 1e-3) / 10.0)
        level = 0.75 * 10.0 ** (-0.22 * (mag - 3.0))
        level = np.where(mag < 7.6, level * np.clip((7.6 - mag) / 1.6, 0.0, 1.0), 0.0)
        s = sr._s
        flock = float(s((t - RIVER_ON[0]) / (RIVER_ON[1] - RIVER_ON[0]))
                      * (1.0 - s((t - TRAILS_OFF[0]) / (TRAILS_OFF[1] - TRAILS_OFF[0]))))
        level[self.river] = np.maximum(level[self.river], 1.7 * flock * self.lum * self.nearness(cam, z[self.river]))
        fam = self.famous(t, yr, cam)
        if fam:
            level[self.special] *= 1.0 - fam[0]["on"]
        level = np.where(z > 1.5, np.minimum(level, 6.0), 0.0) * self.twinkle(t)
        ok = (level > 0.004) & (x > -30) & (x < self.w + 30) & (y > -30) & (y < self.h + 30)
        x, y, rgb = x[ok], y[ok], self.rgb[ok]
        level = level[ok]
        img = self.dots(x, y, level[:, None] * rgb, max(0.95 * self.sc, 0.6))
        big = level > 0.7
        if big.any():
            v = np.minimum(level[big], 4.0)[:, None]
            img = img + self.dots(x[big], y[big], 0.42 * (v - 0.6) * rgb[big], 2.3 * self.sc)
            img = img + self.dots(x[big], y[big], 0.030 * (v - 0.6) * rgb[big], 7.0 * self.sc)
        return img

    def streak(self, cam, start, step, level, rgb, width: float, knots: int = 14):
        """Straight tails in space, brightest at the star. (n,3), (n,3), (n,), (n,3)."""
        k = np.linspace(0.0, 1.0, knots) ** 1.3
        p = start[:, None] + k[None, :, None] * step[:, None]
        x, y, z = self.project(cam, p)
        fade = (1.0 - k) ** 1.6
        a, b = slice(None, -1), slice(1, None)
        m = 60.0
        ok = (z[:, a] > 4.0) & (z[:, b] > 4.0)
        for c, top in ((x, self.w), (y, self.h)):
            ok &= (np.maximum(c[:, a], c[:, b]) > -m) & (np.minimum(c[:, a], c[:, b]) < top + m)
        i, j = np.nonzero(ok)
        if not len(i):
            return 0.0
        dx, dy = x[i, j + 1] - x[i, j], y[i, j + 1] - y[i, j]
        seg = np.hypot(dx, dy)
        n = np.clip(np.ceil(seg / 0.9).astype(int), 1, 1500)
        q = np.repeat(np.arange(len(i)), n)
        f = (np.arange(len(q)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[q]
        px, py = x[i, j][q] + f * dx[q], y[i, j][q] + f * dy[q]
        inside = (px > -4) & (px < self.w + 4) & (py > -4) & (py < self.h + 4)
        q, f = q[inside], f[inside]
        lv = fade[j][q] * (1 - f) + fade[j + 1][q] * f
        # Tails that sweep right past the camera would be bright bars, so they dim.
        near = sr._s(z[i, j][q] / (0.45 * cam["dist"]))
        lv = lv * level[i][q] * near * np.minimum(seg / n, 0.9)[q] / (2.507 * width)
        return self.dots(px[inside], py[inside], lv[:, None] * rgb[i][q], width)

    def tails(self, t: float, yr: float, cam):
        """The flock's and the famous stars' real paths round the galaxy behind them."""
        s = sr._s
        off = 1.0 - float(s((t - TRAILS_OFF[0]) / (TRAILS_OFF[1] - TRAILS_OFF[0])))
        if off <= 0.0:
            return 0.0
        span = 0.42 * cam["dist"] / sr.SUN_SPEED
        img = 0.0
        on = float(s((t - RIVER_ON[0]) / (RIVER_ON[1] - RIVER_ON[0]))) * off
        if on > 0.0:
            at = sr.places(yr, self.river)
            lum = self.lum * self.nearness(cam, self.project(cam, at)[2])
            keep = ~self.special[self.river]
            tint = self.rgb[self.river] ** 2.2
            img = img + self.streak(
                cam, at[keep], -(self.river_v * span * (0.3 + 0.7 * on))[keep],
                (float(self.actor.river_gain) * on * lum)[keep], tint[keep], max(0.8 * self.sc, 0.55))
        on = float(s((t - FAMOUS_ON[0]) / (FAMOUS_ON[1] - FAMOUS_ON[0]))) * off
        if on > 0.0:
            i = np.array([self.cat["famous"][n] for n in FAMOUS_LOOK])
            rgb = np.array([v[5] for v in FAMOUS_LOOK.values()])
            args = (sr.places(yr, i), -sr.round_galaxy(i) * 1.9 * span * (0.2 + 0.8 * on),
                    np.full(len(i), on), rgb)
            img = img + self.streak(cam, *args[:2], 3.4 * args[2], args[3], 1.7 * self.sc, 40)
            img = img + self.streak(cam, *args[:2], 1.6 * args[2], args[3], 5.0 * self.sc, 40)
        return img

    def solar_trails(self, t: float, yr: float, cam, bodies):
        """The Sun's gold tail and the planets' spirals, as in the first Sun film."""
        s, k = yr * sr.SUN_SPEED, self.scale(t)
        off = 1.0 - float(sr._s((t - TRAILS_OFF[0]) / (TRAILS_OFF[1] - TRAILS_OFF[0])))
        dist, lines = cam["dist"], self.m.zeros((self.h, self.w, 3))
        if off <= 0.0:
            return lines
        xs, ys, cols = [], [], []
        wide = min(1.0, max(0.0, math.log(max(dist, 1.0) / 60.0) / math.log(12.0)))
        for name in ("Sun", *PLANETS):
            fade = off if name == "Sun" else off * float(1.0 - sr._s((dist - 260.0) / 500.0))
            if fade <= 0.0:
                continue
            length = 90.0 + 0.95 * dist if name == "Sun" else 26.0 + 3.0 * min(dist, 150.0)
            step = max(0.05, min(8.0 if name == "Sun" else PLANETS[name][1] / 60.0, dist / 60.0))
            q = np.linspace(0.0, length, max(200, int(length / step)))
            p = -sr.AHEAD * q[:, None]
            if name != "Sun":
                p = p + k * sr.planet_offset(name, s - q)
            x, y, z = self.project(cam, p)
            back = q / length
            level = (1.0 - back) ** (1.1 if name == "Sun" else 1.7) * fade
            world = (0.13 if name == "Sun" else 0.050) * (1.0 - 0.7 * back)
            width = cam["f"] * world / np.maximum(z, 0.3)
            if name == "Sun":
                width = np.maximum(width, 2.1 * self.sc * (1.0 - 0.5 * back))
            gain = 0.85 + 0.95 * wide if name == "Sun" else 0.46 - 0.10 * wide
            self._line(x, y, z, width, level * gain, TRAIL_RGB[name], bodies, name, xs, ys, cols)
        for s0 in sorted({a[0] for a in xs}):
            x, y, c = (np.concatenate([a[1] for a in part if a[0] == s0]) for part in (xs, ys, cols))
            d = 4 if s0 > 4.0 else 2 if s0 > 2.0 else 1
            w, h = -(-self.w // d), -(-self.h // d)
            a = self.m.array
            part = self.splat(a((x / d).astype(np.float32)), a((y / d).astype(np.float32)),
                              a(c.astype(np.float32)), s0 / d, w, h)
            lines = lines + (_resize_linear(part, h * d, w * d)[: self.h, : self.w] if d > 1 else part)
        return lines

    def famous_star(self, b, cam, t: float):
        lo, md, hi = FAMOUS_LOOK[b["name"]][2:5]
        p = [self.w, self.h, b["x"], b["y"], b["r_px"], t, *cam["axes"].reshape(-1),
             *lo, *md, *hi, 0.8, 0.45, 1.1]
        out = self.star_kernel(
            inputs=[self.m.array(np.array(p, np.float32))], grid=(self.w * self.h, 1, 1),
            threadgroup=(256, 1, 1), output_shapes=[(self.w * self.h * 4,)],
            output_dtypes=[self.m.float32])[0].reshape(self.h, self.w, 4)
        return out[..., :3] * b["on"], out[..., 3:] * b["on"]

    def dipper_lines(self, t: float, yr: float, cam):
        """Thin lines between the seven stars, the shape as it is today, and every star's path."""
        s = sr._s
        on = float(s((t - 19.0) / 0.9))
        if on <= 0.0:
            return 0.0
        # Seen from the camera's own place, so lines meet stars while we are still arriving.
        now, then = (sr.places(v, self.dipper) - cam["pos"] for v in (yr, 0.0))
        img = 0.0

        def path(a, b, level, rgb, width, dashed=False):
            q = np.linspace(0.0, 1.0, 900)[:, None]
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            x, y, z = self.project(cam, cam["pos"] + 1000.0 * (a + q * (b - a)))
            gap = np.hypot(np.gradient(x), np.gradient(y))
            # Lines stop just short of the stars they join.
            along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
            clear = (0.0 if dashed else 17.0) * self.sc
            lv = level * gap * s((along - clear) / (8 * self.sc) + 1e-9) \
                * s((along[-1] - clear - along) / (8 * self.sc) + 1e-9)
            if dashed:
                lv = lv * (np.mod(along / self.sc, 15.0) < 8.0)
            return self.dots(np.where(z > 0, x, -999.0), y, lv[:, None] * rgb, width * self.sc)

        moved = float(s((yr - 6000.0) / 16000.0))
        if moved > 0.0:
            # Every other star has moved as well: each leaves its own path from today.
            others = np.setdiff1d(np.flatnonzero(self.cat["mag"] < 6.3), self.dipper)
            a, b = (sr.places(v, others) - cam["pos"] for v in (0.0, yr))
            a, b = (1000.0 * v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
            lv = 0.30 * moved * np.clip(10.0 ** (-0.16 * (self.cat["mag"][others] - 3.0)), 0.25, 1.2)
            img = img + self.streak(cam, cam["pos"] + b, a - b, lv, self.rgb[others] ** 1.6,
                                    max(0.85 * self.sc, 0.55), 12)
        if moved > 0.0:                                   # today's shape stays as a faint ghost
            for i, j in sr.DIPPER_LINES:
                img = img + path(then[i], then[j], 0.15 * moved, np.array([0.62, 0.70, 0.86]), 1.0, True)
            for i in range(len(then)):                    # and each star leaves a line
                img = img + path(then[i], now[i], 0.55 * moved, GOLD, 1.7)
        for i, j in sr.DIPPER_LINES:
            img = img + path(now[i], now[j], 0.26 * on, DIPPER_BLUE, 1.3)
        return img

    def dipper_stars(self, t: float, yr: float, cam):
        on = float(sr._s((t - 19.0) / 0.9))
        if on <= 0.0:
            return 0.0
        m, img = self.m, 0.0
        x, y, z = self.project(cam, sr.places(yr, self.dipper))
        c = np.where((z > 1.0)[:, None], 1.0, 0.0) * self.rgb[self.dipper] * on
        c = c * self.twinkle(t, self.dipper)[:, None]
        c = c * np.where(self.cat["mag"][self.dipper] > 3.0, 0.65, 1.0)[:, None]
        for xi, yi, ci in zip(x, y, c):
            d2 = ((self.px - float(xi)) ** 2 + (self.py - float(yi)) ** 2) / self.sc ** 2
            glow = 5.0 * m.exp(-0.5 * d2 / 2.5 ** 2) + 0.55 * m.exp(-0.5 * d2 / 36.0) \
                + 0.07 * m.exp(-0.5 * d2 / 256.0)
            img = img + glow[..., None] * m.array(ci.astype(np.float32))
        return img

    # -- the ground -------------------------------------------------------------
    def _make_ground(self) -> None:
        """Height of the skyline, in degrees, round the whole horizon."""
        rng = np.random.default_rng(23)
        n = 43200
        az = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        h = np.full(n, 1.6)
        for k, a in ((3, 0.8), (7, 0.9), (13, 0.7), (29, 0.35), (61, 0.14)):
            h += a * np.sin(k * az + rng.uniform(0, 6.28))
        trees = h.copy()
        deg = np.degrees(az)
        for c, tall, wide in zip(rng.uniform(0, 360, 2300), rng.uniform(0.35, 1.9, 2300) ** 1.2,
                                 rng.uniform(0.16, 0.30, 2300)):
            d = np.abs((deg - c + 180.0) % 360.0 - 180.0)
            near = d < 2 * wide
            u = d[near] / (wide * (0.5 + 0.5 * tall))
            # A fir: a cone with a toothed edge.
            cone = tall * (1.0 - u) + 0.10 * np.abs(np.sin(u * 17.0)) * (u < 0.95)
            trees[near] = np.maximum(trees[near], h[near] - 0.05 + np.where(u < 1.0, cone, -9.0))
        self.skyline = self.m.array(trees.astype(np.float32))

    def ground(self, t: float, cam, img):
        up = float(sr._s((t - GROUND[0]) / (GROUND[1] - GROUND[0])))
        if up <= 0.0:
            return img
        m, zen = self.m, sr.sky_axes()["zenith"]
        north = sr.sky_axes()["dipper"] - (sr.sky_axes()["dipper"] @ zen) * zen
        north /= np.linalg.norm(north)
        side = np.cross(north, zen)
        rx, ry = (self.px - cam["cx"]) / cam["f"], (cam["cy"] - self.py) / cam["f"]
        size = m.sqrt(rx * rx + ry * ry + 1.0)

        def along(v):
            q = cam["axes"] @ v
            return (rx * float(q[0]) + ry * float(q[1]) - float(q[2])) / size

        alt = m.arcsin(m.clip(along(zen), -1.0, 1.0)) * (180.0 / math.pi) + 34.0 * (1.0 - up)
        az = m.arctan2(along(side), along(north)) / (2.0 * math.pi) % 1.0
        n = int(self.skyline.shape[0])
        u = az * n
        i = m.floor(u).astype(m.int32)
        f = u - i
        top = m.take(self.skyline, i % n) * (1 - f) + m.take(self.skyline, (i + 1) % n) * f
        px_deg = math.degrees(1.0 / cam["f"])
        land = m.clip((top - alt) / px_deg + 0.5, 0.0, 1.0)[..., None]
        high = m.maximum(alt, 0.0)
        # Thin air glow low down, dark above, so the sky keeps its black.
        glow = m.exp(-high / 3.4)[..., None] * m.array([0.060, 0.062, 0.050]) \
            + m.exp(-high / 8.0)[..., None] * m.array([0.003, 0.020, 0.034])
        haze = m.exp(-high / 2.6)[..., None] * 0.85
        sky = img * (1.0 - up * haze) + glow * up
        return sky * (1.0 - land) + land * m.array([0.0010, 0.0014, 0.0022])

    # -- a frame ------------------------------------------------------------------
    def _prepare(self, t: float) -> None:
        """What barely changes across the shutter is drawn once a frame."""
        cam, yr = self.camera(t), float(sr.years(t))
        self.back = 1.0 - float(sr._s((t - GALAXY_OFF[0]) / (GALAXY_OFF[1] - GALAXY_OFF[0])))
        if self.back > 0.0:
            gc = self.galaxy_camera(t, cam)
            gas, tau = self.smooth_layers(gc)
            self.gas, self.dim = gas, self.m.exp(-tau * self.m.array([0.80, 1.05, 1.35]))
            self.near_stars = self.visible_stars(gc)
        self.flow = self.tails(t, yr, cam) + self.dipper_lines(t, yr, cam) + self.m.zeros((self.h, self.w, 3))
        self.m.eval(self.flow)

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam, yr = self.camera(t, jitter), float(sr.years(t))
        img = m.zeros((self.h, self.w, 3)) + m.array([0.0008, 0.0012, 0.0024])
        if self.back > 0.0:
            gal = (self.points(self.galaxy_camera(t, cam), *self.near_stars) + self.gas) * self.dim
            gal = gal / (1.0 + gal.max(axis=-1, keepdims=True) / 0.85)
            img = img + gal * self.back * float(self.actor.galaxy_gain)
        img = img + self.sky(t, yr, cam) + self.flow
        for b in self.famous(t, yr, cam):
            if abs(b["x"] - self.w / 2) > self.w / 2 + 8 * b["r_px"] or b["on"] <= 0.0:
                continue
            c, cover = self.famous_star(b, cam, t)
            img = img * (1.0 - cover) + c
        bodies = self.solar(t, yr, cam)
        for b in bodies:
            if b["name"] == "Sun":
                c, cover = self.sun(b, cam, t)
                c, cover = c * self.sun_on(t), cover * self.sun_on(t)
            elif b["r_px"] < 0.35 * self.sc:
                continue
            elif b["r_px"] < 1.3:
                d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
                c = m.exp(-0.5 * d2 / (1.05 * self.sc) ** 2)[..., None] * m.array(
                    TRAIL_RGB[b["name"]]) * b["r_px"]
                cover = 0.0
            else:
                c, cover = self.planet(b, cam, np.zeros(3), 0.5 * t)
                if b["name"] == "Saturn":
                    rl, rc, near = self.rings(b, cam)
                    img = img * (1.0 - rc) + rl
                    img = img * (1.0 - cover) + c
                    c, cover = rl * near, rc * near
            img = img * (1.0 - cover) + c
        lines = self.solar_trails(t, yr, cam, bodies)
        hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
        img = img * (1.0 - hide) + lines
        return self.ground(t, cam, img + self.dipper_stars(t, yr, cam))

    @staticmethod
    def sun_on(t: float) -> float:
        return 1.0 - float(sr._s((t - 19.35) / 0.4))

    @staticmethod
    def _pole(name: str) -> np.ndarray:
        return sr.FLIP @ VoyageRenderer._pole(name)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        self._prepare(t)
        return EarthLapsRenderer.frame(self, t, shutter_sec, seed, dither)

    # -- names --------------------------------------------------------------------
    def _spots(self, t: float) -> dict[str, dict[str, Any]]:
        cam, yr = self.camera(t), float(sr.years(t))
        out = {}
        for b in self.solar(t, yr, cam):
            if b["name"] == "Sun":
                if self.sun_on(t) > 0.1:
                    out["Our Sun"] = {**b, "r_px": max(b["r_px"], 3.4 * self.sc)}
            elif b["r_px"] > 1.0:
                out[b["name"]] = b
        for b in self.famous(t, yr, cam):
            if b["on"] > 0.05:
                out[b["name"]] = b
        if t > 20.0:
            p = sr.places(yr, self.dipper) - cam["pos"]
            p = cam["pos"] + 1000.0 * p / np.linalg.norm(p, axis=1, keepdims=True)
            x, y, z = self.project(cam, p)
            out["Big Dipper"] = {"x": float(0.5 * (x.min() + x.max())), "y": float(0.5 * (y.min() + y.max())),
                                 "z": float(z.mean()), "r_px": float(0.5 * (y.max() - y.min()))}
        return out

    def _plan_tags(self, spec: Any) -> dict[str, Any]:
        n = int(round(self.duration * self.fps))
        spots = [self._spots(i / self.fps) for i in range(n)]
        names = [v[0] for v in TAGS]
        gone = {"x": -999.0, "y": -999.0, "z": -1.0, "r_px": 0.0}
        track = {c: np.array([[s.get(k, gone)[c] for k in names] for s in spots])
                 for c in ("x", "y", "z", "r_px")}
        track["top"], track["bottom"] = np.zeros(n), np.full(n, float(self.h))
        actor = SimpleNamespace(bodies=[SimpleNamespace(
            name=k, look="star", tag=SimpleNamespace(text=k, note=note, start_sec=a, end_sec=b))
            for k, note, a, b in TAGS])
        self.tag_actor = actor
        return kit_tags.plan(spec, actor, track, self.w, self.h)

    def anchors(self, t: float) -> dict[str, Any]:
        out = {}
        for name, b in self._spots(t).items():
            out[name] = {"u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
                         "r_px": round(b["r_px"], 4), "label_alpha": 0.0,
                         "in_frame": bool(0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h)}
            tag = self.tags.get(name)
            if tag is not None:
                a = float(tag["alpha"][min(int(round(t * self.fps)), len(tag["alpha"]) - 1)])
                if a > 0.0:
                    out[name].update(label_alpha=round(a, 4), label_side=tag["side"], tag={
                        "text": tag["text"], "note": tag["note"], "r_px": round(b["r_px"], 3)})
        return out


def render_star_river_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                           width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = StarRiverRenderer(spec, actor, width, height)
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
    return {"renderer": "star_river", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
