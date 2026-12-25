"""Draws a far_future film: our galaxy's mergers in front of the real galaxy map.

The mergers come from galaxy_merger_render, with the stars of two small galaxies
added. The map comes from cosmic_web_render, seen by a second camera that looks
the same way but can stand much farther back, and is stretched as space grows.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
from PIL import Image

from sim_core import cosmic_web as cw
from sim_core import far_future as ff
from sim_core import galaxy_merger as gm
from sim_core import kit_tags
from sim_core.cosmic_web_render import CosmicWebRenderer
from sim_core.galaxy_merger_render import FAR_KPC, MergerRenderer
from sim_core.kerr_raytracer_mlx import (
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
)

ORANGE = np.array([1.0, 0.36, 0.07])
RED = np.array([1.0, 0.10, 0.025])
TINT = {"Sagittarius": (0.22, 1.0, 0.66), "Large Magellanic Cloud": (1.0, 0.30, 0.62)}
_s = ff._s


class StretchedWeb(CosmicWebRenderer):
    """The real galaxies and streams in the merger's axes, any time from now."""

    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        super().__init__(spec, NS(point_gain=1.0), width, height)
        far = np.linalg.norm(self.p, axis=1)
        self.far = far
        self.level = np.where(far > 2.0, self.level, 0.0)     # the nearest ones stay with us
        self.p, self.path = ff.flip(self.p), ff.flip(self.path)
        rng = np.random.default_rng(4)
        for g in self.s.values():
            g["a"], g["b"] = ff.flip(g["a"]), ff.flip(g["b"])
            g["last"] = rng.random(len(g["at"]) // 6 + 1)[np.arange(len(g["at"])) // 6]
        self.lum = self.rgb.mean(axis=1, keepdims=True)

    def _tags(self, _spec: Any) -> dict[str, Any]:
        return {}

    def galaxies(self, cam, a: float, lit: float, gain: float):
        """Every galaxy, pushed out by the stretch: farther ones redden and go dark first."""
        x, y, z = self.project(cam, self.p * a)
        ok, near = z > 0.02, np.maximum(z, 0.02)
        dist = max(float(np.linalg.norm(cam["pos"])), 0.3)
        r_px = np.where(ok, cam["f"] * self.r / near, 0.0)
        close = _s((r_px / self.sc - 2.0) / 3.0)
        flux = np.clip((0.9 * dist / near) ** 1.1, 0.22, 5.0) * gain
        clear = 1.0 - float(_s((dist - 5.0) / 40.0)) * (1.0 - _s((near / dist - 0.10) / 0.12))
        # Distance now decides how far a galaxy's light has been stretched.
        gone = np.log(np.maximum(self.far * a, 1.0) / 330.0) / math.log(2600.0 / 330.0)
        red = float(_s((a - 1.5) / 1.5)) * _s((gone + 0.55) / 0.75)[:, None]
        left = 1.0 - float(_s((a - 1.6) / 2.0)) * _s(gone)
        own = lit * self.own["Great Attractor"]
        rgb = self.rgb * (1.0 - red) + 1.5 * self.lum * RED * red
        rgb = rgb * (1.0 - np.minimum(own, 1.0))[:, None] + own[:, None] * ORANGE * 1.5
        lv = np.where(ok, self.level * flux * clear * left * (1.0 + 2.6 * own), 0.0)
        at = np.where(ok, x, -1e3)
        point = (lv * (1.0 - close))[:, None] * rgb
        img = self._dots(at, y, point, max(0.95 * self.sc, 0.55)) + self._dots(at, y, 0.012 * point, 5.0 * self.sc)
        pick = np.flatnonzero((close * lv > 0.0) & (x > -2 * r_px) & (x < self.w + 2 * r_px)
                              & (y > -2 * r_px) & (y < self.h + 2 * r_px))
        if pick.size:
            pick = pick[np.argsort(-r_px[pick])[:110]]
            pts = self.p[pick, None] * a + self.r[pick, None, None] * np.einsum(
                "gk,nkj->ngj", self.grain, self.turned[pick])
            gx, gy, gz = self.project(cam, pts.reshape(-1, 3))
            area = np.clip(r_px[pick] / self.sc, 2.0, 160.0)
            e = (close * clear * left)[pick] * 0.0045 * gain * (area / 4.0) ** 1.15
            c = (e[:, None, None] * self.grain_rgb * (0.35 + 0.9 * rgb[pick, None])).reshape(-1, 3)
            c = np.where(gz[:, None] > 0.02, c, 0.0)
            img = img + self._dots(gx, gy, c, max(0.9 * self.sc, 0.5)) + self._dots(gx, gy, 0.05 * c, 4.5 * self.sc)
        return img

    def torn(self, which: str, t: float, cam, a: float, level: float, hold: float):
        """Streams, stretched with space. ``hold`` falls from 1 to 0 as they break into pieces."""
        g = self.s[which]
        keep = _s((hold * 1.25 - g["last"]) / 0.25)
        if level <= 0.0 or hold <= 0.0:
            return 0.0
        k = keep > 0.01
        part = {n: v[k] for n, v in g.items()}
        red = 1.0 - hold
        part["rgb"] = (part["rgb"] * (1 - red) + RED * red) * (level * keep[k])[:, None]
        part["a"], part["b"] = part["a"] * a, part["b"] * a
        return self.river(part, t, cam, 1.0)


class FarFutureRenderer(MergerRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int, cache: Path) -> None:
        duration = float(spec.duration_sec)
        own = ff.sim_actor(actor, duration)
        super().__init__(spec, NS(**{**actor.model_dump(), **vars(own)}), width, height, cache)
        self.film, self.fps = actor, float(spec.fps)
        self.web = StretchedWeb(spec, actor, width, height)
        self.far_level = self.far_level * 0.0             # the real map is the sky
        n = int(actor.small_star_count)
        self.small = ff.SmallGalaxies(n, float(self.table["clock"][-1]) + 5.0, self.mover)
        rng, m = np.random.default_rng(17), self.m
        self.small_rgb = {}
        for i, name in enumerate(ff.SMALL):
            lum = (0.25 + rng.pareto(1.9, n).clip(0.0, 40.0))[:, None] * (0.8 + 0.4 * rng.random((n, 1)))
            pale = np.where(rng.random((n, 1)) < 0.22, 0.55, 0.0)
            c = np.array(TINT[name]) * (1.0 - pale) + pale
            self.small_rgb[name] = m.array((c * lum * 3.0e5 / n).astype(np.float32))
        # Bright star clusters: test stars of both big galaxies, drawn large at the end.
        there = np.concatenate([rng.choice(np.arange(*self.spans[k]), c, replace=False) for k, c in
                                (("mw_disc", 150), ("mw_bulge", 40), ("m31_disc", 330), ("m31_bulge", 80))])
        self.clusters = m.array(there.astype(np.int32))
        shine = (0.35 + rng.pareto(2.2, len(there)).clip(0.0, 4.0))[:, None]
        self.cluster_rgb = m.array((shine * np.where(rng.random((len(there), 1)) < 0.3, [[0.80, 0.88, 1.0]],
                                                     [[1.0, 0.80, 0.50]])).astype(np.float32))
        self.gold = m.array(np.array([1.0, 0.72, 0.40], np.float32))
        self.tags = self._tags(spec)

    # -- where and when ----------------------------------------------------
    def gyr(self, t: float) -> float:
        return ff.counter_gyr(self.film, t)

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        def where(name: str, at: float) -> np.ndarray:
            return gm.target_point(name, self.clock(at))

        pos, _aim, right, up, back = self.rig.evaluate_full(t, where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    def far_camera(self, t: float, cam) -> dict[str, Any]:
        """The same view from much farther back, in millions of parsecs from our galaxy."""
        return {**cam, "pos": ff.far_position(gm.centres(self.clock(t))[0], cam["pos"], t)}

    # -- layers --------------------------------------------------------------
    def sky(self, t: float, cam):
        """The map behind (and later all around) our galaxy."""
        web, far = self.web, self.far_camera(t, cam)
        web.px, web.py = self.px, self.py
        a = float(ff.stretch(self.gyr(t)))
        begin = 1.0 - float(_s((t - ff.OPENING[0]) / (ff.OPENING[1] - ff.OPENING[0])))
        out = float(_s((t - ff.PULL_BACK[0]) / 2.0))
        lit = max(begin, out, 0.15)
        img = web.galaxies(far, a, lit, 0.42 + 0.35 * begin + 0.45 * out)
        hold = 1.0 - float(_s((a - 2.0) / 4.0))
        img = img + web.torn("home", t, far, a, 0.30 * begin + 0.62 * out, hold)
        img = img + web.torn("rest", t, far, a, 0.50 * float(_s((t - 22.4) / 1.8)), hold)
        # A soft orange glow marks the region itself.
        a0, b0 = ff.TAGS["Great Attractor later"][1:]
        named = float(_s((t - a0 + 0.6) / 0.6) * (1.0 - _s((t - b0) / 0.5)))
        shine = max(begin, float(_s((t - 22.6) / 1.2) * (1.0 - _s((t - 27.0) / 1.5))))
        x, y, z = (float(v) for v in web.project(far, ff.attractor() * a))
        if shine > 0.0 and z > 0.0:
            rr = self.m.sqrt((self.px - x) ** 2 + (self.py - y) ** 2) / self.sc
            img = img + shine * (0.55 * self.m.exp(-0.5 * (rr / 26.0) ** 2) + 0.20 * self.m.exp(-rr / 60.0)
                                 )[..., None] * self.m.array(ORANGE.astype(np.float32))
        if named > 0.0 and z > 0.0:                       # a quiet patch behind its name and distance
            across = self.m.maximum(self.m.abs(self.px - x) / self.sc - 150.0, 0.0)
            up = self.m.maximum(self.m.abs(self.py - y + 112.0 * self.sc) / self.sc - 22.0, 0.0)
            img = img * (1.0 - 0.80 * named * self.m.exp(-0.5 * (across ** 2 + up ** 2) / 26.0 ** 2))[..., None]
        mark = float(_s((t - 22.6) / 1.2) * (1.0 - _s((t - 26.2) / 1.2)))
        if mark > 0.0:                                    # from us to the Great Attractor
            u = np.linspace(0.0, 1.0, 1600)
            dash = _s((np.cos(2 * np.pi * (26.0 * u - 0.8 * t)) + 0.35) / 0.5)
            img = img + web.line(far, u[:, None] * ff.attractor() * a, np.array([1.0, 0.70, 0.42]),
                                 1.3 * mark * dash, 2.0)
        return img * (1.0 - self.words(t))[..., None]

    def words(self, t: float):
        """How much the sky is dimmed behind the caption and the counter."""
        m, k = self.m, self.sc

        def box(x1, y0, y1, soft):
            over = m.maximum(self.px / k - x1, 0.0) ** 2 + m.maximum(
                m.maximum(y0 - self.py / k, self.py / k - y1), 0.0) ** 2
            return m.exp(-0.5 * over / soft ** 2)
        return 0.72 * m.maximum(box(780.0, 205.0, 300.0, 75.0), box(400.0, 1380.0, 1460.0, 65.0))

    def small_light(self, t: float) -> list[tuple[str, Any]]:
        out, late = [], float(_s((t - 17.0) / 4.0))
        for name in ff.SMALL:
            a, b, c, d = ff.SHOW[name]
            e = 0.03 + 0.97 * float(_s((t - a) / (b - a))) - 0.55 * float(_s((t - c) / (d - c)))
            rgb = self.small_rgb[name]
            grey = rgb.mean(axis=1, keepdims=True)
            out.append((name, (rgb * (1.0 - 0.8 * late) + grey * self.gold * 0.8 * late)
                        * e * (1.0 - 0.6 * late)))
        return out

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.actor.samples)
        star, now = self.star_time(t), self.clock(t)
        self.advance(star)
        sx, sv = self.small.to(now)
        srgb = m.concatenate([c for _n, c in self.small_light(t)])
        rgb, dust = self.colours(star)
        home = gm.centres(now)
        x = self.x + m.array(home.astype(np.float32))[self.parent]
        cam = self.camera(t)
        glow, tau = self.layers(cam, x, rgb, dust)
        # The small galaxies' own soft glow.
        k = 4
        w, h = -(-self.w // k), -(-self.h // k)
        u, v, z = self.project_gpu(cam, sx + m.array(home[0].astype(np.float32)))
        soft = self.splat(u / k, v / k, m.minimum(srgb, 2.0) * (self.flux(z, 40.0) * 0.0028 * self.sc ** 2)[:, None],
                          1.3, w, h)
        glow = glow + _resize_linear(self._blur(soft, 1.4), h * k, w * k)[: self.h, : self.w]
        dim = m.exp(-tau * m.array([0.80, 1.05, 1.35]))
        u, w_, z = self.project_gpu(cam, x[self.star_index])
        ok = np.array((z > 0.05) & (u > -60) & (u < self.w + 60) & (w_ > -60) & (w_ < self.h + 60))
        pick = m.array(np.flatnonzero(ok).astype(np.int32))
        near = self.star_index[pick]
        x0, v0, rgb0, par0 = self.x[near], self.v[near], rgb[near], self.parent[near]
        fade = self._clear(z, cam["dist"])[pick]
        floor = 0.35 * (1.0 - float(_s((cam["dist"] - 25.0) / 20.0)))
        rgb0 = rgb0 * (floor + (1.0 - floor) * fade)[:, None]
        old = float(_s((t - 22.0) / 6.0))                 # at the end: fewer blurs, sharper stars
        rgb0, glow = rgb0 * (1.0 + 1.4 * old), glow * (1.0 + 0.25 * old)
        lit = float(_s((t - 24.5) / 4.0))
        cx, cv, cp = self.x[self.clusters], self.v[self.clusters], self.parent[self.clusters]
        m.eval(x0, v0, rgb0, glow, dim, srgb, cx, cv)
        bright = float(np.interp(t, *zip(*self.actor.exposure_keys)))
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            cam = self.camera(at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5))
            c = gm.centres(self.clock(at)).astype(np.float32)
            stars, _none = self.points(cam, x0 + v0 * (self.star_time(at) - star) + m.array(c)[par0], rgb0)
            u, v, z = self.project_gpu(cam, sx + sv * (self.clock(at) - now) + m.array(c[0]))
            stars = stars + self.splat(u, v, srgb * (self.flux(z, 6.0) * self._clear(z, cam["dist"]) * 0.42
                                                     * self.sc ** 2)[:, None],
                                       max(self.sc, 0.6), reach=1)
            img = (stars + glow) * dim * bright
            img = img / (1.0 + img.max(axis=-1, keepdims=True) / 1.1)
            grey = img.mean(axis=-1, keepdims=True)
            img = m.maximum(grey + (img - grey) * float(self.actor.colour), 0.0)
            if lit > 0.0:
                u, v, z = self.project_gpu(cam, cx + cv * (self.star_time(at) - star) + m.array(c)[cp])
                e = lit * self.flux(z, 6.0)[:, None] * self.cluster_rgb * (cam["dist"] / FAR_KPC) ** 2
                img = img + self.splat(u, v, 0.55 * e, 1.6 * self.sc) + self.splat(u, v, 0.018 * e, 6.0 * self.sc)
            # Our galaxy's own light and dust stand in front of the map.
            cover = dim * (1.0 - m.clip(3.2 * grey, 0.0, 0.92))
            if i % 2 == 0:                                # the map costs most: every other look is enough
                sky = self.sky(at, cam)
            total = total + m.minimum(img + sky * cover, 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        out = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(out)
        return np.array(out, copy=False)

    # -- names -----------------------------------------------------------------
    def track(self, t: float) -> dict[str, tuple[float, float, float, float]]:
        cam = self.camera(t)
        now, out = self.clock(t), {}
        c = gm.centres(now)
        there = {"Milky Way": (c[0], 15.0), "Andromeda": (c[1], 15.0)}
        for name in ff.SMALL:
            there[name] = (c[0] + ff.dwarf_at(name, min(now, ff.HAND_OVER)), 3.0)
        for name, (p, r) in there.items():
            x, y, z = (float(v) for v in self.project(cam, p))
            out[name] = (x, y, z, cam["f"] * r / max(z, 1e-3))
        far = self.far_camera(t, cam)
        x, y, z = (float(v) for v in self.project(far, ff.attractor() * float(ff.stretch(self.gyr(t)))))
        for name in ("Great Attractor", "Great Attractor later"):
            out[name] = (x, y, z, 45.0 * self.sc)
        return out

    def _note(self, name: str, t: float) -> str:
        if not name.startswith("Great"):
            return ""
        return f"about {round(float(ff.attractor_mly(self.gyr(t))), -1):,.0f} million light years"

    def _tags(self, spec: Any) -> dict[str, Any]:
        names = list(ff.TAGS)
        bodies = [NS(name=n, look="crowd", tag=NS(text=text, note=self._note(n, a), start_sec=a, end_sec=b))
                  for n, (text, a, b) in ff.TAGS.items()]
        rows = [self.track(i / self.fps) for i in range(int(round(self.duration * self.fps)))]
        tr = {k: np.array([[r[n][j] for n in names] for r in rows]) for j, k in enumerate(("x", "y", "z", "r_px"))}
        t = np.arange(len(rows)) / self.fps
        for j, n in enumerate(names):                     # a name only blocks others in its own moment
            off = (t < ff.TAGS[n][1]) | (t > ff.TAGS[n][2])
            tr["r_px"][off, j] = 0.0
        # Our own galaxy keeps its place clear of names while the map is around it.
        home = np.array([r["Milky Way"] for r in rows])
        for j, k in enumerate(("x", "y", "z", "r_px")):
            tr[k] = np.column_stack([tr[k], np.where(t > ff.PULL_BACK[0], home[:, j], 0.0)])
        bodies.append(NS(name="Milky Way", look="crowd", tag=None))
        tr["r_px"] = np.minimum(tr["r_px"], 90.0 * self.sc)
        tr["top"], tr["bottom"] = np.zeros(len(rows)), np.full(len(rows), float(self.h))
        self.tag_track, self.tag_actor = tr, NS(bodies=bodies)
        return kit_tags.plan(spec, self.tag_actor, tr, self.w, self.h)

    def anchors(self, t: float) -> dict[str, Any]:
        out = {}
        i = min(int(round(t * self.fps)), int(round(self.duration * self.fps)) - 1)
        for name, (x, y, z, r) in self.track(t).items():
            tag = self.tags.get(name)
            shown = tag is not None and tag["alpha"][i] > 0.004
            if z <= 0.02 or not (name == "Milky Way" or shown or name == "Andromeda" and 14.0 < t < 21.0):
                continue
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4), "r_px": round(r, 4),
                         "label_alpha": 0.0, "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h)}
            if shown:
                out[name].update(label_alpha=round(float(tag["alpha"][i]), 4), label_side=tag["side"],
                                 tag={"text": tag["text"], "note": self._note(name, t),
                                      "r_px": round(min(r, 90.0 * self.sc), 3)})
        return out


def render_future_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                       width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = FarFutureRenderer(spec, actor, width, height, out / "galaxy_sim")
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
    return {"renderer": "far_future", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
