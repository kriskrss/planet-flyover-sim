"""Draws a cosmic_web film: 40,000 real galaxies, the streams between them, and us."""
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
from sim_core import kit_tags
from sim_core.earth_laps_render import EarthLapsRenderer
from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX, _resize_linear, require_mlx
from sim_core.sun_voyage_render import make_galaxy
from sim_core.trojans_render import TrojanRenderer
from sim_core.well_grid_render import WellGridRenderer

OURS = np.array([1.0, 0.56, 0.16])                   # our home supercluster
HUE = {"Virgo": (0.16, 0.74, 1.0), "Great Attractor": (1.0, 0.36, 0.07), "Shapley": (0.66, 0.26, 1.0),
       "Perseus": (0.22, 1.0, 0.50), "Coma": (1.0, 0.80, 0.22)}
WIDE = {"Virgo": 8.0, "Great Attractor": 13.0, "Shapley": 26.0, "Perseus": 15.0, "Coma": 14.0}
SPRITES, GRAINS = 110, 900
TILT_SEED = 5


class CosmicWebRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX | None = None) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration, self.fps = float(spec.duration_sec), float(getattr(spec, "fps", 30.0))
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        rng = np.random.default_rng(TILT_SEED)
        g = cw.galaxies()
        n = len(g["d"])
        us = np.isin(g["name"], ["MESSIER_031", "MESSIER_032", "MESSIER_110"])   # Andromeda is drawn whole
        self.p, self.light0 = g["p"], np.where(us, 0.0, g["light"])
        self.level = np.where(us, 0.0, 0.10 + 0.34 * np.clip(self.light0, 0.0, 5.0) ** 0.6)
        self.r = 0.11 * np.clip(self.light0, 0.02, 4.0) ** 0.33        # drawn radius, Mpc
        # The web shows because galaxies with close company shine more than loners.
        from scipy.spatial import cKDTree
        gap = cKDTree(self.p).query(self.p, k=9)[0][:, -1]
        usual = np.interp(g["d"], *self._usual(g["d"], gap))
        self.level *= np.clip((usual / gap) ** 1.7, 0.10, 3.2) * 0.62
        crowd = np.clip(np.log10(g["crowd"]) / 1.6, 0.0, 1.0)[:, None]
        tint = rng.random((n, 1))
        self.rgb = (1 - crowd) * (np.array([0.26, 0.50, 1.0]) + tint * [0.25, 0.1, -0.1]) \
            + crowd * np.array([1.0, 0.62, 0.30])
        self.ours = cw.our_galaxies().astype(np.float64)
        self.own = {k: np.exp(-0.5 * (np.linalg.norm(self.p - cw.PLACES[k], axis=1)
                                      / (0.55 * WIDE[k])) ** 2) for k in HUE}
        # One spiral pattern, turned a different way for every galaxy near the camera.
        gal = make_galaxy(150000)
        pick = rng.choice(len(gal["stars"]), GRAINS, replace=False)
        self.grain = gal["stars"][pick] / 760.0
        self.grain_rgb = np.clip(gal["stars_rgb"][pick], 0.0, 2.2)
        q = rng.normal(size=(n, 3, 3))
        self.turned = np.linalg.qr(q)[0]
        c, d = math.cos(1.0), math.sin(1.0)
        lean = np.array([[0.8, 0.6 * c, -0.6 * d], [-0.6, 0.8 * c, -0.8 * d], [0.0, d, c]])
        self.m31 = 0.78 * cw.toward(121.17, -21.57)
        self.home = [(m.array((gal[k] / 1000.0).astype(np.float32)), m.array(c.astype(np.float32)))
                     for k, c in (("stars", np.clip(gal["stars_rgb"], 0.0, 9.0)), ("gas", gal["gas_rgb"]))]
        self.sister = [(m.array((gal[k] @ lean / 1000.0).astype(np.float32)), c) for (_p, c), k in
                       zip(self.home, ("stars", "gas"))]
        s = cw.streams()
        self.sp, ends, names = s["p"], s["ends"], s["names"]
        hue = np.array([HUE[k] for k in names] + [(0.26, 0.42, 1.0)])
        self.s_rgb = hue[ends]
        self.s_rgb[s["ours"]] = OURS + rng.random((int(s["ours"].sum()), 1)) * [0.0, 0.22, 0.25]
        self.s_ours = s["ours"]
        phase = rng.random(len(self.sp))
        gone = np.linalg.norm(np.diff(self.sp, axis=1, prepend=self.sp[:, :1]), axis=2).cumsum(axis=1)
        total = np.maximum(gone[:, -1:], 1e-6)
        at = gone / total
        self.path, self.path_at = self.sp[0], at[0]                    # ours is drawn on its own
        # A stream that has arrived stays put: draw only the pieces that travel.
        on = (np.diff(gone, axis=1) > 0.1) & (total > 5.0)
        on[0] = False
        self.s = {}
        for key, pick in (("home", self.s_ours), ("rest", ~self.s_ours)):
            n, k = np.nonzero(on & pick[:, None])
            self.s[key] = {"a": self.sp[n, k], "b": self.sp[n, k + 1], "at": at[n, k], "to": at[n, k + 1],
                           "len": total[n, 0], "phase": phase[n], "rgb": self.s_rgb[n]}
        self.tags = self._tags(spec)

    @staticmethod
    def _usual(d, gap):
        """Typical gap to the ninth neighbour at each distance: fewer are listed far away."""
        o = np.argsort(d)
        return np.array([np.median(d[c]) for c in np.array_split(o, 40)]), \
            np.array([np.median(gap[c]) for c in np.array_split(o, 40)])

    # -- what is lit when -------------------------------------------------
    def glow(self, t: float) -> dict[str, float]:
        s = cw._s
        story = {k: float(s((t - a) / 1.2)) for k, a in cw.LIT.items()}
        # The suspect cools down once the others light up.
        return story

    def home_radius(self, t: float, cam) -> float:
        """Drawn radius of the Milky Way: it never shrinks to nothing."""
        return max(0.15, 0.010 * float(np.linalg.norm(cam["pos"])))

    camera_target = staticmethod(cw.camera_lookup)

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, cw.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1]}

    _dots, line = TrojanRenderer._dots, TrojanRenderer.line

    def splat(self, x, y, rgb, sigma: float, w=None, h=None, reach=None):
        """Wide soft points are painted at a quarter size: they look the same and cost far less."""
        if w is None and sigma > 3.6:
            k = 4
            w, h = -(-self.w // k), -(-self.h // k)
            img = super().splat(x / k, y / k, rgb, sigma / k, w, h)
            return _resize_linear(img, h * k, w * k)[: self.h, : self.w]
        return super().splat(x, y, rgb, sigma, w, h, reach or (2 if sigma < 1.0 else None))

    # -- layers -----------------------------------------------------------
    def crowd(self, t: float, cam):
        """All the galaxies: points far off, small spirals close by."""
        s, lit = cw._s, self.glow(t)
        x, y, z = self.project(cam, self.p)
        ok = z > 0.02
        near = np.maximum(z, 0.02)
        r_px = np.where(ok, cam["f"] * self.r / near, 0.0)
        close = s((r_px / self.sc - 2.0) / 3.0)
        dist = max(float(np.linalg.norm(cam["pos"])), 0.3)
        flux = np.clip((0.9 * dist / near) ** 1.1, 0.22, 5.0) * float(self.actor.point_gain)
        flux = flux * (1.0 - 0.45 * float(s((t - cw.FLOW[0]) / 4.0)))       # make room for the streams
        # Far out, a galaxy that brushes past the camera would smear across the picture.
        far_out = float(s((dist - 20.0) / 40.0))
        clear = 1.0 - far_out * (1.0 - s((near / dist - 0.10) / 0.12))
        flux, close = flux * clear, close * clear
        glow = sum(lit[k] * self.own[k] for k in HUE)
        # Our supercluster turns gold while everything beyond it falls back.
        gold = float(s((t - cw.GOLD[0]) / 2.5))
        back = float(s((t - cw.FLOW[0]) / 2.5))
        flux = flux * (1.0 + self.ours * 1.1 * gold * (1.0 - 0.7 * back) - (1.0 - self.ours) * (0.74 * gold - 0.60 * gold * back))
        mix = (gold * self.ours)[:, None]
        own = self.rgb * (1.0 - 0.8 * mix) + 0.8 * mix * np.array([1.0, 0.80, 0.52])
        rgb = own * (1.0 - np.minimum(glow, 1.0))[:, None] \
            + sum(lit[k] * self.own[k][:, None] * np.array(HUE[k]) for k in HUE) * 1.5
        lv = np.where(ok, self.level * flux * (1.0 + 2.2 * glow), 0.0)
        img = self._dots(np.where(ok, x, -1e3), y, (lv * (1.0 - close))[:, None] * rgb, max(0.95 * self.sc, 0.55))
        # A soft halo gathers where galaxies crowd together.
        img = img + self._dots(np.where(ok, x, -1e3), y, (0.012 * lv * (1.0 - close))[:, None] * rgb,
                               5.0 * self.sc)
        pick = np.flatnonzero((close > 0.0) & (self.level > 0) & (x > -2 * r_px) & (x < self.w + 2 * r_px)
                              & (y > -2 * r_px) & (y < self.h + 2 * r_px))
        if pick.size:
            pick = pick[np.argsort(-r_px[pick])[:SPRITES]]
            pts = self.p[pick, None] + self.r[pick, None, None] * np.einsum(
                "gk,nkj->ngj", self.grain, self.turned[pick])
            gx, gy, gz = self.project(cam, pts.reshape(-1, 3))
            area = np.clip(r_px[pick] / self.sc, 2.0, 160.0)
            e = close[pick] * 0.0045 * (area / 4.0) ** 1.15
            c = (e[:, None, None] * self.grain_rgb * (0.35 + 0.9 * self.rgb[pick, None])).reshape(-1, 3)
            c = np.where(gz[:, None] > 0.02, c, 0.0)
            img = img + self._dots(gx, gy, c, max(0.9 * self.sc, 0.5)) + self._dots(gx, gy, 0.05 * c, 4.5 * self.sc)
        return img

    def milky_way(self, t: float, cam):
        m, r = self.m, self.home_radius(t, cam)
        dist = float(np.linalg.norm(cam["pos"]))
        r_px = cam["f"] * r / dist
        big = float(cw._s((r_px / self.sc - 24.0) / 90.0))
        img = 0.0
        there = [(self.home, None, r, r_px)]
        away = float(np.linalg.norm(self.m31 - cam["pos"]))
        if dist < 12.0:
            there.append((self.sister, m.array(self.m31.astype(np.float32)), 0.19, cam["f"] * 0.19 / away))
        for (pts, rgb), sigma, at, size, wide in ((*layer, q, z_, w_) for cloud, q, z_, w_ in there
                                                  for layer in zip(cloud, (0.8, 6.0))):
            x, y, z = self.project_gpu(cam, pts * size if at is None else pts * size + at)
            e = (wide / self.sc / 300.0) ** 1.6 * (0.050 if sigma < 1 else 0.0016)
            e = max(e, 2.5e-5 if sigma < 1 else 1e-6)
            seen = m.where(z > 0.01, e, 0.0)
            img = img + self.splat(x, y, seen[:, None] * rgb, sigma * self.sc if sigma > 1 else max(sigma * self.sc, 0.5))
        x, y, _z = self.project(cam, np.zeros(3))
        # From far away we are one bright point with a halo.
        rr = m.sqrt((self.px - float(x)) ** 2 + (self.py - float(y)) ** 2) / self.sc
        spot = (1.0 - big) * (2.6 * m.exp(-0.5 * (rr / 3.2) ** 2) + 0.16 * m.exp(-rr / 13.0))
        return img + spot[..., None] * m.array([1.0, 0.95, 0.86])

    def wake(self, t: float, cam):
        """A line behind us along the measured direction of our motion."""
        dist = float(np.linalg.norm(cam["pos"]))
        on = float(1.0 - cw._s((t - 12.6) / 2.0))
        if on <= 0.0:
            return 0.0
        u = np.linspace(0.0, 1.0, 1800)
        p = -cw.HEADING * (u[:, None] ** 1.5) * 1.25 * max(dist, 0.6)
        ride = 0.65 + 0.35 * np.cos(2 * np.pi * (7.0 * u + 0.55 * t))     # light runs back along it
        lv = 0.30 * on * (1.0 - u) ** 1.4 * ride
        return self.line(cam, p, np.array([0.42, 0.78, 1.0]), lv, 1.3) \
            + self.line(cam, p, np.array([0.30, 0.62, 1.0]), 0.014 * on * (1.0 - u) ** 1.4, 6.0)

    def threads(self, t: float, cam):
        """The streams, growing from their starts, with light running along them."""
        m, s = self.m, cw._s
        on = float(s((t - cw.FLOW[0]) / (cw.FLOW[1] - cw.FLOW[0])))
        ours = float(s((t - cw.OURS[0]) / (cw.OURS[1] - cw.OURS[0])))
        gold = float(s((t - cw.GOLD[0]) / (cw.GOLD[1] - cw.GOLD[0])))
        img = 0.0
        if gold > 0.0:
            img = self.river(self.s["home"], t, cam, gold)
        if on > 0.0:
            img = img + self.river(self.s["rest"], t, cam, on)
        if ours > 0.0:
            k = np.linspace(0, len(self.path) - 1, 3000)
            i = np.arange(len(self.path))
            p = np.stack([np.interp(k, i, self.path[:, j]) for j in range(3)], 1)
            a = np.interp(k, i, self.path_at)
            lv = np.where(a <= ours, 0.34 + 0.55 * np.exp(-((((3 * a - 0.5 * t) % 1.0) - 0.5) / 0.1) ** 2), 0.0)
            img = img + self.line(cam, p, np.array([1.0, 0.97, 0.90]), lv, 1.5) \
                + self.line(cam, p, np.array([0.75, 0.88, 1.0]), 0.022 * lv, 6.0)
        return img

    def river(self, g: dict[str, np.ndarray], t: float, cam, grown: float):
        """Threads with light running along them. Each piece gets as many points as it is long
        on the screen, so a thread stays a smooth line even right beside the camera."""
        s, sc = cw._s, self.sc
        ax, ay, az = self.project(cam, g["a"])
        bx, by, bz = self.project(cam, g["b"])
        z = 0.5 * (az + bz)
        lo, hi = 40.0 * sc, 40.0 * sc
        ok = (np.minimum(az, bz) > 1.5) & (np.maximum(ax, bx) > -lo) & (np.minimum(ax, bx) < self.w + hi) \
            & (np.maximum(ay, by) > -lo) & (np.minimum(ay, by) < self.h + hi) & (g["at"] < 1.15 * grown)
        k = np.flatnonzero(ok)
        if not k.size:
            return 0.0
        long = np.hypot(bx[k] - ax[k], by[k] - ay[k])
        n = np.clip(np.ceil(long / (1.3 * max(sc, 0.5))), 1, 400).astype(int)
        w = np.repeat(k, n)
        u = (np.arange(len(w)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
        x, y = ax[w] + u * (bx[w] - ax[w]), ay[w] + u * (by[w] - ay[w])
        at = g["at"][w] + u * (g["to"][w] - g["at"][w])
        wave = (at * np.maximum(g["len"][w] / 26.0, 1.0) - 0.42 * t + g["phase"][w]) % 1.0
        lv = (0.24 + 1.9 * np.exp(-((wave - 0.5) / 0.09) ** 2)) * (0.25 + 0.75 * at) \
            * s((1.15 * grown - at) / 0.15) * s((z[w] - 1.5) / 6.0)
        dist = max(float(np.linalg.norm(cam["pos"])), 1.0)
        lv = lv * np.clip((1.1 * dist / z[w]) ** 0.45, 0.45, 1.5) * np.repeat(long / n, n) / sc
        rgb = 0.066 * lv[:, None] * g["rgb"][w]
        near = s((26.0 - z[w]) / 14.0)[:, None]            # close threads are wider and softer
        img = self._dots(x, y, rgb * (1.0 - near), max(0.85 * sc, 0.5))
        pick = near[:, 0] > 0.0
        if pick.any():
            img = img + self._dots(x[pick], y[pick], (rgb * near)[pick] * 0.62, 1.7 * sc)
        return img

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        self.px = m.arange(self.w, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(self.h, dtype=m.float32)[:, None] + 0.5
        cam = self.camera(t, jitter)
        img = m.zeros((self.h, self.w, 3)) + m.array([0.0008, 0.0012, 0.0026])
        # Galaxies behind the words and the counter are dimmed softly, so the words stay clear.
        far = self.crowd(t, cam) + self.threads(t, cam)
        img = img + far * (1.0 - self._quiet(t))[..., None]
        return img + self.wake(t, cam) + self.milky_way(t, cam)

    def _quiet(self, t: float):
        m, k = self.m, self.sc

        def box(x1, y0, y1, soft):
            over = m.maximum(m.maximum(self.px / k - x1, 0.0) ** 2 + m.maximum(
                m.maximum(y0 - self.py / k, self.py / k - y1), 0.0) ** 2, 0.0)
            return m.exp(-0.5 * over / soft ** 2)

        counter = float(cw._s((t - 5.0) / 1.0))
        return 0.62 * box(760.0, 205.0, 300.0, 80.0) + 0.62 * counter * box(400.0, 1380.0, 1460.0, 70.0)

    frame = EarthLapsRenderer.frame

    # -- names ------------------------------------------------------------
    def track(self, t: float) -> dict[str, tuple[float, float, float, float]]:
        cam = self.camera(t)
        out = {}
        for name, p in cw.PLACES.items():
            x, y, z = (float(v) for v in self.project(cam, p))
            r = self.home_radius(t, cam) if name == "Home" else 0.45 * WIDE[name]
            out[name] = (x, y, z, cam["f"] * r / max(z, 1e-3))
        return out

    def _tags(self, spec: Any) -> dict[str, Any]:
        if getattr(spec, "hud", None) is None:
            return {}
        names = list(cw.TAGS)
        bodies = [NS(name=n, look="crowd", tag=NS(text=text, note=note, start_sec=a, end_sec=b))
                  for n, (text, note, a, b) in cw.TAGS.items()]
        rows = [self.track(i / self.fps) for i in range(int(round(self.duration * self.fps)))]
        tr = {k: np.array([[r[n][j] for n in names] for r in rows]) for j, k in enumerate(("x", "y", "z", "r_px"))}
        tr["r_px"] = np.minimum(tr["r_px"], 70.0 * self.sc)
        tr["top"], tr["bottom"] = np.zeros(len(rows)), np.full(len(rows), float(self.h))
        self.tag_track = tr
        self.tag_actor = NS(bodies=bodies)
        return kit_tags.plan(spec, self.tag_actor, tr, self.w, self.h)

    def anchors(self, t: float) -> dict[str, Any]:
        out = {}
        i = min(int(round(t * self.fps)), int(round(self.duration * self.fps)) - 1)
        for name, (x, y, z, r) in self.track(t).items():
            if z <= 0.02 or (name != "Home" and t < 7.0):
                continue
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4), "r_px": round(r, 4),
                         "label_alpha": 0.0, "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h)}
            tag = self.tags.get(name)
            if tag is not None and tag["alpha"][i] > 0.004:
                out[name].update(label_alpha=round(float(tag["alpha"][i]), 4), label_side=tag["side"],
                                 tag={"text": tag["text"], "note": tag["note"],
                                      "r_px": round(min(r, 70.0 * self.sc), 3)})
        # Andromeda rides with us, and shows how the opening moves.
        x, y, z = (float(v) for v in self.project(self.camera(t), self.m31))
        if z > 0.05 and t < 8.0:
            out["Andromeda"] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4), "r_px": 40.0 * self.sc,
                                "label_alpha": 0.0, "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h)}
        return out


def render_web_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                    width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = CosmicWebRenderer(spec, actor, width, height)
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
    return {"renderer": "cosmic_web", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
